//! One global row commitment, built with bounded batches of interleaved columns.
//! This is a storage strategy for the native PCS: roots, transcripts, queries,
//! recursive reductions and Decide are identical to the dense coefficient path.
use super::*;
use crate::protocol_hash::rows::{RowBatch, HASH_ROWS};

#[cfg(target_arch = "x86_64")]
#[path = "row_hash_128.rs"]
mod row_hash_128;

// Only the concrete extension with a transparent, padding-free array of
// canonical limbs can bypass serialization. Width alone is not sufficient.
#[cfg(target_arch = "x86_64")]
fn canonical_payload<B: ShortBaseField>(values: &[B]) -> Option<&[u8]> {
    use core::any::TypeId;
    if TypeId::of::<B>() != TypeId::of::<crate::koalabear::KoalaBearExt4>() {
        return None;
    }
    // SAFETY: x86_64 is little endian. The checked type is repr(transparent)
    // over an array of repr(transparent) integers. Every byte is initialized
    // and the immutable byte view borrows exactly the original slice.
    Some(unsafe {
        core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
    })
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn packed_rows_use_only_exact_canonical_little_endian_payloads() {
    type Packed = crate::koalabear::KoalaBearExt4;
    let values: Vec<_> = (0..32).map(|i| {
        let wire: [u8; 16] = std::array::from_fn(|j| ((i * 19 + j * 37) % 127) as u8);
        <Packed as ShortBaseField>::from_canonical_bytes(&wire).unwrap()
    }).collect();
    let mut expected = vec![0u8; values.len() * 16];
    for (value, output) in values.iter().zip(expected.chunks_exact_mut(16)) {
        <Packed as ShortBaseField>::write_canonical_bytes(*value, output).unwrap();
    }
    assert_eq!(canonical_payload(&values), Some(expected.as_slice()));
    assert_eq!(canonical_payload::<crate::Prime65521>(&[]), None);
}

// One row-major work batch shares butterfly scheduling and hash-state scans.
// This is only a workspace width: all batches contribute to the same root.
const WORK_COLUMNS: usize = 8;

fn work_columns<B>(rows: usize, columns: usize) -> Result<usize, Error> {
    if rows == 0 || columns == 0 { return Err(Error::EncodingError); }
    // Narrow interleaves have more rows. Bound this transient allocation by
    // the previous 70B / KoalaBear 128-column workspace (64 GiB). This is
    // not a cap on the row states, generator, input or total process RSS.
    let column_bytes = rows.checked_mul(core::mem::size_of::<B>()).ok_or(Error::EncodingError)?;
    let mut width = columns.min(WORK_COLUMNS);
    while (column_bytes as u128) * width as u128 > 1u128 << 36 {
        if width <= 1 { return Err(Error::EncodingError); }
        width /= 2;
    }
    column_bytes.checked_mul(width).ok_or(Error::EncodingError)?;
    Ok(width)
}

// Compatibility for coefficient providers that expose one column at a time.
// This deliberately does not spawn column tasks; the WHT schedules butterflies.
fn gather_columns<B: ShortBaseField, T: Fn(usize, &mut [B]) -> Result<(), Error>>(
    column: &T, first: usize, width: usize, output: &mut [B],
) -> Result<(), Error> {
    if width == 1 {
        return column(first, output);
    }
    let mut values = vec![B::zero(); output.len() / width];
    for offset in 0..width {
        column(first + offset, &mut values)?;
        for (row, &value) in values.iter().enumerate() {
            output[row * width + offset] = value;
        }
    }
    Ok(())
}

// A run of zero columns is still part of each complete row. Absorb the run
// in one pass over states, with canonical field serialization (not an assumed
// in-memory zero representation). Prefix and column ordering are unchanged.
fn update_zero_columns<B: ShortBaseField>(
    hashes: &mut [RowBatch], columns: usize,
) -> Result<(), Error> {
    if columns == 0 || hashes.is_empty() { return Ok(()); }
    let mut bytes = vec![0u8; columns * B::CANONICAL_BYTES];
    for value in bytes.chunks_exact_mut(B::CANONICAL_BYTES) {
        B::zero().write_canonical_bytes(value)?;
    }
    let update = |states: &mut RowBatch| states.update_shared(&bytes);
    #[cfg(feature = "parallel")]
    {
        let grain = crate::qafold_short::parallel_grain(hashes.len());
        hashes.par_iter_mut().with_min_len(grain).for_each(update);
    }
    #[cfg(not(feature = "parallel"))]
    hashes.iter_mut().for_each(update);
    Ok(())
}

// Find the last nonzero column from actual values, never from untrusted shape
// metadata. Most batches return after the short probe. Only a mixed tail scans
// its complete message. A power-of-two prefix preserves the row encoder API.
fn compact_zero_suffix<F: ShortFieldElement>(message: &mut [F], width: usize) -> usize {
    debug_assert!(width.is_power_of_two());
    debug_assert_eq!(message.len() % width, 0);
    if width == 1 { return 1; }
    if message.chunks_exact(width).take(32).any(|row| row[width - 1] != F::zero()) {
        return width;
    }
    let last_nonzero = |row: &[F]| row.iter().rposition(|&value| value != F::zero()).map_or(0, |i| i + 1);
    #[cfg(feature = "parallel")]
    let active = message.par_chunks_exact(width)
        .try_fold(|| 0usize, |prefix, row| {
            let found = prefix.max(last_nonzero(row));
            if found == width { Err(width) } else { Ok(found) }
        }).try_reduce(|| 0, |left, right| Ok(left.max(right))).unwrap_or(width);
    #[cfg(not(feature = "parallel"))]
    let active = message.chunks_exact(width).map(last_nonzero).max().unwrap_or(0);
    let compact_width = active.max(1).next_power_of_two();
    if compact_width < width {
        // Forward copy is overlap-safe. Parallel scatter here would race with
        // the unread source rows; retain a single in-place compaction pass.
        for row in 1..message.len() / width {
            message.copy_within(row * width..row * width + compact_width, row * compact_width);
        }
    }
    compact_width
}

#[path = "qafold_short_cache.rs"]
mod retained;

pub struct ShortQaStreamedCache {
    tree: Blake3MerkleTree,
    rows: usize,
    columns: usize,
    profile: [u8; 32],
}

/// Common streaming front end, before choosing how to discharge the two
/// claims produced by the top round. The transcript has already bound the
/// first carry root (or the terminal vector for a one-code sequence).
pub(super) struct StreamedTop<B: ShortBaseField> {
    pub(super) claimed_value: B::Extension,
    pub(super) transcript: ShortTranscriptWriter<B>,
    pub(super) top_round: ShortQaBaseRound<B>,
    pub(super) terminal: Option<Vec<B::Extension>>,
    pub(super) reduction: VerifiedRound<B::Extension>,
    pub(super) prepared: Option<PreparedExtensionRound<B>>,
}


/// The top round needs two products separated by Fiat-Shamir. A compact
/// witness can compute both by row tile without materializing whole columns.
/// The caller still commits to, and challenges, the full public width.
pub(crate) trait TopProducts<B: ShortBaseField> {
    fn active_columns(&self, columns: usize) -> usize { columns }
    fn opening_vector(&self, weights: &[B::Extension], columns: usize)
        -> Result<Vec<B::Extension>, Error>;
    fn freivalds_fold(&self, rows: usize, weights: &[B::Extension])
        -> Result<Vec<B::Extension>, Error>;
}

// Compatibility path for callers providing one complete column at a time.
impl<B: ShortBaseField, T: Fn(usize, &mut [B]) -> Result<(), Error> + Sync> TopProducts<B> for T {
    fn opening_vector(&self, row_weights: &[B::Extension], columns: usize)
        -> Result<Vec<B::Extension>, Error>
    {
        let mut message = vec![B::zero(); row_weights.len()];
        // Reuse the field's existing vector multiplication and prepared constants.
        // Query-dependent preparation is inside opening time, never setup time.
        let prepared_weights = B::Extension::prepare_encoding_multipliers(row_weights);
        let mut opening_vector = Vec::with_capacity(columns);
        const DOT_TILE: usize = 4096;
        for index in 0..columns {
            self(index, &mut message)?;
            let product_sum = |scratch: &mut Vec<B::Extension>, (tile, (input, weights)): (usize, (&[B], &[B::Extension]))| {
                let products = &mut scratch[..input.len()];
                for (product, &input) in products.iter_mut().zip(input) {
                    *product = B::Extension::from_base(input);
                }
                match &prepared_weights {
                    Some(prepared) => B::Extension::mul_assign_prepared_slice(products, weights, prepared, tile * DOT_TILE),
                    None => B::Extension::mul_assign_slice(products, weights),
                }
                products.iter().copied().fold(B::Extension::zero(), |sum, product| sum + product)
            };
            #[cfg(feature = "parallel")]
            let value = message.par_chunks(DOT_TILE).zip(row_weights.par_chunks(DOT_TILE)).enumerate()
                .map_init(|| vec![B::Extension::zero(); DOT_TILE], product_sum)
                .reduce(B::Extension::zero, |left, right| left + right);
            #[cfg(not(feature = "parallel"))]
            let value = {
                let mut scratch = vec![B::Extension::zero(); DOT_TILE];
                message.chunks(DOT_TILE).zip(row_weights.chunks(DOT_TILE)).enumerate()
                    .map(|tile| product_sum(&mut scratch, tile))
                    .fold(B::Extension::zero(), |sum, product| sum + product)
            };
            opening_vector.push(value);
        }
        Ok(opening_vector)
    }

    fn freivalds_fold(&self, rows: usize, freivalds: &[B::Extension])
        -> Result<Vec<B::Extension>, Error>
    {
        let mut message = vec![B::zero(); rows];
        let mut folded = vec![B::Extension::zero(); rows];
        for (index, &weight) in freivalds.iter().enumerate() {
            self(index, &mut message)?;
            let add = |(output, values): (&mut [B::Extension], &[B])| {
                B::Extension::mul_add_base_slice(output, values, weight);
            };
            #[cfg(feature = "parallel")]
            folded.par_chunks_mut(4096).zip(message.par_chunks(4096)).for_each(add);
            #[cfg(not(feature = "parallel"))]
            add((&mut folded, &message));
        }
        Ok(folded)
    }
}

impl<B: ShortBaseField> ShortQaFoldPC<B> {
    pub fn commit_columns<T>(
        &self,
        pp: &ShortQaFoldParameters<B>,
        column: T,
    ) -> Result<(ShortQaFoldCommitment, ShortQaStreamedCache), Error>
    where
        T: Fn(usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        self.commit_rows(pp, |first, width, output| gather_columns(&column, first, width, output))
    }

    /// The provider fills a row-major message block of `width` consecutive columns.
    pub fn commit_rows<T>(
        &self, pp: &ShortQaFoldParameters<B>, row_block: T,
    ) -> Result<(ShortQaFoldCommitment, ShortQaStreamedCache), Error>
    where T: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        self.commit_rows_and_sample(pp, row_block, pp.sequence.base_columns()?, &[], &mut [])
    }

    /// Encode all interleaved columns together in one row-major workspace.
    /// The workspace is released before returning; only the tree is returned.
    pub fn commit_rows_full<T>(
        &self, pp: &ShortQaFoldParameters<B>, row_block: T,
    ) -> Result<(ShortQaFoldCommitment, ShortQaStreamedCache), Error>
    where T: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        self.commit_rows_full_and_sample(pp, row_block, &[], &mut [])
    }

    fn commit_rows_full_and_sample<T>(
        &self, pp: &ShortQaFoldParameters<B>, row_block: T,
        indices: &[usize], sampled: &mut [Vec<B>],
    ) -> Result<(ShortQaFoldCommitment, ShortQaStreamedCache), Error>
    where T: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        validate_parameters(self, pp)?;
        let code = pp.sequence.top_code()?;
        let rows = code.codeword_len()?;
        let columns = pp.sequence.base_columns()?;
        let entries = rows.checked_mul(columns).ok_or(Error::EncodingError)?;
        if columns > 128 || !columns.is_power_of_two()
            || indices.len() != sampled.len() || indices.iter().any(|&index| index >= rows)
            || sampled.iter().any(|row| row.len() != columns) {
            return Err(Error::EncodingError);
        }
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        // One allocation holds the message and parity. Filling/Mobius/WHT all
        // operate on complete rows; no full-size transpose or second codeword.
        let mut encoded = zeroed_field_vec::<B>(entries);
        #[cfg(feature = "profile-encoding")]
        let allocation_s = started.elapsed().as_secs_f64();
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        row_block(0, columns, &mut encoded[..code.message_len() * columns])?;
        #[cfg(feature = "profile-encoding")]
        let source_s = started.elapsed().as_secs_f64();
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        code.encode_base_rows(&mut encoded, columns)?;
        #[cfg(feature = "profile-encoding")]
        let encode_s = started.elapsed().as_secs_f64();
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        // Every final row is contiguous and complete. Hash it once, in parallel,
        // with the existing canonical framing and SIMD BLAKE3 implementation.
        let leaves = hash_encoded_rows_ordered::<B, _, true>(
            &encoded, rows, columns, B::CANONICAL_BYTES, LEAF_BASE_DOMAIN,
            |value, output| value.write_canonical_bytes(output), Vec::new())?;
        for (query, &row) in sampled.iter_mut().zip(indices) {
            query.copy_from_slice(&encoded[row * columns..(row + 1) * columns]);
        }
        drop(encoded);
        #[cfg(feature = "profile-encoding")]
        let hash_rows_and_sample_s = started.elapsed().as_secs_f64();
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        let tree = Blake3MerkleTree::from_leaves(leaves)?;
        #[cfg(feature = "profile-encoding")]
        eprintln!("FULL_MATRIX_COMMIT columns={columns} rows={rows} workspace_bytes={} allocation_s={allocation_s:.9} source_s={source_s:.9} encode_s={encode_s:.9} hash_rows_and_sample_s={hash_rows_and_sample_s:.9} tree_s={:.9}",
            entries * core::mem::size_of::<B>(), started.elapsed().as_secs_f64());
        Ok((ShortQaFoldCommitment { root: tree.root() }, ShortQaStreamedCache {
            tree, rows, columns, profile: pp.parameter_digest,
        }))
    }

    // Queries are already transcript-derived. Capture them while reconstructing
    // the original tree, so recompute opening never needs a second encoding pass.
    pub(crate) fn commit_rows_and_sample<T>(
        &self, pp: &ShortQaFoldParameters<B>, row_block: T, active: usize,
        indices: &[usize], sampled: &mut [Vec<B>],
    ) -> Result<(ShortQaFoldCommitment, ShortQaStreamedCache), Error>
    where T: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        validate_parameters(self, pp)?;
        let code = pp.sequence.top_code()?;
        let rows = code.codeword_len()?;
        let columns = pp.sequence.base_columns()?;
        if active > columns || indices.len() != sampled.len() || indices.iter().any(|&index| index >= rows)
            || sampled.iter().any(|row| row.len() != columns) {
            return Err(Error::EncodingError);
        }
        if B::CANONICAL_BYTES > 32 {
            return Err(Error::EncodingError);
        }
        let mut prefix_bytes = Vec::new();
        append_hash_frame(&mut prefix_bytes, b"domain", LEAF_BASE_DOMAIN);
        append_hash_frame(&mut prefix_bytes, b"width", &(columns as u64).to_le_bytes());
        let batch_columns = work_columns::<B>(rows, columns)?;
        // Only the 128-column layout has the fixed BLAKE3 chunk geometry.
        // The compact and generic states are never allocated simultaneously.
        #[cfg(target_arch = "x86_64")]
        let mut wide = if columns == 128 && batch_columns == 8 && prefix_bytes.len() == 75
            && rows % row_hash_128::LANES == 0 && B::CANONICAL_BYTES == 16
            && canonical_payload::<B>(&[]).is_some() && row_hash_128::available() {
            let init = row_hash_128::Batch::new(&prefix_bytes);
            let groups = rows / row_hash_128::LANES;
            #[cfg(feature = "parallel")]
            let states: Vec<_> = (0..groups).into_par_iter().map(|_| init.clone()).collect();
            #[cfg(not(feature = "parallel"))]
            let states = vec![init; groups];
            Some(states)
        } else { None };
        #[cfg(target_arch = "x86_64")]
        let generic_rows = if wide.is_some() { 0 } else { rows };
        #[cfg(not(target_arch = "x86_64"))]
        let generic_rows = rows;
        let prefix = RowBatch::prefix(&prefix_bytes);
        // Parallel initialization distributes first touches over the workers.
        #[cfg(feature = "parallel")]
        let mut hashes: Vec<_> = (0..generic_rows.div_ceil(HASH_ROWS)).into_par_iter()
            .map(|tile| RowBatch::new(&prefix, HASH_ROWS.min(rows - tile * HASH_ROWS))).collect();
        #[cfg(not(feature = "parallel"))]
        let mut hashes: Vec<_> = (0..generic_rows.div_ceil(HASH_ROWS))
            .map(|tile| RowBatch::new(&prefix, HASH_ROWS.min(rows - tile * HASH_ROWS))).collect();
        // Chunks are work buffers only. Every column uses the same global QA code,
        // and rows absorb columns in canonical order into one shared Merkle tree.
        // Up to eight columns share one row-major butterfly work batch.
        let mut encoded = zeroed_field_vec::<B>(rows.checked_mul(batch_columns).ok_or(Error::EncodingError)?);
        #[cfg(feature = "profile-encoding")]
        let mut stages = [std::time::Duration::ZERO; 3];
        let mut pending_zero_columns = 0;
        let mut zero_columns = 0;
        for first in (0..active).step_by(batch_columns) {
            let width = batch_columns.min(columns - first);
            let encoded = &mut encoded[..rows * width];
            #[cfg(feature = "profile-encoding")]
            let started = std::time::Instant::now();
            row_block(first, width, &mut encoded[..code.message_len() * width])?;
            #[cfg(feature = "profile-encoding")]
            { stages[0] += started.elapsed(); }
            #[cfg(feature = "profile-encoding")]
            let started = std::time::Instant::now();
            if crate::qafold_short::is_zero_slice(&encoded[..code.message_len() * width]) {
                // Do not encode a zero block, but retain ALL canonical zero bytes
                // in the global row commitment. Delay only their hash update.
                for query in sampled.iter_mut() {
                    query[first..first + width].fill(B::zero());
                }
                pending_zero_columns += width;
                zero_columns += width;
                #[cfg(feature = "profile-encoding")]
                { stages[1] += started.elapsed(); }
                continue;
            }
            let encoded_width = compact_zero_suffix(&mut encoded[..code.message_len() * width], width);
            zero_columns += width - encoded_width;
            code.encode_base_rows(&mut encoded[..rows * encoded_width], encoded_width)?;
            for (query, &row) in sampled.iter_mut().zip(indices) {
                query[first..first + encoded_width].copy_from_slice(
                    &encoded[row * encoded_width..(row + 1) * encoded_width]);
                query[first + encoded_width..first + width].fill(B::zero());
            }
            #[cfg(feature = "profile-encoding")]
            { stages[1] += started.elapsed(); }
            #[cfg(feature = "profile-encoding")]
            let started = std::time::Instant::now();
            #[cfg(target_arch = "x86_64")]
            if let Some(states) = wide.as_mut() {
                let data = canonical_payload(&encoded[..rows * encoded_width]).unwrap();
                let tile_bytes = row_hash_128::LANES * encoded_width * B::CANONICAL_BYTES;
                let index = first / batch_columns;
                let start = (first - pending_zero_columns) / batch_columns;
                let update = |(state, bytes): (&mut row_hash_128::Batch, &[u8])| {
                    state.zeros(start, index);
                    state.update(index, bytes);
                };
                #[cfg(feature = "parallel")]
                states.par_iter_mut().zip_eq(data.par_chunks_exact(tile_bytes)).for_each(update);
                #[cfg(not(feature = "parallel"))]
                states.iter_mut().zip(data.chunks_exact(tile_bytes)).for_each(update);
                pending_zero_columns = 0;
                #[cfg(feature = "profile-encoding")]
                { stages[2] += started.elapsed(); }
                continue;
            }
            update_zero_columns::<B>(&mut hashes, pending_zero_columns)?;
            pending_zero_columns = 0;
            let row_bytes = width * B::CANONICAL_BYTES;
            let update = |scratch: &mut [u8; WORK_COLUMNS * 32 * HASH_ROWS], (tile, states): (usize, &mut RowBatch)| -> Result<(), Error> {
                let buffer = &mut scratch[..row_bytes * HASH_ROWS.min(rows - tile * HASH_ROWS)];
                for (lane, bytes) in buffer.chunks_exact_mut(row_bytes).enumerate() {
                    for (offset, bytes) in bytes.chunks_exact_mut(B::CANONICAL_BYTES).enumerate() {
                        let value = if offset < encoded_width {
                            encoded[(tile * HASH_ROWS + lane) * encoded_width + offset]
                        } else { B::zero() };
                        value.write_canonical_bytes(bytes)?;
                    }
                }
                states.update_rows(buffer, row_bytes);
                Ok(())
            };
            #[cfg(feature = "parallel")]
            {
                let grain = crate::qafold_short::parallel_grain(hashes.len());
                hashes.par_iter_mut().with_min_len(grain).enumerate()
                    .try_for_each_init(|| [0u8; WORK_COLUMNS * 32 * HASH_ROWS], update)?;
            }
            #[cfg(not(feature = "parallel"))]
            {
                let mut scratch = [0u8; WORK_COLUMNS * 32 * HASH_ROWS];
                hashes.iter_mut().enumerate()
                    .try_for_each(|tile| update(&mut scratch, tile))?;
            }
            #[cfg(feature = "profile-encoding")]
            { stages[2] += started.elapsed(); }
        }
        // Skip even filling the all-zero batches. The last mixed batch has
        // already absorbed its entire width, including its own zero suffix.
        let processed = active.next_multiple_of(batch_columns).min(columns);
        pending_zero_columns += columns - processed;
        zero_columns += columns - processed;
        for row in sampled.iter_mut() {
            row[processed..].fill(B::zero());
        }
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        update_zero_columns::<B>(&mut hashes, pending_zero_columns)?;
        #[cfg(feature = "profile-encoding")]
        { stages[2] += started.elapsed(); }
        drop(encoded);
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        let mut leaves = vec![[0u8; 32]; rows];
        #[cfg(feature = "parallel")]
        leaves.par_chunks_mut(HASH_ROWS).zip(hashes.par_iter())
            .for_each(|(output, hash)| hash.finalize(output));
        #[cfg(not(feature = "parallel"))]
        leaves.chunks_mut(HASH_ROWS).zip(&hashes)
            .for_each(|(output, hash)| hash.finalize(output));
        drop(hashes);
        #[cfg(target_arch = "x86_64")]
        if let Some(mut states) = wide {
            let start = (columns - pending_zero_columns) / batch_columns;
            #[cfg(feature = "parallel")]
            states.par_iter_mut().zip_eq(leaves.par_chunks_exact_mut(row_hash_128::LANES))
                .for_each(|(state, output)| state.finish(start, output));
            #[cfg(not(feature = "parallel"))]
            states.iter_mut().zip(leaves.chunks_exact_mut(row_hash_128::LANES))
                .for_each(|(state, output)| state.finish(start, output));
        }
        let tree = Blake3MerkleTree::from_leaves(leaves)?;
        #[cfg(feature = "profile-encoding")]
        eprintln!("STREAM_COMMIT columns={columns} rows={rows} batch_columns={batch_columns} zero_columns={zero_columns} source_s={:.9} encode_s={:.9} hash_update_s={:.9} hash_finalize_tree_s={:.9}",
            stages[0].as_secs_f64(), stages[1].as_secs_f64(), stages[2].as_secs_f64(), started.elapsed().as_secs_f64());
        let _ = zero_columns;
        Ok((
            ShortQaFoldCommitment { root: tree.root() },
            ShortQaStreamedCache {
                tree,
                rows,
                columns,
                profile: pp.parameter_digest,
            },
        ))
    }

    pub fn open_columns_with_reduction<T>(
        &self,
        pp: &ShortQaFoldParameters<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        cache: ShortQaStreamedCache,
        column: T,
    ) -> Result<
        (
            B::Extension,
            ShortQaFoldOpeningProof<B>,
            ShortQaFoldVerificationReduction<B::Extension>,
        ),
        Error,
    >
    where
        T: Fn(usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        self.open_rows_with_reduction(pp, commitment, point, cache, &column,
            |first, width, output| gather_columns(&column, first, width, output))
    }

    /// Same transcript as the column provider; encoding uses row-major blocks.
    pub fn open_rows_with_reduction<T, R>(
        &self, pp: &ShortQaFoldParameters<B>, commitment: &ShortQaFoldCommitment,
        point: &[B::Extension], cache: ShortQaStreamedCache, column: T, row_block: R,
    ) -> Result<(B::Extension, ShortQaFoldOpeningProof<B>,
        ShortQaFoldVerificationReduction<B::Extension>), Error>
    where
        T: Fn(usize, &mut [B]) -> Result<(), Error> + Sync,
        R: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        self.open_rows_impl(pp, commitment, point, Some(cache), column, row_block, false, false)
    }

    /// `column` supplies Boolean row evaluations; `row_block` supplies the same
    /// columns in the monomial basis. Both represent the original commitment.
    /// An absent tree is reconstructed together with the sampled codeword rows.
    pub fn open_boolean_rows_with_reduction<T, R>(
        &self, pp: &ShortQaFoldParameters<B>, commitment: &ShortQaFoldCommitment,
        point: &[B::Extension], cache: Option<ShortQaStreamedCache>, column: T, row_block: R,
    ) -> Result<(B::Extension, ShortQaFoldOpeningProof<B>,
        ShortQaFoldVerificationReduction<B::Extension>), Error>
    where
        T: Fn(usize, &mut [B]) -> Result<(), Error> + Sync,
        R: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        self.open_rows_impl(pp, commitment, point, cache, column, row_block, true, false)
    }

    /// Reconstruct the original codeword and tree in a full row-major workspace.
    /// It is discarded after extracting the transcript-selected query rows.
    pub fn open_boolean_rows_full_with_reduction<T, R>(
        &self, pp: &ShortQaFoldParameters<B>, commitment: &ShortQaFoldCommitment,
        point: &[B::Extension], column: T, row_block: R,
    ) -> Result<(B::Extension, ShortQaFoldOpeningProof<B>,
        ShortQaFoldVerificationReduction<B::Extension>), Error>
    where
        T: Fn(usize, &mut [B]) -> Result<(), Error> + Sync,
        R: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        self.open_rows_impl(pp, commitment, point, None, column, row_block, true, true)
    }

    pub(crate) fn open_rows_impl<T, R>(
        &self, pp: &ShortQaFoldParameters<B>, commitment: &ShortQaFoldCommitment,
        point: &[B::Extension], cache: Option<ShortQaStreamedCache>, column: T, row_block: R,
        boolean_columns: bool, full_matrix: bool,
    ) -> Result<(B::Extension, ShortQaFoldOpeningProof<B>,
        ShortQaFoldVerificationReduction<B::Extension>), Error>
    where
        T: TopProducts<B>,
        R: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        let top = self.stream_top(pp, commitment, point, cache, column, row_block,
            boolean_columns, full_matrix, ShortTranscriptWriter::new())?;
        self.finish_opening(pp, top.claimed_value, top.transcript, top.top_round,
            top.terminal, top.reduction, top.prepared)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn stream_top<T, R>(
        &self, pp: &ShortQaFoldParameters<B>, commitment: &ShortQaFoldCommitment,
        point: &[B::Extension], cache: Option<ShortQaStreamedCache>, column: T, row_block: R,
        boolean_columns: bool, full_matrix: bool, mut transcript: ShortTranscriptWriter<B>,
    ) -> Result<StreamedTop<B>, Error>
    where
        T: TopProducts<B>,
        R: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        validate_parameters(self, pp)?;
        let code = pp.sequence.top_code()?;
        let rows = code.message_len();
        let encoded_rows = code.codeword_len()?;
        let columns = pp.sequence.base_columns()?;
        let column_log = columns.ilog2() as usize;
        if point.len() != self.n_witness.ilog2() as usize
            || cache.as_ref().is_some_and(|cache| cache.rows != encoded_rows
                || cache.columns != columns || cache.profile != pp.parameter_digest
                || cache.tree.root() != commitment.root)
        {
            return Err(Error::InvalidCommitment);
        }
        let column_weights = tensor_weights(&point[..column_log]);
        let mut row_weights = if boolean_columns { boolean_weights(&point[column_log..]) }
            else { tensor_weights(&point[column_log..]) };
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        let opening_vector = column.opening_vector(&row_weights, columns)?;
        #[cfg(feature = "profile-encoding")]
        eprintln!("STREAM_OPEN opening_vector_s={:.9}", started.elapsed().as_secs_f64());
        let claimed_value = inner_product(&opening_vector, &column_weights)?;
        transcript.absorb_digest(b"parameters", &pp.parameter_digest);
        transcript.absorb_digest(b"commitment", &commitment.root);
        transcript.absorb_extensions(b"point", point)?;
        transcript.absorb_extension(b"claimed-value", claimed_value)?;
        transcript.absorb_digest(b"round-root", &commitment.root);
        for &value in &opening_vector {
            transcript.push_response(value)?;
        }
        let freivalds = (0..columns)
            .map(|_| transcript.challenge_extension(b"freivalds"))
            .collect::<Result<Vec<_>, _>>()?;
        let freivalds_value = inner_product(&opening_vector, &freivalds)?;
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        let mut folded = column.freivalds_fold(rows, &freivalds)?;
        if boolean_columns {
            // Mobius is linear: transform the fold once, not every source column.
            crate::qafold_short::mobius_rows(&mut folded, 1);
            drop(row_weights);
            row_weights = tensor_weights(&point[column_log..]);
        }
        #[cfg(feature = "profile-encoding")]
        eprintln!("STREAM_OPEN freivalds_fold_s={:.9}", started.elapsed().as_secs_f64());
        let top_level = pp.sequence.codes().len() - 1;
        let next_code = top_level
            .checked_sub(1)
            .and_then(|level| pp.sequence.codes().get(level));
        let (next_binding, prepared) =
            prepare_next_layer::<B>(next_code, self.extension_columns, &folded)?;
        absorb_next_layer_writer(&mut transcript, next_binding);
        let count = code.num_queries(
            pp.security_bits,
            pp.sequence.proximity_rf_layers(),
            encoded_rows,
        )?;
        let seed = transcript.challenge_digest(b"row-selection");
        let selection = if count == encoded_rows {
            RowSelection::All(encoded_rows)
        } else {
            RowSelection::Partial(sample_without_replacement(count, encoded_rows, seed)?)
        };
        let indices: Vec<_> = selection.iter().collect();
        #[cfg(feature = "profile-encoding")]
        let started = std::time::Instant::now();
        let active_columns = column.active_columns(columns);
        let cached = match cache {
            Some(cache) => cache.cached_queries(code, active_columns, &indices, &row_block)?,
            None => None,
        };
        // A too-small cap falls back before any encoding or large allocation.
        let queries = if let Some(queries) = cached {
            queries
        } else {
            let mut sampled = vec![vec![B::zero(); columns]; indices.len()];
            let (actual, cache) = if full_matrix {
                self.commit_rows_full_and_sample(pp, row_block, &indices, &mut sampled)?
            } else {
                self.commit_rows_and_sample(pp, row_block, active_columns, &indices, &mut sampled)?
            };
            if actual != *commitment { return Err(Error::InvalidCommitment); }
            sampled.into_iter().zip(&indices).map(|(row, &index)| {
                Ok(ShortQaBaseRowQuery { row, path: cache.tree.path(index)? })
            }).collect::<Result<Vec<_>, Error>>()?
        };
        #[cfg(feature = "profile-encoding")]
        eprintln!("STREAM_OPEN query_encode_and_authenticate_s={:.9}", started.elapsed().as_secs_f64());
        // Catch source replacement before producing a purported proof.
        for (query, &index) in queries.iter().zip(&indices) {
            if !verify_merkle_path(
                hash_base_row::<B>(&query.row)?,
                index,
                encoded_rows,
                &query.path,
                &commitment.root,
            ) {
                return Err(Error::InvalidCommitment);
            }
        }
        let sampled_values = queries
            .iter()
            .map(|query| mixed_inner_product::<B>(&query.row, &freivalds))
            .collect::<Result<Vec<_>, _>>()?;
        let authenticated = if selection.is_all() {
            let mut entries = vec![B::zero(); encoded_rows * columns];
            for (row, query) in queries.iter().enumerate() {
                for (index, &value) in query.row.iter().enumerate() {
                    entries[index * encoded_rows + row] = value;
                }
            }
            ShortQaBaseRows::AllRows {
                encoded_entries: entries,
                n_rows: encoded_rows,
                n_cols: columns,
            }
        } else {
            ShortQaBaseRows::Partial(queries)
        };
        transcript.absorb_extensions(b"sampled-values", &sampled_values)?;
        let (terminal, reduction) = prove_round_reductions::<B>(
            code,
            point,
            claimed_value,
            &freivalds,
            freivalds_value,
            folded,
            row_weights,
            next_code.is_none(),
            &selection,
            &sampled_values,
            &mut transcript,
        )?;
        Ok(StreamedTop {
            claimed_value,
            transcript,
            top_round: ShortQaBaseRound { rows: authenticated },
            terminal,
            reduction,
            prepared,
        })
    }
}

// MSB-first equality weights, including zero/one coordinates without division.
fn boolean_weights<E: ShortFieldElement>(point: &[E]) -> Vec<E> {
    let mut weights = vec![E::zero(); 1usize << point.len()];
    weights[0] = E::one();
    let mut filled = 1;
    for &coordinate in point.iter().rev() {
        let (lower, upper) = weights[..2 * filled].split_at_mut(filled);
        let expand = |(lower, upper): (&mut [E], &mut [E])| {
            for (lower, upper) in lower.iter_mut().zip(upper) {
                *upper = *lower * coordinate;
                *lower -= *upper;
            }
        };
        #[cfg(feature = "parallel")]
        lower.par_chunks_mut(4096).zip(upper.par_chunks_mut(4096)).for_each(expand);
        #[cfg(not(feature = "parallel"))]
        expand((lower, upper));
        filled *= 2;
    }
    weights
}


#[cfg(test)]
mod compact_tests {
    use super::*;
    use crate::FullPrime65521Ext8 as F;
    #[test]
    fn packed_rows_limit_transient_buffer_without_allocating_it() {
        assert_eq!(work_columns::<F>(1 << 29, 128).unwrap(), 8);
        assert_eq!(work_columns::<F>(1 << 30, 64).unwrap(), 4);
        assert_eq!(work_columns::<F>(1 << 31, 32).unwrap(), 2);
        assert_eq!(work_columns::<F>(1 << 14, 2).unwrap(), 2);
        assert!(work_columns::<F>(usize::MAX, 8).is_err());
    }
    #[test]
    fn zero_suffix_compaction_keeps_late_values_and_column_order() {
        for width in [1, 2, 4, 8] {
            for rows in [1, 32, 33, 4096] {
                for active in 0..=width {
                    let mut message = vec![F::zero(); rows * width];
                    // First 32 rows can be zero, but a later nonzero value must
                    // prevent compaction past its column (probe is not a proof).
                    if active > 0 {
                        message[(rows - 1) * width + active - 1] = -F::one();
                    }
                    let before = message.clone();
                    let kept = compact_zero_suffix(&mut message, width);
                    assert_eq!(kept, active.max(1).next_power_of_two());
                    for row in 0..rows {
                        assert_eq!(&message[row * kept..(row + 1) * kept],
                            &before[row * width..row * width + kept]);
                        assert!(before[row * width + kept..(row + 1) * width].iter().all(|&v| v == F::zero()));
                    }
                }
            }
        }
    }
}
