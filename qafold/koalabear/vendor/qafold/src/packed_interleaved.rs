//! One interleaved matrix and one original Merkle root for the whole input.
//!
//! Columns contain Boolean row tables. Only the row axis is converted to
//! monomial coefficients before encoding. A Laurent EO across the column axis
//! ends at geometric monomial weights, so the final native opening is against
//! the ORIGINAL interleaved root. There is no folded root or cross-root proof.
use super::terminal_batch::{
    absorb_cross, conjugates, consecutive_powers, folded_coefficients, nonzero_challenge,
    project_lanes_from_fn, put_part, update_eo,
};
use super::*;
use crate::qafold_short_pc::ShortQaStreamedCache;

const MAGIC: &[u8; 8] = b"QAINTLV1";
const LANES: usize = BATCH_LANES;

pub struct InterleavedPcs {
    inner: PackedPcs,
    columns: usize,
}
pub struct InterleavedData {
    root: ShortQaFoldCommitment,
    profile: [u8; 32],
    cache: Option<ShortQaStreamedCache>,
    full_recompute: bool,
}
impl InterleavedData {
    pub fn commitment(&self) -> ShortQaFoldCommitment {
        self.root
    }
    pub fn discard_tree(&mut self) {
        self.cache = None;
    }
}
pub struct InterleavedProof {
    pub claimed_value: F,
    pub timings: OpeningTimings,
    wire: Vec<u8>,
}
impl InterleavedProof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, Error> {
        Ok(self.wire.clone())
    }
}

impl InterleavedPcs {
    pub fn new(
        log_n: usize,
        columns: usize,
        security_bits: usize,
        seed: [u8; 32],
        terminal_message_limit: usize,
    ) -> Result<Self, Error> {
        let packing_log = LANES.ilog2() as usize;
        // Per-column delayed-reduction bounds are exactly the old 2^30-input
        // bounds; the full matrix may have 2^37 base-field entries.
        if !(10..=37).contains(&log_n)
            || !(2..=128).contains(&columns)
            || !columns.is_power_of_two()
            || columns > (1usize << (log_n - packing_log))
            || log_n - columns.ilog2() as usize > 30
        {
            return Err(Error::InvalidParameters(
                "interleave dimensions or accumulator bound".into(),
            ));
        }
        let pc = ShortQaFoldPC::<F>::new_with_recursive_index(
            1usize << (log_n - packing_log),
            columns,
            2,
            2,
            security_bits,
        )?
        .with_terminal_message_limit(terminal_message_limit)?;
        let (pp, setup) = pc.setup(&mut StdRng::from_seed(seed))?;
        pc.validate_setup_commitments(&pp, &setup)?;
        Ok(Self {
            inner: PackedPcs {
                log_n,
                pc,
                pp,
                setup,
            },
            columns,
        })
    }
    pub fn parameter_digest(&self) -> [u8; 32] {
        self.inner.parameter_digest()
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn rows(&self) -> usize {
        self.inner.packed_len() / self.columns
    }
    fn boolean_column<T: Fn(usize) -> B + Sync>(
        &self,
        index: usize,
        output: &mut [F],
        source: &T,
    ) -> Result<(), Error> {
        if index >= self.columns || output.len() != self.rows() {
            return Err(Error::EncodingError);
        }
        let fill = |(row, value): (usize, &mut F)| {
            *value = F::from_coefficients(std::array::from_fn(|lane| {
                source((index * self.rows() + row) * LANES + lane)
            }));
        };
        #[cfg(feature = "parallel")]
        output.par_iter_mut().enumerate().for_each(fill);
        #[cfg(not(feature = "parallel"))]
        output.iter_mut().enumerate().for_each(fill);
        Ok(())
    }
    #[cfg(test)]
    fn column<T: Fn(usize) -> B + Sync>(&self, index: usize, output: &mut [F], source: &T) -> Result<(), Error> {
        self.boolean_column(index, output, source)?;
        mobius_in_place(output);
        Ok(())
    }
    pub fn commit_from_fn<T: Fn(usize) -> B + Sync>(
        &self,
        source: T,
    ) -> Result<InterleavedData, Error> {
        let (root, cache) = self
            .inner
            .pc
            .commit_rows(&self.inner.pp, |first, width, output| {
                self.row_block(first, width, output, &source)
            })?;
        Ok(InterleavedData {
            root,
            profile: self.parameter_digest(),
            cache: Some(cache),
            full_recompute: false,
        })
    }
    /// Full row-major encoding workspace for this call only. Neither the
    /// codeword nor the tree survives into the opening phase.
    pub fn commit_full_recomputed_from_fn<T: Fn(usize) -> B + Sync>(
        &self, source: T,
    ) -> Result<InterleavedData, Error> {
        let (root, cache) = self.inner.pc.commit_rows_full(&self.inner.pp,
            |first, width, output| self.row_block(first, width, output, &source))?;
        drop(cache);
        Ok(InterleavedData {
            root, profile: self.parameter_digest(), cache: None, full_recompute: true,
        })
    }
    fn row_block<T: Fn(usize) -> B + Sync>(
        &self, first: usize, width: usize, output: &mut [F], source: &T,
    ) -> Result<(), Error> {
        if !width.is_power_of_two() || first.checked_add(width).is_none_or(|end| end > self.columns)
            || output.len() != self.rows() * width {
            return Err(Error::EncodingError);
        }
        // Tasks own complete row tiles. Read one contiguous source stripe at a
        // time and transpose only inside the cache tile, not across the matrix.
        let tile_rows = 4096 / width;
        let fill = |(tile, values): (usize, &mut [F])| {
            for offset in 0..width {
                for (row, target) in values.chunks_mut(width).enumerate() {
                    target[offset] = F::from_coefficients(std::array::from_fn(|lane| {
                        source(((first + offset) * self.rows() + tile * tile_rows + row) * LANES + lane)
                    }));
                }
            }
        };
        #[cfg(feature = "parallel")]
        output.par_chunks_mut(4096).enumerate().for_each(fill);
        #[cfg(not(feature = "parallel"))]
        output.chunks_mut(4096).enumerate().for_each(fill);
        if !crate::qafold_short::is_zero_slice(output) {
            crate::qafold_short::mobius_rows(output, width);
        }
        Ok(())
    }
    fn transcript(
        &self,
        root: &ShortQaFoldCommitment,
        point: &[F],
        value: F,
        context: &[u8],
    ) -> Result<Transcript, Error> {
        let mut transcript = self.inner.transcript(root, point, value, context)?;
        transcript.bytes(b"whole-matrix-interleaved-boolean-mle/v1");
        transcript.bytes(&(self.columns as u64).to_le_bytes());
        Ok(transcript)
    }
    pub fn open_from_fn<T: Fn(usize) -> B + Sync>(
        &self,
        mut data: InterleavedData,
        point: &[F],
        context: &[u8],
        source: T,
    ) -> Result<InterleavedProof, Error> {
        if point.len() != self.inner.log_n || data.profile != self.parameter_digest() {
            return Err(Error::InvalidCommitment);
        }
        // Reconstruct the tree only after native queries are known, sharing
        // that encoding pass with sampled-row extraction.
        let mut reconstruction_ms = 0.0;
        let start = Instant::now();
        let split = self.columns.ilog2() as usize;
        let lane_log = LANES.ilog2() as usize;
        let outer = &point[split..point.len() - lane_log];
        let low = equality_table(&point[point.len() - lane_log..]);
        let high = equality_table(&point[..split]);
        let mut weights = equality_table(outer);
        let packed = |column: usize, row: usize| {
            F::from_coefficients(std::array::from_fn(|lane| {
                source((column * self.rows() + row) * LANES + lane)
            }))
        };
        let evaluations_by_column = (0..self.columns)
            .map(|column| conjugates(&project_lanes_from_fn(&weights, |row| packed(column, row))))
            .collect::<Vec<_>>();
        let evaluations: [F; LANES] = std::array::from_fn(|image| {
            (0..self.columns).fold(F::zero(), |sum, column| {
                sum + high[column].frobenius((LANES - image) % LANES)
                    * evaluations_by_column[column][image]
            })
        });
        let claimed_value = projected_claim(&evaluations, &low);
        let mut transcript = self.transcript(&data.root, point, claimed_value, context)?;
        for &value in &evaluations {
            transcript.field(value)?;
        }
        let powers: [F; LANES] = consecutive_powers(transcript.challenge(), LANES)
            .try_into()
            .unwrap();
        let mut claim = (0..LANES).fold(F::zero(), |sum, image| {
            sum + powers[image] * evaluations[image]
        });
        let cross = |witness: usize, query: usize| {
            (0..LANES).fold(F::zero(), |sum, image| {
                sum + powers[image]
                    * high[query].frobenius((LANES - image) % LANES)
                    * evaluations_by_column[witness][image]
            })
        };
        let positive = (1..self.columns)
            .map(|distance| {
                (0..self.columns - distance).fold(F::zero(), |sum, column| {
                    sum + cross(column, column + distance)
                })
            })
            .collect::<Vec<_>>();
        let negative = (1..self.columns)
            .map(|distance| {
                (0..self.columns - distance).fold(F::zero(), |sum, column| {
                    sum + cross(column + distance, column)
                })
            })
            .collect::<Vec<_>>();
        absorb_cross(&mut transcript, &positive, &negative)?;
        let challenge = nonzero_challenge(&mut transcript);
        claim = update_eo(claim, &positive, &negative, challenge);
        let fold_weights = consecutive_powers(challenge.try_inverse().unwrap(), self.columns);
        let coefficients = folded_coefficients(&high, &powers, challenge);
        let basis = basis();
        let images = std::array::from_fn(|lane| {
            (0..LANES).fold(F::zero(), |sum, image| {
                sum + coefficients[image] * basis[lane].frobenius((LANES - image) % LANES)
            })
        });
        apply_weight_images(&mut weights, &images);
        let projection_ms = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let mut values = vec![F::zero(); self.rows()];
        let fill = |(tile, output): (usize, &mut [F])| {
            let mut input = vec![F::zero(); output.len()];
            for (column, &weight) in fold_weights.iter().enumerate() {
                for (offset, value) in input.iter_mut().enumerate() {
                    *value = packed(column, tile * CACHE_TILE + offset);
                }
                <F as crate::ShortExtensionField<F>>::mul_add_base_slice(output, &input, weight);
            }
        };
        #[cfg(feature = "parallel")]
        values.par_chunks_mut(CACHE_TILE).enumerate().for_each(fill);
        #[cfg(not(feature = "parallel"))]
        values.chunks_mut(CACHE_TILE).enumerate().for_each(fill);
        reconstruction_ms += start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let mut rounds = Vec::with_capacity(outer.len());
        let mut reduced_point = Vec::with_capacity(outer.len());
        while values.len() > 1 {
            let half = values.len() / 2;
            let message = round_message(&values, &weights);
            transcript.field(message[0])?;
            transcript.field(message[1])?;
            let coordinate = transcript.challenge();
            claim = round_evaluation(claim, message, coordinate);
            fold_pair(&mut values, &mut weights, coordinate);
            values.truncate(half);
            weights.truncate(half);
            rounds.push(message);
            reduced_point.push(coordinate);
        }
        let final_value = values[0];
        if weights[0] != batch_weight(outer, &reduced_point, &coefficients)
            || claim != final_value * weights[0]
        {
            return Err(Error::InvalidCommitment);
        }
        drop(values);
        drop(weights);
        let sumcheck_ms = start.elapsed().as_secs_f64() * 1000.0;
        let native_point = native_point(challenge, split, &reduced_point);
        let start = Instant::now();
        let column = |index, output: &mut [F]| self.boolean_column(index, output, &source);
        let row_block = |first, width, output: &mut [F]| self.row_block(first, width, output, &source);
        let (actual, opening, reduction) = if data.full_recompute {
            self.inner.pc.open_boolean_rows_full_with_reduction(
                &self.inner.pp, &data.root, &native_point, column, row_block)?
        } else { self.inner.pc.open_boolean_rows_with_reduction(
            &self.inner.pp,
            &data.root,
            &native_point,
            data.cache.take(),
            column,
            row_block,
        )? };
        if actual != final_value || !reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        let native_opening_ms = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let decide = self
            .inner
            .pc
            .prove_decide(&self.inner.pp, &self.inner.setup, &reduction)?;
        let decide_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut wire = MAGIC.to_vec();
        put_field(&mut wire, claimed_value)?;
        for &value in &evaluations {
            put_field(&mut wire, value)?;
        }
        for &value in positive.iter().chain(&negative) {
            put_field(&mut wire, value)?;
        }
        for message in rounds {
            for value in message {
                put_field(&mut wire, value)?;
            }
        }
        put_field(&mut wire, final_value)?;
        put_part(&mut wire, &opening.to_bytes()?);
        put_part(&mut wire, &decide.to_bytes()?);
        if wire.len() > MAX_PROOF_BYTES {
            return Err(Error::EncodingError);
        }
        Ok(InterleavedProof {
            claimed_value,
            wire,
            timings: OpeningTimings {
                reconstruction_ms,
                projection_ms,
                sumcheck_ms,
                native_opening_ms,
                decide_ms,
            },
        })
    }
    pub fn verify(
        &self,
        root: &ShortQaFoldCommitment,
        point: &[F],
        claimed_value: F,
        bytes: &[u8],
        context: &[u8],
    ) -> Result<(), Error> {
        if point.len() != self.inner.log_n || bytes.len() > MAX_PROOF_BYTES {
            return Err(Error::InvalidCommitment);
        }
        let split = self.columns.ilog2() as usize;
        let lane_log = LANES.ilog2() as usize;
        let outer = &point[split..point.len() - lane_log];
        let low = equality_table(&point[point.len() - lane_log..]);
        let high = equality_table(&point[..split]);
        let mut reader = Reader(bytes);
        if reader.take(8)? != MAGIC || reader.field()? != claimed_value {
            return Err(Error::InvalidCommitment);
        }
        let mut evaluations = [F::zero(); LANES];
        for value in &mut evaluations {
            *value = reader.field()?;
        }
        if projected_claim(&evaluations, &low) != claimed_value {
            return Err(Error::InvalidCommitment);
        }
        let mut transcript = self.transcript(root, point, claimed_value, context)?;
        for &value in &evaluations {
            transcript.field(value)?;
        }
        let powers: [F; LANES] = consecutive_powers(transcript.challenge(), LANES)
            .try_into()
            .unwrap();
        let mut claim = (0..LANES).fold(F::zero(), |sum, image| {
            sum + powers[image] * evaluations[image]
        });
        let positive = (1..self.columns)
            .map(|_| reader.field())
            .collect::<Result<Vec<_>, _>>()?;
        let negative = (1..self.columns)
            .map(|_| reader.field())
            .collect::<Result<Vec<_>, _>>()?;
        absorb_cross(&mut transcript, &positive, &negative)?;
        let challenge = nonzero_challenge(&mut transcript);
        claim = update_eo(claim, &positive, &negative, challenge);
        let coefficients = folded_coefficients(&high, &powers, challenge);
        let mut reduced_point = Vec::with_capacity(outer.len());
        for _ in 0..outer.len() {
            let message = [reader.field()?, reader.field()?];
            transcript.field(message[0])?;
            transcript.field(message[1])?;
            let coordinate = transcript.challenge();
            claim = round_evaluation(claim, message, coordinate);
            reduced_point.push(coordinate);
        }
        let final_value = reader.field()?;
        if claim != final_value * batch_weight(outer, &reduced_point, &coefficients) {
            return Err(Error::InvalidCommitment);
        }
        let opening = ShortQaFoldOpeningProof::<F>::from_bytes(reader.part()?)?;
        let decide = ShortQaDecideProof::<F>::from_bytes(reader.part()?)?;
        if !reader.0.is_empty() {
            return Err(Error::InvalidCommitment);
        }
        let native_point = native_point(challenge, split, &reduced_point);
        let pending = self.inner.pc.verify_opening_reduction(
            &self.inner.pp,
            root,
            &native_point,
            final_value,
            &opening,
        )?;
        if !pending.ok
            || !self
                .inner
                .pc
                .verify_decide(&self.inner.pp, &self.inner.setup, &pending, &decide)?
        {
            return Err(Error::InvalidCommitment);
        }
        Ok(())
    }
}

fn native_point(challenge: F, column_log: usize, row_point: &[F]) -> Vec<F> {
    let mut power = challenge.try_inverse().unwrap();
    let mut point = Vec::with_capacity(column_log + row_point.len());
    for _ in 0..column_log {
        point.push(power);
        power *= power;
    }
    point.reverse();
    point.extend_from_slice(row_point);
    point
}

#[cfg(test)]
#[path = "packed_interleaved_tests.rs"]
mod tests;
