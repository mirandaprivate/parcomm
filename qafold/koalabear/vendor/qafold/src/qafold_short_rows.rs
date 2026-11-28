//! Row-major QA work blocks. Columns share parameters but are never mixed.
use super::*;
#[path = "qafold_short_rows_dram.rs"]
mod dram;
#[path = "qafold_short_rows_local.rs"]
mod local;

impl<B: ShortBaseField> ShortQaCode<B> {
    /// Encode all columns of a row-major systematic index-two work block.
    /// The first message_len * columns entries contain the message matrix.
    pub(crate) fn encode_base_rows(&self, output: &mut [B], columns: usize) -> Result<(), Error> {
        self.encode_base_rows_recorded(output, columns, WHT_TILE * columns.min(8), &mut EncodeRecorder::<false>::default())
    }

    #[cfg(feature = "profile-encoding")]
    pub fn encode_base_rows_profiled(&self, output: &mut [B], columns: usize) -> Result<QaEncodeProfile, Error> {
        self.encode_base_rows_profiled_with_tile(output, columns, WHT_TILE * columns.min(8))
    }

    /// Encoding-only diagnostic: select a cache tile without changing PCS parameters.
    /// The ordinary commit/open paths retain their fixed workspace policy.
    #[cfg(feature = "profile-encoding")]
    pub fn encode_base_rows_profiled_with_tile(&self, output: &mut [B], columns: usize,
        tile_len: usize) -> Result<QaEncodeProfile, Error> {
        let started = std::time::Instant::now();
        let mut recorder = EncodeRecorder::<true>::default();
        self.encode_base_rows_recorded(output, columns, tile_len, &mut recorder)?;
        let mut profile = recorder.into_profile();
        profile.total = started.elapsed();
        Ok(profile)
    }

    fn encode_base_rows_recorded<const PROFILE: bool>(
        &self, output: &mut [B], columns: usize, tile_len: usize, recorder: &mut EncodeRecorder<PROFILE>,
    ) -> Result<(), Error> {
        if !columns.is_power_of_two() || !tile_len.is_power_of_two() || tile_len < columns
            || columns > 128 || output.len() != self.codeword_len()?.checked_mul(columns).ok_or(Error::EncodingError)?
        {
            return Err(Error::EncodingError);
        }
        if self.systematic_first && self.index == 2 && self.message_len >= 1 << 16 && columns <= 8 {
            if std::env::var("QAFOLD_WHT_SCHEDULE").as_deref() == Ok("dram") {
                self.encode_base_rows_dram(output, columns, tile_len, recorder);
            } else {
                self.encode_base_rows_local(output, columns, tile_len, recorder);
            }
            return Ok(());
        }
        // Preserve the generic provider API for uncommon code rates. The packed
        // interleave path always uses the fused systematic index-two kernel below.
        if !self.systematic_first || self.index != 2 {
            let mut column = vec![B::zero(); self.codeword_len()?];
            for offset in 0..columns {
                for (row, value) in column[..self.message_len].iter_mut().enumerate() {
                    *value = output[row * columns + offset];
                }
                self.encode_base_column_parallel_recorded(&mut column, recorder)?;
                for (row, &value) in column.iter().enumerate() {
                    output[row * columns + offset] = value;
                }
            }
            return Ok(());
        }
        let (message, spectrum) = output.split_at_mut(self.message_len * columns);
        // Keep the number of row-axis dimensions processed locally independent
        // of batch width. Eight columns use a 512 KiB tile (16-byte fields),
        // rather than promoting three extra dimensions to global passes.
        #[cfg(feature = "parallel")]
        let grain = parallel_grain(spectrum.len().div_ceil(tile_len));
        recorder.measure(EncodeStage::CopyWht, message.len(), || {
            let copy = |(target, input): (&mut [B], &[B])| {
                target.copy_from_slice(input);
                row_wht_tile(target, columns);
            };
            #[cfg(feature = "parallel")]
            spectrum.par_chunks_mut(tile_len).zip(message.par_chunks(tile_len))
                .with_min_len(grain).for_each(copy);
            #[cfg(not(feature = "parallel"))]
            spectrum.chunks_mut(tile_len).zip(message.chunks(tile_len)).for_each(copy);
            row_transform_high_from::<B, false>(spectrum, tile_len);
        });
        recorder.measure(EncodeStage::MultiplyWht, spectrum.len(), || {
            // Broadcast shared row coefficients inside the multiplication kernel;
            // no repeated parameter matrix or per-tile allocation is needed.
            let multiply = |(tile, values): (usize, &mut [B])| {
                let first_row = tile * tile_len / columns;
                let row_count = values.len() / columns;
                if columns == 1 {
                    let alpha = &self.alphas[1][first_row..first_row + row_count];
                    match &self.prepared_parity {
                        Some(prepared) => B::mul_assign_prepared_slice(values, alpha, prepared, first_row),
                        None => B::mul_assign_slice(values, alpha),
                    }
                    row_wht_tile(values, columns);
                    return;
                }
                B::mul_assign_rows(values, &self.alphas[1][first_row..first_row + row_count],
                    columns, self.prepared_parity.as_ref(), first_row);
                row_wht_tile(values, columns);
            };
            #[cfg(feature = "parallel")]
            spectrum.par_chunks_mut(tile_len)
                .with_min_len(grain)
                .enumerate().for_each(multiply);
            #[cfg(not(feature = "parallel"))]
            spectrum.chunks_mut(tile_len).enumerate().for_each(multiply);
            row_transform_high_from::<B, false>(spectrum, tile_len);
        });
        Ok(())
    }
}

fn row_wht_tile<F: ShortFieldElement>(values: &mut [F], columns: usize) {
    row_transform_tile::<F, false>(values, columns);
}

// Fuse two rounds in registers, still reducing after EVERY add/subtract.
// The stride starts at the row width, so columns are never mixed.
fn row_transform_tile<F: ShortFieldElement, const MOBIUS: bool>(values: &mut [F], columns: usize) {
    let mut half = columns;
    while half <= values.len() / 4 {
        for block in values.chunks_exact_mut(4 * half) {
            let mut parts = block.chunks_exact_mut(half);
            F::transform4_slices::<MOBIUS>(std::array::from_fn(|_| parts.next().unwrap()));
        }
        half *= 4;
    }
    if half < values.len() {
        for block in values.chunks_exact_mut(2 * half) {
            let (left, right) = block.split_at_mut(half);
            row_butterfly::<F, MOBIUS>(left, right);
        }
    }
}

// Rayon jobs and cache tiles are different units. Keep a few coarse jobs per
// worker, and execute their independent butterflies in small cache tiles.
#[cfg(feature = "parallel")]
fn task_len(length: usize, parts: usize, tile: usize) -> usize {
    let target = length / parts / rayon::current_num_threads().saturating_mul(8);
    1usize << target.max(tile).ilog2()
}

fn row_transform_high<F: ShortFieldElement, const MOBIUS: bool>(values: &mut [F]) {
    row_transform_high_from::<F, MOBIUS>(values, WHT_TILE);
}

fn row_transform_high_from<F: ShortFieldElement, const MOBIUS: bool>(values: &mut [F], half: usize) {
    row_transform_high_until::<F, MOBIUS>(values, half, values.len());
}

fn row_transform_high_until<F: ShortFieldElement, const MOBIUS: bool>(values: &mut [F], mut half: usize, limit: usize) {
    // A four-dimension group fits in a bounded L2-sized working set. Finish
    // those dimensions locally, saving one full scan/barrier versus groups of
    // three while retaining contiguous SIMD pair ranges in each dimension.
    while half <= limit / 16 {
        fused_pair_stages::<F, MOBIUS, 16>(values, half);
        half *= 16;
    }
    if half <= limit / 8 {
        fused_pair_stages::<F, MOBIUS, 8>(values, half);
        half *= 8;
    }
    if half <= limit / 4 {
        fused_pair_stages::<F, MOBIUS, 4>(values, half);
        half *= 4;
    }
    if half < limit {
        pair_stage::<F, MOBIUS>(values, half);
    }
}

fn fused_pair_stages<F: ShortFieldElement, const MOBIUS: bool, const PARTS: usize>(
    values: &mut [F], half: usize,
) {
    debug_assert!(PARTS == 4 || PARTS == 8 || PARTS == 16);
    let cache_bytes = if PARTS == 16 { 128 * 1024 } else { 32 * 1024 };
    let cache_elements = (cache_bytes / (PARTS * core::mem::size_of::<F>().max(1))).max(1);
    let tile = 1usize << cache_elements.min(half).ilog2();
    #[cfg(feature = "parallel")]
    if rayon::current_num_threads() > 1 {
        let grain = task_len(values.len(), PARTS, tile);
        values.par_chunks_mut(PARTS * half).with_min_len((grain / half).max(1))
            .for_each(|block| {
                let mut parts = block.chunks_exact_mut(half);
                fused_pair_ranges::<F, MOBIUS, PARTS>(
                    std::array::from_fn(|_| parts.next().unwrap()), grain, tile);
            });
        return;
    }
    for block in values.chunks_exact_mut(PARTS * half) {
        let mut parts = block.chunks_exact_mut(half);
        fused_pair_ranges::<F, MOBIUS, PARTS>(
            std::array::from_fn(|_| parts.next().unwrap()), half, tile);
    }
}

// Split disjoint pair ranges on demand instead of first allocating and filling
// a descriptor Vec for every cache tile. Both halves own every dependency of
// their fused dimensions; join is the only synchronization inside this stage.
fn fused_pair_ranges<F: ShortFieldElement, const MOBIUS: bool, const PARTS: usize>(
    slices: [&mut [F]; PARTS], grain: usize, tile: usize,
) {
    #[cfg(feature = "parallel")]
    if slices[0].len() > grain {
        let middle = slices[0].len() / 2;
        let mut lower: [&mut [F]; PARTS] = std::array::from_fn(|_| -> &mut [F] { &mut [] });
        let mut upper: [&mut [F]; PARTS] = std::array::from_fn(|_| -> &mut [F] { &mut [] });
        for ((part, left), right) in slices.into_iter().zip(&mut lower).zip(&mut upper) {
            (*left, *right) = part.split_at_mut(middle);
        }
        rayon::join(
            || fused_pair_ranges::<F, MOBIUS, PARTS>(lower, grain, tile),
            || fused_pair_ranges::<F, MOBIUS, PARTS>(upper, grain, tile));
        return;
    }
    let _ = grain;
    let tiles = slices[0].len() / tile;
    let mut pieces = slices.map(|part| part.chunks_exact_mut(tile));
    for _ in 0..tiles {
        let mut ranges: [_; PARTS] = std::array::from_fn(|index| pieces[index].next().unwrap());
        let mut distance = 1;
        while distance <= PARTS / 4 {
            for block in ranges.chunks_exact_mut(4 * distance) {
                let (lower, upper) = block.split_at_mut(2 * distance);
                let (lower0, lower1) = lower.split_at_mut(distance);
                let (upper0, upper1) = upper.split_at_mut(distance);
                for (((lower0, lower1), upper0), upper1) in lower0.iter_mut()
                    .zip(lower1).zip(upper0).zip(upper1) {
                    F::transform4_slices::<MOBIUS>([lower0, lower1, upper0, upper1]);
                }
            }
            distance *= 4;
        }
        if distance < PARTS {
            for block in ranges.chunks_exact_mut(2 * distance) {
                let (lower, upper) = block.split_at_mut(distance);
                for (lower, upper) in lower.iter_mut().zip(upper) {
                    row_butterfly::<F, MOBIUS>(lower, upper);
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
pub(super) fn finish_wht_high<F: ShortFieldElement>(values: &mut [F]) {
    row_transform_high::<F, false>(values);
}

fn pair_stage<F: ShortFieldElement, const MOBIUS: bool>(values: &mut [F], half: usize) {
    debug_assert!(half.is_power_of_two());
    debug_assert_eq!(values.len() % (2 * half), 0);
    #[cfg(feature = "parallel")]
    if values.len() >= 2 * WHT_TILE && rayon::current_num_threads() > 1 {
        let cache_pairs = (32 * 1024 / (2 * core::mem::size_of::<F>())).clamp(64, 4096);
        let tile = 1usize << cache_pairs.ilog2();
        let pairs_per_task = task_len(values.len(), 2, tile);
        if half <= pairs_per_task {
            // One task contains several complete small butterflies. Adjacent
            // pair groups have no shared elements, including at distance one.
            values.par_chunks_mut(2 * pairs_per_task).for_each(|group| {
                for block in group.chunks_exact_mut(2 * half) {
                    let (left, right) = block.split_at_mut(half);
                    row_butterfly::<F, MOBIUS>(left, right);
                }
            });
        } else {
            values.par_chunks_mut(2 * half).for_each(|block| {
                let (left, right) = block.split_at_mut(half);
                fused_pair_ranges::<F, MOBIUS, 2>([left, right], pairs_per_task, tile);
            });
        }
        return;
    }
    for block in values.chunks_exact_mut(2 * half) {
        let (left, right) = block.split_at_mut(half);
        row_butterfly::<F, MOBIUS>(left, right);
    }
}

/// Boolean-to-monomial conversion along the row axis of a row-major work block.
pub(crate) fn mobius_rows<F: ShortFieldElement>(values: &mut [F], columns: usize) {
    let tile_len = WHT_TILE * columns.min(8);
    let low = |values: &mut [F]| row_transform_tile::<F, true>(values, columns);
    #[cfg(feature = "parallel")]
    {
        let grain = parallel_grain(values.len().div_ceil(tile_len));
        values.par_chunks_mut(tile_len).with_min_len(grain).for_each(low);
    }
    #[cfg(not(feature = "parallel"))]
    values.chunks_mut(tile_len).for_each(low);
    row_transform_high_from::<F, true>(values, tile_len);
}

#[inline]
fn row_butterfly<F: ShortFieldElement, const MOBIUS: bool>(left: &mut [F], right: &mut [F]) {
    if MOBIUS { F::sub_assign_slice(right, left); }
    else { F::butterfly_slice(left, right); }
}

#[cfg(all(test, feature = "parallel"))]
mod pair_tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    type F = crate::koalabear::KoalaBearExt4;

    fn scalar_stage<const MOBIUS: bool>(values: &mut [F], half: usize) {
        for block in values.chunks_exact_mut(2 * half) {
            for offset in 0..half {
                let lower = block[offset];
                let upper = block[offset + half];
                if MOBIUS {
                    block[offset + half] = upper - lower;
                } else {
                    block[offset] = lower + upper;
                    block[offset + half] = lower - upper;
                }
            }
        }
    }

    #[test]
    fn every_pair_stage_matches_scalar_with_1_6_and_48_workers() {
        let mut rng = StdRng::seed_from_u64(0x7061_6972_7461_736b);
        for threads in [1, 6, 48] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            for log_n in [8, 13, 14, 16, 17, 18] {
                let mut input: Vec<_> = (0..1 << log_n).map(|_| F::sample_uniform(&mut rng)).collect();
                input[0] = F::zero();
                input[1] = F::one();
                input[2] = -F::one();
                let mut wht = input.clone();
                let mut wht_reference = input.clone();
                let mut mobius = input.clone();
                let mut mobius_reference = input.clone();
                let mut half = 1;
                while half < input.len() {
                    pool.install(|| pair_stage::<F, false>(&mut wht, half));
                    scalar_stage::<false>(&mut wht_reference, half);
                    assert_eq!(wht, wht_reference, "WHT threads={threads} log_n={log_n} half={half}");
                    pool.install(|| pair_stage::<F, true>(&mut mobius, half));
                    scalar_stage::<true>(&mut mobius_reference, half);
                    assert_eq!(mobius, mobius_reference, "Mobius threads={threads} log_n={log_n} half={half}");
                    half *= 2;
                }
                pool.install(|| short_wht_in_place(&mut input)).unwrap();
                assert_eq!(input, wht_reference);
            }
        }
    }

}
