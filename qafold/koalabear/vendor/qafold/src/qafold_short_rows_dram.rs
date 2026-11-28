//! Bounded-scratch fusion of the two WHTs around the diagonal multiplier.
use super::*;

const PARTS: usize = 64;

impl<B: ShortBaseField> ShortQaCode<B> {
    pub(super) fn encode_base_rows_dram<const PROFILE: bool>(
        &self, output: &mut [B], columns: usize, tile_len: usize,
        recorder: &mut EncodeRecorder<PROFILE>,
    ) {
        let (message, spectrum) = output.split_at_mut(self.message_len * columns);
        let part_len = spectrum.len() / PARTS;
        let local_len = tile_len.min(part_len);
        #[cfg(feature = "parallel")]
        let local_grain = parallel_grain(spectrum.len() / local_len);
        // H = H_low H_high, with disjoint row-bit dimensions. Thus
        // H D H = H_low (H_high D H_high) H_low. D is never commuted
        // through a transform. No normalization or field representation changes.
        recorder.measure(EncodeStage::CopyWht, message.len(), || {
            let copy = |(target, input): (&mut [B], &[B])| {
                target.copy_from_slice(input);
                row_wht_tile(target, columns);
            };
            #[cfg(feature = "parallel")]
            spectrum.par_chunks_mut(local_len).zip(message.par_chunks(local_len))
                .with_min_len(local_grain).for_each(copy);
            #[cfg(not(feature = "parallel"))]
            spectrum.chunks_mut(local_len).zip(message.chunks(local_len)).for_each(copy);
            row_transform_high_until::<B, false>(spectrum, local_len, part_len);
        });
        recorder.measure(EncodeStage::MultiplyWht, spectrum.len(), || {
            // 128 KiB payload plus one cache line between stripes. Padding
            // prevents the 64 scratch stripes sharing a power-of-two stride.
            let elements = (128 * 1024 / (PARTS * core::mem::size_of::<B>())).max(columns);
            let tile = (1usize << elements.ilog2()).min(part_len);
            #[cfg(feature = "parallel")]
            let grain = task_len(spectrum.len(), PARTS, tile);
            #[cfg(not(feature = "parallel"))]
            let grain = part_len;
            let mut parts = spectrum.chunks_exact_mut(part_len);
            sandwich_ranges(self, std::array::from_fn(|_| parts.next().unwrap()),
                columns, part_len, 0, grain, tile);
            // The second WHT executes its high dimensions FIRST; the remaining
            // low dimensions stay independent in each original contiguous part.
            let low = |values: &mut [B]| row_wht_tile(values, columns);
            #[cfg(feature = "parallel")]
            spectrum.par_chunks_mut(local_len)
                .with_min_len(local_grain).for_each(low);
            #[cfg(not(feature = "parallel"))]
            spectrum.chunks_mut(local_len).for_each(low);
            row_transform_high_until::<B, false>(spectrum, local_len, part_len);
        });
    }
}

fn sandwich_ranges<B: ShortBaseField>(
    code: &ShortQaCode<B>, mut slices: [&mut [B]; PARTS], columns: usize,
    part_len: usize, offset: usize, grain: usize, tile: usize,
) {
    #[cfg(feature = "parallel")]
    if slices[0].len() > grain {
        let middle = slices[0].len() / 2;
        let mut lower: [&mut [B]; PARTS] = std::array::from_fn(|_| -> &mut [B] { &mut [] });
        let mut upper: [&mut [B]; PARTS] = std::array::from_fn(|_| -> &mut [B] { &mut [] });
        for ((part, left), right) in slices.into_iter().zip(&mut lower).zip(&mut upper) {
            (*left, *right) = part.split_at_mut(middle);
        }
        rayon::join(
            || sandwich_ranges(code, lower, columns, part_len, offset, grain, tile),
            || sandwich_ranges(code, upper, columns, part_len, offset + middle, grain, tile));
        return;
    }
    let _ = grain;
    let length = slices[0].len();
    let padding = (64 / core::mem::size_of::<B>()).max(1);
    let stride = tile + padding;
    // One allocation per coarse leaf job, reused across all of its stripes.
    let mut scratch = vec![B::zero(); PARTS * stride];
    for start in (0..length).step_by(tile) {
        for (part, target) in slices.iter().zip(scratch.chunks_exact_mut(stride)) {
            target[..tile].copy_from_slice(&part[start..start + tile]);
        }
        scratch_wht(&mut scratch, stride, tile);
        for (index, values) in scratch.chunks_exact_mut(stride).enumerate() {
            let first_row = (index * part_len + offset + start) / columns;
            let alpha = &code.alphas[1][first_row..first_row + tile / columns];
            if columns == 1 {
                match &code.prepared_parity {
                    Some(prepared) => B::mul_assign_prepared_slice(&mut values[..tile], alpha, prepared, first_row),
                    None => B::mul_assign_slice(&mut values[..tile], alpha),
                }
            } else {
                B::mul_assign_rows(&mut values[..tile], alpha, columns,
                    code.prepared_parity.as_ref(), first_row);
            }
        }
        scratch_wht(&mut scratch, stride, tile);
        for (part, source) in slices.iter_mut().zip(scratch.chunks_exact(stride)) {
            part[start..start + tile].copy_from_slice(&source[..tile]);
        }
    }
}

fn scratch_wht<F: ShortFieldElement>(scratch: &mut [F], stride: usize, tile: usize) {
    let mut distance = 1;
    while distance < PARTS {
        for block in scratch.chunks_exact_mut(4 * distance * stride) {
            let mut parts = block.chunks_exact_mut(distance * stride);
            let [a, b, c, d] = std::array::from_fn(|_| parts.next().unwrap());
            for (((a, b), c), d) in a.chunks_exact_mut(stride).zip(b.chunks_exact_mut(stride))
                .zip(c.chunks_exact_mut(stride)).zip(d.chunks_exact_mut(stride)) {
                F::transform4_slices::<false>([&mut a[..tile], &mut b[..tile], &mut c[..tile], &mut d[..tile]]);
            }
        }
        distance *= 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    type F = crate::koalabear::KoalaBearExt4;

    // Independent scalar oracle: no production WHT/multiplication helper.
    fn scalar_rows(values: &mut [F], columns: usize) {
        let mut half = columns;
        while half < values.len() {
            for block in values.chunks_exact_mut(2 * half) {
                for offset in 0..half {
                    let lower = block[offset];
                    let upper = block[offset + half];
                    block[offset] = lower + upper;
                    block[offset + half] = lower - upper;
                }
            }
            half *= 2;
        }
    }

    fn check(log_n: usize, columns: usize, prepared: bool) {
        let n = 1 << log_n;
        let mut code = ShortQaCode::<F>::sample_systematic(n, 2, [73; 32]).unwrap();
        if !prepared { code.prepared_parity = None; }
        let mut rng = StdRng::seed_from_u64(0x6472616d + log_n as u64);
        let mut input: Vec<F> = (0..n * columns).map(|_| F::sample_uniform(&mut rng)).collect();
        input[0] = F::zero(); input[1] = -F::one();
        let mut expected = input.clone();
        scalar_rows(&mut expected, columns);
        for (row, values) in expected.chunks_exact_mut(columns).enumerate() {
            for value in values { *value *= code.alphas[1][row]; }
        }
        scalar_rows(&mut expected, columns);
        let mut output = input.clone(); output.resize(2 * input.len(), F::zero());
        code.encode_base_rows_dram(&mut output, columns, WHT_TILE * columns.min(8),
            &mut EncodeRecorder::<false>::default());
        assert_eq!(&output[..input.len()], &input);
        assert_eq!(&output[input.len()..], &expected,
            "n={n} columns={columns} prepared={prepared}");
    }

    #[test]
    fn fused_wht_diagonal_wht_matches_scalar() {
        for log_n in [6, 7, 9, 12, 16] {
            for columns in [1, 2, 8] { check(log_n, columns, true); }
        }
        check(12, 8, false);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn fused_wht_diagonal_wht_with_1_6_and_48_workers() {
        for threads in [1, 6, 48] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
                .install(|| check(16, 8, true));
        }
    }
}
