//! Cache-local high-to-low WHT schedule adapted from Brakefold's row encoder.
//! Field arithmetic and canonical codeword order are unchanged.
use super::*;

fn high_to_low<F: ShortFieldElement>(values: &mut [F], tile: usize) {
    let mut block = values.len();
    while block > tile {
        let dimensions = (block / tile).ilog2().min(4);
        match dimensions {
            4 => fused_pair_stages::<F, false, 16>(values, block / 16),
            3 => fused_pair_stages::<F, false, 8>(values, block / 8),
            2 => fused_pair_stages::<F, false, 4>(values, block / 4),
            1 => pair_stage::<F, false>(values, block / 2),
            _ => unreachable!(),
        }
        block >>= dimensions;
    }
}

impl<B: ShortBaseField> ShortQaCode<B> {
    pub(super) fn encode_base_rows_local<const PROFILE: bool>(
        &self, output: &mut [B], columns: usize, tile_len: usize,
        recorder: &mut EncodeRecorder<PROFILE>,
    ) {
        let (message, spectrum) = output.split_at_mut(self.message_len * columns);
        let tile = tile_len.min(message.len());
        recorder.measure(EncodeStage::CopyWht, message.len(), || {
            #[cfg(feature = "parallel")]
            spectrum.par_chunks_mut(tile).zip(message.par_chunks(tile))
                .for_each(|(dst, src)| dst.copy_from_slice(src));
            #[cfg(not(feature = "parallel"))]
            spectrum.copy_from_slice(message);
            high_to_low(spectrum, tile);
            // Finish the low dimensions and apply the diagonal before evicting
            // the tile. WHT dimensions commute; the diagonal stays between WHTs.
            let finish = |(index, values): (usize, &mut [B])| {
                row_wht_tile(values, columns);
                let first = index * tile / columns;
                let alpha = &self.alphas[1][first..first + values.len() / columns];
                if columns == 1 {
                    match &self.prepared_parity {
                        Some(prepared) => B::mul_assign_prepared_slice(values, alpha, prepared, first),
                        None => B::mul_assign_slice(values, alpha),
                    }
                } else {
                    B::mul_assign_rows(values, alpha, columns, self.prepared_parity.as_ref(), first);
                }
            };
            #[cfg(feature = "parallel")]
            spectrum.par_chunks_mut(tile).enumerate().for_each(finish);
            #[cfg(not(feature = "parallel"))]
            spectrum.chunks_mut(tile).enumerate().for_each(finish);
        });
        recorder.measure(EncodeStage::MultiplyWht, spectrum.len(), || {
            high_to_low(spectrum, tile);
            #[cfg(feature = "parallel")]
            spectrum.par_chunks_mut(tile).for_each(|values| row_wht_tile(values, columns));
            #[cfg(not(feature = "parallel"))]
            spectrum.chunks_mut(tile).for_each(|values| row_wht_tile(values, columns));
        });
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
        code.encode_base_rows_local(&mut output, columns, WHT_TILE * columns.min(8),
            &mut EncodeRecorder::<false>::default());
        assert_eq!(&output[..input.len()], &input);
        assert_eq!(&output[input.len()..], &expected,
            "n={n} columns={columns} prepared={prepared}");
    }

    #[test]
    fn fused_wht_diagonal_wht_matches_scalar() {
        for log_n in [6, 7, 9, 12, 16, 17] {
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
