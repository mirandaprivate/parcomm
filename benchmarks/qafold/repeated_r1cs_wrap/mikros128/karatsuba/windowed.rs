//! Fixed-size Gao–Mateer domain tables for the v11 prover.
use binius_field::{Field, Ghash128b as F};
use binius_math::{
    BinarySubspace,
    ntt::{DomainContext, domain_context::GaoMateerOnTheFly},
};

// With a Gao–Mateer basis, twiddle(layer, block) is the subset-XOR
// selected by block from beta_1, beta_2, ... . All layers use the same
// prefix. Expanding all 2^(log_domain_size - 1) entries would consume
// 8 GiB at log 30. Expand four byte windows instead (16 KiB total).
#[derive(Debug)]
pub(crate) struct WindowedDomain {
    basis: GaoMateerOnTheFly<F>,
    windows: Box<[[F; 256]; 4]>,
}

impl WindowedDomain {
    pub(crate) fn generate(log_domain_size: usize) -> Self {
        let basis = GaoMateerOnTheFly::<F>::generate(log_domain_size);
        let space = basis.subspace(log_domain_size);
        let mut windows = Box::new([[F::ZERO; 256]; 4]);
        for (window, bits) in windows
            .iter_mut()
            .zip(space.basis().get(1..).unwrap_or_default().chunks(8))
        {
            for (bit, &beta) in bits.iter().enumerate() {
                let offset = 1 << bit;
                for j in 0..offset {
                    window[offset + j] = window[j] + beta;
                }
            }
        }
        Self { basis, windows }
    }
}

impl DomainContext for WindowedDomain {
    type Field = F;

    fn log_domain_size(&self) -> usize {
        self.basis.log_domain_size()
    }

    fn subspace(&self, i: usize) -> BinarySubspace<F> {
        self.basis.subspace(i)
    }

    #[inline]
    fn twiddle(&self, layer: usize, block: usize) -> F {
        debug_assert!(
            layer < self.log_domain_size()
                && (layer >= usize::BITS as usize || block < 1usize << layer)
        );
        if block > u32::MAX as usize {
            return self.basis.twiddle(layer, block);
        }
        let [lo, mid0, mid1, hi] = (block as u32).to_le_bytes();
        self.windows[0][lo as usize]
            + self.windows[1][mid0 as usize]
            + self.windows[2][mid1 as usize]
            + self.windows[3][hi as usize]
    }

    fn iter_twiddles(&self, layer: usize, log_step_by: usize) -> impl Iterator<Item = F> + '_ {
        WindowIter {
            domain: self,
            layer,
            step: log_step_by,
            range: 0..(1 << (layer - log_step_by)),
        }
    }
}

// NTT tiles skip directly to their starting block. A plain (start..end).map(f)
// runs the map closure on every skipped index, causing quadratic work.
struct WindowIter<'a> {
    domain: &'a WindowedDomain,
    layer: usize,
    step: usize,
    range: std::ops::Range<usize>,
}

impl Iterator for WindowIter<'_> {
    type Item = F;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.nth(0)
    }
    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        Some(
            self.domain
                .twiddle(self.layer, self.range.nth(n)? << self.step),
        )
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.range.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_field::arch::OptimalPackedB128 as Packed;
    use binius_math::{FieldBuffer, ntt::NeighborsLastMultiThread};

    #[test]
    fn byte_windows_match_direct_twiddles_including_tile_skips() {
        let log = (usize::BITS as usize - 1).min(36);
        let old = GaoMateerOnTheFly::<F>::generate(log);
        let new = WindowedDomain::generate(log);
        for layer in 0..log {
            assert_eq!(old.subspace(layer), new.subspace(layer));
            for step in 0..=layer {
                let count = 1usize << (layer - step);
                for start in [0, count / 3, count.saturating_sub(7), count] {
                    let expected = old.iter_twiddles(layer, step).skip(start).take(13);
                    assert!(
                        new.iter_twiddles(layer, step)
                            .skip(start)
                            .take(13)
                            .eq(expected)
                    );
                }
            }
        }
        assert_eq!(old.subspace(log), new.subspace(log));
    }

    #[test]
    fn encoded_words_and_fri_folds_match_on_the_fly() {
        use binius_iop::fri::fold::fold_chunk;
        use binius_math::ntt::AdditiveNTT;

        let old = NeighborsLastMultiThread::new(GaoMateerOnTheFly::<F>::generate(30), 2);
        let new = NeighborsLastMultiThread::new(WindowedDomain::generate(30), 2);
        let mut expected = FieldBuffer::<Packed>::zeros(17);
        for i in 0..1usize << 17 {
            expected.set(i, F::new((i as u128 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
        }
        let mut actual = expected.clone();
        // The rate-1/2 masked encoder skips one layer at each end.
        old.forward_transform(expected.as_mut_view(), 1, 1);
        new.forward_transform(actual.as_mut_view(), 1, 1);
        assert_eq!(actual, expected);

        let challenges = std::array::from_fn::<_, 6, _>(|i| F::new(i as u128 + 7));
        for block in [0, 17, 65535, 1234567, (1 << 24) - 1] {
            let mut a = std::array::from_fn::<_, 64, _>(|i| F::new(i as u128 + 101));
            let mut b = a;
            assert_eq!(
                fold_chunk(&old, 30, block, &mut a, &challenges),
                fold_chunk(&new, 30, block, &mut b, &challenges)
            );
            assert_eq!(a, b);
        }
    }
}
