//! Compact, signed interleaved inputs. The prefix is a prover-local slice,
//! never a transcript field. Empty columns still have responses and challenges.
use super::*;
use crate::qafold_short_pc::TopProducts;

type Digit = i16;
const PRIME: i64 = 2130706433;
const NONRESIDUE: i64 = 3; // X^LANES = NONRESIDUE
const TILE: usize = 1024;
type Acc = [i64; LANES];
type Matrix = [[i32; LANES]; LANES];

#[inline]
fn embed(x: Digit) -> B {
    let x = i32::from(x);
    B::from_u64((x + ((x >> 31) & PRIME as i32)) as u64)
}

#[inline]
fn reduce(x: i64) -> B {
    B::from_u64(x.rem_euclid(PRIME) as u64)
}

// Precompute multiplication by a fixed column scalar in the polynomial
// basis. Products with the signed input then need no per-lane reduction.
fn multiplier(weight: F) -> Matrix {
    let w = weight.coefficients().map(|x| x.to_canonical_u64() as i64);
    std::array::from_fn(|j| {
        std::array::from_fn(|k| {
            if k >= j {
                w[k - j] as i32
            } else {
                (w[LANES + k - j] * NONRESIDUE % PRIME) as i32
            }
        })
    })
}

#[derive(Clone, Copy)]
pub(super) struct SignedRows<'a> {
    full: &'a [[Digit; LANES]],
    last: Option<[Digit; LANES]>,
    rows: usize,
    columns: usize,
    active: usize,
}

impl<'a> SignedRows<'a> {
    pub(super) fn new(pcs: &InterleavedPcs, input: &'a [Digit]) -> Result<Self, Error> {
        if input.len() > 1usize << pcs.inner.log_n {
            return Err(Error::EncodingError);
        }
        let (full, tail) = input.as_chunks::<LANES>();
        let last = (!tail.is_empty()).then(|| {
            let mut padded = [0; LANES];
            padded[..tail.len()].copy_from_slice(tail);
            padded
        });
        Ok(Self {
            full,
            last,
            rows: pcs.rows(),
            columns: pcs.columns,
            active: input.len().div_ceil(pcs.rows() * LANES),
        })
    }

    // Slice the contiguous part once. Only one tile in the whole matrix
    // can have a partial element. Callers handle implicit zeros separately.
    #[inline(always)]
    fn visit(self, start: usize, len: usize, mut f: impl FnMut(usize, &[Digit; LANES])) -> usize {
        if start > self.full.len() {
            return 0;
        }
        let n = len.min(self.full.len() - start);
        for (i, digits) in self.full[start..start + n].iter().enumerate() {
            f(i, digits);
        }
        if n < len {
            if let Some(digits) = &self.last {
                f(n, digits);
                return n + 1;
            }
        }
        n
    }

    pub(super) fn row_block(self, first: usize, width: usize, out: &mut [F]) -> Result<(), Error> {
        if !width.is_power_of_two()
            || first
                .checked_add(width)
                .is_none_or(|end| end > self.columns)
            || out.len() != self.rows * width
        {
            return Err(Error::EncodingError);
        }
        let fill = |(tile, output): (usize, &mut [F])| {
            let n = output.len() / width;
            for offset in 0..width {
                let start = (first + offset) * self.rows + tile * (4096 / width);
                let used = self.visit(start, n, |i, digits| {
                    output[i * width + offset] = F::from_coefficients(digits.map(embed));
                });
                // Reused codeword workspace can contain the previous batch.
                for row in used..n {
                    output[row * width + offset] = F::zero();
                }
            }
        };
        #[cfg(feature = "parallel")]
        out.par_chunks_mut(4096).enumerate().for_each(fill);
        #[cfg(not(feature = "parallel"))]
        out.chunks_mut(4096).enumerate().for_each(fill);
        if !crate::qafold_short::is_zero_slice(out) {
            crate::qafold_short::mobius_rows(out, width);
        }
        Ok(())
    }

    // Project one row tile against every live column before evicting its
    // weights. A tile contributes <= 1024 * 2^15 * (p-1) < 2^56 per lane.
    pub(super) fn project(self, weights: &[F]) -> Vec<[F; LANES]> {
        debug_assert_eq!(weights.len(), self.rows);
        let init = || vec![[F::zero(); LANES]; self.active];
        let accumulate = |mut sums: Vec<[F; LANES]>, (tile, weights): (usize, &[F])| {
            for (column, total) in sums.iter_mut().enumerate() {
                let mut raw = [[0i64; LANES]; LANES];
                self.visit(
                    column * self.rows + tile * TILE,
                    weights.len(),
                    |i, digits| {
                        let coeff = weights[i].coefficients();
                        for (dst, &digit) in raw.iter_mut().zip(digits) {
                            for (x, w) in dst.iter_mut().zip(coeff) {
                                *x += i64::from(digit) * w.to_canonical_u64() as i64;
                            }
                        }
                    },
                );
                for (sum, partial) in total.iter_mut().zip(raw) {
                    *sum += F::from_coefficients(partial.map(reduce));
                }
            }
            sums
        };
        #[cfg(feature = "parallel")]
        let mut sums = weights
            .par_chunks(TILE)
            .enumerate()
            .fold(init, accumulate)
            .reduce(init, |mut left, right| {
                for (a, b) in left.iter_mut().zip(right) {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                }
                left
            });
        #[cfg(not(feature = "parallel"))]
        let mut sums = weights.chunks(TILE).enumerate().fold(init(), accumulate);
        sums.resize(self.columns, [F::zero(); LANES]);
        sums
    }

    // Reconstruction and Freivalds have exactly the same signed matrix
    // product with different scalar vectors. 128 columns * 8 digits * 2^15
    // * (p-1) < 2^56, even with every digit at its signed minimum.
    pub(super) fn fold(self, weights: &[F]) -> Vec<F> {
        debug_assert_eq!(weights.len(), self.columns);
        let coeffs: Vec<_> = weights[..self.active]
            .iter()
            .copied()
            .map(multiplier)
            .collect();
        let fill = |raw: &mut Vec<Acc>, (tile, out): (usize, &mut [F])| {
            let raw = &mut raw[..out.len()];
            raw.fill([0; LANES]);
            for (column, matrix) in coeffs.iter().enumerate() {
                self.visit(column * self.rows + tile * TILE, out.len(), |i, digits| {
                    let dst = &mut raw[i];
                    for (row, &digit) in matrix.iter().zip(digits) {
                        for (x, &w) in dst.iter_mut().zip(row) {
                            *x += i64::from(digit) * i64::from(w);
                        }
                    }
                });
            }
            for (target, sums) in out.iter_mut().zip(raw) {
                *target = F::from_coefficients(sums.map(reduce));
            }
        };
        let mut out = crate::qafold_short_pc::zeroed_field_vec::<F>(self.rows);
        let scratch = || vec![[0i64; LANES]; self.rows.min(TILE)];
        #[cfg(feature = "parallel")]
        out.par_chunks_mut(TILE)
            .enumerate()
            .for_each_init(scratch, fill);
        #[cfg(not(feature = "parallel"))]
        {
            let mut raw = scratch();
            out.chunks_mut(TILE)
                .enumerate()
                .for_each(|tile| fill(&mut raw, tile));
        }
        out
    }
}

impl TopProducts<F> for SignedRows<'_> {
    fn active_columns(&self, columns: usize) -> usize {
        debug_assert_eq!(columns, self.columns);
        self.active
    }
    fn opening_vector(&self, weights: &[F], columns: usize) -> Result<Vec<F>, Error> {
        if weights.len() != self.rows || columns != self.columns {
            return Err(Error::EncodingError);
        }
        let basis = basis();
        // Combine the first (unconjugated) image only. No full-column buffer.
        Ok(self
            .project(weights)
            .iter()
            .map(|lanes| {
                lanes
                    .iter()
                    .zip(&basis)
                    .fold(F::zero(), |s, (&x, &b)| s + x * b)
            })
            .collect())
    }
    fn freivalds_fold(&self, rows: usize, weights: &[F]) -> Result<Vec<F>, Error> {
        if rows != self.rows || weights.len() != self.columns {
            return Err(Error::EncodingError);
        }
        Ok(self.fold(weights))
    }
}
