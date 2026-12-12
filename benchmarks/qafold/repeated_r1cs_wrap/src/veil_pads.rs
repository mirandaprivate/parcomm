//! VEIL affine reduction and one-oracle terminal sumcheck over GF(2^128).
//!
//! These are algebraic building blocks. The caller still needs a hiding pad
//! commitment before the first message, a shielded PCS opening tied to the
//! masked terminal, and a ZK argument for the pad claim and non-affine checks.
//! All challenges must be bound to this oracle and the preceding transcript.
//! Private consistency checks below are not public verification.

use anyhow::{Result, ensure};
use binius_field::{Field, Ghash128b as F};
use rand08::{CryptoRng, RngCore};

/// Independent field elements for interactive verifier coins or prover pads.
/// A noninteractive verifier must instead replay the transcript challenges.
pub fn sample_fields(count: usize, rng: &mut (impl RngCore + CryptoRng)) -> Vec<F> {
    (0..count)
        .map(|_| {
            let mut bytes = [0; 16];
            rng.fill_bytes(&mut bytes);
            F::new(u128::from_le_bytes(bytes))
        })
        .collect()
}

/// Prover-only, single-use random tape. Sample afresh per oracle, even for
/// identical public points. Never serialize the tape into the proof.
pub struct PadTape {
    pads: Vec<F>,
    next: usize,
}

impl PadTape {
    pub fn sample(len: usize, rng: &mut (impl RngCore + CryptoRng)) -> Result<Self> {
        ensure!(len > 0, "empty pad tape");
        Ok(Self {
            pads: sample_fields(len, rng),
            next: 0,
        })
    }

    pub fn mask_next(&mut self, value: F) -> Result<F> {
        ensure!(self.next < self.pads.len(), "exhausted pad tape");
        let masked = value + self.pads[self.next];
        self.next += 1;
        Ok(masked)
    }
}

pub struct AffineRow {
    pub terms: Vec<(usize, F)>,
    pub rhs: F,
}

pub struct SparseAffine {
    columns: usize,
    rows: Vec<AffineRow>,
}

/// Public inner-product statement against the committed private pads.
pub struct PadClaim {
    pub weights: Vec<F>,
    pub rhs: F,
}

impl PadClaim {
    /// Local prover sanity check. A verifier must check the ZK argument.
    pub fn check_private(&self, tape: &PadTape) -> Result<()> {
        ensure!(
            self.weights.len() == tape.next && tape.next == tape.pads.len(),
            "incomplete or mismatched pad tape"
        );
        let lhs = self
            .weights
            .iter()
            .zip(&tape.pads)
            .fold(F::ZERO, |acc, (&weight, &pad)| acc + weight * pad);
        ensure!(lhs == self.rhs, "affine consistency failure");
        Ok(())
    }
}

impl SparseAffine {
    pub fn new(columns: usize, rows: Vec<AffineRow>) -> Result<Self> {
        ensure!(columns > 0 && !rows.is_empty(), "empty relation");
        ensure!(
            rows.iter()
                .flat_map(|row| &row.terms)
                .all(|&(j, _)| j < columns),
            "column outside message tape"
        );
        Ok(Self { columns, rows })
    }

    /// Sample independent rho entries only after fixing L, d and all masked
    /// messages. Scatter-add also handles duplicate column indices.
    pub fn reduce(&self, masked: &[F], rho: &[F]) -> Result<PadClaim> {
        ensure!(
            masked.len() == self.columns && rho.len() == self.rows.len(),
            "affine dimensions disagree"
        );
        let mut weights = vec![F::ZERO; self.columns];
        let mut rhs = F::ZERO;
        for (row, &coin) in self.rows.iter().zip(rho) {
            rhs += coin * row.rhs;
            for &(j, coeff) in &row.terms {
                weights[j] += coin * coeff;
            }
        }
        // Subtraction equals addition in characteristic two.
        for (&weight, &message) in weights.iter().zip(masked) {
            rhs += weight * message;
        }
        Ok(PadClaim { weights, rhs })
    }
}

/// Public points and mixing coefficients for a single fixed oracle.
/// Coordinate zero is the least significant Boolean index bit.
pub struct MleBatch {
    points: Vec<Vec<F>>,
    mix: Vec<F>,
    dim: usize,
}

/// Only blinded coefficients (in ascending degree) and a blinded opening.
/// The verifier independently derives the final point from the transcript.
pub struct MaskedSumcheck {
    pub rounds: Vec<[F; 3]>,
    pub opening: F,
}

impl MleBatch {
    /// Draw mix after binding the oracle, public points and masked claims.
    pub fn new(points: Vec<Vec<F>>, mix: Vec<F>) -> Result<Self> {
        ensure!(
            !points.is_empty() && points.len() == mix.len(),
            "invalid MLE batch"
        );
        let dim = points[0].len();
        ensure!(
            dim < usize::BITS as usize && points.iter().all(|x| x.len() == dim),
            "inconsistent MLE dimensions"
        );
        Ok(Self { points, mix, dim })
    }

    /// Public evaluation of the weighted equality polynomial. No table
    /// expansion is needed on the verifier side.
    pub fn weight_at(&self, point: &[F]) -> Result<F> {
        ensure!(point.len() == self.dim, "wrong evaluation dimension");
        Ok(self
            .points
            .iter()
            .zip(&self.mix)
            .fold(F::ZERO, |acc, (x, &weight)| {
                acc + x
                    .iter()
                    .zip(point)
                    .fold(weight, |v, (&s, &t)| v * (F::ONE + s + t))
            }))
    }

    fn weight_table(&self) -> Vec<F> {
        // Split on high bits, then expand the contiguous low bits in cache.
        // This needs only one oracle-sized table plus 16 KiB of scratch.
        fn add_eq(table: &mut [F], x: &[F], weight: F, scratch: &mut [F]) {
            if table.len() > scratch.len() {
                let (coord, rest) = x.split_last().unwrap();
                let (low, high) = table.split_at_mut(table.len() / 2);
                let upper = weight * *coord;
                add_eq(low, rest, weight + upper, scratch);
                add_eq(high, rest, upper, scratch);
                return;
            }
            scratch[0] = weight;
            for (level, &coord) in x.iter().enumerate() {
                let size = 1 << level;
                for j in 0..size {
                    let upper = scratch[j] * coord;
                    scratch[j + size] = upper;
                    scratch[j] += upper;
                }
            }
            for (sum, &term) in table.iter_mut().zip(scratch.iter()) {
                *sum += term;
            }
        }
        let mut table = vec![F::ZERO; 1 << self.dim];
        let mut scratch = vec![F::ZERO; table.len().min(1024)];
        for (x, &weight) in self.points.iter().zip(&self.mix) {
            add_eq(&mut table, x, weight, &mut scratch);
        }
        table
    }

    /// Reserve k + 3*dim + 1 pads before interaction. The caller has already
    /// masked the first k original claims in order. Each callback absorbs
    /// the masked round before returning a fresh public challenge.
    pub fn prove(
        &self,
        mut oracle: Vec<F>,
        tape: &mut PadTape,
        mut next_challenge: impl FnMut(usize, &[F; 3]) -> F,
    ) -> Result<MaskedSumcheck> {
        ensure!(oracle.len() == 1usize << self.dim, "wrong oracle length");
        ensure!(
            tape.next == self.mix.len() && tape.pads.len() == tape.next + 3 * self.dim + 1,
            "invalid sumcheck tape layout"
        );
        let mut weights = self.weight_table();
        let mut rounds = Vec::with_capacity(self.dim);
        for level in 0..self.dim {
            let mut coeff = [F::ZERO; 3];
            let n = oracle.len() / 2;
            for j in 0..n {
                let x = oracle[2 * j];
                let y = weights[2 * j];
                let high_x = oracle[2 * j + 1];
                let high_y = weights[2 * j + 1];
                coeff[0] += x * y;
                coeff[1] += high_x * high_y;
                coeff[2] += (x + high_x) * (y + high_y);
            }
            // The second accumulator holds g(1). Recover the linear
            // coefficient after the loop, using three products per pair.
            coeff[1] = coeff[1] + coeff[0] + coeff[2];
            let masked = [
                tape.mask_next(coeff[0])?,
                tape.mask_next(coeff[1])?,
                tape.mask_next(coeff[2])?,
            ];
            let t = next_challenge(level, &masked);
            rounds.push(masked);
            for values in [&mut oracle, &mut weights] {
                for j in 0..n {
                    let low = values[2 * j];
                    values[j] = low + t * (low + values[2 * j + 1]);
                }
                values.truncate(n);
            }
        }
        Ok(MaskedSumcheck {
            rounds,
            opening: tape.mask_next(oracle[0])?,
        })
    }

    /// Build all round equations including g_last(t) = W(t) * f(t).
    /// W is public, so this remains affine even if W(t) vanishes.
    pub fn checks(&self, point: &[F]) -> Result<SparseAffine> {
        let final_weight = self.weight_at(point)?;
        let k = self.mix.len();
        let mut rows = Vec::with_capacity(self.dim + 1);
        let mut terms: Vec<_> = self.mix.iter().copied().enumerate().collect();
        for (level, &t) in point.iter().enumerate() {
            let base = k + 3 * level;
            // g(0) + g(1) = c1 + c2 in GF(2^128).
            terms.extend([(base + 1, F::ONE), (base + 2, F::ONE)]);
            rows.push(AffineRow {
                terms,
                rhs: F::ZERO,
            });
            terms = vec![(base, F::ONE), (base + 1, t), (base + 2, t * t)];
        }
        let last = k + 3 * self.dim;
        terms.push((last, final_weight));
        rows.push(AffineRow {
            terms,
            rhs: F::ZERO,
        });
        SparseAffine::new(last + 1, rows)
    }

    /// The verifier passes its own challenges, including dim + 1 independent
    /// rho elements sampled after absorbing the masked terminal opening.
    pub fn reduce(
        &self,
        masked_claims: &[F],
        proof: &MaskedSumcheck,
        point: &[F],
        rho: &[F],
    ) -> Result<PadClaim> {
        ensure!(
            masked_claims.len() == self.mix.len() && proof.rounds.len() == self.dim,
            "wrong masked transcript length"
        );
        let mut masked = masked_claims.to_vec();
        masked.extend(proof.rounds.iter().flatten().copied());
        masked.push(proof.opening);
        self.checks(point)?.reduce(&masked, rho)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand08::{SeedableRng, rngs::StdRng};

    #[test]
    fn sparse_affine_handles_constants_duplicates_and_consumption() {
        let mut rng = StdRng::seed_from_u64(143);
        let mut tape = PadTape::sample(2, &mut rng).unwrap();
        let x = F::new(35);
        let y = F::new(713);
        let coeff = F::new(21);
        let relation = SparseAffine::new(
            2,
            vec![AffineRow {
                terms: vec![(0, coeff), (1, F::ONE), (0, F::ONE)],
                rhs: coeff * x + y + x,
            }],
        )
        .unwrap();
        let first = tape.mask_next(x).unwrap();
        let rho = [F::ONE];
        let partial = relation.reduce(&[first, F::ZERO], &rho).unwrap();
        assert!(partial.check_private(&tape).is_err());
        let second = tape.mask_next(y).unwrap();
        let mut masked = [first, second];
        assert!(tape.mask_next(x).is_err());
        let claim = relation.reduce(&masked, &rho).unwrap();
        assert_eq!(claim.weights, vec![coeff + F::ONE, F::ONE]);
        claim.check_private(&tape).unwrap();
        masked[1] += F::ONE;
        assert!(
            relation
                .reduce(&masked, &rho)
                .unwrap()
                .check_private(&tape)
                .is_err()
        );
        assert!(relation.reduce(&masked, &[]).is_err());
        assert!(relation.reduce(&masked[..1], &rho).is_err());
        assert!(
            SparseAffine::new(
                2,
                vec![AffineRow {
                    terms: vec![(2, F::ONE)],
                    rhs: F::ZERO,
                }]
            )
            .is_err()
        );
    }

    fn eval(table: &[F], point: &[F]) -> F {
        table
            .iter()
            .enumerate()
            .fold(F::ZERO, |sum, (index, &value)| {
                sum + point.iter().enumerate().fold(value, |v, (level, &coord)| {
                    v * if (index >> level) & 1 == 1 {
                        coord
                    } else {
                        F::ONE + coord
                    }
                })
            })
    }

    #[test]
    fn tiled_weights_match_public_polynomial_across_tile_boundaries() {
        let mut rng = StdRng::seed_from_u64(22);
        let points = vec![sample_fields(12, &mut rng), sample_fields(12, &mut rng)];
        let batch = MleBatch::new(points, sample_fields(2, &mut rng)).unwrap();
        let point = sample_fields(12, &mut rng);
        assert_eq!(
            batch.weight_at(&point).unwrap(),
            eval(&batch.weight_table(), &point)
        );
    }

    #[test]
    fn one_oracle_masked_sumcheck_and_tampering() {
        let mut rng = StdRng::seed_from_u64(81);
        let oracle = sample_fields(8, &mut rng);
        let points = vec![vec![F::ONE, F::ZERO, F::ONE], sample_fields(3, &mut rng)];
        let mut tape = PadTape::sample(2 + 3 * 3 + 1, &mut rng).unwrap();
        let mut claims: Vec<_> = points
            .iter()
            .map(|point| tape.mask_next(eval(&oracle, point)).unwrap())
            .collect();
        let batch = MleBatch::new(points, sample_fields(2, &mut rng)).unwrap();
        let mut point = Vec::new();
        let mut proof = batch
            .prove(oracle.clone(), &mut tape, |level, _| {
                assert_eq!(point.len(), level);
                let t = sample_fields(1, &mut rng)[0];
                point.push(t);
                t
            })
            .unwrap();
        assert_eq!(
            proof.opening + tape.pads[tape.next - 1],
            eval(&oracle, &point)
        );
        assert_eq!(
            batch.weight_at(&point).unwrap(),
            eval(&batch.weight_table(), &point)
        );
        let rho = sample_fields(4, &mut rng);
        let check = |claims: &[F], proof: &MaskedSumcheck, point: &[F]| {
            batch
                .reduce(claims, proof, point, &rho)?
                .check_private(&tape)
        };
        check(&claims, &proof, &point).unwrap();
        claims[0] += F::ONE;
        assert!(check(&claims, &proof, &point).is_err());
        claims[0] += F::ONE;
        for level in 0..3 {
            for index in 0..3 {
                proof.rounds[level][index] += F::ONE;
                assert!(check(&claims, &proof, &point).is_err());
                proof.rounds[level][index] += F::ONE;
            }
        }
        proof.opening += F::ONE;
        assert!(check(&claims, &proof, &point).is_err());
        proof.opening += F::ONE;
        point[0] += F::ONE;
        assert!(check(&claims, &proof, &point).is_err());
        point[0] += F::ONE;
        assert!(check(&claims, &proof, &point[..2]).is_err());
        proof.rounds.pop();
        assert!(check(&claims, &proof, &point).is_err());
    }

    #[test]
    fn constant_oracle_and_cancelling_weights_do_not_require_inversion() {
        let mut rng = StdRng::seed_from_u64(93);
        for mix in [vec![F::ONE], vec![F::ONE, F::ONE]] {
            let value = F::new(72);
            let mut tape = PadTape::sample(mix.len() + 1, &mut rng).unwrap();
            let claims: Vec<_> = mix.iter().map(|_| tape.mask_next(value).unwrap()).collect();
            let batch = MleBatch::new(vec![vec![]; mix.len()], mix).unwrap();
            let proof = batch
                .prove(vec![value], &mut tape, |_, _| unreachable!())
                .unwrap();
            batch
                .reduce(&claims, &proof, &[], &[F::ONE])
                .unwrap()
                .check_private(&tape)
                .unwrap();
        }
        assert!(MleBatch::new(vec![vec![], vec![F::ZERO]], vec![F::ONE; 2]).is_err());
    }
}
