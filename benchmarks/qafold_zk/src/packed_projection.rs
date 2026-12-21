//! Prover-only joint projection of the augmented control ports. No individual
//! column, row, mask, or group evaluation is written to the transcript.
use anyhow::{Result, ensure};
use binius_core::Word;
#[cfg(test)]
use binius_field::BinaryField1b;
use binius_field::{Field, Ghash128b as F};
use binius_utils::rayon::prelude::*;
use opening_gadgets::dispatch::AUX_PAIRS;
use std::sync::Arc;

const WIDTH: usize = 128;
const DIGEST: usize = 2;
const FIRST_PORT: usize = DIGEST + AUX_PAIRS;
const GROUPS_PER_TASK: usize = 64;
const _: () = assert!(AUX_PAIRS == WIDTH);

pub(crate) struct PackedProjection {
    pub ports: Arc<Vec<Word>>,
    pub ids: Arc<Vec<u32>>,
}

/// For each byte position, tabulate the 256 subset sums of its eight
/// consecutive column weights. This table depends only on the public z.
#[cfg(test)]
fn column_weights(z: F) -> (Vec<[F; 256]>, F) {
    let mut table = vec![[F::ZERO; 256]; WIDTH / 8];
    let mut power = F::ONE;
    for byte in &mut table {
        for bit in 0..8 {
            let size = 1 << bit;
            for i in 0..size {
                byte[size + i] = byte[i] + power;
            }
            power *= z;
        }
    }
    (table, power)
}

/// Transpose 128 packed columns to bit rows, then contract the column
/// weights and the seven power-basis factors of the Mikros row projection.
/// The last bit of each column participates just like any other coefficient.
#[cfg(test)]
fn project_group(ports: &[Word], ids: &[u32], table: &[[F; 256]]) -> F {
    debug_assert!((1..=WIDTH).contains(&ids.len()));
    let mut rows = [F::ZERO; WIDTH];
    for (column, &id) in rows.iter_mut().zip(ids) {
        let pos = id as usize * 2;
        *column = F::new(u128::from(ports[pos].0) | (u128::from(ports[pos + 1].0) << 64));
    }
    let last = rows[ids.len() - 1];
    rows[ids.len()..].fill(last);
    <F as binius_field::FieldOps>::square_transpose::<BinaryField1b>(&mut rows);

    // An artificial copy repeats the last column but has zero wiring weight.
    // Clear those lanes only for this contraction, after the bit transpose.
    let active = u128::MAX >> (WIDTH - ids.len());
    for row in &mut rows {
        let bits = (u128::from(*row) & active).to_le_bytes();
        *row = table
            .iter()
            .zip(bits)
            .fold(F::ZERO, |acc, (lut, byte)| acc + lut[byte as usize]);
    }
    // beta = tensor_{j=6..0} (1, theta^(2^j)), theta = X in GHASH.
    // The two halves are disjoint, allowing parallel arithmetic in each fold.
    for j in (0..7).rev() {
        let half = 1usize << j;
        let factor = F::new(1u128 << half);
        let (low, high) = rows[..2 * half].split_at_mut(half);
        for (left, right) in low.iter_mut().zip(high) {
            *left += *right * factor;
        }
    }
    rows[0]
}

// The private control ports already contain beta^T U in paired-word form.
// Contract these columns in four independent Horner streams. This is the
// transpose identity tested below, without indexing a table by secret bytes
// or materializing the other orientation of the witness. A short final
// group has zero weights for all absent columns.
fn contract(ports: &[Word], ids: &[u32], powers: &[F; 5]) -> F {
    let mut lanes = [F::ZERO; 4];
    for group in ids.chunks(4).rev() {
        for (lane, &id) in lanes.iter_mut().zip(group) {
            let i = 2 * id as usize;
            let word = u128::from(ports[i].0) | (u128::from(ports[i + 1].0) << 64);
            *lane = *lane * powers[4] + F::new(word);
        }
    }
    lanes[0] + lanes[1] * powers[1] + lanes[2] * powers[2] + lanes[3] * powers[3]
}

impl PackedProjection {
    pub fn evaluate(self, z: F) -> Result<F> {
        ensure!(
            self.ports.len().is_multiple_of(2)
                && self.ports.len() / 2 >= FIRST_PORT
                && self
                    .ids
                    .iter()
                    .take(FIRST_PORT)
                    .copied()
                    .eq(0..FIRST_PORT as u32),
            "missing digest or single-use projection sources"
        );
        let mut conjugate = z;
        for _ in 0..64 {
            conjugate *= conjugate;
        }
        ensure!(conjugate != z, "projection challenge in GF(2^64)");
        let z2 = z * z;
        let powers = [F::ONE, z, z2, z2 * z, z2 * z2];
        let stride = z.pow([(WIDTH * GROUPS_PER_TASK) as u64]);
        let pairs = self.ports.len() / 2;
        // The auxiliary columns have indices 0..128 in the projected table.
        // The digest pairs are authenticated separately and have no y weight.
        self.ids[DIGEST..]
            .par_chunks(WIDTH * GROUPS_PER_TASK)
            .enumerate()
            .map(|(index, chunk)| -> Result<F> {
                let skip = if index == 0 { AUX_PAIRS } else { 0 };
                ensure!(
                    chunk[skip..]
                        .iter()
                        .all(|&id| (FIRST_PORT..pairs).contains(&(id as usize))),
                    "out-of-range port or reused projection source"
                );
                let sum = contract(&self.ports, chunk, &powers);
                Ok(sum * stride.pow([index as u64]))
            })
            .try_reduce(|| F::ZERO, |left, right| Ok(left + right))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(count: usize) -> PackedProjection {
        let mut ports = vec![Word(9), Word(14), Word(27), Word(51)];
        for i in 0..AUX_PAIRS {
            ports.extend([Word(0), Word((i as u64 & 1) << 63)]);
        }
        for i in 0..11u64 {
            ports.extend([
                Word(0x85b6_562a_2653_b28f ^ (i * 77)),
                Word(0xb918_3471_0217_6343 ^ (i << 61)),
            ]);
        }
        let mut ids: Vec<_> = (0..FIRST_PORT as u32).collect();
        ids.extend((0..count).map(|i| (FIRST_PORT + (i * 7) % 11) as u32));
        PackedProjection {
            ports: Arc::new(ports),
            ids: Arc::new(ids),
        }
    }

    fn dense(p: &PackedProjection, z: F) -> F {
        p.ids[DIGEST..].iter().rev().fold(F::ZERO, |acc, &id| {
            let pos = 2 * id as usize;
            let lo = p.ports[pos].0 as u128;
            let high = p.ports[pos + 1].0 as u128;
            acc * z + F::new(lo | (high << 64))
        })
    }

    #[test]
    fn matches_dense_horner_for_repeated_sources_and_partial_tasks() -> Result<()> {
        for count in [
            0,
            1,
            7,
            8,
            63,
            64,
            127,
            128,
            129,
            257,
            WIDTH * GROUPS_PER_TASK + 3,
        ] {
            let p = fixture(count);
            let z = F::new(0x2710_524a_4768_2c39_7417_4e28_ac31_9725);
            let expected = dense(&p, z);
            // Compare the fast contraction to the explicit bit transpose,
            // column projection and seven tensor factors on the same ports.
            let (table, stride) = column_weights(z);
            let by_column = p.ids[DIGEST..]
                .chunks(WIDTH)
                .rev()
                .fold(F::ZERO, |acc, ids| {
                    acc * stride + project_group(&p.ports, ids, &table)
                });
            assert_eq!(by_column, expected);
            assert_eq!(p.evaluate(z)?, expected, "operation count {count}");
        }
        Ok(())
    }

    #[test]
    fn tail_copy_has_zero_weight_but_last_real_mask_has_nonzero_weight() -> Result<()> {
        let z = F::new(2);
        let p = fixture(1);
        let expected = dense(&p, z);
        let mut repeated = fixture(1);
        Arc::make_mut(&mut repeated.ids).push(FIRST_PORT as u32);
        assert_ne!(dense(&repeated, z), expected);
        assert_eq!(p.evaluate(z)?, expected);
        let mut changed = fixture(1);
        Arc::make_mut(&mut changed.ports)[2 * FIRST_PORT + 1].0 ^= 1 << 63;
        assert_eq!(
            changed.evaluate(z)? + expected,
            F::new(1 << 127) * z.pow([128])
        );
        Ok(())
    }

    #[test]
    fn malformed_selectors_and_subfield_challenges_are_rejected() {
        for z in [F::ZERO, F::ONE] {
            assert!(fixture(3).evaluate(z).is_err());
        }
        for bad in [0, 1, 2, FIRST_PORT as u32 - 1, u32::MAX] {
            let mut p = fixture(129);
            *Arc::make_mut(&mut p.ids).last_mut().unwrap() = bad;
            assert!(p.evaluate(F::new(2)).is_err());
        }
        let mut p = fixture(1);
        Arc::make_mut(&mut p.ids)[3] = 2;
        assert!(p.evaluate(F::new(2)).is_err());
        let mut p = fixture(0);
        Arc::make_mut(&mut p.ids).pop();
        assert!(p.evaluate(F::new(2)).is_err());
    }
}
