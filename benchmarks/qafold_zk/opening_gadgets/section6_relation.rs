//! Constrain the native Section 6 gather, compaction and terminal projection.
//! The caller has absorbed the trace root and constrained all input limbs.
//! The returned joint claim still requires the four-root auxiliary opening.

use crate::{
    collection_transcript::Transcript,
    field::PrimeField,
    hashes::word_bytes,
    model_opening::FieldShape,
    pcs_algebra::{Extension, PcsAlgebra},
    section6_gkr,
};
use anyhow::{Result, ensure};
use binius_frontend::CircuitBuilder;

pub(crate) struct Batch {
    pub point: Vec<Extension>,
    pub column: Vec<Extension>,
    pub weights: [Extension; 4],
    pub value: Extension,
}

/// Unpadded widths, in the same order as the native Schema.
pub(crate) fn widths(m: usize, ell: usize) -> [usize; 4] {
    let shape = 5 + 4 * m + ell + 2 * m.div_ceil(15);
    let factors = 2 * m + ell;
    [shape, 2 * m, 1, 1 + factors + factors.div_ceil(2)]
}

fn powers(ext: &PcsAlgebra<'_>, x: &Extension, n: usize) -> Vec<Extension> {
    let mut out = vec![ext.one(), x.clone()];
    for i in 2..n {
        out.push(ext.mul(&out[i - 1], x));
    }
    out
}

struct Relation {
    tuple: Extension,
    pole: Extension,
    leaf_mix: [Extension; 4],
    value_mix: Extension,
    constraints: Vec<Extension>,
    row_point: Vec<Extension>,
    concat: Extension,
}

impl Relation {
    /// Check the degree-six identity at the row sumcheck's last point.
    fn check(
        &self,
        builder: &CircuitBuilder,
        f: FieldShape,
        m: usize,
        batch: &[Extension],
        y: &[Extension],
        lookup_point: &[Extension],
        point: &[Extension],
        evaluations: &[Extension],
        claim: &Extension,
    ) {
        let prime = PrimeField::new(builder, f.modulus);
        let ext = PcsAlgebra::new(builder, f.modulus, f.degree, f.nonresidue);
        let one = ext.one();
        let ell = y.len();
        let (d, rest) = evaluations.split_at(widths(m, ell)[0]);
        let (source_x, rest) = rest.split_at(2 * m);
        let value = &rest[0];
        let g = &rest[1..];
        let (x, rest) = g[1..].split_at(2 * m);
        let (z, accum) = rest.split_at(ell);

        // Slot weights ignore the four high bucket bits. The one-based
        // address uses all bits, via Horner evaluation in reverse order.
        let xi = point
            .iter()
            .zip(batch)
            .fold(one.clone(), |product, (w, b)| {
                ext.mul(
                    &product,
                    &prime.ext_add(&one, &ext.mul(w, &prime.ext_sub(b, &one))),
                )
            });
        let index = point.iter().rev().fold(ext.zero(), |sum, bit| {
            prime.ext_add(&prime.ext_add(&sum, &sum), bit)
        });
        let address = prime.ext_add(&one, &index);

        // The four GKR leaf polynomials must be evaluated from the same
        // authenticated columns as the compaction and projection constraints.
        let tuple = powers(&ext, &self.tuple, 2 + 2 * m);
        let target = prime.ext_add(&ext.mul(&g[0], &tuple[1]), &d[2]);
        let source = ext.mul(&d[0], &prime.ext_add(&address, &ext.mul(&tuple[1], &xi)));
        let target_coords = ext.inner_product(&tuple[2..], x);
        let source_coords = ext.inner_product(&tuple[2..], source_x);
        let leaves = [
            one.clone(),
            prime.ext_sub(&prime.ext_sub(&self.pole, &target), &target_coords),
            d[1].clone(),
            prime.ext_sub(&prime.ext_sub(&self.pole, &source), &source_coords),
        ];
        let lookup = ext.inner_product(&leaves, &self.leaf_mix);

        // Concatenating the selected coordinates shifts the row polynomial
        // by the length of the column prefix on Boolean rows.
        let u = powers(&ext, &self.concat, m.max(ell) + 1);
        let mut shift = one.clone();
        let mut col = ext.zero();
        let mut line = ext.zero();
        for h in 0..m {
            let keep = &d[3 + 2 * m + h];
            let delta = prime.ext_sub(&u[h + 1], &u[h]);
            shift = prime.ext_add(&shift, &ext.mul(&delta, keep));
            col = prime.ext_add(&col, &ext.mul(&u[h], &ext.mul(keep, &x[h])));
            line = prime.ext_add(
                &line,
                &ext.mul(&u[h], &ext.mul(&d[3 + 3 * m + h], &x[m + h])),
            );
        }
        let packed = ext.inner_product(z, &u[..ell]);
        let diff = prime.ext_sub(&prime.ext_sub(&packed, &col), &ext.mul(&shift, &line));
        let mut residual = ext.mul(&diff, &self.constraints[0]);

        // Reset to the committed checkpoint after each pair, including the
        // last singleton when the logical dimension is odd.
        let mut running = g[0].clone();
        for h in 0..2 * m + ell {
            let term = if h < 2 * m {
                ext.mul(&d[3 + h], &prime.ext_sub(&x[h], &one))
            } else {
                let k = h - 2 * m;
                let offset = ext.mul(&d[3 + 4 * m + k], &prime.ext_sub(&y[k], &one));
                prime.ext_add(&ext.mul(&z[k], &y[k]), &offset)
            };
            running = ext.mul(&running, &prime.ext_add(&one, &term));
            if h % 2 == 1 || h + 1 == 2 * m + ell {
                let diff = prime.ext_sub(&running, &accum[h / 2]);
                residual = prime.ext_add(&residual, &ext.mul(&diff, &self.constraints[1 + h / 2]));
                running = accum[h / 2].clone();
            }
        }
        let inactive_inputs = prime.ext_add(value, &source_coords);
        let inactive_zero = ext.mul(&prime.ext_sub(&one, &d[0]), &inactive_inputs);
        residual = prime.ext_add(
            &residual,
            &ext.mul(&inactive_zero, self.constraints.last().unwrap()),
        );
        let leaf_eq = section6_gkr::eq_at(builder, f, point, lookup_point);
        let row_eq = section6_gkr::eq_at(builder, f, point, &self.row_point);
        let active_value = ext.mul(&d[0], &ext.mul(value, &xi));
        let total = prime.ext_add(&running, &ext.mul(&self.value_mix, &active_value));
        let total = prime.ext_add(&total, &ext.mul(&leaf_eq, &lookup));
        let total = prime.ext_add(&total, &ext.mul(&row_eq, &residual));
        ext.assert_eq("Section 6 terminal row relation", &total, claim);
    }
}

/// Evaluate each row as a zero-padded Boolean table. Folding adjacent
/// entries gives exactly the native low-bit-first equality weights.
fn batch_claim(
    builder: &mut CircuitBuilder,
    t: &mut Transcript,
    f: FieldShape,
    widths: [usize; 4],
    point: Vec<Extension>,
    evaluations: &[Extension],
) -> Batch {
    let wire = evaluations
        .iter()
        .flat_map(|v| word_bytes(builder, v, f.limb_bytes))
        .collect::<Vec<_>>();
    t.fixed(builder, b"s6/row-openings", &wire);
    let width = widths.into_iter().max().unwrap().next_power_of_two();
    let column = (0..width.ilog2())
        .map(|_| t.challenge(builder, b"s6/column"))
        .collect::<Vec<_>>();
    let weights: [Extension; 4] = std::array::from_fn(|_| t.nonzero(builder, b"s6/table-mix"));
    let prime = PrimeField::new(builder, f.modulus);
    let ext = PcsAlgebra::new(builder, f.modulus, f.degree, f.nonresidue);
    let zero = ext.zero();
    let mut value = zero.clone();
    let mut rest = evaluations;
    for (weight, len) in weights.iter().zip(widths) {
        let (row, tail) = rest.split_at(len);
        rest = tail;
        let mut active = row.to_vec();
        for coordinate in &column {
            active = active
                .chunks(2)
                .map(|pair| {
                    let delta = prime.ext_sub(pair.get(1).unwrap_or(&zero), &pair[0]);
                    prime.ext_add(&pair[0], &ext.mul(coordinate, &delta))
                })
                .collect();
        }
        value = prime.ext_add(&value, &ext.mul(weight, &active[0]));
    }
    t.scalar(builder, b"s6/joint-value", &value);
    Batch {
        point,
        column,
        weights,
        value,
    }
}

pub(crate) fn reduce(
    builder: &mut CircuitBuilder,
    t: &mut Transcript,
    f: FieldShape,
    m: usize,
    batch: &[Extension],
    y: &[Extension],
    totals: [Extension; 2],
    input: &mut impl Iterator<Item = Extension>,
) -> Result<Batch> {
    let ell = y.len();
    ensure!(
        (4..=30).contains(&m) && (10..=37).contains(&ell) && (1..=16).contains(&batch.len()),
        "invalid Section 6 capacity"
    );
    let log = batch.len() + 4;
    ensure!(
        1u64 << log < f.modulus,
        "Section 6 lookup count exceeds field"
    );
    let tuple = t.nonzero(builder, b"s6/tuple");
    let pole = t.challenge(builder, b"s6/pole");
    let (lookup_point, leaf) = section6_gkr::lookup(builder, t, f, log, input)?;
    let relation = Relation {
        tuple,
        pole,
        leaf_mix: std::array::from_fn(|_| t.nonzero(builder, b"s6/leaf-mix")),
        value_mix: t.nonzero(builder, b"s6/value-mix"),
        constraints: (0..=1 + (2 * m + ell).div_ceil(2))
            .map(|_| t.nonzero(builder, b"s6/constraint"))
            .collect(),
        row_point: (0..log).map(|_| t.challenge(builder, b"s6/row")).collect(),
        concat: t.nonzero(builder, b"s6/concat"),
    };
    let prime = PrimeField::new(builder, f.modulus);
    let ext = PcsAlgebra::new(builder, f.modulus, f.degree, f.nonresidue);
    let total = prime.ext_add(&totals[0], &ext.mul(&relation.value_mix, &totals[1]));
    let target = prime.ext_add(&total, &ext.inner_product(&leaf, &relation.leaf_mix));
    let (point, claim) = section6_gkr::sumcheck(builder, t, f, log, 6, target, input)?;
    let widths = widths(m, ell);
    let count: usize = widths.iter().sum();
    let evaluations: Vec<_> = input.by_ref().take(count).collect();
    ensure!(
        evaluations.len() == count,
        "missing Section 6 terminal columns"
    );
    relation.check(
        builder,
        f,
        m,
        batch,
        y,
        &lookup_point,
        &point,
        &evaluations,
        &claim,
    );
    Ok(batch_claim(builder, t, f, widths, point, &evaluations))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{F65521, KOALA_BEAR};
    use binius_core::Word;

    // A 2 x 2 tile at source (2, 2), BVA offset 4, in the second slot.
    // An odd logical log also checks the last unpaired checkpoint.
    #[test]
    fn terminal_row_binds_gather_compaction_and_checkpoints() -> Result<()> {
        let (m, ell) = (4, 11);
        let [d, x, _, g] = widths(m, ell);
        let trace = d + x + 1;
        let z = trace + 1 + x;
        let mut row = vec![0u64; trace + g];
        row[..3].copy_from_slice(&[1, 1, 2]);
        for bit in [1, m + 1, 2 * m, 3 * m, 4 * m + 2] {
            row[3 + bit] = 1;
        }
        for start in [d, trace + 1] {
            row[start..start + x].copy_from_slice(&[5, 7, 0, 0, 11, 13, 0, 0]);
        }
        row[trace - 1] = 2;
        row[trace] = 3;
        row[z..z + 2].copy_from_slice(&[5, 11]);
        let before = 3 * 7 * 13;
        let projected = before * (1 + 5 * 2) * (1 + 11 * 3);
        let checkpoints = &mut row[z + ell..];
        checkpoints[..5].copy_from_slice(&[21, 21, before, before, projected]);
        checkpoints[5..].fill(projected * 5);
        for modulus in [F65521, KOALA_BEAR] {
            let f = FieldShape::for_modulus(modulus)?;
            let builder = CircuitBuilder::new();
            let scalar = |n: u64| {
                let mut v = vec![builder.add_constant_64(0); f.degree];
                v[0] = builder.add_constant_64(n % modulus);
                v
            };
            let point = [1, 0, 0, 0, 0].map(scalar);
            let relation = Relation {
                tuple: scalar(2),
                pole: scalar(19),
                leaf_mix: [1, 2, 3, 4].map(scalar),
                value_mix: scalar(5),
                constraints: (0..=1 + (x + ell).div_ceil(2))
                    .map(|i| scalar(7 + i as u64))
                    .collect(),
                row_point: point.to_vec(),
                concat: scalar(3),
            };
            let mut y = vec![scalar(1); ell];
            y[..3].clone_from_slice(&[2, 3, 5].map(scalar));
            let wires: Vec<_> = row.iter().map(|_| f.alloc_private(&builder)).collect();
            let tuple = 2 + 2 * 3 + 4 * 5 + 8 * 7 + 64 * 11 + 128 * 13;
            let claim = projected * 5 + 5 * 2 * 3 + 4 - 6 * (tuple - 19);
            relation.check(
                &builder,
                f,
                m,
                &[scalar(3)],
                &y,
                &point,
                &point,
                &wires,
                &scalar(claim),
            );
            let circuit = builder.build();
            for changed in [
                None,
                Some(d),
                Some(z + 1),
                Some(z + ell),
                Some(row.len() - 1),
            ] {
                let mut witness = circuit.new_witness_filler();
                for (i, (value, limbs)) in row.iter().zip(&wires).enumerate() {
                    for &wire in limbs {
                        witness[wire] = Word::from_u64(0);
                    }
                    witness[limbs[0]] =
                        Word::from_u64((value + u64::from(changed == Some(i))) % modulus);
                }
                assert_eq!(
                    circuit.populate_wire_witness(&mut witness).is_ok(),
                    changed.is_none(),
                    "modulus={modulus}, changed={changed:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn terminal_row_rejects_nonzero_inactive_value_and_point() -> Result<()> {
        let (m, ell) = (4, 11);
        let [d, x, _, g] = widths(m, ell);
        let trace = d + x + 1;
        // Inactive row: d[0] = 0, d[1] = 0, all descriptor/trace entries zero.
        let mut row = vec![0u64; trace + g];
        row[1] = 1; // dummy multiplicity
        for modulus in [F65521, KOALA_BEAR] {
            let f = FieldShape::for_modulus(modulus)?;
            let builder = CircuitBuilder::new();
            let scalar = |n: u64| {
                let mut v = vec![builder.add_constant_64(0); f.degree];
                v[0] = builder.add_constant_64(n % modulus);
                v
            };
            let point = [0, 1, 0, 0, 0].map(scalar);
            let relation = Relation {
                tuple: scalar(2),
                pole: scalar(19),
                leaf_mix: [1, 2, 3, 4].map(scalar),
                value_mix: scalar(5),
                constraints: (0..=1 + (x + ell).div_ceil(2))
                    .map(|i| scalar(7 + i as u64))
                    .collect(),
                row_point: point.to_vec(),
                concat: scalar(3),
            };
            let y = vec![scalar(1); ell];
            let wires: Vec<_> = row.iter().map(|_| f.alloc_private(&builder)).collect();
            // leaves = [1, 19, 1, 19] -> mix = 1 + 2*19 + 3*1 + 4*19 = 118
            relation.check(
                &builder,
                f,
                m,
                &[scalar(3)],
                &y,
                &point,
                &point,
                &wires,
                &scalar(118),
            );
            let circuit = builder.build();
            // Honest inactive row passes; nonzero value (trace - 1) or point (d) fails.
            for changed in [None, Some(trace - 1), Some(d)] {
                let mut witness = circuit.new_witness_filler();
                for (i, (value, limbs)) in row.iter().zip(&wires).enumerate() {
                    for &wire in limbs {
                        witness[wire] = Word::from_u64(0);
                    }
                    witness[limbs[0]] =
                        Word::from_u64((value + u64::from(changed == Some(i))) % modulus);
                }
                assert_eq!(
                    circuit.populate_wire_witness(&mut witness).is_ok(),
                    changed.is_none(),
                    "modulus={modulus}, changed={changed:?}"
                );
            }
        }
        Ok(())
    }
}
