//! Binary constraints for the low-bit-first Section 6 native sumchecks.
//! The caller allocates each scalar with FieldShape::alloc_private, rejects
//! trailing input, and binds the four reduced leaves to the main relation.
use anyhow::{Result, anyhow, ensure};
use binius_frontend::{CircuitBuilder, Wire};

use crate::{
    collection_transcript::Transcript,
    field::PrimeField,
    hashes::word_bytes,
    model_opening::FieldShape,
    pcs_algebra::{Extension, PcsAlgebra},
};

type Row = [Extension; 4];

fn read(f: FieldShape, input: &mut impl Iterator<Item = Extension>) -> Result<Extension> {
    let value = input
        .next()
        .ok_or_else(|| anyhow!("missing Section 6 scalar"))?;
    ensure!(value.len() == f.degree, "incorrect Section 6 scalar width");
    Ok(value)
}

fn read_row(f: FieldShape, input: &mut impl Iterator<Item = Extension>) -> Result<Row> {
    Ok([
        read(f, input)?,
        read(f, input)?,
        read(f, input)?,
        read(f, input)?,
    ])
}

fn bytes(builder: &CircuitBuilder, f: FieldShape, values: &[Extension]) -> Vec<Wire> {
    values
        .iter()
        .flat_map(|value| word_bytes(builder, value, f.limb_bytes))
        .collect()
}

fn algebra(builder: &CircuitBuilder, f: FieldShape) -> PcsAlgebra<'_> {
    PcsAlgebra::new(builder, f.modulus, f.degree, f.nonresidue)
}

pub(crate) fn eq_at(
    builder: &CircuitBuilder,
    f: FieldShape,
    a: &[Extension],
    b: &[Extension],
) -> Extension {
    assert_eq!(a.len(), b.len());
    let prime = PrimeField::new(builder, f.modulus);
    let pc = algebra(builder, f);
    let one = pc.one();
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            // (1-x)(1-y) + xy = (1-x) + y(x-(1-x)).
            let low = prime.ext_sub(&one, x);
            prime.ext_add(&low, &pc.mul(y, &prime.ext_sub(x, &low)))
        })
        .reduce(|u, v| pc.mul(&u, &v))
        .unwrap_or(one)
}

/// Evaluate the same polynomial as the native Lagrange formula using
/// Newton's forward differences at 0,...,d. No inversions of challenge
/// wires are needed, even if r coincides with an interpolation node.
fn interpolate(
    builder: &CircuitBuilder,
    f: FieldShape,
    mut values: Vec<Extension>,
    r: &Extension,
) -> Extension {
    let prime = PrimeField::new(builder, f.modulus);
    let pc = algebra(builder, f);
    let degree = values.len() - 1;
    // After this transform values[i] = Delta^i g(0).
    for order in 1..=degree {
        for i in (order..=degree).rev() {
            values[i] = prime.ext_sub(&values[i], &values[i - 1]);
        }
    }
    let mut acc = values[degree].clone();
    for i in (1..=degree).rev() {
        // binom(r,i) / binom(r,i-1) is the polynomial factor (r-i+1)/i.
        let mut factor = r.clone();
        if i > 1 {
            let divisor = i as u64;
            // i <= 8 < p. Exactly one k makes 1 + k*p divisible by i.
            let numerator = (1..divisor)
                .map(|k| 1 + k * f.modulus)
                .find(|n| n.is_multiple_of(divisor))
                .expect("public invertible denominator");
            let mut inverse = pc.zero();
            inverse[0] = prime.constant(numerator / divisor);
            factor[0] = prime.sub(factor[0], prime.constant(divisor - 1));
            factor = pc.mul(&factor, &inverse);
        }
        acc = prime.ext_add(&values[i - 1], &pc.mul(&acc, &factor));
    }
    acc
}

pub(crate) fn sumcheck(
    builder: &mut CircuitBuilder,
    t: &mut Transcript,
    f: FieldShape,
    log: usize,
    degree: usize,
    mut claim: Extension,
    input: &mut impl Iterator<Item = Extension>,
) -> Result<(Vec<Extension>, Extension)> {
    ensure!(
        (1..=8).contains(&degree) && log < usize::BITS as usize,
        "invalid sumcheck shape"
    );
    ensure!(claim.len() == f.degree, "invalid sumcheck claim width");
    let mut point = Vec::with_capacity(log);
    for _ in 0..log {
        let values = (0..=degree)
            .map(|_| read(f, input))
            .collect::<Result<Vec<_>>>()?;
        let total = PrimeField::new(builder, f.modulus).ext_add(&values[0], &values[1]);
        algebra(builder, f).assert_eq("Section 6 sumcheck round", &total, &claim);
        let data = bytes(builder, f, &values);
        t.fixed(builder, b"s6/sumcheck/g", &data);
        let r = t.challenge(builder, b"s6/sumcheck/r");
        claim = interpolate(builder, f, values, &r);
        point.push(r);
    }
    Ok((point, claim))
}

fn combine(builder: &CircuitBuilder, f: FieldShape, row: &Row, mix: &Extension) -> Extension {
    let prime = PrimeField::new(builder, f.modulus);
    let pc = algebra(builder, f);
    row[..3].iter().rev().fold(row[3].clone(), |acc, v| {
        prime.ext_add(v, &pc.mul(mix, &acc))
    })
}

fn merge(builder: &CircuitBuilder, f: FieldShape, left: &Row, right: &Row) -> Row {
    let prime = PrimeField::new(builder, f.modulus);
    let pc = algebra(builder, f);
    let numerator = |i: usize| {
        prime.ext_add(
            &pc.mul(&left[i], &right[i + 1]),
            &pc.mul(&right[i], &left[i + 1]),
        )
    };
    [
        numerator(0),
        pc.mul(&left[1], &right[1]),
        numerator(2),
        pc.mul(&left[3], &right[3]),
    ]
}

pub(crate) fn lookup(
    builder: &mut CircuitBuilder,
    t: &mut Transcript,
    f: FieldShape,
    log: usize,
    input: &mut impl Iterator<Item = Extension>,
) -> Result<(Vec<Extension>, [Extension; 4])> {
    ensure!(log < usize::BITS as usize, "invalid LogUp depth");
    let mut row = read_row(f, input)?;
    let zero = builder.add_constant_64(0);
    for denominator in [&row[1], &row[3]] {
        let limbs = denominator.iter().fold(zero, |acc, &x| builder.bor(acc, x));
        builder.assert_false(
            "Section 6 zero LogUp denominator",
            builder.icmp_eq(limbs, zero),
        );
    }
    let pc = algebra(builder, f);
    pc.assert_eq(
        "Section 6 LogUp fraction equality",
        &pc.mul(&row[0], &row[3]),
        &pc.mul(&row[2], &row[1]),
    );
    let mut root = (log as u64)
        .to_le_bytes()
        .map(|x| builder.add_constant_64(x.into()))
        .to_vec();
    root.extend(bytes(builder, f, &row));
    t.fixed(builder, b"s6/logup/root/v1", &root);

    let mut point = Vec::new();
    for depth in 0..log {
        let mix = t.challenge(builder, b"s6/logup/mix");
        let parent = combine(builder, f, &row, &mix);
        let (mut reduced, claim) = sumcheck(builder, t, f, depth, 3, parent, input)?;
        let left = read_row(f, input)?;
        let right = read_row(f, input)?;
        let merged = combine(builder, f, &merge(builder, f, &left, &right), &mix);
        let pc = algebra(builder, f);
        let expected = pc.mul(&eq_at(builder, f, &point, &reduced), &merged);
        pc.assert_eq("Section 6 LogUp layer terminal", &claim, &expected);

        let mut children = bytes(builder, f, &left);
        children.extend(bytes(builder, f, &right));
        t.fixed(builder, b"s6/logup/children", &children);
        let bit = t.challenge(builder, b"s6/logup/branch");
        let prime = PrimeField::new(builder, f.modulus);
        let pc = algebra(builder, f);
        row = std::array::from_fn(|i| {
            let delta = prime.ext_sub(&right[i], &left[i]);
            prime.ext_add(&left[i], &pc.mul(&bit, &delta))
        });
        reduced.insert(0, bit);
        point = reduced;
    }
    Ok((point, row))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{F65521, KOALA_BEAR};
    use binius_core::Word;

    #[test]
    fn interpolates_at_nodes_and_away_from_nodes() -> Result<()> {
        for modulus in [F65521, KOALA_BEAR] {
            let f = FieldShape::for_modulus(modulus)?;
            let builder = CircuitBuilder::new();
            let r = f.alloc_private(&builder);
            let pc = algebra(&builder, f);
            let mut power = pc.one();
            for degree in 1..=8u32 {
                power = pc.mul(&power, &r);
                let samples = (0..=degree)
                    .map(|i| {
                        let mut y = pc.zero();
                        y[0] = builder.add_constant_64(u64::from(i).pow(degree) % modulus);
                        y
                    })
                    .collect();
                pc.assert_eq(
                    "interpolated monomial",
                    &interpolate(&builder, f, samples, &r),
                    &power,
                );
            }
            let circuit = builder.build();
            for (low, high) in [(0, 0), (1, 0), (3, 0), (modulus - 1, 11)] {
                let mut witness = circuit.new_witness_filler();
                for &wire in &r {
                    witness[wire] = Word::from_u64(0);
                }
                witness[r[0]] = Word::from_u64(low);
                witness[r[1]] = Word::from_u64(high);
                circuit.populate_wire_witness(&mut witness).unwrap();
            }
        }
        Ok(())
    }

    #[test]
    fn checks_zero_round_merge_and_rejects_poles() -> Result<()> {
        for modulus in [F65521, KOALA_BEAR] {
            let f = FieldShape::for_modulus(modulus)?;
            let mut builder = CircuitBuilder::new();
            let mut t = Transcript::new(&mut builder, modulus)?;
            let wires: Vec<_> = (0..12).map(|_| f.alloc_private(&builder)).collect();
            let mut input = wires.iter().cloned();
            let (point, leaves) = lookup(&mut builder, &mut t, f, 1, &mut input)?;
            assert_eq!(point.len(), 1);
            assert!(input.next().is_none());
            let pc = algebra(&builder, f);
            for leaf in leaves {
                pc.assert_eq("constant leaf", &leaf, &pc.one());
            }
            let circuit = builder.build();
            let mut witness = circuit.new_witness_filler();
            for (v, n) in wires.iter().zip([2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]) {
                for &wire in v {
                    witness[wire] = Word::from_u64(0);
                }
                witness[v[0]] = Word::from_u64(n);
            }
            circuit.populate_wire_witness(&mut witness).unwrap();
            witness[wires[4][0]] = Word::from_u64(3);
            assert!(circuit.populate_wire_witness(&mut witness).is_err());
            witness[wires[4][0]] = Word::from_u64(1);
            witness[wires[1][0]] = Word::from_u64(0);
            witness[wires[3][0]] = Word::from_u64(0);
            assert!(circuit.populate_wire_witness(&mut witness).is_err());
        }
        Ok(())
    }
}
