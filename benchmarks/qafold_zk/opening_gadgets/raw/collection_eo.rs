//! Public-layout TBV and packed EO in the binary verifier.
//! Transcript challenges passed to this module must be checked by its caller.

use anyhow::{Result, anyhow, ensure};
use binius_frontend::CircuitBuilder;

use crate::field::{F65521, KOALA_BEAR, PrimeField};
use crate::pcs_algebra::{Extension, PcsAlgebra, inverse_advice};

pub struct Term {
    pub offset: usize,
    pub scale: Extension,
    pub factors: Vec<[Extension; 2]>,
}

pub struct Query {
    pub terms: Vec<Term>,
    pub claim: Extension,
}

pub struct EoProof {
    pub positive: Vec<Extension>,
    pub negative: Vec<Extension>,
    pub rounds: Vec<[Extension; 2]>,
    pub value: Extension,
    pub query: Extension,
}

pub struct Terminal {
    pub point_msb: Vec<Extension>,
    pub value: Extension,
    pub scale: Extension,
}

/// A bucket reconstructed from the public model layout by the caller.
pub struct Bucket {
    pub matrix: usize,
    pub row_offset: usize,
    pub col_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub physical_rows: usize,
    pub physical_cols: usize,
    pub offset: usize,
}

pub struct Claim {
    pub row: Vec<Extension>,
    pub col: Vec<Extension>,
    pub value: Extension,
}

/// Compile the public-layout monomial query and its randomized padding term.
/// The caller reconstructs buckets from the public dimensions, and supplies
/// batch and padding challenges checked against the original transcript.
pub fn compile(
    builder: &CircuitBuilder,
    modulus: u64,
    active: usize,
    buckets: &[Bucket],
    claims: &[Claim],
    batch_point: &[Extension],
    padding_point: &[Extension],
    padding_mix: &Extension,
) -> Result<Query> {
    let field = Arithmetic::new(builder, modulus)?;
    let logical = capacity(padding_point.len())?;
    ensure!(
        active <= logical && !claims.is_empty(),
        "invalid public layout"
    );
    let batch_size = claims
        .len()
        .checked_next_power_of_two()
        .ok_or_else(|| anyhow!("too many claims"))?;
    ensure!(
        capacity(batch_point.len())? == batch_size,
        "invalid batch point shape"
    );
    for element in batch_point
        .iter()
        .chain(padding_point)
        .chain(std::iter::once(padding_mix))
    {
        field.constrain(element)?;
    }
    for claim in claims {
        for element in claim
            .row
            .iter()
            .chain(&claim.col)
            .chain(std::iter::once(&claim.value))
        {
            field.constrain(element)?;
        }
    }
    let one = field.one();
    let zero = field.zero();
    let mut batch_weights = vec![one.clone()];
    for p in batch_point {
        batch_weights = batch_weights
            .iter()
            .flat_map(|weight| {
                let high = field.mul(weight, p);
                [field.prime.ext_sub(weight, &high), high]
            })
            .collect();
    }
    let claim = claims
        .iter()
        .zip(&batch_weights)
        .fold(zero.clone(), |sum, (claim, weight)| {
            field.add(&sum, &field.mul(weight, &claim.value))
        });
    let mut terms = Vec::new();
    for bucket in buckets {
        let point = claims
            .get(bucket.matrix)
            .ok_or_else(|| anyhow!("invalid bucket matrix"))?;
        ensure!(
            bucket.rows.is_power_of_two()
                && bucket.cols.is_power_of_two()
                && bucket.physical_rows <= bucket.rows
                && bucket.physical_cols <= bucket.cols,
            "invalid bucket dimensions"
        );
        let row_log = bucket.rows.ilog2() as usize;
        let col_log = bucket.cols.ilog2() as usize;
        let row_domain = capacity(point.row.len())?;
        let col_domain = capacity(point.col.len())?;
        let bits = row_log + col_log;
        let width = capacity(bits)?;
        ensure!(
            bits <= padding_point.len()
                && bucket.offset % width == 0
                && bucket
                    .offset
                    .checked_add(width)
                    .is_some_and(|end| end <= active)
                && bucket.row_offset % bucket.rows == 0
                && bucket.col_offset % bucket.cols == 0
                && bucket
                    .row_offset
                    .checked_add(bucket.rows)
                    .is_some_and(|end| end <= row_domain)
                && bucket
                    .col_offset
                    .checked_add(bucket.cols)
                    .is_some_and(|end| end <= col_domain),
            "invalid bucket support"
        );
        let scale = field.mul(
            &batch_weights[bucket.matrix],
            &field.mul(
                &field.monomial_weight(bucket.row_offset, &point.row),
                &field.monomial_weight(bucket.col_offset, &point.col),
            ),
        );
        let factors = point.col[..col_log]
            .iter()
            .chain(&point.row[..row_log])
            .map(|p| [one.clone(), p.clone()])
            .collect();
        terms.push(Term {
            offset: bucket.offset,
            scale,
            factors,
        });

        let mut rectangles = Vec::new();
        for (start, log) in intervals(bucket.physical_rows, bucket.rows) {
            rectangles.push((start, log, 0, col_log));
        }
        for (row_start, row_bits) in intervals(0, bucket.physical_rows) {
            for (col_start, col_bits) in intervals(bucket.physical_cols, bucket.cols) {
                rectangles.push((row_start, row_bits, col_start, col_bits));
            }
        }
        if rectangles.is_empty() {
            continue;
        }
        let padding_scale = field.mul(
            padding_mix,
            &field.monomial_weight(bucket.offset >> bits, &padding_point[bits..]),
        );
        for (row_start, row_bits, col_start, col_bits) in rectangles {
            let mut factors: Vec<_> = padding_point[..bits]
                .iter()
                .map(|p| [one.clone(), p.clone()])
                .collect();
            for bit in col_bits..col_log {
                factors[bit][1 - (col_start >> bit & 1)] = zero.clone();
            }
            for bit in row_bits..row_log {
                factors[col_log + bit][1 - (row_start >> bit & 1)] = zero.clone();
            }
            terms.push(Term {
                offset: bucket.offset,
                scale: padding_scale.clone(),
                factors,
            });
        }
    }
    for (offset, bits) in intervals(active, logical) {
        let scale = field.mul(
            padding_mix,
            &field.monomial_weight(offset >> bits, &padding_point[bits..]),
        );
        let factors = padding_point[..bits]
            .iter()
            .map(|p| [one.clone(), p.clone()])
            .collect();
        terms.push(Term {
            offset,
            scale,
            factors,
        });
    }
    Ok(Query { terms, claim })
}

/// Aligned dyadic intervals in the half-open range, returned as (start, log).
fn intervals(mut start: usize, end: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    while start < end {
        let log = (end - start).ilog2().min(start.trailing_zeros()) as usize;
        ranges.push((start, log));
        start += 1usize << log;
    }
    ranges
}

/// Verify the packed Laurent and binary EO rounds and evaluate the compact TBV.
/// The transcript must bind the statement, query, and proof messages before
/// the caller passes the challenge wires. Connect the returned point and value
/// through the terminal scale to the interleaved PCS check.
pub fn verify(
    builder: &CircuitBuilder,
    modulus: u64,
    logical_log: usize,
    packed_log: usize,
    query: &Query,
    proof: &EoProof,
    packed_challenge: &Extension,
    binary_challenges: &[Extension],
) -> Result<Terminal> {
    let field = Arithmetic::new(builder, modulus)?;
    let logical = capacity(logical_log)?;
    ensure!(
        (1..=logical_log).contains(&packed_log),
        "invalid packed stride"
    );
    let stride = capacity(packed_log)?;
    ensure!(
        proof.positive.len() == stride - 1
            && proof.negative.len() == stride - 1
            && proof.rounds.len() == logical_log - packed_log
            && binary_challenges.len() == proof.rounds.len(),
        "invalid collection EO shape"
    );
    for value in proof
        .positive
        .iter()
        .chain(&proof.negative)
        .chain(proof.rounds.iter().flatten())
        .chain([&proof.value, &proof.query, &query.claim, packed_challenge])
        .chain(binary_challenges)
    {
        field.constrain(value)?;
    }
    let packed_inverse = field.inverse(packed_challenge);
    let positive = field.laurent_side(&proof.positive, packed_challenge);
    let negative = field.laurent_side(&proof.negative, &packed_inverse);
    let mut claim = field.add(&query.claim, &field.add(&positive, &negative));
    let mut challenges = Vec::with_capacity(logical_log);
    let mut inverses = Vec::with_capacity(logical_log);
    challenges.push(packed_challenge.clone());
    inverses.push(packed_inverse);
    for _ in 1..packed_log {
        let previous = challenges.last().unwrap();
        challenges.push(field.mul(previous, previous));
        let previous = inverses.last().unwrap();
        inverses.push(field.mul(previous, previous));
    }
    for (message, challenge) in proof.rounds.iter().zip(binary_challenges) {
        let inverse = field.inverse(challenge);
        claim = field.add(
            &claim,
            &field.add(
                &field.mul(&message[0], challenge),
                &field.mul(&message[1], &inverse),
            ),
        );
        challenges.push(challenge.clone());
        inverses.push(inverse);
    }
    field.algebra.assert_eq(
        "collection EO terminal scalar",
        &claim,
        &field.mul(&proof.value, &proof.query),
    );
    let mut query_eval = field.zero();
    for term in &query.terms {
        let bits = term.factors.len();
        let width = capacity(bits)?;
        ensure!(
            bits <= logical_log
                && term.offset % width == 0
                && term
                    .offset
                    .checked_add(width)
                    .is_some_and(|end| end <= logical),
            "invalid TBV term support"
        );
        field.constrain(&term.scale)?;
        let mut evaluation = term.scale.clone();
        for ([low, high], coordinate) in term.factors.iter().zip(&challenges) {
            field.constrain(low)?;
            field.constrain(high)?;
            let factor = field.add(low, &field.mul(high, coordinate));
            evaluation = field.mul(&evaluation, &factor);
        }
        evaluation = field.mul(
            &evaluation,
            &field.monomial_weight(term.offset >> bits, &challenges[bits..]),
        );
        query_eval = field.add(&query_eval, &evaluation);
    }
    field
        .algebra
        .assert_eq("collection TBV terminal", &query_eval, &proof.query);

    let one = field.one();
    let mut scale = one.clone();
    let mut point = Vec::with_capacity(logical_log);
    for (challenge, inverse) in challenges.iter().zip(inverses) {
        let factor = field.add(&one, &inverse);
        scale = field.mul(&scale, &factor);
        // r^-1/(1+r^-1) = (1+r)^-1. The checked inverse also enforces
        // the native transcript's requirement that r != -1.
        point.push(field.inverse(&field.add(&one, challenge)));
    }
    point.reverse();
    Ok(Terminal {
        point_msb: point,
        value: proof.value.clone(),
        scale,
    })
}

struct Arithmetic<'a> {
    builder: &'a CircuitBuilder,
    modulus: u64,
    degree: usize,
    prime: PrimeField<'a>,
    algebra: PcsAlgebra<'a>,
}

impl<'a> Arithmetic<'a> {
    fn new(builder: &'a CircuitBuilder, modulus: u64) -> Result<Self> {
        let (degree, nonresidue) = match modulus {
            F65521 => (8, 17),
            KOALA_BEAR => (4, 3),
            _ => return Err(anyhow!("unsupported collection field")),
        };
        Ok(Self {
            builder,
            modulus,
            degree,
            prime: PrimeField::new(builder, modulus),
            algebra: PcsAlgebra::new(builder, modulus, degree, nonresidue),
        })
    }

    fn zero(&self) -> Extension {
        self.algebra.zero()
    }
    fn one(&self) -> Extension {
        self.algebra.one()
    }
    fn add(&self, a: &[binius_frontend::Wire], b: &[binius_frontend::Wire]) -> Extension {
        self.prime.ext_add(a, b)
    }
    fn mul(&self, a: &Extension, b: &Extension) -> Extension {
        self.algebra.mul(a, b)
    }
    fn inverse(&self, value: &Extension) -> Extension {
        let inverse = inverse_advice(self.builder, self.modulus, value);
        self.algebra.assert_eq(
            "collection EO inverse",
            &self.mul(value, &inverse),
            &self.one(),
        );
        inverse
    }

    fn constrain(&self, value: &[binius_frontend::Wire]) -> Result<()> {
        ensure!(
            value.len() == self.degree,
            "invalid collection extension degree"
        );
        for &limb in value {
            self.prime.constrain(limb);
        }
        Ok(())
    }

    fn laurent_side(&self, coefficients: &[Extension], point: &Extension) -> Extension {
        coefficients
            .iter()
            .rev()
            .fold(self.zero(), |acc, coefficient| {
                self.mul(&self.add(&acc, coefficient), point)
            })
    }

    fn monomial_weight(&self, index: usize, point: &[Extension]) -> Extension {
        point
            .iter()
            .enumerate()
            .filter(|(bit, _)| index >> bit & 1 == 1)
            .fold(self.one(), |acc, (_, factor)| self.mul(&acc, factor))
    }
}

fn capacity(log: usize) -> Result<usize> {
    ensure!(log < usize::BITS as usize, "collection length overflow");
    Ok(1usize << log)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::word::Word;

    fn power(mut a: u64, mut e: u64, p: u64) -> u64 {
        let mut value = 1;
        while e != 0 {
            if e & 1 == 1 {
                value = value * a % p;
            }
            a = a * a % p;
            e >>= 1;
        }
        value
    }

    // Evaluate the public layout via an independent dense query with a
    // padded bucket and a zero suffix, then produce the EO terms explicitly.
    #[test]
    fn matches_dense_collection_and_rejects_changed_terminal() {
        let logical_log = 5;
        let padding = [7, 13, 17, 19, 23];
        let packed = 29;
        let rounds = [31, 37, 41];
        let row = [2, 3];
        let col = [4, 5];
        let mix = 11;
        for (modulus, degree) in [(F65521, 8), (KOALA_BEAR, 4)] {
            let monomial = |index: usize, factors: &[u64]| {
                factors
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| index >> j & 1 == 1)
                    .fold(1, |acc, (_, factor)| acc * factor % modulus)
            };
            let mut data = vec![0; 1 << logical_log];
            for y in 0..3 {
                for x in 0..3 {
                    data[4 * y + x] = (11 * y + 17 * x + 1) as u64;
                }
            }
            let mut dense = (0..data.len())
                .map(|i| {
                    if i >= 16 {
                        mix * monomial(i, &padding) % modulus
                    } else {
                        let x = i % 4;
                        let y = i / 4;
                        let evaluation = monomial(y, &row) * monomial(x, &col);
                        let pad = if x >= 3 || y >= 3 {
                            mix * monomial(i, &padding)
                        } else {
                            0
                        };
                        (evaluation + pad) % modulus
                    }
                })
                .collect::<Vec<_>>();
            let claim = data
                .iter()
                .zip(&dense)
                .fold(0, |sum, (&x, &y)| (sum + x * y) % modulus);
            let mut positive = vec![0; 3];
            let mut negative = vec![0; 3];
            for (values, weights) in data.chunks_exact(4).zip(dense.chunks_exact(4)) {
                for (i, &value) in values.iter().enumerate() {
                    for (j, &weight) in weights.iter().enumerate() {
                        let target = if i < j {
                            &mut positive[j - i - 1]
                        } else if j < i {
                            &mut negative[i - j - 1]
                        } else {
                            continue;
                        };
                        *target = (*target + value * weight) % modulus;
                    }
                }
            }
            let challenge = [packed, packed * packed, rounds[0], rounds[1], rounds[2]];
            let mut binary_messages = Vec::new();
            let inv = |x| power(x, modulus - 2, modulus);
            for (round, &x) in challenge.iter().enumerate() {
                if round >= 2 {
                    binary_messages.push(data.chunks_exact(2).zip(dense.chunks_exact(2)).fold(
                        [0, 0],
                        |[pos, neg], (a, b)| {
                            [(pos + a[0] * b[1]) % modulus, (neg + a[1] * b[0]) % modulus]
                        },
                    ));
                }
                data = data
                    .chunks_exact(2)
                    .map(|a| (a[0] + inv(x) * a[1]) % modulus)
                    .collect();
                dense = dense
                    .chunks_exact(2)
                    .map(|a| (a[0] + x * a[1]) % modulus)
                    .collect();
            }

            let builder = CircuitBuilder::new();
            let mut wires = Vec::new();
            let mut input = |value| {
                let zero = builder.add_constant_64(0);
                let wire = builder.add_witness();
                wires.push((wire, value));
                let mut element = vec![zero; degree];
                element[0] = wire;
                element
            };
            let claim = Claim {
                row: row.into_iter().map(&mut input).collect(),
                col: col.into_iter().map(&mut input).collect(),
                value: input(claim),
            };
            let padding_point: Vec<_> = padding.into_iter().map(&mut input).collect();
            let mix = input(mix);
            let query = compile(
                &builder,
                modulus,
                16,
                &[Bucket {
                    matrix: 0,
                    row_offset: 0,
                    col_offset: 0,
                    rows: 4,
                    cols: 4,
                    physical_rows: 3,
                    physical_cols: 3,
                    offset: 0,
                }],
                &[claim],
                &[],
                &padding_point,
                &mix,
            )
            .unwrap();
            let proof = EoProof {
                positive: positive.into_iter().map(&mut input).collect(),
                negative: negative.into_iter().map(&mut input).collect(),
                rounds: binary_messages
                    .into_iter()
                    .map(|[a, b]| [input(a), input(b)])
                    .collect(),
                value: input(data[0]),
                query: input(dense[0]),
            };
            let packed = input(packed);
            let binary = rounds.into_iter().map(&mut input).collect::<Vec<_>>();
            let terminal = verify(
                &builder,
                modulus,
                logical_log,
                2,
                &query,
                &proof,
                &packed,
                &binary,
            )
            .unwrap();
            let field = Arithmetic::new(&builder, modulus).unwrap();
            let expected_scale = challenge
                .iter()
                .fold(1, |acc, &x| acc * (1 + inv(x)) % modulus);
            field.algebra.assert_eq(
                "normalized EO scale",
                &terminal.scale,
                &input(expected_scale),
            );
            for (point, expected) in terminal.point_msb.iter().zip(challenge.into_iter().rev()) {
                field
                    .algebra
                    .assert_eq("normalized EO point", point, &input(inv(1 + expected)));
            }
            let circuit = builder.build();
            let mut witness = circuit.new_witness_filler();
            for (wire, value) in wires {
                witness[wire] = Word::from_u64(value);
            }
            circuit.populate_wire_witness(&mut witness).unwrap();
            witness[proof.query[0]].0 ^= 1;
            assert!(circuit.populate_wire_witness(&mut witness).is_err());
        }
    }
}
