//! Prefix of the native QAINTLV1 opening verifier.
//!
//! The caller binds the original Merkle root to the public commitment and
//! verifies the returned claim against that root with native opening and Decide.

use anyhow::{Result, anyhow, ensure};
use binius_frontend::{CircuitBuilder, Wire};

use crate::field::{F65521, KOALA_BEAR, PrimeField};
use crate::hashes::{Blake2s, Digest, word_bytes};
use crate::pcs_algebra::{Extension, inverse_advice};

pub struct InterleavedPrefix {
    pub evaluations: Vec<Extension>,
    pub positive: Vec<Extension>,
    pub negative: Vec<Extension>,
    pub rounds: Vec<[Extension; 2]>,
    pub final_value: Extension,
}

pub struct NativeClaim {
    pub point: Vec<Extension>,
    pub value: Extension,
}

#[derive(Clone, Copy)]
struct PackedField {
    modulus: u64,
    degree: usize,
    nonresidue: u64,
    width: usize,
    domain: &'static [u8],
}

impl PackedField {
    fn new(modulus: u64) -> Result<Self> {
        let (degree, nonresidue, domain) = match modulus {
            F65521 => (
                8,
                17,
                b"mikros/qafold-f65521-ext8/packed-boolean-mle/v1".as_slice(),
            ),
            KOALA_BEAR => (
                4,
                3,
                b"mikros/qafold-koalabear-ext4/packed-boolean-mle/v1".as_slice(),
            ),
            _ => return Err(anyhow!("unsupported interleaved field")),
        };
        Ok(Self {
            modulus,
            degree,
            nonresidue,
            width: 16 / degree,
            domain,
        })
    }
}

/// Check the production projection, column EO, and row sumcheck.
///
/// Context is the byte encoding prescribed by the caller's ParComm transcript.
/// The claimed value is also the first field element in the QAINTLV1 wire format.
/// The caller must check that repeated occurrence when decoding the proof.
pub fn verify(
    builder: &mut CircuitBuilder,
    modulus: u64,
    parameter_digest: &[u8; 32],
    root: &Digest,
    context: &[Wire],
    point: &[Extension],
    claimed_value: &Extension,
    prefix: &InterleavedPrefix,
) -> Result<NativeClaim> {
    let field = PackedField::new(modulus)?;
    let columns = prefix
        .positive
        .len()
        .checked_add(1)
        .ok_or_else(|| anyhow!("invalid column count"))?;
    ensure!(
        columns.is_power_of_two() && (2..=128).contains(&columns),
        "invalid interleaved columns"
    );
    let column_log = columns.ilog2() as usize;
    let lane_log = field.degree.ilog2() as usize;
    let rows_end = point
        .len()
        .checked_sub(lane_log)
        .ok_or_else(|| anyhow!("interleaved point is too short"))?;
    let row_point = point
        .get(column_log..rows_end)
        .ok_or_else(|| anyhow!("invalid interleaved point shape"))?;
    ensure!(
        prefix.evaluations.len() == field.degree
            && prefix.negative.len() == columns - 1
            && prefix.rounds.len() == row_point.len(),
        "invalid QAINTLV1 prefix shape"
    );
    let prime = PrimeField::new(builder, modulus);
    for wire in root {
        builder.assert_true("canonical digest word", prime.lt(*wire, 1u64 << 32));
    }
    for &wire in context {
        builder.assert_true("canonical context byte", prime.lt(wire, 256));
    }
    for value in point
        .iter()
        .chain(std::iter::once(claimed_value))
        .chain(&prefix.evaluations)
        .chain(&prefix.positive)
        .chain(&prefix.negative)
        .chain(prefix.rounds.iter().flatten())
        .chain(std::iter::once(&prefix.final_value))
    {
        ensure!(
            value.len() == field.degree,
            "invalid extension degree in QAINTLV1"
        );
        for &limb in value {
            prime.constrain(limb);
        }
    }
    let arithmetic = Arithmetic::new(builder, field);
    let projected = arithmetic.projected_claim(&prefix.evaluations, &point[rows_end..]);
    arithmetic.assert_equal("packed lane projection", &projected, claimed_value);

    let mut transcript = Blake2s::new(builder);
    append_const(&mut transcript, builder, field.domain);
    append_const(&mut transcript, builder, parameter_digest);
    append_const(
        &mut transcript,
        builder,
        &(point.len() as u64).to_le_bytes(),
    );
    let bytes = word_bytes(builder, root, 4);
    append_bytes(&mut transcript, builder, &bytes);
    append_bytes(&mut transcript, builder, context);
    for value in point {
        append_field(&mut transcript, builder, field, value);
    }
    append_field(&mut transcript, builder, field, claimed_value);
    append_const(
        &mut transcript,
        builder,
        b"whole-matrix-interleaved-boolean-mle/v1",
    );
    append_const(&mut transcript, builder, &(columns as u64).to_le_bytes());
    for value in &prefix.evaluations {
        append_field(&mut transcript, builder, field, value);
    }
    let lane_challenge = challenge(&mut transcript, builder, field);

    append_const(&mut transcript, builder, b"block-packed-eo-cross");
    for value in prefix.positive.iter().chain(&prefix.negative) {
        append_field(&mut transcript, builder, field, value);
    }
    let column_challenge = challenge(&mut transcript, builder, field);
    // A zero first accepted EO challenge is outside this circuit's supported
    // transcript. The checked inverse ensures it cannot be skipped silently.
    let column_inverse = inverse_advice(builder, modulus, &column_challenge);
    let mut reduced = Vec::with_capacity(prefix.rounds.len());
    for round in &prefix.rounds {
        append_field(&mut transcript, builder, field, &round[0]);
        append_field(&mut transcript, builder, field, &round[1]);
        reduced.push(challenge(&mut transcript, builder, field));
    }

    let arithmetic = Arithmetic::new(builder, field);
    let one = arithmetic.one();
    arithmetic.assert_equal(
        "interleaved EO challenge inverse",
        &arithmetic.mul(&column_challenge, &column_inverse),
        &one,
    );
    let lane_powers = arithmetic.powers(&lane_challenge, field.degree);
    let lane_batch = arithmetic.dot(&lane_powers, &prefix.evaluations);
    let positive = arithmetic.eval_without_constant(&prefix.positive, &column_challenge);
    let negative = arithmetic.eval_without_constant(&prefix.negative, &column_inverse);
    let mut claim = arithmetic.add(&lane_batch, &arithmetic.add(&positive, &negative));
    for (message, coordinate) in prefix.rounds.iter().zip(&reduced) {
        let twice_constant = arithmetic.add(&message[0], &message[0]);
        let linear = arithmetic.sub(&arithmetic.sub(&claim, &twice_constant), &message[1]);
        claim = arithmetic.add(
            &message[0],
            &arithmetic.mul(
                coordinate,
                &arithmetic.add(&linear, &arithmetic.mul(coordinate, &message[1])),
            ),
        );
    }
    let weight = arithmetic.batch_weight(
        &point[..column_log],
        row_point,
        &reduced,
        &lane_powers,
        &column_challenge,
    );
    arithmetic.assert_equal(
        "terminal value times interleaved weight",
        &claim,
        &arithmetic.mul(&prefix.final_value, &weight),
    );
    let mut native_point = arithmetic.squares(column_inverse, column_log);
    native_point.reverse();
    native_point.extend(reduced);
    Ok(NativeClaim {
        point: native_point,
        value: prefix.final_value.clone(),
    })
}

fn append_bytes(transcript: &mut Blake2s, builder: &mut CircuitBuilder, bytes: &[Wire]) {
    transcript.append_const(builder, &(bytes.len() as u64).to_le_bytes());
    transcript.absorb(builder, bytes);
}

fn append_const(transcript: &mut Blake2s, builder: &mut CircuitBuilder, bytes: &[u8]) {
    transcript.append_const(builder, &(bytes.len() as u64).to_le_bytes());
    transcript.append_const(builder, bytes);
}

fn append_field(
    transcript: &mut Blake2s,
    builder: &mut CircuitBuilder,
    field: PackedField,
    value: &[Wire],
) {
    let bytes = word_bytes(builder, value, field.width);
    append_bytes(transcript, builder, &bytes);
}

/// The packed transcript resets its counter for each new challenge and
/// absorbs the complete accepted digest, including its second half.
fn challenge(
    transcript: &mut Blake2s,
    builder: &mut CircuitBuilder,
    field: PackedField,
) -> Extension {
    let mut prefix = transcript.clone();
    prefix.append_const(builder, b"challenge");
    let zero = builder.add_constant_64(0);
    let true_bit = builder.add_constant_64(1 << 63);
    let mut selected = [zero; 8];
    let mut output = vec![zero; field.degree];
    let mut found = zero;
    let mask = builder.add_constant_64(if field.width == 2 {
        0xffff
    } else {
        0x7fff_ffff
    });
    let modulus = builder.add_constant_64(field.modulus);
    for counter in (0..8u64).rev() {
        let mut hash = prefix.clone();
        hash.append_const(builder, &counter.to_le_bytes());
        let digest = hash.finish(builder);
        let mut accepted = true_bit;
        let limbs: Vec<_> = (0..field.degree)
            .map(|limb| {
                let offset = limb * field.width;
                let word = digest[offset / 4];
                let shifted = if offset % 4 == 0 {
                    word
                } else {
                    builder.shr(word, 16)
                };
                let limb = builder.band(shifted, mask);
                accepted = builder.band(accepted, builder.icmp_ult(limb, modulus));
                limb
            })
            .collect();
        for (prev, word) in selected.iter_mut().zip(digest) {
            *prev = builder.select(accepted, word, *prev);
        }
        for (prev, word) in output.iter_mut().zip(limbs) {
            *prev = builder.select(accepted, word, *prev);
        }
        found = builder.select(accepted, true_bit, found);
    }
    builder.assert_true("interleaved transcript rejection budget", found);
    let bytes = word_bytes(builder, &selected, 4);
    append_bytes(transcript, builder, &bytes);
    output
}

struct Arithmetic<'a> {
    builder: &'a CircuitBuilder,
    prime: PrimeField<'a>,
    field: PackedField,
    omega: u64,
}

impl<'a> Arithmetic<'a> {
    fn new(builder: &'a CircuitBuilder, field: PackedField) -> Self {
        let omega = pow_mod(
            field.nonresidue,
            (field.modulus - 1) / field.degree as u64,
            field.modulus,
        );
        Self {
            builder,
            prime: PrimeField::new(builder, field.modulus),
            field,
            omega,
        }
    }

    fn zero(&self) -> Extension {
        self.prime.ext_zero(self.field.degree)
    }
    fn one(&self) -> Extension {
        self.prime.ext_one(self.field.degree)
    }
    fn add(&self, a: &[Wire], b: &[Wire]) -> Extension {
        self.prime.ext_add(a, b)
    }
    fn sub(&self, a: &[Wire], b: &[Wire]) -> Extension {
        self.prime.ext_sub(a, b)
    }
    fn mul(&self, a: &[Wire], b: &[Wire]) -> Extension {
        self.prime.ext_mul(a, b, self.field.nonresidue)
    }

    fn assert_equal(&self, label: &'static str, a: &[Wire], b: &[Wire]) {
        for (&left, &right) in a.iter().zip(b) {
            self.builder.assert_eq(label, left, right);
        }
    }

    fn dot(&self, a: &[Extension], b: &[Extension]) -> Extension {
        a.iter()
            .zip(b)
            .fold(self.zero(), |sum, (x, y)| self.add(&sum, &self.mul(x, y)))
    }

    fn powers(&self, value: &[Wire], count: usize) -> Vec<Extension> {
        std::iter::successors(Some(self.one()), |power| Some(self.mul(power, value)))
            .take(count)
            .collect()
    }

    fn squares(&self, value: Extension, count: usize) -> Vec<Extension> {
        std::iter::successors(Some(value), |power| Some(self.mul(power, power)))
            .take(count)
            .collect()
    }

    fn frobenius(&self, value: &[Wire], power: usize) -> Extension {
        value
            .iter()
            .enumerate()
            .map(|(limb, &wire)| {
                let coefficient = pow_mod(self.omega, (power * limb) as u64, self.field.modulus);
                self.prime.mul(self.prime.constant(coefficient), wire)
            })
            .collect()
    }

    fn eval_without_constant(&self, coefficients: &[Extension], point: &[Wire]) -> Extension {
        // Horner's method with no constant term.
        coefficients.iter().rev().fold(self.zero(), |value, term| {
            self.mul(&self.add(&value, term), point)
        })
    }

    fn equality_table(&self, point: &[Extension]) -> Vec<Extension> {
        let mut weights = vec![self.one()];
        for coordinate in point {
            weights = weights
                .iter()
                .flat_map(|weight| {
                    let high = self.mul(weight, coordinate);
                    [self.sub(weight, &high), high]
                })
                .collect();
        }
        weights
    }

    fn projected_claim(&self, evaluations: &[Extension], low_point: &[Extension]) -> Extension {
        let degree = self.field.degree;
        let modulus = self.field.modulus;
        let inverse_degree = pow_mod(degree as u64, modulus - 2, modulus);
        let inverse_nonresidue = pow_mod(self.field.nonresidue, modulus - 2, modulus);
        let low = self.equality_table(low_point);
        let mut projected = self.zero();
        for (lane, weight) in low.iter().enumerate() {
            let mut value = self.zero();
            for (image, evaluation) in evaluations.iter().enumerate() {
                for (limb, &wire) in evaluation.iter().enumerate() {
                    // Frob^image, inverse DFT phase, division by degree, and
                    // multiplication by theta^-lane in the polynomial basis.
                    let position = (limb + degree - lane) % degree;
                    let phase = pow_mod(self.omega, ((image * position) % degree) as u64, modulus);
                    let factor = if limb < lane { inverse_nonresidue } else { 1 };
                    let scale = self
                        .prime
                        .constant((phase * inverse_degree % modulus) * factor % modulus);
                    value[position] = self.prime.add(value[position], self.prime.mul(wire, scale));
                }
            }
            projected = self.add(&projected, &self.mul(weight, &value));
        }
        projected
    }

    fn batch_weight(
        &self,
        column_point: &[Extension],
        row_point: &[Extension],
        reduced: &[Extension],
        lane_powers: &[Extension],
        column_challenge: &[Wire],
    ) -> Extension {
        let mut column_powers = self.squares(column_challenge.to_vec(), column_point.len());
        column_powers.reverse();
        let one = self.one();
        let mut result = self.zero();
        for (image, lane_power) in lane_powers.iter().enumerate() {
            let power = (self.field.degree - image) % self.field.degree;
            let mut weight = lane_power.clone();
            // Column equality weights form a tensor, so their dot product
            // with geometric powers is a product of one-variable dot products.
            for (point, monomial) in column_point.iter().zip(&column_powers) {
                let conjugate = self.frobenius(point, power);
                let factor = self.add(&self.sub(&one, &conjugate), &self.mul(monomial, &conjugate));
                weight = self.mul(&weight, &factor);
            }
            for (point, coordinate) in row_point.iter().zip(reduced) {
                let conjugate = self.frobenius(point, power);
                let low = self.sub(&one, &conjugate);
                let factor = self.add(&low, &self.mul(&self.sub(&conjugate, &low), coordinate));
                weight = self.mul(&weight, &factor);
            }
            result = self.add(&result, &weight);
        }
        result
    }
}

fn pow_mod(mut base: u64, mut exponent: u64, modulus: u64) -> u64 {
    let mut result = 1;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result * base % modulus;
        }
        exponent >>= 1;
        base = base * base % modulus;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::word::Word;
    use mikros_qafold::packed_koalabear::InterleavedPcs;
    use mikros_qafold::{
        ShortBaseField,
        koalabear::{KoalaBear, KoalaBearExt4},
    };

    #[test]
    fn f65521_lane_projection_matches_native_field() {
        use mikros_qafold::{FullPrime65521Ext8 as F, Prime65521 as B, ShortFieldElement};

        let field_element = |index: u64| {
            F::from_coefficients(std::array::from_fn(|j| {
                B::from_u64(9_157 * index + 12_391 * j as u64 + 17)
            }))
        };
        let evaluations: Vec<_> = (1..=8).map(field_element).collect();
        let point: Vec<_> = (9..=11).map(field_element).collect();
        let theta = F::from_coefficients(std::array::from_fn(|i| B::from_u64(u64::from(i == 1))));
        let theta_inverse = theta.try_inverse().unwrap();
        let omega_inverse = F::from_u64(57_852).try_inverse().unwrap();
        let mut theta_scale = F::from_u64(8).try_inverse().unwrap();
        let mut omega_step = F::one();
        let mut reference = F::zero();
        for lane in 0..8 {
            let mut sum = F::zero();
            let mut phase = F::one();
            for (image, &value) in evaluations.iter().enumerate() {
                sum += phase * value.frobenius(image);
                phase *= omega_step;
            }
            let low = point.iter().enumerate().fold(F::one(), |weight, (i, &p)| {
                let factor = if lane >> (2 - i) & 1 == 1 {
                    p
                } else {
                    F::one() - p
                };
                weight * factor
            });
            reference += low * sum * theta_scale;
            theta_scale *= theta_inverse;
            omega_step *= omega_inverse;
        }
        let builder = CircuitBuilder::new();
        let mut words = Vec::new();
        let mut alloc = |value: F| {
            value
                .coefficients()
                .iter()
                .map(|limb| {
                    let wire = builder.add_witness();
                    words.push((wire, limb.to_canonical_u64()));
                    wire
                })
                .collect::<Extension>()
        };
        let v: Vec<_> = evaluations.iter().copied().map(&mut alloc).collect();
        let p: Vec<_> = point.into_iter().map(&mut alloc).collect();
        let expected = alloc(reference);
        let arith = Arithmetic::new(&builder, PackedField::new(F65521).unwrap());
        let computed = arith.projected_claim(&v, &p);
        arith.assert_equal("F65521 packed projection", &computed, &expected);
        let circuit = builder.build();
        let mut witness = circuit.new_witness_filler();
        for (wire, word) in words {
            witness[wire] = Word::from_u64(word);
        }
        circuit.populate_wire_witness(&mut witness).unwrap();
    }

    #[test]
    fn matches_native_koalabear_interleaved_opening() {
        let log_n = 10;
        let columns: usize = 8;
        let lanes: usize = 4;
        let pcs = InterleavedPcs::new(log_n, columns, 32, [61; 32], 64).unwrap();
        let input = |index: usize| KoalaBear::from_u64((97 * index + 3) as u64);
        let context = b"parcomm QAINTLV1 prefix reference";
        let point: Vec<_> = (0..log_n)
            .map(|axis| {
                KoalaBearExt4::from_coefficients(std::array::from_fn(|lane| {
                    KoalaBear::from_u64((57 * axis + 13 * lane + 7) as u64)
                }))
            })
            .collect();
        let data = pcs.commit_from_fn(input).unwrap();
        let root = data.commitment();
        let proof = pcs.open_from_fn(data, &point, context, input).unwrap();
        let bytes = proof.to_bytes().unwrap();
        pcs.verify(&root, &point, proof.claimed_value, &bytes, context)
            .unwrap();
        assert_eq!(&bytes[..8], b"QAINTLV1");
        let mut builder = CircuitBuilder::new();
        let root_wires = std::array::from_fn(|_| builder.add_witness());
        let context_wires: Vec<_> = context.iter().map(|_| builder.add_witness()).collect();
        let mut words = Vec::new();
        let mut allocate = |value: KoalaBearExt4| {
            value
                .coefficients()
                .iter()
                .map(|limb| {
                    let wire = builder.add_witness();
                    words.push((wire, limb.to_canonical_u64()));
                    wire
                })
                .collect::<Extension>()
        };
        let point_wires: Vec<_> = point.iter().copied().map(&mut allocate).collect();
        let value = allocate(proof.claimed_value);
        let mut messages = bytes[8..]
            .chunks_exact(16)
            .map(|data| KoalaBearExt4::from_canonical_bytes(data).unwrap());
        assert_eq!(messages.next().unwrap(), proof.claimed_value);
        let evaluations = messages.by_ref().take(lanes).map(&mut allocate).collect();
        let positive = messages
            .by_ref()
            .take(columns - 1)
            .map(&mut allocate)
            .collect();
        let negative = messages
            .by_ref()
            .take(columns - 1)
            .map(&mut allocate)
            .collect();
        let row_log = log_n - columns.ilog2() as usize - lanes.ilog2() as usize;
        let rounds = (0..row_log)
            .map(|_| {
                [
                    allocate(messages.next().unwrap()),
                    allocate(messages.next().unwrap()),
                ]
            })
            .collect();
        let final_value = allocate(messages.next().unwrap());
        let prefix = InterleavedPrefix {
            evaluations,
            positive,
            negative,
            rounds,
            final_value,
        };
        let result = verify(
            &mut builder,
            KOALA_BEAR,
            &pcs.parameter_digest(),
            &root_wires,
            &context_wires,
            &point_wires,
            &value,
            &prefix,
        )
        .unwrap();
        assert_eq!(result.value, prefix.final_value);
        assert_eq!(result.point.len(), columns.ilog2() as usize + row_log);
        let circuit = builder.build();
        let mut witness = circuit.new_witness_filler();
        for (wire, bytes) in root_wires.into_iter().zip(root.root.chunks_exact(4)) {
            witness[wire] = Word::from_u64(u32::from_le_bytes(bytes.try_into().unwrap()).into());
        }
        for (wire, byte) in context_wires.into_iter().zip(context) {
            witness[wire] = Word::from_u64((*byte).into());
        }
        for (wire, word) in words {
            witness[wire] = Word::from_u64(word);
        }
        circuit.populate_wire_witness(&mut witness).unwrap();
        witness[prefix.final_value[0]].0 ^= 1;
        assert!(circuit.populate_wire_witness(&mut witness).is_err());
    }
}
