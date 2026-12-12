//! Binary-field constraints for the native QAFold arithmetic and reductions.
//! The caller binds the wires to the transcript and authenticates the codeword.
//! All input limbs must be canonical.

use binius_frontend::{CircuitBuilder, Wire};

use crate::field::PrimeField;

pub type Extension = Vec<Wire>;

pub struct LiteBulletRound {
    pub left_cross: Extension,
    pub right_cross: Extension,
    pub challenge: Extension,
    pub inverse: Extension,
}

pub struct LiteBulletOpening {
    pub rounds: Vec<LiteBulletRound>,
    pub left_value: Extension,
    pub right_value: Extension,
}

pub struct OpeningReduction<'a> {
    pub point: &'a [Extension],
    pub sampled_values: &'a [Extension],
    pub selection_point: &'a [Extension],
    pub batch_challenge: &'a Extension,
    pub freivalds_value: &'a Extension,
    pub message: &'a LiteBulletOpening,
    pub generator: &'a LiteBulletOpening,
    /// Public top generator indexed by (encoded row, message row).
    pub generator_matrix: &'a [Vec<u64>],
    pub terminal: &'a [Extension],
}

pub struct PcsAlgebra<'a> {
    builder: &'a CircuitBuilder,
    field: PrimeField<'a>,
    degree: usize,
    nonresidue: u64,
}

impl<'a> PcsAlgebra<'a> {
    pub fn new(builder: &'a CircuitBuilder, modulus: u64, degree: usize, nonresidue: u64) -> Self {
        Self {
            builder,
            field: PrimeField::new(builder, modulus),
            degree,
            nonresidue,
        }
    }

    pub fn check_claim_and_compute_freivalds(
        &self,
        point: &[Extension],
        claimed_value: &Extension,
        opening_vector: &[Extension],
        freivalds: &[Extension],
    ) -> Result<Extension, &'static str> {
        let columns = opening_vector.len();
        if !columns.is_power_of_two() || freivalds.len() != columns {
            return Err("invalid opening vector width");
        }
        let col_point = point
            .get(..columns.ilog2() as usize)
            .ok_or("invalid claim point length")?;
        let actual = self.evaluate_coefficients(opening_vector, col_point);
        self.assert_eq("opening claim", &actual, claimed_value);
        Ok(self.inner_product(opening_vector, freivalds))
    }

    /// Compute the exact extension elements absorbed as "sampled-values".
    /// The native all-rows opening is column-major.
    pub fn sample_all_rows(
        &self,
        n_encoded_rows: usize,
        encoded_entries: &[Wire],
        freivalds: &[Extension],
    ) -> Result<Vec<Extension>, &'static str> {
        if !n_encoded_rows.is_power_of_two()
            || n_encoded_rows.checked_mul(freivalds.len()) != Some(encoded_entries.len())
        {
            return Err("invalid all-rows codeword dimensions");
        }
        Ok((0..n_encoded_rows)
            .map(|row| {
                encoded_entries
                    .chunks_exact(n_encoded_rows)
                    .zip(freivalds)
                    .fold(self.zero(), |sum, (column, weight)| {
                        let term = self.scale_by_base(weight, column[row]);
                        self.field.ext_add(&sum, &term)
                    })
            })
            .collect())
    }

    pub fn verify_reductions_and_terminal(
        &self,
        opening: OpeningReduction<'_>,
    ) -> Result<(), &'static str> {
        let n_rows = opening.terminal.len();
        let n_encoded_rows = opening.sampled_values.len();
        if !n_rows.is_power_of_two() || !n_encoded_rows.is_power_of_two() {
            return Err("invalid reduction dimensions");
        }
        let row_log = n_rows.ilog2() as usize;
        let encoded_row_log = n_encoded_rows.ilog2() as usize;
        if opening.selection_point.len() != encoded_row_log
            || opening.message.rounds.len() != row_log
            || opening.generator.rounds.len() != encoded_row_log
            || opening.point.len() < row_log
            || opening.generator_matrix.len() != n_encoded_rows
            || opening
                .generator_matrix
                .iter()
                .any(|row| row.len() != n_rows)
        {
            return Err("invalid reduction or generator shape");
        }
        let selected = self.evaluate_coefficients(opening.sampled_values, opening.selection_point);
        let scaled_freivalds = self.mul(opening.batch_challenge, opening.freivalds_value);
        let combined = self.field.ext_add(&selected, &scaled_freivalds);
        self.verify_litebullet(&combined, opening.message);

        let (message_left, message_right) = Self::fold_points(opening.message);
        let row_point = &opening.point[opening.point.len() - row_log..];
        let opening_left_eval = self.tensor_inner_product(row_point, &message_left);
        let scaled_opening_left = self.mul(opening.batch_challenge, &opening_left_eval);
        let selection_left_eval = self
            .field
            .ext_sub(&opening.message.left_value, &scaled_opening_left);
        self.verify_litebullet(&selection_left_eval, opening.generator);

        let (generator_left, generator_right) = Self::fold_points(opening.generator);
        // Every encoded row is selected in order, so the sparse evaluation
        // equals the inner product of two monomial tensors.
        let expected_sparse = self.tensor_inner_product(opening.selection_point, &generator_left);
        self.assert_eq(
            "selection reduction",
            &expected_sparse,
            &opening.generator.left_value,
        );

        // A one-level statement directly checks the generator, leaving no
        // pending claims for recursive Decide.
        let row_values: Vec<_> = opening
            .generator_matrix
            .iter()
            .map(|row| {
                let row: Vec<_> = row
                    .iter()
                    .map(|&coefficient| {
                        let mut constant = self.zero();
                        constant[0] = self.field.constant(coefficient);
                        constant
                    })
                    .collect();
                self.evaluate_coefficients(&row, &message_left)
            })
            .collect();
        let gen_eval = self.evaluate_coefficients(&row_values, &generator_right);
        self.assert_eq(
            "QA generator evaluation",
            &gen_eval,
            &opening.generator.right_value,
        );

        let terminal_value = self.evaluate_coefficients(opening.terminal, &message_right);
        self.assert_eq(
            "terminal evaluation",
            &terminal_value,
            &opening.message.right_value,
        );
        Ok(())
    }

    pub fn zero(&self) -> Extension {
        self.field.ext_zero(self.degree)
    }

    pub fn one(&self) -> Extension {
        self.field.ext_one(self.degree)
    }

    pub fn mul(&self, left: &Extension, right: &Extension) -> Extension {
        self.field.ext_mul(left, right, self.nonresidue)
    }

    fn scale_by_base(&self, value: &Extension, scale: Wire) -> Extension {
        value
            .iter()
            .map(|&limb| self.field.mul(limb, scale))
            .collect()
    }

    pub fn assert_eq(&self, label: &'static str, left: &Extension, right: &Extension) {
        assert_eq!(left.len(), self.degree);
        assert_eq!(right.len(), self.degree);
        for (&x, &y) in left.iter().zip(right) {
            self.builder.assert_eq(label, x, y);
        }
    }

    // Raw ShortQaFoldPC uses monomial coefficients and MSB-first variable order.
    pub fn evaluate_coefficients(&self, values: &[Extension], point: &[Extension]) -> Extension {
        assert_eq!(values.len(), 1 << point.len());
        let mut active = values.to_vec();
        for challenge in point {
            let half = active.len() / 2;
            let (lower, upper) = active.split_at_mut(half);
            for (low, high) in lower.iter_mut().zip(upper) {
                *low = self.field.ext_add(low, &self.mul(high, challenge));
            }
            active.truncate(half);
        }
        active.pop().expect("verified nonempty coefficient vector")
    }

    pub fn tensor_inner_product(&self, left: &[Extension], right: &[Extension]) -> Extension {
        assert_eq!(left.len(), right.len());
        left.iter()
            .zip(right)
            .fold(self.one(), |product, (left, right)| {
                let term = self.field.ext_add(&self.one(), &self.mul(left, right));
                self.mul(&product, &term)
            })
    }

    pub fn inner_product(&self, left: &[Extension], right: &[Extension]) -> Extension {
        self.field
            .ext_dot(left, right, self.degree, self.nonresidue)
    }

    /// Tensor of monomials in MSB-first coordinate order, including the constant one.
    pub fn tensor_weights(&self, point: &[Extension]) -> Vec<Extension> {
        let mut weights = vec![self.one()];
        for coordinate in point.iter().rev() {
            let high: Vec<_> = weights
                .iter()
                .map(|weight| self.mul(weight, coordinate))
                .collect();
            weights.extend(high);
        }
        weights
    }

    /// Monomial weight at an in-range, transcript-derived row index.
    pub fn sparse_monomial_weight(&self, point: &[Extension], row: Wire) -> Extension {
        let one = self.one();
        point
            .iter()
            .rev()
            .enumerate()
            .fold(self.one(), |weight, (bit, coordinate)| {
                let select_coordinate = self.builder.shl(row, 63 - bit as u32);
                let factor = coordinate
                    .iter()
                    .zip(&one)
                    .map(|(&coordinate, &identity)| {
                        self.builder.select(select_coordinate, coordinate, identity)
                    })
                    .collect();
                self.mul(&weight, &factor)
            })
    }

    pub fn verify_litebullet(&self, value: &Extension, proof: &LiteBulletOpening) {
        let mut expected = value.clone();
        for round in &proof.rounds {
            let product = self.mul(&round.challenge, &round.inverse);
            self.assert_eq("LiteBullet challenge inverse", &product, &self.one());
            let left = self.mul(&round.left_cross, &round.challenge);
            let right = self.mul(&round.right_cross, &round.inverse);
            let cross_sum = self.field.ext_add(&left, &right);
            expected = self.field.ext_add(&expected, &cross_sum);
        }
        let actual = self.mul(&proof.left_value, &proof.right_value);
        self.assert_eq("LiteBullet terminal product", &actual, &expected);
    }

    pub fn fold_points(proof: &LiteBulletOpening) -> (Vec<Extension>, Vec<Extension>) {
        proof
            .rounds
            .iter()
            .map(|r| (r.inverse.clone(), r.challenge.clone()))
            .unzip()
    }
}

/// Compute prover-side inverse advice in the exact native QAFold basis.
/// The constraint system independently checks the multiplication identity.
pub fn inverse_witness(modulus: u64, coefficients: &[u64]) -> Result<Vec<u64>, &'static str> {
    use mikros_qafold::{Prime65521, koalabear::KoalaBear};

    match modulus {
        crate::field::F65521 => inverse_in_native_field::<Prime65521>(coefficients),
        crate::field::KOALA_BEAR => inverse_in_native_field::<KoalaBear>(coefficients),
        _ => Err("unsupported QAFold field modulus"),
    }
}

fn inverse_in_native_field<B>(coefficients: &[u64]) -> Result<Vec<u64>, &'static str>
where
    B: mikros_qafold::ShortBaseField,
{
    use mikros_qafold::ShortExtensionField;

    if coefficients.len() != B::EXTENSION_DEGREE {
        return Err("wrong extension element width");
    }
    let basis = coefficients
        .iter()
        .map(|&value| B::from_canonical_u64_checked(value).ok_or("noncanonical inverse input"))
        .collect::<Result<Vec<_>, _>>()?;
    let value = B::Extension::from_basis_coefficients_fn(|index| basis[index]);
    let inverse = ShortExtensionField::<B>::try_inverse(value).ok_or("zero inverse input")?;
    Ok(inverse
        .basis_coefficients()
        .iter()
        .map(|&value| value.to_canonical_u64())
        .collect())
}

/// Allocate native inverse advice directly from the circuit's challenge wires.
/// Use in a LiteBullet round so its product check constrains the hint.
pub fn inverse_advice(builder: &CircuitBuilder, modulus: u64, value: &[Wire]) -> Extension {
    let field = PrimeField::new(builder, modulus);
    let inverse = builder.call_hint(ExtensionInverse, &[modulus as usize, value.len()], value);
    for &limb in &inverse {
        field.constrain(limb);
    }
    inverse
}

struct ExtensionInverse;

impl binius_frontend::Hint for ExtensionInverse {
    const NAME: &'static str = "parcomm-qafold/short-field-extension-inverse/v1";

    fn shape(&self, dimensions: &[usize]) -> (usize, usize) {
        (dimensions[1], dimensions[1])
    }

    fn execute(
        &self,
        dimensions: &[usize],
        inputs: &[binius_core::Word],
        outputs: &mut [binius_core::Word],
    ) {
        let coefficients: Vec<_> = inputs.iter().map(|value| value.as_u64()).collect();
        let inverse = inverse_witness(dimensions[0] as u64, &coefficients);
        for (index, output) in outputs.iter_mut().enumerate() {
            let coefficient = inverse.as_ref().map_or(0, |value| value[index]);
            *output = binius_core::Word::from_u64(coefficient);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::word::Word;

    #[test]
    fn native_inverse_advice_satisfies_the_binary_circuit() {
        for (modulus, degree, nonresidue) in [
            (crate::field::F65521, 8, 17),
            (crate::field::KOALA_BEAR, 4, 3),
        ] {
            let builder = CircuitBuilder::new();
            let algebra = PcsAlgebra::new(&builder, modulus, degree, nonresidue);
            let challenge: Extension = (0..degree).map(|_| builder.add_witness()).collect();
            for &coefficient in &challenge {
                algebra.field.constrain(coefficient);
            }
            let inverse = inverse_advice(&builder, modulus, &challenge);
            algebra.assert_eq(
                "test native extension inverse",
                &algebra.mul(&challenge, &inverse),
                &algebra.one(),
            );
            let circuit = builder.build();
            let mut witness = circuit.new_witness_filler();
            for (index, &coefficient) in challenge.iter().enumerate() {
                witness[coefficient] = Word::from_u64(modulus - 2 - 3 * index as u64);
            }
            circuit.populate_wire_witness(&mut witness).unwrap();

            for &coefficient in &challenge {
                witness[coefficient] = Word::from_u64(0);
            }
            assert!(circuit.populate_wire_witness(&mut witness).is_err());
        }
    }
}
