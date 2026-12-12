//! Binary constraints for the packed-field native QFSHORT2 opening.

use anyhow::{Result, anyhow, ensure};
use binius_core::Word;
use binius_frontend::{CircuitBuilder, Wire, WitnessFiller};
use mikros_qafold::{
    ShortBaseField,
    qafold_short::ShortQaCode,
    qafold_short_pc::{
        ShortQaBaseRows, ShortQaExtensionRows, ShortQaFoldOpeningProof, ShortQaFoldParameters,
        ShortQaMerklePath,
    },
};

use crate::{
    field::{F65521, KOALA_BEAR, PrimeField},
    hashes::{self, Digest},
    pcs_algebra::{Extension, LiteBulletOpening, LiteBulletRound, PcsAlgebra, inverse_advice},
    sampler::sample_without_replacement,
    transcript::Transcript,
};

#[derive(Clone, Copy)]
pub struct FieldShape {
    pub modulus: u64,
    pub degree: usize,
    pub nonresidue: u64,
    pub limb_bytes: usize,
}

impl FieldShape {
    pub fn for_modulus(modulus: u64) -> Result<Self> {
        let (degree, nonresidue, limb_bytes) = match modulus {
            F65521 => (8, 17, 2),
            KOALA_BEAR => (4, 3, 4),
            _ => return Err(anyhow!("unsupported packed QAFold field")),
        };
        Ok(Self {
            modulus,
            degree,
            nonresidue,
            limb_bytes,
        })
    }

    pub fn alloc_private(self, builder: &CircuitBuilder) -> Extension {
        let prime = PrimeField::new(builder, self.modulus);
        (0..self.degree)
            .map(|_| {
                let limb = builder.add_witness();
                prime.constrain(limb);
                limb
            })
            .collect()
    }

    pub fn fill<B: ShortBaseField>(self, filler: &mut WitnessFiller<'_>, wires: &[Wire], value: B) {
        assert_eq!(wires.len(), self.degree);
        let packed = value.to_canonical_u128();
        let width = 8 * self.limb_bytes;
        let mask = (1u128 << width) - 1;
        for (index, &wire) in wires.iter().enumerate() {
            filler[wire] = Word::from_u64(((packed >> (index * width)) & mask) as u64);
        }
    }
}

#[derive(Clone, Copy)]
pub struct RoundShape {
    pub message_rows: usize,
    pub encoded_rows: usize,
    pub columns: usize,
    pub queries: usize,
}

pub struct OpeningShape {
    pub field: FieldShape,
    pub parameter_digest: [u8; 32],
    /// Top level first, terminal level last.
    pub rounds: Vec<RoundShape>,
}

impl OpeningShape {
    pub fn from_parameters<B: ShortBaseField<Extension = B>>(
        pp: &ShortQaFoldParameters<B>,
    ) -> Result<Self> {
        ensure!(
            B::EXTENSION_DEGREE == 1 && B::CANONICAL_BYTES == 16,
            "expected a packed native field"
        );
        let field = FieldShape::for_modulus(u64::try_from(B::MODULUS)?)?;
        let sequence = &pp.sequence;
        let levels = sequence.codes().len();
        let mut rounds = Vec::with_capacity(levels);
        for (level, code) in sequence.codes().iter().enumerate().rev() {
            let encoded_rows = code.codeword_len()?;
            rounds.push(RoundShape {
                message_rows: code.message_len(),
                encoded_rows,
                columns: if level + 1 == levels {
                    sequence.base_columns()?
                } else {
                    sequence.extension_columns()
                },
                queries: sequence.num_queries(level, pp.security_bits, encoded_rows)?,
            });
        }
        Ok(Self {
            field,
            parameter_digest: pp.parameter_digest,
            rounds,
        })
    }
}

/// A generator MLE claim passed to native recursive Decide.
#[derive(Clone)]
pub struct PendingH {
    pub level: usize,
    pub value: Extension,
    pub left_point: Vec<Extension>,
    pub right_point: Vec<Extension>,
}

struct RoundWitness {
    shape: RoundShape,
    root: Digest,
    // Native Partial is row-major. AllRows is transposed when filling wires.
    rows: Vec<Vec<Extension>>,
    paths: Vec<Vec<[Wire; 4]>>,
}

pub struct OpeningWitness {
    field: FieldShape,
    rounds: Vec<RoundWitness>,
    responses: Vec<Extension>,
    terminal: Vec<Extension>,
}

/// Private continuation of the first round. These wires come from the
/// top-level reduction, never from a new, prover-supplied statement.
pub(crate) struct SwitchContinuation {
    pub transcript: Transcript,
    pub root: Digest,
    pub point: Vec<Extension>,
    pub value: Extension,
}

pub fn read_response(
    builder: &mut CircuitBuilder,
    transcript: &mut Transcript,
    responses: &mut impl Iterator<Item = Extension>,
) -> Result<Extension> {
    let value = responses
        .next()
        .ok_or_else(|| anyhow!("native response schedule exhausted"))?;
    transcript.extension(builder, b"response", &value);
    Ok(value)
}

pub fn read_litebullet(
    builder: &mut CircuitBuilder,
    transcript: &mut Transcript,
    field: FieldShape,
    responses: &mut impl Iterator<Item = Extension>,
    domain: Option<&[u8]>,
    challenge_label: &[u8],
    log_len: usize,
) -> Result<LiteBulletOpening> {
    if let Some(label) = domain {
        transcript.public_bytes(builder, b"litebullet-domain", label);
    }
    let mut rounds = Vec::with_capacity(log_len);
    for _ in 0..log_len {
        let left_cross = read_response(builder, transcript, responses)?;
        let right_cross = read_response(builder, transcript, responses)?;
        let challenge = transcript.packed_challenge(builder, field.modulus, challenge_label, true);
        let inverse = inverse_advice(builder, field.modulus, &challenge);
        rounds.push(LiteBulletRound {
            left_cross,
            right_cross,
            challenge,
            inverse,
        });
    }
    Ok(LiteBulletOpening {
        rounds,
        left_value: read_response(builder, transcript, responses)?,
        right_value: read_response(builder, transcript, responses)?,
    })
}

/// Replay the packed QAFold opening. Non-base generator claims must be passed
/// to the Decide circuit. The terminal vector and the base generator are checked here.
pub fn constrain_opening<B: ShortBaseField<Extension = B>>(
    builder: &mut CircuitBuilder,
    shape: &OpeningShape,
    root: &Digest,
    point: &[Extension],
    value: &Extension,
    base_code: &ShortQaCode<B>,
) -> Result<(OpeningWitness, Vec<PendingH>)> {
    let (opening, pending, _) =
        constrain_opening_with_switch(builder, shape, root, point, value, base_code, None)?;
    Ok((opening, pending))
}

/// With a prebound W root, run only the top reduction. The next stage
/// consumes the live transcript and checks H and W together at each switch.
pub(crate) fn constrain_opening_with_switch<B: ShortBaseField<Extension = B>>(
    builder: &mut CircuitBuilder,
    shape: &OpeningShape,
    root: &Digest,
    point: &[Extension],
    value: &Extension,
    base_code: &ShortQaCode<B>,
    first_switch: Option<(Digest, [u8; 32])>,
) -> Result<(OpeningWitness, Vec<PendingH>, Option<SwitchContinuation>)> {
    ensure!(!shape.rounds.is_empty(), "empty QAFold code sequence");
    let field = shape.field;
    ensure!(
        value.len() == field.degree
            && point
                .iter()
                .all(|coordinate| coordinate.len() == field.degree),
        "invalid native statement field width"
    );
    let levels = shape.rounds.len();
    let opening_rounds = if first_switch.is_some() {
        ensure!(
            (2..=3).contains(&levels),
            "expected one or two merged switches"
        );
        &shape.rounds[..1]
    } else {
        &shape.rounds[..]
    };
    let mut point_width = point.len();
    let mut response_count = 0;
    for round in opening_rounds {
        ensure!(
            round.columns.is_power_of_two()
                && round.message_rows.is_power_of_two()
                && round.encoded_rows.is_power_of_two()
                && round.queries > 0
                && round.encoded_rows >= round.message_rows
                && round.queries <= round.encoded_rows,
            "invalid native round dimensions"
        );
        let message_log = round.message_rows.ilog2() as usize;
        ensure!(
            point_width == message_log + round.columns.ilog2() as usize,
            "invalid folding dimension"
        );
        point_width = message_log;
        response_count +=
            round.columns + 2 * message_log + 2 * round.encoded_rows.ilog2() as usize + 4;
    }
    let final_rows = if first_switch.is_some() {
        0
    } else {
        1 << point_width
    };
    let terminal: Vec<_> = (0..final_rows)
        .map(|_| field.alloc_private(builder))
        .collect();
    let responses: Vec<_> = (0..response_count)
        .map(|_| field.alloc_private(builder))
        .collect();
    let rounds: Vec<_> = opening_rounds
        .iter()
        .copied()
        .enumerate()
        .map(|(index, shape)| {
            let root = if index == 0 {
                *root
            } else {
                std::array::from_fn(|_| builder.add_witness())
            };
            let rows = (0..shape.queries)
                .map(|_| {
                    (0..shape.columns)
                        .map(|_| field.alloc_private(builder))
                        .collect()
                })
                .collect();
            let paths = if shape.queries == shape.encoded_rows {
                Vec::new()
            } else {
                (0..shape.queries)
                    .map(|_| {
                        (0..shape.encoded_rows.ilog2())
                            .map(|_| std::array::from_fn(|_| builder.add_witness()))
                            .collect()
                    })
                    .collect()
            };
            RoundWitness {
                shape,
                root,
                rows,
                paths,
            }
        })
        .collect();

    let mut transcript = Transcript::new(builder, field.limb_bytes);
    if let Some((_, setup_digest)) = &first_switch {
        transcript.public_bytes(
            builder,
            b"single-switch-domain",
            b"parcomm/qafold/one-switch/blake2s/v1",
        );
        transcript.public_bytes(builder, b"single-switch-setup", setup_digest);
    }
    transcript.public_bytes(builder, b"parameters", &shape.parameter_digest);
    transcript.digest(builder, b"commitment", root);
    transcript.extensions(builder, b"point", point);
    transcript.extension(builder, b"claimed-value", value);
    let last_binding = match &first_switch {
        Some((root, _)) => (b"extension-root".as_slice(), *root),
        None => (
            b"terminal-vector".as_slice(),
            hashes::terminal_vector(builder, &terminal, field.limb_bytes),
        ),
    };
    let mut response_cursor = responses.iter().cloned();
    let mut current_point = point.to_vec();
    let mut current_value = value.clone();
    let mut pending = Vec::with_capacity(levels - 1);
    for (index, round) in rounds.iter().enumerate() {
        transcript.digest(builder, b"round-root", &round.root);
        let opening_vector = (0..round.shape.columns)
            .map(|_| read_response(builder, &mut transcript, &mut response_cursor))
            .collect::<Result<Vec<_>>>()?;
        let freivalds = (0..round.shape.columns)
            .map(|_| transcript.packed_challenge(builder, field.modulus, b"freivalds", false))
            .collect::<Vec<_>>();
        let (kind, next) = match rounds.get(index + 1) {
            Some(next) => (b"extension-root".as_slice(), &next.root),
            None => (last_binding.0, &last_binding.1),
        };
        transcript.public_bytes(builder, b"next-layer-kind", kind);
        transcript.digest(builder, b"next-layer-binding", next);
        let seed = transcript.challenge_digest(builder, b"row-selection");
        let complete = round.shape.queries == round.shape.encoded_rows;
        let sampled_indices = if complete {
            let computed = hashes::packed_tree(builder, &round.rows, field.limb_bytes, index != 0);
            for (&actual, &expected) in computed.iter().zip(&round.root) {
                builder.assert_eq("complete native codeword root", actual, expected);
            }
            Vec::new()
        } else {
            let indices = sample_without_replacement(
                builder,
                &seed,
                round.shape.queries,
                round.shape.encoded_rows,
            );
            hashes::authenticate_packed_rows(
                builder,
                &round.rows,
                field.limb_bytes,
                index != 0,
                &indices,
                &round.paths,
                &round.root,
            );
            indices
        };
        let (freivalds_value, sampled_values) = {
            let algebra = PcsAlgebra::new(builder, field.modulus, field.degree, field.nonresidue);
            let value = algebra
                .check_claim_and_compute_freivalds(
                    &current_point,
                    &current_value,
                    &opening_vector,
                    &freivalds,
                )
                .map_err(|error| anyhow!(error))?;
            let rows = round
                .rows
                .iter()
                .map(|row| algebra.inner_product(row, &freivalds))
                .collect::<Vec<_>>();
            (value, rows)
        };
        transcript.extensions(builder, b"sampled-values", &sampled_values);
        let selection_log = round.shape.queries.next_power_of_two().ilog2();
        let selection_point = (0..selection_log)
            .map(|_| transcript.packed_challenge(builder, field.modulus, b"selection-left", false))
            .collect::<Vec<_>>();
        let rho = transcript.packed_challenge(builder, field.modulus, b"opening-batch", false);
        let message = read_litebullet(
            builder,
            &mut transcript,
            field,
            &mut response_cursor,
            Some(b"message-litebullet"),
            b"litebullet-fold",
            round.shape.message_rows.ilog2() as usize,
        )?;
        let generator = read_litebullet(
            builder,
            &mut transcript,
            field,
            &mut response_cursor,
            Some(b"generator-litebullet"),
            b"litebullet-fold",
            round.shape.encoded_rows.ilog2() as usize,
        )?;
        let algebra = PcsAlgebra::new(builder, field.modulus, field.degree, field.nonresidue);
        let prime = PrimeField::new(builder, field.modulus);
        let selection_weights = algebra.tensor_weights(&selection_point);
        let selected =
            algebra.inner_product(&selection_weights[..sampled_values.len()], &sampled_values);
        let combined = prime.ext_add(&selected, &algebra.mul(&rho, &freivalds_value));
        algebra.verify_litebullet(&combined, &message);
        let (message_left, next_point) = PcsAlgebra::fold_points(&message);
        let row_point = &current_point[round.shape.columns.ilog2() as usize..];
        let opening_left = algebra.tensor_inner_product(row_point, &message_left);
        let selection_left = prime.ext_sub(&message.left_value, &algebra.mul(&rho, &opening_left));
        algebra.verify_litebullet(&selection_left, &generator);
        let (generator_left, generator_right) = PcsAlgebra::fold_points(&generator);
        let sparse = if complete {
            algebra.tensor_inner_product(&selection_point, &generator_left)
        } else {
            sampled_indices.iter().zip(selection_weights).fold(
                algebra.zero(),
                |sum, (&index, weight)| {
                    let term = algebra.sparse_monomial_weight(&generator_left, index);
                    prime.ext_add(&sum, &algebra.mul(&weight, &term))
                },
            )
        };
        algebra.assert_eq(
            "native generator sparse selection",
            &sparse,
            &generator.left_value,
        );
        let claim = PendingH {
            level: levels - 1 - index,
            value: generator.right_value,
            left_point: generator_right,
            right_point: message_left,
        };
        if claim.level == 0 {
            constrain_generator(builder, field, &claim, base_code)?;
        } else {
            pending.push(claim);
        }
        current_point = next_point;
        current_value = message.right_value;
    }
    ensure!(
        response_cursor.next().is_none(),
        "unused native response wires"
    );
    let continuation = if let Some((root, _)) = first_switch {
        Some(SwitchContinuation {
            transcript,
            root,
            point: current_point,
            value: current_value,
        })
    } else {
        let algebra = PcsAlgebra::new(builder, field.modulus, field.degree, field.nonresidue);
        let terminal_value = algebra.evaluate_coefficients(&terminal, &current_point);
        algebra.assert_eq(
            "native terminal vector evaluation",
            &terminal_value,
            &current_value,
        );
        None
    };
    Ok((
        OpeningWitness {
            field,
            rounds,
            responses,
            terminal,
        },
        pending,
        continuation,
    ))
}

impl OpeningWitness {
    /// Fill the wire layout from the native parser, with no public proof data.
    pub fn fill<B: ShortBaseField<Extension = B>>(
        &self,
        filler: &mut WitnessFiller<'_>,
        proof: &ShortQaFoldOpeningProof<B>,
    ) -> Result<()> {
        ensure!(
            B::MODULUS == self.field.modulus as u128 && B::CANONICAL_BYTES == 16,
            "native opening field does not match the circuit"
        );
        ensure!(
            proof.extension_rounds.len() + 1 == self.rounds.len(),
            "wrong native round count"
        );
        ensure!(
            proof.responses.len() == self.responses.len()
                && proof.base_vector.len() == self.terminal.len(),
            "wrong native response or terminal vector count"
        );
        for (wires, &value) in self
            .responses
            .iter()
            .zip(&proof.responses)
            .chain(self.terminal.iter().zip(&proof.base_vector))
        {
            self.field.fill(filler, wires, value);
        }
        match &proof.top_round.rows {
            ShortQaBaseRows::Partial(rows) => self.rounds[0].fill_partial(
                self.field,
                filler,
                rows.iter().map(|query| (query.row.as_slice(), &query.path)),
            )?,
            ShortQaBaseRows::AllRows {
                encoded_entries,
                n_rows,
                n_cols,
            } => self.rounds[0].fill_all(self.field, filler, encoded_entries, *n_rows, *n_cols)?,
        }
        for (witness, native) in self.rounds[1..].iter().zip(&proof.extension_rounds) {
            for (&wire, word) in witness.root.iter().zip(native.root.chunks_exact(4)) {
                filler[wire] = Word::from_u64(u32::from_le_bytes(word.try_into().unwrap()).into());
            }
            match &native.rows {
                ShortQaExtensionRows::Partial(rows) => witness.fill_partial(
                    self.field,
                    filler,
                    rows.iter().map(|query| (query.row.as_slice(), &query.path)),
                )?,
                ShortQaExtensionRows::AllRows {
                    encoded_entries,
                    n_rows,
                    n_cols,
                } => witness.fill_all(self.field, filler, encoded_entries, *n_rows, *n_cols)?,
            }
        }
        Ok(())
    }
}

impl RoundWitness {
    fn fill_partial<'a, B: ShortBaseField + 'a>(
        &self,
        field: FieldShape,
        filler: &mut WitnessFiller<'_>,
        rows: impl ExactSizeIterator<Item = (&'a [B], &'a ShortQaMerklePath)>,
    ) -> Result<()> {
        ensure!(
            !self.paths.is_empty() && rows.len() == self.rows.len(),
            "wrong sampled row count"
        );
        for ((symbols, path), (row_wires, path_wires)) in
            rows.zip(self.rows.iter().zip(&self.paths))
        {
            ensure!(
                symbols.len() == row_wires.len() && path.siblings.len() == path_wires.len(),
                "wrong sampled row or path shape"
            );
            for (wires, &value) in row_wires.iter().zip(symbols) {
                field.fill(filler, wires, value);
            }
            for (wires, bytes) in path_wires.iter().zip(&path.siblings) {
                filler.pack_bytes_le(wires, bytes);
            }
        }
        Ok(())
    }

    fn fill_all<B: ShortBaseField>(
        &self,
        field: FieldShape,
        filler: &mut WitnessFiller<'_>,
        codeword: &[B],
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        ensure!(
            self.paths.is_empty()
                && rows == self.shape.encoded_rows
                && columns == self.shape.columns
                && rows.checked_mul(columns) == Some(codeword.len()),
            "wrong complete codeword shape"
        );
        for (row, row_wires) in self.rows.iter().enumerate() {
            for (column, wires) in row_wires.iter().enumerate() {
                field.fill(filler, wires, codeword[column * rows + row]);
            }
        }
        Ok(())
    }
}

/// Direct evaluation of a trusted systematic QA generator from its alpha blocks.
/// The unnormalized WHT of a monomial tensor factors into terms 1+x and 1−x.
pub fn constrain_generator<B: ShortBaseField<Extension = B>>(
    builder: &CircuitBuilder,
    field: FieldShape,
    claim: &PendingH,
    code: &ShortQaCode<B>,
) -> Result<()> {
    let n = code.message_len();
    let row_log = n.ilog2() as usize;
    let block_log = code.alphas().len().ilog2() as usize;
    ensure!(
        claim.right_point.len() == row_log
            && claim.left_point.len() == row_log + block_log
            && B::MODULUS == field.modulus as u128
            && B::CANONICAL_BYTES == 16,
        "wrong QA generator evaluation dimensions"
    );
    let alg = PcsAlgebra::new(builder, field.modulus, field.degree, field.nonresidue);
    let prime = PrimeField::new(builder, field.modulus);
    let (left_block, left_row) = claim.left_point.split_at(block_log);
    let block_weights = alg.tensor_weights(left_block);
    let left = walsh_weights(&alg, &prime, left_row);
    let right = walsh_weights(&alg, &prime, &claim.right_point);
    let width = 8 * field.limb_bytes;
    let mask = (1u128 << width) - 1;
    let mut sum = alg.zero();
    for (frequency, (left, right)) in left.iter().zip(right).enumerate() {
        let alpha = code.alphas().iter().zip(&block_weights).fold(
            alg.zero(),
            |accumulator, (block, weight)| {
                let packed = block[frequency].to_canonical_u128();
                let coefficients: Extension = (0..field.degree)
                    .map(|index| prime.constant(((packed >> (index * width)) & mask) as u64))
                    .collect();
                prime.ext_add(&accumulator, &alg.mul(&coefficients, weight))
            },
        );
        let weighted = alg.mul(&alg.mul(left, &right), &alpha);
        sum = prime.ext_add(&sum, &weighted);
    }
    alg.assert_eq("native QA generator evaluation", &sum, &claim.value);
    Ok(())
}

fn walsh_weights(
    algebra: &PcsAlgebra<'_>,
    field: &PrimeField<'_>,
    point: &[Extension],
) -> Vec<Extension> {
    let one = algebra.one();
    let mut weights = vec![one.clone()];
    for coordinate in point.iter().rev() {
        let plus = field.ext_add(&one, coordinate);
        let minus = field.ext_sub(&one, coordinate);
        let high: Vec<_> = weights
            .iter()
            .map(|weight| algebra.mul(weight, &minus))
            .collect();
        for weight in &mut weights {
            *weight = algebra.mul(weight, &plus);
        }
        weights.extend(high);
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::verify::verify_constraints;
    use mikros_qafold::{FullPrime65521Ext8, ShortQaFoldPC, koalabear::KoalaBearExt4};
    use rand08::{RngCore, SeedableRng, rngs::StdRng};

    fn sample<B: ShortBaseField>(rng: &mut StdRng) -> B {
        loop {
            let mut bytes = [0; 16];
            rng.fill_bytes(&mut bytes);
            if let Some(value) = B::from_uniform_bytes(&bytes) {
                return value;
            }
        }
    }

    fn assert_native_opening<B: ShortBaseField<Extension = B>>(
        witness_len: usize,
        terminal_rows: usize,
        security_bits: usize,
        partial_top: bool,
    ) {
        let mut rng = StdRng::seed_from_u64(42);
        let pc = ShortQaFoldPC::<B>::new(witness_len, 4, 2, security_bits)
            .unwrap()
            .with_terminal_message_limit(terminal_rows)
            .unwrap();
        let (pp, _) = pc.setup(&mut rng).unwrap();
        let shape = OpeningShape::from_parameters(&pp).unwrap();
        assert_eq!(shape.rounds.len(), 2);
        assert_eq!(
            shape.rounds[0].queries < shape.rounds[0].encoded_rows,
            partial_top,
            "top queries {} of {}",
            shape.rounds[0].queries,
            shape.rounds[0].encoded_rows
        );
        let point = (0..witness_len.ilog2())
            .map(|_| sample::<B>(&mut rng))
            .collect::<Vec<_>>();
        let message = (0..witness_len).map(|_| sample::<B>(&mut rng)).collect();
        let (commitment, cache) = pc.commit_owned(&pp, message).unwrap();
        let (value, native_proof) = pc.open(&pp, &commitment, &point, cache).unwrap();
        let native = pc
            .verify_opening_reduction(&pp, &commitment, &point, value, &native_proof)
            .unwrap();
        assert!(native.ok);

        let mut builder = CircuitBuilder::new();
        let packed_point = point
            .iter()
            .map(|_| shape.field.alloc_private(&builder))
            .collect::<Vec<_>>();
        let packed_value = shape.field.alloc_private(&builder);
        let root: Digest = std::array::from_fn(|_| builder.add_witness());
        let (opening, pending) = constrain_opening(
            &mut builder,
            &shape,
            &root,
            &packed_point,
            &packed_value,
            &pp.sequence.codes()[0],
        )
        .unwrap();
        assert_eq!(native.pending_h_claims.len(), pending.len());
        // Discharge the pending non-base checks directly on this small test
        // geometry so this comparison does not rely on the Decide circuit.
        for pending in &pending {
            constrain_generator(
                &builder,
                shape.field,
                pending,
                &pp.sequence.codes()[pending.level],
            )
            .unwrap();
        }
        let algebra = PcsAlgebra::new(
            &builder,
            shape.field.modulus,
            shape.field.degree,
            shape.field.nonresidue,
        );
        let mut pending_wires = Vec::new();
        for (actual, expected) in pending.iter().zip(&native.pending_h_claims) {
            assert_eq!(actual.level, expected.level);
            for (actual, &expected) in actual
                .left_point
                .iter()
                .zip(&expected.left_point)
                .chain(actual.right_point.iter().zip(&expected.right_point))
                .chain(std::iter::once((&actual.value, &expected.value)))
            {
                let expected_wire = shape.field.alloc_private(&builder);
                algebra.assert_eq(
                    "native pending H value or coordinate",
                    actual,
                    &expected_wire,
                );
                pending_wires.push((expected_wire, expected));
            }
        }

        let circuit = builder.build();
        let mut filler = circuit.new_witness_filler();
        for (wires, &value) in packed_point.iter().zip(&point) {
            shape.field.fill(&mut filler, wires, value);
        }
        shape.field.fill(&mut filler, &packed_value, value);
        for (&wire, word) in root.iter().zip(commitment.root.chunks_exact(4)) {
            filler[wire] = Word::from_u64(u32::from_le_bytes(word.try_into().unwrap()).into());
        }
        for (wires, value) in pending_wires {
            shape.field.fill(&mut filler, &wires, value);
        }
        opening.fill(&mut filler, &native_proof).unwrap();
        circuit.populate_wire_witness(&mut filler).unwrap();
        verify_constraints(circuit.constraint_system(), filler.value_vec()).unwrap();
        if partial_top {
            let mut altered = native_proof.clone();
            let ShortQaBaseRows::Partial(rows) = &mut altered.top_round.rows else {
                panic!("test promised a sampled top round");
            };
            rows[0].path.siblings[0][0] ^= 1;
            opening.fill(&mut filler, &altered).unwrap();
            let error = circuit.populate_wire_witness(&mut filler).unwrap_err();
            assert!(error.to_string().contains("sampled row Merkle root"));
            opening.fill(&mut filler, &native_proof).unwrap();
        }
        shape
            .field
            .fill(&mut filler, &packed_value, value + B::one());
        assert!(circuit.populate_wire_witness(&mut filler).is_err());
    }

    #[test]
    fn packed_two_level_openings_match_the_native_verifier() {
        assert_native_opening::<FullPrime65521Ext8>(32, 2, 32, false);
        assert_native_opening::<KoalaBearExt4>(32, 2, 32, false);
    }

    #[test]
    fn sampled_top_rows_match_the_native_opening() {
        assert_native_opening::<FullPrime65521Ext8>(256, 16, 8, true);
        assert_native_opening::<KoalaBearExt4>(256, 16, 8, true);
    }
}
