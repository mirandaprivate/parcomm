use anyhow::{Result, anyhow, ensure};
use binius_frontend::{Circuit, CircuitBuilder, Wire};
use parcomm_qafold_binary_wrap::{
    field::PrimeField, hashes, pcs_algebra::*, transcript::Transcript,
};

pub struct Shape {
    pub modulus: u64,
    pub degree: usize,
    pub nonresidue: u64,
    pub base_columns: usize,
    pub parameter_digest: [u8; 32],
    pub generator: Vec<Vec<u64>>,
}

pub struct OpeningCircuit {
    pub circuit: Circuit,
    pub commitment: [Wire; 4],
    pub point: Vec<Extension>,
    pub value: Extension,
    pub salt: [Wire; 4],
    pub codeword: Vec<Wire>,
    pub responses: Vec<Extension>,
    pub terminal: Vec<Extension>,
}

fn read(
    b: &mut CircuitBuilder,
    t: &mut Transcript,
    values: &mut impl Iterator<Item = Extension>,
) -> Result<Extension> {
    let value = values
        .next()
        .ok_or_else(|| anyhow!("response schedule exhausted"))?;
    t.extension(b, b"response", &value);
    Ok(value)
}

impl Shape {
    pub fn build(&self) -> Result<OpeningCircuit> {
        use parcomm_qafold_binary_wrap::field::{F65521, KOALA_BEAR};

        let base_bytes = match (self.modulus, self.degree, self.nonresidue) {
            (F65521, 8, 17) => 2,
            (KOALA_BEAR, 4, 3) => 4,
            _ => return Err(anyhow!("unsupported QAFold extension basis")),
        };
        let encoded_rows = self.generator.len();
        let message_rows = self.generator.first().map_or(0, Vec::len);
        ensure!(encoded_rows.is_power_of_two(), "invalid encoded row count");
        ensure!(message_rows.is_power_of_two(), "invalid message row count");
        ensure!(
            self.base_columns.is_power_of_two(),
            "invalid base column count"
        );
        ensure!(
            self.generator.iter().all(|row| row.len() == message_rows
                && row.iter().all(|&coefficient| coefficient < self.modulus)),
            "invalid native generator matrix"
        );
        let encoded_entries = encoded_rows
            .checked_mul(self.base_columns)
            .ok_or_else(|| anyhow!("invalid encoded codeword size"))?;
        let message_log = message_rows.ilog2() as usize;
        let encoded_log = encoded_rows.ilog2() as usize;
        let point_len = self.base_columns.ilog2() as usize + message_log;
        let response_count = self.base_columns + 2 * message_log + 2 * encoded_log + 4;

        let mut builder = CircuitBuilder::new();
        let commitment = std::array::from_fn(|_| builder.add_inout());
        let point: Vec<_> = (0..point_len)
            .map(|_| alloc_extension(&builder, self, true))
            .collect();
        let value = alloc_extension(&builder, self, true);
        let salt = std::array::from_fn(|_| builder.add_witness());
        let field = PrimeField::new(&builder, self.modulus);
        let codeword: Vec<_> = (0..encoded_entries)
            .map(|_| {
                let coefficient = builder.add_witness();
                field.constrain(coefficient);
                coefficient
            })
            .collect();
        let responses: Vec<_> = (0..response_count)
            .map(|_| alloc_extension(&builder, self, false))
            .collect();
        let terminal: Vec<_> = (0..message_rows)
            .map(|_| alloc_extension(&builder, self, false))
            .collect();

        let root = hashes::base_tree(
            &mut builder,
            &codeword,
            encoded_rows,
            self.base_columns,
            base_bytes,
        );
        let hidden_digest = hashes::hiding_commitment(&mut builder, &root, &salt);
        for (computed, public) in hashes::quad_words(&builder, &hidden_digest)
            .into_iter()
            .zip(commitment)
        {
            builder.assert_eq("wrapped commitment", computed, public);
        }

        let mut transcript = Transcript::new(&mut builder, base_bytes);
        transcript.public_bytes(&mut builder, b"parameters", &self.parameter_digest);
        transcript.digest(&mut builder, b"commitment", &root);
        transcript.extensions(&mut builder, b"point", &point);
        transcript.extension(&mut builder, b"claimed-value", &value);
        transcript.digest(&mut builder, b"round-root", &root);

        let mut proof_responses = responses.iter().cloned();
        let opening_vector = (0..self.base_columns)
            .map(|_| read(&mut builder, &mut transcript, &mut proof_responses))
            .collect::<Result<Vec<_>>>()?;
        let freivalds = (0..self.base_columns)
            .map(|_| self.challenge(&mut builder, &mut transcript, b"freivalds"))
            .collect::<Vec<_>>();

        let terminal_digest = hashes::terminal_vector(&mut builder, &terminal, base_bytes);
        transcript.public_bytes(&mut builder, b"next-layer-kind", b"terminal-vector");
        transcript.digest(&mut builder, b"next-layer-binding", &terminal_digest);
        transcript.challenge_digest(&mut builder, b"row-selection");

        let (freivalds_value, sampled_values) = {
            let algebra = PcsAlgebra::new(&builder, self.modulus, self.degree, self.nonresidue);
            let freivalds_value = algebra
                .check_claim_and_compute_freivalds(&point, &value, &opening_vector, &freivalds)
                .map_err(|error| anyhow!(error))?;
            let sampled_values = algebra
                .sample_all_rows(encoded_rows, &codeword, &freivalds)
                .map_err(|error| anyhow!(error))?;
            (freivalds_value, sampled_values)
        };
        transcript.extensions(&mut builder, b"sampled-values", &sampled_values);
        let selection_point = (0..encoded_log)
            .map(|_| self.challenge(&mut builder, &mut transcript, b"selection-left"))
            .collect::<Vec<_>>();
        let batch_challenge = self.challenge(&mut builder, &mut transcript, b"opening-batch");
        let message = self.litebullet(
            &mut builder,
            &mut transcript,
            &mut proof_responses,
            b"message-litebullet",
            message_log,
        )?;
        let generator = self.litebullet(
            &mut builder,
            &mut transcript,
            &mut proof_responses,
            b"generator-litebullet",
            encoded_log,
        )?;
        ensure!(
            proof_responses.next().is_none(),
            "unexpected responses after final reduction"
        );

        let algebra = PcsAlgebra::new(&builder, self.modulus, self.degree, self.nonresidue);
        algebra
            .verify_reductions_and_terminal(OpeningReduction {
                point: &point,
                sampled_values: &sampled_values,
                selection_point: &selection_point,
                batch_challenge: &batch_challenge,
                freivalds_value: &freivalds_value,
                message: &message,
                generator: &generator,
                generator_matrix: &self.generator,
                terminal: &terminal,
            })
            .map_err(|error| anyhow!(error))?;
        Ok(OpeningCircuit {
            circuit: builder.build(),
            commitment,
            point,
            value,
            salt,
            codeword,
            responses,
            terminal,
        })
    }

    fn challenge(&self, b: &mut CircuitBuilder, t: &mut Transcript, label: &[u8]) -> Extension {
        t.challenge(b, self.modulus, self.degree, label)
    }

    fn litebullet(
        &self,
        b: &mut CircuitBuilder,
        t: &mut Transcript,
        values: &mut impl Iterator<Item = Extension>,
        label: &[u8],
        log_len: usize,
    ) -> Result<LiteBulletOpening> {
        t.public_bytes(b, b"litebullet-domain", label);
        let mut rounds = Vec::with_capacity(log_len);
        for _ in 0..log_len {
            let left_cross = read(b, t, values)?;
            let right_cross = read(b, t, values)?;
            let challenge = self.challenge(b, t, b"litebullet-fold");
            let inverse = inverse_advice(b, self.modulus, &challenge);
            rounds.push(LiteBulletRound {
                left_cross,
                right_cross,
                challenge,
                inverse,
            });
        }
        Ok(LiteBulletOpening {
            rounds,
            left_value: read(b, t, values)?,
            right_value: read(b, t, values)?,
        })
    }
}

fn alloc_extension(builder: &CircuitBuilder, shape: &Shape, public: bool) -> Extension {
    let field = PrimeField::new(builder, shape.modulus);
    (0..shape.degree)
        .map(|_| {
            let wire = if public {
                builder.add_inout()
            } else {
                builder.add_witness()
            };
            field.constrain(wire);
            wire
        })
        .collect()
}
