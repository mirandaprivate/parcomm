//! Binary-field verification of the direct-interleaved QAFold Decide relation.

use anyhow::{Result, anyhow, ensure};
use binius_core::Word;
use binius_frontend::{CircuitBuilder, Wire, WitnessFiller};
use mikros_qafold::{
    ShortBaseField,
    qafold_short::ShortQaCode,
    qafold_short_pc::{
        ShortQaDecideProof, ShortQaExtensionRows, ShortQaFoldParameters,
        ShortQaFoldSetupCommitments, ShortQaMerklePath, ShortQaSetupRows,
    },
};

use crate::{
    field::PrimeField,
    hashes::{self, Blake2s, Digest, word_bytes},
    model_opening::{self, FieldShape, PendingH, SwitchContinuation},
    pcs_algebra::{Extension, PcsAlgebra, inverse_advice},
    sampler::sample_without_replacement,
    transcript::Transcript,
};

pub struct DecideCode {
    pub message_rows: usize,
    pub index: usize,
    pub generator_digest: [u8; 32],
}

pub struct DecideLevel {
    pub setup_root: [u8; 32],
    pub query_count: usize,
}

/// Values regenerated from the verifier's pinned native parameters.
pub struct DecideConfig {
    pub modulus: u64,
    pub parameter_digest: [u8; 32],
    pub setup_digest: [u8; 32],
    /// Native code levels, base first.
    pub codes: Vec<DecideCode>,
    /// One setup entry for every non-base code, lowest level first.
    pub setup_levels: Vec<DecideLevel>,
    pub row_factor: usize,
}

impl DecideConfig {
    pub fn from_parameters<B: ShortBaseField<Extension = B>>(
        parameters: &ShortQaFoldParameters<B>,
        setup: &ShortQaFoldSetupCommitments<B>,
    ) -> Result<Self> {
        let sequence = &parameters.sequence;
        let native_codes = sequence.codes();
        let row_factor = sequence.switch_ratio();
        ensure!(
            setup.levels() == native_codes.len()
                && setup.setup_digest() == parameters.setup_digest()
                && B::DECIDE_SETUP_MODE.domain_label() == b"direct-interleaved-v1",
            "expected direct-interleaved Decide setup"
        );
        let setup_levels = native_codes
            .windows(2)
            .enumerate()
            .map(|(index, adjacent)| -> Result<DecideLevel> {
                let level = index + 1;
                let target = &adjacent[0];
                let source = &adjacent[1];
                let setup = setup.level(level)?;
                let shape = setup.shape;
                let encoded_rows = target.codeword_len()?;
                ensure!(
                    shape.level == level
                        && shape.encoded_rows == encoded_rows
                        && shape.message_rows == target.message_len()
                        && shape.t_cols == 0
                        && shape.t_elements == 0
                        && shape.t_last_len == 0
                        && source.index().checked_mul(row_factor) == Some(shape.h_cols),
                    "unexpected pinned Decide setup geometry"
                );
                Ok(DecideLevel {
                    setup_root: setup.commitment.root,
                    query_count: target.num_queries(parameters.security_bits, 0, encoded_rows)?,
                })
            })
            .collect::<Result<_>>()?;
        let codes = native_codes
            .iter()
            .map(|code| DecideCode {
                message_rows: code.message_len(),
                index: code.index(),
                generator_digest: code.generator_digest(),
            })
            .collect();
        Ok(Self {
            modulus: u64::try_from(B::MODULUS)?,
            parameter_digest: parameters.parameter_digest,
            setup_digest: parameters.setup_digest(),
            codes,
            setup_levels,
            row_factor,
        })
    }

    fn setup_shape(&self, level: usize) -> Result<[usize; 7]> {
        let code = &self.codes[level];
        let target = &self.codes[level - 1];
        ensure!(
            code.message_rows.is_power_of_two()
                && code.index.is_power_of_two()
                && code.index > 1
                && target.message_rows.is_power_of_two()
                && target.index.is_power_of_two()
                && target.index > 1
                && target.message_rows.checked_mul(self.row_factor) == Some(code.message_rows),
            "invalid direct-interleaved Decide geometry"
        );
        Ok([
            level,
            target
                .message_rows
                .checked_mul(target.index)
                .ok_or_else(|| anyhow!("encoded row count overflow"))?,
            target.message_rows,
            0,
            0,
            0,
            code.index
                .checked_mul(self.row_factor)
                .ok_or_else(|| anyhow!("setup column count overflow"))?,
        ])
    }

    pub fn field_symbol_counts(&self) -> Result<(usize, usize)> {
        self.symbol_counts_with_mode(false)
    }

    fn symbol_counts_with_mode(&self, single_switch: bool) -> Result<(usize, usize)> {
        let levels = self.codes.len();
        ensure!(
            levels != 0
                && self.setup_levels.len() == levels - 1
                && (!single_switch || (2..=3).contains(&levels)),
            "invalid Decide code levels"
        );
        if levels == 1 {
            return Ok((0, 0));
        }
        let terminal = self.codes[0].message_rows;
        // The merged terminal is hash-bound before the final switch. Its
        // entries are transmitted exactly once, outside the response stream.
        let mut responses = if single_switch { 0 } else { terminal };
        for level in 1..levels {
            let shape = self.setup_shape(level)?;
            let code = &self.codes[level];
            let carry = usize::from(single_switch || level + 1 < levels);
            let log_cols = (code.index + carry).next_power_of_two().ilog2() as usize;
            let log_rows = code.message_rows.ilog2() as usize;
            let target_log_rows = shape[2].ilog2() as usize;
            let target_log_encoded = shape[1].ilog2() as usize;
            let queries = self.setup_levels[level - 1].query_count;
            ensure!(
                queries > 0 && queries <= shape[1],
                "invalid Decide query count"
            );
            responses +=
                2 * (log_cols + log_rows + target_log_rows + target_log_encoded) + 6 + queries;
        }
        Ok((responses, terminal))
    }
}

pub struct DecideProof {
    pub responses: Vec<Extension>,
    /// Proof rounds are ordered from the highest level down.
    pub rounds: Vec<DecideRound>,
    pub terminal: Vec<Extension>,
}

pub struct DecideRound {
    pub next_carry_root: Option<Digest>,
    pub setup: DecideRows,
    /// Explicit row indices on the partial setup wire.
    pub setup_indices: Option<Vec<Wire>>,
    pub carry: Option<DecideRows>,
}

pub struct DecideRows {
    /// Rows in sampling order, or all rows in their natural order.
    pub entries: Vec<Vec<Extension>>,
    /// Authentication paths for the partial-rows case.
    pub siblings: Option<Vec<Vec<[Wire; 4]>>>,
}

impl DecideProof {
    pub fn alloc(builder: &CircuitBuilder, config: &DecideConfig) -> Result<Self> {
        Self::alloc_with_mode(builder, config, false)
    }

    pub(crate) fn alloc_with_mode(
        builder: &CircuitBuilder,
        config: &DecideConfig,
        single_switch: bool,
    ) -> Result<Self> {
        let field = FieldShape::for_modulus(config.modulus)?;
        let (response_count, terminal_count) = config.symbol_counts_with_mode(single_switch)?;
        let mut rounds = Vec::with_capacity(config.setup_levels.len());
        let levels = config.codes.len();
        for level in (1..levels).rev() {
            let shape = config.setup_shape(level)?;
            let queries = config.setup_levels[level - 1].query_count;
            rounds.push(DecideRound {
                next_carry_root: (level > 1).then(|| {
                    if single_switch {
                        crate::model_pcs::allocate_root(builder)
                    } else {
                        std::array::from_fn(|_| builder.add_witness())
                    }
                }),
                setup: DecideRows::alloc(builder, field, queries, shape[1], shape[6]),
                setup_indices: (queries != shape[1])
                    .then(|| (0..queries).map(|_| builder.add_witness()).collect()),
                carry: (single_switch || level + 1 < levels).then(|| {
                    DecideRows::alloc(builder, field, queries, shape[1], config.row_factor)
                }),
            });
        }
        Ok(Self {
            responses: (0..response_count)
                .map(|_| private_symbol(builder, field))
                .collect(),
            rounds,
            terminal: (0..terminal_count)
                .map(|_| private_symbol(builder, field))
                .collect(),
        })
    }

    pub fn fill<B: ShortBaseField<Extension = B>>(
        &self,
        filler: &mut WitnessFiller<'_>,
        proof: &ShortQaDecideProof<B>,
    ) -> Result<()> {
        ensure!(
            B::CANONICAL_BYTES == 16 && B::EXTENSION_DEGREE == 1,
            "expected packed Decide field"
        );
        let field = FieldShape::for_modulus(B::MODULUS.try_into()?)?;
        ensure!(
            self.responses.len() == proof.responses.len()
                && self.terminal.len() == proof.base_vector.len()
                && self.rounds.len() == proof.rounds.len(),
            "Decide opened proof dimensions mismatch"
        );
        for (wires, &value) in self
            .responses
            .iter()
            .zip(&proof.responses)
            .chain(self.terminal.iter().zip(&proof.base_vector))
        {
            field.fill(filler, wires, value);
        }
        for (index, (round, native)) in self.rounds.iter().zip(&proof.rounds).enumerate() {
            ensure!(
                native.level == self.rounds.len() - index
                    && native.next_carry_root.is_some() == round.next_carry_root.is_some()
                    && native.carry_rows.is_some() == round.carry.is_some(),
                "Decide round differs from pinned geometry"
            );
            if let (Some(wires), Some(root)) = (&round.next_carry_root, native.next_carry_root) {
                for (&wire, bytes) in wires.iter().zip(root.chunks_exact(4)) {
                    filler[wire] =
                        Word::from_u64(u32::from_le_bytes(bytes.try_into().unwrap()).into());
                }
            }
            match &native.setup_rows {
                ShortQaSetupRows::Partial(queries) => {
                    round.setup.fill_partial(
                        filler,
                        field,
                        queries
                            .iter()
                            .map(|query| (query.row.as_slice(), &query.path)),
                    )?;
                    let indices = round
                        .setup_indices
                        .as_ref()
                        .ok_or_else(|| anyhow!("expected complete setup rows"))?;
                    ensure!(
                        indices.len() == queries.len(),
                        "wrong Decide setup index count"
                    );
                    for (&wire, query) in indices.iter().zip(queries) {
                        filler[wire] = Word::from_u64(query.row_index as u64);
                    }
                }
                ShortQaSetupRows::AllRows {
                    encoded_entries,
                    shape,
                } => round.setup.fill_all(
                    filler,
                    field,
                    encoded_entries,
                    shape.encoded_rows,
                    shape.t_cols + shape.h_cols,
                )?,
            }
            if let (Some(rows), Some(native)) = (&round.carry, &native.carry_rows) {
                match native {
                    ShortQaExtensionRows::Partial(queries) => rows.fill_partial(
                        filler,
                        field,
                        queries
                            .iter()
                            .map(|query| (query.row.as_slice(), &query.path)),
                    )?,
                    ShortQaExtensionRows::AllRows {
                        encoded_entries,
                        n_rows,
                        n_cols,
                    } => {
                        rows.fill_all(filler, field, encoded_entries, *n_rows, *n_cols)?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl DecideRows {
    fn alloc(
        builder: &CircuitBuilder,
        field: FieldShape,
        queries: usize,
        rows: usize,
        columns: usize,
    ) -> Self {
        let entries = (0..queries)
            .map(|_| {
                (0..columns)
                    .map(|_| private_symbol(builder, field))
                    .collect()
            })
            .collect();
        let depth = rows.ilog2();
        let siblings = (rows != queries).then(|| {
            (0..queries)
                .map(|_| {
                    (0..depth)
                        .map(|_| std::array::from_fn(|_| builder.add_witness()))
                        .collect()
                })
                .collect()
        });
        Self { entries, siblings }
    }

    fn fill_partial<'native, B: ShortBaseField>(
        &self,
        filler: &mut WitnessFiller<'_>,
        field: FieldShape,
        rows: impl ExactSizeIterator<Item = (&'native [B], &'native ShortQaMerklePath)>,
    ) -> Result<()> {
        let siblings = self
            .siblings
            .as_ref()
            .ok_or_else(|| anyhow!("expected complete Decide rows"))?;
        ensure!(
            self.entries.len() == rows.len(),
            "unexpected Decide partial row count"
        );
        for ((wires, siblings), (row, path)) in self.entries.iter().zip(siblings).zip(rows) {
            ensure!(
                wires.len() == row.len() && siblings.len() == path.siblings.len(),
                "invalid Decide row or path length"
            );
            for (symbol, &value) in wires.iter().zip(row) {
                field.fill(filler, symbol, value);
            }
            for (wires, bytes) in siblings.iter().zip(&path.siblings) {
                filler.pack_bytes_le(wires, bytes);
            }
        }
        Ok(())
    }

    fn fill_all<B: ShortBaseField>(
        &self,
        filler: &mut WitnessFiller<'_>,
        field: FieldShape,
        values: &[B],
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        ensure!(
            self.siblings.is_none()
                && self.entries.len() == rows
                && self.entries.iter().all(|row| row.len() == columns)
                && rows.checked_mul(columns) == Some(values.len()),
            "invalid complete Decide matrix dimensions"
        );
        for (index, row) in self.entries.iter().enumerate() {
            for (column, symbol) in row.iter().enumerate() {
                field.fill(filler, symbol, values[column * rows + index]);
            }
        }
        Ok(())
    }
}

struct EvalClaim {
    value: Extension,
    row_point: Vec<Extension>,
    col_weight: Vec<Extension>,
}

struct EvalWithPoint {
    value: Extension,
    point: Vec<Extension>,
}

struct ResponseReader<'a> {
    transcript: Transcript,
    responses: std::iter::Cloned<std::slice::Iter<'a, Extension>>,
    field: FieldShape,
}

impl ResponseReader<'_> {
    fn read(&mut self, builder: &mut CircuitBuilder) -> Result<Extension> {
        let value = self
            .responses
            .next()
            .ok_or_else(|| anyhow!("truncated Decide transcript"))?;
        self.transcript.extension(builder, b"response", &value);
        Ok(value)
    }

    fn number(&mut self, builder: &mut CircuitBuilder, label: &[u8], value: usize) {
        self.transcript
            .public_bytes(builder, label, &(value as u64).to_le_bytes());
    }

    fn challenge(&mut self, builder: &mut CircuitBuilder, label: &[u8]) -> Extension {
        self.transcript
            .packed_challenge(builder, self.field.modulus, label, false)
    }

    fn litebullet(
        &mut self,
        builder: &mut CircuitBuilder,
        domain: Option<&[u8]>,
        challenge_label: &[u8],
        log_len: usize,
    ) -> Result<crate::pcs_algebra::LiteBulletOpening> {
        model_opening::read_litebullet(
            builder,
            &mut self.transcript,
            self.field,
            &mut self.responses,
            domain,
            challenge_label,
            log_len,
        )
    }
}

/// Constrain the recursive Decide transcript starting from the opening-derived H claims.
/// Pinned setup data must come from the same parameters as the opening circuit.
pub fn verify_decide<B: ShortBaseField<Extension = B>>(
    builder: &mut CircuitBuilder,
    config: &DecideConfig,
    pending: &[PendingH],
    proof: &DecideProof,
    base_code: &ShortQaCode<B>,
) -> Result<()> {
    verify_decide_with_switch(builder, config, pending, proof, base_code, None)
}

pub(crate) fn verify_decide_with_switch<B: ShortBaseField<Extension = B>>(
    builder: &mut CircuitBuilder,
    config: &DecideConfig,
    pending: &[PendingH],
    proof: &DecideProof,
    base_code: &ShortQaCode<B>,
    continuation: Option<SwitchContinuation>,
) -> Result<()> {
    let levels = config.codes.len();
    let single_switch = continuation.is_some();
    ensure!(
        !single_switch
            || ((2..=3).contains(&levels) && config.codes.iter().all(|code| code.index == 2)),
        "expected one or two merged switches with rate-1/2 codes"
    );
    ensure!(levels != 0, "empty Decide configuration");
    ensure!(
        config.setup_levels.len() == levels - 1
            && proof.rounds.len() == levels - 1
            && pending.len() == if single_switch { 1 } else { levels - 1 },
        "Decide level count mismatch"
    );
    ensure!(
        config.modulus as u128 == B::MODULUS
            && B::CANONICAL_BYTES == 16
            && B::EXTENSION_DEGREE == 1
            && base_code.message_len() == config.codes[0].message_rows
            && base_code.index() == config.codes[0].index
            && base_code.generator_digest() == config.codes[0].generator_digest,
        "Decide field or base code mismatch"
    );
    if levels == 1 {
        ensure!(
            proof.responses.is_empty() && proof.terminal.is_empty(),
            "unexpected Decide proof for a one-level opening"
        );
        return Ok(());
    }
    ensure!(
        config.row_factor > 1 && config.row_factor.is_power_of_two(),
        "invalid Decide interleave factor"
    );
    let field = FieldShape::for_modulus(config.modulus)?;
    for value in proof.responses.iter().chain(&proof.terminal) {
        constrain_extension(builder, field, value)?;
    }
    ensure!(
        proof.terminal.len() == base_code.message_len(),
        "invalid Decide terminal width"
    );

    // For a merged switch, W is the message claim output by the top opening.
    // Reuse its authenticated root and transcript (including challenge counter).
    let (transcript, mut carry) = if let Some(top) = continuation {
        let message = EvalWithPoint {
            point: top.point,
            value: top.value,
        };
        (top.transcript, Some((top.root, message)))
    } else {
        (Transcript::new(builder, field.limb_bytes), None)
    };
    let mut reader = ResponseReader {
        transcript,
        responses: proof.responses.iter().cloned(),
        field,
    };
    if !single_switch {
        let transcript = &mut reader.transcript;
        transcript.public_bytes(builder, b"decide-domain", b"qafold-short/decide/v1");
        transcript.public_bytes(builder, b"decide-parameters", &config.parameter_digest);
        transcript.public_bytes(builder, b"decide-setup", &config.setup_digest);
        reader.number(builder, b"decide-levels", levels);
        reader
            .transcript
            .public_bytes(builder, b"opening-reduction-ok", &[1]);
        reader.number(builder, b"pending-h-count", pending.len());
    }
    let mut setup_claims = (0..levels).map(|_| Vec::new()).collect::<Vec<_>>();
    for (claim, level) in pending.iter().zip((1..levels).rev()) {
        ensure!(claim.level == level, "Decide pending claim order mismatch");
        if !single_switch {
            reader.number(builder, b"pending-h-level", level);
            reader
                .transcript
                .extension(builder, b"pending-g-value", &claim.value);
            reader
                .transcript
                .extensions(builder, b"pending-g-left", &claim.left_point);
            reader
                .transcript
                .extensions(builder, b"pending-g-right", &claim.right_point);
        }
        setup_claims[level].push(generator_to_setup(
            builder,
            field,
            &config.codes[level],
            claim,
        )?);
    }

    for (round, level) in proof.rounds.iter().zip((1..levels).rev()) {
        let code = &config.codes[level];
        let target = &config.codes[level - 1];
        let setup = &config.setup_levels[level - 1];
        let shape = config.setup_shape(level)?;
        ensure!(
            round.carry.is_some() == carry.is_some()
                && round.next_carry_root.is_some() == (level > 1)
                && setup.query_count > 0
                && setup.query_count <= shape[1],
            "invalid Decide carry or row count"
        );
        let mut claims = std::mem::take(&mut setup_claims[level]);
        // Only the top opening emits an H claim. A subsequent joint switch
        // consumes exactly the H and W outputs of the preceding switch.
        ensure!(
            !single_switch || (claims.len() == 1 && carry.is_some()),
            "missing or extra merged H/W claim"
        );
        let carry_root = carry.as_ref().map(|(root, _)| root);
        if let Some((_, previous)) = &carry {
            let algebra = algebra(builder, field);
            let mut col_weight = vec![algebra.zero(); code.index];
            col_weight.push(algebra.one());
            claims.push(EvalClaim {
                value: previous.value.clone(),
                row_point: previous.point.clone(),
                col_weight,
            });
        }
        let setup_root = constant_digest(builder, &setup.setup_root);
        reader.transcript.public_bytes(
            builder,
            b"decide-round-domain",
            b"qafold-short/decide-round/v1",
        );
        reader.number(builder, b"decide-round-level", level);
        absorb_shape(builder, &mut reader, &ROUND_SHAPE, shape);
        reader
            .transcript
            .digest(builder, b"decide-round-setup-root", &setup_root);
        absorb_optional_root(
            builder,
            &mut reader,
            b"decide-round-carry-present",
            b"decide-round-carry-root",
            carry_root,
        );
        let carry_count = usize::from(carry.is_some());
        let log_cols = (code.index + carry_count).next_power_of_two().ilog2() as usize;
        let log_rows = code.message_rows.ilog2() as usize;
        let merged = verify_multi_eval(builder, &mut reader, &claims, log_rows, log_cols)?;
        let (column_point, merged_left) = merged.point.split_at(log_cols);
        let selection_seed = reader
            .transcript
            .challenge_digest(builder, b"decide-row-selection");
        let selected =
            sample_without_replacement(builder, &selection_seed, setup.query_count, shape[1]);
        let all_rows = setup.query_count == shape[1];
        if let Some(indices) = &round.setup_indices {
            ensure!(
                !all_rows && indices.len() == selected.len(),
                "unexpected setup row indices"
            );
            for (&received, &derived) in indices.iter().zip(&selected) {
                builder.assert_eq(
                    "Decide setup row index follows Fiat–Shamir selection",
                    received,
                    derived,
                );
            }
        } else {
            ensure!(all_rows, "missing sampled setup indices");
        }
        let physical_weights = {
            let algebra = algebra(builder, field);
            let column_weight = algebra.tensor_weights(column_point);
            let block_log = config.row_factor.ilog2() as usize;
            let block_weight = algebra.tensor_weights(&merged_left[..block_log]);
            let real_cols = code.index + carry_count;
            let mut weights = Vec::with_capacity(real_cols.next_power_of_two() * config.row_factor);
            for column in &column_weight[..real_cols] {
                weights.extend(
                    block_weight
                        .iter()
                        .map(|weight| algebra.mul(column, weight)),
                );
            }
            weights.resize(
                real_cols.next_power_of_two() * config.row_factor,
                algebra.zero(),
            );
            weights
        };
        let carry_cols = carry_count * config.row_factor;
        authenticate_setup_rows(
            builder,
            field,
            &round.setup,
            shape,
            &selected,
            all_rows,
            &setup_root,
        )?;
        if let (Some(rows), Some(root)) = (&round.carry, carry_root) {
            authenticate_carry_rows(
                builder, field, rows, shape[1], carry_cols, &selected, all_rows, root,
            )?;
        }
        let iota = compute_iota(
            builder,
            &mut reader,
            shape,
            &setup_root,
            carry_root,
            carry_cols,
            &selected,
            all_rows,
            &physical_weights,
            &round.setup,
            round.carry.as_ref(),
        )?;
        reader.transcript.public_bytes(
            builder,
            b"decide-next-carry-domain",
            b"qafold-short/decide-next-carry/v1",
        );
        absorb_optional_root(
            builder,
            &mut reader,
            b"decide-next-carry-present",
            b"decide-next-carry-root",
            round.next_carry_root.as_ref(),
        );
        if single_switch && level == 1 {
            let digest = hashes::terminal_vector(builder, &proof.terminal, field.limb_bytes);
            reader
                .transcript
                .public_bytes(builder, b"next-layer-kind", b"terminal-vector");
            reader
                .transcript
                .digest(builder, b"next-layer-binding", &digest);
        }
        let (generator_claim, folded) = verify_code_switch(
            builder,
            &mut reader,
            target,
            level - 1,
            config.row_factor,
            &selected,
            all_rows,
            &iota,
            &merged.value,
            merged_left,
        )?;
        if let Some(root) = round.next_carry_root {
            setup_claims[level - 1].push(generator_to_setup(
                builder,
                field,
                target,
                &generator_claim,
            )?);
            carry = Some((root, folded));
        } else {
            model_opening::constrain_generator(builder, field, &generator_claim, base_code)?;
            if !single_switch {
                for value in &proof.terminal {
                    let response = reader.read(builder)?;
                    algebra(builder, field).assert_eq(
                        "Decide terminal opens transmitted value",
                        &response,
                        value,
                    );
                }
            }
            let algebra = algebra(builder, field);
            let evaluation = algebra.evaluate_coefficients(&proof.terminal, &folded.point);
            algebra.assert_eq("Decide terminal evaluation", &evaluation, &folded.value);
            carry = None;
        }
    }
    ensure!(
        reader.responses.next().is_none()
            && carry.is_none()
            && setup_claims.iter().all(Vec::is_empty),
        "trailing Decide responses or claims"
    );
    Ok(())
}

fn algebra(builder: &CircuitBuilder, field: FieldShape) -> PcsAlgebra<'_> {
    PcsAlgebra::new(builder, field.modulus, field.degree, field.nonresidue)
}

fn private_symbol(builder: &CircuitBuilder, field: FieldShape) -> Extension {
    // verify_decide adds the canonical-residue checks to every supplied symbol.
    (0..field.degree).map(|_| builder.add_witness()).collect()
}

fn constrain_extension(
    builder: &CircuitBuilder,
    field: FieldShape,
    value: &Extension,
) -> Result<()> {
    ensure!(
        value.len() == field.degree,
        "invalid Decide field-element width"
    );
    let prime = PrimeField::new(builder, field.modulus);
    for &limb in value {
        prime.constrain(limb);
    }
    Ok(())
}

fn constant_digest(builder: &CircuitBuilder, bytes: &[u8; 32]) -> Digest {
    std::array::from_fn(|word| {
        let chunk = bytes[4 * word..4 * word + 4]
            .try_into()
            .expect("digest word");
        builder.add_constant_64(u32::from_le_bytes(chunk).into())
    })
}

const ROUND_SHAPE: [&[u8]; 7] = [
    b"decide-round-shape-level",
    b"decide-round-shape-encoded-rows",
    b"decide-round-shape-message-rows",
    b"decide-round-shape-t-cols",
    b"decide-round-shape-t-elements",
    b"decide-round-shape-t-last-len",
    b"decide-round-shape-h-cols",
];
const IOTA_SHAPE: [&[u8]; 7] = [
    b"iota-shape-level",
    b"iota-shape-encoded-rows",
    b"iota-shape-message-rows",
    b"iota-shape-t-cols",
    b"iota-shape-t-elements",
    b"iota-shape-t-last-len",
    b"iota-shape-h-cols",
];
const LEAF_SHAPE: [&[u8]; 7] = [
    b"level",
    b"encoded-rows",
    b"message-rows",
    b"t-columns",
    b"t-elements",
    b"t-last-length",
    b"h-columns",
];

fn absorb_shape(
    builder: &mut CircuitBuilder,
    reader: &mut ResponseReader<'_>,
    labels: &[&[u8]; 7],
    shape: [usize; 7],
) {
    for (label, value) in labels.iter().zip(shape) {
        reader.number(builder, label, value);
    }
}

fn absorb_optional_root(
    builder: &mut CircuitBuilder,
    reader: &mut ResponseReader<'_>,
    present: &[u8],
    label: &[u8],
    root: Option<&Digest>,
) {
    reader
        .transcript
        .public_bytes(builder, present, &[u8::from(root.is_some())]);
    if let Some(root) = root {
        reader.transcript.digest(builder, label, root);
    }
}

fn generator_to_setup(
    builder: &CircuitBuilder,
    field: FieldShape,
    code: &DecideCode,
    claim: &PendingH,
) -> Result<EvalClaim> {
    ensure!(
        code.message_rows.is_power_of_two() && code.index.is_power_of_two() && code.index > 1,
        "invalid Decide generator geometry"
    );
    let block_log = code.index.ilog2() as usize;
    let log_rows = code.message_rows.ilog2() as usize;
    ensure!(
        claim.left_point.len() == block_log + log_rows && claim.right_point.len() == log_rows,
        "invalid Decide generator claim point"
    );
    let (block_point, left) = claim.left_point.split_at(block_log);
    let algebra = algebra(builder, field);
    let prime = PrimeField::new(builder, field.modulus);
    let one = algebra.one();
    let mut normalized_value = claim.value.clone();
    let mut transform = |points: &[Extension]| {
        points
            .iter()
            .map(|point| {
                let denominator = prime.ext_add(&one, point);
                let inverse = inverse_advice(builder, field.modulus, &denominator);
                algebra.assert_eq(
                    "Decide WHT denominator inverse",
                    &algebra.mul(&denominator, &inverse),
                    &one,
                );
                normalized_value = algebra.mul(&normalized_value, &inverse);
                algebra.mul(&prime.ext_sub(&one, point), &inverse)
            })
            .collect::<Vec<_>>()
    };
    let left = transform(left);
    let right = transform(&claim.right_point);
    Ok(EvalClaim {
        value: normalized_value,
        row_point: left
            .iter()
            .zip(&right)
            .map(|(left, right)| algebra.mul(left, right))
            .collect(),
        col_weight: algebra.tensor_weights(block_point),
    })
}

fn setup_leaf_prefix(
    builder: &mut CircuitBuilder,
    field: FieldShape,
    shape: [usize; 7],
) -> Blake2s {
    use mikros_qafold::{FullPrime65521Ext8, koalabear::KoalaBearExt4};
    let name = if field.modulus == crate::field::F65521 {
        FullPrime65521Ext8::NAME
    } else {
        KoalaBearExt4::NAME
    };
    let mut hash = Blake2s::new(builder);
    hash.frame_const(builder, b"domain", b"qafold-short/setup-base-row/v1");
    hash.frame_const(builder, b"field-name", name.as_bytes());
    hash.frame_const(builder, b"modulus", &field.modulus.to_le_bytes());
    hash.frame_const(builder, b"canonical-bytes", &16u64.to_le_bytes());
    hash.frame_const(builder, b"extension-degree", &1u64.to_le_bytes());
    hash.frame_const(builder, b"decide-setup-mode", b"direct-interleaved-v1");
    for (label, value) in LEAF_SHAPE.into_iter().zip(shape) {
        hash.frame_const(builder, label, &(value as u64).to_le_bytes());
    }
    hash
}

fn validate_rows(
    builder: &CircuitBuilder,
    field: FieldShape,
    rows: &DecideRows,
    encoded_rows: usize,
    columns: usize,
    selected: &[Wire],
    all_rows: bool,
) -> Result<()> {
    ensure!(
        rows.entries.len() == selected.len() && rows.entries.iter().all(|row| row.len() == columns),
        "Decide authenticated rows dimensions mismatch"
    );
    match &rows.siblings {
        Some(siblings) => ensure!(
            !all_rows
                && siblings.len() == selected.len()
                && siblings
                    .iter()
                    .all(|path| path.len() == encoded_rows.ilog2() as usize),
            "invalid Decide Merkle path geometry"
        ),
        None => ensure!(
            all_rows && selected.len() == encoded_rows,
            "expected all Decide rows"
        ),
    }
    for value in rows.entries.iter().flatten() {
        constrain_extension(builder, field, value)?;
    }
    Ok(())
}

fn authenticate_setup_rows(
    builder: &mut CircuitBuilder,
    field: FieldShape,
    rows: &DecideRows,
    shape: [usize; 7],
    selected: &[Wire],
    all_rows: bool,
    root: &Digest,
) -> Result<()> {
    validate_rows(builder, field, rows, shape[1], shape[6], selected, all_rows)?;
    let mut prefix = setup_leaf_prefix(builder, field, shape);
    prefix.frame_header(builder, b"row", 8);
    let suffix = |builder: &CircuitBuilder, ordinal: usize| {
        let mut bytes = word_bytes(builder, &[selected[ordinal]], 8);
        bytes.extend(hashes::packed_row_bytes(
            builder,
            &rows.entries[ordinal],
            field.limb_bytes,
        ));
        bytes
    };
    let mut leaves = Vec::with_capacity(selected.len());
    let paired = selected.len() / 2 * 2;
    for first in (0..paired).step_by(2) {
        let left = suffix(builder, first);
        let right = suffix(builder, first + 1);
        leaves.extend(prefix.hash_suffix_pair(builder, [&left, &right]));
    }
    if paired < selected.len() {
        let mut leaf = prefix.clone();
        let bytes = suffix(builder, paired);
        leaf.absorb(builder, &bytes);
        leaves.push(leaf.finish(builder));
    }
    if let Some(siblings) = &rows.siblings {
        hashes::authenticate_leaves(builder, &leaves, selected, siblings, root);
    } else {
        let computed = hashes::merkle_tree(builder, leaves);
        check_root(builder, &computed, root);
    }
    Ok(())
}

fn authenticate_carry_rows(
    builder: &mut CircuitBuilder,
    field: FieldShape,
    rows: &DecideRows,
    encoded_rows: usize,
    columns: usize,
    selected: &[Wire],
    all_rows: bool,
    root: &Digest,
) -> Result<()> {
    validate_rows(
        builder,
        field,
        rows,
        encoded_rows,
        columns,
        selected,
        all_rows,
    )?;
    if let Some(siblings) = &rows.siblings {
        hashes::authenticate_packed_rows(
            builder,
            &rows.entries,
            field.limb_bytes,
            true,
            selected,
            siblings,
            root,
        );
    } else {
        let computed = hashes::packed_tree(builder, &rows.entries, field.limb_bytes, true);
        check_root(builder, &computed, root);
    }
    Ok(())
}

fn check_root(builder: &CircuitBuilder, actual: &Digest, expected: &Digest) {
    for (&actual, &expected) in actual.iter().zip(expected) {
        builder.assert_eq("Decide complete codeword Merkle root", actual, expected);
    }
}

fn verify_multi_eval(
    builder: &mut CircuitBuilder,
    reader: &mut ResponseReader<'_>,
    claims: &[EvalClaim],
    log_rows: usize,
    log_cols: usize,
) -> Result<EvalWithPoint> {
    ensure!(
        !claims.is_empty()
            && claims.iter().all(|claim| claim.row_point.len() == log_rows
                && !claim.col_weight.is_empty()
                && claim.col_weight.len() <= 1 << log_cols),
        "invalid Decide MultiEval dimensions"
    );
    reader.transcript.public_bytes(
        builder,
        b"multi-eval-domain",
        b"qafold-short-decide/multi-eval/v2",
    );
    reader.number(builder, b"multi-eval-log-rows", log_rows);
    reader.number(builder, b"multi-eval-log-cols", log_cols);
    reader.number(builder, b"multi-eval-claim-count", claims.len());
    for claim in claims {
        reader
            .transcript
            .extension(builder, b"multi-eval-claim-value", &claim.value);
        reader
            .transcript
            .extensions(builder, b"multi-eval-row-point", &claim.row_point);
        reader
            .transcript
            .extensions(builder, b"multi-eval-column-weight", &claim.col_weight);
    }
    let rho = reader.challenge(builder, b"multi-eval-batch");
    let proof = reader.litebullet(builder, None, b"multi-eval-fold", log_cols + log_rows)?;
    let algebra = algebra(builder, reader.field);
    let prime = PrimeField::new(builder, reader.field.modulus);
    let (left_point, right_point) = PcsAlgebra::fold_points(&proof);
    let (col_point, row_point) = right_point.split_at(log_cols);
    let col_tensor = algebra.tensor_weights(col_point);
    let mut combined = algebra.zero();
    let mut expected_weight = algebra.zero();
    let mut power = algebra.one();
    for claim in claims {
        combined = prime.ext_add(&combined, &algebra.mul(&power, &claim.value));
        let col_eval =
            algebra.inner_product(&claim.col_weight, &col_tensor[..claim.col_weight.len()]);
        let row_eval = algebra.tensor_inner_product(&claim.row_point, row_point);
        let scaled = algebra.mul(&power, &algebra.mul(&col_eval, &row_eval));
        expected_weight = prime.ext_add(&expected_weight, &scaled);
        power = algebra.mul(&power, &rho);
    }
    algebra.verify_litebullet(&combined, &proof);
    algebra.assert_eq(
        "Decide MultiEval weight",
        &expected_weight,
        &proof.right_value,
    );
    Ok(EvalWithPoint {
        value: proof.left_value,
        point: left_point,
    })
}

fn absorb_selection(
    builder: &mut CircuitBuilder,
    reader: &mut ResponseReader<'_>,
    selected: &[Wire],
    all_rows: bool,
) {
    let kind = if all_rows {
        b"all".as_slice()
    } else {
        b"partial".as_slice()
    };
    reader
        .transcript
        .public_bytes(builder, b"selection-kind", kind);
    reader.number(builder, b"selection-count", selected.len());
    if !all_rows {
        for &row in selected {
            let bytes = word_bytes(builder, &[row], 8);
            reader.transcript.bytes(builder, b"selection-row", &bytes);
        }
    }
}

fn compute_iota(
    builder: &mut CircuitBuilder,
    reader: &mut ResponseReader<'_>,
    shape: [usize; 7],
    setup_root: &Digest,
    carry_root: Option<&Digest>,
    carry_cols: usize,
    selected: &[Wire],
    all_rows: bool,
    weights: &[Extension],
    setup: &DecideRows,
    carry: Option<&DecideRows>,
) -> Result<Vec<Extension>> {
    reader
        .transcript
        .public_bytes(builder, b"iota-domain", b"qafold-short/decide-iota/v1");
    reader.number(builder, b"iota-level", shape[0]);
    absorb_shape(builder, reader, &IOTA_SHAPE, shape);
    reader
        .transcript
        .digest(builder, b"iota-setup-root", setup_root);
    absorb_optional_root(
        builder,
        reader,
        b"iota-carry-present",
        b"iota-carry-root",
        carry_root,
    );
    reader.number(builder, b"iota-carry-cols", carry_cols);
    absorb_selection(builder, reader, selected, all_rows);
    reader
        .transcript
        .extensions(builder, b"iota-column-weights", weights);

    let setup_cols = shape[6];
    let setup_weights = &weights[..setup_cols];
    let carry_weights = &weights[setup_cols..setup_cols + carry_cols];
    let mut iota = Vec::with_capacity(selected.len());
    for (ordinal, row) in setup.entries.iter().enumerate() {
        let value = reader.read(builder)?;
        let algebra = algebra(builder, reader.field);
        let mut expected = algebra.inner_product(row, setup_weights);
        if let Some(carry) = carry {
            let contribution = algebra.inner_product(&carry.entries[ordinal], carry_weights);
            expected =
                PrimeField::new(builder, reader.field.modulus).ext_add(&expected, &contribution);
        }
        algebra.assert_eq("Decide authenticated row projection", &value, &expected);
        iota.push(value);
    }
    Ok(iota)
}

fn verify_code_switch(
    builder: &mut CircuitBuilder,
    reader: &mut ResponseReader<'_>,
    target: &DecideCode,
    target_level: usize,
    row_factor: usize,
    selected: &[Wire],
    all_rows: bool,
    iota: &[Extension],
    merged_value: &Extension,
    merged_left_point: &[Extension],
) -> Result<(PendingH, EvalWithPoint)> {
    let encoded_rows = target.message_rows * target.index;
    reader.transcript.public_bytes(
        builder,
        b"direct-code-switch-domain",
        b"qafold-short/decide-direct-code-switch/v2",
    );
    reader.number(builder, b"direct-code-switch-target-level", target_level);
    reader.number(builder, b"direct-code-switch-row-factor", row_factor);
    reader.number(
        builder,
        b"direct-code-switch-message-len",
        target.message_rows,
    );
    reader.number(builder, b"direct-code-switch-encoded-len", encoded_rows);
    reader.number(builder, b"direct-code-switch-target-index", target.index);
    reader.transcript.public_bytes(
        builder,
        b"direct-code-switch-target-generator",
        &target.generator_digest,
    );
    absorb_selection(builder, reader, selected, all_rows);
    reader
        .transcript
        .extensions(builder, b"direct-code-switch-iota", iota);
    reader
        .transcript
        .extension(builder, b"direct-code-switch-merged-value", merged_value);
    reader.transcript.extensions(
        builder,
        b"direct-code-switch-merged-left-point",
        merged_left_point,
    );

    let selection_log = selected.len().next_power_of_two().ilog2();
    let selection_point = (0..selection_log)
        .map(|_| reader.challenge(builder, b"direct-code-switch-selection-left"))
        .collect::<Vec<_>>();
    let rho = reader.challenge(builder, b"direct-code-switch-opening-batch");
    let message = reader.litebullet(
        builder,
        Some(b"decide-direct-carry-message-litebullet"),
        b"litebullet-fold",
        target.message_rows.ilog2() as usize,
    )?;
    let generator = reader.litebullet(
        builder,
        Some(b"decide-direct-carry-generator-litebullet"),
        b"litebullet-fold",
        encoded_rows.ilog2() as usize,
    )?;
    let algebra = algebra(builder, reader.field);
    let prime = PrimeField::new(builder, reader.field.modulus);
    let selection_weights = algebra.tensor_weights(&selection_point);
    let selected_value = algebra.inner_product(iota, &selection_weights[..selected.len()]);
    let combined = prime.ext_add(&selected_value, &algebra.mul(&rho, merged_value));
    algebra.verify_litebullet(&combined, &message);
    let (message_left, message_right) = PcsAlgebra::fold_points(&message);
    let (generator_left, generator_right) = PcsAlgebra::fold_points(&generator);
    let base_point = &merged_left_point[row_factor.ilog2() as usize..];
    let opening_left_eval = algebra.tensor_inner_product(base_point, &message_left);
    let selection_left_eval =
        prime.ext_sub(&message.left_value, &algebra.mul(&rho, &opening_left_eval));
    algebra.verify_litebullet(&selection_left_eval, &generator);
    let expected_sparse_value = if all_rows {
        algebra.tensor_inner_product(&selection_point, &generator_left)
    } else {
        let generator_weights = selected
            .iter()
            .map(|&row| algebra.sparse_monomial_weight(&generator_left, row))
            .collect::<Vec<_>>();
        algebra.inner_product(&selection_weights[..selected.len()], &generator_weights)
    };
    algebra.assert_eq(
        "Decide sparse generator left evaluation",
        &expected_sparse_value,
        &generator.left_value,
    );
    Ok((
        PendingH {
            level: target_level,
            value: generator.right_value,
            left_point: generator_right,
            right_point: message_left,
        },
        EvalWithPoint {
            value: message.right_value,
            point: message_right,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::verify::verify_constraints;
    use mikros_qafold::{FullPrime65521Ext8, ShortQaFoldPC, koalabear::KoalaBearExt4};
    use rand08::{SeedableRng, rngs::StdRng};

    #[test]
    fn merged_switch_schedule_keeps_one_witness_column_and_one_terminal() {
        let mut config = DecideConfig {
            modulus: crate::field::F65521,
            parameter_digest: [1; 32],
            setup_digest: [2; 32],
            codes: vec![],
            setup_levels: vec![],
            row_factor: 4,
        };
        for log_rows in [2, 4, 6, 8] {
            config.codes.push(DecideCode {
                message_rows: 1 << log_rows,
                index: 2,
                generator_digest: [0; 32],
            });
            if log_rows > 2 {
                config.setup_levels.push(DecideLevel {
                    setup_root: [0; 32],
                    query_count: log_rows - 1,
                });
            }
            let builder = CircuitBuilder::new();
            let proof = DecideProof::alloc_with_mode(&builder, &config, true);
            if matches!(log_rows, 2 | 8) {
                assert!(proof.is_err());
                continue;
            }
            let proof = proof.unwrap();
            // The two H columns and one W column use a two-bit column point.
            // Lower switch: 2*(2+4+2+3)+6+3. Upper: 2*(2+6+4+5)+6+5.
            assert_eq!(proof.responses.len(), if log_rows == 4 { 31 } else { 76 });
            assert_eq!(proof.terminal.len(), 4);
            assert_eq!(proof.rounds.len(), config.codes.len() - 1);
            for (ordinal, round) in proof.rounds.iter().enumerate() {
                assert_eq!(
                    round.next_carry_root.is_some(),
                    ordinal + 1 < proof.rounds.len()
                );
                assert_eq!(round.setup.entries[0].len(), 8);
                assert_eq!(round.carry.as_ref().unwrap().entries[0].len(), 4);
            }
        }
    }

    fn native_decide<B: ShortBaseField<Extension = B>>(
        log_witness: usize,
        security_bits: usize,
        require_partial: bool,
    ) {
        let n_witness = 1 << log_witness;
        let pc = ShortQaFoldPC::<B>::new(n_witness, 4, 2, security_bits).unwrap();
        let mut rng = StdRng::seed_from_u64(31);
        let (pp, setup) = pc.setup(&mut rng).unwrap();
        let values = (0..n_witness).map(|i| B::from_u64(i as u64 + 17)).collect();
        let point = (0..log_witness)
            .map(|_| B::sample_uniform(&mut rng))
            .collect::<Vec<_>>();
        let (commitment, cache) = pc.commit_owned(&pp, values).unwrap();
        let (value, opening, pending) = pc
            .open_with_reduction(&pp, &commitment, &point, cache)
            .unwrap();
        let verified = pc
            .verify_opening_reduction(&pp, &commitment, &point, value, &opening)
            .unwrap();
        assert_eq!(verified, pending);
        let proof = pc.prove_decide(&pp, &setup, &pending).unwrap();
        assert!(pc.verify_decide(&pp, &setup, &verified, &proof).unwrap());
        assert!(
            proof.rounds.len() > 1,
            "fixture must exercise dynamic carry"
        );
        if require_partial {
            assert!(
                proof
                    .rounds
                    .iter()
                    .any(|round| matches!(round.setup_rows, ShortQaSetupRows::Partial(_)))
            );
        }
        let mut builder = CircuitBuilder::new();
        let field = FieldShape::for_modulus(B::MODULUS as u64).unwrap();
        let config = DecideConfig::from_parameters(&pp, &setup).unwrap();
        let witness = DecideProof::alloc(&builder, &config).unwrap();
        let pending_wires = pending
            .pending_h_claims
            .iter()
            .map(|claim| PendingH {
                level: claim.level,
                value: field.alloc_private(&builder),
                left_point: claim
                    .left_point
                    .iter()
                    .map(|_| field.alloc_private(&builder))
                    .collect(),
                right_point: claim
                    .right_point
                    .iter()
                    .map(|_| field.alloc_private(&builder))
                    .collect(),
            })
            .collect::<Vec<_>>();
        verify_decide(
            &mut builder,
            &config,
            &pending_wires,
            &witness,
            &pp.sequence.codes()[0],
        )
        .unwrap();
        let circuit = builder.build();
        let mut filler = circuit.new_witness_filler();
        for (wires, claim) in pending_wires.iter().zip(&pending.pending_h_claims) {
            field.fill(&mut filler, &wires.value, claim.value);
            for (point_wires, point) in [
                (&wires.left_point, &claim.left_point),
                (&wires.right_point, &claim.right_point),
            ] {
                for (wires, &value) in point_wires.iter().zip(point) {
                    field.fill(&mut filler, wires, value);
                }
            }
        }
        witness.fill(&mut filler, &proof).unwrap();
        circuit.populate_wire_witness(&mut filler).unwrap();
        verify_constraints(circuit.constraint_system(), filler.value_vec()).unwrap();
        if require_partial {
            let index = witness
                .rounds
                .iter()
                .find_map(|round| round.setup_indices.as_ref().map(|indices| indices[0]))
                .unwrap();
            let original = filler[index];
            filler[index] = Word::from_u64(original.as_u64() ^ 1);
            assert!(circuit.populate_wire_witness(&mut filler).is_err());
            filler[index] = original;
        }
        let tampered = witness.terminal[0][0];
        filler[tampered] = Word::from_u64((filler[tampered].as_u64() + 1) % field.modulus);
        assert!(circuit.populate_wire_witness(&mut filler).is_err());
    }

    #[test]
    fn direct_interleaved_decide_replays_native_carry_and_terminal() {
        native_decide::<FullPrime65521Ext8>(6, 32, false);
        native_decide::<KoalaBearExt4>(6, 32, false);
    }

    #[test]
    #[ignore = "larger native Decide sample circuit"]
    fn direct_interleaved_decide_replays_native_partial_rows() {
        native_decide::<FullPrime65521Ext8>(8, 4, true);
        native_decide::<KoalaBearExt4>(8, 4, true);
    }
}
