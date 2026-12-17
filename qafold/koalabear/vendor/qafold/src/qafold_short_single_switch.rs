//! One direct opening chain with one or two switches. The top witness fold and its public generator
//! claim enter the same mixed evaluation. There is no accumulator or second
//! transcript. The two response slices are a wire-format boundary only.

use super::*;
use crate::qafold_short::ShortQaMatrixClaim;

use decide_carry::ShortQaCodeSwitchCarry;

const DOMAIN: &[u8] = crate::protocol_hash::SWITCH_DOMAIN;

fn top_claims<E: ShortFieldElement>(top: VerifiedRound<E>) -> ShortQaCodeSwitchCarry<E> {
    ShortQaCodeSwitchCarry {
        generator_claim: ShortQaMatrixClaim {
            value: top.generator_value,
            point: (top.generator_left_point, top.generator_right_point),
        },
        folded_w_claim: ShortEvalWithPoint {
            value: top.next_value,
            point: top.next_point,
        },
        t_claims: Vec::new(),
    }
}

/// Claim order is fixed: the two generator columns, then one witness fold.
fn merged_claims<B: ShortBaseField>(
    pp: &ShortQaFoldParameters<B>,
    level: &ShortQaFoldSetupLevel<B>,
    claims: &ShortQaCodeSwitchCarry<B::Extension>,
) -> Result<decide_protocol::ShortQaPreparedDecideClaims<B::Extension>, Error> {
    let index = level.shape.level;
    let code = &pp.sequence.codes()[index];
    let reduction =
        ShortQaCode::<B>::verify_as_subprotocol(code.message_len(), code.index(), &claims.generator_claim)?;
    if !reduction.ok || !claims.t_claims.is_empty() {
        return Err(Error::InvalidCommitment);
    }
    prepare_short_decide_eval_claims(
        pp,
        level,
        index,
        &[reduction.alpha_claim],
        &[],
        Some(&claims.folded_w_claim),
    )
}

fn check_terminal<B: ShortBaseField>(
    target: &ShortQaCode<B>,
    terminal: &[B::Extension],
    carry: &decide_carry::ShortQaCodeSwitchCarry<B::Extension>,
) -> Result<bool, Error> {
    let generator = &carry.generator_claim;
    Ok(carry.t_claims.is_empty()
        && terminal.len() == target.message_len()
        && target.evaluate_generator_mle_extension(&generator.point.0, &generator.point.1)?
            == generator.value
        && mle_eval(terminal, &carry.folded_w_claim.point) == Some(carry.folded_w_claim.value))
}

impl<B: ShortBaseField> ShortQaFoldPC<B> {
    fn validate_single_switch(
        &self,
        pp: &ShortQaFoldParameters<B>,
        setup: &ShortQaFoldSetupCommitments<B>,
    ) -> Result<(), Error> {
        self.validate_setup_commitments(pp, setup)?;
        let codes = pp.sequence.codes();
        if !(2..=3).contains(&codes.len())
            || setup.levels() != codes.len()
            || !pp.derived_parameters().is_direct_interleaved()
            || codes.iter().any(|code| code.index() != 2)
            || self.recursive_index != 2
        {
            return Err(Error::InvalidParameters(
                "single switch requires two or three direct-interleaved rate-1/2 codes".into(),
            ));
        }
        Ok(())
    }

    /// Stream the top Boolean opening and merge both claims in each switch.
    /// Return only the top responses in the opening and the terminal vector
    /// only in the merged round. The first carry root is bound before sampling.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn open_boolean_rows_single_switch<T, R>(
        &self,
        pp: &ShortQaFoldParameters<B>,
        setup: &ShortQaFoldSetupCommitments<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        cache: Option<ShortQaStreamedCache>,
        column: T,
        row_block: R,
        full_matrix: bool,
    ) -> Result<
        (
            B::Extension,
            ShortQaFoldOpeningProof<B>,
            [u8; 32],
            ShortQaDecideProof<B>,
        ),
        Error,
    >
    where
        T: Fn(usize, &mut [B]) -> Result<(), Error> + Sync,
        R: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        self.open_product_rows_single_switch(
            pp, setup, commitment, point, cache, column, row_block, full_matrix,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn open_product_rows_single_switch<T, R>(
        &self,
        pp: &ShortQaFoldParameters<B>,
        setup: &ShortQaFoldSetupCommitments<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        cache: Option<ShortQaStreamedCache>,
        column: T,
        row_block: R,
        full_matrix: bool,
    ) -> Result<
        (
            B::Extension,
            ShortQaFoldOpeningProof<B>,
            [u8; 32],
            ShortQaDecideProof<B>,
        ),
        Error,
    >
    where
        T: crate::qafold_short_pc::TopProducts<B>,
        R: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        self.validate_single_switch(pp, setup)?;
        let mut transcript = ShortTranscriptWriter::<B>::new();
        transcript.absorb_bytes(b"single-switch-domain", DOMAIN);
        transcript.absorb_digest(b"single-switch-setup", &pp.setup_digest());
        let top = self.stream_top(
            pp,
            commitment,
            point,
            cache,
            column,
            row_block,
            true,
            full_matrix,
            transcript,
        )?;
        if top.terminal.is_some() {
            return Err(Error::InvalidCommitment);
        }
        let mut transcript = top.transcript;
        let opening = ShortQaFoldOpeningProof {
            responses: core::mem::take(&mut transcript.responses),
            top_round: top.top_round,
            extension_rounds: Vec::new(),
            base_vector: Vec::new(),
        };
        let (first_root, cache) = top.prepared.ok_or(Error::InvalidCommitment)?;
        let codes = pp.sequence.codes();
        let mut current = ShortQaFoldCommitment { root: first_root };
        let mut incoming = top_claims(top.reduction);
        let mut witness =
            ShortQaDerivedCarryCache::from_top_fold(&codes[codes.len() - 2], first_root, cache)?;
        let factor = pp.sequence.switch_ratio();
        let mut rounds = Vec::with_capacity(codes.len() - 1);
        for index in (1..codes.len()).rev() {
            let level = setup.level(index)?;
            let target = &codes[index - 1];
            let prepared = merged_claims(pp, level, &incoming)?;
            validate_current_carry(
                level.shape,
                prepared.carry_cols,
                true,
                factor,
                Some(&witness),
                Some(&current),
            )?;
            absorb_round_context_writer(index, level, Some(&current), &mut transcript);
            let mixed = prove_multi_eval::<B>(
                &prepared.claims,
                &setup_message_columns(pp, level, index)?,
                &[witness.message_entries()],
                prepared.log_rows,
                prepared.log_cols,
                &mut transcript,
            )?;
            let evaluation = mixed.reduction.reduced;
            if !mixed.reduction.ok || evaluation.point.len() != prepared.log_rows + prepared.log_cols {
                return Err(Error::InvalidCommitment);
            }
            let (col_point, row_point) = evaluation.point.split_at(prepared.log_cols);
            let selection = derive_row_selection_writer(
                target,
                0,
                pp.security_bits,
                target.codeword_len()?,
                &mut transcript,
            )?;
            let setup_rows = setup::open_short_setup_rows(&level.cache, &selection)?;
            let carry_rows = into_short_derived_carry_rows(witness, &selection)?;
            let (weights, carry_cols) = direct_interleaved_iota_weights(
                &tensor_weights(col_point),
                prepared.setup_cols,
                prepared.carry_cols,
                row_point,
                factor,
            )?;
            let iota = prove_short_decide_iota(
                index,
                &level.commitment,
                level.shape,
                &setup_rows,
                Some(&current),
                Some(&carry_rows),
                carry_cols,
                &selection,
                &weights,
                &mut transcript,
            )?;
            let folded = fold_short_direct_interleaved_witness(
                mixed.folded_vector,
                target.message_len(),
                factor,
                row_point,
            )?;
            // Bind the next witness before deriving any switch challenge.
            let (next, terminal) = if index > 1 {
                let carry = commit_short_direct_interleaved_carry(
                    &codes[index - 2],
                    folded,
                    target.message_len(),
                    1,
                    factor,
                )?;
                absorb_next_carry_writer(Some(&carry.0), &mut transcript);
                (Some(carry), Vec::new())
            } else {
                absorb_next_carry_writer(None, &mut transcript);
                absorb_next_layer_writer(
                    &mut transcript,
                    NextLayerBinding::TerminalVector(hash_terminal_vector::<B>(&folded)?),
                );
                (None, folded)
            };
            let message = next
                .as_ref()
                .map_or(terminal.as_slice(), |(_, cache)| cache.message_entries());
            incoming = prove_short_qa_direct_code_switch_carry(
                target,
                index - 1,
                factor,
                &selection,
                &iota,
                message,
                evaluation.value,
                row_point,
                &mut transcript,
            )?;
            rounds.push(ShortQaDecideRound {
                level: index,
                next_carry_root: next.as_ref().map(|(commitment, _)| commitment.root),
                setup_rows,
                carry_rows: Some(carry_rows),
            });
            if let Some((root, cache)) = next {
                current = root;
                witness = cache;
            } else {
                if !check_terminal(target, &terminal, &incoming)? {
                    return Err(Error::InvalidCommitment);
                }
                let merged = ShortQaDecideProof {
                    responses: transcript.responses,
                    rounds,
                    base_vector: terminal,
                };
                return Ok((top.claimed_value, opening, first_root, merged));
            }
        }
        Err(Error::InvalidCommitment)
    }

    /// Verify a complete direct opening chain, including the pinned generator
    /// rows and the folded witness authenticated under the first carry root.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_single_switch(
        &self,
        pp: &ShortQaFoldParameters<B>,
        setup: &ShortQaFoldSetupCommitments<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        claimed_value: B::Extension,
        opening: &ShortQaFoldOpeningProof<B>,
        first_root: &[u8; 32],
        merged: &ShortQaDecideProof<B>,
    ) -> Result<bool, Error> {
        self.validate_single_switch(pp, setup)?;
        let codes = pp.sequence.codes();
        if point.len() != self.n_witness.ilog2() as usize
            || !opening.extension_rounds.is_empty()
            || !opening.base_vector.is_empty()
            || merged.rounds.len() != codes.len() - 1
            || merged.base_vector.len() != codes[0].message_len()
        {
            return Ok(false);
        }
        let responses = [opening.responses.as_slice(), merged.responses.as_slice()].concat();
        let mut transcript = ShortTranscriptReader::<B>::new(&responses);
        transcript.absorb_bytes(b"single-switch-domain", DOMAIN);
        transcript.absorb_digest(b"single-switch-setup", &pp.setup_digest());
        transcript.absorb_digest(b"parameters", &pp.parameter_digest);
        transcript.absorb_digest(b"commitment", &commitment.root);
        transcript.absorb_extensions(b"point", point)?;
        transcript.absorb_extension(b"claimed-value", claimed_value)?;
        let Some(top) = verify_base_round::<B>(
            pp.sequence.top_code()?,
            pp.security_bits,
            0,
            commitment.root,
            pp.sequence.base_columns()?,
            point,
            claimed_value,
            NextLayerBinding::ExtensionRoot(*first_root),
            &opening.top_round,
            &mut transcript,
        )?
        else {
            return Ok(false);
        };
        // Concatenation must not permit a malleable response boundary.
        if transcript.response_cursor != opening.responses.len() {
            return Ok(false);
        }
        let mut current = ShortQaFoldCommitment { root: *first_root };
        let mut incoming = top_claims(top);
        let factor = pp.sequence.switch_ratio();
        for (index, round) in (1..codes.len()).rev().zip(&merged.rounds) {
            let Some(carry_rows) = round.carry_rows.as_ref() else {
                return Ok(false);
            };
            if round.level != index || round.next_carry_root.is_some() != (index > 1) {
                return Ok(false);
            }
            let level = setup.level(index)?;
            let target = &codes[index - 1];
            let prepared = merged_claims(pp, level, &incoming)?;
            absorb_round_context_reader(index, level, Some(&current), &mut transcript);
            let mixed = verify_multi_eval::<B>(
                &prepared.claims,
                prepared.log_rows,
                prepared.log_cols,
                &mut transcript,
            )?;
            let evaluation = mixed.reduced;
            if !mixed.ok || evaluation.point.len() != prepared.log_rows + prepared.log_cols {
                return Ok(false);
            }
            let (col_point, row_point) = evaluation.point.split_at(prepared.log_cols);
            let selection = derive_row_selection_reader(
                target,
                0,
                pp.security_bits,
                target.codeword_len()?,
                &mut transcript,
            )?;
            let (weights, carry_cols) = direct_interleaved_iota_weights(
                &tensor_weights(col_point),
                prepared.setup_cols,
                prepared.carry_cols,
                row_point,
                factor,
            )?;
            let iota = verify_short_decide_iota(
                index,
                &level.commitment,
                level.shape,
                &round.setup_rows,
                Some(&current),
                Some(carry_rows),
                carry_cols,
                &selection,
                &weights,
                &mut transcript,
            )?;
            let next = round.next_carry_root.map(|root| ShortQaFoldCommitment { root });
            absorb_next_carry_reader(next.as_ref(), &mut transcript);
            if let Some(root) = next {
                current = root;
            } else {
                absorb_next_layer_reader(
                    &mut transcript,
                    NextLayerBinding::TerminalVector(hash_terminal_vector::<B>(&merged.base_vector)?),
                );
            }
            incoming = verify_short_qa_direct_code_switch_carry(
                target,
                index - 1,
                factor,
                &selection,
                &iota,
                evaluation.value,
                row_point,
                &mut transcript,
            )?;
        }
        Ok(transcript.is_exhausted() && check_terminal(&codes[0], &merged.base_vector, &incoming)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::koalabear::KoalaBearExt4 as F;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn single_switch_covers_both_chain_lengths_and_rejects_tampering() {
        let mut rng = StdRng::seed_from_u64(0x7369_6e67_6c65);
        let values: Vec<_> = (0..1024).map(|_| F::sample_uniform(&mut rng)).collect();
        let point: Vec<_> = (0..10).map(|_| F::sample_uniform(&mut rng)).collect();
        let column = |index: usize, output: &mut [F]| {
            output.copy_from_slice(&values[index * 256..(index + 1) * 256]);
            Ok(())
        };
        let mut coefficients = values.clone();
        for data in coefficients.chunks_exact_mut(256) {
            crate::qafold_short::mobius_rows(data, 1);
        }
        let block = |first: usize, width: usize, output: &mut [F]| {
            for (i, value) in output.iter_mut().enumerate() {
                *value = coefficients[(first + i % width) * 256 + i / width];
            }
            Ok(())
        };
        for (terminal, levels) in [(64, 2), (16, 3), (4, 4), (256, 1)] {
            let pc = ShortQaFoldPC::<F>::new_with_recursive_index(1024, 4, 2, 2, 16)
                .unwrap()
                .with_terminal_message_limit(terminal)
                .unwrap();
            let (pp, setup) = pc.setup(&mut rng).unwrap();
            assert_eq!(pp.sequence.codes().len(), levels);
            let (commitment, cache) = pc.commit_rows(&pp, block).unwrap();
            let result = pc.open_boolean_rows_single_switch(
                &pp,
                &setup,
                &commitment,
                &point,
                Some(cache),
                column,
                block,
                false,
            );
            if !(2..=3).contains(&levels) {
                assert!(result.is_err());
                continue;
            }
            let (value, top, root, proof) = result.unwrap();
            assert_eq!(mle_eval(&coefficients, &point), Some(value));
            assert_eq!(proof.rounds.len(), levels - 1);
            assert_eq!(proof.base_vector.len(), terminal);
            assert!(top.extension_rounds.is_empty() && top.base_vector.is_empty());
            let roundtrip = ShortQaFoldOpeningProof::<F>::from_bytes(&top.to_bytes().unwrap()).unwrap();
            let merged = ShortQaDecideProof::<F>::from_bytes(&proof.to_bytes().unwrap()).unwrap();
            let verify = |opening: &ShortQaFoldOpeningProof<F>, first, chain: &ShortQaDecideProof<F>| {
                pc.verify_single_switch(&pp, &setup, &commitment, &point, value, opening, &first, chain)
                    .unwrap_or(false)
            };
            assert!(verify(&roundtrip, root, &merged));
            let recomputed = pc
                .open_boolean_rows_single_switch(
                    &pp,
                    &setup,
                    &commitment,
                    &point,
                    None,
                    column,
                    block,
                    levels == 2,
                )
                .unwrap();
            assert_eq!(recomputed, (value, roundtrip, root, merged));
            let mut wrong_root = root;
            wrong_root[0] ^= 1;
            assert!(!verify(&top, wrong_root, &proof));
            let mut changed = proof.clone();
            changed.base_vector[0] += F::one();
            assert!(!verify(&top, root, &changed));
            changed = proof.clone();
            changed.rounds[0].carry_rows = None;
            assert!(!verify(&top, root, &changed));
            changed = proof.clone();
            if let Some(next) = changed.rounds[0].next_carry_root.as_mut() {
                next[0] ^= 1;
            } else {
                changed.rounds[0].next_carry_root = Some(root);
            }
            assert!(!verify(&top, root, &changed));
            changed = proof.clone();
            changed.responses.push(F::one());
            assert!(!verify(&top, root, &changed));
            let mut prefix = top.clone();
            changed = proof.clone();
            prefix.responses.push(changed.responses.remove(0));
            assert!(!verify(&prefix, root, &changed));
            prefix = top.clone();
            prefix.base_vector.push(F::one());
            assert!(!verify(&prefix, root, &proof));
        }
    }
}
