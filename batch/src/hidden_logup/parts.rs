//! LogUp over query and table parts with a common logical length.

use super::*;

/// Prove one LogUp argument over multiple fixed-size query and table parts.
/// Tuple compression is shared by every part, multiplicities are computed over
/// the union of table parts, and a single batch inversion covers all parts.
pub fn prove_hidden_logup_parts(
    label: &[u8],
    parameters: &DoryProverParameters,
    query_parts: &[Vec<MixedLogUpColumn<'_>>],
    table_parts: &[Vec<MixedLogUpColumn<'_>>],
    rng: &mut impl RngCore,
) -> Result<HiddenLogUpPartsProof, HiddenLogUpError> {
    let (reduction, pending) =
        prove_hidden_logup_parts_deferred(label, parameters, query_parts, table_parts, rng)?;
    let relation_opening = prove_hidden_logup_openings_batch(parameters, &[&pending], rng)?;
    Ok(HiddenLogUpPartsProof {
        auxiliary_commitments: reduction.auxiliary_commitments,
        identity_reduction: reduction.identity_reduction,
        sum_reduction: reduction.sum_reduction,
        relation_opening,
    })
}

/// Reduce a multipart LogUp while deferring all terminal Dory openings.
pub fn prove_hidden_logup_parts_deferred<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    query_parts: &[Vec<MixedLogUpColumn<'a>>],
    table_parts: &[Vec<MixedLogUpColumn<'a>>],
    rng: &mut impl RngCore,
) -> Result<
    (
        HiddenLogUpPartsReductionProof,
        HiddenLogUpProverOpeningState<'a>,
    ),
    HiddenLogUpError,
> {
    prove_hidden_logup_parts_deferred_with_grid(
        label,
        parameters,
        None,
        query_parts,
        table_parts,
        rng,
    )
}

/// Reduce a multipart LogUp whose five auxiliary matrices are committed as
/// low-index prefixes of the shared Section 6 Dory grid.
pub fn prove_hidden_logup_parts_deferred_on_grid<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    query_parts: &[Vec<MixedLogUpColumn<'a>>],
    table_parts: &[Vec<MixedLogUpColumn<'a>>],
    rng: &mut impl RngCore,
) -> Result<
    (
        HiddenLogUpPartsReductionProof,
        HiddenLogUpProverOpeningState<'a>,
    ),
    HiddenLogUpError,
> {
    prove_hidden_logup_parts_deferred_with_grid(
        label,
        parameters,
        Some(grid),
        query_parts,
        table_parts,
        rng,
    )
}

fn prove_hidden_logup_parts_deferred_with_grid<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    grid: Option<&Section6DoryGrid>,
    query_parts: &[Vec<MixedLogUpColumn<'a>>],
    table_parts: &[Vec<MixedLogUpColumn<'a>>],
    rng: &mut impl RngCore,
) -> Result<
    (
        HiddenLogUpPartsReductionProof,
        HiddenLogUpProverOpeningState<'a>,
    ),
    HiddenLogUpError,
> {
    let (logical_len, tuple_width) = validate_mixed_prover_parts(query_parts, table_parts)?;
    if let Some(grid) = grid {
        validate_part_matrices_fit_grid(logical_len, query_parts.len(), table_parts.len(), grid)?;
    }
    let query_statements = prover_part_statements(query_parts);
    let table_statements = prover_part_statements(table_parts);
    let (mut transcript, compression_challenge) = source_parts_transcript_and_challenge(
        label,
        &query_statements,
        &table_statements,
        logical_len,
        tuple_width,
    )?;

    let query_keys = compress_prover_parts(query_parts, compression_challenge, logical_len)?;
    let table_keys = compress_prover_parts(table_parts, compression_challenge, logical_len)?;
    let multiplicities = compute_part_multiplicities(&query_keys, &table_keys)?;
    let committed_query_keys = commit_auxiliary_matrix(parameters, grid, &query_keys)?;
    let committed_table_keys = commit_auxiliary_matrix(parameters, grid, &table_keys)?;
    let committed_multiplicities = commit_auxiliary_matrix(parameters, grid, &multiplicities)?;
    let denominator_challenge = append_pre_beta_parts_and_challenge(
        &mut transcript,
        logical_len,
        &committed_query_keys,
        &committed_table_keys,
        &committed_multiplicities,
    );
    let all_inverses = batch_inverse_part_denominators(
        &query_keys,
        &table_keys,
        denominator_challenge,
        logical_len,
    )?;
    let query_part_count = query_parts.len();
    let table_part_count = table_parts.len();
    let committed_query_inverses = commit_inverse_matrix(
        parameters,
        grid,
        &all_inverses,
        0,
        query_part_count,
        logical_len,
    )?;
    let committed_table_inverses = commit_inverse_matrix(
        parameters,
        grid,
        &all_inverses,
        query_part_count,
        table_part_count,
        logical_len,
    )?;
    let part_batch_challenge = append_post_inverse_parts_and_challenge(
        &mut transcript,
        query_part_count,
        table_part_count,
        &committed_query_inverses[0].commitment,
        &committed_table_inverses[0].commitment,
    );

    let (query_key_hidden, query_key_public, query_key_expression) =
        prover_batched_key_relation_inputs(
            query_parts,
            &query_keys,
            &committed_query_keys,
            compression_challenge,
            part_batch_challenge,
        );
    let (query_inverse_tables, query_inverse_expression) = prover_batched_inverse_inputs(
        &query_keys,
        &committed_query_keys,
        &all_inverses,
        0,
        logical_len,
        &committed_query_inverses,
        denominator_challenge,
        part_batch_challenge,
    );
    let (table_key_hidden, table_key_public, table_key_expression) =
        prover_batched_key_relation_inputs(
            table_parts,
            &table_keys,
            &committed_table_keys,
            compression_challenge,
            part_batch_challenge,
        );
    let (table_inverse_tables, table_inverse_expression) = prover_batched_inverse_inputs(
        &table_keys,
        &committed_table_keys,
        &all_inverses,
        query_part_count,
        logical_len,
        &committed_table_inverses,
        denominator_challenge,
        part_batch_challenge,
    );
    let sum_tables = prover_parts_sum_tables(
        &all_inverses,
        logical_len,
        &multiplicities,
        &committed_query_inverses,
        &committed_multiplicities,
        &committed_table_inverses,
    );
    let sum_expression = parts_sum_balance_expression(query_part_count, table_part_count);
    let identity_items = [
        HiddenRelationBatchProverItem {
            tables: &query_key_hidden,
            public_tables: &query_key_public,
            expression: &query_key_expression,
        },
        HiddenRelationBatchProverItem {
            tables: &table_key_hidden,
            public_tables: &table_key_public,
            expression: &table_key_expression,
        },
        HiddenRelationBatchProverItem {
            tables: &query_inverse_tables,
            public_tables: &[],
            expression: &query_inverse_expression,
        },
        HiddenRelationBatchProverItem {
            tables: &table_inverse_tables,
            public_tables: &[],
            expression: &table_inverse_expression,
        },
    ];
    let (identity_reduction, identity_pending) = prove_hidden_relations_batch_deferred(
        &relation_label(label, b"parts-identity-batch"),
        parameters,
        &identity_items,
        rng,
    )?;
    let sum_items = [HiddenRelationBatchProverItem {
        tables: &sum_tables,
        public_tables: &[],
        expression: &sum_expression,
    }];
    let (sum_reduction, sum_pending) = prove_hidden_sum_relations_batch_deferred(
        &relation_label(label, b"parts-sum-batch"),
        parameters,
        &sum_items,
        rng,
    )?;

    let reduction = HiddenLogUpPartsReductionProof {
        auxiliary_commitments: HiddenLogUpPartsAuxCommitments {
            query_keys: committed_query_keys[0].commitment.clone(),
            table_keys: committed_table_keys[0].commitment.clone(),
            multiplicities: committed_multiplicities[0].commitment.clone(),
            query_inverses: committed_query_inverses[0].commitment.clone(),
            table_inverses: committed_table_inverses[0].commitment.clone(),
        },
        identity_reduction,
        sum_reduction,
    };
    let pending = HiddenLogUpProverOpeningState {
        relation_claims: [identity_pending.into_claims(), sum_pending.into_claims()],
        tables: HiddenLogUpProverTables::Parts(HiddenLogUpPartsProverTables {
            logical_len,
            query_hidden_parts: query_parts
                .iter()
                .map(|part| hidden_prover_tables(part))
                .collect(),
            table_hidden_parts: table_parts
                .iter()
                .map(|part| hidden_prover_tables(part))
                .collect(),
            query_keys,
            table_keys,
            multiplicities,
            all_inverses,
            committed_query_keys,
            committed_table_keys,
            committed_multiplicities,
            committed_query_inverses,
            committed_table_inverses,
        }),
    };
    Ok((reduction, pending))
}

/// Verify a multipart LogUp without receiving any hidden source or auxiliary
/// values. Public source columns remain verifier-known statement data.
pub fn verify_hidden_logup_parts(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    query_parts: &[Vec<MixedLogUpColumnStatement<'_>>],
    table_parts: &[Vec<MixedLogUpColumnStatement<'_>>],
    proof: &HiddenLogUpPartsProof,
) -> Result<(), HiddenLogUpError> {
    let reduction = HiddenLogUpPartsReductionProof {
        auxiliary_commitments: proof.auxiliary_commitments.clone(),
        identity_reduction: proof.identity_reduction.clone(),
        sum_reduction: proof.sum_reduction.clone(),
    };
    let pending = verify_hidden_logup_parts_deferred(
        label,
        parameters,
        query_parts,
        table_parts,
        &reduction,
    )?;
    verify_hidden_logup_openings_batch(parameters, &[&pending], &proof.relation_opening)
}

/// Verify a multipart LogUp reduction and return its terminal opening claims.
pub fn verify_hidden_logup_parts_deferred<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    query_parts: &[Vec<MixedLogUpColumnStatement<'a>>],
    table_parts: &[Vec<MixedLogUpColumnStatement<'a>>],
    proof: &'a HiddenLogUpPartsReductionProof,
) -> Result<HiddenLogUpVerifierOpeningState<'a>, HiddenLogUpError> {
    let (logical_len, tuple_width) = validate_mixed_statement_parts(query_parts, table_parts)?;
    validate_parts_proof_shape(query_parts.len(), table_parts.len())?;
    let (mut transcript, compression_challenge) = source_parts_transcript_and_challenge(
        label,
        query_parts,
        table_parts,
        logical_len,
        tuple_width,
    )?;
    let aux = &proof.auxiliary_commitments;
    let denominator_challenge = append_pre_beta_part_commitments_and_challenge(
        &mut transcript,
        logical_len,
        query_parts.len(),
        table_parts.len(),
        &aux.query_keys,
        &aux.table_keys,
        &aux.multiplicities,
    );

    let part_batch_challenge = append_post_inverse_parts_and_challenge(
        &mut transcript,
        query_parts.len(),
        table_parts.len(),
        &aux.query_inverses,
        &aux.table_inverses,
    );
    let query_key_statements =
        auxiliary_matrix_statements(&aux.query_keys, logical_len, query_parts.len());
    let table_key_statements =
        auxiliary_matrix_statements(&aux.table_keys, logical_len, table_parts.len());
    let multiplicity_statements =
        auxiliary_matrix_statements(&aux.multiplicities, logical_len, table_parts.len());
    let query_inverse_statements =
        auxiliary_matrix_statements(&aux.query_inverses, logical_len, query_parts.len());
    let table_inverse_statements =
        auxiliary_matrix_statements(&aux.table_inverses, logical_len, table_parts.len());

    let (query_key_hidden, query_key_public, query_key_expression) =
        verifier_batched_key_relation_inputs(
            query_parts,
            &query_key_statements,
            compression_challenge,
            part_batch_challenge,
        );
    let query_inverse_tables =
        interleave_statements(&query_key_statements, &query_inverse_statements);
    let query_inverse_expression = batched_inverse_expression(
        query_parts.len(),
        denominator_challenge,
        part_batch_challenge,
    );

    let (table_key_hidden, table_key_public, table_key_expression) =
        verifier_batched_key_relation_inputs(
            table_parts,
            &table_key_statements,
            compression_challenge,
            part_batch_challenge,
        );
    let table_inverse_tables =
        interleave_statements(&table_key_statements, &table_inverse_statements);
    let table_inverse_expression = batched_inverse_expression(
        table_parts.len(),
        denominator_challenge,
        part_batch_challenge,
    );
    let identity_items = [
        HiddenRelationBatchVerifierItem {
            tables: &query_key_hidden,
            public_tables: &query_key_public,
            expression: &query_key_expression,
        },
        HiddenRelationBatchVerifierItem {
            tables: &table_key_hidden,
            public_tables: &table_key_public,
            expression: &table_key_expression,
        },
        HiddenRelationBatchVerifierItem {
            tables: &query_inverse_tables,
            public_tables: &[],
            expression: &query_inverse_expression,
        },
        HiddenRelationBatchVerifierItem {
            tables: &table_inverse_tables,
            public_tables: &[],
            expression: &table_inverse_expression,
        },
    ];
    let identity_pending = verify_hidden_relations_batch_deferred(
        &relation_label(label, b"parts-identity-batch"),
        parameters,
        &identity_items,
        &proof.identity_reduction,
    )?;

    let mut sum_tables = query_inverse_statements.clone();
    for part in 0..table_parts.len() {
        sum_tables.push(multiplicity_statements[part]);
        sum_tables.push(table_inverse_statements[part]);
    }
    let sum_expression = parts_sum_balance_expression(query_parts.len(), table_parts.len());
    let sum_items = [HiddenRelationBatchVerifierItem {
        tables: &sum_tables,
        public_tables: &[],
        expression: &sum_expression,
    }];
    let sum_pending = verify_hidden_sum_relations_batch_deferred(
        &relation_label(label, b"parts-sum-batch"),
        parameters,
        &sum_items,
        &proof.sum_reduction,
    )?;

    let relation_claims = [identity_pending.into_claims(), sum_pending.into_claims()];
    Ok(HiddenLogUpVerifierOpeningState {
        relation_claims,
        tables: HiddenLogUpVerifierTables::Parts(HiddenLogUpPartsVerifierTables {
            query_hidden_parts: query_parts
                .iter()
                .map(|part| hidden_statement_tables(part))
                .collect(),
            table_hidden_parts: table_parts
                .iter()
                .map(|part| hidden_statement_tables(part))
                .collect(),
            query_keys: query_key_statements,
            table_keys: table_key_statements,
            multiplicities: multiplicity_statements,
            query_inverses: query_inverse_statements,
            table_inverses: table_inverse_statements,
        }),
    })
}

/// Verify a multipart LogUp reduction whose terminal claims will be opened on
/// the shared Section 6 Dory grid.
pub fn verify_hidden_logup_parts_deferred_on_grid<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    grid: &Section6DoryGrid,
    query_parts: &[Vec<MixedLogUpColumnStatement<'a>>],
    table_parts: &[Vec<MixedLogUpColumnStatement<'a>>],
    proof: &'a HiddenLogUpPartsReductionProof,
) -> Result<HiddenLogUpVerifierOpeningState<'a>, HiddenLogUpError> {
    let (logical_len, _) = validate_mixed_statement_parts(query_parts, table_parts)?;
    validate_part_matrices_fit_grid(logical_len, query_parts.len(), table_parts.len(), grid)?;
    verify_hidden_logup_parts_deferred(label, parameters, query_parts, table_parts, proof)
}

fn validate_parts_proof_shape(
    query_part_count: usize,
    table_part_count: usize,
) -> Result<(), HiddenLogUpError> {
    if query_part_count == 0 || table_part_count == 0 {
        return Err(HiddenLogUpError::ProofShape);
    }
    Ok(())
}

fn validate_mixed_prover_parts(
    query_parts: &[Vec<MixedLogUpColumn<'_>>],
    table_parts: &[Vec<MixedLogUpColumn<'_>>],
) -> Result<(usize, usize), HiddenLogUpError> {
    let query_statements = prover_part_statements(query_parts);
    let table_statements = prover_part_statements(table_parts);
    let (logical_len, tuple_width) =
        validate_mixed_statement_parts(&query_statements, &table_statements)?;
    for (side, parts) in [
        (HiddenLogUpSide::Query, query_parts),
        (HiddenLogUpSide::Table, table_parts),
    ] {
        for (part, columns) in parts.iter().enumerate() {
            for (column, source) in columns.iter().enumerate() {
                if let MixedLogUpColumn::Hidden(source) = source {
                    if source.values.len() != logical_len {
                        return Err(HiddenLogUpError::PartSourceValueLength {
                            side,
                            part,
                            column,
                            expected: logical_len,
                            actual: source.values.len(),
                        });
                    }
                }
            }
        }
    }
    Ok((logical_len, tuple_width))
}

fn validate_mixed_statement_parts(
    query_parts: &[Vec<MixedLogUpColumnStatement<'_>>],
    table_parts: &[Vec<MixedLogUpColumnStatement<'_>>],
) -> Result<(usize, usize), HiddenLogUpError> {
    if query_parts.is_empty() {
        return Err(HiddenLogUpError::EmptyParts {
            side: HiddenLogUpSide::Query,
        });
    }
    if table_parts.is_empty() {
        return Err(HiddenLogUpError::EmptyParts {
            side: HiddenLogUpSide::Table,
        });
    }
    let tuple_width = query_parts[0].len();
    if tuple_width == 0 {
        return Err(HiddenLogUpError::EmptyTuple);
    }
    if table_parts[0].len() != tuple_width {
        return Err(HiddenLogUpError::TupleWidth {
            query: tuple_width,
            table: table_parts[0].len(),
        });
    }
    let logical_len = mixed_statement_len(&query_parts[0][0]);
    if logical_len < 2 || !logical_len.is_power_of_two() {
        return Err(HiddenLogUpError::InvalidLogicalLength(logical_len));
    }
    for (side, parts) in [
        (HiddenLogUpSide::Query, query_parts),
        (HiddenLogUpSide::Table, table_parts),
    ] {
        for (part, columns) in parts.iter().enumerate() {
            if columns.len() != tuple_width {
                return Err(HiddenLogUpError::PartTupleWidth {
                    side,
                    part,
                    expected: tuple_width,
                    actual: columns.len(),
                });
            }
            for (column, statement) in columns.iter().enumerate() {
                let actual = mixed_statement_len(statement);
                if actual != logical_len {
                    return Err(HiddenLogUpError::PartColumnLength {
                        side,
                        part,
                        column,
                        expected: logical_len,
                        actual,
                    });
                }
            }
        }
    }
    Ok((logical_len, tuple_width))
}

fn prover_part_statements<'a>(
    parts: &[Vec<MixedLogUpColumn<'a>>],
) -> Vec<Vec<MixedLogUpColumnStatement<'a>>> {
    parts
        .iter()
        .map(|part| prover_column_statements(part))
        .collect()
}

fn source_parts_transcript_and_challenge(
    label: &[u8],
    query_parts: &[Vec<MixedLogUpColumnStatement<'_>>],
    table_parts: &[Vec<MixedLogUpColumnStatement<'_>>],
    logical_len: usize,
    tuple_width: usize,
) -> Result<(Blake2bTranscript<JoltFr>, ArkFr), HiddenLogUpError> {
    let mut transcript = Blake2bTranscript::<JoltFr>::new(LOGUP_TRANSCRIPT_DOMAIN);
    transcript.append(&Label(b"lu_parts_sources"));
    transcript.append(&LabelWithCount(b"lu_label", label.len() as u64));
    transcript.append_bytes(label);
    transcript.append_labeled(b"lu_len", &U64Word(logical_len as u64));
    transcript.append_labeled(b"lu_width", &U64Word(tuple_width as u64));
    transcript.append(&LabelWithCount(b"lu_query_parts", query_parts.len() as u64));
    for (part, columns) in query_parts.iter().enumerate() {
        transcript.append_labeled(b"lu_query_part", &U64Word(part as u64));
        transcript.append(&LabelWithCount(b"lu_query_cols", columns.len() as u64));
        for column in columns {
            append_source_column(&mut transcript, HiddenLogUpSide::Query, column)?;
        }
    }
    transcript.append(&LabelWithCount(b"lu_table_parts", table_parts.len() as u64));
    for (part, columns) in table_parts.iter().enumerate() {
        transcript.append_labeled(b"lu_table_part", &U64Word(part as u64));
        transcript.append(&LabelWithCount(b"lu_table_cols", columns.len() as u64));
        for column in columns {
            append_source_column(&mut transcript, HiddenLogUpSide::Table, column)?;
        }
    }
    let challenge = ArkFr::from(transcript.challenge());
    if challenge.is_zero() {
        return Err(HiddenLogUpError::ZeroCompressionChallenge);
    }
    Ok((transcript, challenge))
}

fn compress_prover_parts(
    parts: &[Vec<MixedLogUpColumn<'_>>],
    challenge: ArkFr,
    logical_len: usize,
) -> Result<Vec<Vec<ArkFr>>, HiddenLogUpError> {
    parts
        .iter()
        .map(|part| {
            let columns = part
                .iter()
                .map(mixed_prover_values)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(compress_tuple_columns(&columns, challenge, logical_len))
        })
        .collect()
}

fn compute_part_multiplicities(
    query_keys: &[Vec<ArkFr>],
    table_keys: &[Vec<ArkFr>],
) -> Result<Vec<Vec<ArkFr>>, HiddenLogUpError> {
    let table_len = table_keys.first().map_or(0, Vec::len);
    let mut first_table_position = HashMap::with_capacity(table_keys.len() * table_len);
    for (part, keys) in table_keys.iter().enumerate() {
        for (index, key) in keys.iter().copied().enumerate() {
            first_table_position.entry(key).or_insert((part, index));
        }
    }
    let mut counts = vec![vec![0_u64; table_len]; table_keys.len()];
    let mut query_index = 0;
    for keys in query_keys {
        for key in keys {
            let Some(&(part, index)) = first_table_position.get(key) else {
                return Err(HiddenLogUpError::MissingQueryTuple { query_index });
            };
            counts[part][index] = counts[part][index].checked_add(1).ok_or(
                HiddenLogUpError::MultiplicityOverflow {
                    table_index: part * table_len + index,
                },
            )?;
            query_index += 1;
        }
    }
    Ok(counts
        .into_iter()
        .map(|part| part.into_iter().map(ArkFr::from).collect())
        .collect())
}

fn batch_inverse_part_denominators(
    query_keys: &[Vec<ArkFr>],
    table_keys: &[Vec<ArkFr>],
    beta: ArkFr,
    logical_len: usize,
) -> Result<Vec<ArkFr>, HiddenLogUpError> {
    let mut denominators = Vec::with_capacity((query_keys.len() + table_keys.len()) * logical_len);
    for keys in query_keys.iter().chain(table_keys) {
        denominators.extend(keys.iter().map(|key| beta + key));
    }
    for (flat_index, denominator) in denominators.iter().enumerate() {
        if denominator.is_zero() {
            let part = flat_index / logical_len;
            let index = flat_index % logical_len;
            let (side, part) = if part < query_keys.len() {
                (HiddenLogUpSide::Query, part)
            } else {
                (HiddenLogUpSide::Table, part - query_keys.len())
            };
            return Err(HiddenLogUpError::SingularPartDenominator { side, part, index });
        }
    }
    batch_inversion(&mut denominators);
    Ok(denominators)
}

fn append_pre_beta_parts_and_challenge(
    transcript: &mut Blake2bTranscript<JoltFr>,
    logical_len: usize,
    query_keys: &[CommittedDoryFieldVector],
    table_keys: &[CommittedDoryFieldVector],
    multiplicities: &[CommittedDoryFieldVector],
) -> ArkFr {
    append_pre_beta_part_commitments_and_challenge(
        transcript,
        logical_len,
        query_keys.len(),
        table_keys.len(),
        &query_keys[0].commitment,
        &table_keys[0].commitment,
        &multiplicities[0].commitment,
    )
}

fn append_pre_beta_part_commitments_and_challenge(
    transcript: &mut Blake2bTranscript<JoltFr>,
    logical_len: usize,
    query_part_count: usize,
    table_part_count: usize,
    query_keys: &DoryCommitment,
    table_keys: &DoryCommitment,
    multiplicities: &DoryCommitment,
) -> ArkFr {
    transcript.append(&Label(b"lu_parts_pre_beta"));
    transcript.append_labeled(b"lu_query_key_parts", &U64Word(query_part_count as u64));
    transcript.append_labeled(b"lu_query_keys", query_keys);
    transcript.append_labeled(b"lu_table_key_parts", &U64Word(table_part_count as u64));
    transcript.append_labeled(b"lu_table_keys", table_keys);
    transcript.append_labeled(b"lu_mult", multiplicities);
    transcript.append_labeled(b"lu_aux_len", &U64Word(logical_len as u64));
    ArkFr::from(transcript.challenge())
}

fn append_post_inverse_parts_and_challenge(
    transcript: &mut Blake2bTranscript<JoltFr>,
    query_part_count: usize,
    table_part_count: usize,
    query_inverses: &DoryCommitment,
    table_inverses: &DoryCommitment,
) -> ArkFr {
    transcript.append(&Label(b"lu_parts_post_inverse"));
    transcript.append_labeled(b"lu_query_inverse_parts", &U64Word(query_part_count as u64));
    transcript.append_labeled(b"lu_query_inverses", query_inverses);
    transcript.append_labeled(b"lu_table_inverse_parts", &U64Word(table_part_count as u64));
    transcript.append_labeled(b"lu_table_inverses", table_inverses);
    let mut challenge = ArkFr::from(transcript.challenge());
    let mut retry = 0_u64;
    while challenge.is_zero() {
        retry += 1;
        transcript.append_labeled(b"lu_batch_retry", &U64Word(retry));
        challenge = ArkFr::from(transcript.challenge());
    }
    challenge
}

fn prover_parts_sum_tables<'a>(
    all_inverses: &'a [ArkFr],
    logical_len: usize,
    multiplicities: &'a [Vec<ArkFr>],
    query_inverses: &'a [CommittedDoryFieldVector],
    committed_multiplicities: &'a [CommittedDoryFieldVector],
    table_inverses: &'a [CommittedDoryFieldVector],
) -> Vec<HiddenRelationTable<'a>> {
    let mut tables = Vec::with_capacity(query_inverses.len() + 2 * table_inverses.len());
    for (part, committed) in query_inverses.iter().enumerate() {
        tables.push(HiddenRelationTable {
            values: inverse_part(all_inverses, part, logical_len),
            committed,
        });
    }
    for part in 0..table_inverses.len() {
        tables.push(HiddenRelationTable {
            values: &multiplicities[part],
            committed: &committed_multiplicities[part],
        });
        tables.push(HiddenRelationTable {
            values: inverse_part(all_inverses, query_inverses.len() + part, logical_len),
            committed: &table_inverses[part],
        });
    }
    tables
}

fn prover_batched_key_relation_inputs<'source, 'output>(
    parts: &'output [Vec<MixedLogUpColumn<'source>>],
    key_values: &'output [Vec<ArkFr>],
    committed_keys: &'output [CommittedDoryFieldVector],
    compression_challenge: ArkFr,
    batch_challenge: ArkFr,
) -> (
    Vec<HiddenRelationTable<'output>>,
    Vec<PublicRelationTable<'output>>,
    RelationExpression,
)
where
    'source: 'output,
{
    let total_hidden = parts.len()
        + parts
            .iter()
            .flatten()
            .filter(|column| matches!(column, MixedLogUpColumn::Hidden(_)))
            .count();
    let compression_coefficients = compression_coefficients(parts[0].len(), compression_challenge);
    let mut hidden = Vec::with_capacity(total_hidden);
    let mut public = Vec::new();
    let mut expression = RelationExpression::constant(ArkFr::zero());
    let mut batch_coefficient = ArkFr::one();
    for (part, columns) in parts.iter().enumerate() {
        let mut compressed = RelationExpression::constant(ArkFr::zero());
        for (column, compression_coefficient) in columns.iter().zip(&compression_coefficients) {
            let table_index = match column {
                MixedLogUpColumn::Hidden(column) => {
                    let index = hidden.len();
                    hidden.push(HiddenRelationTable {
                        values: column.values,
                        committed: column.committed,
                    });
                    index
                }
                MixedLogUpColumn::Public(column) => {
                    let index = total_hidden + public.len();
                    public.push(*column);
                    index
                }
            };
            compressed = compressed.add(
                RelationExpression::constant(*compression_coefficient)
                    .mul(RelationExpression::table(table_index)),
            );
        }
        let key_index = hidden.len();
        hidden.push(HiddenRelationTable {
            values: &key_values[part],
            committed: &committed_keys[part],
        });
        expression = expression.add(
            RelationExpression::constant(batch_coefficient)
                .mul(RelationExpression::table(key_index).sub(compressed)),
        );
        batch_coefficient *= batch_challenge;
    }
    (hidden, public, expression)
}

fn verifier_batched_key_relation_inputs<'a>(
    parts: &[Vec<MixedLogUpColumnStatement<'a>>],
    key_statements: &[HiddenRelationTableStatement<'a>],
    compression_challenge: ArkFr,
    batch_challenge: ArkFr,
) -> (
    Vec<HiddenRelationTableStatement<'a>>,
    Vec<PublicRelationTable<'a>>,
    RelationExpression,
) {
    let total_hidden = parts.len()
        + parts
            .iter()
            .flatten()
            .filter(|column| matches!(column, MixedLogUpColumnStatement::Hidden(_)))
            .count();
    let compression_coefficients = compression_coefficients(parts[0].len(), compression_challenge);
    let mut hidden = Vec::with_capacity(total_hidden);
    let mut public = Vec::new();
    let mut expression = RelationExpression::constant(ArkFr::zero());
    let mut batch_coefficient = ArkFr::one();
    for (part, columns) in parts.iter().enumerate() {
        let mut compressed = RelationExpression::constant(ArkFr::zero());
        for (column, compression_coefficient) in columns.iter().zip(&compression_coefficients) {
            let table_index = match column {
                MixedLogUpColumnStatement::Hidden(column) => {
                    let index = hidden.len();
                    hidden.push(*column);
                    index
                }
                MixedLogUpColumnStatement::Public(column) => {
                    let index = total_hidden + public.len();
                    public.push(*column);
                    index
                }
            };
            compressed = compressed.add(
                RelationExpression::constant(*compression_coefficient)
                    .mul(RelationExpression::table(table_index)),
            );
        }
        let key_index = hidden.len();
        hidden.push(key_statements[part]);
        expression = expression.add(
            RelationExpression::constant(batch_coefficient)
                .mul(RelationExpression::table(key_index).sub(compressed)),
        );
        batch_coefficient *= batch_challenge;
    }
    (hidden, public, expression)
}

#[allow(clippy::too_many_arguments)]
fn prover_batched_inverse_inputs<'a>(
    keys: &'a [Vec<ArkFr>],
    committed_keys: &'a [CommittedDoryFieldVector],
    all_inverses: &'a [ArkFr],
    inverse_offset: usize,
    logical_len: usize,
    committed_inverses: &'a [CommittedDoryFieldVector],
    beta: ArkFr,
    batch_challenge: ArkFr,
) -> (Vec<HiddenRelationTable<'a>>, RelationExpression) {
    let mut tables = Vec::with_capacity(keys.len() * 2);
    for part in 0..keys.len() {
        tables.push(HiddenRelationTable {
            values: &keys[part],
            committed: &committed_keys[part],
        });
        tables.push(HiddenRelationTable {
            values: inverse_part(all_inverses, inverse_offset + part, logical_len),
            committed: &committed_inverses[part],
        });
    }
    (
        tables,
        batched_inverse_expression(keys.len(), beta, batch_challenge),
    )
}
