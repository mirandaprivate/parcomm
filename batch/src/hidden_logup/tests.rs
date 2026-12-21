use super::*;
use ark_std::rand::{rngs::StdRng, SeedableRng};

use crate::{
    jolt_dory::setup_dory_parameters,
    section6_final_opening::{
        resolve_section6_hidden_relation_prover_claim,
        resolve_section6_hidden_relation_verifier_claim, Section6DoryGrid,
    },
};

fn field_column(values: &[u64]) -> Vec<ArkFr> {
    values.iter().copied().map(ArkFr::from).collect()
}

fn commit_columns(
    parameters: &DoryProverParameters,
    columns: &[Vec<ArkFr>],
) -> Vec<CommittedDoryFieldVector> {
    columns
        .iter()
        .map(|column| commit_field_vector_zk(parameters, column).unwrap())
        .collect()
}

fn prover_columns<'a>(
    values: &'a [Vec<ArkFr>],
    commitments: &'a [CommittedDoryFieldVector],
) -> Vec<HiddenRelationTable<'a>> {
    values
        .iter()
        .zip(commitments)
        .map(|(values, committed)| HiddenRelationTable { values, committed })
        .collect()
}

fn verifier_columns(
    commitments: &[CommittedDoryFieldVector],
) -> Vec<HiddenRelationTableStatement<'_>> {
    commitments
        .iter()
        .map(HiddenRelationTableStatement::from)
        .collect()
}

fn prove_parts_with_temporary_public_tag<'a>(
    parameters: &DoryProverParameters,
    query: HiddenRelationTable<'a>,
    table: HiddenRelationTable<'a>,
    rng: &mut impl RngCore,
) -> (
    HiddenLogUpPartsReductionProof,
    HiddenLogUpProverOpeningState<'a>,
) {
    let tag = vec![ArkFr::from(9_u64); query.values.len()];
    let query_parts = vec![vec![
        MixedLogUpColumn::Public(PublicRelationTable::Dense(&tag)),
        MixedLogUpColumn::Hidden(query),
    ]];
    let table_parts = vec![vec![
        MixedLogUpColumn::Public(PublicRelationTable::Dense(&tag)),
        MixedLogUpColumn::Hidden(table),
    ]];
    let (proof, pending) = prove_hidden_logup_parts_deferred(
        b"temporary-public-tag",
        parameters,
        &query_parts,
        &table_parts,
        rng,
    )
    .unwrap();
    let pending = pending
        .rebind_parts_hidden_tables(vec![vec![query]], vec![vec![table]])
        .unwrap();
    (proof, pending)
}

fn verify_parts_with_temporary_public_tag<'a>(
    parameters: &DoryVerifierParameters,
    proof: &'a HiddenLogUpPartsReductionProof,
    query: HiddenRelationTableStatement<'a>,
    table: HiddenRelationTableStatement<'a>,
) -> HiddenLogUpVerifierOpeningState<'a> {
    let tag = vec![ArkFr::from(9_u64); query.logical_len];
    let query_parts = vec![vec![
        MixedLogUpColumnStatement::Public(PublicRelationTable::Dense(&tag)),
        MixedLogUpColumnStatement::Hidden(query),
    ]];
    let table_parts = vec![vec![
        MixedLogUpColumnStatement::Public(PublicRelationTable::Dense(&tag)),
        MixedLogUpColumnStatement::Hidden(table),
    ]];
    verify_hidden_logup_parts_deferred(
        b"temporary-public-tag",
        parameters,
        &query_parts,
        &table_parts,
        proof,
    )
    .unwrap()
    .rebind_parts_hidden_tables(proof, vec![vec![query]], vec![vec![table]])
    .unwrap()
}

#[test]
fn valid_tuple_lookup_verifies_and_auxiliary_tamper_fails() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let table = vec![
        field_column(&[0, 0, 1, 1, 2, 2, 3, 3]),
        field_column(&[10, 11, 20, 21, 30, 31, 40, 41]),
    ];
    let permutation = [3, 0, 7, 2, 5, 1, 6, 4];
    let query = table
        .iter()
        .map(|column| permutation.iter().map(|&index| column[index]).collect())
        .collect::<Vec<Vec<ArkFr>>>();
    let query_commitments = commit_columns(&prover_parameters, &query);
    let table_commitments = commit_columns(&prover_parameters, &table);
    let query_prover = prover_columns(&query, &query_commitments);
    let table_prover = prover_columns(&table, &table_commitments);
    let mut rng = StdRng::seed_from_u64(11);
    let proof = prove_hidden_logup(
        b"valid-tuple-lookup",
        &prover_parameters,
        &query_prover,
        &table_prover,
        &mut rng,
    )
    .unwrap();
    let query_verifier = verifier_columns(&query_commitments);
    let table_verifier = verifier_columns(&table_commitments);
    verify_hidden_logup(
        b"valid-tuple-lookup",
        &verifier_parameters,
        &query_verifier,
        &table_verifier,
        &proof,
    )
    .unwrap();
    assert_eq!(
        proof
            .identity_reduction
            .relation
            .evaluation_commitments
            .len(),
        8
    );
    assert_eq!(proof.sum_reduction.relation.evaluation_commitments.len(), 3);
    assert_eq!(proof.relation_opening.groups.len(), 2);
    assert!(proof
        .relation_opening
        .groups
        .iter()
        .all(|group| group.opening.vector_dory_batch.is_some()));

    let mut swapped_openings = proof.clone();
    swapped_openings.relation_opening.groups.swap(0, 1);
    assert!(verify_hidden_logup(
        b"valid-tuple-lookup",
        &verifier_parameters,
        &query_verifier,
        &table_verifier,
        &swapped_openings,
    )
    .is_err());

    let wrong_values = vec![ArkFr::from(99_u64); 8];
    let wrong_commitment = commit_field_vector_zk(&prover_parameters, &wrong_values).unwrap();
    let mut tampered = proof.clone();
    tampered.auxiliary_commitments.query_inverses = wrong_commitment.commitment;
    assert!(verify_hidden_logup(
        b"valid-tuple-lookup",
        &verifier_parameters,
        &query_verifier,
        &table_verifier,
        &tampered,
    )
    .is_err());
}

#[test]
fn duplicate_table_keys_use_one_aggregate_multiplicity() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let table = vec![
        field_column(&[0, 0, 1, 1, 2, 2, 3, 3]),
        field_column(&[7, 7, 9, 10, 11, 12, 13, 14]),
    ];
    let query = vec![
        field_column(&[0, 0, 0, 1, 1, 2, 3, 3]),
        field_column(&[7, 7, 7, 9, 10, 11, 13, 14]),
    ];
    let query_commitments = commit_columns(&prover_parameters, &query);
    let table_commitments = commit_columns(&prover_parameters, &table);
    let query_verifier = verifier_columns(&query_commitments);
    let table_verifier = verifier_columns(&table_commitments);
    let (_, compression_challenge) = source_transcript_and_challenge(
        b"duplicate-multiplicity",
        &query_verifier,
        &table_verifier,
        8,
    )
    .unwrap();
    let query_slices = query.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let table_slices = table.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let query_keys = compress_tuple_columns(&query_slices, compression_challenge, 8);
    let table_keys = compress_tuple_columns(&table_slices, compression_challenge, 8);
    let multiplicities = compute_multiplicities(&query_keys, &table_keys).unwrap();
    assert_eq!(multiplicities[0], ArkFr::from(3_u64));
    assert_eq!(multiplicities[1], ArkFr::zero());

    let query_prover = prover_columns(&query, &query_commitments);
    let table_prover = prover_columns(&table, &table_commitments);
    let mut rng = StdRng::seed_from_u64(23);
    let proof = prove_hidden_logup(
        b"duplicate-multiplicity",
        &prover_parameters,
        &query_prover,
        &table_prover,
        &mut rng,
    )
    .unwrap();
    verify_hidden_logup(
        b"duplicate-multiplicity",
        &verifier_parameters,
        &query_verifier,
        &table_verifier,
        &proof,
    )
    .unwrap();
}

#[test]
fn row_tag_tuple_column_prevents_cross_row_lookup() {
    let (prover_parameters, _) = setup_dory_parameters(8);
    let table = vec![
        field_column(&[0, 1, 0, 1, 2, 2, 3, 3]),
        field_column(&[10, 20, 30, 40, 50, 60, 70, 80]),
    ];
    let query = vec![
        field_column(&[0, 1, 0, 1, 2, 2, 3, 3]),
        field_column(&[20, 20, 30, 40, 50, 60, 70, 80]),
    ];

    // Without a row-tag column, the value 20 is a valid table lookup.
    let value_only_query = [&query[1][..]];
    let value_only_table = [&table[1][..]];
    let value_query_keys = compress_tuple_columns(&value_only_query, ArkFr::from(17_u64), 8);
    let value_table_keys = compress_tuple_columns(&value_only_table, ArkFr::from(17_u64), 8);
    assert!(compute_multiplicities(&value_query_keys, &value_table_keys).is_ok());

    // With the row identifier as tuple column zero, (row 0, value 20) is absent.
    let query_commitments = commit_columns(&prover_parameters, &query);
    let table_commitments = commit_columns(&prover_parameters, &table);
    let query_prover = prover_columns(&query, &query_commitments);
    let table_prover = prover_columns(&table, &table_commitments);
    let mut rng = StdRng::seed_from_u64(31);
    assert!(matches!(
        prove_hidden_logup(
            b"row-tag-attack",
            &prover_parameters,
            &query_prover,
            &table_prover,
            &mut rng,
        ),
        Err(HiddenLogUpError::MissingQueryTuple { query_index: 0 })
    ));
}

#[test]
fn hidden_exponent_queries_lookup_public_table() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let public_exponents = field_column(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let public_powers = field_column(&[1, 2, 4, 8, 16, 32, 64, 128]);
    let permutation = [6, 1, 7, 0, 4, 2, 5, 3];
    let query_exponents = permutation
        .iter()
        .map(|&index| public_exponents[index])
        .collect::<Vec<_>>();
    let query_powers = permutation
        .iter()
        .map(|&index| public_powers[index])
        .collect::<Vec<_>>();
    let query_values = vec![query_exponents, query_powers];
    let query_commitments = commit_columns(&prover_parameters, &query_values);
    let query = vec![
        MixedLogUpColumn::Hidden(HiddenRelationTable {
            values: &query_values[0],
            committed: &query_commitments[0],
        }),
        MixedLogUpColumn::Hidden(HiddenRelationTable {
            values: &query_values[1],
            committed: &query_commitments[1],
        }),
    ];
    let table = vec![
        MixedLogUpColumn::Public(PublicRelationTable::Dense(&public_exponents)),
        MixedLogUpColumn::Public(PublicRelationTable::Dense(&public_powers)),
    ];
    let mut rng = StdRng::seed_from_u64(41);
    let proof = prove_mixed_hidden_logup(
        b"public-exponent-table",
        &prover_parameters,
        &query,
        &table,
        &mut rng,
    )
    .unwrap();

    let query_statement = vec![
        MixedLogUpColumnStatement::Hidden(HiddenRelationTableStatement::from(
            &query_commitments[0],
        )),
        MixedLogUpColumnStatement::Hidden(HiddenRelationTableStatement::from(
            &query_commitments[1],
        )),
    ];
    let table_statement = vec![
        MixedLogUpColumnStatement::Public(PublicRelationTable::Dense(&public_exponents)),
        MixedLogUpColumnStatement::Public(PublicRelationTable::Dense(&public_powers)),
    ];
    verify_mixed_hidden_logup(
        b"public-exponent-table",
        &verifier_parameters,
        &query_statement,
        &table_statement,
        &proof,
    )
    .unwrap();
}

#[test]
fn tampered_public_table_is_rejected() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let public_exponents = field_column(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let public_powers = field_column(&[1, 2, 4, 8, 16, 32, 64, 128]);
    let query_values = vec![public_exponents.clone(), public_powers.clone()];
    let query_commitments = commit_columns(&prover_parameters, &query_values);
    let query = vec![
        MixedLogUpColumn::Hidden(HiddenRelationTable {
            values: &query_values[0],
            committed: &query_commitments[0],
        }),
        MixedLogUpColumn::Hidden(HiddenRelationTable {
            values: &query_values[1],
            committed: &query_commitments[1],
        }),
    ];
    let table = vec![
        MixedLogUpColumn::Public(PublicRelationTable::Dense(&public_exponents)),
        MixedLogUpColumn::Public(PublicRelationTable::Dense(&public_powers)),
    ];
    let mut rng = StdRng::seed_from_u64(43);
    let proof = prove_mixed_hidden_logup(
        b"tampered-public-table",
        &prover_parameters,
        &query,
        &table,
        &mut rng,
    )
    .unwrap();

    let query_statement = vec![
        MixedLogUpColumnStatement::Hidden(HiddenRelationTableStatement::from(
            &query_commitments[0],
        )),
        MixedLogUpColumnStatement::Hidden(HiddenRelationTableStatement::from(
            &query_commitments[1],
        )),
    ];
    let mut tampered_powers = public_powers.clone();
    tampered_powers[3] += ArkFr::one();
    let tampered_table = vec![
        MixedLogUpColumnStatement::Public(PublicRelationTable::Dense(&public_exponents)),
        MixedLogUpColumnStatement::Public(PublicRelationTable::Dense(&tampered_powers)),
    ];
    assert!(verify_mixed_hidden_logup(
        b"tampered-public-table",
        &verifier_parameters,
        &query_statement,
        &tampered_table,
        &proof,
    )
    .is_err());
}

#[test]
fn mixed_public_row_tag_prevents_cross_row_lookup() {
    let (prover_parameters, _) = setup_dory_parameters(8);
    let table_rows = field_column(&[0, 1, 0, 1, 2, 2, 3, 3]);
    let table_values = field_column(&[10, 20, 30, 40, 50, 60, 70, 80]);
    let query_rows = table_rows.clone();
    let query_values = field_column(&[20, 20, 30, 40, 50, 60, 70, 80]);

    let value_query_keys = compress_tuple_columns(&[&query_values], ArkFr::from(17_u64), 8);
    let value_table_keys = compress_tuple_columns(&[&table_values], ArkFr::from(17_u64), 8);
    assert!(compute_multiplicities(&value_query_keys, &value_table_keys).is_ok());

    let committed_query_values = commit_field_vector_zk(&prover_parameters, &query_values).unwrap();
    let query = vec![
        MixedLogUpColumn::Public(PublicRelationTable::Dense(&query_rows)),
        MixedLogUpColumn::Hidden(HiddenRelationTable {
            values: &query_values,
            committed: &committed_query_values,
        }),
    ];
    let table = vec![
        MixedLogUpColumn::Public(PublicRelationTable::Dense(&table_rows)),
        MixedLogUpColumn::Public(PublicRelationTable::Dense(&table_values)),
    ];
    let mut rng = StdRng::seed_from_u64(47);
    assert!(matches!(
        prove_mixed_hidden_logup(
            b"mixed-row-tag-attack",
            &prover_parameters,
            &query,
            &table,
            &mut rng,
        ),
        Err(HiddenLogUpError::MissingQueryTuple { query_index: 0 })
    ));
}

#[test]
fn multipart_lookup_aggregates_table_multiplicities_without_flattening_sources() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(4);
    let table_values = vec![
        vec![field_column(&[0, 0, 0, 0]), field_column(&[10, 11, 12, 13])],
        vec![field_column(&[1, 1, 1, 1]), field_column(&[20, 21, 22, 23])],
        vec![field_column(&[2, 2, 2, 2]), field_column(&[30, 31, 32, 33])],
    ];
    let query_values = vec![
        vec![field_column(&[0, 1, 2, 0]), field_column(&[10, 21, 32, 13])],
        vec![field_column(&[2, 1, 0, 2]), field_column(&[30, 23, 11, 31])],
    ];
    let query_commitments = query_values
        .iter()
        .map(|part| commit_columns(&prover_parameters, part))
        .collect::<Vec<_>>();
    let query_parts = (0..query_values.len())
        .map(|part| {
            (0..query_values[part].len())
                .map(|column| {
                    MixedLogUpColumn::Hidden(HiddenRelationTable {
                        values: &query_values[part][column],
                        committed: &query_commitments[part][column],
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let table_parts = table_values
        .iter()
        .map(|part| {
            part.iter()
                .map(|values| MixedLogUpColumn::Public(PublicRelationTable::Dense(values)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut rng = StdRng::seed_from_u64(53);
    let proof = prove_hidden_logup_parts(
        b"multipart-lookup",
        &prover_parameters,
        &query_parts,
        &table_parts,
        &mut rng,
    )
    .unwrap();

    let query_statements = query_commitments
        .iter()
        .map(|part| {
            part.iter()
                .map(|committed| {
                    MixedLogUpColumnStatement::Hidden(HiddenRelationTableStatement::from(committed))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let table_statements = table_values
        .iter()
        .map(|part| {
            part.iter()
                .map(|values| MixedLogUpColumnStatement::Public(PublicRelationTable::Dense(values)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    verify_hidden_logup_parts(
        b"multipart-lookup",
        &verifier_parameters,
        &query_statements,
        &table_statements,
        &proof,
    )
    .unwrap();

    let (reduction, pending) = prove_hidden_logup_parts_deferred(
        b"multipart-deferred",
        &prover_parameters,
        &query_parts,
        &table_parts,
        &mut rng,
    )
    .unwrap();
    let HiddenLogUpPartsReductionProof {
        auxiliary_commitments: _,
        identity_reduction: _,
        sum_reduction: _,
    } = reduction.clone();
    let opening =
        prove_hidden_logup_openings_batch(&prover_parameters, &[&pending], &mut rng).unwrap();
    let verifier_pending = verify_hidden_logup_parts_deferred(
        b"multipart-deferred",
        &verifier_parameters,
        &query_statements,
        &table_statements,
        &reduction,
    )
    .unwrap();
    verify_hidden_logup_openings_batch(&verifier_parameters, &[&verifier_pending], &opening)
        .unwrap();
}

#[test]
fn multipart_deferred_auxiliaries_use_one_shared_section6_grid() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(5);
    let grid = Section6DoryGrid::new(5).unwrap();
    let query_values = [field_column(&[1, 2, 3, 4])];
    let table_values = [field_column(&[4, 3, 2, 1]), field_column(&[5, 6, 7, 8])];
    let query_parts = query_values
        .iter()
        .map(|values| vec![MixedLogUpColumn::Public(PublicRelationTable::Dense(values))])
        .collect::<Vec<_>>();
    let table_parts = table_values
        .iter()
        .map(|values| vec![MixedLogUpColumn::Public(PublicRelationTable::Dense(values))])
        .collect::<Vec<_>>();
    let mut rng = StdRng::seed_from_u64(57);
    let (reduction, pending) = prove_hidden_logup_parts_deferred_on_grid(
        b"multipart-shared-grid",
        &prover_parameters,
        &grid,
        &query_parts,
        &table_parts,
        &mut rng,
    )
    .unwrap();

    let HiddenLogUpProverTables::Parts(tables) = &pending.tables else {
        panic!("multipart reduction returned single-part state");
    };
    for committed in tables
        .committed_query_keys
        .iter()
        .chain(&tables.committed_table_keys)
        .chain(&tables.committed_multiplicities)
        .chain(&tables.committed_query_inverses)
        .chain(&tables.committed_table_inverses)
    {
        assert_eq!(committed.grid_num_vars, Some(grid.num_vars()));
    }

    let query_statements = query_values
        .iter()
        .map(|values| {
            vec![MixedLogUpColumnStatement::Public(
                PublicRelationTable::Dense(values),
            )]
        })
        .collect::<Vec<_>>();
    let table_statements = table_values
        .iter()
        .map(|values| {
            vec![MixedLogUpColumnStatement::Public(
                PublicRelationTable::Dense(values),
            )]
        })
        .collect::<Vec<_>>();
    let verifier_pending = verify_hidden_logup_parts_deferred_on_grid(
        b"multipart-shared-grid",
        &verifier_parameters,
        &grid,
        &query_statements,
        &table_statements,
        &reduction,
    )
    .unwrap();
    let prover_openings = pending.relation_openings().unwrap();
    let verifier_openings = verifier_pending.relation_openings().unwrap();
    for (prover_opening, verifier_opening) in prover_openings.iter().zip(&verifier_openings) {
        for table in prover_opening.hidden_tables() {
            resolve_section6_hidden_relation_prover_claim(
                *table,
                prover_opening.row_point(),
                &grid,
            )
            .unwrap();
        }
        for (table, evaluation_commitment) in verifier_opening
            .hidden_tables()
            .iter()
            .zip(verifier_opening.evaluation_commitments())
        {
            resolve_section6_hidden_relation_verifier_claim(
                *table,
                verifier_opening.row_point(),
                *evaluation_commitment,
                &grid,
            )
            .unwrap();
        }
    }
}

#[test]
fn two_deferred_logups_share_one_phase_opening_and_bind_order() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let first_values = vec![field_column(&[0, 1, 2, 3, 4, 5, 6, 7])];
    let second_values = vec![field_column(&[7, 6, 5, 4, 3, 2, 1, 0])];
    let first_commitments = commit_columns(&prover_parameters, &first_values);
    let second_commitments = commit_columns(&prover_parameters, &second_values);
    let first_prover = prover_columns(&first_values, &first_commitments);
    let second_prover = prover_columns(&second_values, &second_commitments);

    let mut rng = StdRng::seed_from_u64(59);
    let (first_reduction, first_pending) = prove_hidden_logup_deferred(
        b"deferred-first",
        &prover_parameters,
        &first_prover,
        &first_prover,
        &mut rng,
    )
    .unwrap();
    let (second_reduction, second_pending) = prove_hidden_logup_deferred(
        b"deferred-second",
        &prover_parameters,
        &second_prover,
        &second_prover,
        &mut rng,
    )
    .unwrap();

    let HiddenLogUpReductionProof {
        auxiliary_commitments: _,
        identity_reduction: _,
        sum_reduction: _,
    } = first_reduction.clone();
    let opening = prove_hidden_logup_openings_batch(
        &prover_parameters,
        &[&first_pending, &second_pending],
        &mut rng,
    )
    .unwrap();

    let first_verifier = verifier_columns(&first_commitments);
    let second_verifier = verifier_columns(&second_commitments);
    let first_claims = verify_hidden_logup_deferred(
        b"deferred-first",
        &verifier_parameters,
        &first_verifier,
        &first_verifier,
        &first_reduction,
    )
    .unwrap();
    let second_claims = verify_hidden_logup_deferred(
        b"deferred-second",
        &verifier_parameters,
        &second_verifier,
        &second_verifier,
        &second_reduction,
    )
    .unwrap();
    verify_hidden_logup_openings_batch(
        &verifier_parameters,
        &[&first_claims, &second_claims],
        &opening,
    )
    .unwrap();

    assert!(verify_hidden_logup_openings_batch(
        &verifier_parameters,
        &[&second_claims, &first_claims],
        &opening,
    )
    .is_err());

    let mut tampered = opening.clone();
    tampered.groups.swap(0, 1);
    assert!(verify_hidden_logup_openings_batch(
        &verifier_parameters,
        &[&first_claims, &second_claims],
        &tampered,
    )
    .is_err());
}

#[test]
fn deferred_parts_discard_temporary_public_columns_before_returning() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(4);
    let table_values = field_column(&[10, 11, 12, 13]);
    let query_values = field_column(&[13, 10, 12, 11]);
    let committed_table = commit_field_vector_zk(&prover_parameters, &table_values).unwrap();
    let committed_query = commit_field_vector_zk(&prover_parameters, &query_values).unwrap();
    let query = HiddenRelationTable {
        values: &query_values,
        committed: &committed_query,
    };
    let table = HiddenRelationTable {
        values: &table_values,
        committed: &committed_table,
    };
    let mut rng = StdRng::seed_from_u64(61);
    let (proof, pending) =
        prove_parts_with_temporary_public_tag(&prover_parameters, query, table, &mut rng);
    let opening =
        prove_hidden_logup_openings_batch(&prover_parameters, &[&pending], &mut rng).unwrap();

    let verifier_pending = verify_parts_with_temporary_public_tag(
        &verifier_parameters,
        &proof,
        HiddenRelationTableStatement::from(&committed_query),
        HiddenRelationTableStatement::from(&committed_table),
    );
    verify_hidden_logup_openings_batch(&verifier_parameters, &[&verifier_pending], &opening)
        .unwrap();
}
