use super::openings::{matrix_column_evaluations, ProverMatrixEntry};
use super::*;
use crate::jolt_dory::{
    commit_field_matrix_columns_zk, commit_field_vector_zk, setup_dory_parameters,
};
use ark_ff::{One, Zero};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn relation_round_polynomial_matches_the_worked_row_reduction() {
    let tables = vec![
        [2_u64, 3, 5, 7]
            .into_iter()
            .map(Fr::from_u64)
            .collect::<Vec<_>>(),
        [11_u64, 13, 17, 19]
            .into_iter()
            .map(Fr::from_u64)
            .collect::<Vec<_>>(),
        [1_u64, 2, 3, 4]
            .into_iter()
            .map(Fr::from_u64)
            .collect::<Vec<_>>(),
    ];
    let eq = [5_u64, 7, 11, 13]
        .into_iter()
        .map(Fr::from_u64)
        .collect::<Vec<_>>();
    let expression = RelationExpression::table(0)
        .mul(RelationExpression::table(1))
        .sub(RelationExpression::table(2));

    let round = relation_round_polynomial(&tables, &eq, &expression, 3).unwrap();

    for (point, expected) in [364_u64, 2_579, 8_154, 18_601].into_iter().enumerate() {
        assert_eq!(
            round.evaluate(Fr::from_u64(point as u64)),
            Fr::from_u64(expected)
        );
    }
}

#[test]
fn bind_all_matches_independent_multilinear_folds() {
    let mut tables = vec![
        [2_u64, 3, 5, 7]
            .into_iter()
            .map(Fr::from_u64)
            .collect::<Vec<_>>(),
        [11_u64, 13, 17, 19]
            .into_iter()
            .map(Fr::from_u64)
            .collect::<Vec<_>>(),
    ];

    bind_all(&mut tables, Fr::from_u64(11)).unwrap();

    assert_eq!(
        tables,
        vec![
            vec![Fr::from_u64(35), Fr::from_u64(47)],
            vec![Fr::from_u64(77), Fr::from_u64(79)],
        ]
    );
}

#[test]
fn matrix_column_reduction_reuses_terminal_values_and_skips_zero_padding() {
    let (prover_parameters, _) = setup_dory_parameters(4);
    let columns = (0..3)
        .map(|column| {
            (0..4)
                .map(|row| ArkFr::from((10 * column + row + 1) as u64))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let committed = commit_field_matrix_columns_zk(&prover_parameters, &columns, 4).unwrap();
    let entry = ProverMatrixEntry {
        matrix: committed[0].matrix.as_ref().unwrap(),
        table_indices: vec![(0, 0), (1, 1), (2, 2)],
    };
    let terminal = [Fr::from_u64(17), Fr::from_u64(19), Fr::from_u64(23)];
    let evaluations = AtomicUsize::new(0);

    let columns = matrix_column_evaluations(&entry, 4, &terminal, |_| {
        evaluations.fetch_add(1, Ordering::Relaxed);
        Ok(Fr::from_u64(29))
    })
    .unwrap();

    assert_eq!(evaluations.load(Ordering::Relaxed), 0);
    assert_eq!(
        columns,
        vec![terminal[0], terminal[1], terminal[2], Fr::zero()]
    );
}

#[test]
fn matrix_column_reduction_only_evaluates_unreferenced_logical_columns() {
    let (prover_parameters, _) = setup_dory_parameters(4);
    let columns = (0..3)
        .map(|column| {
            (0..4)
                .map(|row| ArkFr::from((10 * column + row + 1) as u64))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let committed = commit_field_matrix_columns_zk(&prover_parameters, &columns, 4).unwrap();
    let entry = ProverMatrixEntry {
        matrix: committed[0].matrix.as_ref().unwrap(),
        table_indices: vec![(0, 0)],
    };
    let evaluations = AtomicUsize::new(0);

    let columns = matrix_column_evaluations(&entry, 4, &[Fr::from_u64(17)], |_| {
        evaluations.fetch_add(1, Ordering::Relaxed);
        Ok(Fr::from_u64(29))
    })
    .unwrap();

    assert_eq!(evaluations.load(Ordering::Relaxed), 2);
    assert_eq!(
        columns,
        vec![
            Fr::from_u64(17),
            Fr::from_u64(29),
            Fr::from_u64(29),
            Fr::zero(),
        ]
    );
}

#[test]
fn matrix_columns_reduce_by_ip_to_one_whole_matrix_dory_opening() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let left = (0..16)
        .map(|index| ArkFr::from(index as u64 + 2))
        .collect::<Vec<_>>();
    let right = (0..16)
        .map(|index| ArkFr::from(index as u64 + 5))
        .collect::<Vec<_>>();
    let product = left
        .iter()
        .zip(&right)
        .map(|(left, right)| *left * right)
        .collect::<Vec<_>>();
    let columns = vec![left, right, product];
    let committed = commit_field_matrix_columns_zk(&prover_parameters, &columns, 4).unwrap();
    assert!(committed
        .iter()
        .all(|column| column.commitment == committed[0].commitment));

    let tables = columns
        .iter()
        .zip(&committed)
        .map(|(values, committed)| HiddenRelationTable { values, committed })
        .collect::<Vec<_>>();
    let expression = RelationExpression::table(0)
        .mul(RelationExpression::table(1))
        .sub(RelationExpression::table(2));
    let mut rng = StdRng::seed_from_u64(91);
    let proof = prove_hidden_relation(
        b"whole-matrix-product",
        &prover_parameters,
        &tables,
        &expression,
        &mut rng,
    )
    .unwrap();
    assert!(proof.vector_dory_batch.is_none());
    assert_eq!(proof.matrix_dory_batches.len(), 1);

    let statements = committed
        .iter()
        .map(HiddenRelationTableStatement::from)
        .collect::<Vec<_>>();
    verify_hidden_relation(
        b"whole-matrix-product",
        &verifier_parameters,
        &statements,
        &expression,
        &proof,
    )
    .unwrap();
}

#[test]
fn hidden_product_relation_verifies_and_rejects_wrong_commitment() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let left = (0..16)
        .map(|index| ArkFr::from(index as u64 + 2))
        .collect::<Vec<_>>();
    let right = (0..16)
        .map(|index| ArkFr::from(index as u64 + 7))
        .collect::<Vec<_>>();
    let product = left
        .iter()
        .zip(&right)
        .map(|(left, right)| *left * right)
        .collect::<Vec<_>>();
    let committed_left = commit_field_vector_zk(&prover_parameters, &left).unwrap();
    let committed_right = commit_field_vector_zk(&prover_parameters, &right).unwrap();
    let committed_product = commit_field_vector_zk(&prover_parameters, &product).unwrap();
    let expression = RelationExpression::table(0)
        .mul(RelationExpression::table(1))
        .sub(RelationExpression::table(2));
    let tables = [
        HiddenRelationTable {
            values: &left,
            committed: &committed_left,
        },
        HiddenRelationTable {
            values: &right,
            committed: &committed_right,
        },
        HiddenRelationTable {
            values: &product,
            committed: &committed_product,
        },
    ];
    let mut rng = StdRng::seed_from_u64(7);
    let proof = prove_hidden_relation(
        b"test-product",
        &prover_parameters,
        &tables,
        &expression,
        &mut rng,
    )
    .unwrap();
    let statements = [
        HiddenRelationTableStatement::from(&committed_left),
        HiddenRelationTableStatement::from(&committed_right),
        HiddenRelationTableStatement::from(&committed_product),
    ];
    verify_hidden_relation(
        b"test-product",
        &verifier_parameters,
        &statements,
        &expression,
        &proof,
    )
    .unwrap();

    let wrong = vec![ArkFr::one(); 16];
    let wrong_commitment = commit_field_vector_zk(&prover_parameters, &wrong).unwrap();
    let wrong_statements = [
        HiddenRelationTableStatement::from(&committed_left),
        HiddenRelationTableStatement::from(&committed_right),
        HiddenRelationTableStatement::from(&wrong_commitment),
    ];
    assert!(verify_hidden_relation(
        b"test-product",
        &verifier_parameters,
        &wrong_statements,
        &expression,
        &proof,
    )
    .is_err());
}

#[test]
fn deferred_relation_verification_records_claims_before_dory_opening() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let left = (0..16)
        .map(|index| ArkFr::from(index as u64 + 3))
        .collect::<Vec<_>>();
    let right = left.clone();
    let committed_left = commit_field_vector_zk(&prover_parameters, &left).unwrap();
    let committed_right = commit_field_vector_zk(&prover_parameters, &right).unwrap();
    let tables = [
        HiddenRelationTable {
            values: &left,
            committed: &committed_left,
        },
        HiddenRelationTable {
            values: &right,
            committed: &committed_right,
        },
    ];
    let statements = [
        HiddenRelationTableStatement::from(&committed_left),
        HiddenRelationTableStatement::from(&committed_right),
    ];
    let expression = RelationExpression::table(0).sub(RelationExpression::table(1));
    let mut rng = StdRng::seed_from_u64(7331);

    let (reduction, prover_opening) = prove_hidden_relation_deferred(
        b"deferred-relation",
        &prover_parameters,
        &tables,
        &expression,
        &mut rng,
    )
    .unwrap();
    assert_eq!(prover_opening.hidden_tables().len(), 2);
    assert_eq!(prover_opening.logical_len(), 16);
    assert_eq!(prover_opening.row_point().len(), 4);
    assert_eq!(prover_opening.evaluations().len(), 2);
    assert_eq!(prover_opening.evaluation_commitments().len(), 2);
    assert_eq!(prover_opening.evaluation_blinds().len(), 2);
    assert!(!prover_opening.outer_binding().is_empty());
    let prover_claims = prover_opening.into_claims();
    assert_eq!(prover_claims.logical_len(), 16);
    assert_eq!(prover_claims.row_point().len(), 4);
    assert_eq!(prover_claims.table_count(), 2);
    assert_eq!(prover_claims.evaluations().len(), 2);
    assert_eq!(prover_claims.evaluation_commitments().len(), 2);
    assert_eq!(prover_claims.evaluation_blinds().len(), 2);
    assert!(!prover_claims.outer_binding().is_empty());
    let prover_opening = prover_claims.bind_tables(tables.to_vec()).unwrap();

    let verifier_opening = verify_hidden_relation_deferred(
        b"deferred-relation",
        &verifier_parameters,
        &statements,
        &expression,
        &reduction,
    )
    .unwrap();
    assert_eq!(verifier_opening.hidden_tables().len(), 2);
    assert_eq!(verifier_opening.logical_len(), 16);
    assert_eq!(verifier_opening.row_point().len(), 4);
    assert_eq!(verifier_opening.evaluation_commitments().len(), 2);
    assert!(!verifier_opening.outer_binding().is_empty());
    let verifier_claims = verifier_opening.into_claims();
    assert_eq!(verifier_claims.logical_len(), 16);
    assert_eq!(verifier_claims.row_point().len(), 4);
    assert_eq!(verifier_claims.table_count(), 2);
    assert_eq!(verifier_claims.evaluation_commitments().len(), 2);
    assert!(!verifier_claims.outer_binding().is_empty());
    let verifier_opening = verifier_claims.bind_tables(statements.to_vec()).unwrap();
    let opening =
        prove_hidden_relation_opening(&prover_parameters, prover_opening, &mut rng).unwrap();
    verify_hidden_relation_opening(&verifier_parameters, verifier_opening, &opening).unwrap();

    let wrong = vec![ArkFr::one(); 16];
    let wrong_commitment = commit_field_vector_zk(&prover_parameters, &wrong).unwrap();
    let wrong_statements = [
        HiddenRelationTableStatement::from(&committed_left),
        HiddenRelationTableStatement::from(&wrong_commitment),
    ];
    assert!(verify_hidden_relation_deferred(
        b"deferred-relation",
        &verifier_parameters,
        &wrong_statements,
        &expression,
        &reduction,
    )
    .is_err());
}

fn deferred_equality_openings<'a>(
    prover_parameters: &DoryProverParameters,
    verifier_parameters: &DoryVerifierParameters,
    left: &'a [ArkFr],
    right: &'a [ArkFr],
    committed_left: &'a CommittedDoryFieldVector,
    committed_right: &'a CommittedDoryFieldVector,
    label: &[u8],
    rng: &mut impl RngCore,
) -> (
    HiddenRelationProverOpening<'a>,
    HiddenRelationVerifierOpening<'a>,
) {
    let tables = [
        HiddenRelationTable {
            values: left,
            committed: committed_left,
        },
        HiddenRelationTable {
            values: right,
            committed: committed_right,
        },
    ];
    let statements = [
        HiddenRelationTableStatement::from(committed_left),
        HiddenRelationTableStatement::from(committed_right),
    ];
    let expression = RelationExpression::table(0).sub(RelationExpression::table(1));
    let (reduction, prover_opening) =
        prove_hidden_relation_deferred(label, prover_parameters, &tables, &expression, rng)
            .unwrap();
    let verifier_opening = verify_hidden_relation_deferred(
        label,
        verifier_parameters,
        &statements,
        &expression,
        &reduction,
    )
    .unwrap();
    (prover_opening, verifier_opening)
}

#[test]
fn phase_batch_opening_groups_equal_points_and_roundtrips() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let values = (0..16)
        .map(|index| ArkFr::from(index as u64 + 13))
        .collect::<Vec<_>>();
    let committed_left = commit_field_vector_zk(&prover_parameters, &values).unwrap();
    let committed_right = commit_field_vector_zk(&prover_parameters, &values).unwrap();
    let mut rng = StdRng::seed_from_u64(8_101);
    let (first_prover, first_verifier) = deferred_equality_openings(
        &prover_parameters,
        &verifier_parameters,
        &values,
        &values,
        &committed_left,
        &committed_right,
        b"phase-batch-honest",
        &mut rng,
    );
    let mut second_prover = first_prover.clone();
    let mut second_verifier = first_verifier.clone();
    second_prover.outer_binding.extend_from_slice(b"second");
    second_verifier.outer_binding.extend_from_slice(b"second");

    let proof = prove_hidden_relation_openings_batch(
        &prover_parameters,
        &[first_prover, second_prover],
        &mut rng,
    )
    .unwrap();
    assert_eq!(proof.groups.len(), 1);
    assert_eq!(proof.groups[0].relation_indices, vec![0, 1]);
    assert!(proof.groups[0].opening.vector_dory_batch.is_some());
    let encoded = bincode::serialize(&proof).unwrap();
    let decoded: HiddenRelationOpeningBatchProof = bincode::deserialize(&encoded).unwrap();
    assert_eq!(decoded, proof);
    verify_hidden_relation_openings_batch(
        &verifier_parameters,
        &[first_verifier, second_verifier],
        &decoded,
    )
    .unwrap();
}

#[test]
fn phase_batch_opening_handles_repeated_columns_of_one_matrix_commitment() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let left = (0..16)
        .map(|index| ArkFr::from(index as u64 + 3))
        .collect::<Vec<_>>();
    let right = (0..16)
        .map(|index| ArkFr::from(index as u64 + 7))
        .collect::<Vec<_>>();
    let product = left
        .iter()
        .zip(&right)
        .map(|(left, right)| *left * right)
        .collect::<Vec<_>>();
    let columns = vec![left, right, product];
    let committed = commit_field_matrix_columns_zk(&prover_parameters, &columns, 4).unwrap();
    let tables = columns
        .iter()
        .zip(&committed)
        .map(|(values, committed)| HiddenRelationTable { values, committed })
        .collect::<Vec<_>>();
    let statements = committed
        .iter()
        .map(HiddenRelationTableStatement::from)
        .collect::<Vec<_>>();
    let expression = RelationExpression::table(0)
        .mul(RelationExpression::table(1))
        .sub(RelationExpression::table(2));
    let mut rng = StdRng::seed_from_u64(8_104);
    let (reduction, first_prover) = prove_hidden_relation_deferred(
        b"phase-batch-matrix",
        &prover_parameters,
        &tables,
        &expression,
        &mut rng,
    )
    .unwrap();
    let first_verifier = verify_hidden_relation_deferred(
        b"phase-batch-matrix",
        &verifier_parameters,
        &statements,
        &expression,
        &reduction,
    )
    .unwrap();
    let mut second_prover = first_prover.clone();
    let mut second_verifier = first_verifier.clone();
    second_prover
        .outer_binding
        .extend_from_slice(b"matrix-second");
    second_verifier
        .outer_binding
        .extend_from_slice(b"matrix-second");

    let proof = prove_hidden_relation_openings_batch(
        &prover_parameters,
        &[first_prover, second_prover],
        &mut rng,
    )
    .unwrap();
    assert_eq!(proof.groups.len(), 1);
    assert!(proof.groups[0].opening.vector_dory_batch.is_none());
    assert_eq!(proof.groups[0].opening.matrix_dory_batches.len(), 1);
    assert_eq!(
        proof.groups[0].opening.matrix_dory_batches[0]
            .column_evaluation_commitments
            .len(),
        2
    );
    verify_hidden_relation_openings_batch(
        &verifier_parameters,
        &[first_verifier, second_verifier],
        &proof,
    )
    .unwrap();
}

#[test]
fn phase_batch_opening_rejects_tampered_binding_and_dory_link() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let values = (0..16)
        .map(|index| ArkFr::from(index as u64 + 29))
        .collect::<Vec<_>>();
    let committed_left = commit_field_vector_zk(&prover_parameters, &values).unwrap();
    let committed_right = commit_field_vector_zk(&prover_parameters, &values).unwrap();
    let mut rng = StdRng::seed_from_u64(8_102);
    let (prover_opening, verifier_opening) = deferred_equality_openings(
        &prover_parameters,
        &verifier_parameters,
        &values,
        &values,
        &committed_left,
        &committed_right,
        b"phase-batch-tamper",
        &mut rng,
    );
    let proof =
        prove_hidden_relation_openings_batch(&prover_parameters, &[prover_opening], &mut rng)
            .unwrap();

    let mut wrong_binding = proof.clone();
    wrong_binding.groups[0].opening_binding[0] ^= 1;
    assert!(verify_hidden_relation_openings_batch(
        &verifier_parameters,
        &[verifier_opening.clone()],
        &wrong_binding,
    )
    .is_err());

    let mut wrong_link = proof;
    wrong_link.groups[0]
        .opening
        .vector_dory_batch
        .as_mut()
        .unwrap()
        .blind_delta += Fr::one();
    assert!(verify_hidden_relation_openings_batch(
        &verifier_parameters,
        &[verifier_opening],
        &wrong_link,
    )
    .is_err());
}

#[test]
fn phase_batch_opening_binds_constituent_order_and_empty_input() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let values = (0..16)
        .map(|index| ArkFr::from(index as u64 + 41))
        .collect::<Vec<_>>();
    let committed_left = commit_field_vector_zk(&prover_parameters, &values).unwrap();
    let committed_right = commit_field_vector_zk(&prover_parameters, &values).unwrap();
    let mut rng = StdRng::seed_from_u64(8_103);
    let (first_prover, first_verifier) = deferred_equality_openings(
        &prover_parameters,
        &verifier_parameters,
        &values,
        &values,
        &committed_left,
        &committed_right,
        b"phase-batch-order",
        &mut rng,
    );
    let mut second_prover = first_prover.clone();
    let mut second_verifier = first_verifier.clone();
    second_prover
        .outer_binding
        .extend_from_slice(b"ordered-second");
    second_verifier
        .outer_binding
        .extend_from_slice(b"ordered-second");
    let proof = prove_hidden_relation_openings_batch(
        &prover_parameters,
        &[first_prover, second_prover],
        &mut rng,
    )
    .unwrap();
    assert!(verify_hidden_relation_openings_batch(
        &verifier_parameters,
        &[second_verifier, first_verifier],
        &proof,
    )
    .is_err());

    let empty_prover = Vec::<HiddenRelationProverOpening<'static>>::new();
    let empty_verifier = Vec::<HiddenRelationVerifierOpening<'static>>::new();
    let empty_proof =
        prove_hidden_relation_openings_batch(&prover_parameters, &empty_prover, &mut rng).unwrap();
    assert_eq!(empty_proof, HiddenRelationOpeningBatchProof::default());
    verify_hidden_relation_openings_batch(&verifier_parameters, &empty_verifier, &empty_proof)
        .unwrap();
    let mut unexpected_group = empty_proof;
    unexpected_group.groups.push(proof.groups[0].clone());
    assert!(verify_hidden_relation_openings_batch(
        &verifier_parameters,
        &empty_verifier,
        &unexpected_group,
    )
    .is_err());
}

#[test]
fn invalid_relation_is_rejected_before_proof_generation() {
    let (prover_parameters, _) = setup_dory_parameters(8);
    let left = vec![ArkFr::one(); 8];
    let wrong = vec![ArkFr::zero(); 8];
    let committed_left = commit_field_vector_zk(&prover_parameters, &left).unwrap();
    let committed_wrong = commit_field_vector_zk(&prover_parameters, &wrong).unwrap();
    let expression = RelationExpression::table(0).sub(RelationExpression::table(1));
    let tables = [
        HiddenRelationTable {
            values: &left,
            committed: &committed_left,
        },
        HiddenRelationTable {
            values: &wrong,
            committed: &committed_wrong,
        },
    ];
    let mut rng = StdRng::seed_from_u64(9);
    assert!(matches!(
        prove_hidden_relation(
            b"test-invalid",
            &prover_parameters,
            &tables,
            &expression,
            &mut rng,
        ),
        Err(HiddenRelationError::NonZeroRelation)
    ));
}

#[test]
fn hidden_sum_relation_accepts_balanced_non_pointwise_values() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let left = vec![
        ArkFr::from(1_u64),
        ArkFr::from(2_u64),
        ArkFr::from(3_u64),
        ArkFr::from(4_u64),
        ArkFr::from(5_u64),
        ArkFr::from(6_u64),
        ArkFr::from(7_u64),
        ArkFr::from(8_u64),
    ];
    let right = vec![
        ArkFr::from(8_u64),
        ArkFr::from(7_u64),
        ArkFr::from(6_u64),
        ArkFr::from(5_u64),
        ArkFr::from(4_u64),
        ArkFr::from(3_u64),
        ArkFr::from(2_u64),
        ArkFr::from(1_u64),
    ];
    let committed_left = commit_field_vector_zk(&prover_parameters, &left).unwrap();
    let committed_right = commit_field_vector_zk(&prover_parameters, &right).unwrap();
    let expression = RelationExpression::table(0).sub(RelationExpression::table(1));
    let tables = [
        HiddenRelationTable {
            values: &left,
            committed: &committed_left,
        },
        HiddenRelationTable {
            values: &right,
            committed: &committed_right,
        },
    ];
    let mut rng = StdRng::seed_from_u64(17);
    let proof = prove_hidden_sum_relation(
        b"test-sum",
        &prover_parameters,
        &tables,
        &expression,
        &mut rng,
    )
    .unwrap();
    let statements = [
        HiddenRelationTableStatement::from(&committed_left),
        HiddenRelationTableStatement::from(&committed_right),
    ];
    verify_hidden_sum_relation(
        b"test-sum",
        &verifier_parameters,
        &statements,
        &expression,
        &proof,
    )
    .unwrap();
    assert!(verify_hidden_relation(
        b"test-sum",
        &verifier_parameters,
        &statements,
        &expression,
        &proof,
    )
    .is_err());
}

#[test]
fn deferred_claimed_sum_binds_hidden_input_without_terminal_dory_claim() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let values = (1..=8).map(ArkFr::from).collect::<Vec<_>>();
    let committed = commit_field_vector_zk(&prover_parameters, &values).unwrap();
    let table = HiddenRelationTable {
        values: &values,
        committed: &committed,
    };
    let statement = HiddenRelationTableStatement::from(&committed);
    let expression = RelationExpression::table(0);
    let mut rng = StdRng::seed_from_u64(0xC1A1_5EED);
    let claimed_sum =
        HiddenScalarWitness::commit(&prover_parameters, values.iter().copied().sum(), &mut rng);

    let (proof, prover_opening) = prove_hidden_claimed_sum_relation_deferred(
        b"claimed-sum",
        &prover_parameters,
        &[table],
        &expression,
        &claimed_sum,
        &mut rng,
    )
    .unwrap();
    assert_eq!(prover_opening.hidden_tables().len(), 1);
    assert_eq!(prover_opening.evaluation_commitments().len(), 1);
    let verifier_opening = verify_hidden_claimed_sum_relation_deferred(
        b"claimed-sum",
        &verifier_parameters,
        &[statement],
        &expression,
        &claimed_sum.commitment,
        &proof,
    )
    .unwrap();
    assert_eq!(verifier_opening.hidden_tables().len(), 1);
    assert_eq!(verifier_opening.evaluation_commitments().len(), 1);

    let opening =
        prove_hidden_relation_opening(&prover_parameters, prover_opening, &mut rng).unwrap();
    verify_hidden_relation_opening(&verifier_parameters, verifier_opening, &opening).unwrap();

    let wrong_sum = HiddenScalarWitness::commit(&prover_parameters, ArkFr::from(37_u64), &mut rng);
    assert!(verify_hidden_claimed_sum_relation_deferred(
        b"claimed-sum",
        &verifier_parameters,
        &[statement],
        &expression,
        &wrong_sum.commitment,
        &proof,
    )
    .is_err());
}

#[test]
fn native_domain_claimed_sums_balance_without_public_subtotals() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let positive = (1..=4).map(ArkFr::from).collect::<Vec<_>>();
    let negative = [1_u64, 2, 3, 4, 0, 0, 0, 0]
        .into_iter()
        .map(|value| -ArkFr::from(value))
        .collect::<Vec<_>>();
    let committed_positive = commit_field_vector_zk(&prover_parameters, &positive).unwrap();
    let committed_negative = commit_field_vector_zk(&prover_parameters, &negative).unwrap();
    let expression = RelationExpression::table(0);
    let mut rng = StdRng::seed_from_u64(0xD0A1_5EED);
    let positive_sum =
        HiddenScalarWitness::commit(&prover_parameters, positive.iter().copied().sum(), &mut rng);
    let negative_sum =
        HiddenScalarWitness::commit(&prover_parameters, negative.iter().copied().sum(), &mut rng);
    let (positive_proof, positive_opening) = prove_hidden_claimed_sum_relation_deferred(
        b"native-positive-sum",
        &prover_parameters,
        &[HiddenRelationTable {
            values: &positive,
            committed: &committed_positive,
        }],
        &expression,
        &positive_sum,
        &mut rng,
    )
    .unwrap();
    let (negative_proof, negative_opening) = prove_hidden_claimed_sum_relation_deferred(
        b"native-negative-sum",
        &prover_parameters,
        &[HiddenRelationTable {
            values: &negative,
            committed: &committed_negative,
        }],
        &expression,
        &negative_sum,
        &mut rng,
    )
    .unwrap();
    let positive_statement = HiddenRelationTableStatement::from(&committed_positive);
    let negative_statement = HiddenRelationTableStatement::from(&committed_negative);
    let positive_verifier = verify_hidden_claimed_sum_relation_deferred(
        b"native-positive-sum",
        &verifier_parameters,
        &[positive_statement],
        &expression,
        &positive_sum.commitment,
        &positive_proof,
    )
    .unwrap();
    let negative_verifier = verify_hidden_claimed_sum_relation_deferred(
        b"native-negative-sum",
        &verifier_parameters,
        &[negative_statement],
        &expression,
        &negative_sum.commitment,
        &negative_proof,
    )
    .unwrap();

    let balance = RelationExpression::table(0).add(RelationExpression::table(1));
    let balance_proof = prove_hidden_scalar_relation(
        b"native-domain-balance",
        &prover_parameters,
        &[positive_sum.clone(), negative_sum.clone()],
        &balance,
        &mut rng,
    )
    .unwrap();
    verify_hidden_scalar_relation(
        b"native-domain-balance",
        &verifier_parameters,
        &[positive_sum.commitment, negative_sum.commitment],
        &balance,
        &balance_proof,
    )
    .unwrap();

    let opening = prove_hidden_relation_openings_batch(
        &prover_parameters,
        &[positive_opening, negative_opening],
        &mut rng,
    )
    .unwrap();
    verify_hidden_relation_openings_batch(
        &verifier_parameters,
        &[positive_verifier, negative_verifier],
        &opening,
    )
    .unwrap();
}

#[test]
fn affine_scalar_relation_uses_one_zero_commitment_opening() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(4);
    let mut rng = StdRng::seed_from_u64(0xAFFF_1E00);
    let left = HiddenScalarWitness::commit(&prover_parameters, ArkFr::from(7_u64), &mut rng);
    let right = HiddenScalarWitness::commit(&prover_parameters, ArkFr::from(11_u64), &mut rng);
    let total = HiddenScalarWitness::commit(&prover_parameters, ArkFr::from(18_u64), &mut rng);
    let expression = RelationExpression::table(0)
        .add(RelationExpression::table(1))
        .sub(RelationExpression::table(2));
    let proof = prove_hidden_linear_relation(
        &prover_parameters,
        &[left.clone(), right.clone(), total.clone()],
        &expression,
    )
    .unwrap();
    let commitments = [left.commitment, right.commitment, total.commitment];
    verify_hidden_linear_relation(&verifier_parameters, &commitments, &expression, &proof).unwrap();

    let mut tampered = proof;
    tampered.blind_delta += Fr::one();
    assert!(verify_hidden_linear_relation(
        &verifier_parameters,
        &commitments,
        &expression,
        &tampered,
    )
    .is_err());

    let nonlinear = RelationExpression::table(0).mul(RelationExpression::table(1));
    assert_eq!(
        prove_hidden_linear_relation(&prover_parameters, &[left, right], &nonlinear),
        Err(HiddenRelationError::NonAffineRelation)
    );
}

#[test]
fn public_row_varying_operand_verifies_without_dory_opening_and_rejects_tampering() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let left = (0..16)
        .map(|index| ArkFr::from(index as u64 + 3))
        .collect::<Vec<_>>();
    let public_multiplier = (0..16)
        .map(|index| ArkFr::from((index * 5 + 2) as u64))
        .collect::<Vec<_>>();
    let product = left
        .iter()
        .zip(&public_multiplier)
        .map(|(left, multiplier)| *left * multiplier)
        .collect::<Vec<_>>();
    let committed_left = commit_field_vector_zk(&prover_parameters, &left).unwrap();
    let committed_product = commit_field_vector_zk(&prover_parameters, &product).unwrap();
    let expression = RelationExpression::table(0)
        .mul(RelationExpression::table(2))
        .sub(RelationExpression::table(1));
    let hidden_tables = [
        HiddenRelationTable {
            values: &left,
            committed: &committed_left,
        },
        HiddenRelationTable {
            values: &product,
            committed: &committed_product,
        },
    ];
    let public_tables = [PublicRelationTable::Dense(&public_multiplier)];
    let mut rng = StdRng::seed_from_u64(23);
    let proof = prove_hidden_relation_with_public(
        b"test-public-row-varying",
        &prover_parameters,
        &hidden_tables,
        &public_tables,
        &expression,
        &mut rng,
    )
    .unwrap();
    assert_eq!(proof.evaluation_commitments.len(), 2);

    let hidden_statements = [
        HiddenRelationTableStatement::from(&committed_left),
        HiddenRelationTableStatement::from(&committed_product),
    ];
    verify_hidden_relation_with_public(
        b"test-public-row-varying",
        &verifier_parameters,
        &hidden_statements,
        &public_tables,
        &expression,
        &proof,
    )
    .unwrap();

    let mut tampered_multiplier = public_multiplier;
    tampered_multiplier[7] += ArkFr::one();
    let tampered_public_tables = [PublicRelationTable::Dense(&tampered_multiplier)];
    assert!(verify_hidden_relation_with_public(
        b"test-public-row-varying",
        &verifier_parameters,
        &hidden_statements,
        &tampered_public_tables,
        &expression,
        &proof,
    )
    .is_err());
}

#[test]
fn public_sum_operand_accepts_equal_hypercube_sums() {
    let (prover_parameters, verifier_parameters) = setup_dory_parameters(8);
    let hidden = (1..=8).map(ArkFr::from).collect::<Vec<_>>();
    let public = (1..=8).rev().map(ArkFr::from).collect::<Vec<_>>();
    let committed_hidden = commit_field_vector_zk(&prover_parameters, &hidden).unwrap();
    let expression = RelationExpression::table(0).sub(RelationExpression::table(1));
    let hidden_tables = [HiddenRelationTable {
        values: &hidden,
        committed: &committed_hidden,
    }];
    let public_tables = [PublicRelationTable::Dense(&public)];
    let mut rng = StdRng::seed_from_u64(29);
    let proof = prove_hidden_sum_relation_with_public(
        b"test-public-sum",
        &prover_parameters,
        &hidden_tables,
        &public_tables,
        &expression,
        &mut rng,
    )
    .unwrap();
    assert_eq!(proof.evaluation_commitments.len(), 1);

    let hidden_statements = [HiddenRelationTableStatement::from(&committed_hidden)];
    verify_hidden_sum_relation_with_public(
        b"test-public-sum",
        &verifier_parameters,
        &hidden_statements,
        &public_tables,
        &expression,
        &proof,
    )
    .unwrap();
    assert!(verify_hidden_relation_with_public(
        b"test-public-sum",
        &verifier_parameters,
        &hidden_statements,
        &public_tables,
        &expression,
        &proof,
    )
    .is_err());
}

#[test]
fn logical_len_one_is_rejected_before_the_committed_stage() {
    let (prover_parameters, _) = setup_dory_parameters(2);
    let values = [ArkFr::one()];
    let public_tables = [PublicRelationTable::Dense(&values)];
    let expression = RelationExpression::table(0).sub(RelationExpression::table(0));
    let mut rng = StdRng::seed_from_u64(31);
    assert!(matches!(
        prove_hidden_relation_with_public(
            b"test-public-singleton",
            &prover_parameters,
            &[],
            &public_tables,
            &expression,
            &mut rng,
        ),
        Err(HiddenRelationError::InvalidLogicalLength(1))
    ));
}

#[test]
fn v2_eval_commitment_batching_changes_with_ordered_commitments() {
    let (prover_parameters, _) = setup_dory_parameters(4);
    let zero = Fr::zero();
    let first =
        Pedersen::<Bn254G1>::commit(&prover_parameters.blindfold, &[Fr::from_u64(3)], &zero);
    let second =
        Pedersen::<Bn254G1>::commit(&prover_parameters.blindfold, &[Fr::from_u64(7)], &zero);

    let mut original = Blake2bTranscript::<Fr>::new(b"parcomm-hidden-relation-v2");
    original.append(&Label(b"test_eval_batching"));
    let original_coefficients = bind_evaluation_commitments(&mut original, &[first, second]);

    let mut changed = Blake2bTranscript::<Fr>::new(b"parcomm-hidden-relation-v2");
    changed.append(&Label(b"test_eval_batching"));
    let changed_coefficients = bind_evaluation_commitments(&mut changed, &[second, first]);

    assert_ne!(original_coefficients, changed_coefficients);
    assert_eq!(original_coefficients[0], Fr::one());
    assert_eq!(changed_coefficients[0], Fr::one());
}
