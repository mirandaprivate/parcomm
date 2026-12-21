//! Terminal Dory openings for individual relations and batches of deferred claims.

use super::*;
use crate::jolt_dory::{
    open_hidden_field_vectors_batch_zk, verify_hidden_field_vectors_batch_zk,
    CommittedDoryFieldMatrix,
};
use std::{collections::BTreeMap, sync::Arc};

/// Open all terminal commitments emitted by one deferred relation reduction.
pub fn prove_hidden_relation_opening(
    parameters: &DoryProverParameters,
    pending: HiddenRelationProverOpening<'_>,
    rng: &mut impl RngCore,
) -> Result<HiddenRelationOpeningProof, HiddenRelationError> {
    let (vector_dory_batch, matrix_dory_batches) = prove_relation_dory_batches(
        parameters,
        &pending.hidden_tables,
        &pending.row_point,
        &pending.evaluations,
        &pending.evaluation_commitments,
        &pending.evaluation_blinds,
        &pending.outer_binding,
        rng,
    )?;
    Ok(HiddenRelationOpeningProof {
        vector_dory_batch,
        matrix_dory_batches,
    })
}

/// Batch-open every terminal PCS claim collected during one protocol phase.
///
/// The input order is part of the statement. Pending relations are grouped by
/// identical `(logical_len, row_point)` keys, with groups ordered by the first
/// occurrence of each key and constituents ordered exactly as supplied.
pub fn prove_hidden_relation_openings_batch(
    parameters: &DoryProverParameters,
    pending: &[HiddenRelationProverOpening<'_>],
    rng: &mut impl RngCore,
) -> Result<HiddenRelationOpeningBatchProof, HiddenRelationError> {
    for opening in pending {
        validate_prover_opening(opening)?;
    }
    let groups = opening_batch_groups(
        pending
            .iter()
            .map(|opening| (opening.logical_len, opening.row_point.as_slice())),
    )?;
    let mut proofs = Vec::with_capacity(groups.len());
    for group in groups {
        let mut hidden_tables = Vec::new();
        let mut evaluations = Vec::new();
        let mut evaluation_commitments = Vec::new();
        let mut evaluation_blinds = Vec::new();
        let mut outer_bindings = Vec::with_capacity(group.relation_indices.len());
        for &relation_index in &group.relation_indices {
            let opening = &pending[relation_index];
            hidden_tables.extend(opening.hidden_tables.iter().copied());
            evaluations.extend_from_slice(&opening.evaluations);
            evaluation_commitments.extend_from_slice(&opening.evaluation_commitments);
            evaluation_blinds.extend_from_slice(&opening.evaluation_blinds);
            outer_bindings.push(opening.outer_binding.as_slice());
        }
        let opening_binding = relation_opening_batch_binding(
            group.logical_len,
            &group.row_point,
            &group.relation_indices,
            &outer_bindings,
        )?;
        let (vector_dory_batch, matrix_dory_batches) = prove_relation_dory_batches(
            parameters,
            &hidden_tables,
            &group.row_point,
            &evaluations,
            &evaluation_commitments,
            &evaluation_blinds,
            &opening_binding,
            rng,
        )?;
        proofs.push(HiddenRelationOpeningBatchGroupProof {
            relation_indices: group.relation_indices,
            opening_binding,
            opening: HiddenRelationOpeningProof {
                vector_dory_batch,
                matrix_dory_batches,
            },
        });
    }
    Ok(HiddenRelationOpeningBatchProof { groups: proofs })
}

/// Verify the PCS openings collected from one deferred relation reduction.
pub fn verify_hidden_relation_opening(
    parameters: &DoryVerifierParameters,
    pending: HiddenRelationVerifierOpening<'_>,
    proof: &HiddenRelationOpeningProof,
) -> Result<(), HiddenRelationError> {
    verify_relation_dory_batches(
        parameters,
        &pending.hidden_tables,
        &pending.row_point,
        &pending.evaluation_commitments,
        proof.vector_dory_batch.as_ref(),
        &proof.matrix_dory_batches,
        &pending.outer_binding,
    )
}

/// Verify a phase-level batch of terminal hidden-relation PCS openings.
///
/// No witness evaluation is read. The verifier reconstructs the common-point
/// partition and every ordered group binding from deferred reduction outputs.
pub fn verify_hidden_relation_openings_batch(
    parameters: &DoryVerifierParameters,
    pending: &[HiddenRelationVerifierOpening<'_>],
    proof: &HiddenRelationOpeningBatchProof,
) -> Result<(), HiddenRelationError> {
    for opening in pending {
        validate_verifier_opening(opening)?;
    }
    let groups = opening_batch_groups(
        pending
            .iter()
            .map(|opening| (opening.logical_len, opening.row_point.as_slice())),
    )?;
    if groups.len() != proof.groups.len() {
        return Err(HiddenRelationError::ProofShape);
    }
    for (group, group_proof) in groups.iter().zip(&proof.groups) {
        if group.relation_indices != group_proof.relation_indices {
            return Err(HiddenRelationError::ProofShape);
        }
        let mut hidden_tables = Vec::new();
        let mut evaluation_commitments = Vec::new();
        let mut outer_bindings = Vec::with_capacity(group.relation_indices.len());
        for &relation_index in &group.relation_indices {
            let opening = &pending[relation_index];
            hidden_tables.extend(opening.hidden_tables.iter().copied());
            evaluation_commitments.extend_from_slice(&opening.evaluation_commitments);
            outer_bindings.push(opening.outer_binding.as_slice());
        }
        let opening_binding = relation_opening_batch_binding(
            group.logical_len,
            &group.row_point,
            &group.relation_indices,
            &outer_bindings,
        )?;
        if opening_binding != group_proof.opening_binding {
            return Err(HiddenRelationError::ProofShape);
        }
        verify_relation_dory_batches(
            parameters,
            &hidden_tables,
            &group.row_point,
            &evaluation_commitments,
            group_proof.opening.vector_dory_batch.as_ref(),
            &group_proof.opening.matrix_dory_batches,
            &opening_binding,
        )?;
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct HiddenRelationOpeningBatchGroup {
    logical_len: usize,
    row_point: Vec<Fr>,
    relation_indices: Vec<usize>,
}

fn opening_batch_groups<'a>(
    keys: impl IntoIterator<Item = (usize, &'a [Fr])>,
) -> Result<Vec<HiddenRelationOpeningBatchGroup>, HiddenRelationError> {
    let mut groups = Vec::<HiddenRelationOpeningBatchGroup>::new();
    for (relation_index, (logical_len, row_point)) in keys.into_iter().enumerate() {
        if logical_len < 2
            || !logical_len.is_power_of_two()
            || row_point.len() != logical_len.trailing_zeros() as usize
        {
            return Err(HiddenRelationError::ProofShape);
        }
        if let Some(group) = groups.iter_mut().find(|group| {
            group.logical_len == logical_len && group.row_point.as_slice() == row_point
        }) {
            group.relation_indices.push(relation_index);
        } else {
            groups.push(HiddenRelationOpeningBatchGroup {
                logical_len,
                row_point: row_point.to_vec(),
                relation_indices: vec![relation_index],
            });
        }
    }
    Ok(groups)
}

fn relation_opening_batch_binding(
    logical_len: usize,
    row_point: &[Fr],
    relation_indices: &[usize],
    outer_bindings: &[&[u8]],
) -> Result<[u8; 32], HiddenRelationError> {
    if relation_indices.is_empty() || relation_indices.len() != outer_bindings.len() {
        return Err(HiddenRelationError::ProofShape);
    }
    let as_u64 = |value: usize| {
        u64::try_from(value).map_err(|_| {
            HiddenRelationError::Encoding("batch opening length does not fit in u64".to_owned())
        })
    };
    let mut hasher = Sha256::new();
    hasher.update(b"parcomm-hidden-relation-opening-batch-v1");
    hasher.update(as_u64(logical_len)?.to_le_bytes());
    hasher.update(as_u64(row_point.len())?.to_le_bytes());
    let mut coordinate_bytes = Vec::new();
    for &coordinate in row_point {
        coordinate_bytes.clear();
        ArkFr::from(coordinate)
            .serialize_compressed(&mut coordinate_bytes)
            .map_err(|error| HiddenRelationError::Encoding(error.to_string()))?;
        hasher.update(as_u64(coordinate_bytes.len())?.to_le_bytes());
        hasher.update(&coordinate_bytes);
    }
    hasher.update(as_u64(relation_indices.len())?.to_le_bytes());
    for (&relation_index, outer_binding) in relation_indices.iter().zip(outer_bindings) {
        hasher.update(as_u64(relation_index)?.to_le_bytes());
        hasher.update(as_u64(outer_binding.len())?.to_le_bytes());
        hasher.update(outer_binding);
    }
    Ok(hasher.finalize().into())
}

pub(super) struct ProverMatrixEntry<'a> {
    pub(super) matrix: &'a Arc<CommittedDoryFieldMatrix>,
    pub(super) table_indices: Vec<(usize, usize)>,
}

struct ProverMatrixGroup<'a> {
    padded_cols: usize,
    matrices: Vec<ProverMatrixEntry<'a>>,
}

struct VerifierMatrixEntry<'a> {
    commitment: &'a jolt_dory::DoryCommitment,
    table_indices: Vec<(usize, usize)>,
}

struct VerifierMatrixGroup<'a> {
    padded_cols: usize,
    matrices: Vec<VerifierMatrixEntry<'a>>,
}

#[allow(clippy::too_many_arguments)]
fn prove_relation_dory_batches(
    parameters: &DoryProverParameters,
    hidden_tables: &[HiddenRelationTable<'_>],
    row_point: &[Fr],
    evaluations: &[Fr],
    evaluation_commitments: &[Bn254G1],
    evaluation_blinds: &[Fr],
    outer_binding: &[u8],
    rng: &mut impl RngCore,
) -> Result<
    (
        Option<HiddenVectorDoryBatchProof>,
        Vec<HiddenMatrixDoryBatchProof>,
    ),
    HiddenRelationError,
> {
    if evaluations.len() != hidden_tables.len()
        || evaluation_commitments.len() != hidden_tables.len()
        || evaluation_blinds.len() != hidden_tables.len()
    {
        return Err(HiddenRelationError::ProofShape);
    }

    let vector_indices = hidden_tables
        .iter()
        .enumerate()
        .filter_map(|(index, table)| table.committed.matrix.is_none().then_some(index))
        .collect::<Vec<_>>();
    let vector_dory_batch = if vector_indices.is_empty() {
        None
    } else {
        let values = vector_indices
            .iter()
            .map(|&index| hidden_tables[index].values)
            .collect::<Vec<_>>();
        let committed = vector_indices
            .iter()
            .map(|&index| hidden_tables[index].committed)
            .collect::<Vec<_>>();
        let vector_evaluations = vector_indices
            .iter()
            .map(|&index| evaluations[index])
            .collect::<Vec<_>>();
        let vector_commitments = vector_indices
            .iter()
            .map(|&index| evaluation_commitments[index])
            .collect::<Vec<_>>();
        let vector_blinds = vector_indices
            .iter()
            .map(|&index| evaluation_blinds[index])
            .collect::<Vec<_>>();
        let (opening, joint_commitment, joint_blind, coefficients) =
            open_hidden_field_vectors_batch_zk(
                parameters,
                &values,
                &committed,
                row_point,
                &vector_evaluations,
                &vector_commitments,
                b"hidden-relation-vectors",
                outer_binding,
            )?;
        let combined_commitment = combine_commitments(&vector_commitments, &coefficients);
        let combined_blind = combine_scalars(&vector_blinds, &coefficients);
        let blind_delta = joint_blind - combined_blind;
        verify_dory_commitment_link(
            &parameters.blindfold,
            &combined_commitment,
            &joint_commitment,
            blind_delta,
        )?;
        Some(HiddenVectorDoryBatchProof {
            opening,
            blind_delta,
        })
    };

    let row_point_ark = row_point
        .iter()
        .copied()
        .map(ArkFr::from)
        .collect::<Vec<_>>();
    let mut matrix_dory_batches = Vec::new();
    for group in prover_matrix_groups(hidden_tables)? {
        let mut all_column_commitments = Vec::with_capacity(group.matrices.len());
        let mut all_column_blinds = Vec::with_capacity(group.matrices.len());
        let mut all_column_evaluations = Vec::with_capacity(group.matrices.len());
        for entry in &group.matrices {
            let mut column_commitments = Vec::with_capacity(group.padded_cols);
            let mut column_blinds = Vec::with_capacity(group.padded_cols);
            let column_evaluations =
                matrix_column_evaluations(entry, group.padded_cols, evaluations, |values| {
                    crate::jolt_dory::evaluate_field_vector_standard(values, &row_point_ark)
                        .map(Fr::from)
                        .map_err(HiddenRelationError::from)
                })?;
            for (column, &evaluation) in column_evaluations.iter().enumerate() {
                if let Some(&(table_index, _)) = entry
                    .table_indices
                    .iter()
                    .find(|(_, table_column)| *table_column == column)
                {
                    if evaluations[table_index] != evaluation {
                        return Err(HiddenRelationError::ProofShape);
                    }
                    column_commitments.push(evaluation_commitments[table_index]);
                    column_blinds.push(evaluation_blinds[table_index]);
                } else {
                    let blind = Fr::random(&mut *rng);
                    column_commitments.push(Pedersen::<Bn254G1>::commit(
                        &parameters.blindfold,
                        &[evaluation],
                        &blind,
                    ));
                    column_blinds.push(blind);
                }
            }
            all_column_commitments.push(column_commitments);
            all_column_blinds.push(column_blinds);
            all_column_evaluations.push(column_evaluations);
        }

        let matrix_commitments = group
            .matrices
            .iter()
            .map(|entry| &entry.matrix.commitment)
            .collect::<Vec<_>>();
        let column_point = matrix_column_point(
            outer_binding,
            hidden_tables[0].committed.logical_len,
            group.padded_cols,
            row_point,
            &matrix_commitments,
            &all_column_commitments,
        );
        let column_weights = EqPolynomial::<Fr>::evals(&column_point, None);
        let matrix_evaluations = all_column_evaluations
            .iter()
            .map(|values| combine_scalars(values, &column_weights))
            .collect::<Vec<_>>();
        let matrix_evaluation_commitments = all_column_commitments
            .iter()
            .map(|commitments| combine_commitments(commitments, &column_weights))
            .collect::<Vec<_>>();
        let matrix_evaluation_blinds = all_column_blinds
            .iter()
            .map(|blinds| combine_scalars(blinds, &column_weights))
            .collect::<Vec<_>>();
        let full_point = column_point
            .iter()
            .chain(row_point)
            .copied()
            .collect::<Vec<_>>();
        let whole_values = group
            .matrices
            .iter()
            .map(|entry| entry.matrix.values.as_slice())
            .collect::<Vec<_>>();
        let whole_committed = group
            .matrices
            .iter()
            .map(|entry| CommittedDoryFieldVector {
                commitment: entry.matrix.commitment.clone(),
                logical_len: entry.matrix.padded_rows * entry.matrix.padded_cols,
                hint: entry.matrix.hint.clone(),
                matrix: None,
                matrix_column: 0,
                grid_num_vars: entry.matrix.grid_num_vars,
            })
            .collect::<Vec<_>>();
        let whole_committed_refs = whole_committed.iter().collect::<Vec<_>>();
        let (opening, joint_commitment, joint_blind, coefficients) =
            open_hidden_field_vectors_batch_zk(
                parameters,
                &whole_values,
                &whole_committed_refs,
                &full_point,
                &matrix_evaluations,
                &matrix_evaluation_commitments,
                b"hidden-relation-matrices",
                outer_binding,
            )?;
        let combined_commitment =
            combine_commitments(&matrix_evaluation_commitments, &coefficients);
        let combined_blind = combine_scalars(&matrix_evaluation_blinds, &coefficients);
        let blind_delta = joint_blind - combined_blind;
        verify_dory_commitment_link(
            &parameters.blindfold,
            &combined_commitment,
            &joint_commitment,
            blind_delta,
        )?;
        matrix_dory_batches.push(HiddenMatrixDoryBatchProof {
            padded_cols: group.padded_cols,
            column_evaluation_commitments: all_column_commitments,
            opening,
            blind_delta,
        });
    }

    Ok((vector_dory_batch, matrix_dory_batches))
}

#[allow(clippy::too_many_arguments)]
fn verify_relation_dory_batches(
    parameters: &DoryVerifierParameters,
    hidden_tables: &[HiddenRelationTableStatement<'_>],
    row_point: &[Fr],
    evaluation_commitments: &[Bn254G1],
    vector_proof: Option<&HiddenVectorDoryBatchProof>,
    matrix_proofs: &[HiddenMatrixDoryBatchProof],
    outer_binding: &[u8],
) -> Result<(), HiddenRelationError> {
    if evaluation_commitments.len() != hidden_tables.len() {
        return Err(HiddenRelationError::ProofShape);
    }
    let vector_indices = hidden_tables
        .iter()
        .enumerate()
        .filter_map(|(index, table)| table.matrix.is_none().then_some(index))
        .collect::<Vec<_>>();
    match (vector_indices.is_empty(), vector_proof) {
        (true, None) => {}
        (false, Some(proof)) => {
            let commitments = vector_indices
                .iter()
                .map(|&index| hidden_tables[index].commitment)
                .collect::<Vec<_>>();
            let vector_evaluation_commitments = vector_indices
                .iter()
                .map(|&index| evaluation_commitments[index])
                .collect::<Vec<_>>();
            let (joint_commitment, coefficients) = verify_hidden_field_vectors_batch_zk(
                parameters,
                &commitments,
                hidden_tables[vector_indices[0]].logical_len,
                row_point,
                &vector_evaluation_commitments,
                &proof.opening,
                b"hidden-relation-vectors",
                outer_binding,
            )?;
            let combined_commitment =
                combine_commitments(&vector_evaluation_commitments, &coefficients);
            verify_dory_commitment_link(
                &parameters.blindfold,
                &combined_commitment,
                &joint_commitment,
                proof.blind_delta,
            )?;
        }
        _ => return Err(HiddenRelationError::ProofShape),
    }

    let groups = verifier_matrix_groups(hidden_tables)?;
    if groups.len() != matrix_proofs.len() {
        return Err(HiddenRelationError::ProofShape);
    }
    for (group, proof) in groups.iter().zip(matrix_proofs) {
        if proof.padded_cols != group.padded_cols
            || proof.column_evaluation_commitments.len() != group.matrices.len()
            || proof
                .column_evaluation_commitments
                .iter()
                .any(|commitments| commitments.len() != group.padded_cols)
        {
            return Err(HiddenRelationError::ProofShape);
        }
        for (entry, column_commitments) in group
            .matrices
            .iter()
            .zip(&proof.column_evaluation_commitments)
        {
            for &(table_index, column) in &entry.table_indices {
                if column_commitments[column] != evaluation_commitments[table_index] {
                    return Err(HiddenRelationError::Dory(
                        DenseI8DoryError::EvaluationCommitmentMismatch,
                    ));
                }
            }
        }
        let matrix_commitments = group
            .matrices
            .iter()
            .map(|entry| entry.commitment)
            .collect::<Vec<_>>();
        let column_point = matrix_column_point(
            outer_binding,
            hidden_tables[0].logical_len,
            group.padded_cols,
            row_point,
            &matrix_commitments,
            &proof.column_evaluation_commitments,
        );
        let column_weights = EqPolynomial::<Fr>::evals(&column_point, None);
        let matrix_evaluation_commitments = proof
            .column_evaluation_commitments
            .iter()
            .map(|commitments| combine_commitments(commitments, &column_weights))
            .collect::<Vec<_>>();
        let full_point = column_point
            .iter()
            .chain(row_point)
            .copied()
            .collect::<Vec<_>>();
        let (joint_commitment, coefficients) = verify_hidden_field_vectors_batch_zk(
            parameters,
            &matrix_commitments,
            hidden_tables[0].logical_len * group.padded_cols,
            &full_point,
            &matrix_evaluation_commitments,
            &proof.opening,
            b"hidden-relation-matrices",
            outer_binding,
        )?;
        let combined_commitment =
            combine_commitments(&matrix_evaluation_commitments, &coefficients);
        verify_dory_commitment_link(
            &parameters.blindfold,
            &combined_commitment,
            &joint_commitment,
            proof.blind_delta,
        )?;
    }
    Ok(())
}

fn prover_matrix_groups<'a>(
    tables: &'a [HiddenRelationTable<'a>],
) -> Result<Vec<ProverMatrixGroup<'a>>, HiddenRelationError> {
    let mut groups = BTreeMap::<usize, Vec<ProverMatrixEntry<'a>>>::new();
    for (table_index, table) in tables.iter().enumerate() {
        let Some(matrix) = &table.committed.matrix else {
            continue;
        };
        if matrix.padded_rows != table.committed.logical_len
            || matrix.logical_cols == 0
            || matrix.logical_cols > matrix.padded_cols
            || matrix.padded_cols == 0
            || !matrix.padded_cols.is_power_of_two()
            || table.committed.matrix_column >= matrix.logical_cols
            || table.committed.commitment != matrix.commitment
        {
            return Err(HiddenRelationError::ProofShape);
        }
        let entries = groups.entry(matrix.padded_cols).or_default();
        if let Some(entry) = entries.iter_mut().find(|entry| {
            entry.matrix.commitment == matrix.commitment
                && entry
                    .table_indices
                    .iter()
                    .all(|(_, column)| *column != table.committed.matrix_column)
        }) {
            entry
                .table_indices
                .push((table_index, table.committed.matrix_column));
        } else {
            entries.push(ProverMatrixEntry {
                matrix,
                table_indices: vec![(table_index, table.committed.matrix_column)],
            });
        }
    }
    Ok(groups
        .into_iter()
        .map(|(padded_cols, matrices)| ProverMatrixGroup {
            padded_cols,
            matrices,
        })
        .collect())
}

pub(super) fn matrix_column_evaluations(
    entry: &ProverMatrixEntry<'_>,
    padded_cols: usize,
    terminal_evaluations: &[Fr],
    evaluate_column: impl Fn(&[ArkFr]) -> Result<Fr, HiddenRelationError> + Sync,
) -> Result<Vec<Fr>, HiddenRelationError> {
    (0..padded_cols)
        .into_par_iter()
        .map(|column| {
            if let Some(&(table_index, _)) = entry
                .table_indices
                .iter()
                .find(|(_, table_column)| *table_column == column)
            {
                return terminal_evaluations
                    .get(table_index)
                    .copied()
                    .ok_or(HiddenRelationError::ProofShape);
            }
            if column >= entry.matrix.logical_cols {
                return Ok(Fr::zero());
            }
            let start = column * entry.matrix.padded_rows;
            let end = start + entry.matrix.padded_rows;
            evaluate_column(&entry.matrix.values[start..end])
        })
        .collect()
}

fn verifier_matrix_groups<'a>(
    tables: &'a [HiddenRelationTableStatement<'a>],
) -> Result<Vec<VerifierMatrixGroup<'a>>, HiddenRelationError> {
    let mut groups = BTreeMap::<usize, Vec<VerifierMatrixEntry<'a>>>::new();
    for (table_index, table) in tables.iter().enumerate() {
        let Some(matrix) = table.matrix else {
            continue;
        };
        if matrix.padded_cols == 0
            || !matrix.padded_cols.is_power_of_two()
            || matrix.column >= matrix.padded_cols
        {
            return Err(HiddenRelationError::ProofShape);
        }
        let entries = groups.entry(matrix.padded_cols).or_default();
        if let Some(entry) = entries.iter_mut().find(|entry| {
            entry.commitment == table.commitment
                && entry
                    .table_indices
                    .iter()
                    .all(|(_, column)| *column != matrix.column)
        }) {
            entry.table_indices.push((table_index, matrix.column));
        } else {
            entries.push(VerifierMatrixEntry {
                commitment: table.commitment,
                table_indices: vec![(table_index, matrix.column)],
            });
        }
    }
    Ok(groups
        .into_iter()
        .map(|(padded_cols, matrices)| VerifierMatrixGroup {
            padded_cols,
            matrices,
        })
        .collect())
}

pub(crate) fn matrix_column_point(
    outer_binding: &[u8],
    logical_rows: usize,
    padded_cols: usize,
    row_point: &[Fr],
    matrix_commitments: &[&jolt_dory::DoryCommitment],
    column_evaluation_commitments: &[Vec<Bn254G1>],
) -> Vec<Fr> {
    let mut transcript = Blake2bTranscript::<Fr>::new(b"parcomm-matrix-column-v1");
    transcript.append(&Label(b"matrix_column_reduction_v1"));
    transcript.append(&LabelWithCount(
        b"outer_binding",
        outer_binding.len() as u64,
    ));
    transcript.append_bytes(outer_binding);
    transcript.append_labeled(b"logical_rows", &U64Word(logical_rows as u64));
    transcript.append_labeled(b"padded_cols", &U64Word(padded_cols as u64));
    transcript.append_values(b"row_point", row_point);
    transcript.append_labeled(b"matrix_count", &U64Word(matrix_commitments.len() as u64));
    for (commitment, column_commitments) in
        matrix_commitments.iter().zip(column_evaluation_commitments)
    {
        transcript.append_labeled(b"matrix_commitment", *commitment);
        transcript.append_labeled(b"column_count", &U64Word(column_commitments.len() as u64));
        for column_commitment in column_commitments {
            transcript.append_labeled(b"column_evaluation", column_commitment);
        }
    }
    transcript.challenge_vector(padded_cols.trailing_zeros() as usize)
}

fn verify_dory_commitment_link(
    setup: &jolt_crypto::PedersenSetup<Bn254G1>,
    combined_commitment: &Bn254G1,
    joint_commitment: &Bn254G1,
    blind_delta: Fr,
) -> Result<(), HiddenRelationError> {
    let blind_delta_commitment = Pedersen::<Bn254G1>::commit(setup, &[Fr::zero()], &blind_delta);
    if <Bn254G1 as HomomorphicCommitment<Fr>>::add(combined_commitment, &blind_delta_commitment)
        != *joint_commitment
    {
        return Err(HiddenRelationError::Dory(
            DenseI8DoryError::EvaluationCommitmentMismatch,
        ));
    }
    Ok(())
}
