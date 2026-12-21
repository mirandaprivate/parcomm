//! Wire encoding and byte accounting for the statement and opening proof.

use std::mem::size_of;

use anyhow::{ensure, Context, Result};
use batch::validity_protocol::{ValidityCommitStatement, ValidityOpeningProof};
use bincode::Options;

const PROOF_MAGIC: [u8; 8] = *b"S6BENCH3";

fn serialized_size<T: serde::Serialize>(value: &T) -> Result<usize> {
    usize::try_from(proof_codec().serialized_size(value)?).context("proof size does not fit usize")
}

fn proof_codec() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
}

pub(super) fn encode_proof(
    statement: &ValidityCommitStatement,
    opening: &ValidityOpeningProof,
) -> Result<(Vec<u8>, [usize; 2])> {
    let components = [
        proof_codec().serialize(statement)?,
        proof_codec().serialize(opening)?,
    ];
    let sizes = components.each_ref().map(Vec::len);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&PROOF_MAGIC);
    for size in sizes {
        bytes.extend_from_slice(&(size as u64).to_le_bytes());
    }
    for component in components {
        bytes.extend_from_slice(&component);
    }
    Ok((bytes, sizes))
}

pub(super) fn decode_proof(
    bytes: &[u8],
) -> Result<(ValidityCommitStatement, ValidityOpeningProof)> {
    let header = PROOF_MAGIC.len() + 2 * size_of::<u64>();
    ensure!(bytes.len() >= header && bytes[..PROOF_MAGIC.len()] == PROOF_MAGIC);
    let mut sizes = [0_usize; 2];
    for (index, size) in sizes.iter_mut().enumerate() {
        let start = PROOF_MAGIC.len() + index * size_of::<u64>();
        *size = usize::try_from(u64::from_le_bytes(bytes[start..start + 8].try_into()?))?;
    }
    let expected = sizes
        .iter()
        .try_fold(header, |total, size| total.checked_add(*size))
        .context("proof size overflowed")?;
    ensure!(
        expected == bytes.len(),
        "proof has truncated or trailing bytes"
    );
    let statement_end = header + sizes[0];
    Ok((
        proof_codec().deserialize(&bytes[header..statement_end])?,
        proof_codec().deserialize(&bytes[statement_end..])?,
    ))
}

/// All fields except the scalar commitment count are lengths in bytes.
pub(super) struct ProofSizes {
    pub(super) shape_validity_reduction: usize,
    x_statement: usize,
    values_statement: usize,
    normalized_claim_commitment: usize,
    tbv_statement: usize,
    point_reduction: usize,
    point_aux: usize,
    point_keys: usize,
    point_identity: usize,
    pub(super) joint_lookup: usize,
    joint_lookup_aux: usize,
    joint_lookup_identity: usize,
    joint_lookup_sum: usize,
    pub(super) packed_eo: usize,
    packed_eo_scalar_commitment_count: usize,
    packed_eo_stride: usize,
    packed_eo_positive_commitments: usize,
    packed_eo_negative_commitments: usize,
    packed_eo_binary_round_commitments: usize,
    packed_eo_a_reduced_commitment: usize,
    packed_eo_b_reduced_commitment: usize,
    packed_eo_scalar_identity: usize,
    final_evaluation: usize,
    final_aux: usize,
    final_identity: usize,
    joint_point_final_identity: usize,
    final_average_commitment: usize,
    final_scalar_binding: usize,
    pub(super) bva_opening: usize,
    bva_dory_proof: usize,
    bva_evaluation_binding: usize,
    pub(super) terminal_opening: usize,
    terminal_sumcheck: usize,
    terminal_dory: usize,
    terminal_transcript_state: usize,
    terminal_blindfold: usize,
}

impl ProofSizes {
    pub(super) fn measure(opening_proof: &ValidityOpeningProof) -> Result<Self> {
        let shape_validity_reduction = serialized_size(&opening_proof.shape_validity)?;
        let x_statement = serialized_size(&opening_proof.x)?;
        let values_statement = serialized_size(&opening_proof.values)?;
        let normalized_claim_commitment =
            serialized_size(&opening_proof.normalized_claim_commitment)?;
        let tbv_statement = serialized_size(&opening_proof.tbv)?;
        let point_reduction = serialized_size(&opening_proof.point)?;
        let point_aux = serialized_size(&opening_proof.point.aux)?;
        let point_keys = serialized_size(&opening_proof.point.keys)?;
        let point_identity = 0_usize;
        let joint_lookup = serialized_size(&opening_proof.point.lookup)?;
        // The encoded domain list has one length prefix. Count it once with the auxiliaries.
        let mut joint_lookup_aux = serialized_size(&Vec::<u8>::new())?;
        let mut joint_lookup_identity = 0_usize;
        let mut joint_lookup_sum = 0_usize;
        for domain in &opening_proof.point.lookup.domains {
            joint_lookup_aux += serialized_size(&domain.auxiliary_commitments)?;
            joint_lookup_identity += serialized_size(&domain.identity_reduction)?;
            joint_lookup_sum += serialized_size(&domain.sum_reduction)?;
            joint_lookup_sum += serialized_size(&domain.claimed_sum_commitment)?;
        }
        let packed_eo = serialized_size(&opening_proof.packed_eo)?;
        let packed_eo_scalar_commitment_count = opening_proof.packed_eo.scalar_commitment_count();
        let packed_eo_stride = serialized_size(&opening_proof.packed_eo.packing_stride)?;
        let packed_eo_positive_commitments =
            serialized_size(&opening_proof.packed_eo.packed_positive_commitments)?;
        let packed_eo_negative_commitments =
            serialized_size(&opening_proof.packed_eo.packed_negative_commitments)?;
        let packed_eo_binary_round_commitments =
            serialized_size(&opening_proof.packed_eo.binary_round_commitments)?;
        let packed_eo_a_reduced_commitment =
            serialized_size(&opening_proof.packed_eo.a_reduced_commitment)?;
        let packed_eo_b_reduced_commitment =
            serialized_size(&opening_proof.packed_eo.b_reduced_commitment)?;
        let packed_eo_scalar_identity = serialized_size(&opening_proof.packed_eo.scalar_identity)?;
        let final_evaluation = serialized_size(&opening_proof.final_eval)?;
        let final_aux = serialized_size(&opening_proof.final_eval.aux)?;
        let final_identity = serialized_size(&opening_proof.final_eval.joint_identity)?;
        let joint_point_final_identity = final_identity;
        let final_average_commitment = 0_usize;
        let final_scalar_binding = 0_usize;
        let bva_opening = serialized_size(&opening_proof.bva_opening)?;
        let bva_dory_proof = serialized_size(&opening_proof.bva_opening.dory_opening)?;
        let bva_evaluation_binding =
            serialized_size(&opening_proof.bva_opening.evaluation_binding)?;
        let terminal_opening = serialized_size(&opening_proof.terminal_opening)?;
        let terminal_sumcheck = serialized_size(&opening_proof.terminal_opening.sumcheck)?;
        let terminal_dory = serialized_size(&opening_proof.terminal_opening.dory)?;
        let terminal_transcript_state =
            serialized_size(&opening_proof.terminal_opening.blindfold_transcript_state)?;
        let terminal_blindfold = serialized_size(&opening_proof.terminal_opening.blindfold)?;
        Ok(Self {
            shape_validity_reduction,
            x_statement,
            values_statement,
            normalized_claim_commitment,
            tbv_statement,
            point_reduction,
            point_aux,
            point_keys,
            point_identity,
            joint_lookup,
            joint_lookup_aux,
            joint_lookup_identity,
            joint_lookup_sum,
            packed_eo,
            packed_eo_scalar_commitment_count,
            packed_eo_stride,
            packed_eo_positive_commitments,
            packed_eo_negative_commitments,
            packed_eo_binary_round_commitments,
            packed_eo_a_reduced_commitment,
            packed_eo_b_reduced_commitment,
            packed_eo_scalar_identity,
            final_evaluation,
            final_aux,
            final_identity,
            joint_point_final_identity,
            final_average_commitment,
            final_scalar_binding,
            bva_opening,
            bva_dory_proof,
            bva_evaluation_binding,
            terminal_opening,
            terminal_sumcheck,
            terminal_dory,
            terminal_transcript_state,
            terminal_blindfold,
        })
    }

    pub(super) fn validate(&self, opening_bytes: usize) -> Result<()> {
        ensure!(
            self.shape_validity_reduction
                + self.x_statement
                + self.values_statement
                + self.normalized_claim_commitment
                + self.tbv_statement
                + self.point_reduction
                + self.packed_eo
                + self.final_evaluation
                + self.bva_opening
                + self.terminal_opening
                == opening_bytes,
            "opening proof component sizes are not exhaustive"
        );
        ensure!(
            self.point_aux + self.point_keys + self.point_identity + self.joint_lookup
                == self.point_reduction,
            "point reduction component sizes are not exhaustive"
        );
        ensure!(
            self.joint_lookup_aux + self.joint_lookup_identity + self.joint_lookup_sum
                == self.joint_lookup,
            "joint lookup component sizes are not exhaustive"
        );
        ensure!(
            self.packed_eo_stride
                + self.packed_eo_positive_commitments
                + self.packed_eo_negative_commitments
                + self.packed_eo_binary_round_commitments
                + self.packed_eo_a_reduced_commitment
                + self.packed_eo_b_reduced_commitment
                + self.packed_eo_scalar_identity
                == self.packed_eo,
            "Packed EO component sizes are not exhaustive"
        );
        ensure!(
            self.final_aux
                + self.final_identity
                + self.final_average_commitment
                + self.final_scalar_binding
                == self.final_evaluation,
            "final evaluation component sizes are not exhaustive"
        );
        ensure!(
            self.bva_dory_proof + self.bva_evaluation_binding == self.bva_opening,
            "BVA opening component sizes are not exhaustive"
        );
        ensure!(
            self.terminal_sumcheck
                + self.terminal_dory
                + self.terminal_transcript_state
                + self.terminal_blindfold
                == self.terminal_opening,
            "terminal opening component sizes are not exhaustive"
        );
        Ok(())
    }

    /// Check the final breakdown, which reports the lookup separately from the TBV.
    pub(super) fn tbv_size(&self, reported_proof_size_bytes: usize) -> Result<usize> {
        let tbv_compilation_evaluation_proof_size_bytes = self
            .x_statement
            .checked_add(self.values_statement)
            .and_then(|size| size.checked_add(self.normalized_claim_commitment))
            .and_then(|size| size.checked_add(self.tbv_statement))
            .and_then(|size| size.checked_add(self.point_aux))
            .and_then(|size| size.checked_add(self.point_keys))
            .and_then(|size| size.checked_add(self.point_identity))
            .and_then(|size| size.checked_add(self.final_evaluation))
            .context("TBV compilation and evaluation proof size overflowed")?;
        let reported_proof_breakdown_size_bytes = self
            .bva_opening
            .checked_add(self.packed_eo)
            .and_then(|size| size.checked_add(self.shape_validity_reduction))
            .and_then(|size| size.checked_add(self.joint_lookup))
            .and_then(|size| size.checked_add(tbv_compilation_evaluation_proof_size_bytes))
            .and_then(|size| size.checked_add(self.terminal_opening))
            .context("reported proof size breakdown overflowed")?;
        ensure!(
            reported_proof_breakdown_size_bytes == reported_proof_size_bytes,
            "reported proof size breakdown is not exhaustive"
        );
        Ok(tbv_compilation_evaluation_proof_size_bytes)
    }

    pub(super) fn print_details(&self, component_sizes: [usize; 2]) {
        println!("commit_statement_size_bytes={}", component_sizes[0]);
        println!(
            "shape_validity_reduction_size_bytes={}",
            self.shape_validity_reduction
        );
        println!("opening_proof_size_bytes={}", component_sizes[1]);
        println!("cached_registration_size_bytes={}", component_sizes[0]);
        println!("per_opening_proof_size_bytes={}", component_sizes[1]);
        println!("x_statement_size_bytes={}", self.x_statement);
        println!("values_statement_size_bytes={}", self.values_statement);
        println!(
            "normalized_claim_commitment_size_bytes={}",
            self.normalized_claim_commitment
        );
        println!("tbv_statement_size_bytes={}", self.tbv_statement);
        println!("point_reduction_size_bytes={}", self.point_reduction);
        println!("point_aux_size_bytes={}", self.point_aux);
        println!("point_keys_size_bytes={}", self.point_keys);
        println!("point_identity_size_bytes={}", self.point_identity);
        println!("joint_lookup_size_bytes={}", self.joint_lookup);
        println!("joint_lookup_aux_size_bytes={}", self.joint_lookup_aux);
        println!(
            "joint_lookup_identity_size_bytes={}",
            self.joint_lookup_identity
        );
        println!("joint_lookup_sum_size_bytes={}", self.joint_lookup_sum);
        println!("packed_eo_size_bytes={}", self.packed_eo);
        println!(
            "packed_eo_scalar_commitment_count={}",
            self.packed_eo_scalar_commitment_count
        );
        println!("packed_eo_stride_size_bytes={}", self.packed_eo_stride);
        println!(
            "packed_eo_positive_commitments_size_bytes={}",
            self.packed_eo_positive_commitments
        );
        println!(
            "packed_eo_negative_commitments_size_bytes={}",
            self.packed_eo_negative_commitments
        );
        println!(
            "packed_eo_binary_round_commitments_size_bytes={}",
            self.packed_eo_binary_round_commitments
        );
        println!(
            "packed_eo_a_reduced_commitment_size_bytes={}",
            self.packed_eo_a_reduced_commitment
        );
        println!(
            "packed_eo_b_reduced_commitment_size_bytes={}",
            self.packed_eo_b_reduced_commitment
        );
        println!(
            "packed_eo_scalar_identity_size_bytes={}",
            self.packed_eo_scalar_identity
        );
        println!("final_evaluation_size_bytes={}", self.final_evaluation);
        println!("final_aux_size_bytes={}", self.final_aux);
        println!("final_identity_size_bytes={}", self.final_identity);
        println!(
            "joint_point_final_identity_size_bytes={}",
            self.joint_point_final_identity
        );
        println!(
            "final_average_commitment_size_bytes={}",
            self.final_average_commitment
        );
        println!(
            "final_scalar_binding_size_bytes={}",
            self.final_scalar_binding
        );
        println!("bva_opening_size_bytes={}", self.bva_opening);
        println!("bva_dory_proof_size_bytes={}", self.bva_dory_proof);
        println!(
            "bva_evaluation_binding_size_bytes={}",
            self.bva_evaluation_binding
        );
        println!("terminal_opening_size_bytes={}", self.terminal_opening);
        println!("terminal_sumcheck_size_bytes={}", self.terminal_sumcheck);
        println!("terminal_dory_size_bytes={}", self.terminal_dory);
        println!(
            "terminal_transcript_state_size_bytes={}",
            self.terminal_transcript_state
        );
        println!("terminal_blindfold_size_bytes={}", self.terminal_blindfold);
    }
}
