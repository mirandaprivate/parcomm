//! Validate the timing totals before emitting either output format.

use std::io::{self, Write};

use anyhow::{ensure, Context, Result};
use batch::{
    jolt_dory::DorySetupProfile,
    model_bva::ModelBvaLoadProfile,
    validity_protocol::{
        ValidityCommitProfile, ValidityOpeningProfile, ValidityOpeningProof,
        ValidityOpeningVerification, ValidityOpeningVerifierProfile,
    },
};
use sha2::{digest::Output, Sha256};

use super::{proof::ProofSizes, Arguments};

pub(super) struct ExperimentReport {
    pub(super) manifest_seconds: f64,
    pub(super) descriptor_seconds: f64,
    pub(super) input_profile: ModelBvaLoadProfile,
    pub(super) generation_seconds: f64,
    pub(super) claims_seconds: f64,
    pub(super) setup_profile: DorySetupProfile,
    pub(super) setup_seconds: f64,
    pub(super) commit_profile: ValidityCommitProfile,
    pub(super) commit_phase_seconds: f64,
    pub(super) statement_clone_seconds: f64,
    pub(super) opening_profile: ValidityOpeningProfile,
    pub(super) opening_prove_seconds: f64,
    pub(super) prover_wall_seconds: f64,
    pub(super) proof_sizes: ProofSizes,
    pub(super) component_sizes: [usize; 2],
    pub(super) artifact_size_bytes: usize,
    pub(super) proof_sha256: Output<Sha256>,
    pub(super) proof_component_sizing_seconds: f64,
    pub(super) proof_encode_seconds: f64,
    pub(super) proof_hash_seconds: f64,
    pub(super) proof_decode_seconds: f64,
    pub(super) trailing_decode_check_seconds: f64,
    pub(super) serialization_seconds: f64,
    pub(super) verifier_profile: ValidityOpeningVerifierProfile,
    pub(super) opening_verify_seconds: f64,
    pub(super) validity_verify_seconds: f64,
    pub(super) total_prover_seconds: f64,
    pub(super) total_verifier_seconds: f64,
    pub(super) total_seconds: f64,
    pub(super) peak_rss_kib: u64,
}

struct TimingBreakdown {
    commit_orchestration_seconds: f64,
    shape_validity_prove_seconds: f64,
    point_conversion_seconds: f64,
    tbv_evaluation_seconds: f64,
    opening_classified_seconds: f64,
    opening_orchestration_seconds: f64,
    prover_breakdown_sum_seconds: f64,
    prover_interphase_seconds: f64,
    prover_interphase_other_seconds: f64,
    prover_wall_breakdown_sum_seconds: f64,
    verifier_classified_seconds: f64,
    verifier_orchestration_seconds: f64,
    verifier_breakdown_sum_seconds: f64,
    preprocessing_seconds: f64,
    end_to_end_classified_seconds: f64,
    experiment_orchestration_seconds: f64,
    end_to_end_breakdown_sum_seconds: f64,
}

impl ExperimentReport {
    pub(super) fn print(
        &self,
        arguments: &Arguments,
        opening_proof: &ValidityOpeningProof,
        verification: &ValidityOpeningVerification,
    ) -> Result<()> {
        let timings = self.checked_timings()?;
        let tbv_bytes = self.proof_sizes.tbv_size(self.component_sizes[1])?;
        if !arguments.summary_only {
            self.print_preprocessing();
            self.print_commitment(&timings);
            self.print_opening(&timings);
            self.print_serialization(opening_proof);
            self.print_verification(&timings);
            self.print_totals(&timings, arguments, verification);
        }
        self.print_summary(&timings, tbv_bytes)
    }

    fn checked_timings(&self) -> Result<TimingBreakdown> {
        let opening_profile = &self.opening_profile;
        let verifier_profile = &self.verifier_profile;
        let commit_orchestration_seconds = (self.commit_phase_seconds
            - self.commit_profile.shape_commit_seconds
            - self.commit_profile.validity_prove_seconds
            - self.commit_profile.bva_commit_seconds)
            .max(0.0);
        let shape_validity_prove_seconds =
            opening_profile.shape_prepare_seconds + opening_profile.shape_prove_seconds;
        let point_conversion_seconds = opening_profile.x_commit_seconds
            + opening_profile.point_witness_seconds
            + opening_profile.tbv_commit_seconds
            + opening_profile.point_aux_commit_seconds
            + opening_profile.keys_commit_seconds
            + opening_profile.point_prove_seconds;
        let tbv_evaluation_seconds = opening_profile.tbv_reconstruct_seconds
            + opening_profile.final_witness_seconds
            + opening_profile.final_aux_commit_seconds
            + opening_profile.final_prove_seconds;
        let opening_classified_seconds = opening_profile.validation_seconds
            + shape_validity_prove_seconds
            + opening_profile.batch_point_seconds
            + point_conversion_seconds
            + opening_profile.packed_binding_seconds
            + opening_profile.tbv_reconstruct_seconds
            + opening_profile.packed_eo_seconds
            + opening_profile.virtual_tbv_drop_seconds
            + opening_profile.bva_open_seconds
            + opening_profile.point_witness_drop_seconds
            + opening_profile.final_witness_seconds
            + opening_profile.final_aux_commit_seconds
            + opening_profile.final_witness_drop_seconds
            + opening_profile.final_prove_seconds
            + opening_profile.terminal_claim_collection_seconds
            + opening_profile.terminal_open_seconds
            + opening_profile.result_assembly_seconds;
        let opening_orchestration_seconds =
            (self.opening_prove_seconds - opening_classified_seconds).max(0.0);
        let prover_breakdown_sum_seconds = self.commit_profile.shape_commit_seconds
            + self.commit_profile.validity_prove_seconds
            + self.commit_profile.bva_commit_seconds
            + commit_orchestration_seconds
            + opening_classified_seconds
            + opening_orchestration_seconds;
        ensure!(
            (prover_breakdown_sum_seconds - self.total_prover_seconds).abs() < 0.001,
            "prover timing breakdown is not exhaustive"
        );
        let prover_interphase_seconds =
            (self.prover_wall_seconds - self.total_prover_seconds).max(0.0);
        let prover_interphase_other_seconds =
            (prover_interphase_seconds - self.statement_clone_seconds).max(0.0);
        let prover_wall_breakdown_sum_seconds =
            prover_breakdown_sum_seconds + prover_interphase_seconds;
        ensure!(
            (prover_wall_breakdown_sum_seconds - self.prover_wall_seconds).abs() < 0.001,
            "prover wall timing breakdown is not exhaustive"
        );

        let verifier_classified_seconds = verifier_profile.statement_validation_seconds
            + verifier_profile.shape_prepare_seconds
            + verifier_profile.shape_verify_seconds
            + verifier_profile.batch_point_seconds
            + verifier_profile.point_prepare_seconds
            + verifier_profile.point_verify_seconds
            + verifier_profile.packed_eo_verify_seconds
            + verifier_profile.bva_open_verify_seconds
            + verifier_profile.final_prepare_seconds
            + verifier_profile.final_verify_seconds
            + verifier_profile.terminal_claim_collection_seconds
            + verifier_profile.terminal_open_verify_seconds
            + verifier_profile.result_assembly_seconds;
        let verifier_orchestration_seconds =
            (self.opening_verify_seconds - verifier_classified_seconds).max(0.0);
        let verifier_breakdown_sum_seconds =
            verifier_classified_seconds + verifier_orchestration_seconds;
        ensure!(
            (verifier_breakdown_sum_seconds - self.opening_verify_seconds).abs() < 0.001,
            "opening verifier timing breakdown is not exhaustive"
        );

        let preprocessing_seconds = self.manifest_seconds
            + self.descriptor_seconds
            + self.generation_seconds
            + self.claims_seconds;
        let end_to_end_classified_seconds = preprocessing_seconds
            + self.setup_seconds
            + self.prover_wall_seconds
            + self.serialization_seconds
            + self.total_verifier_seconds;
        let experiment_orchestration_seconds =
            (self.total_seconds - end_to_end_classified_seconds).max(0.0);
        let end_to_end_breakdown_sum_seconds =
            end_to_end_classified_seconds + experiment_orchestration_seconds;
        ensure!(
            (end_to_end_breakdown_sum_seconds - self.total_seconds).abs() < 0.01,
            "end-to-end timing breakdown is not exhaustive"
        );

        Ok(TimingBreakdown {
            commit_orchestration_seconds,
            shape_validity_prove_seconds,
            point_conversion_seconds,
            tbv_evaluation_seconds,
            opening_classified_seconds,
            opening_orchestration_seconds,
            prover_breakdown_sum_seconds,
            prover_interphase_seconds,
            prover_interphase_other_seconds,
            prover_wall_breakdown_sum_seconds,
            verifier_classified_seconds,
            verifier_orchestration_seconds,
            verifier_breakdown_sum_seconds,
            preprocessing_seconds,
            end_to_end_classified_seconds,
            experiment_orchestration_seconds,
            end_to_end_breakdown_sum_seconds,
        })
    }

    fn print_preprocessing(&self) {
        let input_allocation_seconds = self.input_profile.allocation_seconds;
        let input_read_seconds = self.input_profile.read_seconds;
        let input_hash_seconds = self.input_profile.sha256_seconds;
        let input_adopt_seconds = self.input_profile.adopt_seconds;
        let input_loader_total_seconds = self.input_profile.total_seconds;
        let input_loader_classified_seconds = input_allocation_seconds
            + input_read_seconds
            + input_hash_seconds
            + input_adopt_seconds;
        let input_loader_other_seconds =
            (input_loader_total_seconds - input_loader_classified_seconds).max(0.0);
        let input_generation_other_seconds =
            (self.generation_seconds - input_loader_total_seconds).max(0.0);
        let setup_classified_seconds =
            self.setup_profile.pcs_setup_seconds + self.setup_profile.blindfold_setup_seconds;
        let setup_orchestration_seconds = (self.setup_seconds - setup_classified_seconds).max(0.0);
        print_seconds("input_allocation_seconds", input_allocation_seconds);
        print_seconds("input_read_seconds", input_read_seconds);
        print_seconds("input_hash_seconds", input_hash_seconds);
        print_seconds("input_adopt_seconds", input_adopt_seconds);
        print_seconds(
            "input_validation_seconds",
            self.manifest_seconds + input_hash_seconds + input_adopt_seconds,
        );
        print_seconds(
            "input_loader_classified_seconds",
            input_loader_classified_seconds,
        );
        print_seconds("input_loader_other_seconds", input_loader_other_seconds);
        print_seconds("input_loader_total_seconds", input_loader_total_seconds);
        print_seconds(
            "input_generation_other_seconds",
            input_generation_other_seconds,
        );
        print_seconds("claims_seconds", self.claims_seconds);
        print_seconds("generation_seconds", self.generation_seconds);
        print_seconds(
            "dory_pcs_setup_seconds",
            self.setup_profile.pcs_setup_seconds,
        );
        print_seconds(
            "blindfold_setup_seconds",
            self.setup_profile.blindfold_setup_seconds,
        );
        print_seconds(
            "setup_profile_total_seconds",
            self.setup_profile.total_seconds,
        );
        print_seconds("setup_classified_seconds", setup_classified_seconds);
        print_seconds("setup_orchestration_seconds", setup_orchestration_seconds);
        print_seconds("setup_seconds", self.setup_seconds);
    }

    fn print_commitment(&self, timings: &TimingBreakdown) {
        print_seconds(
            "shape_commit_seconds",
            self.commit_profile.shape_commit_seconds,
        );
        print_seconds("bva_commit_seconds", self.commit_profile.bva_commit_seconds);
        print_seconds(
            "commit_validity_prove_seconds",
            self.commit_profile.validity_prove_seconds,
        );
        print_seconds("commit_phase_seconds", self.commit_phase_seconds);
        print_seconds(
            "commit_orchestration_seconds",
            timings.commit_orchestration_seconds,
        );
    }

    fn print_opening(&self, timings: &TimingBreakdown) {
        let opening_profile = &self.opening_profile;
        print_seconds(
            "opening_validation_seconds",
            opening_profile.validation_seconds,
        );
        print_seconds(
            "shape_validity_prepare_seconds",
            opening_profile.shape_prepare_seconds,
        );
        print_seconds(
            "shape_validity_reduction_seconds",
            opening_profile.shape_prove_seconds,
        );
        print_seconds(
            "validity_prove_seconds",
            timings.shape_validity_prove_seconds,
        );
        print_seconds("batch_point_seconds", opening_profile.batch_point_seconds);
        print_seconds("x_commit_seconds", opening_profile.x_commit_seconds);
        print_seconds(
            "point_witness_seconds",
            opening_profile.point_witness_seconds,
        );
        print_seconds("tbv_commit_seconds", opening_profile.tbv_commit_seconds);
        print_seconds(
            "point_aux_commit_seconds",
            opening_profile.point_aux_commit_seconds,
        );
        print_seconds("keys_commit_seconds", opening_profile.keys_commit_seconds);
        print_seconds("point_prove_seconds", opening_profile.point_prove_seconds);
        print_seconds(
            "packed_binding_seconds",
            opening_profile.packed_binding_seconds,
        );
        print_seconds(
            "tbv_reconstruct_seconds",
            opening_profile.tbv_reconstruct_seconds,
        );
        print_seconds("packed_eo_seconds", opening_profile.packed_eo_seconds);
        self.print_opening_components();
        print_seconds(
            "opening_result_assembly_seconds",
            opening_profile.result_assembly_seconds,
        );
        print_seconds("point_conversion_seconds", timings.point_conversion_seconds);
        print_seconds("tbv_evaluation_seconds", timings.tbv_evaluation_seconds);
        print_seconds(
            "opening_classified_seconds",
            timings.opening_classified_seconds,
        );
        print_seconds(
            "opening_orchestration_seconds",
            timings.opening_orchestration_seconds,
        );
        print_seconds("opening_prove_seconds", self.opening_prove_seconds);
        print_seconds("statement_clone_seconds", self.statement_clone_seconds);
        print_seconds(
            "prover_interphase_seconds",
            timings.prover_interphase_seconds,
        );
        print_seconds(
            "prover_interphase_other_seconds",
            timings.prover_interphase_other_seconds,
        );
        print_seconds(
            "prover_breakdown_sum_seconds",
            timings.prover_breakdown_sum_seconds,
        );
        print_seconds("prover_wall_seconds", self.prover_wall_seconds);
        print_seconds(
            "prover_wall_breakdown_sum_seconds",
            timings.prover_wall_breakdown_sum_seconds,
        );
        println!(
            "terminal_claim_count={}",
            opening_profile.terminal_claim_count
        );
    }

    fn print_opening_components(&self) {
        let opening_profile = &self.opening_profile;
        let eo_ip_accounted_seconds = opening_profile.packed_eo.timings.accounted_seconds();
        let eo_ip_other_seconds =
            (opening_profile.packed_eo_seconds - eo_ip_accounted_seconds).max(0.0);
        print_seconds(
            "packed_eo_packed_cross_terms_seconds",
            opening_profile.packed_eo.timings.packed_cross_terms_seconds,
        );
        print_seconds(
            "packed_eo_first_fold_seconds",
            opening_profile.packed_eo.timings.first_fold_seconds,
        );
        print_seconds(
            "packed_eo_reduced_check_seconds",
            opening_profile.packed_eo.timings.reduced_check_seconds,
        );
        print_seconds(
            "packed_eo_binary_cross_terms_seconds",
            opening_profile.packed_eo.timings.binary_cross_terms_seconds,
        );
        print_seconds(
            "packed_eo_binary_challenge_seconds",
            opening_profile.packed_eo.timings.binary_challenge_seconds,
        );
        print_seconds(
            "packed_eo_binary_fold_seconds",
            opening_profile.packed_eo.timings.binary_fold_seconds,
        );
        print_seconds(
            "packed_eo_binary_rounds_seconds",
            opening_profile.packed_eo.timings.binary_rounds_seconds(),
        );
        print_seconds("eo_ip_accounted_seconds", eo_ip_accounted_seconds);
        print_seconds("eo_ip_other_seconds", eo_ip_other_seconds);
        print_seconds(
            "virtual_tbv_drop_seconds",
            opening_profile.virtual_tbv_drop_seconds,
        );
        print_seconds("bva_open_seconds", opening_profile.bva_open_seconds);
        print_seconds(
            "bva_open_point_preparation_seconds",
            opening_profile.bva_open.point_preparation_seconds,
        );
        print_seconds(
            "bva_open_dense_preparation_seconds",
            opening_profile.bva_open.dense_preparation_seconds,
        );
        print_seconds(
            "bva_open_transcript_preparation_seconds",
            opening_profile.bva_open.transcript_preparation_seconds,
        );
        print_seconds(
            "bva_open_dory_seconds",
            opening_profile.bva_open.dory_open_seconds,
        );
        print_seconds(
            "bva_open_scalar_binding_seconds",
            opening_profile.bva_open.scalar_binding_seconds,
        );
        print_seconds(
            "bva_open_profile_other_seconds",
            opening_profile.bva_open.other_seconds(),
        );
        print_seconds(
            "bva_open_profile_total_seconds",
            opening_profile.bva_open.total_seconds,
        );
        print_seconds(
            "point_witness_drop_seconds",
            opening_profile.point_witness_drop_seconds,
        );
        print_seconds(
            "final_witness_seconds",
            opening_profile.final_witness_seconds,
        );
        print_seconds(
            "final_aux_commit_seconds",
            opening_profile.final_aux_commit_seconds,
        );
        print_seconds(
            "final_witness_drop_seconds",
            opening_profile.final_witness_drop_seconds,
        );
        print_seconds("final_prove_seconds", opening_profile.final_prove_seconds);
        print_seconds(
            "terminal_claim_collection_seconds",
            opening_profile.terminal_claim_collection_seconds,
        );
        print_seconds(
            "terminal_open_seconds",
            opening_profile.terminal_open_seconds,
        );
        print_seconds(
            "terminal_preparation_state_setup_seconds",
            self.opening_profile
                .terminal_open
                .preparation_state_setup_seconds,
        );
        print_seconds(
            "terminal_sumcheck_prove_seconds",
            opening_profile.terminal_open.sumcheck_seconds,
        );
        print_seconds(
            "terminal_dory_batch_open_seconds",
            opening_profile.terminal_open.dory_batch_open_seconds,
        );
        print_seconds(
            "terminal_blindfold_preparation_seconds",
            opening_profile.terminal_open.blindfold_preparation_seconds,
        );
        print_seconds(
            "terminal_blindfold_prove_seconds",
            opening_profile.terminal_open.blindfold_prove_seconds,
        );
        print_seconds(
            "terminal_result_assembly_seconds",
            opening_profile.terminal_open.result_assembly_seconds,
        );
        print_seconds(
            "terminal_profile_other_seconds",
            (opening_profile.terminal_open.total_seconds
                - opening_profile.terminal_open.classified_seconds())
            .max(0.0),
        );
        print_seconds(
            "terminal_profile_total_seconds",
            opening_profile.terminal_open.total_seconds,
        );
    }

    fn print_serialization(&self, opening_proof: &ValidityOpeningProof) {
        let serialization_classified_seconds = self.proof_component_sizing_seconds
            + self.proof_encode_seconds
            + self.proof_hash_seconds
            + self.proof_decode_seconds
            + self.trailing_decode_check_seconds;
        let serialization_orchestration_seconds =
            (self.serialization_seconds - serialization_classified_seconds).max(0.0);
        self.proof_sizes.print_details(self.component_sizes);
        println!(
            "artifact_framing_size_bytes={}",
            self.artifact_size_bytes - self.component_sizes.iter().sum::<usize>()
        );
        println!("proof_size_bytes={}", self.artifact_size_bytes);
        println!("proof_sha256={:x}", self.proof_sha256);
        println!("trailing_bytes_rejected=true");
        println!(
            "physical_dory_proof_count={}",
            opening_proof.physical_dory_proof_count()
        );
        println!(
            "physical_logup_reduction_count={}",
            opening_proof.physical_logup_reduction_count()
        );
        print_seconds(
            "proof_component_sizing_seconds",
            self.proof_component_sizing_seconds,
        );
        print_seconds("proof_encode_seconds", self.proof_encode_seconds);
        print_seconds("proof_hash_seconds", self.proof_hash_seconds);
        print_seconds("proof_decode_seconds", self.proof_decode_seconds);
        print_seconds(
            "trailing_decode_check_seconds",
            self.trailing_decode_check_seconds,
        );
        print_seconds(
            "serialization_orchestration_seconds",
            serialization_orchestration_seconds,
        );
        print_seconds("serialization_seconds", self.serialization_seconds);
    }

    fn print_verification(&self, timings: &TimingBreakdown) {
        let verifier_profile = &self.verifier_profile;
        print_seconds("validity_verify_seconds", self.validity_verify_seconds);
        print_seconds(
            "verifier_statement_validation_seconds",
            verifier_profile.statement_validation_seconds,
        );
        print_seconds(
            "verifier_shape_validity_prepare_seconds",
            verifier_profile.shape_prepare_seconds,
        );
        print_seconds(
            "verifier_shape_validity_reduction_seconds",
            verifier_profile.shape_verify_seconds,
        );
        print_seconds(
            "verifier_batch_point_seconds",
            verifier_profile.batch_point_seconds,
        );
        print_seconds(
            "verifier_point_prepare_seconds",
            verifier_profile.point_prepare_seconds,
        );
        print_seconds(
            "verifier_point_verify_seconds",
            verifier_profile.point_verify_seconds,
        );
        print_seconds(
            "verifier_packed_eo_verify_seconds",
            verifier_profile.packed_eo_verify_seconds,
        );
        print_seconds(
            "verifier_bva_open_verify_seconds",
            verifier_profile.bva_open_verify_seconds,
        );
        print_seconds(
            "verifier_bva_open_point_preparation_seconds",
            verifier_profile.bva_open.point_preparation_seconds,
        );
        print_seconds(
            "verifier_bva_open_transcript_preparation_seconds",
            verifier_profile.bva_open.transcript_preparation_seconds,
        );
        print_seconds(
            "verifier_bva_open_dory_seconds",
            verifier_profile.bva_open.dory_verify_seconds,
        );
        print_seconds(
            "verifier_bva_open_scalar_binding_seconds",
            verifier_profile.bva_open.scalar_binding_seconds,
        );
        print_seconds(
            "verifier_bva_open_profile_other_seconds",
            verifier_profile.bva_open.other_seconds(),
        );
        print_seconds(
            "verifier_bva_open_profile_total_seconds",
            verifier_profile.bva_open.total_seconds,
        );
        print_seconds(
            "verifier_final_prepare_seconds",
            verifier_profile.final_prepare_seconds,
        );
        print_seconds(
            "verifier_final_verify_seconds",
            verifier_profile.final_verify_seconds,
        );
        print_seconds(
            "verifier_terminal_claim_collection_seconds",
            verifier_profile.terminal_claim_collection_seconds,
        );
        print_seconds(
            "verifier_terminal_open_verify_seconds",
            verifier_profile.terminal_open_verify_seconds,
        );
        print_seconds(
            "verifier_terminal_preparation_state_setup_seconds",
            self.verifier_profile
                .terminal_open
                .preparation_state_setup_seconds,
        );
        print_seconds(
            "verifier_terminal_sumcheck_seconds",
            verifier_profile.terminal_open.sumcheck_verify_seconds,
        );
        print_seconds(
            "verifier_terminal_dory_batch_seconds",
            verifier_profile.terminal_open.dory_batch_verify_seconds,
        );
        print_seconds(
            "verifier_terminal_blindfold_preparation_seconds",
            verifier_profile.terminal_open.blindfold_preparation_seconds,
        );
        print_seconds(
            "verifier_terminal_blindfold_seconds",
            verifier_profile.terminal_open.blindfold_verify_seconds,
        );
        print_seconds(
            "verifier_terminal_result_finalization_seconds",
            verifier_profile.terminal_open.result_finalization_seconds,
        );
        print_seconds(
            "verifier_terminal_profile_other_seconds",
            (verifier_profile.terminal_open.total_seconds
                - verifier_profile.terminal_open.classified_seconds())
            .max(0.0),
        );
        print_seconds(
            "verifier_terminal_profile_total_seconds",
            verifier_profile.terminal_open.total_seconds,
        );
        print_seconds(
            "verifier_result_assembly_seconds",
            verifier_profile.result_assembly_seconds,
        );
        print_seconds(
            "verifier_profile_total_seconds",
            verifier_profile.total_seconds,
        );
        print_seconds(
            "verifier_classified_seconds",
            timings.verifier_classified_seconds,
        );
        print_seconds(
            "verifier_orchestration_seconds",
            timings.verifier_orchestration_seconds,
        );
        print_seconds(
            "verifier_breakdown_sum_seconds",
            timings.verifier_breakdown_sum_seconds,
        );
        print_seconds("opening_verify_seconds", self.opening_verify_seconds);
    }

    fn print_totals(
        &self,
        timings: &TimingBreakdown,
        arguments: &Arguments,
        verification: &ValidityOpeningVerification,
    ) {
        print_seconds("total_prover_seconds", self.total_prover_seconds);
        print_seconds("total_verifier_seconds", self.total_verifier_seconds);
        print_seconds("preprocessing_seconds", timings.preprocessing_seconds);
        print_seconds(
            "end_to_end_classified_seconds",
            timings.end_to_end_classified_seconds,
        );
        print_seconds(
            "experiment_orchestration_seconds",
            timings.experiment_orchestration_seconds,
        );
        print_seconds(
            "end_to_end_breakdown_sum_seconds",
            timings.end_to_end_breakdown_sum_seconds,
        );
        print_seconds("total_seconds", self.total_seconds);
        println!("peak_rss_kib={}", self.peak_rss_kib);
        println!(
            "shape_validity_proof_status={}",
            if arguments.shape_validity_proof {
                "verified"
            } else {
                "not_requested"
            }
        );
        println!(
            "aggregated_claim_committed={}",
            verification.aggregated_claim_commitment != Default::default()
        );
        println!("decoded_proof_verified=true");
        println!("accepted=true");
    }

    fn print_summary(&self, timings: &TimingBreakdown, tbv_bytes: usize) -> Result<()> {
        let opening_profile = &self.opening_profile;
        let verifier_profile = &self.verifier_profile;
        let commit_phase_seconds = self.commit_phase_seconds;
        let opening_prove_seconds = self.opening_prove_seconds;
        let total_verifier_seconds = self.total_verifier_seconds;
        let validity_verify_seconds = self.validity_verify_seconds;
        let peak_rss_kib = self.peak_rss_kib;
        let shape_validity_prove_seconds = timings.shape_validity_prove_seconds;
        println!();
        println!("ParComm experiment: VERIFIED");
        println!("verified_marker=SECTION6_E2E_VERIFIED");
        let commit_other_seconds = (commit_phase_seconds
            - self.commit_profile.bva_commit_seconds
            - self.commit_profile.shape_commit_seconds
            - self.commit_profile.validity_prove_seconds)
            .max(0.0);
        let tbv_compilation_evaluation_seconds =
            timings.point_conversion_seconds + timings.tbv_evaluation_seconds;
        let opening_other_seconds = (opening_prove_seconds
            - shape_validity_prove_seconds
            - opening_profile.bva_open_seconds
            - opening_profile.packed_eo_seconds
            - tbv_compilation_evaluation_seconds
            - opening_profile.terminal_open_seconds)
            .max(0.0);
        let tbv_compilation_evaluation_verify_seconds = verifier_profile.point_prepare_seconds
            + verifier_profile.point_verify_seconds
            + verifier_profile.final_prepare_seconds
            + verifier_profile.final_verify_seconds;
        let grouped_verifier_seconds = verifier_profile.bva_open_verify_seconds
            + verifier_profile.packed_eo_verify_seconds
            + tbv_compilation_evaluation_verify_seconds
            + verifier_profile.terminal_open_verify_seconds
            + validity_verify_seconds;
        let verifier_other_seconds = (total_verifier_seconds - grouped_verifier_seconds).max(0.0);

        println!();
        println!("Final results");
        println!("| Metric | Value | Breakdown |");
        println!("| --- | ---: | --- |");
        println!(
            "| Commit time | {commit_phase_seconds:.3} s | BVA commitment {:.3} s; Shape \
             commitment {:.3} s; Other {commit_other_seconds:.3} s |",
            self.commit_profile.bva_commit_seconds, self.commit_profile.shape_commit_seconds,
        );
        println!(
            "| Commit size | {} | Persistent commit statement |",
            format_bytes(self.component_sizes[0]),
        );
        println!(
            "| Open time | {opening_prove_seconds:.3} s | Shape validity reduction \
             {shape_validity_prove_seconds:.3} s; BVA open {:.3} s; EO-LiteBullet {:.3} s; Joint \
             lookup + TBV compilation + evaluation proof {tbv_compilation_evaluation_seconds:.3} \
             s; Joint terminal open {:.3} s; Other {opening_other_seconds:.3} s |",
            opening_profile.bva_open_seconds,
            opening_profile.packed_eo_seconds,
            opening_profile.terminal_open_seconds,
        );
        println!(
            "| Proof size | {} | Shape validity reduction {}; Joint LogUp {}; BVA open {}; \
             EO-LiteBullet {}; TBV compilation + evaluation proof {}; Joint terminal open {} |",
            format_bytes(self.component_sizes[1]),
            format_bytes(self.proof_sizes.shape_validity_reduction),
            format_bytes(self.proof_sizes.joint_lookup),
            format_bytes(self.proof_sizes.bva_opening),
            format_bytes(self.proof_sizes.packed_eo),
            format_bytes(tbv_bytes),
            format_bytes(self.proof_sizes.terminal_opening),
        );
        println!(
            "| Verifier time | {total_verifier_seconds:.3} s | Shape validity reduction \
             {validity_verify_seconds:.3} s; BVA open verify {:.3} s; EO-LiteBullet verify {:.3} \
             s; Joint lookup + TBV compilation + evaluation proof verify \
             {tbv_compilation_evaluation_verify_seconds:.3} s; Joint terminal open verify {:.3} s; \
             Other {verifier_other_seconds:.3} s |",
            verifier_profile.bva_open_verify_seconds,
            verifier_profile.packed_eo_verify_seconds,
            verifier_profile.terminal_open_verify_seconds,
        );
        if peak_rss_kib == 0 {
            println!("| Peak RSS | unavailable | RSS sampling returned no value |");
        } else {
            println!(
                "| Peak RSS | {:.2} GiB | {peak_rss_kib} KiB |",
                peak_rss_kib as f64 / (1024.0 * 1024.0),
            );
        }
        io::stdout().flush().context("flush experiment output")?;
        Ok(())
    }
}

fn print_seconds(key: &str, seconds: f64) {
    println!("{key}={seconds:.6}");
}

fn format_bytes(bytes: usize) -> String {
    format!("{bytes} B ({:.2} KiB)", bytes as f64 / 1024.0)
}
