//! Shared driver for the standalone Dory benchmark and both Llama frontends.

use anyhow::{ensure, Result};
use batch::{
    jolt_dory::setup_dory_parameters_profiled,
    matrix_collection::DenseMatrixBva,
    model_bva::ModelPreset,
    validity_protocol::{
        commit_opening_collection_with_capacity_profiled, prove_opening,
        prove_opening_with_shape_validity, verify_opening_profiled,
        verify_validity_opening_profiled,
    },
};
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

#[path = "experiment/cli.rs"]
mod cli;
#[path = "experiment/input.rs"]
mod input;
#[path = "experiment/monitor.rs"]
mod monitor;
#[path = "experiment/proof.rs"]
mod proof;
#[path = "experiment/report.rs"]
mod report;
#[path = "support/mod.rs"]
mod support;
#[cfg(test)]
#[path = "experiment/tests.rs"]
mod tests;

use cli::parse_arguments;
use input::{
    claims_for_constant_matrices, claims_for_prepacked_matrices, load_input, prepare_workload,
    ExperimentSource,
};
use monitor::{report_active_stage, report_stage, MemoryMonitor};
use proof::{decode_proof, encode_proof, ProofSizes};
use report::ExperimentReport;
use support::{prover_rng, Bounds};

#[derive(Clone, Debug, Eq, PartialEq)]
enum Workload {
    Homogeneous {
        matrix_count: usize,
        rows: usize,
        cols: usize,
    },
    Model(ModelPreset),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Arguments {
    workload: Workload,
    model_data_dir: PathBuf,
    manifest_override: Option<PathBuf>,
    bva_override: Option<PathBuf>,
    verify_input_hash: bool,
    target_log: Option<usize>,
    bounds: Bounds,
    show_private_input: bool,
    allow_non_64_threads: bool,
    shape_validity_proof: bool,
    summary_only: bool,
}

pub(crate) struct InMemoryLoadProfile {
    pub allocation_seconds: f64,
    pub stream_seconds: f64,
    pub adopt_seconds: f64,
    pub total_seconds: f64,
    pub bytes_streamed: u64,
    pub stream_sha256: String,
}

pub(crate) enum LoadedInMemoryBva {
    I8(DenseMatrixBva<i8>),
    I16(DenseMatrixBva<i16>),
}

pub(crate) struct LoadedInMemoryModel {
    pub source: LoadedInMemoryBva,
    pub profile: InMemoryLoadProfile,
}

pub(crate) struct InMemoryModelInput {
    pub preset: ModelPreset,
    pub storage_dtype: &'static str,
    pub bit_width: usize,
    pub source_path: PathBuf,
    pub matrix_shapes: Vec<(usize, usize)>,
    pub physical_entries: usize,
    pub active_entries: usize,
    pub logical_entries: usize,
    pub bucket_count: usize,
    pub native_i8_tensor_count: usize,
    pub converted_float_tensor_count: usize,
    pub bitcast_bf16_tensor_count: usize,
    pub loader: Box<dyn FnOnce() -> Result<LoadedInMemoryModel>>,
}

#[allow(dead_code)] // Used by the two Llama conversion frontends.
pub(crate) fn private_diagnostics(arguments: &[String]) -> bool {
    arguments.iter().any(|arg| arg == "--show-private-input")
        && !arguments.iter().any(|arg| arg == "--summary-only")
}

fn main() -> Result<()> {
    run_from_args(std::env::args().skip(1))
}

pub(crate) fn run_from_args(arguments: impl IntoIterator<Item = String>) -> Result<()> {
    let Some(arguments) = parse_arguments(arguments)? else {
        return Ok(());
    };
    run(arguments, None)
}

pub(crate) fn run_from_args_with_in_memory_model(
    arguments: impl IntoIterator<Item = String>,
    input: InMemoryModelInput,
) -> Result<()> {
    let Some(arguments) = parse_arguments(arguments)? else {
        return Ok(());
    };
    run(arguments, Some(input))
}

fn run(arguments: Arguments, in_memory: Option<InMemoryModelInput>) -> Result<()> {
    let threads = rayon::current_num_threads();
    if !arguments.allow_non_64_threads {
        ensure!(
            threads == 64,
            "the formal experiment requires 64 Rayon threads, got {threads}; set RAYON_NUM_THREADS=64"
        );
    }

    let detailed_output = !arguments.summary_only;
    report_active_stage(1, "Workload preparation")?;
    let experiment_started = Instant::now();
    let monitor = MemoryMonitor::spawn(Duration::from_millis(100));
    let mut workload = prepare_workload(&arguments, in_memory.as_ref(), threads, &monitor)?;
    let layout = &workload.layout;
    let capacity = &workload.capacity;
    let materialized_padding_entries = workload.materialized_padding_entries();

    report_active_stage(2, "Input loading or generation")?;
    let generation_started = Instant::now();
    let (mut source, input_profile) = load_input(
        &arguments,
        in_memory,
        workload.model_manifest.take(),
        &workload.shapes,
    )?;
    let generation_seconds =
        report_stage("generation", generation_started, &monitor, detailed_output);
    layout.validate_descriptor(source.descriptor())?;
    ensure!(
        source.values_len() == layout.active_len,
        "witness length mismatch"
    );

    report_active_stage(3, "Claim construction")?;
    let claims_started = Instant::now();
    let claims = match &arguments.workload {
        Workload::Homogeneous { .. } => {
            claims_for_constant_matrices(&workload.shapes, layout.point_log())?
        }
        Workload::Model(_) => claims_for_prepacked_matrices(&source, layout.point_log())?,
    };
    let claims_seconds = report_stage("claims", claims_started, &monitor, detailed_output);

    report_active_stage(4, "Dory setup")?;
    let setup_started = Instant::now();
    let (prover_parameters, verifier_parameters, setup_profile) =
        setup_dory_parameters_profiled(workload.setup_log);
    let setup_seconds = report_stage("setup", setup_started, &monitor, detailed_output);
    let mut rng = prover_rng()?;

    report_active_stage(5, "Shape and dense BVA commitments")?;
    let prover_wall_started = Instant::now();
    let commit_started = Instant::now();
    let (committed, commit_profile) = match &source {
        ExperimentSource::I8(source) => commit_opening_collection_with_capacity_profiled(
            &prover_parameters,
            source,
            capacity.clone(),
        )?,
        ExperimentSource::I16(source) => commit_opening_collection_with_capacity_profiled(
            &prover_parameters,
            source,
            capacity.clone(),
        )?,
    };
    ensure!(
        commit_profile.validity_prove_seconds == 0.0,
        "shape validity must be deferred to the joint opening"
    );
    let commit_phase_seconds =
        report_stage("commit_phase", commit_started, &monitor, detailed_output);
    let statement_clone_started = Instant::now();
    let statement = committed.statement().clone();
    let statement_clone_seconds = statement_clone_started.elapsed().as_secs_f64();

    report_active_stage(6, "Opening prover")?;
    let opening_started = Instant::now();
    let (opening_proof, opening_profile) = match (&mut source, arguments.shape_validity_proof) {
        (ExperimentSource::I8(source), true) => prove_opening_with_shape_validity(
            &prover_parameters,
            &committed,
            source,
            &claims,
            &mut rng,
        )?,
        (ExperimentSource::I16(source), true) => prove_opening_with_shape_validity(
            &prover_parameters,
            &committed,
            source,
            &claims,
            &mut rng,
        )?,
        (ExperimentSource::I8(source), false) => {
            prove_opening(&prover_parameters, &committed, source, &claims, &mut rng)?
        }
        (ExperimentSource::I16(source), false) => {
            prove_opening(&prover_parameters, &committed, source, &claims, &mut rng)?
        }
    };
    let opening_prove_seconds =
        report_stage("opening_prove", opening_started, &monitor, detailed_output);
    let prover_wall_seconds = prover_wall_started.elapsed().as_secs_f64();

    report_active_stage(7, "Proof serialization and decoding")?;
    let serialization_started = Instant::now();
    let proof_component_sizing_started = Instant::now();
    let proof_sizes = ProofSizes::measure(&opening_proof)?;
    let proof_component_sizing_seconds = proof_component_sizing_started.elapsed().as_secs_f64();
    let proof_encode_started = Instant::now();
    let (proof_bytes, component_sizes) = encode_proof(&statement, &opening_proof)?;
    let proof_encode_seconds = proof_encode_started.elapsed().as_secs_f64();
    proof_sizes.validate(component_sizes[1])?;
    let proof_hash_started = Instant::now();
    let proof_sha256 = Sha256::digest(&proof_bytes);
    let proof_hash_seconds = proof_hash_started.elapsed().as_secs_f64();
    let proof_decode_started = Instant::now();
    let (decoded_statement, decoded_opening) = decode_proof(&proof_bytes)?;
    ensure!(
        decoded_statement == statement && &decoded_statement.capacity == capacity,
        "decoded commit statement differs from the expected commitment or public capacity"
    );
    ensure!(
        decoded_opening.shape_validity.is_some() == arguments.shape_validity_proof,
        "decoded shape validity mode differs from the requested mode"
    );
    let proof_decode_seconds = proof_decode_started.elapsed().as_secs_f64();
    let trailing_decode_check_started = Instant::now();
    let mut trailing = proof_bytes.clone();
    trailing.push(0);
    ensure!(
        decode_proof(&trailing).is_err(),
        "proof decoder accepted trailing bytes"
    );
    let trailing_decode_check_seconds = trailing_decode_check_started.elapsed().as_secs_f64();
    let serialization_seconds = report_stage(
        "serialization",
        serialization_started,
        &monitor,
        detailed_output,
    );

    report_active_stage(8, "Verification and final validation")?;
    let opening_verify_started = Instant::now();
    let opening_statement = opening_proof.opening_statement();
    let (verification, verifier_profile) = if arguments.shape_validity_proof {
        verify_validity_opening_profiled(
            &verifier_parameters,
            &decoded_statement,
            &opening_statement,
            &decoded_opening,
        )?
    } else {
        verify_opening_profiled(
            &verifier_parameters,
            &decoded_statement,
            &opening_statement,
            &decoded_opening,
        )?
    };
    let opening_verify_seconds = report_stage(
        "opening_verify",
        opening_verify_started,
        &monitor,
        detailed_output,
    );

    let validity_verify_seconds =
        verifier_profile.shape_prepare_seconds + verifier_profile.shape_verify_seconds;
    ensure!(opening_proof.physical_dory_proof_count() == 2);
    ensure!(opening_proof.physical_logup_reduction_count() == 1);
    ensure!(
        opening_profile.padding.materialized_padding_entries == materialized_padding_entries as u64
    );
    ensure!(
        opening_profile.packed_eo.physical_entries_per_pass == layout.active_len,
        "Packed EO did not visit the complete active BVA prefix"
    );
    let total_prover_seconds = commit_phase_seconds + opening_prove_seconds;
    let total_verifier_seconds = opening_verify_seconds;
    let total_seconds = experiment_started.elapsed().as_secs_f64();
    let peak_rss_kib = monitor.finish();

    ExperimentReport {
        manifest_seconds: workload.manifest_seconds,
        descriptor_seconds: workload.descriptor_seconds,
        input_profile,
        generation_seconds,
        claims_seconds,
        setup_profile,
        setup_seconds,
        commit_profile,
        commit_phase_seconds,
        statement_clone_seconds,
        opening_profile,
        opening_prove_seconds,
        prover_wall_seconds,
        proof_sizes,
        component_sizes,
        artifact_size_bytes: proof_bytes.len(),
        proof_sha256,
        proof_component_sizing_seconds,
        proof_encode_seconds,
        proof_hash_seconds,
        proof_decode_seconds,
        trailing_decode_check_seconds,
        serialization_seconds,
        verifier_profile,
        opening_verify_seconds,
        validity_verify_seconds,
        total_prover_seconds,
        total_verifier_seconds,
        total_seconds,
        peak_rss_kib,
    }
    .print(&arguments, &opening_proof, &verification)
}
