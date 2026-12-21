//! Plan the public capacity and check the descriptor before loading any witness.

use std::{
    io::{self, Write},
    mem::size_of,
    time::Instant,
};

use anyhow::{bail, ensure, Context, Result};
use ark_bn254::Fr;
use batch::{
    bucketed_ip::packing_stride_for_bit_width,
    jolt_dory::canonical_dory_log,
    matrix_collection::{constant_matrix_mle_evaluate, DenseBvaDescriptor, DenseMatrixBva},
    model_bva::{ModelBvaLoadProfile, ModelBvaManifest},
    section6_data::{Section6Layout, Section6MatrixClaim, Section6PublicCapacity},
    validity_protocol::validity_required_dory_log,
};

use super::{
    monitor::{report_stage, MemoryMonitor},
    support::checked_layout,
    Arguments, InMemoryModelInput, LoadedInMemoryBva, Workload,
};

const HOMOGENEOUS_BIT_WIDTH: usize = 8;

pub(super) enum ExperimentSource {
    I8(DenseMatrixBva<i8>),
    I16(DenseMatrixBva<i16>),
}

impl ExperimentSource {
    pub(super) fn descriptor(&self) -> &DenseBvaDescriptor {
        match self {
            Self::I8(source) => source.descriptor(),
            Self::I16(source) => source.descriptor(),
        }
    }

    pub(super) fn values_len(&self) -> usize {
        match self {
            Self::I8(source) => source.values().len(),
            Self::I16(source) => source.values().len(),
        }
    }

    fn matrix_mle_evaluate(&self, matrix: usize, left: &[Fr], right: &[Fr]) -> Result<Fr> {
        match self {
            Self::I8(source) => Ok(source.matrix_mle_evaluate(matrix, left, right)?),
            Self::I16(source) => Ok(source.matrix_mle_evaluate(matrix, left, right)?),
        }
    }
}

pub(super) struct PreparedWorkload {
    pub(super) model_manifest: Option<ModelBvaManifest>,
    pub(super) shapes: Vec<(usize, usize)>,
    pub(super) capacity: Section6PublicCapacity,
    pub(super) layout: Section6Layout,
    pub(super) setup_log: usize,
    pub(super) manifest_seconds: f64,
    pub(super) descriptor_seconds: f64,
    descriptor: DenseBvaDescriptor,
    stride: usize,
    physical_entries: usize,
}

fn validate_stream(arguments: &Arguments, input: &InMemoryModelInput) -> Result<()> {
    let Workload::Model(preset) = &arguments.workload else {
        bail!("an in-memory model source cannot be used with a homogeneous workload");
    };
    ensure!(
        *preset == input.preset,
        "in-memory preset {} does not match requested preset {preset}",
        input.preset
    );
    ensure!(
        arguments.manifest_override.is_none() && arguments.bva_override.is_none(),
        "an in-memory model source does not accept --manifest or --bva"
    );
    ensure!(
        input.physical_entries <= input.active_entries
            && input.active_entries <= input.logical_entries
            && input.logical_entries.is_power_of_two(),
        "invalid in-memory BVA length metadata"
    );
    ensure!(
        matches!(
            (input.storage_dtype, input.bit_width),
            ("i8", 8) | ("i16", 16)
        ),
        "unsupported in-memory BVA storage"
    );
    Ok(())
}

pub(super) fn prepare_workload(
    arguments: &Arguments,
    in_memory: Option<&InMemoryModelInput>,
    threads: usize,
    monitor: &MemoryMonitor,
) -> Result<PreparedWorkload> {
    if let Some(input) = in_memory {
        validate_stream(arguments, input)?;
    }
    let manifest_started = Instant::now();
    let model_manifest = match &arguments.workload {
        Workload::Model(preset) if in_memory.is_none() => Some(
            ModelBvaManifest::load(
                *preset,
                &arguments.model_data_dir,
                arguments.manifest_override.as_deref(),
                arguments.bva_override.as_deref(),
            )
            .with_context(|| format!("load converted model preset {preset}"))?,
        ),
        Workload::Model(_) | Workload::Homogeneous { .. } => None,
    };
    let manifest_seconds = manifest_started.elapsed().as_secs_f64();

    let bit_width = match (in_memory, model_manifest.as_ref()) {
        (Some(input), None) => input.bit_width,
        (None, Some(manifest)) => {
            ensure!(
                matches!(
                    (manifest.storage_dtype(), manifest.bit_width()),
                    ("i8", 8) | ("i16", 16)
                ),
                "preset {} uses unsupported native {}-bit {} BVA storage",
                manifest.preset(),
                manifest.bit_width(),
                manifest.storage_dtype()
            );
            manifest.bit_width()
        }
        (None, None) => HOMOGENEOUS_BIT_WIDTH,
        (Some(_), Some(_)) => unreachable!("model input has one source"),
    };

    let capacity = arguments.bounds.capacity(bit_width)?;
    let shapes = match (&arguments.workload, in_memory, model_manifest.as_ref()) {
        (
            Workload::Homogeneous {
                matrix_count,
                rows,
                cols,
            },
            None,
            None,
        ) => {
            ensure!(
                *matrix_count <= capacity.max_matrices,
                "input exceeds --max-matrices"
            );
            ensure!(
                (*rows).max(*cols) <= (1_usize << capacity.point_width),
                "input exceeds --point-width"
            );
            vec![(*rows, *cols); *matrix_count]
        }
        (Workload::Model(_), Some(input), None) => input.matrix_shapes.clone(),
        (Workload::Model(_), None, Some(manifest)) => manifest.matrix_shapes().to_vec(),
        _ => unreachable!("workload and model manifest stay aligned"),
    };
    let physical_entries = physical_entry_count(&shapes)?;
    let descriptor_started = Instant::now();
    let descriptor = DenseBvaDescriptor::from_shapes(&shapes)?;
    if let Some(manifest) = model_manifest.as_ref() {
        ensure!(
            descriptor == *manifest.descriptor(),
            "validated model descriptor changed before the experiment"
        );
    }
    if let Some(input) = in_memory {
        ensure!(
            physical_entries == input.physical_entries
                && descriptor.layout().active_len() == input.active_entries
                && descriptor.logical_len() == input.logical_entries
                && descriptor.bucket_count() == input.bucket_count,
            "Rust descriptor does not match the in-memory checkpoint description"
        );
    }
    let layout = checked_layout(&descriptor, &capacity)?;
    let descriptor_seconds = report_stage(
        "descriptor",
        descriptor_started,
        monitor,
        !arguments.summary_only,
    );
    let logical_log = layout.logical_len.ilog2() as usize;
    if let Some(target_log) = arguments.target_log {
        ensure!(
            target_log == logical_log,
            "workload does not match --target-log"
        );
    }
    let stride = packing_stride_for_bit_width::<Fr>(capacity.logical_len, bit_width)?;
    let setup_log = validity_required_dory_log(&capacity)?;

    let workload = PreparedWorkload {
        model_manifest,
        shapes,
        capacity,
        layout,
        setup_log,
        manifest_seconds,
        descriptor_seconds,
        descriptor,
        stride,
        physical_entries,
    };
    workload.report_metadata(arguments, in_memory, threads)?;
    Ok(workload)
}

impl PreparedWorkload {
    pub(super) fn materialized_padding_entries(&self) -> usize {
        self.layout.active_len - self.physical_entries
    }

    fn report_metadata(
        &self,
        arguments: &Arguments,
        in_memory: Option<&InMemoryModelInput>,
        threads: usize,
    ) -> Result<()> {
        let bit_width = self.capacity.bit_width;
        let storage_element_bytes = bit_width / 8;
        let storage_dtype = match (in_memory, self.model_manifest.as_ref()) {
            (Some(input), _) => input.storage_dtype,
            (_, Some(manifest)) => manifest.storage_dtype(),
            _ => "i8",
        };
        let layout = &self.layout;
        let stride = self.stride;
        let setup_log = self.setup_log;
        let physical_entries = self.physical_entries;
        let packed_field_entries = layout.active_len.div_ceil(stride);
        let packed_field_bytes = packed_field_entries
            .checked_mul(size_of::<Fr>())
            .context("packed field byte estimate overflowed")?;
        let eo_flat_entries_per_vector = layout.active_len.div_ceil(stride);
        let eo_flat_field_entries = eo_flat_entries_per_vector
            .checked_mul(2)
            .context("EO flat-vector entry estimate overflowed")?;
        let eo_flat_field_bytes = eo_flat_field_entries
            .checked_mul(size_of::<Fr>())
            .context("EO flat-vector byte estimate overflowed")?;
        let stored_shortint_entries = layout.active_len;
        let stored_shortint_bytes = stored_shortint_entries
            .checked_mul(storage_element_bytes)
            .context("stored witness byte estimate overflowed")?;

        if arguments.summary_only {
            return Ok(());
        }
        println!("output_mode=detailed");
        println!("experiment=parcomm-cargo-bench");
        println!("protocol=section6-capped16-packed-eo-active-prefix-dory");
        println!(
            "shape_validity_proof_enabled={}",
            arguments.shape_validity_proof
        );
        println!("backend=jolt-dory-bn254-cpu");
        println!("rayon_threads={threads}");
        println!("formal_thread_requirement=64");
        arguments.bounds.report();
        println!("bit_width={bit_width}");
        println!("storage_dtype={storage_dtype}");
        println!("storage_element_bytes={storage_element_bytes}");
        println!("kappa={stride}");
        println!("splitting_budget={}", DenseBvaDescriptor::SPLITTING_BUDGET);
        println!("required_dory_log={setup_log}");
        println!("canonical_dory_log={}", canonical_dory_log(setup_log));
        if arguments.show_private_input {
            self.report_private_source(arguments, in_memory, storage_element_bytes)?;
            println!("physical_entries={physical_entries}");
            println!("active_logical_entries={}", layout.active_len);
            println!("logical_entries={}", layout.logical_len);
            println!(
                "boundary_padding_shortint_entries={}",
                layout.active_len - physical_entries
            );
            println!(
                "final_padding_shortint_entries={}",
                layout.logical_len - layout.active_len
            );
            println!("stored_shortint_entries={stored_shortint_entries}");
            println!("stored_shortint_bytes={stored_shortint_bytes}");
            println!("bucket_count={}", layout.bucket_count);
            println!("estimated_packed_field_entries={packed_field_entries}");
            println!("estimated_packed_field_bytes={packed_field_bytes}");
            println!("estimated_eo_flat_vector_count=2");
            println!("estimated_eo_flat_entries_per_vector={eo_flat_entries_per_vector}");
            println!("estimated_eo_flat_field_entries={eo_flat_field_entries}");
            println!("estimated_eo_flat_field_bytes={eo_flat_field_bytes}");
            println!(
                "estimated_witness_plus_packed_bytes={}",
                stored_shortint_bytes
                    .checked_add(packed_field_bytes)
                    .context("combined memory estimate overflowed")?
            );
            println!(
                "estimated_witness_plus_eo_flat_bytes={}",
                stored_shortint_bytes
                    .checked_add(eo_flat_field_bytes)
                    .context("witness plus EO flat-vector estimate overflowed")?
            );
        }
        let manifest_seconds = self.manifest_seconds;
        let descriptor_seconds = self.descriptor_seconds;
        println!("manifest_seconds={manifest_seconds:.6}");
        println!("descriptor_seconds={descriptor_seconds:.6}");
        io::stdout().flush().context("flush experiment metadata")?;
        Ok(())
    }

    fn report_private_source(
        &self,
        arguments: &Arguments,
        in_memory: Option<&InMemoryModelInput>,
        storage_element_bytes: usize,
    ) -> Result<()> {
        match &arguments.workload {
            Workload::Homogeneous {
                matrix_count,
                rows,
                cols,
            } => {
                println!("family=homogeneous");
                println!("matrix_count={matrix_count}");
                println!("matrix_rows={rows}");
                println!("matrix_cols={cols}");
                println!("shape_formula={rows}x{cols} repeated");
                println!("input_kind=generated_i8");
            }
            Workload::Model(preset) => {
                println!("family=model");
                println!("model_preset={preset}");
                println!("matrix_count={}", self.descriptor.matrix_shapes().len());
                if let Some(input) = in_memory {
                    println!("input_kind=in_memory_safetensors_bva");
                    println!("source_checkpoint={}", input.source_path.display());
                    println!("bva_disk_materialized=false");
                    println!("streamed_bva_entries={}", input.active_entries);
                    println!(
                        "streamed_bva_bytes={}",
                        input
                            .active_entries
                            .checked_mul(storage_element_bytes)
                            .context("streamed BVA byte count overflowed")?
                    );
                    println!("native_i8_tensor_count={}", input.native_i8_tensor_count);
                    println!(
                        "converted_float_tensor_count={}",
                        input.converted_float_tensor_count
                    );
                    println!(
                        "bitcast_bf16_tensor_count={}",
                        input.bitcast_bf16_tensor_count
                    );
                } else {
                    let manifest = self
                        .model_manifest
                        .as_ref()
                        .expect("model preset has a validated manifest");
                    println!("input_kind=converted_bva");
                    println!("manifest_path={}", manifest.manifest_path().display());
                    println!("bva_path={}", manifest.bva_path().display());
                    println!("bva_size_bytes={}", manifest.bva_size_bytes());
                    println!("input_sha256_expected={}", manifest.expected_sha256());
                    println!("verify_input_hash={}", arguments.verify_input_hash);
                }
            }
        }
        Ok(())
    }
}

pub(super) fn load_input(
    arguments: &Arguments,
    in_memory: Option<InMemoryModelInput>,
    model_manifest: Option<ModelBvaManifest>,
    shapes: &[(usize, usize)],
) -> Result<(ExperimentSource, ModelBvaLoadProfile)> {
    let private_output = !arguments.summary_only && arguments.show_private_input;
    let loaded = match (in_memory, model_manifest) {
        (Some(input), None) => {
            let input_dtype = input.storage_dtype;
            let loaded = (input.loader)().with_context(|| {
                format!(
                    "stream {} directly into the in-memory BVA",
                    input.source_path.display()
                )
            })?;
            if private_output {
                println!("input_bytes_streamed={}", loaded.profile.bytes_streamed);
                println!("input_stream_sha256={}", loaded.profile.stream_sha256);
                println!("input_stream_complete=true");
                println!("bva_disk_materialized=false");
            }
            let source = match (input_dtype, loaded.source) {
                ("i8", LoadedInMemoryBva::I8(source)) => ExperimentSource::I8(source),
                ("i16", LoadedInMemoryBva::I16(source)) => ExperimentSource::I16(source),
                _ => bail!("streamed BVA type does not match its declared storage dtype"),
            };
            let profile = ModelBvaLoadProfile {
                allocation_seconds: loaded.profile.allocation_seconds,
                read_seconds: loaded.profile.stream_seconds,
                adopt_seconds: loaded.profile.adopt_seconds,
                total_seconds: loaded.profile.total_seconds,
                bytes_read: loaded.profile.bytes_streamed,
                ..Default::default()
            };
            (source, profile)
        }
        (None, Some(manifest)) => match manifest.storage_dtype() {
            "i8" => {
                let loaded = manifest.load_i8(arguments.verify_input_hash)?;
                if private_output {
                    println!("input_bytes_read={}", loaded.profile.bytes_read);
                    println!("input_sha256_verified={}", loaded.profile.sha256_verified);
                }
                (ExperimentSource::I8(loaded.bva), loaded.profile)
            }
            "i16" => {
                let loaded = manifest.load_i16(arguments.verify_input_hash)?;
                if private_output {
                    println!("input_bytes_read={}", loaded.profile.bytes_read);
                    println!("input_sha256_verified={}", loaded.profile.sha256_verified);
                }
                (ExperimentSource::I16(loaded.bva), loaded.profile)
            }
            dtype => bail!("unsupported native BVA storage dtype {dtype}"),
        },
        (None, None) => (
            ExperimentSource::I8(DenseMatrixBva::from_fn(shapes, |matrix, _, _| {
                matrix_value(matrix)
            })?),
            ModelBvaLoadProfile::default(),
        ),
        (Some(_), Some(_)) => unreachable!("model input has one source"),
    };
    Ok(loaded)
}

pub(super) fn matrix_value(matrix: usize) -> i8 {
    let magnitude = (matrix % 31 + 1) as i8;
    if matrix.is_multiple_of(2) {
        magnitude
    } else {
        -magnitude
    }
}

fn physical_entry_count(shapes: &[(usize, usize)]) -> Result<usize> {
    shapes.iter().try_fold(0_usize, |total, &(rows, cols)| {
        total
            .checked_add(rows.checked_mul(cols).context("matrix size overflowed")?)
            .context("total matrix size overflowed")
    })
}

fn deterministic_points(matrix: usize, shape: (usize, usize)) -> (Vec<Fr>, Vec<Fr>) {
    let left = (0..shape.0.next_power_of_two().ilog2() as usize)
        .map(|coordinate| Fr::from((matrix * 37 + coordinate * 11 + 2) as u64))
        .collect();
    let right = (0..shape.1.next_power_of_two().ilog2() as usize)
        .map(|coordinate| Fr::from((matrix * 41 + coordinate * 13 + 5) as u64))
        .collect();
    (left, right)
}

pub(super) fn claims_for_constant_matrices(
    shapes: &[(usize, usize)],
    point_log: usize,
) -> Result<Vec<Section6MatrixClaim<Fr>>> {
    shapes
        .iter()
        .enumerate()
        .map(|(matrix, &shape)| {
            let (left, right) = deterministic_points(matrix, shape);
            let value = constant_matrix_mle_evaluate(shape, matrix_value(matrix), &left, &right)?;
            Ok(Section6MatrixClaim::from_unpadded(
                point_log, &left, &right, value,
            )?)
        })
        .collect()
}

pub(super) fn claims_for_prepacked_matrices(
    source: &ExperimentSource,
    point_log: usize,
) -> Result<Vec<Section6MatrixClaim<Fr>>> {
    source
        .descriptor()
        .matrix_shapes()
        .iter()
        .enumerate()
        .map(|(matrix, &shape)| {
            let (left, right) = deterministic_points(matrix, shape);
            let value = source.matrix_mle_evaluate(matrix, &left, &right)?;
            Ok(Section6MatrixClaim::from_unpadded(
                point_log, &left, &right, value,
            )?)
        })
        .collect()
}
