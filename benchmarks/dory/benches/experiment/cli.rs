//! Parse the shared benchmark arguments before the timed run.
use std::{path::PathBuf, str::FromStr};

use anyhow::{bail, ensure, Context, Result};
use batch::model_bva::{default_model_data_root, ModelPreset};

use super::{
    support::{Bounds, CapacityOptions},
    Arguments, Workload,
};

pub(super) fn parse_arguments(
    arguments: impl IntoIterator<Item = String>,
) -> Result<Option<Arguments>> {
    let mut arguments = arguments.into_iter().collect::<Vec<_>>().into_iter();
    let Some(command) = arguments.next() else {
        print_help();
        bail!("missing workload")
    };
    if matches!(command.as_str(), "-h" | "--help" | "--bench") {
        print_help();
        return Ok(None);
    }
    let model = ModelPreset::from_str(&command).ok();
    let homogeneous = command == "homogeneous";
    ensure!(homogeneous || model.is_some(), "unknown workload {command}");

    let mut matrix_count = None;
    let mut rows = None;
    let mut cols = None;
    let mut model_data_dir = default_model_data_root();
    let mut manifest_override = None;
    let mut bva_override = None;
    let mut verify_input_hash = true;
    let mut target_log = None;
    let mut options = CapacityOptions::default();
    let mut show_private_input = false;
    let mut allow_non_64_threads = false;
    let mut shape_validity_proof = true;
    let mut summary_only = false;
    while let Some(argument) = arguments.next() {
        let value = |name: &str, arguments: &mut std::vec::IntoIter<String>| {
            arguments
                .next()
                .with_context(|| format!("missing value after {name}"))
        };
        match argument.as_str() {
            "--matrix-count" => {
                matrix_count = Some(value("--matrix-count", &mut arguments)?.parse()?)
            }
            "--rows" => rows = Some(value("--rows", &mut arguments)?.parse()?),
            "--cols" => cols = Some(value("--cols", &mut arguments)?.parse()?),
            "--model-data-dir" => {
                model_data_dir = PathBuf::from(value("--model-data-dir", &mut arguments)?)
            }
            "--manifest" => {
                manifest_override = Some(PathBuf::from(value("--manifest", &mut arguments)?))
            }
            "--bva" => bva_override = Some(PathBuf::from(value("--bva", &mut arguments)?)),
            "--target-log" => target_log = Some(value("--target-log", &mut arguments)?.parse()?),
            "--max-matrices" => {
                options.max_matrices = Some(value("--max-matrices", &mut arguments)?.parse()?)
            }
            "--max-buckets" => {
                options.max_buckets = Some(value("--max-buckets", &mut arguments)?.parse()?)
            }
            "--capacity-log" => {
                options.capacity_log = Some(value("--capacity-log", &mut arguments)?.parse()?)
            }
            "--point-width" => {
                options.point_width = Some(value("--point-width", &mut arguments)?.parse()?)
            }
            "--smoke-capacity" => options.smoke = true,
            "--show-private-input" => show_private_input = true,
            "--seed" => {
                // Legacy compatibility. Synthetic inputs are already deterministic.
                let _: u64 = value("--seed", &mut arguments)?.parse()?;
            }
            "--skip-input-hash" => verify_input_hash = false,
            "--verify-input-hash" => verify_input_hash = true,
            "--bench" => {
                // Cargo appends this marker even when the benchmark harness is disabled.
            }
            "--allow-non-64-threads" => allow_non_64_threads = true,
            "--shape-validity-proof" | "--shape-validity" => shape_validity_proof = true,
            "--skip-shape-validity-proof" => shape_validity_proof = false,
            "--summary-only" => summary_only = true,
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            _ => bail!("unknown argument {argument}; use --help for usage"),
        }
    }

    let workload = if homogeneous {
        let matrix_count = matrix_count.context("homogeneous requires --matrix-count")?;
        let rows = rows.context("homogeneous requires --rows")?;
        let cols = cols.context("homogeneous requires --cols")?;
        ensure!(matrix_count > 0 && rows > 0 && cols > 0);
        ensure!(
            manifest_override.is_none() && bva_override.is_none(),
            "homogeneous does not accept model artifact overrides"
        );
        Workload::Homogeneous {
            matrix_count,
            rows,
            cols,
        }
    } else {
        ensure!(
            matrix_count.is_none() && rows.is_none() && cols.is_none(),
            "model presets do not accept homogeneous shape flags"
        );
        Workload::Model(model.expect("a non-homogeneous command is a model preset"))
    };
    let bounds = options.resolve(model.map_or(Bounds::SMOKE, Bounds::for_model));
    Ok(Some(Arguments {
        workload,
        model_data_dir,
        manifest_override,
        bva_override,
        verify_input_hash,
        target_log,
        bounds,
        show_private_input,
        allow_non_64_threads,
        shape_validity_proof,
        summary_only,
    }))
}

fn print_help() {
    println!(
        "Usage:\n\
         RAYON_NUM_THREADS=64 cargo bench --bench dory_e2e -- \\\n           homogeneous --matrix-count N --rows R --cols C [OPTIONS]\n\
         RAYON_NUM_THREADS=64 cargo bench --bench dory_e2e -- \\\n           llama8b-i8|llama8b-i16|llama70b-i8|llama70b-i16 [OPTIONS]\n\
         \n\
         Detailed stage timings and proof-size components are printed by default.\n\
         \n\
         Options:\n\
           --model-data-dir PATH    Model-data root; defaults to workspace ../model-data\n\
           --manifest PATH          Override a model preset manifest\n\
           --bva PATH               Override the BVA named by the manifest\n\
           --target-log N           Assert the exact logical BVA domain\n\
           --max-matrices N         Public upper bound on matrix count\n\
           --max-buckets N          Public upper bound on bucket count\n\
           --capacity-log N         Public log2 BVA capacity\n\
           --point-width N          Public log2 maximum side length\n\
           --smoke-capacity         Use small public defaults for local fixtures\n\
           --show-private-input     Include private workload and input statistics\n\
           --seed N                 Accepted for compatibility, ignored for proving\n\
           --verify-input-hash      Verify model BVA SHA-256 (default)\n\
           --skip-input-hash        Skip only the model BVA SHA-256 pass\n\
           --allow-non-64-threads   Permit a local smoke run\n\
           --shape-validity-proof   Explicitly enable shape validity proving (default)\n\
           --skip-shape-validity-proof\n\
                                   Disable shape validity proving for a performance-only run\n\
           --summary-only           Hide detailed key=value metrics and retain Final results\n\
           -h, --help               Print this help"
    );
}
