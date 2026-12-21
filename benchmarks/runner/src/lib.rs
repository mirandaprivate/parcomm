//! Short, single-run entry points for the two ParComm workspaces.
mod qafold;

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Backend {
    Dory,
    Qafold,
    Public,
}

const CASES: [&str; 4] = ["8b8", "8b16", "70b8", "70b16"];

fn selection(mut args: Vec<String>) -> Result<Vec<String>> {
    // Cargo appends --bench even with harness = false.
    if args.last().is_some_and(|s| s == "--bench") {
        args.pop();
    }
    match args.as_slice() {
        [] => Ok(vec!["smoke".into()]),
        [one] if one == "all" => Ok(CASES.map(String::from).into()),
        [one] if CASES.contains(&one.as_str()) || matches!(one.as_str(), "smoke" | "smoke16") => {
            Ok(args)
        }
        _ => bail!(
            "Expected one of smoke, 8b8, 8b16, 70b8, 70b16, all (QAFold also supports smoke16)"
        ),
    }
}

enum Input {
    Demo,
    Prepared(PathBuf),
    Checkpoint(PathBuf),
}

impl Input {
    fn find(root: &Path, key: &str, backends: &[Backend]) -> Result<Self> {
        if key == "smoke16" {
            ensure!(
                !backends.contains(&Backend::Dory),
                "Use cargo bench --bench qafold -- smoke16 for the KoalaBear example"
            );
            return Ok(Self::Demo);
        }
        if key == "smoke" {
            return Ok(Self::Demo);
        }
        let dir = root.join(key);
        if dir.is_dir() {
            for file in [
                Some(format!("model.bva.{}", dtype(key))),
                backends
                    .contains(&Backend::Dory)
                    .then(|| "model.manifest.json".into()),
                backends
                    .iter()
                    .any(|b| *b != Backend::Dory)
                    .then(|| "description.json".into()),
            ]
            .into_iter()
            .flatten()
            {
                let path = dir.join(file);
                ensure!(
                    path.is_file(),
                    "Incomplete prepared input: {}",
                    path.display()
                );
            }
            return Ok(Self::Prepared(dir));
        }
        let name = match key {
            "8b8" => "Llama-3.1-8B-W8A8",
            "8b16" => "Llama-3.1-8B-BF16",
            "70b8" => "Llama-3.1-70B-W8A8",
            "70b16" => "Llama-3.1-70B-BF16-community",
            _ => bail!("Unknown case {key}"),
        };
        let mut checkpoint = root.join(name);
        if key == "70b16" && !checkpoint.exists() && root.join("Llama-3.1-70B").is_dir() {
            checkpoint = root.join("Llama-3.1-70B");
        }
        ensure!(checkpoint.is_dir(),
            "Missing {key} input. Prepare {} or put the checkpoint in {}. Set PARCOMM_DATA to change the data root.",
            dir.display(), checkpoint.display());
        Ok(Self::Checkpoint(checkpoint))
    }
}

fn dtype(key: &str) -> &'static str {
    if key.ends_with("16") {
        "i16"
    } else {
        "i8"
    }
}

pub fn run(backends: &[Backend]) -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args
        .first()
        .is_some_and(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        println!(
            "cargo bench --bench <parcomm|dory|qafold|qafold_public> [-- 8b8|8b16|70b8|70b16|all]"
        );
        println!("Omit the case for a small example. QAFold also accepts smoke16.");
        println!("Model root: PARCOMM_DATA (default ../model-data). Outputs: runs/bench-*/");
        return Ok(());
    }
    let keys = selection(args)?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()?;
    env::set_current_dir(&root)?;
    let data = env::var_os("PARCOMM_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("../model-data"));
    // Catch missing inputs before spending hours on the first case of a suite.
    let inputs = keys
        .iter()
        .map(|k| Input::find(&data, k, backends))
        .collect::<Result<Vec<_>>>()?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let out = root
        .join("runs")
        .join(format!("bench-{stamp}-{}", std::process::id()));
    fs::create_dir_all(root.join("runs"))?;
    let mut private = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut private, 0o700);
    private.create(&out)?;
    println!("Private results: {}", out.display());
    for (key, input) in keys.iter().zip(inputs.iter()) {
        for &backend in backends {
            let label = match backend {
                Backend::Dory => "dory",
                Backend::Qafold => "qafold",
                Backend::Public => "qafold_public",
            };
            let dir = out.join(format!("{label}-{key}"));
            private.create(&dir)?;
            println!("Running {label} / {key}");
            let mut result = match backend {
                Backend::Dory => dory(&dir, key, input),
                _ => qafold::run(&dir, key, input, backend == Backend::Public),
            }
            .with_context(|| format!("See {}", dir.display()))?;
            result["case"] = json!(key);
            result["prover_threads"] = json!(threads(input, backend));
            println!("{result:#}");
            fs::write(
                dir.join("metrics.json"),
                serde_json::to_vec_pretty(&result)?,
            )?;
            fs::write(dir.join("status.txt"), "success\n")?;
        }
    }
    Ok(())
}

fn threads(input: &Input, backend: Backend) -> u32 {
    match (input, backend) {
        (Input::Demo, Backend::Dory) => 2,
        (Input::Demo, _) => 4,
        _ => 64,
    }
}

// The Cargo workspaces have separate lockfiles. Build first and measure
// only the executable selected by Cargo, never a stale file from target/deps.
fn build(dir: &Path, name: &str, alias: Option<&str>) -> Result<PathBuf> {
    let mut cmd = Command::new("rustup");
    cmd.arg("run").env_remove("CARGO_ENCODED_RUSTFLAGS");
    if let Some(alias) = alias {
        cmd.args(["1.97.1", "cargo", alias]);
        if env::var_os("RUSTFLAGS").is_none() {
            cmd.env("RUSTFLAGS", "-Ctarget-cpu=native");
        }
    } else {
        cmd.args([
            "nightly-2026-03-21",
            "cargo",
            "bench",
            "--locked",
            "-p",
            "parcomm-dory-bench",
            "--bench",
            name,
        ]);
    }
    let base = env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("build"));
    cmd.env(
        "CARGO_TARGET_DIR",
        base.join(if alias.is_some() { "qafold" } else { "jolt" }),
    );
    let errors = dir.join(format!("build-{name}.log"));
    println!("Building {name}");
    let output = cmd
        .args(["--no-run", "--message-format=json-render-diagnostics"])
        .stderr(fs::File::create(&errors)?)
        .output()?;
    ensure!(
        output.status.success(),
        "Build failed, see {}",
        errors.display()
    );
    for line in output
        .stdout
        .split(|b| *b == b'\n')
        .filter(|line| !line.is_empty())
    {
        let entry: Value = serde_json::from_slice(line)?;
        if entry["reason"] == "compiler-artifact" && entry["target"]["name"] == name {
            if let Some(path) = entry["executable"].as_str() {
                if name == "qafold_zk" {
                    ensure!(
                        entry["features"].as_array().is_some_and(|features| {
                            features.iter().any(|f| f == "preprocessed-wiring")
                        }),
                        "qafold_zk must use preprocessed-wiring"
                    );
                }
                return Ok(path.into());
            }
        }
    }
    bail!("Cargo did not report an executable for {name}")
}

fn execute(dir: &Path, stage: &str, cmd: &mut Command) -> Result<String> {
    println!("  {stage}");
    let log = dir.join(format!("{stage}.log"));
    let err = dir.join(format!("{stage}.err"));
    fs::write(dir.join(format!("{stage}.cmd")), format!("{cmd:?}\n"))?;
    let status = cmd
        .stdout(fs::File::create(&log)?)
        .stderr(fs::File::create(&err)?)
        .status()?;
    ensure!(
        status.success(),
        "{stage} failed ({status}), see {}",
        err.display()
    );
    Ok(fs::read_to_string(log)?)
}

fn dory(dir: &Path, key: &str, input: &Input) -> Result<Value> {
    let size = if key.starts_with("70") { "70" } else { "8" };
    let bits = &dtype(key)[1..];
    let name = match input {
        Input::Checkpoint(_) => format!("experiment_llama{size}B_{bits}bit"),
        _ => "dory_e2e".into(),
    };
    let mut cmd = Command::new(build(dir, &name, None)?);
    cmd.env(
        "RAYON_NUM_THREADS",
        threads(input, Backend::Dory).to_string(),
    );
    match input {
        Input::Demo => {
            cmd.args([
                "homogeneous",
                "--matrix-count",
                "2",
                "--rows",
                "31",
                "--cols",
                "37",
                "--allow-non-64-threads",
            ]);
        }
        Input::Prepared(data) => {
            cmd.arg(format!("llama{size}b-i{bits}"))
                .arg("--manifest")
                .arg(data.join("model.manifest.json"))
                .arg("--bva")
                .arg(data.join(format!("model.bva.i{bits}")));
        }
        Input::Checkpoint(path) => {
            cmd.arg("--input").arg(path);
        }
    }
    let log = execute(dir, "run", &mut cmd)?;
    for marker in [
        "verified_marker=SECTION6_E2E_VERIFIED",
        "shape_validity_proof_status=verified",
        "decoded_proof_verified=true",
    ] {
        ensure!(
            log.lines().any(|s| s == marker),
            "Missing {marker} in run.log"
        );
    }
    let metric = |key: &str| -> Result<f64> {
        let raw = log
            .lines()
            .rev()
            .find_map(|s| s.strip_prefix(key))
            .with_context(|| format!("Missing {key} in run.log"))?;
        let number: f64 = raw.parse()?;
        ensure!(
            number.is_finite() && number >= 0.,
            "Invalid {key} in run.log"
        );
        Ok(number)
    };
    Ok(json!({
        "backend": "ParComm(Dory)", "verified": true,
        "setup_s": metric("setup_seconds=")?, "commit_s": metric("commit_phase_seconds=")?,
        "open_s": metric("opening_prove_seconds=")?, "prover_s": metric("total_prover_seconds=")?,
        "proof_KiB": metric("opening_proof_size_bytes=")? / 1024.,
        "verifier_s": metric("opening_verify_seconds=")?, "peak_RSS_GiB": metric("peak_rss_kib=")? / 1048576.,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cargo_flag_does_not_select_a_model() {
        assert_eq!(selection(vec!["--bench".into()]).unwrap(), ["smoke"]);
        assert!(selection(vec!["8b".into(), "--bench".into()]).is_err());
        assert!(selection(vec!["8b8".into(), "70b8".into()]).is_err());
    }

    #[test]
    fn all_selects_each_case_once_in_paper_order() {
        let keys = selection(vec!["all".into(), "--bench".into()]).unwrap();
        assert_eq!(keys, ["8b8", "8b16", "70b8", "70b16"]);
        for key in keys {
            assert_eq!(
                selection(vec![key.clone(), "--bench".into()]).unwrap(),
                [key]
            );
        }
    }

    #[test]
    fn prepared_pair_requires_metadata_for_both_backends() -> Result<()> {
        let root = env::temp_dir().join(format!(
            "parcomm-test-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        let dir = root.join("8b16");
        fs::create_dir(&root)?;
        fs::create_dir(&dir)?;
        fs::write(dir.join("model.bva.i16"), [])?;
        fs::write(dir.join("model.manifest.json"), [])?;
        let pair = [Backend::Dory, Backend::Qafold];
        assert!(Input::find(&root, "8b16", &pair).is_err());
        assert!(Input::find(&root, "8b16", &[Backend::Dory]).is_ok());
        fs::write(dir.join("description.json"), [])?;
        assert!(matches!(
            Input::find(&root, "8b16", &pair)?,
            Input::Prepared(_)
        ));
        assert!(Input::find(&root, "70b16", &pair).is_err());
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
