use super::{build, dtype, execute, Input};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    process::{Command, Stdio},
};

const REGISTRATION_BACKEND: &str = "parcomm-section6-registration-wiring-v6";
const OPENING_BACKEND: &str = "parcomm-section6-joint-wiring-v6";

fn check_outer_record(record: &Value, backend: &str, bytes: u64) -> Result<()> {
    ensure!(
        record["backend"] == backend,
        "Expected {backend}, got {}",
        record["backend"]
    );
    ensure!(
        record["verified"] == true && record["zk"] == true && record["proof_bytes"] == bytes,
        "Invalid {backend} proof"
    );
    Ok(())
}

fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(
        &fs::read(path).with_context(|| path.display().to_string())?,
    )?)
}

fn seconds(record: &Value, name: &str) -> Result<f64> {
    record[name]
        .as_f64()
        .filter(|v| *v >= 0.)
        .with_context(|| format!("Invalid {name}"))
}

// The native total covers issuance and a fresh shape registration. The two
// wrapper times are added separately, after checking the native log.
fn native_commit_seconds(record: &Value, opening: f64) -> Result<f64> {
    let commit = seconds(record, "commit_seconds")?
        + seconds(record, "certificate_issue_seconds")?
        + seconds(record, "registration_prove_seconds")?;
    let reported = seconds(record, "total_prover_seconds")?;
    ensure!(
        (commit + opening - reported).abs() <= 1e-9,
        "Native prover total differs from commitment, issuance, registration and opening"
    );
    Ok(commit)
}

fn measured(dir: &Path, stage: &str, binary: &Path, threads: &str) -> Command {
    let mut cmd = Command::new("/usr/bin/time");
    cmd.args(["-f", "%M", "-o"])
        .arg(dir.join(format!("{stage}.rss-kib")))
        .arg(binary)
        .env("LC_ALL", "C")
        .env("RAYON_NUM_THREADS", threads)
        .env("PARCOMM_STREAM_MASK", "1")
        .env("PARCOMM_STREAM_CAP", "1")
        .env("PARCOMM_CUT_LOG", "14")
        .env("PARCOMM_OUTER_TREE_CACHE_BYTES", "268435456");
    cmd
}

fn rss(dir: &Path, stage: &str) -> Result<f64> {
    let kib: u64 = fs::read_to_string(dir.join(format!("{stage}.rss-kib")))?
        .trim()
        .parse()?;
    Ok(kib as f64 / 1048576.)
}

// The logical stream and the public capacity are different for 8B. Only the
// private description contains the shape and exact stream length.
fn native(
    dir: &Path,
    key: &str,
    input: &Input,
    public: bool,
    binary: &Path,
    threads: &str,
) -> Result<()> {
    let bundle = dir.join("private");
    let mut cmd = measured(dir, "native", binary, threads);
    cmd.arg(if matches!(input, Input::Demo) {
        "demo"
    } else {
        "prove"
    })
    .arg("--output")
    .arg(&bundle);
    if public {
        cmd.args([
            "--threads",
            threads,
            "--interleave-log",
            "7",
            "--cache-mode",
            "recompute",
        ]);
    }
    if matches!(input, Input::Demo) {
        if public {
            cmd.args(["--chunk-log", "10", "--packed-log", "4"]);
        }
        execute(dir, "native", &mut cmd)?;
        return Ok(());
    }

    let large = key.starts_with("70");
    let packed = if large { 6 } else { 4 };
    let family = if dtype(key) == "i8" {
        "llama-w8a8"
    } else {
        "llama-bf16"
    };
    let converter = |mode: &str, path: &Path| {
        let mut process = Command::new("python3");
        process
            .args(["preprocessing/modelconvert.py", mode, "--input"])
            .arg(path)
            .args(["--model-family", family, "--storage-dtype", dtype(key)]);
        process
    };
    let desc = match input {
        Input::Prepared(data) => data.join("description.json"),
        Input::Checkpoint(path) => {
            execute(dir, "description", &mut converter("describe-json", path))?;
            dir.join("description.log")
        }
        Input::Demo => unreachable!(),
    };
    let meta = read(&desc)?;
    ensure!(
        meta["model_family"] == family
            && meta["storage_dtype"] == dtype(key)
            && meta["layout"]["logical_entries"] == (1u64 << if large { 37 } else { 33 }),
        "Wrong model description for {key}"
    );
    cmd.arg("--description").arg(&desc);
    if public {
        cmd.args(["--chunk-log", "30", "--packed-log"])
            .arg(packed.to_string());
    } else {
        let capacities: Value =
            serde_json::from_str(include_str!("../../qafold_zk/model-capacities.json"))?;
        let (terminal, aux) = match key {
            "8b8" => (10, "7"),
            "8b16" => (11, "7"),
            "70b8" => (13, "8"),
            "70b16" => (14, "7"),
            _ => unreachable!(),
        };
        let config = json!({"chunk_log":30,"interleave_log":7,"packed_log":packed,
            "query_rf_bits":100,"terminal_log":terminal,"merged_switches":2});
        fs::write(
            dir.join("capacity.json"),
            serde_json::to_vec(&capacities[key])?,
        )?;
        fs::write(dir.join("config.json"), serde_json::to_vec(&config)?)?;
        cmd.arg("--hidden-capacity")
            .arg(dir.join("capacity.json"))
            .arg("--config")
            .arg(dir.join("config.json"))
            .args([
                "--aux-interleave-log",
                aux,
                "--native-tree-cache-mib",
                "1024",
            ]);
    }
    match input {
        Input::Prepared(data) => {
            let file = data.join(format!("model.bva.{}", dtype(key)));
            ensure!(
                meta["stream_bytes"] == file.metadata()?.len(),
                "Wrong BVA size for {key}"
            );
            execute(dir, "native", cmd.arg("--input").arg(file))?;
        }
        Input::Checkpoint(path) => {
            let mut producer = converter("stream", path)
                .stdout(Stdio::piped())
                .stderr(fs::File::create(dir.join("conversion.err"))?)
                .spawn()?;
            cmd.args(["--input", "-"])
                .stdin(producer.stdout.take().context("No checkpoint stream")?);
            let result = execute(dir, "native", &mut cmd);
            // Close the parent's pipe even on early failure before waiting for the converter.
            drop(cmd);
            let status = producer.wait()?;
            result?;
            ensure!(status.success(), "Conversion failed, see conversion.err");
        }
        Input::Demo => unreachable!(),
    }
    Ok(())
}

pub(super) fn run(dir: &Path, key: &str, input: &Input, public: bool) -> Result<Value> {
    let bits = &dtype(key)[1..];
    let mode = if public { "native" } else { "section6" };
    let binary = build(
        dir,
        &format!("qafold_{mode}_{bits}bit"),
        Some(&format!("qa{bits}-{mode}")),
    )?;
    let thread_count = super::threads(input, super::Backend::Qafold).to_string();
    let threads = thread_count.as_str();
    let inner = dir.join("private");
    let outer = if public {
        None
    } else {
        Some(build(dir, "qafold_zk", Some("qa-zk"))?)
    };
    native(dir, key, input, public, &binary, threads)?;
    if !public && !matches!(input, Input::Demo) {
        let statement = read(&inner.join("public.json"))?;
        ensure!(
            statement["config"] == read(&dir.join("config.json"))?
                && statement["capacity"] == read(&dir.join("capacity.json"))?
                && statement["aux_interleave_log"] == if key == "70b8" { 8 } else { 7 },
            "Public profile differs from the requested {key} parameters"
        );
    }
    let mut verify = Command::new(binary);
    verify
        .env("RAYON_NUM_THREADS", "1")
        .args(["verify", "--output"])
        .arg(&inner);
    if public {
        verify.args(["--threads", "1"]);
    }
    let checked = execute(dir, "native-verify", &mut verify)?;
    let check: Value = if public {
        read(&inner.join("verification.json"))?
    } else {
        serde_json::from_str(&checked)?
    };
    ensure!(check["verified"] == true, "Native verification failed");
    let record = if public {
        read(&inner.join("result.json"))?
    } else {
        read(&dir.join("native.log"))?
    };
    let mut open = seconds(&record, "opening_with_serialization_seconds")?;
    let mut commit = if public {
        seconds(&record, "commit_seconds")?
    } else {
        native_commit_seconds(&record, open)?
    };
    let mut setup = seconds(&record, "setup_seconds")?;
    let mut peak = rss(dir, "native")?;
    let (bytes, verify_s) = if let Some(binary) = outer {
        let mut bytes = 0;
        let mut verify_s = 0.;
        let application = dir.join("application");
        let out = dir.join("public");
        fs::create_dir(&application)?;
        fs::create_dir(&out)?;
        for name in ["prior.json", "expected.json"] {
            fs::copy(inner.join(name), application.join(name))?;
        }
        for (action, check, statement, file, backend) in [
            (
                "register",
                "verify-registration",
                "registration_public.json",
                "registration.bin",
                REGISTRATION_BACKEND,
            ),
            (
                "prove",
                "verify",
                "public.json",
                "opening.bin",
                OPENING_BACKEND,
            ),
        ] {
            let statement_path = out.join(statement);
            fs::copy(inner.join(statement), &statement_path)?;
            let proof = out.join(file);
            let mut cmd = measured(dir, action, &binary, threads);
            cmd.arg(action).arg(&statement_path).arg(&inner).arg(&proof);
            let p: Value = serde_json::from_str(&execute(dir, action, &mut cmd)?)?;
            peak = peak.max(rss(dir, action)?);
            let mut verifier = measured(dir, check, &binary, "1");
            verifier.arg(check).arg(&statement_path).arg(&proof);
            let v: Value = serde_json::from_str(&execute(dir, check, &mut verifier)?)?;
            let length = proof.metadata()?.len();
            for item in [&p, &v] {
                check_outer_record(item, backend, length)?;
                setup +=
                    seconds(item, "circuit_setup_seconds")? + seconds(item, "zk_setup_seconds")?;
            }
            let wrap = seconds(&p, "wrapper_prover_seconds")?;
            if action == "register" {
                commit += wrap;
            } else {
                open += wrap;
            }
            bytes += length;
            verify_s += seconds(&v, "independent_verifier_seconds")?;
        }
        // The extra joint check binds both proofs to the application's records.
        // It is not added to the two single-threaded reference timings.
        let mut joint = measured(dir, "verify-registered", &binary, "1");
        joint
            .arg("verify-registered")
            .arg(application.join("prior.json"))
            .arg(out.join("registration_public.json"))
            .arg(out.join("registration.bin"))
            .arg(application.join("expected.json"))
            .arg(out.join("opening.bin"));
        let result: Value = serde_json::from_str(&execute(dir, "verify-registered", &mut joint)?)?;
        ensure!(
            result["backend"] == OPENING_BACKEND
                && result["verified"] == true
                && result["registration_verified"] == true
                && result["registration_verifications"] == 1
                && result["zk"] == true
                && result["count"] == 1
                && result["openings"][0]["verified"] == true
                && result["openings"][0]["proof_bytes"]
                    == out.join("opening.bin").metadata()?.len(),
            "Joint verification failed"
        );
        (bytes, verify_s)
    } else {
        ensure!(
            record["verified"] == true
                && record["cache_mode"] == "recompute"
                && check["profile"]["native_openings"] == 1
                && check["profile"]["authenticated_roots"] == 1,
            "Unexpected public QAFold profile"
        );
        setup += seconds(&check, "setup_seconds")?;
        (
            record["proof_bytes"]
                .as_u64()
                .context("Missing proof size")?,
            seconds(&check, "verification_with_read_decode_seconds")?,
        )
    };
    let mut result = json!({
        "backend": if public {"ParComm(QAFold public)"} else {"ParComm(QAFold ZK)"},
        "verified":true,"setup_s":setup,"commit_s":commit,"open_s":open,"prover_s":commit+open,
        "proof_KiB":bytes as f64/1024.,"verifier_s":verify_s,"peak_RSS_GiB":peak,
    });
    if !public {
        result["registration_backend"] = json!(REGISTRATION_BACKEND);
        result["opening_backend"] = json!(OPENING_BACKEND);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_total_includes_new_registration_but_not_reuse_or_setup() {
        let mut record = json!({
            "commit_seconds": 1.0, "certificate_issue_seconds": 0.25,
            "registration_prove_seconds": 0.75, "registration_reuse_seconds": 0.0,
            "setup_seconds": 12.0, "total_prover_seconds": 5.0
        });
        assert_eq!(native_commit_seconds(&record, 3.0).unwrap(), 2.0);
        record["total_prover_seconds"] = json!(4.25);
        assert!(native_commit_seconds(&record, 3.0).is_err());
        record["registration_prove_seconds"] = json!(0.0);
        record["registration_reuse_seconds"] = json!(0.75);
        assert_eq!(native_commit_seconds(&record, 3.0).unwrap(), 1.25);
    }

    #[test]
    fn outer_stages_require_their_own_preprocessed_format() {
        for (backend, legacy, other) in [
            (
                REGISTRATION_BACKEND,
                "parcomm-section6-registration-v2",
                OPENING_BACKEND,
            ),
            (
                OPENING_BACKEND,
                "parcomm-section6-joint-v3",
                REGISTRATION_BACKEND,
            ),
        ] {
            let mut record = json!({
                "backend": backend, "verified": true, "zk": true, "proof_bytes": 100
            });
            assert!(check_outer_record(&record, backend, 100).is_ok());
            assert!(check_outer_record(&record, backend, 101).is_err());
            assert!(check_outer_record(&record, other, 100).is_err());
            for old in [
                legacy.to_owned(),
                backend.replace("-v6", "-v1"),
                backend.replace("-v6", "-v2"),
                backend.replace("-v6", "-v3"),
                backend.replace("-v6", "-v4"),
                backend.replace("-v6", "-v5"),
            ] {
                record["backend"] = json!(old);
                assert!(check_outer_record(&record, backend, 100).is_err());
            }
        }
    }
}
