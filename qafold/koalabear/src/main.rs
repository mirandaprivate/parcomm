use mikros_qafold::{ProtocolHash, Digest};
use parcomm_qafold_koalabear_8b::{
    layout::Shape,
    tbv,
    transcript::{Transcript, digest},
    *,
};
use rand::{RngCore, rngs::OsRng};
use serde_json::json;
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    time::Instant,
};

fn main() {
    if let Err(error) = run(std::env::args()) {
        eprintln!("parcomm-qafold: {error}");
        std::process::exit(1);
    }
}
fn option(args: &[String], name: &str) -> Result<Option<String>> {
    match args.iter().position(|arg| arg == name) {
        Some(index) => Ok(Some(
            args.get(index + 1).ok_or("missing option value")?.clone(),
        )),
        None => Ok(None),
    }
}
fn required(args: &[String], name: &str) -> Result<String> {
    option(args, name)?.ok_or_else(|| format!("missing {name}").into())
}
fn number(args: &[String], name: &str, default: usize) -> Result<usize> {
    Ok(match option(args, name)? {
        Some(value) => value.parse()?,
        None => default,
    })
}
fn write_json(path: impl AsRef<Path>, value: &impl serde::Serialize) -> Result<()> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}

fn create_private_output(output: &Path) -> Result<()> {
    if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut directory = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        directory.mode(0o700);
    }
    directory.create(output)?;
    Ok(())
}

fn zk_precommit(
    executable: &Path,
    output: &Path,
    statement: &Commitment,
    capacity: Option<&Path>,
) -> Result<Vec<u8>> {
    if statement.version != 3 {
        return Err("--zk-precommit requires a native v3 interleaved commitment".into());
    }
    let native = output.join("commitment.json");
    let public = output.join("zk-commitment.json");
    write_json(&native, statement)?;
    let action = if capacity.is_some() {
        "commit-hidden"
    } else {
        "commit"
    };
    let mut command = std::process::Command::new(executable);
    command
        .args([action, "koalabear-ext4"])
        .arg(&native)
        .arg(&public)
        .arg(output.join("private-salt"));
    if let Some(path) = capacity {
        command.arg(path);
    }
    let status = command.status()?;
    if !status.success() {
        return Err(format!("model_zk {action} failed: {status}").into());
    }
    if capacity.is_some() && fs::metadata(output.join("private-salt"))?.len() != 32 {
        return Err("invalid hidden commitment state".into());
    }
    Ok(fs::read(public)?)
}

fn bind_hidden(
    executable: &Path,
    output: &Path,
    prior: &[u8],
    claims: &[tbv::Claim],
) -> Result<Vec<u8>> {
    let public = output.join("zk-commitment.json");
    let expected = output.join("zk-claims.json");
    let private = output.join("claims.json");
    let state = output.join("private-salt");
    write_json(&private, &claims)?;
    let status = std::process::Command::new(executable)
        .arg("bind-hidden")
        .arg(&public)
        .arg(&state)
        .arg(output.join("commitment.json"))
        .arg(&private)
        .arg(&expected)
        .status()?;
    if !status.success() {
        return Err(format!("model_zk bind-hidden failed: {status}").into());
    }
    if fs::read(public)? != prior || fs::metadata(state)?.len() != 32 {
        return Err("hidden precommitment changed during binding".into());
    }
    Ok(fs::read(expected)?)
}

type Point = (Vec<field::F>, Vec<field::F>);

fn read_private_points(path: &Path, layout: &layout::Layout) -> Result<Vec<Point>> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct PointRecord {
        row: Vec<field::Scalar>,
        col: Vec<field::Scalar>,
        value: field::Scalar,
    }
    let records: Vec<PointRecord> = serde_json::from_reader(fs::File::open(path)?)?;
    let claims = records
        .into_iter()
        .map(|record| tbv::Claim {
            row: record.row,
            col: record.col,
            value: record.value,
        })
        .collect::<Vec<_>>();
    tbv::validate_claims(layout, &claims)?;
    claims
        .into_iter()
        .map(|claim| {
            if claim.value.0 != [0; 16] {
                return Err("private point value must be the zero placeholder".into());
            }
            Ok((
                claim
                    .row
                    .into_iter()
                    .map(field::Scalar::field)
                    .collect::<Result<_>>()?,
                claim
                    .col
                    .into_iter()
                    .map(field::Scalar::field)
                    .collect::<Result<_>>()?,
            ))
        })
        .collect()
}

fn draw_points(shapes: &[Shape], transcript: &mut Transcript) -> Vec<Point> {
    shapes
        .iter()
        .map(|shape| {
            (
                (0..shape.rows.next_power_of_two().ilog2())
                    .map(|_| transcript.challenge(b"row"))
                    .collect(),
                (0..shape.cols.next_power_of_two().ilog2())
                    .map(|_| transcript.challenge(b"col"))
                    .collect(),
            )
        })
        .collect()
}

pub fn run(arguments: impl Iterator<Item = String>) -> Result<()> {
    let workflow_start = Instant::now();
    let args = arguments.collect::<Vec<_>>();
    let command = args.get(1).map(String::as_str).unwrap_or("help");
    if command == "help" || command == "--help" {
        println!(
            "parcomm-qafold demo --output DIR [--threads N] [--interleave-log 1..7 (default 7); 0 selects legacy --chunk-log 10..30] [--packed-log 1..6] [--terminal-log 0..16]\nparcomm-qafold prove --description JSON --input signed-i16-bva-or-- --output DIR [--threads N] [--interleave-log N] [--chunk-log N (legacy only)] [--packed-log N] [--terminal-log N] [--cache-mode cached|recompute|full-recompute] [--native-tree-cache-mib N (cached mode only; 0 discards the tree)]\nparcomm-qafold verify --output DIR [--threads 1]\nPublic shape/point/value protocol; KoalaBear/KoalaBear^4; signed-i16 only. Output must be a new directory for proving."
        );
        println!(
            "On demo or prove, --zk-precommit ABSOLUTE_MODEL_ZK creates a salted v3 commitment before selecting benchmark points."
        );
        println!(
            "Add --hidden-capacity JSON [--private-points JSON] to generate a PRIVATE native witness for the hidden wrapper. Only publish zk-commitment.json, zk-claims.json and the separate outer proof."
        );
        println!(
            "With --hidden-capacity, --merged-switches S (1 or 2, default 0 for legacy) requires terminal-log = logical-log - 2 - (S + 1) * interleave-log. Allowed terminal-log is 1..21 for S=1 and 1..16 for S=2."
        );
        return Ok(());
    }
    if !["demo", "prove", "verify"].contains(&command) {
        return Err("unknown command".into());
    }
    let allowed = [
        "--output",
        "--threads",
        "--chunk-log",
        "--interleave-log",
        "--packed-log",
        "--terminal-log",
        "--merged-switches",
        "--description",
        "--input",
        "--cache-mode",
        "--native-tree-cache-mib",
        "--zk-precommit",
        "--hidden-capacity",
        "--private-points",
    ];
    if (args.len() - 2) % 2 != 0 {
        return Err("options must be --name value pairs".into());
    }
    for pair in args[2..].chunks_exact(2) {
        if !allowed.contains(&pair[0].as_str()) {
            return Err(format!("unknown option {}", pair[0]).into());
        }
    }
    let cache_mode = option(&args, "--cache-mode")?.unwrap_or_else(|| "cached".into());
    let tree_limit = if let Some(mib) = option(&args, "--native-tree-cache-mib")? {
        if command == "verify" || cache_mode != "cached"
            || args[2..].chunks_exact(2).filter(|p| p[0] == "--native-tree-cache-mib").count() > 1
        {
            return Err("--native-tree-cache-mib requires cached proving mode and a single budget".into());
        }
        Some(mib.parse::<usize>()?.checked_mul(1 << 20).ok_or("native tree budget overflow")?)
    } else {
        None
    };
    let precommit = option(&args, "--zk-precommit")?.map(PathBuf::from);
    let capacity_path = option(&args, "--hidden-capacity")?.map(PathBuf::from);
    let private_points = option(&args, "--private-points")?.map(PathBuf::from);
    let merged_switches = number(&args, "--merged-switches", 0)?;
    if merged_switches > 2 || args[2..].chunks_exact(2).filter(|p| p[0] == "--merged-switches").count() > 1 {
        return Err("expected at most one --merged-switches with value 0, 1 or 2".into());
    }
    if merged_switches != 0 && capacity_path.is_none() {
        return Err("--merged-switches 1 or 2 requires --hidden-capacity".into());
    }
    if capacity_path.is_some() && (precommit.is_none() || command == "verify") {
        return Err("--hidden-capacity requires --zk-precommit on demo or prove".into());
    }
    if private_points.is_some() && capacity_path.is_none() {
        return Err("--private-points requires --hidden-capacity".into());
    }
    if let Some(executable) = &precommit {
        if command == "verify" {
            return Err("--zk-precommit is only supported by demo and prove".into());
        }
        if !executable.is_absolute() || !executable.is_file() {
            return Err("--zk-precommit requires an absolute path to model_zk".into());
        }
    }
    let threads = number(&args, "--threads", if command == "verify" { 1 } else { 8 })?;
    if threads == 0 {
        return Err("threads must be positive".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let output = PathBuf::from(required(&args, "--output")?);
    if command == "verify" {
        // Clear any prior success before parsing or checking a different bundle.
        write_json(
            output.join("verification.json"),
            &json!({"verified":false,"status":"verification incomplete or rejected"}),
        )?;
        let statement: Commitment =
            serde_json::from_slice(&fs::read(output.join("commitment.json"))?)?;
        let claims: Vec<tbv::Claim> =
            serde_json::from_slice(&fs::read(output.join("claims.json"))?)?;
        let start = Instant::now();
        let parameters = Parameters::new(&statement.shapes, statement.config.clone())?;
        let setup_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let proof = Proof::from_bytes(&fs::read(output.join("proof.bin"))?)?;
        let profile = parameters.verify(&statement, &claims, &proof)?;
        let record = json!({"verified":true,"scope":"public-metadata ParComm complete flow","threads":threads,"setup_seconds":setup_seconds,"verification_with_read_decode_seconds":start.elapsed().as_secs_f64(),"profile":profile});
        write_json(output.join("verification.json"), &record)?;
        println!("{record}");
        return Ok(());
    }
    if output.exists() {
        return Err("output directory exists; choose a new run directory".into());
    }
    let config = Config {
        chunk_log: number(&args, "--chunk-log", 30)?,
        interleave_log: number(&args, "--interleave-log", 7)?,
        packed_log: number(&args, "--packed-log", 4)?,
        query_rf_bits: 100,
        terminal_log: number(&args, "--terminal-log", 10)?,
        merged_switches,
    };
    if tree_limit.is_some() && config.interleave_log == 0 {
        return Err("--native-tree-cache-mib requires an interleaved commitment".into());
    }
    if precommit.is_some() && config.interleave_log == 0 {
        return Err("--zk-precommit requires a native v3 interleaved commitment".into());
    }
    let shapes = if command == "demo" {
        vec![
            Shape { rows: 31, cols: 37 },
            Shape { rows: 65, cols: 17 },
            Shape { rows: 1, cols: 7 },
            Shape { rows: 9, cols: 1 },
        ]
    } else {
        let description: serde_json::Value =
            serde_json::from_slice(&fs::read(required(&args, "--description")?)?)?;
        if description["format"] != "parcomm-dense-bva-stream-description"
            || description["storage_dtype"] != "i16"
        {
            return Err("requires signed-i16 stream description".into());
        }
        let pairs: Vec<[usize; 2]> = serde_json::from_value(description["shapes"].clone())?;
        pairs
            .into_iter()
            .map(|[rows, cols]| Shape { rows, cols })
            .collect()
    };
    let start = Instant::now();
    let mut parameters = match &capacity_path {
        Some(path) => {
            let capacity = serde_json::from_reader(fs::File::open(path)?)?;
            Parameters::new_hidden(&shapes, config, capacity)?
        }
        None => Parameters::new(&shapes, config)?,
    };
    let setup_seconds = start.elapsed().as_secs_f64();
    eprintln!("stage=setup seconds={setup_seconds}");
    let start = Instant::now();
    let mut input_hash = ProtocolHash::new();
    let values = if command == "demo" {
        parameters.layout.encode(
            &shapes
                .iter()
                .enumerate()
                .map(|(index, shape)| {
                    (0..shape.rows * shape.cols)
                        .map(|entry| (entry * 73 + index * 19) as u16 as i16)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>(),
        )?
    } else {
        let description: serde_json::Value =
            serde_json::from_slice(&fs::read(required(&args, "--description")?)?)?;
        if description["stream_bytes"].as_u64() != Some(2 * parameters.layout.active as u64)
            || description["layout"]["logical_entries"].as_u64()
                != Some(parameters.layout.active.next_power_of_two() as u64)
        {
            return Err("converter/ParComm layout mismatch".into());
        }
        let input = required(&args, "--input")?;
        let mut reader: Box<dyn Read> = if input == "-" {
            Box::new(io::stdin().lock())
        } else {
            Box::new(fs::File::open(input)?)
        };
        let mut values = vec![0i16; parameters.layout.active];
        let mut buffer = vec![0u8; 8 * 1024 * 1024];
        for chunk in values.chunks_mut(buffer.len() / 2) {
            reader.read_exact(&mut buffer[..2 * chunk.len()])?;
            input_hash.update(&buffer[..2 * chunk.len()]);
            for (value, bytes) in chunk.iter_mut().zip(buffer.chunks_exact(2)) {
                *value = i16::from_le_bytes([bytes[0], bytes[1]]);
            }
        }
        let mut extra = [0u8; 1];
        if reader.read(&mut extra)? != 0 {
            return Err("excess BVA input".into());
        }
        values
    };
    let input_seconds = start.elapsed().as_secs_f64();
    eprintln!("stage=input seconds={input_seconds}");
    if precommit.is_some() {
        create_private_output(&output)?;
    } else {
        fs::create_dir_all(&output)?;
    }
    let start = Instant::now();
    let mut committed = match cache_mode.as_str() {
        "cached" => parameters.commit(values)?,
        "recompute" => parameters.commit_recomputed(values)?,
        "full-recompute" => parameters.commit_full_recomputed(values)?,
        _ => return Err("--cache-mode must be cached, recompute or full-recompute".into()),
    };
    let retained = tree_limit.map(|limit| committed.retain_native_tree_bytes(limit)).transpose()?;
    let commit_seconds = start.elapsed().as_secs_f64();
    if capacity_path.is_some() {
        println!("{}", json!({"stage":"committed","seconds":commit_seconds}));
    } else {
        println!(
            "{}",
            json!({"stage":"committed","seconds":commit_seconds,"buckets":parameters.layout.buckets.len(),"pcs_blocks":committed.statement.roots.len()})
        );
    }
    let statement = committed.statement.clone();
    let mut transcript = Transcript::new();
    let mut hidden_prior = None;
    let zk_commit_seconds = if let Some(executable) = &precommit {
        let start = Instant::now();
        let public = zk_precommit(executable, &output, &statement, capacity_path.as_deref())?;
        let seconds = start.elapsed().as_secs_f64();
        println!("{}", json!({"stage":"zk_precommit","seconds":seconds}));
        if capacity_path.is_some() {
            hidden_prior = Some(public);
        } else {
            transcript.bytes(b"benchmark-points-zk", &public);
        }
        Some(seconds)
    } else {
        None
    };
    let start = Instant::now();
    if zk_commit_seconds.is_none() {
        transcript.object(b"benchmark-points", &statement)?;
    }
    let points = if let Some(path) = &private_points {
        read_private_points(path, &parameters.layout)?
    } else {
        if let Some(prior) = &hidden_prior {
            // This secret is never serialized or reused as commitment randomness.
            let mut seed = [0u8; 32];
            OsRng.try_fill_bytes(&mut seed)?;
            transcript.bytes(b"hidden-benchmark-v1", prior);
            transcript.bytes(b"hidden-entropy-v1", &seed);
        }
        draw_points(&shapes, &mut transcript)
    };
    let claims = tbv::evaluate_claims(&parameters.layout, committed.values(), &points)?;
    let claims_seconds = start.elapsed().as_secs_f64();
    eprintln!("stage=claims seconds={claims_seconds}");
    let zk_bind_seconds = if let Some(prior) = hidden_prior {
        let start = Instant::now();
        let expected = bind_hidden(
            precommit.as_deref().ok_or("missing wrapper")?,
            &output,
            &prior,
            &claims,
        )?;
        parameters.bind_hidden_records(prior, expected)?;
        let seconds = start.elapsed().as_secs_f64();
        println!("{}", json!({"stage":"zk_bind","seconds":seconds}));
        Some(seconds)
    } else {
        None
    };
    let start = Instant::now();
    let (proof, profile) = parameters.prove(committed, &claims)?;
    let wire = proof.to_bytes()?;
    let opening_seconds = start.elapsed().as_secs_f64();
    if capacity_path.is_none() {
        write_json(output.join("commitment.json"), &statement)?;
        write_json(output.join("claims.json"), &claims)?;
    }
    fs::write(output.join("proof.bin"), &wire)?;
    let start = Instant::now();
    let decoded = Proof::from_bytes(&wire)?;
    let verifier = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let verification = verifier.install(|| parameters.verify(&statement, &claims, &decoded))?;
    let record = json!({"verified":true,"scope":"public-metadata ParComm complete flow","field":"KoalaBear/KoalaBear^4","prover_threads":threads,"verifier_threads":1,"setup_seconds":setup_seconds,"input_seconds":input_seconds,"claim_generation_seconds":claims_seconds,"cache_mode":cache_mode,"commit_seconds":commit_seconds,"opening_with_serialization_seconds":opening_seconds,"total_prover_seconds":commit_seconds+opening_seconds,"verify_decode_seconds":start.elapsed().as_secs_f64(),"workflow_wall_seconds":workflow_start.elapsed().as_secs_f64(),"input_stream_blake3":if command=="prove" {Some(format!("{:x}",input_hash.finalize()))} else {None},"proof_bytes":wire.len(),"root_bytes":32*statement.roots.len(),"pcs_layout":if statement.version == 3 { "whole-matrix-interleaved" } else { "legacy-chunked" },"interleave_columns":parameters.interleave_columns(),"public_commitment_json_bytes":serde_json::to_vec(&statement)?.len(),"proof_blake3":format!("{:x?}",digest(&wire)),"prover_profile":profile,"verifier_profile":verification,"matrix_count":shapes.len(),"bucket_count":parameters.layout.buckets.len(),"active_entries":parameters.layout.active,"logical_entries":parameters.layout.logical});
    let mut record = record;
    if let (Some(limit), Some(bytes)) = (tree_limit, retained) {
        record["native_tree_cache_limit_bytes"] = json!(limit);
        record["native_tree_cached_bytes"] = json!(bytes);
    }
    if let Some(seconds) = zk_commit_seconds {
        record["zk_commit_seconds"] = json!(seconds);
    }
    if let Some(seconds) = zk_bind_seconds {
        record["scope"] = json!("hidden collection native witness self-check");
        record["zk_bind_seconds"] = json!(seconds);
        record["total_prover_seconds"] = json!(
            commit_seconds
                + zk_commit_seconds.ok_or("missing precommitment")?
                + seconds
                + opening_seconds
        );
    }
    write_json(output.join("result.json"), &record)?;
    if capacity_path.is_some() {
        for key in [
            "active_entries",
            "matrix_count",
            "bucket_count",
            "input_stream_blake3",
            "public_commitment_json_bytes",
            "proof_blake3",
            "proof_bytes",
        ] {
            record.as_object_mut().unwrap().remove(key);
        }
    }
    println!("{record}");
    Ok(())
}
