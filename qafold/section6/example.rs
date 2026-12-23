// Private native Section 6 benchmark. This bundle contains plaintext
// witnesses and openings. It must never be published as a ZK proof.
use pc::{
    Commitment, Config, HiddenCapacity, Parameters, Result,
    field::{B, F, ShortBaseField, ShortFieldElement},
    layout::Shape,
    section6::{Certificate, Model, Opening, RegistrationOpening, Salts},
    tbv::{self, Claim},
    transcript::Transcript,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read},
    path::Path,
    time::Instant,
};

const SCOPE: &str = "private Section 6 native benchmark, no ZK wrapper";

fn read_json<T: serde::de::DeserializeOwned>(path: impl AsRef<Path>) -> Result<T> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

// T is inferred from the native backend (signed i8 or little-endian i16).
// Read directly into compact storage without retaining a second model copy.
fn read_stream<T: TryFrom<i16>>(path: &str, desc: &Value, active: usize) -> Result<Vec<T>> {
    let width = size_of::<T>();
    if desc["storage_dtype"] != if width == 1 { "i8" } else { "i16" }
        || desc["stream_bytes"].as_u64() != Some((active * width) as u64)
        || desc["layout"]["logical_entries"].as_u64() != Some(active.next_power_of_two() as u64)
    {
        return Err("native BVA stream description mismatch".into());
    }
    let mut reader: Box<dyn Read> = if path == "-" {
        Box::new(io::stdin().lock())
    } else {
        Box::new(fs::File::open(path)?)
    };
    let mut values = Vec::with_capacity(active);
    let mut buffer = vec![0; 1 << 20];
    while values.len() < active {
        let bytes = buffer.len().min((active - values.len()) * width);
        reader.read_exact(&mut buffer[..bytes])?;
        for word in buffer[..bytes].chunks_exact(width) {
            let signed = if width == 1 {
                i16::from(word[0] as i8)
            } else {
                i16::from_le_bytes([word[0], word[1]])
            };
            values.push(T::try_from(signed).map_err(|_| "invalid BVA scalar")?);
        }
    }
    if reader.read(&mut [0])? != 0 {
        return Err("excess BVA bytes".into());
    }
    Ok(values)
}

// The expected statement and claims must be supplied independently of the
// opening. Verification never needs the BVA stream or prover's live state.
fn verify(dir: &Path) -> Result<()> {
    let statement: Commitment = read_json(dir.join("commitment.json"))?;
    let claims: Vec<Claim> = read_json(dir.join("claims.json"))?;
    let capacity: HiddenCapacity = read_json(dir.join("capacity.json"))?;
    let start = Instant::now();
    let pp = Parameters::new_hidden(&statement.shapes, statement.config.clone(), capacity)?;
    let setup = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let certificate: Certificate = read_json(dir.join("certificate.json"))?;
    let model = Model::restore(pp, capacity, statement, certificate)?;
    let restore = start.elapsed().as_secs_f64() - model.aux_setup_seconds();
    let start = Instant::now();
    let registration = RegistrationOpening::from_bytes(&fs::read(dir.join("registration.bin"))?)?;
    let reg_public: Value = read_json(dir.join("registration_public.json"))?;
    if model.registration_statement()? != reg_public {
        return Err("registration statement does not match model".into());
    }
    model.verify_registration(&registration)?;
    let opening = Opening::from_bytes(&fs::read(dir.join("opening.bin"))?)?;
    let expected = model.bind_claims(&claims, opening.claim_salts())?;
    let public: Value = read_json(dir.join("public.json"))?;
    let mut trusted: Value = read_json(dir.join("prior.json"))?;
    let inputs: Value = read_json(dir.join("expected.json"))?;
    if inputs != serde_json::to_value(expected)? {
        return Err("unexpected claim commitments".into());
    }
    let fields = trusted.as_object_mut().ok_or("invalid prior record")?;
    if fields
        .insert("points".into(), inputs["points"].clone())
        .is_some()
        || fields
            .insert("values".into(), inputs["values"].clone())
            .is_some()
        || trusted != public
        || model.public_statement(&expected) != public
    {
        return Err("public statement does not match model and claims".into());
    }
    let profile = model.verify_bound(&expected, &opening)?;
    let record = json!({
        "scope": SCOPE, "verified": true, "threads": rayon::current_num_threads(),
        "setup_seconds": setup + model.aux_setup_seconds(), "aux_setup_seconds": model.aux_setup_seconds(), "restore_with_read_seconds": restore,
        "verify_with_read_decode_seconds": start.elapsed().as_secs_f64(), "profile": profile,
    });
    println!("{record}");
    Ok(())
}

fn main() -> Result<()> {
    run(std::env::args().skip(1))
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let action = args.next().unwrap_or_default();
    if matches!(action.as_str(), "" | "help" | "--help") {
        println!("{SCOPE}. Keep the entire output directory private. Set RAYON_NUM_THREADS for each process.
section6 demo [--reuse-model PRIVATE_DIR | --aux-interleave-log LOG] [--native-tree-cache-mib MIB] --output NEW_DIR
section6 prove --description JSON --hidden-capacity JSON --input BVA_OR_- [--config JSON] [--aux-interleave-log LOG] [--native-tree-cache-mib MIB] --output NEW_DIR
section6 verify --output DIR");
        return Ok(());
    }
    let mut options = BTreeMap::new();
    while let Some(key) = args.next() {
        if options
            .insert(key, args.next().ok_or("missing option value")?)
            .is_some()
        {
            return Err("duplicate option".into());
        }
    }
    let output = options.remove("--output").ok_or("missing --output")?;
    let dir = Path::new(&output);
    let aux_log = if action == "verify" {
        None
    } else {
        options
            .remove("--aux-interleave-log")
            .map(|v| v.parse::<usize>())
            .transpose()?
    };
    let tree_limit = if action == "verify" {
        None
    } else {
        options
            .remove("--native-tree-cache-mib")
            .map(|v| v.parse::<usize>())
            .transpose()?
            .map(|mib| mib.checked_mul(1 << 20).ok_or("tree cache limit overflow"))
            .transpose()?
    };
    let reuse = if action == "demo" && aux_log.is_none() {
        options
            .remove("--reuse-model")
            .map(std::path::PathBuf::from)
    } else {
        None
    };
    let (shapes, capacity, input) = match action.as_str() {
        "verify" if options.is_empty() => return verify(dir),
        "demo" if options.is_empty() => (
            vec![Shape { rows: 47, cols: 3 }, Shape { rows: 64, cols: 4 }],
            HiddenCapacity {
                slots: 4,
                dimension_log: 6,
                logical_log: 10,
                max_entries: 900,
            },
            None,
        ),
        "prove" => {
            let desc: Value = read_json(
                options
                    .remove("--description")
                    .ok_or("missing --description")?,
            )?;
            if desc["format"] != "parcomm-dense-bva-stream-description" {
                return Err("expected a dense BVA stream description".into());
            }
            let pairs: Vec<[usize; 2]> = serde_json::from_value(desc["shapes"].clone())?;
            let shapes = pairs
                .into_iter()
                .map(|[rows, cols]| Shape { rows, cols })
                .collect();
            let capacity = read_json(
                options
                    .remove("--hidden-capacity")
                    .ok_or("missing --hidden-capacity")?,
            )?;
            let path = options.remove("--input").ok_or("missing --input")?;
            (shapes, capacity, Some((path, desc)))
        }
        _ => return Err("invalid action or options, see --help".into()),
    };
    let config: Config = if let Some(path) = options.remove("--config") {
        read_json(path)?
    } else {
        let packed = B::EXTENSION_DEGREE.ilog2() as usize;
        let log = capacity.logical_log;
        let interleave_log = if action == "demo" {
            1
        } else {
            (log.saturating_sub(packed + 1) / 3).clamp(1, 7)
        };
        Config {
            interleave_log,
            merged_switches: 2,
            terminal_log: log.saturating_sub(packed + 3 * interleave_log),
            ..Config::default()
        }
    };
    if !options.is_empty() {
        return Err("unknown option".into());
    }
    // Refuse to reuse a directory that could contain stale private records.
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)?;
    let start = Instant::now();
    let pp = Parameters::new_hidden(&shapes, config, capacity)?;
    let setup = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let values = if let Some((path, desc)) = input {
        read_stream(&path, &desc, pp.layout.active)?
    } else {
        let matrices = shapes
            .iter()
            .enumerate()
            .map(|(index, shape)| {
                (0..shape.rows * shape.cols)
                    .map(|i| (i * 73 + index * 19) as _)
                    .collect()
            })
            .collect::<Vec<_>>();
        pp.layout.encode(&matrices)?
    };
    let input_seconds = start.elapsed().as_secs_f64();
    let layout = pp.layout.clone();
    let start = Instant::now();
    let (committed, retained) = match tree_limit {
        Some(limit) => {
            let mut state = pp.commit(values)?;
            let bytes = state.retain_native_tree_bytes(limit)?;
            (state, bytes)
        }
        None => (pp.commit_recomputed(values)?, 0),
    };
    let statement = committed.statement.clone();
    let commit = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let (model, certificate) = if let Some(src) = &reuse {
        let cert: Certificate = read_json(src.join("certificate.json"))?;
        let model = Model::restore(pp, capacity, statement.clone(), cert.clone())?;
        (model, cert)
    } else {
        Model::issue_with_interleave(pp, capacity, statement.clone(), Salts::random(), aux_log)?
    };
    let issue = start.elapsed().as_secs_f64() - model.aux_setup_seconds();
    let reg_start = Instant::now();
    let registration = if let Some(src) = &reuse {
        let reg = RegistrationOpening::from_bytes(&fs::read(src.join("registration.bin"))?)?;
        model.verify_registration(&reg)?;
        reg
    } else {
        model.prove_registration()?
    };
    let reg_wire = registration.to_bytes()?;
    // Rechecking a cached registration is separate from proving a fresh one.
    let reg_seconds = reg_start.elapsed().as_secs_f64();
    let (reg_prove, reg_reuse) = if reuse.is_some() {
        (0.0, reg_seconds)
    } else {
        (reg_seconds, 0.0)
    };
    let (reg_public, reg_private) = model.registration_records(&registration)?;
    let start = Instant::now();
    let mut t = Transcript::new();
    t.object(b"parcomm/section6/benchmark-points", &statement)?;
    let mut boundary = [F::zero(), -F::one()].into_iter();
    let mut coordinate = |label: &[u8]| loop {
        if reuse.is_some() {
            if let Some(value) = boundary.next() {
                break value;
            }
        }
        let value = t.nonzero(label);
        if value != -F::one() {
            break value;
        }
    };
    let points = shapes
        .iter()
        .map(|shape| {
            (
                (0..shape.rows.next_power_of_two().ilog2())
                    .map(|_| coordinate(b"row"))
                    .collect(),
                (0..shape.cols.next_power_of_two().ilog2())
                    .map(|_| coordinate(b"col"))
                    .collect(),
            )
        })
        .collect::<Vec<_>>();
    let claims = tbv::evaluate_claims(&layout, committed.values(), &points)?;
    let claim_seconds = start.elapsed().as_secs_f64();
    // Simulate the application supplying trusted inputs independently of
    // the proof. This duplicate commitment is timed outside the prover.
    let start = Instant::now();
    let claim_salts = Salts::random();
    let expected = model.bind_claims(&claims, &claim_salts)?;
    let trusted = model.public_statement(&expected);
    let mut prior = trusted.clone();
    let fields = prior.as_object_mut().ok_or("invalid Section 6 statement")?;
    fields.remove("points");
    fields.remove("values");
    let expected_seconds = start.elapsed().as_secs_f64();
    fs::write(dir.join("prior.json"), serde_json::to_vec(&prior)?)?;
    fs::write(dir.join("expected.json"), serde_json::to_vec(&expected)?)?;
    let start = Instant::now();
    let (opening, profile) = model.prove(committed, &claims, claim_salts)?;
    let wire = opening.to_bytes()?;
    let prove = start.elapsed().as_secs_f64();
    let (public, private) = model.circuit_records(&opening);
    if trusted != public {
        return Err("opening does not match trusted inputs".into());
    }
    fs::write(dir.join("public.json"), serde_json::to_vec(&public)?)?;
    fs::write(dir.join("private.json"), serde_json::to_vec(&private)?)?;
    fs::write(dir.join("large.bin"), opening.large.to_bytes()?)?;
    fs::write(dir.join("small.bin"), &opening.small)?;
    let bounds = json!({
        "slots": capacity.slots, "dimension_log": capacity.dimension_log,
        "logical_log": capacity.logical_log, "max_entries": capacity.max_entries,
    });
    fs::write(dir.join("capacity.json"), serde_json::to_vec(&bounds)?)?;
    fs::write(dir.join("commitment.json"), serde_json::to_vec(&statement)?)?;
    fs::write(dir.join("claims.json"), serde_json::to_vec(&claims)?)?;
    fs::write(
        dir.join("certificate.json"),
        serde_json::to_vec(&certificate)?,
    )?;
    fs::write(
        dir.join("registration_public.json"),
        serde_json::to_vec(&reg_public)?,
    )?;
    fs::write(
        dir.join("registration_private.json"),
        serde_json::to_vec(&reg_private)?,
    )?;
    fs::write(dir.join("registration_small.bin"), &registration.small)?;
    fs::write(dir.join("registration.bin"), &reg_wire)?;
    fs::write(dir.join("opening.bin"), &wire)?;
    let record = json!({
        "scope": SCOPE, "threads": rayon::current_num_threads(), "setup_seconds": setup + model.aux_setup_seconds(), "aux_setup_seconds": model.aux_setup_seconds(),
        "input_seconds": input_seconds, "claim_generation_seconds": claim_seconds,
        "native_tree_cache_limit_bytes": tree_limit, "native_tree_cached_bytes": retained,
        "commit_seconds": commit, "certificate_issue_seconds": issue,
        "registration_prove_seconds": reg_prove,
        "registration_reuse_seconds": reg_reuse,
        "expected_inputs_seconds": expected_seconds, "registration_bytes": reg_wire.len(),
        "opening_with_serialization_seconds": prove, "total_prover_seconds": commit + issue + reg_prove + prove,
        "opening_bytes": wire.len(), "large_proof_bytes": opening.large.to_bytes()?.len(),
        "small_proof_bytes": opening.small.len(),"aux_interleave_log":public["aux_interleave_log"],"aux_pcs":"direct-rs-ligero","aux_code_switches":0, "profile": profile,
    });
    println!("{record}");
    Ok(())
}
