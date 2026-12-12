use anyhow::{Result, anyhow, ensure};
use mikros_qafold::{FullPrime65521Ext8, ShortBaseField, koalabear::KoalaBearExt4};
use opening_gadgets::{
    hidden::{Capacity, Expected, Prior, Private, Salt},
    model_collection::PublicCommitment,
    model_wire::{Claim, Commitment, ModelField, ModelWitness, OpeningWitness},
};
use parcomm_repeated_r1cs_wrap::{additive_fri, collection::Collection, outer};
use serde::{Serialize, de::DeserializeOwned};
use std::{env, fs, io::Write, path::Path, time::Instant};

#[path = "../extension_plan.rs"]
mod extension_plan;

fn main() -> Result<()> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    match arguments.as_slice() {
        [action, field, capacity, packed, min_columns, max_terminal] if action == "plan-inner" => {
            let field: ModelField = serde_json::from_value(serde_json::Value::String(field.clone()))?;
            let capacity: Capacity = read(Path::new(capacity))?;
            capacity.validate()?;
            let plans = extension_plan::candidates(
                field, capacity.logical_log, packed.parse()?, min_columns.parse()?, max_terminal.parse()?,
            )?;
            println!("{}", serde_json::to_string(&plans)?);
        }
        [action, field, capacity, packed, interleave, switches] if action == "plan-merged" => {
            let field: ModelField = serde_json::from_value(serde_json::Value::String(field.clone()))?;
            let capacity: Capacity = read(Path::new(capacity))?;
            capacity.validate()?;
            let plan = extension_plan::merged(
                field, capacity.logical_log, packed.parse()?, interleave.parse()?, switches.parse()?,
            )?;
            println!("{}", serde_json::to_string(&plan)?);
        }
        [action, field, native, public, state, capacity] if action == "commit-hidden" => {
            let native: Commitment = read(Path::new(native))?;
            let capacity: Capacity = read(Path::new(capacity))?;
            let root_salt: Salt = rand::random();
            let shape_salt: Salt = rand::random();
            let field = match field.as_str() {
                "f65521-ext8" => ModelField::F65521Ext8,
                "koalabear-ext4" => ModelField::KoalaBearExt4,
                _ => return Err(anyhow!("unknown model field")),
            };
            let prior = Prior::commit(field, capacity, &native, &root_salt, &shape_salt)?;
            write_private(Path::new(state), &root_salt)?;
            write_private(
                &Path::new(state).with_file_name("private-shape-salt"),
                &shape_salt,
            )?;
            fs::File::create_new(public)?.write_all(&serde_json::to_vec(&prior)?)?;
        }
        [action, public, state, native, claims, expected] if action == "bind-hidden" => {
            let prior: Prior = canonical(Path::new(public))?;
            let native = read(Path::new(native))?;
            let private: Vec<Claim> = read(Path::new(claims))?;
            let (root, shape) = read_state(Path::new(state))?;
            let point: Salt = rand::random();
            let value: Salt = rand::random();
            let (_, record) =
                Private::bind(&prior, &native, &private, &root, [shape, point, value])?;
            write_private(
                &Path::new(claims).with_file_name("private-claims-salts"),
                &[point, value].concat(),
            )?;
            fs::File::create_new(expected)?.write_all(&serde_json::to_vec(&record)?)?;
        }
        [action, bundle, public, expected, output] if action == "wrap-outer" => {
            let start = Instant::now();
            let statement = outer::Statement::new(
                canonical(Path::new(public))?,
                canonical(Path::new(expected))?,
            )?;
            let bundle = Path::new(bundle);
            let opening = read_opening(bundle, &bundle.join("private-salt"))?;
            let read_time = start.elapsed();
            let wrapped = statement.wrap(opening)?;
            let run = wrapped.run;
            fs::File::create_new(output)?.write_all(&run.proof)?;
            let [hashes, products, sums] = wrapped.operations;
            let [hash_batches, product_batches, sum_batches] = wrapped.batches;
            let [logical, physical] = wrapped.ports;
            println!(
                "{}",
                serde_json::json!({
                    "backend":outer::BACKEND, "batch_logs":outer::BATCH_LOGS,
                    "verified":true, "zk":true, "proof_bytes":run.proof.len(),
                    "outer_pcs":"masked-additive-fri-ghash128", "fri_queries":additive_fri::QUERIES,
                    "fri_log_inverse_rate":additive_fri::LOG_RATE,
                    "control_shards":wrapped.control_shards,
                    "opening_queries_and_rows":wrapped.rounds,
                    "decide_levels":wrapped.rounds.len()-1,
                    "blake2s_compressions":hashes, "extension_products":products,
                    "modular_sums":sums, "hash_batches":hash_batches,
                    "product_batches":product_batches, "sum_batches":sum_batches,
                    "dot_blocks":wrapped.dot_blocks, "dot_batches":wrapped.dot_batches,
                    "logical_port_words":logical, "physical_port_words":physical,
                    "input_seconds":(read_time + wrapped.decode).as_secs_f64(),
                    "circuit_setup_seconds":wrapped.compile.as_secs_f64(),
                    "zk_setup_seconds":run.setup.as_secs_f64(),
                    "witness_seconds":run.witness.as_secs_f64(),
                    "zk_prover_seconds":run.prove.as_secs_f64(),
                    "wrapper_prover_seconds":(run.witness + run.prove).as_secs_f64(),
                    "in_process_verifier_seconds":run.verify.as_secs_f64(),
                })
            );
        }
        [action, public, expected, proof] if action == "verify-outer" => {
            let start = Instant::now();
            let statement = outer::Statement::new(
                canonical(Path::new(public))?,
                canonical(Path::new(expected))?,
            )?;
            let bytes = fs::read(proof)?;
            let proof_bytes = bytes.len();
            statement.check_frame(&bytes)?;
            let input = start.elapsed();
            let verifier = statement.verifier()?;
            let start = Instant::now();
            verifier.verify(bytes)?;
            let verify = start.elapsed();
            println!(
                "{}",
                serde_json::json!({
                    "backend":outer::BACKEND, "batch_logs":outer::BATCH_LOGS,
                    "verified":true, "zk":true, "proof_bytes":proof_bytes,
                    "outer_pcs":"masked-additive-fri-ghash128", "fri_queries":additive_fri::QUERIES,
                    "fri_log_inverse_rate":additive_fri::LOG_RATE,
                    "circuit_setup_seconds":verifier.compile.as_secs_f64(),
                    "zk_setup_seconds":verifier.setup.as_secs_f64(),
                    "input_seconds":input.as_secs_f64(),
                    "zk_verifier_seconds":verify.as_secs_f64(),
                    "independent_verifier_seconds":(input + verify).as_secs_f64(),
                    "verifier_including_compilation_seconds":
                        (input + verifier.compile + verifier.setup + verify).as_secs_f64(),
                })
            );
        }
        [action, bundle, public, expected, state, output] if action == "prove-hidden" => {
            let start = Instant::now();
            let prior: Prior = canonical(Path::new(public))?;
            let record: Expected = canonical(Path::new(expected))?;
            let outer::Opening {
                commitment: native,
                claims,
                root_salt,
                shape_salt,
                point_salt,
                value_salt,
                proof,
            } = read_opening(Path::new(bundle), Path::new(state))?;
            let (private, bound) = Private::bind(
                &prior,
                &native,
                &claims,
                &root_salt,
                [shape_salt, point_salt, value_salt],
            )?;
            ensure!(
                bound == record,
                "private claims differ from expected commitments"
            );
            let witness = ModelWitness::decode(prior.field, &prior.geometry()?, &claims, &proof)?;
            drop(proof);
            prove_statement(
                Statement::Hidden(&prior, &record),
                Some(&private),
                &native.roots[0],
                &root_salt,
                witness,
                Path::new(output),
                start.elapsed().as_secs_f64(),
            )?;
        }
        [action, public, expected, proof] if action == "verify-hidden" => {
            let start = Instant::now();
            let prior: Prior = canonical(Path::new(public))?;
            let record: Expected = canonical(Path::new(expected))?;
            let proof = fs::read(proof)?;
            let input_seconds = start.elapsed().as_secs_f64();
            let statement = Statement::Hidden(&prior, &record);
            match prior.field {
                ModelField::F65521Ext8 => {
                    verify::<FullPrime65521Ext8>(statement, proof, input_seconds)?
                }
                ModelField::KoalaBearExt4 => {
                    verify::<KoalaBearExt4>(statement, proof, input_seconds)?
                }
            }
        }
        [action, field, native, public, state] if action == "commit" => {
            let field = match field.as_str() {
                "f65521-ext8" => ModelField::F65521Ext8,
                "koalabear-ext4" => ModelField::KoalaBearExt4,
                _ => return Err(anyhow!("unknown model field")),
            };
            let native = read(Path::new(native))?;
            let salt: [u8; 32] = rand::random();
            let commitment = PublicCommitment::from_native(field, &native, &salt)?;
            write_private(Path::new(state), &salt)?;
            fs::File::create_new(public)?.write_all(&serde_json::to_vec_pretty(&commitment)?)?;
        }
        [action, bundle, public, claims, state, output] if action == "prove" => {
            prove(
                Path::new(bundle),
                Path::new(public),
                Path::new(claims),
                Path::new(state),
                Path::new(output),
            )?;
        }
        [action, public, claims, proof] if action == "verify" => {
            let start = Instant::now();
            let public: PublicCommitment = read(Path::new(public))?;
            let claims: Vec<Claim> = read(Path::new(claims))?;
            let proof = fs::read(proof)?;
            let input_seconds = start.elapsed().as_secs_f64();
            match public.field {
                ModelField::F65521Ext8 => verify::<FullPrime65521Ext8>(
                    Statement::Public(&public, &claims),
                    proof,
                    input_seconds,
                )?,
                ModelField::KoalaBearExt4 => verify::<KoalaBearExt4>(
                    Statement::Public(&public, &claims),
                    proof,
                    input_seconds,
                )?,
            }
        }
        _ => {
            return Err(anyhow!(
                "usage: model_zk plan-inner FIELD CAPACITY PACKED_LOG MIN_INTERLEAVE_LOG MAX_TERMINAL_LOG | plan-merged FIELD CAPACITY PACKED_LOG INTERLEAVE_LOG SWITCHES | wrap-outer BUNDLE PRIOR EXPECTED PROOF | verify-outer PRIOR EXPECTED PROOF | commit-hidden FIELD NATIVE PRIOR STATE CAPACITY | bind-hidden PRIOR STATE NATIVE PRIVATE_CLAIMS EXPECTED | prove-hidden BUNDLE PRIOR EXPECTED STATE OUTPUT_DIR | verify-hidden PRIOR EXPECTED PROOF. Legacy commit/prove/verify expose shapes, points and values."
            ));
        }
    }
    Ok(())
}

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_reader(fs::File::open(path)?)?)
}

fn read_opening(bundle: &Path, state: &Path) -> Result<outer::Opening> {
    let (root_salt, shape_salt) = read_state(state)?;
    let salts: [u8; 64] = fs::read(bundle.join("private-claims-salts"))?
        .try_into()
        .map_err(|_| anyhow!("invalid claim salts"))?;
    Ok(outer::Opening {
        commitment: read(&bundle.join("commitment.json"))?,
        claims: read(&bundle.join("claims.json"))?,
        root_salt,
        shape_salt,
        point_salt: salts[..32].try_into()?,
        value_salt: salts[32..].try_into()?,
        proof: fs::read(bundle.join("proof.bin"))?,
    })
}

fn canonical<T: DeserializeOwned + Serialize>(path: &Path) -> Result<T> {
    ensure!(fs::metadata(path)?.len() <= 2048, "oversize public record");
    let bytes = fs::read(path)?;
    let value = serde_json::from_slice(&bytes)?;
    ensure!(
        serde_json::to_vec(&value)? == bytes,
        "noncanonical public record"
    );
    Ok(value)
}

fn read_state(path: &Path) -> Result<(Salt, Salt)> {
    let salt = |p: &Path| {
        fs::read(p)?
            .try_into()
            .map_err(|_| anyhow!("invalid private commitment salt"))
    };
    Ok((
        salt(path)?,
        salt(&path.with_file_name("private-shape-salt"))?,
    ))
}

#[derive(Clone, Copy)]
enum Statement<'a> {
    Public(&'a PublicCommitment, &'a [Claim]),
    Hidden(&'a Prior, &'a Expected),
}
impl Statement<'_> {
    fn prepare<F: ShortBaseField<Extension = F>>(self) -> Result<Collection> {
        match self {
            Self::Public(prior, claims) => Collection::prepare::<F>(prior, claims),
            Self::Hidden(prior, expected) => Collection::prepare_hidden::<F>(prior, expected),
        }
    }
    fn backend(self) -> &'static str {
        match self {
            Self::Public(..) => "parcomm-v3-m4-joint-v1",
            Self::Hidden(..) => "parcomm-hidden-m4-v1",
        }
    }
}

fn write_private(path: &Path, contents: &[u8]) -> Result<()> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)?.write_all(contents)?;
    Ok(())
}

fn prove(bundle: &Path, public: &Path, claims: &Path, state: &Path, output: &Path) -> Result<()> {
    let start = Instant::now();
    let public: PublicCommitment = read(public)?;
    let claims: Vec<Claim> = read(claims)?;
    let native: Commitment = read(&bundle.join("commitment.json"))?;
    let salt: [u8; 32] = fs::read(state)?
        .try_into()
        .map_err(|_| anyhow!("incorrect private salt length"))?;
    ensure!(
        PublicCommitment::from_native(public.field, &native, &salt)? == public,
        "native opening does not match the published commitment"
    );
    let geometry = public.geometry(&claims)?;
    let witness = ModelWitness::decode(
        public.field,
        &geometry,
        &claims,
        &fs::read(bundle.join("proof.bin"))?,
    )?;
    let input_seconds = start.elapsed().as_secs_f64();
    prove_statement(
        Statement::Public(&public, &claims),
        None,
        &native.roots[0],
        &salt,
        witness,
        output,
        input_seconds,
    )
}

fn prove_statement(
    statement: Statement<'_>,
    private: Option<&Private>,
    root: &[u8; 32],
    salt: &Salt,
    witness: ModelWitness,
    output: &Path,
    input_seconds: f64,
) -> Result<()> {
    match witness {
        ModelWitness::F65521(witness) => prove_inner(
            statement,
            private,
            root,
            salt,
            witness,
            output,
            input_seconds,
        ),
        ModelWitness::KoalaBear(witness) => prove_inner(
            statement,
            private,
            root,
            salt,
            witness,
            output,
            input_seconds,
        ),
    }
}

fn prove_inner<F: ShortBaseField<Extension = F>>(
    statement: Statement<'_>,
    private: Option<&Private>,
    root: &[u8; 32],
    salt: &[u8; 32],
    witness: OpeningWitness<F>,
    output: &Path,
    input_seconds: f64,
) -> Result<()> {
    let start = Instant::now();
    let circuit = statement.prepare::<F>()?;
    let circuit_setup_seconds = start.elapsed().as_secs_f64();
    let [hashes, products] = circuit.counts();
    let [hash_batches, product_batches] = circuit.batch_counts();
    let [logical_ports, physical_ports] = circuit.port_counts();
    let [additions, sum_batches] = circuit.sum_counts();
    let rounds = circuit.rounds.clone();
    let control_shards = circuit.control_count();
    let run = match statement {
        Statement::Public(public, _) => circuit.prove(public, root, salt, &witness)?,
        Statement::Hidden(..) => circuit.prove_hidden(
            private.ok_or_else(|| anyhow!("missing private metadata"))?,
            root,
            salt,
            &witness,
        )?,
    };
    let witness_seconds = run.witness.as_secs_f64();
    fs::create_dir(output)?;
    fs::write(output.join("proof.bin"), &run.proof)?;
    let metrics = serde_json::json!({
        "zk": true, "verified": true, "proof_bytes": run.proof.len(),
        "control_shards":control_shards, "backend":statement.backend(),"opening_queries_and_rows":rounds,"decide_levels":rounds.len()-1,
        "blake2s_compressions":hashes, "extension_products":products,
        "hash_batches":hash_batches, "product_batches":product_batches,
        "logical_port_words":logical_ports, "physical_port_words":physical_ports,
        "modular_sums":additions, "sum_batches":sum_batches,
        "input_seconds": input_seconds, "circuit_setup_seconds": circuit_setup_seconds,
        "witness_seconds": witness_seconds, "zk_setup_seconds": run.setup.as_secs_f64(),
        "zk_prover_seconds": run.prove.as_secs_f64(),
        "wrapper_prover_seconds": witness_seconds + run.prove.as_secs_f64(),
        "in_process_verifier_seconds": run.verify.as_secs_f64(),
    });
    fs::write(
        output.join("metrics.json"),
        serde_json::to_vec_pretty(&metrics)?,
    )?;
    println!("{metrics}");
    Ok(())
}

fn verify<F: ShortBaseField<Extension = F>>(
    statement: Statement<'_>,
    bytes: Vec<u8>,
    input_seconds: f64,
) -> Result<()> {
    let start = Instant::now();
    let circuit = statement.prepare::<F>()?;
    let circuit_setup_seconds = start.elapsed().as_secs_f64();
    let proof_bytes = bytes.len();
    let (setup, verify) = circuit.verify(bytes)?;
    let zk_setup_seconds = setup.as_secs_f64();
    println!(
        "{}",
        serde_json::json!({
            "verified": true, "zk": true, "proof_bytes": proof_bytes, "backend":statement.backend(),
            "circuit_setup_seconds": circuit_setup_seconds, "zk_setup_seconds": zk_setup_seconds,
            "zk_verifier_seconds": verify.as_secs_f64(),
            "input_seconds": input_seconds,
            "independent_verifier_seconds": input_seconds + verify.as_secs_f64(),
            "verifier_including_compilation_seconds": input_seconds + circuit_setup_seconds + zk_setup_seconds + verify.as_secs_f64(),
        })
    );
    Ok(())
}
