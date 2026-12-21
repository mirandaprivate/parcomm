//! Single masked proof of Section 6 opening and commit-time shape-validity circuits.
//! The verifier obtains every public input independently of the proof file.
//! Both opening and registration setups depend only on fixed capacity/profile parameters.
use super::{Collection, RegistrationCollection, pack_public_words};
use crate::{additive_fri, native::Verifier};
use anyhow::{Result, ensure};
use mikros_qafold::{Digest, FullPrime65521Ext8, ProtocolHash, koalabear::KoalaBearExt4};
use opening_gadgets::{
    dispatch::DOT_TERMS,
    hidden::Capacity,
    model_wire::{Config, ModelField},
    section6::Statement,
    section6_shape::RegistrationStatement,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs::File, io::Write, path::Path, time::Instant};

mod format {
    pub const BACKEND: &str = "parcomm-section6-joint-wiring-v6";
    pub const DOMAIN: &[u8] = b"ParComm/Binary/section6/wiring/v6";
    pub const MAGIC: &[u8; 8] = b"PCS6WJ06";
    pub const REG_BACKEND: &str = "parcomm-section6-registration-wiring-v6";
    pub const REG_DOMAIN: &[u8] = b"ParComm/Binary/section6-reg/wiring/v6";
    pub const REG_MAGIC: &[u8; 8] = b"PCS6WR06";
}
use format::*;

const HEADER: usize = 8 + 32 + 8;

fn binding_with(domain: &[u8], magic: &[u8; 8], json_bytes: &[u8]) -> [u8; 32] {
    let mut h = ProtocolHash::new();
    h.update(domain);
    h.update(magic);
    h.update([2u8, 64, DOT_TERMS as u8]);
    h.update((additive_fri::LOG_RATE as u64).to_le_bytes());
    h.update((additive_fri::QUERIES as u64).to_le_bytes());
    h.update(json_bytes);
    h.finalize().into()
}

// These 32 bytes occupy the last four public words observed by the native
// verifier before the joint opening. The first four bind statement.commitments_digest().
fn binding(statement: &Statement) -> Result<[u8; 32]> {
    Ok(binding_with(DOMAIN, MAGIC, &serde_json::to_vec(statement)?))
}

fn reg_binding(statement: &RegistrationStatement) -> Result<[u8; 32]> {
    Ok(binding_with(
        REG_DOMAIN,
        REG_MAGIC,
        &serde_json::to_vec(statement)?,
    ))
}

fn same_opening_profile(a: &Statement, b: &Statement) -> bool {
    a.version == b.version
        && a.field == b.field
        && a.capacity == b.capacity
        && a.config == b.config
        && a.parameter_digest == b.parameter_digest
        && a.aux_parameters == b.aux_parameters
        && a.aux_interleave_log == b.aux_interleave_log
}

fn prepare(statement: &Statement, digest: [u8; 32]) -> Result<Collection> {
    match statement.field {
        ModelField::F65521Ext8 => {
            Collection::prepare_outer::<FullPrime65521Ext8>(statement, digest)
        }
        ModelField::KoalaBearExt4 => Collection::prepare_outer::<KoalaBearExt4>(statement, digest),
    }
}

fn prepare_registration(
    statement: &RegistrationStatement,
    digest: [u8; 32],
) -> Result<RegistrationCollection> {
    match statement.field {
        ModelField::F65521Ext8 => {
            RegistrationCollection::prepare_outer::<FullPrime65521Ext8>(statement, digest)
        }
        ModelField::KoalaBearExt4 => {
            RegistrationCollection::prepare_outer::<KoalaBearExt4>(statement, digest)
        }
    }
}

fn encode_with(magic: &[u8; 8], digest: &[u8; 32], body: &[u8]) -> Result<Vec<u8>> {
    ensure!(!body.is_empty(), "empty Section 6 proof");
    let mut frame = Vec::with_capacity(HEADER + body.len());
    frame.extend_from_slice(magic);
    frame.extend_from_slice(digest);
    frame.extend_from_slice(&u64::try_from(body.len())?.to_le_bytes());
    frame.extend_from_slice(body);
    Ok(frame)
}

fn decode_with(magic: &[u8; 8], digest: &[u8; 32], mut frame: Vec<u8>) -> Result<Vec<u8>> {
    ensure!(
        frame.len() > HEADER && frame.starts_with(magic),
        "invalid Section 6 proof frame"
    );
    ensure!(
        &frame[8..40] == digest,
        "Section 6 public statement mismatch"
    );
    let declared = u64::from_le_bytes(frame[40..HEADER].try_into()?);
    ensure!(
        usize::try_from(declared)? == frame.len() - HEADER,
        "Section 6 proof length mismatch"
    );
    frame.drain(..HEADER);
    Ok(frame)
}

fn encode(digest: &[u8; 32], body: &[u8]) -> Result<Vec<u8>> {
    encode_with(MAGIC, digest, body)
}

fn decode(digest: &[u8; 32], frame: Vec<u8>) -> Result<Vec<u8>> {
    decode_with(MAGIC, digest, frame)
}

fn report(statement: &Statement, proof_bytes: usize) -> Value {
    json!({
        "backend": BACKEND, "field": statement.field, "proof_bytes": proof_bytes,
        "verified": true, "zk": true, "reusable_setup": true,
        "aux_pcs": "direct-rs-ligero", "aux_interleave_log": statement.aux_interleave_log,
        "aux_code_switches": 0, "large_code_switches": statement.config.merged_switches,
        "outer_merkle_hash": additive_fri::HASH_NAME, "outer_fiat_shamir": additive_fri::HASH_NAME,
        "outer_pcs": "masked-additive-fri-ghash128", "fri_queries": additive_fri::QUERIES,
        "fri_log_inverse_rate": additive_fri::LOG_RATE,
    })
}

fn reg_report(statement: &RegistrationStatement, proof_bytes: usize) -> Value {
    json!({
        "backend": REG_BACKEND, "field": statement.field, "proof_bytes": proof_bytes,
        "verified": true, "zk": true, "reusable_setup": true,
        "aux_pcs": "direct-rs-ligero",
        "aux_interleave_log": statement.aux_interleave_log,
        "reg_interleave_log": statement.reg_interleave_log,
        "aux_code_switches": 0,
        "outer_merkle_hash": additive_fri::HASH_NAME, "outer_fiat_shamir": additive_fri::HASH_NAME,
        "outer_pcs": "masked-additive-fri-ghash128", "fri_queries": additive_fri::QUERIES,
        "fri_log_inverse_rate": additive_fri::LOG_RATE,
    })
}

pub fn prove(public: &Path, private_dir: &Path, proof: &Path) -> Result<Value> {
    let start = Instant::now();
    let statement: Statement = serde_json::from_slice(&std::fs::read(public)?)?;
    let digest = binding(&statement)?;
    let input = start.elapsed();
    let start = Instant::now();
    let collection = prepare(&statement, digest)?;
    let compile = start.elapsed();
    let [hashes, products] = collection.counts();
    let [hash_batches, product_batches] = collection.batch_counts();
    let [sums, sum_batches] = collection.sum_counts();
    let [dots, dot_batches] = collection.dot_counts();
    let [logical, physical] = collection.port_counts();
    let control_shards = collection.control_count();
    let rounds = collection.rounds.clone();
    let run = match statement.field {
        ModelField::F65521Ext8 => collection.prove_hidden::<FullPrime65521Ext8>(private_dir)?,
        ModelField::KoalaBearExt4 => collection.prove_hidden::<KoalaBearExt4>(private_dir)?,
    };
    let start = Instant::now();
    let frame = encode(&digest, &run.proof)?;
    let prove = run.prove + start.elapsed();
    File::create_new(proof)?.write_all(&frame)?;
    let mut result = report(&statement, frame.len());
    let stats = json!({
        "control_shards": control_shards, "opening_queries_and_rows": rounds,
        "blake3_compressions": hashes, "extension_products": products, "modular_sums": sums,
        "hash_batches": hash_batches, "product_batches": product_batches,
        "sum_batches": sum_batches, "dot_blocks": dots, "dot_batches": dot_batches,
        "logical_port_words": logical, "physical_port_words": physical,
        "input_seconds": input.as_secs_f64(),
        "circuit_setup_seconds": compile.as_secs_f64(), "zk_setup_seconds": run.setup.as_secs_f64(),
        "witness_seconds": run.witness.as_secs_f64(), "zk_prover_seconds": prove.as_secs_f64(),
        "wrapper_prover_seconds": (run.witness + prove).as_secs_f64(),
        "in_process_verifier_seconds": run.verify.as_secs_f64(),
    });
    result
        .as_object_mut()
        .unwrap()
        .extend(stats.as_object().unwrap().clone());
    Ok(result)
}

/// Check one opening in isolation. Use verify_registered to also enforce registration.
pub fn verify(public: &Path, proof: &Path) -> Result<Value> {
    let start = Instant::now();
    let statement: Statement = serde_json::from_slice(&std::fs::read(public)?)?;
    let digest = binding(&statement)?;
    let frame = std::fs::read(proof)?;
    let proof_bytes = frame.len();
    let body = decode(&digest, frame)?;
    let input = start.elapsed();
    let start = Instant::now();
    let collection = prepare(&statement, digest)?;
    let compile = start.elapsed();
    let start = Instant::now();
    let (verifier, words) = collection.into_verifier()?;
    let setup = start.elapsed();
    let start = Instant::now();
    verifier.verify_section6(&words, body)?;
    let verify = start.elapsed();
    let mut result = report(&statement, proof_bytes);
    result["input_seconds"] = json!(input.as_secs_f64());
    result["circuit_setup_seconds"] = json!(compile.as_secs_f64());
    result["zk_setup_seconds"] = json!(setup.as_secs_f64());
    result["zk_verifier_seconds"] = json!(verify.as_secs_f64());
    result["independent_verifier_seconds"] = json!((input + verify).as_secs_f64());
    result["verifier_including_compilation_seconds"] =
        json!((input + compile + setup + verify).as_secs_f64());
    Ok(result)
}

/// Compile and run ZK setup once, then prove multiple openings sharing the same capacity.
pub fn prove_batch(items: &[(&Path, &Path, &Path)]) -> Result<Value> {
    ensure!(!items.is_empty(), "empty prove-batch input");
    let first_stmt: Statement = serde_json::from_slice(&std::fs::read(items[0].0)?)?;
    let first_digest = binding(&first_stmt)?;
    let start = Instant::now();
    let collection = prepare(&first_stmt, first_digest)?;
    let compile = start.elapsed();
    let (session, setup) = collection.into_reusable()?;
    let mut records = Vec::with_capacity(items.len());
    for &(public, private_dir, proof_path) in items {
        let statement: Statement = serde_json::from_slice(&std::fs::read(public)?)?;
        ensure!(
            same_opening_profile(&first_stmt, &statement),
            "batch item has a different capacity or profile"
        );
        let digest = binding(&statement)?;
        let run = match statement.field {
            ModelField::F65521Ext8 => {
                session.prove_one::<FullPrime65521Ext8>(&statement, digest, private_dir)?
            }
            ModelField::KoalaBearExt4 => {
                session.prove_one::<KoalaBearExt4>(&statement, digest, private_dir)?
            }
        };
        let frame = encode(&digest, &run.proof)?;
        File::create_new(proof_path)?.write_all(&frame)?;
        records.push(json!({
            "proof_bytes": frame.len(),
            "witness_seconds": run.witness.as_secs_f64(),
            "zk_prover_seconds": run.prove.as_secs_f64(),
            "in_process_verifier_seconds": run.verify.as_secs_f64(),
        }));
    }
    Ok(json!({
        "backend": BACKEND,
        "field": first_stmt.field,
        "verified": true,
        "zk": true,
        "reused_setup": true,
        "count": items.len(),
        "circuit_setup_seconds": compile.as_secs_f64(),
        "zk_setup_seconds": setup.as_secs_f64(),
        "openings": records,
    }))
}

/// Compile and run verifier setup once, then verify multiple openings sharing the same capacity.
pub fn verify_batch(items: &[(&Path, &Path)]) -> Result<Value> {
    ensure!(!items.is_empty(), "empty verify-batch input");
    let first_stmt: Statement = serde_json::from_slice(&std::fs::read(items[0].0)?)?;
    let first_digest = binding(&first_stmt)?;
    let start = Instant::now();
    let collection = prepare(&first_stmt, first_digest)?;
    let compile = start.elapsed();
    let start = Instant::now();
    let (verifier, _) = collection.into_verifier()?;
    let setup = start.elapsed();
    let mut records = Vec::with_capacity(items.len());
    for &(public, proof_path) in items {
        let statement: Statement = serde_json::from_slice(&std::fs::read(public)?)?;
        ensure!(
            same_opening_profile(&first_stmt, &statement),
            "batch item has a different capacity or profile"
        );
        let digest = binding(&statement)?;
        let frame = std::fs::read(proof_path)?;
        let proof_bytes = frame.len();
        let body = decode(&digest, frame)?;
        let words = pack_public_words(&statement.commitments_digest(), &digest);
        let start = Instant::now();
        verifier.verify_section6(&words, body)?;
        let elapsed = start.elapsed();
        records.push(json!({
            "proof_bytes": proof_bytes,
            "zk_verifier_seconds": elapsed.as_secs_f64(),
        }));
    }
    Ok(json!({
        "backend": BACKEND,
        "field": first_stmt.field,
        "verified": true,
        "zk": true,
        "reused_setup": true,
        "count": items.len(),
        "circuit_setup_seconds": compile.as_secs_f64(),
        "zk_setup_seconds": setup.as_secs_f64(),
        "openings": records,
    }))
}

pub fn register(public: &Path, private_dir: &Path, proof: &Path) -> Result<Value> {
    let start = Instant::now();
    let statement: RegistrationStatement = serde_json::from_slice(&std::fs::read(public)?)?;
    let digest = reg_binding(&statement)?;
    let input = start.elapsed();
    let start = Instant::now();
    let collection = prepare_registration(&statement, digest)?;
    let compile = start.elapsed();
    let [hashes, products] = collection.counts();
    let [hash_batches, product_batches] = collection.batch_counts();
    let [sums, sum_batches] = collection.sum_counts();
    let [dots, dot_batches] = collection.dot_counts();
    let [logical, physical] = collection.port_counts();
    let control_shards = collection.control_count();
    let rounds = collection.rounds.clone();
    let run = match statement.field {
        ModelField::F65521Ext8 => {
            collection.prove_registration::<FullPrime65521Ext8>(private_dir)?
        }
        ModelField::KoalaBearExt4 => collection.prove_registration::<KoalaBearExt4>(private_dir)?,
    };
    let start = Instant::now();
    let frame = encode_with(REG_MAGIC, &digest, &run.proof)?;
    let prove = run.prove + start.elapsed();
    File::create_new(proof)?.write_all(&frame)?;
    let mut result = reg_report(&statement, frame.len());
    let stats = json!({
        "control_shards": control_shards, "opening_queries_and_rows": rounds,
        "blake3_compressions": hashes, "extension_products": products, "modular_sums": sums,
        "hash_batches": hash_batches, "product_batches": product_batches,
        "sum_batches": sum_batches, "dot_blocks": dots, "dot_batches": dot_batches,
        "logical_port_words": logical, "physical_port_words": physical,
        "input_seconds": input.as_secs_f64(),
        "circuit_setup_seconds": compile.as_secs_f64(), "zk_setup_seconds": run.setup.as_secs_f64(),
        "witness_seconds": run.witness.as_secs_f64(), "zk_prover_seconds": prove.as_secs_f64(),
        "wrapper_prover_seconds": (run.witness + prove).as_secs_f64(),
        "in_process_verifier_seconds": run.verify.as_secs_f64(),
    });
    result
        .as_object_mut()
        .unwrap()
        .extend(stats.as_object().unwrap().clone());
    Ok(result)
}

pub fn verify_registration(public: &Path, proof: &Path) -> Result<Value> {
    let start = Instant::now();
    let statement: RegistrationStatement = serde_json::from_slice(&std::fs::read(public)?)?;
    check_registration(&statement, std::fs::read(proof)?, start)
}

fn check_registration(
    statement: &RegistrationStatement,
    frame: Vec<u8>,
    start: Instant,
) -> Result<Value> {
    let digest = reg_binding(statement)?;
    let proof_bytes = frame.len();
    let body = decode_with(REG_MAGIC, &digest, frame)?;
    let input = start.elapsed();
    let start = Instant::now();
    let collection = prepare_registration(statement, digest)?;
    let compile = start.elapsed();
    let start = Instant::now();
    let (verifier, words) = collection.into_verifier()?;
    let setup = start.elapsed();
    let start = Instant::now();
    verifier.verify_section6(&words, body)?;
    let verify = start.elapsed();
    let mut result = reg_report(statement, proof_bytes);
    result["input_seconds"] = json!(input.as_secs_f64());
    result["circuit_setup_seconds"] = json!(compile.as_secs_f64());
    result["zk_setup_seconds"] = json!(setup.as_secs_f64());
    result["zk_verifier_seconds"] = json!(verify.as_secs_f64());
    result["independent_verifier_seconds"] = json!((input + verify).as_secs_f64());
    result["verifier_including_compilation_seconds"] =
        json!((input + compile + setup + verify).as_secs_f64());
    Ok(result)
}

/// Authenticate this record through the application before accepting any queries.
/// Its version is the opening protocol version. Registration has its own version.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrustedPrior {
    pub version: u32,
    pub field: ModelField,
    pub capacity: Capacity,
    pub config: Config,
    pub parameter_digest: [u8; 32],
    pub aux_parameters: [u8; 32],
    pub aux_interleave_log: usize,
    pub value_root: [u8; 32],
    pub shape_root: [u8; 32],
}

/// Independently authenticated commitments to the requested evaluation and result.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedClaims {
    pub points: [u8; 32],
    pub values: [u8; 32],
}

impl TrustedPrior {
    fn check_profile(&self, reg: &RegistrationStatement) -> Result<()> {
        ensure!(
            self.version == 3 && reg.version == 2,
            "unsupported Section 6 opening or registration version"
        );
        ensure!(
            self.shape_root == reg.shape_root,
            "registration does not match the trusted shape commitment"
        );
        ensure!(
            self.field == reg.field
                && self.capacity == reg.capacity
                && self.config == reg.config
                && self.parameter_digest == reg.parameter_digest
                && self.aux_parameters == reg.aux_parameters
                && self.aux_interleave_log == reg.aux_interleave_log,
            "registration does not match the trusted capacity or profile"
        );
        // prepare_registration derives the registration-only interleave and
        // parameter digest from this profile and checks both against reg.
        Ok(())
    }

    fn statement(&self, expected: &ExpectedClaims) -> Statement {
        Statement {
            version: self.version,
            field: self.field,
            capacity: self.capacity,
            config: self.config.clone(),
            parameter_digest: self.parameter_digest,
            aux_parameters: self.aux_parameters,
            aux_interleave_log: self.aux_interleave_log,
            value_root: self.value_root,
            shape_root: self.shape_root,
            points: expected.points,
            values: expected.values,
        }
    }
}

/// A checked, immutable model prior and a reusable online verifier. The
/// registration proof certifies the shape. The application pins both roots.
pub struct RegisteredVerifier {
    prior: TrustedPrior,
    online: Option<Verifier>,
}

impl RegisteredVerifier {
    pub fn new(
        prior: TrustedPrior,
        registration: &RegistrationStatement,
        registration_proof: Vec<u8>,
    ) -> Result<Self> {
        prior.check_profile(registration)?;
        check_registration(registration, registration_proof, Instant::now())?;
        Ok(Self {
            prior,
            online: None,
        })
    }

    /// Derive the entire opening statement locally, even on a cache hit.
    pub fn verify(&mut self, expected: &ExpectedClaims, proof: Vec<u8>) -> Result<()> {
        let statement = self.prior.statement(expected);
        let digest = binding(&statement)?;
        let body = decode(&digest, proof)?;
        let words = pack_public_words(&statement.commitments_digest(), &digest);
        let verifier = match &mut self.online {
            Some(verifier) => verifier,
            slot @ None => slot.insert(prepare(&statement, digest)?.into_verifier()?.0),
        };
        verifier.verify_section6(&words, body)
    }
}

/// Only the registration statement and proof frames may come from the prover.
/// The caller supplies a trusted model record and one expected record per query.
pub fn verify_registered(
    trusted_prior: &Path,
    registration: &Path,
    registration_proof: &Path,
    items: &[(&Path, &Path)],
) -> Result<Value> {
    ensure!(!items.is_empty(), "empty verify-registered input");
    let prior: TrustedPrior = serde_json::from_slice(&std::fs::read(trusted_prior)?)?;
    let reg: RegistrationStatement = serde_json::from_slice(&std::fs::read(registration)?)?;
    let mut verifier = RegisteredVerifier::new(prior, &reg, std::fs::read(registration_proof)?)?;
    let mut records = Vec::with_capacity(items.len());
    for &(expected, proof) in items {
        let claims: ExpectedClaims = serde_json::from_slice(&std::fs::read(expected)?)?;
        let frame = std::fs::read(proof)?;
        let proof_bytes = frame.len();
        verifier.verify(&claims, frame)?;
        records.push(json!({"proof_bytes": proof_bytes, "verified": true}));
    }
    Ok(json!({
        "backend": BACKEND,
        "field": reg.field,
        "verified": true,
        "zk": true,
        "registration_verified": true,
        "registration_verifications": 1,
        "reused_setup": items.len() > 1,
        "count": items.len(),
        "openings": records,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Count compiled slots from public parameters without a private proof.
    #[test]
    #[ignore = "set PARCOMM_LAYOUT_PUBLIC to a Section 6 public directory"]
    fn profile_public_layout() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("PARCOMM_LAYOUT_PUBLIC")?);
        for role in ["opening", "registration"] {
            let system = if role == "opening" {
                let st: Statement =
                    serde_json::from_slice(&std::fs::read(dir.join("public.json"))?)?;
                prepare(&st, binding(&st)?)?.cs
            } else {
                let st: RegistrationStatement =
                    serde_json::from_slice(&std::fs::read(dir.join("registration_public.json"))?)?;
                prepare_registration(&st, reg_binding(&st)?)?.cs
            };
            let fixed = system.header.constants.len();
            let bound = system.literals().len();
            anyhow::ensure!(
                fixed <= 240 && system.header.n_inout == 8,
                "unbounded word inputs"
            );
            let verifier = Verifier::compact_templates(system)?;
            let (constants, inout, derived, padded) = verifier.public_sizes();
            let live = constants + inout + derived;
            eprintln!(
                "role={role} fixed={fixed} bound={bound} constants={constants} inout={inout} derived={derived} live={live} padded={padded}"
            );
        }
        Ok(())
    }

    /// A public replay fixture contains the original masked joint proof.
    /// Reprove the two evaluation arguments under the current index keys.
    /// Only current joint proofs have the compact public-wire layout.
    #[test]
    #[ignore = "set PARCOMM_REPLAY_PUBLIC to a wiring-v6 public directory"]
    fn profile_public_replay() -> Result<()> {
        use std::path::PathBuf;
        let dir = PathBuf::from(std::env::var("PARCOMM_REPLAY_PUBLIC")?);
        let checker = binius_utils::rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()?;
        for role in ["opening", "registration"] {
            let registration = role == "registration";
            let (magic, domain, file) = if registration {
                (REG_MAGIC, REG_DOMAIN, "registration_public.json")
            } else {
                (MAGIC, DOMAIN, "public.json")
            };
            let data = std::fs::read(dir.join(file))?;
            let frame = std::fs::read(dir.join(format!("{role}.bin")))?;
            let start = Instant::now();
            let (cs, words, body) = if registration {
                let st: RegistrationStatement = serde_json::from_slice(&data)?;
                let digest = binding_with(domain, magic, &serde_json::to_vec(&st)?);
                let body = decode_with(magic, &digest, frame)?;
                let c = prepare_registration(&st, digest)?;
                (c.cs, c.words, body)
            } else {
                let st: Statement = serde_json::from_slice(&data)?;
                let digest = binding_with(domain, magic, &serde_json::to_vec(&st)?);
                let body = decode_with(magic, &digest, frame)?;
                let c = prepare(&st, digest)?;
                (c.cs, c.words, body)
            };
            let expected = body.clone();
            let (joint, archived) = crate::wiring_proof::split(body)?;
            drop(archived);
            let verifier = Verifier::from_section6(cs)?;
            let setup = start.elapsed();
            let joint_bytes = joint.len();
            let body = verifier.rebuild_public_arguments(&words, joint)?;
            anyhow::ensure!(expected == body, "{role} evaluation proofs changed");
            eprintln!("archive_role={role} identical=true");
            let bytes = body.len();
            let verifier = verifier.into_online()?;
            if let Some(output) = std::env::var_os("PARCOMM_REPLAY_OUTPUT") {
                use std::io::Write;
                std::fs::File::create_new(PathBuf::from(output).join(format!("{role}.body")))?
                    .write_all(&body)?;
            }
            let start = Instant::now();
            checker.install(|| verifier.verify_section6(&words, body))?;
            eprintln!(
                "replay_role={role} setup_s={:.9} joint_bytes={joint_bytes} body_bytes={bytes} online_s={:.9} verified=true",
                setup.as_secs_f64(),
                start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    /// Component measurement on the actual public circuit, without a model
    /// witness. The test point is deterministic, not a joint-proof challenge.
    #[test]
    #[ignore = "set PARCOMM_SHIFT_PUBLIC to a Section 6 public directory"]
    fn profile_shift_on_public_circuit() -> Result<()> {
        use crate::wiring_proof::WiringKey;
        use binius_field::{Ghash128b as F, util::FieldFn};
        use binius_verifier::{IOPVerifier, protocols::shift::DeferredWiringClaim};
        use std::{path::PathBuf, sync::Arc};

        let public = PathBuf::from(std::env::var("PARCOMM_SHIFT_PUBLIC")?);
        let checker = binius_utils::rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()?;
        for role in ["opening", "registration"] {
            let start = Instant::now();
            let (cs, words) = if role == "registration" {
                let st = serde_json::from_slice(&std::fs::read(
                    public.join("registration_public.json"),
                )?)?;
                let c = prepare_registration(&st, reg_binding(&st)?)?;
                (c.cs, c.words)
            } else {
                let st = serde_json::from_slice(&std::fs::read(public.join("public.json"))?)?;
                let c = prepare(&st, binding(&st)?)?;
                (c.cs, c.words)
            };
            let inner = IOPVerifier::new_implicit(Arc::new(cs)).map_err(anyhow::Error::msg)?;
            let compile = start.elapsed();
            let start = Instant::now();
            let key = WiringKey::setup(&inner)?;
            let setup = start.elapsed();
            let inputs: Vec<_> = (0..=inner.wiring().hidden_segment().log_len())
                .map(|i| F::new(0x9e3779b97f4a7c15_u128.wrapping_pow(i as u32 + 2)))
                .collect();
            // Reference evaluation for the test only. No matrix survives
            // into the single-threaded online check.
            let claimed = inner.wiring().call_native(&inputs);
            let claim = DeferredWiringClaim { inputs, claimed };
            let start = Instant::now();
            let proof = key.prove(&inner, &words, &claim)?;
            let prove = start.elapsed();
            drop(inner);
            let bytes = proof.len();
            if let Some(output) = std::env::var_os("PARCOMM_SHIFT_RESULTS") {
                use std::io::Write;
                std::fs::File::create_new(PathBuf::from(output).join(format!("{role}.shift")))?
                    .write_all(&proof)?;
            }
            let start = Instant::now();
            checker.install(move || key.verify(&words, &claim, proof))?;
            eprintln!(
                "shift_role={role} compile_s={} setup_s={} prove_s={} bytes={bytes} verify_s={} verified=true",
                compile.as_secs_f64(),
                setup.as_secs_f64(),
                prove.as_secs_f64(),
                start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    #[test]
    fn registration_must_match_every_shared_field() -> Result<()> {
        let prior = TrustedPrior {
            version: 3,
            field: ModelField::F65521Ext8,
            capacity: Capacity {
                slots: 4,
                dimension_log: 6,
                logical_log: 10,
                max_entries: 900,
            },
            config: Config {
                chunk_log: 10,
                interleave_log: 1,
                packed_log: 3,
                query_rf_bits: 100,
                terminal_log: 4,
                merged_switches: 2,
            },
            parameter_digest: [11; 32],
            aux_parameters: [12; 32],
            aux_interleave_log: 6,
            value_root: [13; 32],
            shape_root: [14; 32],
        };
        let registration = RegistrationStatement {
            version: 2,
            field: prior.field,
            capacity: prior.capacity,
            config: prior.config.clone(),
            parameter_digest: prior.parameter_digest,
            aux_parameters: prior.aux_parameters,
            aux_interleave_log: prior.aux_interleave_log,
            reg_parameters: [15; 32],
            reg_interleave_log: 8,
            shape_root: prior.shape_root,
        };
        prior.check_profile(&registration)?;
        let changes: [fn(&mut RegistrationStatement); 8] = [
            |r| r.version -= 1,
            |r| r.field = ModelField::KoalaBearExt4,
            |r| r.capacity.max_entries -= 1,
            |r| r.config.packed_log += 1,
            |r| r.parameter_digest[0] ^= 1,
            |r| r.aux_parameters[0] ^= 1,
            |r| r.aux_interleave_log += 1,
            |r| r.shape_root[0] ^= 1,
        ];
        for change in changes {
            let mut wrong = registration.clone();
            change(&mut wrong);
            assert!(prior.check_profile(&wrong).is_err());
        }
        let expected = ExpectedClaims {
            points: [16; 32],
            values: [17; 32],
        };
        // Do not allow a full prover-supplied statement in either trusted role.
        let statement = serde_json::to_vec(&prior.statement(&expected))?;
        assert!(serde_json::from_slice::<TrustedPrior>(&statement).is_err());
        assert!(serde_json::from_slice::<ExpectedClaims>(&statement).is_err());
        Ok(())
    }

    #[test]
    fn frame_rejects_wrong_version_statement_and_lengths() -> Result<()> {
        let digest = [7; 32];
        let frame = encode(&digest, &[1, 2, 3])?;
        for (magic, old) in [(MAGIC, b"PCS6WJ05"), (REG_MAGIC, b"PCS6WR05")] {
            let archived = encode_with(old, &digest, &[1, 2, 3])?;
            assert!(decode_with(magic, &digest, archived).is_err());
        }
        assert_eq!(decode(&digest, frame.clone())?, [1, 2, 3]);
        assert!(encode(&digest, &[]).is_err());
        assert!(decode(&[1; 32], frame.clone()).is_err());
        for len in 0..frame.len() {
            assert!(decode(&digest, frame[..len].to_vec()).is_err());
        }
        for index in 0..HEADER {
            let mut wrong = frame.clone();
            wrong[index] ^= 1;
            assert!(decode(&digest, wrong).is_err());
        }
        let mut extra = frame;
        extra.push(0);
        assert!(decode(&digest, extra).is_err());
        Ok(())
    }
}
