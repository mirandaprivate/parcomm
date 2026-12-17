//! Single masked proof of a Section 6 control circuit and its operation tables.
//! The verifier obtains every public input independently of the proof file.
use super::Collection;
use crate::additive_fri;
use anyhow::{Result, ensure};
use mikros_qafold::{Digest, FullPrime65521Ext8, ProtocolHash, koalabear::KoalaBearExt4};
use opening_gadgets::{dispatch::DOT_TERMS, model_wire::ModelField, section6::Statement};
use serde_json::{Value, json};
use std::{fs::File, io::Write, path::Path, time::Instant};

const BACKEND: &str = "parcomm-section6-joint-v2";
const DOMAIN: &[u8] = b"ParComm/Binary/section6/joint-v16/v2";
const MAGIC: &[u8; 8] = b"PCS6J002";
const HEADER: usize = 8 + 32 + 8;

// These 32 bytes occupy the last four public words observed by the native
// verifier before the joint opening. The first four bind statement.value_root.
fn binding(statement: &Statement) -> Result<[u8; 32]> {
    let mut h = ProtocolHash::new();
    h.update(DOMAIN);
    h.update(MAGIC);
    h.update([2u8, 64, DOT_TERMS as u8]);
    h.update((additive_fri::LOG_RATE as u64).to_le_bytes());
    h.update((additive_fri::QUERIES as u64).to_le_bytes());
    h.update(serde_json::to_vec(statement)?);
    Ok(h.finalize().into())
}

fn prepare(statement: &Statement, digest: [u8; 32]) -> Result<Collection> {
    match statement.field {
        ModelField::F65521Ext8 => {
            Collection::prepare_outer::<FullPrime65521Ext8>(statement, digest)
        }
        ModelField::KoalaBearExt4 => Collection::prepare_outer::<KoalaBearExt4>(statement, digest),
    }
}

fn encode(digest: &[u8; 32], body: &[u8]) -> Result<Vec<u8>> {
    ensure!(!body.is_empty(), "empty Section 6 proof");
    let mut frame = Vec::with_capacity(HEADER + body.len());
    frame.extend_from_slice(MAGIC);
    frame.extend_from_slice(digest);
    frame.extend_from_slice(&u64::try_from(body.len())?.to_le_bytes());
    frame.extend_from_slice(body);
    Ok(frame)
}

fn decode(digest: &[u8; 32], mut frame: Vec<u8>) -> Result<Vec<u8>> {
    ensure!(
        frame.len() > HEADER && frame.starts_with(MAGIC),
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

fn report(statement: &Statement, proof_bytes: usize) -> Value {
    json!({
        "backend": BACKEND, "field": statement.field, "proof_bytes": proof_bytes,
        "verified": true, "zk": true,
        "aux_pcs": "direct-rs-ligero", "aux_interleave_log":statement.aux_interleave_log,
        "aux_code_switches":0, "large_code_switches":statement.config.merged_switches,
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
    // prove_hidden fills the control from disk, assembles each operation
    // witness, proves, and verifies the resulting native proof before return.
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
    verifier.verify_collection(&words, body)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_rejects_wrong_version_statement_and_lengths() -> Result<()> {
        let digest = [7; 32];
        let frame = encode(&digest, &[1, 2, 3])?;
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
