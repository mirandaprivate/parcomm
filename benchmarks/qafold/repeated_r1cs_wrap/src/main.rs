mod batch;
mod m4;
mod tree;

use std::{env, fs, io::Write, path::Path, time::Instant};

use anyhow::{Result, anyhow, ensure};
use binius_field::arch::OptimalPackedB128;
use binius_hash::StdHashSuite;
use binius_prover::zk_config::ZKProver;
use binius_transcript::VerifierTranscript;
use binius_verifier::config::StdChallenger;
use parcomm_repeated_r1cs_wrap::{blake2s_word, field};

use batch::{Batch, Digest32, LANES};
use tree::{Tree, statement};

const START: Digest32 = [0; 32];

fn prove(depth: usize, path: &Path) -> Result<()> {
    ensure!(!path.exists(), "proof output already exists");
    let seed: Digest32 = rand::random();
    let clock = Instant::now();
    let tree = Tree::prepare(depth)?;
    let verifier = tree.terminal_verifier()?;
    let leaf_provers = tree.proving_setup()?;
    let terminal = ZKProver::<OptimalPackedB128, StdHashSuite>::setup(&verifier)?;
    println!("setup_s={:.9}", clock.elapsed().as_secs_f64());

    let clock = Instant::now();
    let (end, proof) = tree.prove(&leaf_provers, &terminal, &seed, &START)?;
    println!("prover_s={:.9}", clock.elapsed().as_secs_f64());
    println!("proof_bytes={}", proof.len());
    println!("leaf_batches={}", 1usize << depth);
    println!("instances_per_batch={LANES}");
    let expected = (0..1usize << depth).fold(START, |previous, index| {
        Batch::fixture(&seed, index).end_state(&previous)
    });
    ensure!(end == expected, "root statement differs from native replay");
    let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof.clone());
    verifier.verify(&statement(&START, &end), &mut transcript)?;
    transcript.finalize()?;
    fs::File::create_new(path)?.write_all(&proof)?;
    println!("expected_end={}", hex::encode(expected));
    Ok(())
}

fn verify(depth: usize, path: &Path, expected_end: &str) -> Result<()> {
    let end: Digest32 = hex::decode(expected_end)?
        .try_into()
        .map_err(|_| anyhow!("expected end state must contain exactly 32 bytes"))?;
    let clock = Instant::now();
    let verifier = Tree::prepare(depth)?.terminal_verifier()?;
    println!("verifier_setup_s={:.9}", clock.elapsed().as_secs_f64());
    let clock = Instant::now();
    let mut transcript = VerifierTranscript::new(StdChallenger::default(), fs::read(path)?);
    verifier.verify(&statement(&START, &end), &mut transcript)?;
    transcript.finalize()?;
    println!(
        "independent_verifier_s={:.9}",
        clock.elapsed().as_secs_f64()
    );
    println!("verified=true");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [command, public, private, path] if command == "prove-paths" => {
            parcomm_repeated_r1cs_wrap::paths::prove(
                Path::new(public),
                Path::new(private),
                Path::new(path),
            )
        }
        [command, public, path] if command == "verify-paths" => {
            parcomm_repeated_r1cs_wrap::paths::verify(Path::new(public), Path::new(path))
        }
        [command, depth, path] if command == "prove" => prove(depth.parse()?, Path::new(path)),
        [command, depth, path, end] if command == "verify" => {
            verify(depth.parse()?, Path::new(path), end)
        }
        [command, batches, path] if command == "prove-m4" => {
            m4::prove(batches.parse()?, Path::new(path)).map_err(|error| anyhow!(error.to_string()))
        }
        [command, batches, path, root] if command == "verify-m4" => {
            m4::verify(batches.parse()?, Path::new(path), root)
                .map_err(|error| anyhow!(error.to_string()))
        }
        [command, batches, path] if command == "prove-m4-hash" => {
            m4::prove_hash(batches.parse()?, Path::new(path))
                .map_err(|error| anyhow!(error.to_string()))
        }
        [command, batches, path, root] if command == "verify-m4-hash" => {
            m4::verify_hash(batches.parse()?, Path::new(path), root)
                .map_err(|error| anyhow!(error.to_string()))
        }
        [command, batches, path, rate] if command == "prove-m4-hash" => {
            m4::prove_hash_with_rate(batches.parse()?, Path::new(path), rate.parse()?)
                .map_err(|error| anyhow!(error.to_string()))
        }
        [command, batches, path, root, rate] if command == "verify-m4-hash" => {
            m4::verify_hash_with_rate(batches.parse()?, Path::new(path), root, rate.parse()?)
                .map_err(|error| anyhow!(error.to_string()))
        }
        _ => Err(anyhow!(
            "usage: prove-paths PUBLIC PRIVATE PROOF | verify-paths PUBLIC PROOF | prove DEPTH PROOF | verify DEPTH PROOF END | prove-m4 LOG_INSTANCES PROOF | verify-m4 LOG_INSTANCES PROOF ROOT | prove-m4-hash LOG_INSTANCES PROOF [LOG_INV_RATE] | verify-m4-hash LOG_INSTANCES PROOF ROOT [LOG_INV_RATE]"
        )),
    }
}
