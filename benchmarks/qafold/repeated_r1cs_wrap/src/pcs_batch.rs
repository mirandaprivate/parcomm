//! Batched, complete one-level ShortQaFoldPC openings.
mod pcs_fixture;
use opening_gadgets::{circuit, field};

use anyhow::{Result, anyhow, ensure};
use binius_alloc::GlobalAllocator;
use binius_core::{Word, constraint_system::ValueIndex};
use binius_frontend::Wire;
use opening_gadgets::circuit::OpeningCircuit;
use parcomm_repeated_r1cs_wrap::zk_iop::{Prover, Verifier};
use pcs_fixture::Prior;
use serde::{Deserialize, Serialize};
use std::{env, fs, io::Write, path::Path, time::Instant};

#[cfg(test)]
#[test]
fn changed_public_column_fails_even_with_fresh_proof() -> Result<()> {
    use binius_frontend::CircuitBuilder;
    // A fresh proof transcript for the false statement tests the trace
    // relation directly, beyond replaying a proof with changed inputs.
    let builder = CircuitBuilder::new();
    let lhs = builder.add_inout();
    let rhs = builder.add_witness();
    let value = builder.add_inout();
    let (hi, lo) = builder.imul(lhs, rhs);
    builder.assert_zero("no overflow", hi);
    builder.assert_eq("product", lo, value);
    let circuit = builder.build();
    let mut rows: Vec<_> = (1..=4).map(|i| vec![Word(i), Word(i * 17)]).collect();
    let table = circuit.populate_batch_parallel(&GlobalAllocator, 2, |i, filler| {
        filler[lhs] = rows[i][0];
        filler[rhs] = Word(17);
        filler[value] = rows[i][1];
    })?;
    let verifier = Verifier::for_openings(circuit.constraint_system(), rows.len())?;
    let prover = Prover::new(&verifier);
    let proof = prover.prove_openings(&verifier, &rows, table.clone())?;
    verifier.verify_openings(&rows, proof)?;
    rows[3][1].0 ^= 1;
    let bad_proof = prover.prove_openings(&verifier, &rows, table)?;
    assert!(verifier.verify_openings(&rows, bad_proof).is_err());
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Evaluation {
    point: Vec<Vec<u64>>,
    value: Vec<u64>,
}

fn words(bytes: &[u8; 32]) -> [Word; 4] {
    std::array::from_fn(|i| Word(u64::from_le_bytes(bytes[8 * i..][..8].try_into().unwrap())))
}

fn batch_size(n: usize) -> Result<()> {
    ensure!(
        matches!(n, 2 | 4 | 8 | 16),
        "expected 2, 4, 8 or 16 openings"
    );
    Ok(())
}

fn prior(path: &Path) -> Result<Prior> {
    let prior: Prior = serde_json::from_slice(&fs::read(path)?)?;
    batch_size(prior.digests.len())?;
    ensure!(
        matches!(prior.field.as_str(), "f65521-ext8" | "koalabear-ext4"),
        "unsupported field"
    );
    Ok(prior)
}

struct Setup {
    chip: OpeningCircuit,
    public: Vec<Wire>,
    verifier: Verifier,
}

impl Setup {
    fn new(prior: &Prior) -> Result<Self> {
        let pp = qafold_binary_wrap_fixtures::public_setup(&prior.field)
            .map_err(|e| anyhow!(e.to_string()))?;
        let chip = circuit::Shape {
            modulus: pp.modulus,
            degree: pp.extension_degree,
            nonresidue: if pp.modulus == field::F65521 { 17 } else { 3 },
            base_columns: pp.base_columns,
            parameter_digest: pp.parameter_digest,
            generator: pp.generator,
        }
        .build()?;
        let public: Vec<_> = chip
            .commitment
            .iter()
            .chain(chip.point.iter().flatten())
            .chain(&chip.value)
            .copied()
            .collect();
        let cs = chip.circuit.constraint_system();
        ensure!(cs.n_inout == public.len(), "extra inout values");
        for (i, wire) in public.iter().enumerate() {
            ensure!(
                chip.circuit.witness_index(*wire) == ValueIndex::inout(i as u32),
                "unexpected public column order"
            );
        }
        println!("field={}", prior.field);
        println!("openings={}", prior.digests.len());
        println!("step_imul={}", cs.n_imul_constraints());
        let verifier = Verifier::for_openings(cs, prior.digests.len())?;
        Ok(Self {
            chip,
            public,
            verifier,
        })
    }
    fn rows(&self, prior: &Prior, claims: &[Evaluation]) -> Result<Vec<Vec<Word>>> {
        let degree = self.chip.value.len();
        let modulus = if prior.field == "f65521-ext8" {
            field::F65521
        } else {
            field::KOALA_BEAR
        };
        ensure!(
            claims.len() == prior.digests.len(),
            "wrong number of claims"
        );
        claims
            .iter()
            .zip(&prior.digests)
            .map(|(evaluation, digest)| {
                ensure!(
                    evaluation.point.len() == self.chip.point.len()
                        && evaluation
                            .point
                            .iter()
                            .chain([&evaluation.value])
                            .all(|ext| ext.len() == degree && ext.iter().all(|v| *v < modulus)),
                    "malformed point or value"
                );
                Ok(words(digest)
                    .into_iter()
                    .chain(
                        evaluation
                            .point
                            .iter()
                            .flatten()
                            .chain(&evaluation.value)
                            .copied()
                            .map(Word),
                    )
                    .collect())
            })
            .collect()
    }
}

fn prove(prior: &Prior, private: &Path, output: &Path) -> Result<()> {
    ensure!(!output.exists(), "choose a fresh output directory");
    let start = Instant::now();
    let inputs = pcs_fixture::open(prior, private)?;
    println!(
        "native_preparation_open_and_verify_s={:.9}",
        start.elapsed().as_secs_f64()
    );
    let start = Instant::now();
    let setup = Setup::new(prior)?;
    let prover = Prover::new(&setup.verifier);
    println!("setup_s={:.9}", start.elapsed().as_secs_f64());
    let start = Instant::now();
    let evals: Vec<_> = inputs
        .iter()
        .map(|(_, opening)| Evaluation {
            point: opening.statement.point.clone(),
            value: opening.statement.value.clone(),
        })
        .collect();
    let rows = setup.rows(prior, &evals)?;
    let c = &setup.chip;
    let private_wires: Vec<_> = c
        .salt
        .iter()
        .chain(&c.codeword)
        .chain(c.responses.iter().flatten())
        .chain(c.terminal.iter().flatten())
        .copied()
        .collect();
    let private_words: Vec<Vec<_>> = inputs
        .iter()
        .map(|(salt, input)| {
            words(salt)
                .into_iter()
                .chain(
                    input
                        .encoded_codeword
                        .iter()
                        .chain(input.responses.iter().flatten())
                        .chain(input.terminal.iter().flatten())
                        .copied()
                        .map(Word),
                )
                .collect()
        })
        .collect();
    ensure!(
        private_words
            .iter()
            .all(|row| row.len() == private_wires.len()),
        "wrong private witness shape"
    );
    let table = c.circuit.populate_batch_parallel(
        &GlobalAllocator,
        inputs.len().ilog2() as usize,
        |i, filler| {
            for (&wire, &word) in setup
                .public
                .iter()
                .zip(&rows[i])
                .chain(private_wires.iter().zip(&private_words[i]))
            {
                filler[wire] = word;
            }
        },
    )?;
    println!("witness_s={:.9}", start.elapsed().as_secs_f64());
    let proof = prover.prove_openings(&setup.verifier, &rows, table)?;
    println!("prover_s={:.9}", start.elapsed().as_secs_f64());
    println!("proof_bytes={}", proof.len());
    setup.verifier.verify_openings(&rows, proof.clone())?;
    fs::create_dir(output)?;
    fs::File::create_new(output.join("evaluations.json"))?
        .write_all(&serde_json::to_vec(&evals)?)?;
    fs::File::create_new(output.join("proof.bin"))?.write_all(&proof)?;
    println!("self_verified=true");
    Ok(())
}

fn verify(p: &Path, claims: &Path, proof: &Path) -> Result<()> {
    let start = Instant::now();
    let prior = prior(p)?;
    let io = start.elapsed();
    let start = Instant::now();
    let setup = Setup::new(&prior)?;
    println!("verifier_setup_s={:.9}", start.elapsed().as_secs_f64());
    let start = Instant::now();
    let expected: Vec<Evaluation> = serde_json::from_slice(&fs::read(claims)?)?;
    setup
        .verifier
        .verify_openings(&setup.rows(&prior, &expected)?, fs::read(proof)?)?;
    println!(
        "independent_verifier_s={:.9}",
        (io + start.elapsed()).as_secs_f64()
    );
    println!("verified=true");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, field, count, private, public] if cmd == "commit" => {
            let n = count.parse()?;
            batch_size(n)?;
            let t = Instant::now();
            pcs_fixture::commit(field, n, Path::new(private), Path::new(public))?;
            println!(
                "native_setup_commit_and_save_s={:.9}",
                t.elapsed().as_secs_f64()
            );
            Ok(())
        }
        [cmd, p, private, out] if cmd == "prove" => {
            prove(&prior(Path::new(p))?, Path::new(private), Path::new(out))
        }
        [cmd, p, claims, proof] if cmd == "verify" => {
            verify(Path::new(p), Path::new(claims), Path::new(proof))
        }
        _ => Err(anyhow!(
            "commit <field> <count> <private-dir> <prior.json> | prove <prior.json> <private-dir> <output-dir> | verify <prior.json> <expected-evaluations.json> <proof.bin>"
        )),
    }
}
