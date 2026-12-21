//! Local component experiment. All inputs here are deterministic public fixtures.
//! Each comparison uses identical operands and outputs. This does not time
//! compilation of the full private collection or its inter-table binding.
use crate::zk_iop::{Prover, Verifier};
use anyhow::{Result, ensure};
use binius_alloc::GlobalAllocator;
use binius_core::{Word, constraint_system::InoutSegment};
use binius_frontend::CircuitBuilder;
use opening_gadgets::raw_field::{F65521, KOALA_BEAR, PrimeField};
use rand08::{Rng, SeedableRng, rngs::StdRng};
use std::time::Instant;

fn fixtures(p: u64, d: usize, nr: u64, terms: usize, count: usize) -> Vec<Vec<Word>> {
    let mut rng = StdRng::seed_from_u64(723194);
    (0..count)
        .map(|_| {
            let mut row = Vec::with_capacity((2 * terms + 1) * d);
            let mut sums = vec![0u128; d];
            for _ in 0..terms {
                let xy = (0..2 * d)
                    .map(|_| rng.gen_range(0..p))
                    .collect::<Vec<u64>>();
                row.extend(xy.iter().copied().map(Word));
                for i in 0..d {
                    for j in 0..d {
                        let weight = if i + j >= d { nr } else { 1 };
                        sums[(i + j) % d] += xy[i] as u128 * xy[d + j] as u128 * weight as u128;
                    }
                }
            }
            row.extend(sums.into_iter().map(|v| Word((v % p as u128) as u64)));
            row
        })
        .collect()
}

fn compare(p: u64, d: usize, nr: u64, terms: usize, rows: &[Vec<Word>], mode: &str) -> Result<()> {
    let start = Instant::now();
    let b = CircuitBuilder::new();
    let field = PrimeField::new(&b, p);
    let ports: Vec<_> = (0..(2 * terms + 1) * d).map(|_| b.add_inout()).collect();
    for &word in &ports {
        field.constrain(word);
    }
    let x: Vec<_> = (0..terms)
        .map(|i| ports[2 * i * d..(2 * i + 1) * d].to_vec())
        .collect();
    let y: Vec<_> = (0..terms)
        .map(|i| ports[(2 * i + 1) * d..(2 * i + 2) * d].to_vec())
        .collect();
    let result = match mode {
        "per_product" => (0..terms)
            .map(|i| field.ext_dot(&x[i..=i], &y[i..=i], d, nr))
            .reduce(|a, b| field.ext_add(&a, &b))
            .unwrap(),
        "batched" => field.ext_dot(&x, &y, d, nr),
        "fold_first" => field.ext_dot_folded(&x, &y, d, nr),
        _ => unreachable!(),
    };
    for (&wire, &expected) in result.iter().zip(&ports[2 * terms * d..]) {
        b.assert_eq("dot output", wire, expected);
    }
    let circuit = b.build();
    let cs = circuit.constraint_system();
    let count = rows.len();
    ensure!(count >= 2 && count.is_power_of_two());
    eprintln!("compare p={p} terms={terms} mode={mode} rows={count}");
    let verifier = Verifier::for_openings(cs, count)?;
    let prover = Prover::for_outer(&verifier)?;
    let setup = start.elapsed();
    let start = Instant::now();
    let table = circuit.populate_batch_parallel(
        &GlobalAllocator,
        count.ilog2() as usize,
        |i, filler| {
            for (&wire, &word) in ports.iter().zip(&rows[i]) {
                filler[wire] = word;
            }
        },
    )?;
    let witness = start.elapsed();
    let start = Instant::now();
    let proof = prover.prove_openings(&verifier, rows, table)?;
    let prove = start.elapsed();
    let bytes = proof.len();
    let start = Instant::now();
    verifier.verify_openings(rows, proof.clone())?;
    let verify = start.elapsed();
    let mut altered = rows.to_vec();
    altered[0].last_mut().unwrap().0 ^= 1;
    ensure!(
        verifier.verify_openings(&altered, proof).is_err(),
        "accepted wrong dot output"
    );
    println!(
        "DOT_RESULT {}",
        serde_json::json!({
            "modulus":p,"degree":d,"terms":terms,"instances":count,"products":terms*count,"mode":mode,
            "threads":binius_utils::rayon::current_num_threads(),
            "and":cs.n_and_constraints()*count,"linear":cs.n_zero_constraints()*count,
            "imul":cs.n_imul_constraints()*count,"trace_elements":cs.n_hidden_words(InoutSegment::Hidden)*count/2,
            "setup_s":setup.as_secs_f64(),"witness_s":witness.as_secs_f64(),"prove_s":prove.as_secs_f64(),
            "prover_s":(witness+prove).as_secs_f64(),"verify_s":verify.as_secs_f64(),"proof_bytes":bytes,
            "verified":true,"rejects_wrong_output":true,
        })
    );
    Ok(())
}

#[test]
#[ignore = "local masked arithmetic benchmark, use --release --ignored --nocapture"]
fn masked_dot_profile() -> Result<()> {
    let products = 1usize << 14;
    for (p, d, nr) in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
        for terms in [1, 8, 16] {
            let rows = fixtures(p, d, nr, terms, products / terms);
            for mode in ["per_product", "batched", "fold_first"] {
                if terms == 1 && mode == "batched" {
                    continue;
                }
                compare(p, d, nr, terms, &rows, mode)?;
            }
        }
    }
    Ok(())
}
