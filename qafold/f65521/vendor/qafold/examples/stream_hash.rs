//! Hash component diagnostic; no QA encoding, model or full prover measurement.
use blake2s_simd::{many::update_many, Params};
use rayon::prelude::*;
use std::time::Instant;

fn frame(out: &mut Vec<u8>, label: &[u8], value: &[u8]) {
    out.extend_from_slice(&(label.len() as u64).to_le_bytes());
    out.extend_from_slice(label);
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value);
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let log_rows: usize = args[1].parse().unwrap();
    let width: usize = args[2].parse().unwrap();
    let threads: usize = args[3].parse().unwrap();
    assert!((8..=24).contains(&log_rows) && [1, 4, 8].contains(&width));
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let columns = 128usize;
    let rows = 1usize << log_rows;
    let mut prefix = Vec::new();
    frame(&mut prefix, b"domain", b"qafold-short/base-row/v1");
    frame(&mut prefix, b"width", &(columns as u64).to_le_bytes());
    let mut base = Params::new().to_state();
    base.update(&prefix);
    let mut states = vec![base; rows];
    // Keep allocation/encoding outside the measured hash loop.
    let input = vec![0u8; rows * width * 16];
    let started = Instant::now();
    for _ in (0..columns).step_by(width) {
        states.par_chunks_mut(64).zip(input.par_chunks(width * 16 * 64))
            .for_each(|(states, input)| update_many(states.iter_mut().zip(input.chunks_exact(width * 16))));
    }
    let update_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let leaves: Vec<_> = states.into_par_iter().map(|s| *s.finalize().as_array()).collect();
    let finalize_seconds = started.elapsed().as_secs_f64();
    let mut expected = Params::new().to_state();
    expected.update(&prefix).update(&vec![0; columns * 16]);
    assert!(leaves.iter().all(|leaf| leaf == expected.finalize().as_array()));
    println!("{}", serde_json::json!({"scope":"streaming row hash only; one run",
        "log_rows":log_rows,"columns":columns,"batch_columns":width,"threads":threads,
        "state_bytes":std::mem::size_of::<blake2s_simd::State>(),"prefix_bytes":prefix.len(),
        "update_seconds":update_seconds,"finalize_seconds":finalize_seconds,
        "verified":true,"row_hash":expected.finalize().to_hex().as_str()}));
}
