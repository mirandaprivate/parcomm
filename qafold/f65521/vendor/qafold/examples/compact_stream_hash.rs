//! One execution of the streaming row-hash component, not an encoding benchmark.
use blake3::Hasher;
use mikros_qafold::rows::{RowBatch, HASH_ROWS as ROWS};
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
    let threads: usize = args[2].parse().unwrap();
    let mode = args[3].as_str();
    assert!((8..=24).contains(&log_rows) && matches!(mode, "before" | "compact"));
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let rows = 1 << log_rows;
    let mut prefix = Vec::new();
    frame(&mut prefix, b"domain", b"qafold-short/base-row/v1");
    frame(&mut prefix, b"width", &128u64.to_le_bytes());
    let mut state = Hasher::new();
    state.update(&prefix);
    let input: Vec<u8> = (0..rows * 16).map(|i| ((i * 79 + 13) % 256) as u8).collect();
    let started = Instant::now();
    let (initialization_seconds, update_seconds, finalize_seconds, leaves) = if mode == "compact" {
        let mut batches: Vec<_> = (0..rows / ROWS).into_par_iter().map(|_| RowBatch::new(&RowBatch::prefix(&prefix), ROWS)).collect();
        let initialization = started.elapsed().as_secs_f64();
        let started = Instant::now();
        for _ in 0..128 {
            batches.par_iter_mut().zip(input.par_chunks(16 * ROWS))
                .for_each(|(batch, input)| batch.update_rows(input, 16));
        }
        let updates = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut leaves = vec![[0; 32]; rows];
        leaves.par_chunks_mut(ROWS).zip(batches.par_iter())
            .for_each(|(out, batch)| batch.finalize(out));
        (initialization, updates, started.elapsed().as_secs_f64(), leaves)
    } else {
        let mut states: Vec<_> = (0..rows).into_par_iter().map(|_| state.clone()).collect();
        let initialization = started.elapsed().as_secs_f64();
        let started = Instant::now();
        for _ in 0..128 {
            states.par_chunks_mut(ROWS).zip(input.par_chunks(16 * ROWS))
                .for_each(|(states, input)| states.iter_mut().zip(input.chunks_exact(16)).for_each(|(h, b)| { h.update(b); }));
        }
        let updates = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let leaves: Vec<_> = states.into_par_iter().map(|s| *s.finalize().as_bytes()).collect();
        (initialization, updates, started.elapsed().as_secs_f64(), leaves)
    };
    // All rows, checked against the unchanged single-message State API.
    let expected: Vec<_> = (0..16).map(|row| {
        let mut expected = state.clone();
        for _ in 0..128 { expected.update(&input[row * 16..row * 16 + 16]); }
        *expected.finalize().as_bytes()
    }).collect();
    assert!(leaves.iter().enumerate().all(|(row, leaf)| *leaf == expected[row % 16]));
    let mut digest = Hasher::new();
    for leaf in &leaves { digest.update(leaf); }
    println!("{}", serde_json::json!({"scope":"streaming row hash only; one run",
        "log_rows":log_rows,"columns":128,"threads":threads,"variant":mode,
        "legacy_state_bytes_per_row":std::mem::size_of::<Hasher>(),
        "compact_batch_bytes":std::mem::size_of::<RowBatch>(),"rows_per_batch":ROWS,
        "initialization_seconds":initialization_seconds,"update_seconds":update_seconds,
        "finalize_seconds":finalize_seconds,"verified":true,
        "leaves_blake3":digest.finalize().to_hex().as_str()}));
}
