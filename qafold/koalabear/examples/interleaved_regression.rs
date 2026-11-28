//! Small reproducible comparison; not a model benchmark.
use mikros_qafold::ShortBaseField;
use parcomm_qafold_koalabear_8b::{Config, Parameters, Proof, field::F, layout::Shape, tbv};
use std::time::Instant;
use blake2::{Blake2s256, Digest};

fn main() -> parcomm_qafold_koalabear_8b::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let log_n: usize = args.get(1).map_or("22", String::as_str).parse()?;
    let interleave_log: usize = args.get(2).map_or("7", String::as_str).parse()?;
    let threads: usize = args.get(3).map_or("4", String::as_str).parse()?;
    assert!((15..=30).contains(&log_n));
    let cache_mode = args.get(4).map_or("recompute", String::as_str);
    assert!(matches!(cache_mode, "recompute" | "cached" | "full-recompute"));
    // Optional zero suffix exercises padded model-like inputs without a model.
    let active_columns: usize = args.get(6).map_or(Ok(1usize << interleave_log), |x| x.parse())?;
    assert!(active_columns <= 1usize << interleave_log);
    let active_entries = active_columns * (1usize << (log_n - interleave_log));
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let config = Config {
        chunk_log: args.get(5).map_or("15", String::as_str).parse()?,
        interleave_log,
        ..Config::default()
    };
    let shape = Shape {
        rows: 1 << (log_n / 2),
        cols: 1 << (log_n - log_n / 2),
    };
    let start = Instant::now();
    let parameters = Parameters::new(&[shape.clone()], config)?;
    let setup = start.elapsed().as_secs_f64();
    let input: Vec<i16> = (0usize..1usize << log_n)
        .map(|index| {
            if index >= active_entries { return 0; }
            let mut value = (index as u64).wrapping_add(0x9e3779b97f4a7c15);
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
            (value ^ (value >> 31)) as i16
        })
        .collect();
    let values = parameters.layout.encode(&[input])?;
    let points = [(
        vec![F::from_u64(3); shape.rows.ilog2() as usize],
        vec![F::from_u64(7); shape.cols.ilog2() as usize],
    )];
    let claims = tbv::evaluate_claims(&parameters.layout, &values, &points)?;
    let start = Instant::now();
    let committed = match cache_mode {
        "cached" => parameters.commit(values)?,
        "full-recompute" => parameters.commit_full_recomputed(values)?,
        _ => parameters.commit_recomputed(values)?,
    };
    let commit = start.elapsed().as_secs_f64();
    let statement = committed.statement.clone();
    let start = Instant::now();
    let (proof, profile) = parameters.prove(committed, &claims)?;
    let bytes = proof.to_bytes()?;
    let open = start.elapsed().as_secs_f64();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let start = Instant::now();
    let verifier = pool.install(|| Parameters::new(&statement.shapes, statement.config.clone()))?;
    let verifier_setup = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let verification = pool.install(|| {
        let decoded = Proof::from_bytes(&bytes)?;
        verifier.verify(&statement, &claims, &decoded)
    })?;
    let verifier_seconds = start.elapsed().as_secs_f64();
    let proof_hash = format!("{:x}", Blake2s256::digest(&bytes));
    let statement_hash = format!("{:x}", Blake2s256::digest(serde_json::to_vec(&statement)?));
    println!(
        "{}",
        serde_json::json!({"scope":"synthetic complete ParComm flow; not a model benchmark",
        "cache_mode":cache_mode,"log_n":log_n,"input_pattern":"splitmix64-index-v1","active_entries":active_entries,"active_columns":active_columns,"interleave_log":interleave_log,"chunk_log":statement.config.chunk_log,"prover_threads":threads,"verifier_threads":1,
        "setup_seconds":setup,"verifier_setup_seconds":verifier_setup,"commit_seconds":commit,
        "opening_seconds":open,"prover_seconds":commit+open,"verifier_seconds":verifier_seconds,
        "proof_blake2s":proof_hash,"statement_blake2s":statement_hash,"proof_bytes":bytes.len(),"roots":statement.roots.len(),"profile":profile,"verification":verification})
    );
    Ok(())
}
