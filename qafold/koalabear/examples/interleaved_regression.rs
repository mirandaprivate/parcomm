//! Small reproducible comparison; not a model benchmark.
use mikros_qafold::ShortBaseField;
use parcomm_qafold_koalabear_8b::{Config, HiddenCapacity, Parameters, Proof, field::{F,B}, layout::Shape, tbv};
use std::time::Instant;
use mikros_qafold::{ProtocolHash, Digest};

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
    // The original suffix mode has a full-sized input with explicit zeros.
    // "prefix" stores only the real input, under a fixed public capacity,
    // and exercises the two joint switches used by the private wrapper.
    let prefix = match args.get(7).map(String::as_str) {
        None => false, Some("prefix") => true, _ => return Err("expected prefix".into()),
    };
    let mut config = Config {
        chunk_log: args.get(5).map_or("15", String::as_str).parse()?,
        interleave_log,
        ..Config::default()
    };
    let cols = 1usize << (log_n - log_n / 2);
    let shape = Shape {
        rows: if prefix { active_entries / cols } else { 1 << (log_n / 2) },
        cols,
    };
    let capacity = HiddenCapacity {
        slots: 2,
        dimension_log: log_n.div_ceil(2),
        logical_log: log_n,
        max_entries: 225usize << (log_n - 8),
    };
    if prefix {
        if active_entries == 0 || active_entries > capacity.max_entries
            || active_entries % cols != 0 || active_columns.count_ones() > 4 {
            return Err("invalid prefix geometry".into());
        }
        config.merged_switches = 2;
        config.packed_log = 6;
        config.terminal_log = log_n.checked_sub(B::EXTENSION_DEGREE.ilog2() as usize
            + 3 * interleave_log).ok_or("capacity too small for two switches")?;
    }
    let setup_parameters = |shapes: &[Shape], config: Config| {
        if prefix {
            let mut p = Parameters::new_hidden(shapes, config, capacity)?;
            // Fixed synthetic transcript context only. No outer proof is timed.
            p.bind_hidden_records(b"synthetic-prior".to_vec(), b"synthetic-claims".to_vec())?;
            Ok(p)
        } else {
            Parameters::new(shapes, config)
        }
    };
    let start = Instant::now();
    let parameters = setup_parameters(&[shape], config)?;
    let setup = start.elapsed().as_secs_f64();
    let input: Vec<i16> = (0usize..shape.rows * shape.cols)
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
        vec![F::from_u64(3); shape.rows.next_power_of_two().ilog2() as usize],
        vec![F::from_u64(7); shape.cols.ilog2() as usize],
    )];
    let claims = tbv::evaluate_claims(&parameters.layout, &values, &points)?;
    // Optional budget for a scale-matched upper tree (MiB). Zero drops
    // the tree. A missing budget leaves the selected mode unchanged.
    let budget = args.get(8).map(|s| s.parse::<usize>()).transpose()?;
    if budget.is_some() && cache_mode != "cached" {
        return Err("a tree budget requires cached mode".into());
    }
    let start = Instant::now();
    let mut committed = match cache_mode {
        "cached" => parameters.commit(values)?,
        "full-recompute" => parameters.commit_full_recomputed(values)?,
        _ => parameters.commit_recomputed(values)?,
    };
    let retained = budget.map(|mib| {
        committed.retain_native_tree_bytes(mib.checked_mul(1 << 20).ok_or("tree budget overflow")?)
    }).transpose()?;
    let commit = start.elapsed().as_secs_f64();
    let statement = committed.statement.clone();
    let start = Instant::now();
    let (proof, profile) = parameters.prove(committed, &claims)?;
    let bytes = proof.to_bytes()?;
    let open = start.elapsed().as_secs_f64();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let start = Instant::now();
    let verifier = pool.install(|| setup_parameters(&statement.shapes, statement.config.clone()))?;
    let verifier_setup = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let verification = pool.install(|| {
        let decoded = Proof::from_bytes(&bytes)?;
        verifier.verify(&statement, &claims, &decoded)
    })?;
    let verifier_seconds = start.elapsed().as_secs_f64();
    let proof_hash = format!("{:x}", ProtocolHash::digest(&bytes));
    let statement_hash = format!("{:x}", ProtocolHash::digest(serde_json::to_vec(&statement)?));
    println!(
        "{}",
        serde_json::json!({"scope":"synthetic native ParComm only, excludes outer proof and model inference",
        "tree_cache_mib":budget,"retained_digest_bytes":retained,
        "prefix":prefix,"packed_log":statement.config.packed_log,"merged_switches":statement.config.merged_switches,
        "cache_mode":cache_mode,"log_n":log_n,"input_pattern":"splitmix64-index-v1","active_entries":active_entries,"active_columns":active_columns,"interleave_log":interleave_log,"chunk_log":statement.config.chunk_log,"prover_threads":threads,"verifier_threads":1,
        "setup_seconds":setup,"verifier_setup_seconds":verifier_setup,"commit_seconds":commit,
        "opening_seconds":open,"prover_seconds":commit+open,"verifier_seconds":verifier_seconds,
        "proof_blake3":proof_hash,"statement_blake3":statement_hash,"proof_bytes":bytes.len(),"roots":statement.roots.len(),"profile":profile,"verification":verification})
    );
    Ok(())
}
