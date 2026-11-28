use super::*;

#[test]
fn model_scale_parameter_and_binding_size_audit() {
    for limit in [0, 1024] {
        let sequence = crate::qafold_short::ShortQaFold::<F>::new_with_terminal_message_limit(
            1usize << (30 - LANES.ilog2() as usize), 32, 2, 2, [0x51; 32], limit,
        ).unwrap();
        let top = sequence.top_code().unwrap();
        let rows = top.codeword_len().unwrap();
        let queries = top.num_queries(100, sequence.proximity_rf_layers(), rows).unwrap();
        let cols = sequence.base_columns().unwrap();
        let per_root = 9 + queries * (16 + cols * <F as ShortBaseField>::CANONICAL_BYTES + rows.ilog2() as usize * 32);
        println!("parameter_audit field={} tail_limit={limit} levels={} terminal_message={} queries={queries} row_bytes={} merkle_height={} legacy_70b_binding_bytes={}",
            <F as ShortBaseField>::NAME, sequence.codes().len(), sequence.codes()[0].message_len(),
            cols * <F as ShortBaseField>::CANONICAL_BYTES, rows.ilog2(), 16 + 129 * per_root);
    }
}

#[test]
fn compressed_batch_authenticates_rows_and_shared_zero_blocks() {
    let pcs = PackedPcs::new_with_terminal_limit(16, 32, 100, [0x51; 32], 1024).unwrap();
    let block_source = |block, index| if block < 2 { B::zero() } else { source(block, index) };
    let data = (0..4).map(|block| pcs.commit((0..1<<16).map(|i| block_source(block, i)).collect()).unwrap()).collect::<Vec<_>>();
    let roots = data.iter().map(PackedData::commitment).collect::<Vec<_>>();
    let point = vec![F::from_u64(13); 18];
    let proof = pcs.open_batch_from_fn(data, &point, b"compressed-rows", block_source).unwrap();
    pcs.verify_batch(&roots, &point, proof.claimed_value, &proof.wire, b"compressed-rows").unwrap();
    let binding = 8 + 16 + LANES * 16 + 2 * 3 * 16 + 32
        + (16 - LANES.ilog2() as usize) * 32 + 16 + 8;
    assert_eq!(&proof.wire[binding..binding+8], b"QAFOLDB2");
    let binding_len = u64::from_le_bytes(proof.wire[binding-8..binding].try_into().unwrap()) as usize;
    let legacy_binding = pcs.pc.expanded_fold_size(&pcs.pp, 4, &proof.wire[binding..binding+binding_len]).unwrap();
    println!("wire_audit field={} blocks=4 zero_blocks=2 log_n=16 legacy_binding_bytes={legacy_binding} compact_binding_bytes={binding_len} legacy_total_bytes={} compact_total_bytes={}",
        <F as ShortBaseField>::NAME, proof.wire.len() - binding_len + legacy_binding, proof.wire.len());
    assert!(binding_len < legacy_binding);
    // Mutate the first dictionary hash (partial-row format) or first revealed field.
    let offset = if proof.wire[binding + 16] == 0 { binding + 25 } else { binding + 41 };
    let mut invalid = proof.wire.clone();
    invalid[offset] ^= 1;
    assert!(pcs.verify_batch(&roots, &point, proof.claimed_value, &invalid, b"compressed-rows").is_err());
    let mut bad_roots = roots.clone();
    bad_roots[1] = roots[2].clone();
    assert!(pcs.verify_batch(&bad_roots, &point, proof.claimed_value, &proof.wire, b"compressed-rows").is_err());
}

#[test]
fn early_terminal_cutoff_preserves_claim_and_authentication() {
    let log_n = 18;
    let blocks = 2;
    let mut rng = StdRng::seed_from_u64(20261112);
    let point = (0..log_n + 1).map(|_| F::sample_uniform(&mut rng)).collect::<Vec<_>>();
    let expected = reference(blocks, log_n, &point);
    let mut results = Vec::new();
    for limit in [0, 1024] {
        let pcs = PackedPcs::new_with_terminal_limit(log_n, 32, 100, [0x51; 32], limit).unwrap();
        let data = states(&pcs, blocks);
        let roots = data.iter().map(PackedData::commitment).collect::<Vec<_>>();
        let started = Instant::now();
        let proof = pcs.open_batch_from_fn(data, &point, b"tail-cutoff-test", source).unwrap();
        let prove = started.elapsed().as_secs_f64();
        assert_eq!(proof.claimed_value, expected);
        let started = Instant::now();
        pcs.verify_batch(&roots, &point, expected, &proof.wire, b"tail-cutoff-test").unwrap();
        let verify = started.elapsed().as_secs_f64();
        let mut tampered = proof.wire.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 1;
        assert!(pcs.verify_batch(&roots, &point, expected, &tampered, b"tail-cutoff-test").is_err());
        assert!(pcs.verify_batch(&roots, &point, expected + F::one(), &proof.wire, b"tail-cutoff-test").is_err());
        results.push(proof.wire.len());
        println!("tail_limit={limit} blocks={blocks} log_n={log_n} proof_bytes={} prove_seconds={prove:.6} verify_seconds={verify:.6}", proof.wire.len());
    }
    assert!(results[1] < results[0], "early stopping did not reduce proof size: {results:?}");
}

fn source(block: usize, index: usize) -> B {
    B::from_u64(
        (index as u64)
            .wrapping_mul(7927)
            .wrapping_add(block as u64 * 65519 + 31),
    )
}
fn states(pcs: &PackedPcs, blocks: usize) -> Vec<PackedData> {
    (0..blocks)
        .map(|block| {
            pcs.commit(
                (0..1usize << pcs.log_n)
                    .map(|index| source(block, index))
                    .collect(),
            )
            .unwrap()
        })
        .collect()
}
fn reference(blocks: usize, log_n: usize, point: &[F]) -> F {
    let mut table = (0..blocks)
        .flat_map(|block| {
            (0..1usize << log_n)
                .map(move |index| F::from_u64(source(block, index).to_canonical_u64()))
        })
        .collect::<Vec<_>>();
    for &coordinate in point {
        let half = table.len() / 2;
        for index in 0..half {
            table[index] =
                table[index] * (F::one() - coordinate) + table[index + half] * coordinate;
        }
        table.truncate(half);
    }
    table[0]
}

#[test]
fn batch_mle_matches_direct_oracle_including_boolean_points() {
    let mut rng = StdRng::seed_from_u64(9173);
    for (blocks, log_n) in [(2usize, 10), (4, 10), (8, 10), (64, 10), (2, 16)] {
        let pcs = PackedPcs::new(log_n, 32, 100, [0x51; 32]).unwrap();
        let mut point = (0..log_n + blocks.ilog2() as usize)
            .map(|_| F::sample_uniform(&mut rng))
            .collect::<Vec<_>>();
        if blocks == 4 {
            point[0] = F::zero();
            point[1] = F::one();
            point[log_n] = F::one();
        }
        let data = states(&pcs, blocks);
        let roots = data.iter().map(PackedData::commitment).collect::<Vec<_>>();
        let proof = pcs
            .open_batch_from_fn(data, &point, b"batch-test", source)
            .unwrap();
        assert_eq!(proof.claimed_value, reference(blocks, log_n, &point));
        pcs.verify_batch(
            &roots,
            &point,
            proof.claimed_value,
            &proof.wire,
            b"batch-test",
        )
        .unwrap();
        assert!(
            pcs.verify_batch(
                &roots,
                &point,
                proof.claimed_value,
                &proof.wire,
                b"different-context"
            )
            .is_err()
        );
        assert!(
            pcs.verify_batch(
                &roots[..blocks - 1],
                &point,
                proof.claimed_value,
                &proof.wire,
                b"batch-test"
            )
            .is_err()
        );
        for block in 0..blocks {
            let mut bad = roots.clone();
            bad[block].root[0] ^= 1;
            assert!(
                pcs.verify_batch(
                    &bad,
                    &point,
                    proof.claimed_value,
                    &proof.wire,
                    b"batch-test"
                )
                .is_err()
            );
        }
        let cross_start = 8 + 16 + LANES * 16;
        let folded_root_start = cross_start + 2 * (blocks - 1) * 16;
        let final_start = folded_root_start + 32 + (log_n - LANES.ilog2() as usize) * 32;
        let binding_start = final_start + 16 + 8;
        for offset in [
            0,
            8,
            24,
            cross_start,
            folded_root_start,
            final_start,
            binding_start,
            proof.wire.len() - 1,
        ] {
            let mut wire = proof.wire.clone();
            wire[offset] ^= 1;
            assert!(
                pcs.verify_batch(&roots, &point, proof.claimed_value, &wire, b"batch-test")
                    .is_err(),
                "accepted corruption at {offset}"
            );
        }
        let mut wire = proof.wire.clone();
        wire.push(0);
        assert!(
            pcs.verify_batch(&roots, &point, proof.claimed_value, &wire, b"batch-test")
                .is_err()
        );
        assert!(
            pcs.verify_batch(
                &roots,
                &point,
                proof.claimed_value,
                &proof.wire[..proof.wire.len() - 1],
                b"batch-test"
            )
            .is_err()
        );
    }
}

#[test]
fn valid_folded_commitment_with_wrong_linear_relation_is_rejected() {
    let pcs = PackedPcs::new(10, 32, 100, [0x51; 32]).unwrap();
    let data = states(&pcs, 2);
    let roots = data.iter().map(PackedData::commitment).collect::<Vec<_>>();
    let caches = data.iter().map(|state| &state.cache).collect::<Vec<_>>();
    let weights = [F::one(), F::from_u64(2)];
    let wrong = [F::one(), F::one()];
    let (root, cache) = pcs.pc.fold_codewords(&pcs.pp, &caches, &wrong).unwrap();
    let binding = pcs
        .pc
        .prove_codeword_fold(&pcs.pp, &caches, &cache, [0x78; 32])
        .unwrap();
    assert!(
        pcs.pc
            .verify_codeword_fold(&pcs.pp, &roots, &wrong, &root, [0x78; 32], &binding)
            .unwrap()
    );
    assert!(
        !pcs.pc
            .verify_codeword_fold(&pcs.pp, &roots, &weights, &root, [0x78; 32], &binding)
            .unwrap()
    );
}

#[test]
fn replacement_witness_cannot_open_original_roots() {
    let pcs = PackedPcs::new(10, 32, 100, [0x51; 32]).unwrap();
    let point = vec![F::from_u64(7); 13];
    let result =
        pcs.open_batch_from_fn(states(&pcs, 8), &point, b"wrong-source", |block, index| {
            source(block, index) + B::one()
        });
    assert!(result.is_err());
}

#[test]
fn direct_commit_preserves_root_and_complete_opening() {
    let mut rng = StdRng::seed_from_u64(7729);
    for log_n in [10usize, 16] {
        let pcs = PackedPcs::new(log_n, 32, 100, [0x51; 32]).unwrap();
        let ordinary = pcs.commit((0..1usize << log_n).map(|index| source(3, index)).collect()).unwrap();
        let direct = pcs.commit_from_fn(|index| source(3, index)).unwrap();
        assert_eq!(ordinary.commitment().root, direct.commitment().root);
        assert!(direct.values.is_empty());
        let point = (0..log_n).map(|_| F::sample_uniform(&mut rng)).collect::<Vec<_>>();
        let old = pcs.open(ordinary, &point, b"direct-commit-test").unwrap();
        let new = pcs.open_from_fn(direct, &point, b"direct-commit-test", |index| source(3, index)).unwrap();
        assert_eq!(old.to_bytes().unwrap(), new.to_bytes().unwrap());
    }
}


#[test]
fn recomputed_batch_is_byte_identical_and_checks_sources() {
    let mut rng = StdRng::seed_from_u64(91247);
    for (blocks, log_n) in [(2usize, 10), (8, 10), (128, 10), (2, 16)] {
        let pcs = PackedPcs::new(log_n, 32, 100, [0x51; 32]).unwrap();
        let point = (0..log_n + blocks.ilog2() as usize)
            .map(|_| F::sample_uniform(&mut rng)).collect::<Vec<_>>();
        let input = |block, index| if block < blocks / 2 { source(block, index) } else { B::zero() };
        let data = (0..blocks).map(|block| pcs.commit_from_fn(|index| input(block, index)).unwrap()).collect::<Vec<_>>();
        let roots = data.iter().map(PackedData::commitment).collect::<Vec<_>>();
        let cached = pcs.open_batch_from_fn(data, &point, b"recompute", input).unwrap();
        let rebuilt = pcs.open_batch_recomputed_from_fn(roots.clone(), &point, b"recompute", input).unwrap();
        assert_eq!(cached.claimed_value, rebuilt.claimed_value);
        assert_eq!(cached.wire, rebuilt.wire);
        pcs.verify_batch(&roots, &point, rebuilt.claimed_value, &rebuilt.wire, b"recompute").unwrap();
        if blocks == 2 && log_n == 10 {
            let mut corrupted = roots.clone(); corrupted[0].root[0] ^= 1;
            assert!(pcs.open_batch_recomputed_from_fn(corrupted, &point, b"recompute", input).is_err());
            assert!(pcs.open_batch_recomputed_from_fn(roots, &point, b"recompute", |block, index| input(block, index) + B::one()).is_err());
        }
    }
}
