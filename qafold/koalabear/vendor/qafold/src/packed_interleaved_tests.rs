use super::*;

fn input(index: usize) -> B {
    B::from_u64((index as u64 * 7919 + (index as u64 >> 3) * 97) % 65521)
}
fn point(log_n: usize) -> Vec<F> {
    (0..log_n)
        .map(|index| {
            F::from_coefficients(std::array::from_fn(|lane| {
                B::from_u64((31 * index + 13 * lane + 2) as u64)
            }))
        })
        .collect()
}

#[test]
fn chunked_column_codeword_matches_whole_column_elementwise() {
    use crate::qafold_short::ShortQaCode;
    use rand::{SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(0x6368_756e_6b71_6163);
    // Below/at the parallel threshold and many chunks, including the generic rate.
    for length in [4096, 16384, 1 << 18] {
        for rate in [2, 4] {
            let code = ShortQaCode::<F>::sample_systematic(length, rate, [41; 32]).unwrap();
            let mut message = (0..length).map(|_| F::sample_uniform(&mut rng)).collect::<Vec<_>>();
            message[0] = F::zero();
            message[length - 1] = F::one();
            let mut expected = vec![F::zero(); length * rate];
            code.encode_base_into(&message, &mut expected).unwrap();
            let mut actual = vec![F::one(); length * rate];
            actual[..length].copy_from_slice(&message);
            code.encode_base_column_parallel(&mut actual).unwrap();
            assert_eq!(actual, expected, "length={length}, rate={rate}");
        }
    }
}

#[test]
fn row_major_butterflies_preserve_every_column() {
    use crate::qafold_short::ShortQaCode;
    use rand::{SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(0x726f_7773_7161);
    // Below/at/above tile boundaries and odd/even numbers of high WHT stages.
    for columns in [1, 2, 4, 8, 16, 128] {
        for rows in [1, 16, 4096 / columns, 8192 / columns, 32768 / columns, 65536 / columns, 262144 / columns] {
            for rate in [2, 4] {
                let code = ShortQaCode::<F>::sample_systematic(rows, rate, [43; 32]).unwrap();
                let mut message: Vec<_> = (0..rows * columns).map(|_| F::sample_uniform(&mut rng)).collect();
                message[0] = F::zero();
                if message.len() > 1 { message[1] = -F::one(); }
                let mut actual = vec![F::one(); rows * columns * rate];
                actual[..message.len()].copy_from_slice(&message);
                code.encode_base_rows(&mut actual, columns).unwrap();
                let mut mobius = message.clone();
                crate::qafold_short::mobius_rows(&mut mobius, columns);
                for offset in 0..columns {
                    let mut column: Vec<_> = (0..rows).map(|row| message[row * columns + offset]).collect();
                    let mut expected = vec![F::zero(); rows * rate];
                    code.encode_base_into(&column, &mut expected).unwrap();
                    for (row, value) in expected.into_iter().enumerate() {
                        assert_eq!(value, actual[row * columns + offset], "rows={rows} columns={columns} rate={rate} row={row}");
                    }
                    mobius_in_place(&mut column);
                    for (row, value) in column.into_iter().enumerate() {
                        assert_eq!(value, mobius[row * columns + offset]);
                    }
                }
            }
        }
    }
}

#[test]
fn streamed_native_is_byte_identical_to_dense() {
    // Small AllRows and larger Partial paths, plus nontrivial recursion/Decide.
    for (log_n, columns) in [(12, 16), (16, 4), (20, 4), (20, 128)] {
        let pcs = InterleavedPcs::new(log_n, columns, 32, [17; 32], 32).unwrap();
        let mut coefficients = vec![F::zero(); pcs.inner.packed_len()];
        for (index, column) in coefficients.chunks_mut(pcs.rows()).enumerate() {
            pcs.column(index, column, &input).unwrap();
        }
        let (dense_root, dense_cache) = pcs
            .inner
            .pc
            .commit_owned(&pcs.inner.pp, coefficients)
            .unwrap();
        let streamed = pcs.commit_from_fn(input).unwrap();
        assert_eq!(streamed.root, dense_root);
        let (compatible, _) = pcs.inner.pc.commit_columns(&pcs.inner.pp,
            |index, output| pcs.column(index, output, &input)).unwrap();
        assert_eq!(compatible, dense_root);
        let mut native_point = point(log_n - LANES.ilog2() as usize);
        if log_n == 16 {
            let row_start = columns.ilog2() as usize;
            native_point[row_start] = F::zero();
            native_point[row_start + 1] = F::one();
        }
        let dense = pcs
            .inner
            .pc
            .open_with_reduction(&pcs.inner.pp, &dense_root, &native_point, dense_cache)
            .unwrap();
        let stream = pcs
            .inner
            .pc
            .open_rows_with_reduction(
                &pcs.inner.pp,
                &streamed.root,
                &native_point,
                streamed.cache.unwrap(),
                |index, column| pcs.column(index, column, &input),
                |first, width, output| pcs.row_block(first, width, output, &input),
            )
            .unwrap();
        // Raw Boolean source, with and without a retained tree, must produce
        // the identical native proof and Decide reduction as monomial columns.
        for retained in [false, true] {
            let cache = if retained { pcs.commit_from_fn(input).unwrap().cache } else { None };
            let optimized = pcs.inner.pc.open_boolean_rows_with_reduction(
                &pcs.inner.pp, &dense_root, &native_point, cache,
                |index, values| pcs.boolean_column(index, values, &input),
                |first, width, values| pcs.row_block(first, width, values, &input),
            ).unwrap();
            assert_eq!(dense.0, optimized.0);
            assert_eq!(dense.1.to_bytes().unwrap(), optimized.1.to_bytes().unwrap());
            let expected = pcs.inner.pc.prove_decide(&pcs.inner.pp, &pcs.inner.setup, &dense.2).unwrap();
            let actual = pcs.inner.pc.prove_decide(&pcs.inner.pp, &pcs.inner.setup, &optimized.2).unwrap();
            assert_eq!(expected.to_bytes().unwrap(), actual.to_bytes().unwrap());
        }
        assert_eq!(dense.0, stream.0);
        assert_eq!(dense.1.to_bytes().unwrap(), stream.1.to_bytes().unwrap());
        let dense_decide = pcs
            .inner
            .pc
            .prove_decide(&pcs.inner.pp, &pcs.inner.setup, &dense.2)
            .unwrap();
        let stream_decide = pcs
            .inner
            .pc
            .prove_decide(&pcs.inner.pp, &pcs.inner.setup, &stream.2)
            .unwrap();
        assert_eq!(
            dense_decide.to_bytes().unwrap(),
            stream_decide.to_bytes().unwrap()
        );
        let pending = pcs
            .inner
            .pc
            .verify_opening_reduction(
                &pcs.inner.pp,
                &dense_root,
                &native_point,
                dense.0,
                &stream.1,
            )
            .unwrap();
        assert!(pending.ok);
        assert!(
            pcs.inner
                .pc
                .verify_decide(&pcs.inner.pp, &pcs.inner.setup, &pending, &stream_decide)
                .unwrap()
        );
    }
}

#[test]
fn whole_matrix_boolean_mle_and_recompute_are_identical() {
    for (log_n, columns) in [(10, 128), (13, 8), (16, 4)] {
        let pcs = InterleavedPcs::new(log_n, columns, 32, [19; 32], 32).unwrap();
        let mut query = point(log_n);
        query[0] = F::zero();
        query[1] = F::one();
        query[log_n - 1] = F::one();
        let expected = equality_table(&query)
            .iter()
            .enumerate()
            .fold(F::zero(), |sum, (index, &weight)| {
                sum + weight.mul_prime(input(index))
            });
        let data = pcs.commit_from_fn(input).unwrap();
        let root = data.commitment();
        let proof = pcs
            .open_from_fn(data, &query, b"global test", input)
            .unwrap();
        assert_eq!(proof.claimed_value, expected);
        let bytes = proof.to_bytes().unwrap();
        let verifier = InterleavedPcs::new(log_n, columns, 32, [19; 32], 32).unwrap();
        verifier
            .verify(&root, &query, expected, &bytes, b"global test")
            .unwrap();
        let mut data = pcs.commit_from_fn(input).unwrap();
        data.discard_tree();
        let rebuilt = pcs
            .open_from_fn(data, &query, b"global test", input)
            .unwrap();
        assert_eq!(bytes, rebuilt.to_bytes().unwrap());
        let data = pcs.commit_full_recomputed_from_fn(input).unwrap();
        assert!(data.cache.is_none(), "full workspace must be released at the phase boundary");
        assert_eq!(data.commitment(), root);
        let full = pcs.open_from_fn(data, &query, b"global test", input).unwrap();
        assert_eq!(bytes, full.to_bytes().unwrap());
        let data = pcs.commit_full_recomputed_from_fn(input).unwrap();
        assert!(pcs.open_from_fn(data, &query, b"global test",
            |index| input(index) + B::one()).is_err());
        let mut bad_root = root;
        bad_root.root[0] ^= 1;
        assert!(
            verifier
                .verify(&bad_root, &query, expected, &bytes, b"global test")
                .is_err()
        );
        assert!(
            verifier
                .verify(&root, &query, expected + F::one(), &bytes, b"global test")
                .is_err()
        );
        assert!(
            verifier
                .verify(&root, &query, expected, &bytes, b"wrong context")
                .is_err()
        );
        let mut other_query = query.clone();
        other_query[0] += F::one();
        assert!(
            verifier
                .verify(&root, &other_query, expected, &bytes, b"global test")
                .is_err()
        );
        // Claimed value, conjugates, column EO, sumcheck/native proof and terminal data.
        for offset in [8, 24, 24 + LANES * 16, bytes.len() / 2, bytes.len() - 1] {
            let mut altered = bytes.clone();
            altered[offset] ^= 1;
            assert!(
                verifier
                    .verify(&root, &query, expected, &altered, b"global test")
                    .is_err(),
                "offset {offset}"
            );
        }
        assert!(
            verifier
                .verify(
                    &root,
                    &query,
                    expected,
                    &bytes[..bytes.len() - 1],
                    b"global test"
                )
                .is_err()
        );
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(
            verifier
                .verify(&root, &query, expected, &trailing, b"global test")
                .is_err()
        );
        for retained in [true, false] {
            let mut data = pcs.commit_from_fn(input).unwrap();
            if !retained { data.discard_tree(); }
            assert!(pcs.open_from_fn(data, &query, b"global test", |index| input(index) + B::one()).is_err());
        }
    }
}

#[test]
fn zero_column_runs_preserve_root_opening_and_decide() {
    // Leading, trailing and interspersed runs; partial batches; an all-zero
    // matrix. Dense code is the independent reference and never takes this path.
    for log_n in [12, 16] {
        let pcs = InterleavedPcs::new(log_n, 64, 32, [37; 32], 32).unwrap();
        let query = point(log_n - LANES.ilog2() as usize);
        for mask in [0u64, u64::MAX, 0xffff, 0xffff0000, 0xff000000ff, 1 << 63] {
            let source = |index: usize| {
                let column = index / (pcs.rows() * LANES);
                if mask & (1u64 << column) == 0 { B::zero() } else { input(index) }
            };
            let mut coefficients = vec![F::zero(); pcs.inner.packed_len()];
            for (index, column) in coefficients.chunks_mut(pcs.rows()).enumerate() {
                pcs.column(index, column, &source).unwrap();
            }
            let (root, cache) = pcs.inner.pc.commit_owned(&pcs.inner.pp, coefficients).unwrap();
            let dense = pcs.inner.pc.open_with_reduction(&pcs.inner.pp, &root, &query, cache).unwrap();
            let decide = pcs.inner.pc.prove_decide(&pcs.inner.pp, &pcs.inner.setup, &dense.2).unwrap();
            for retained in [false, true] {
                let data = pcs.commit_from_fn(source).unwrap();
                assert_eq!(root, data.root, "log_n={log_n} mask={mask:x}");
                let cache = if retained { data.cache } else { None };
                let stream = pcs.inner.pc.open_boolean_rows_with_reduction(
                    &pcs.inner.pp, &root, &query, cache,
                    |index, output| pcs.boolean_column(index, output, &source),
                    |first, width, output| pcs.row_block(first, width, output, &source),
                ).unwrap();
                assert_eq!(dense.0, stream.0);
                assert_eq!(dense.1.to_bytes().unwrap(), stream.1.to_bytes().unwrap());
                let actual = pcs.inner.pc.prove_decide(&pcs.inner.pp, &pcs.inner.setup, &stream.2).unwrap();
                assert_eq!(decide.to_bytes().unwrap(), actual.to_bytes().unwrap());
                let pending = pcs.inner.pc.verify_opening_reduction(
                    &pcs.inner.pp, &root, &query, stream.0, &stream.1,
                ).unwrap();
                assert!(pending.ok);
                assert!(pcs.inner.pc.verify_decide(&pcs.inner.pp, &pcs.inner.setup, &pending, &actual).unwrap());
            }
        }
    }
}

#[test]
fn rejects_unsupported_global_shapes_before_setup() {
    assert!(InterleavedPcs::new(38, 128, 32, [0; 32], 32).is_err());
    assert!(!InterleavedPcs::supports_dimensions(37, 16));
    for columns in [32, 64, 128] {
        assert!(InterleavedPcs::supports_dimensions(37, columns));
    }
    assert!(InterleavedPcs::new(10, 3, 32, [0; 32], 32).is_err());
}

#[test]
fn largest_interleaved_column_projection_fits_before_reduction() {
    // Double one maximal term to emulate the full parallel merge tree
    // without constructing a 70B instance or its setup.
    let rows_log = InterleavedPcs::MAX_COLUMN_INPUT_LOG - LANES.ilog2() as usize;
    let max = B::MODULUS - 1;
    let value = F::from_coefficients([B::from_u64(max as u64); LANES]);
    let mut raw: RawLanes = [0; LANES * LANES];
    accumulate_raw_lanes(&mut raw, &value, &value);
    for _ in 0..rows_log {
        raw = merge_raw_lanes(raw, raw);
    }
    let rows = 1u64 << rows_log;
    assert!(raw.iter().all(|&entry| u128::from(entry) == max * max * u128::from(rows)));
    let expected = F::from_coefficients([B::from_u64(rows); LANES]);
    assert_eq!(finish_raw_lanes(raw), [expected; LANES]);
}

#[test]
fn full_matrix_rebuild_batches_all_columns_and_preserves_queries() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    // Includes the terminal AllRows path, partial queries, and tiled WHT work.
    for (log_n, columns) in [(10, 128), (16, 16), (20, 128)] {
        let pcs = InterleavedPcs::new(log_n, columns, 32, [47; 32], 32).unwrap();
        for active_columns in [0, columns / 2 + 1, columns] {
            let source = |index| if index < active_columns * pcs.rows() * LANES { input(index) } else { B::zero() };
            let calls = AtomicUsize::new(0);
            let all_rows = |first, width, output: &mut [F]| {
                assert_eq!((first, width), (0, columns));
                calls.fetch_add(1, Ordering::Relaxed);
                pcs.row_block(first, width, output, &source)
            };
            let (root, tree) = pcs.inner.pc.commit_rows_full(&pcs.inner.pp, &all_rows).unwrap();
            drop(tree);
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            let streamed = pcs.commit_from_fn(source).unwrap();
            assert_eq!(root, streamed.root);
            let query = point(log_n - LANES.ilog2() as usize);
            let full = pcs.inner.pc.open_boolean_rows_full_with_reduction(
                &pcs.inner.pp, &root, &query,
                |index, output| pcs.boolean_column(index, output, &source), &all_rows,
            ).unwrap();
            assert_eq!(calls.load(Ordering::Relaxed), 2, "opening must rebuild once, in one full-matrix pass");
            let reference = pcs.inner.pc.open_boolean_rows_with_reduction(
                &pcs.inner.pp, &root, &query, streamed.cache,
                |index, output| pcs.boolean_column(index, output, &source),
                |first, width, output| pcs.row_block(first, width, output, &source),
            ).unwrap();
            assert_eq!(full.0, reference.0);
            assert_eq!(full.1.to_bytes().unwrap(), reference.1.to_bytes().unwrap());
            let decide = pcs.inner.pc.prove_decide(&pcs.inner.pp, &pcs.inner.setup, &full.2).unwrap();
            let expected = pcs.inner.pc.prove_decide(&pcs.inner.pp, &pcs.inner.setup, &reference.2).unwrap();
            assert_eq!(decide.to_bytes().unwrap(), expected.to_bytes().unwrap());
            let pending = pcs.inner.pc.verify_opening_reduction(&pcs.inner.pp, &root, &query, full.0, &full.1).unwrap();
            assert!(pending.ok);
            assert!(pcs.inner.pc.verify_decide(&pcs.inner.pp, &pcs.inner.setup, &pending, &decide).unwrap());
        }
    }
}

#[test]
fn bounded_row_provider_uses_eight_column_batches() {
    use std::sync::Mutex;
    for columns in [4, 8, 16, 128] {
        let pcs = InterleavedPcs::new(16, columns, 32, [53; 32], 32).unwrap();
        // The last batch mixes live and zero columns. All-zero batch skipping
        // and both query modes are covered by zero_column_runs_* above.
        let source = |index| if index < (columns - 1) * pcs.rows() * LANES { input(index) } else { B::zero() };
        let calls = Mutex::new(Vec::new());
        let (bounded, _) = pcs.inner.pc.commit_rows(&pcs.inner.pp, |first, width, output| {
            calls.lock().unwrap().push((first, width));
            pcs.row_block(first, width, output, &source)
        }).unwrap();
        let expected: Vec<_> = (0..columns).step_by(8)
            .map(|first| (first, 8.min(columns - first))).collect();
        assert_eq!(*calls.lock().unwrap(), expected);
        let (full, _) = pcs.inner.pc.commit_rows_full(&pcs.inner.pp,
            |first, width, output| pcs.row_block(first, width, output, &source)).unwrap();
        assert_eq!(bounded, full);
    }
}


#[test]
fn mixed_zero_suffix_batches_preserve_dense_root_and_proof() {
    // Include every non-power-of-two tail and a nonzero at the LAST row,
    // so a short source probe cannot incorrectly declare a column zero.
    let pcs = InterleavedPcs::new(15, 16, 32, [37; 32], 32).unwrap();
    let query = point(15);
    for active in [1, 3, 5, 7, 9, 11, 13, 15, 16] {
        let source = |index: usize| {
            let column = index / (pcs.rows() * LANES);
            if column >= active { B::zero() }
            else if index / LANES % pcs.rows() == pcs.rows() - 1 { B::one() }
            else { B::zero() }
        };
        let dense = pcs.commit_full_recomputed_from_fn(source).unwrap();
        let dense_root = dense.commitment();
        let expected = pcs.open_from_fn(dense, &query, b"mixed zero suffix", source).unwrap();
        let mut stream = pcs.commit_from_fn(source).unwrap();
        assert_eq!(stream.commitment(), dense_root, "active={active}");
        stream.discard_tree();
        let actual = pcs.open_from_fn(stream, &query, b"mixed zero suffix", source).unwrap();
        assert_eq!(actual.to_bytes().unwrap(), expected.to_bytes().unwrap(), "active={active}");
        pcs.verify(&dense_root, &query, actual.claimed_value,
            &actual.to_bytes().unwrap(), b"mixed zero suffix").unwrap();
    }
}

// Check the compact path against the original field-element callback. Include
// a non-lane-aligned prefix, a hole, a mixed batch and a wholly absent batch.
#[test]
fn compact_signed_opening_preserves_commitment_and_every_proof_byte() {
    type Digit = i16;
    let log_n = 16;
    let columns = 128;
    let n = 1usize << log_n;
    let pcs = InterleavedPcs::new(log_n, columns, 32, [7; 32], 32).unwrap();
    let point = point(log_n);
    for len in [0, 1, 66 * (n / columns) - 1, n] {
        let input: Vec<_> = (0..len).map(|index| {
            if (8..24).contains(&(index / (n / columns))) { return 0; }
            match index % 5 {
                0 => Digit::MIN,
                1 => Digit::MAX,
                2 => -1,
                _ => index.wrapping_mul(971) as Digit,
            }
        }).collect();
        let source = |i: usize| {
            let x = input.get(i).copied().unwrap_or_default() as i64;
            B::from_u64(x.rem_euclid(B::MODULUS as i64) as u64)
        };
        let reference = pcs.commit_from_fn(source).unwrap();
        let root = reference.commitment();
        let expected = pcs.open_from_fn(reference, &point, b"signed", source).unwrap();
        let wire = expected.to_bytes().unwrap();
        pcs.verify(&root, &point, expected.claimed_value, &wire, b"signed").unwrap();
        for mode in 0..3 {
            let mut data = pcs.commit_from_signed(&input, mode == 2).unwrap();
            assert_eq!(root, data.commitment());
            if mode == 1 { data.discard_tree(); }
            let actual = pcs.open_from_signed(data, &point, b"signed", &input).unwrap();
            assert_eq!(actual.claimed_value, expected.claimed_value);
            assert!(actual.to_bytes().unwrap() == wire, "len {len}, mode {mode}");
        }
    }
    assert!(pcs.commit_from_signed(&vec![0; n + 1], false).is_err());
    let data = pcs.commit_from_signed(&[1], false).unwrap();
    assert!(pcs.open_from_signed(data, &point, b"signed", &[2]).is_err());
}

#[test]
fn signed_tile_bounds_match_dense_field_arithmetic() {
    let log_n = 18 + LANES.ilog2() as usize;
    let pcs = InterleavedPcs::new(log_n, 128, 32, [13; 32], 32).unwrap();
    let rows = pcs.rows();
    let input = vec![i16::MIN; 1 << log_n];
    let data = SignedRows::new(&pcs, &input).unwrap();
    let packed = F::from_coefficients([B::from_u64(
        (i16::MIN as i64).rem_euclid(B::MODULUS as i64) as u64
    ); LANES]);
    let large = F::from_coefficients([B::from_u64(B::MODULUS as u64 - 1); LANES]);
    let folded = data.fold(&[large; 128]);
    assert!(folded.iter().all(|&x| x == F::from_u64(128) * (packed * large)));
    let vector = crate::qafold_short_pc::TopProducts::opening_vector(&data, &vec![large; rows], 128).unwrap();
    assert!(vector.iter().all(|&x| x == F::from_u64(rows as u64) * (packed * large)));
}
