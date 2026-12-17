#[test]
fn joint_mixed_segments_match_slow_wiring() {
	use binius_math::test_utils::random_field_buffer;
	use binius_spartan_verifier::wiring::evaluate_wiring_mle_public;

	let mut rng = StdRng::seed_from_u64(715);
	let public = random_scalars::<B128>(&mut rng, 8);
	let precommit = random_field_buffer::<Packed128b>(&mut rng, 4);
	let private = random_field_buffer::<Packed128b>(&mut rng, 5);
	let mut rows = generate_random_constraints(&mut rng, 4096, 8, 32);
	for (idx, row) in rows.iter_mut().enumerate().step_by(3) {
		row.b = Operand::new(smallvec::smallvec![
			WitnessIndex::precommit((idx % 13) as u32),
			WitnessIndex::public(1),
			WitnessIndex::private(3),
		]);
	}
	let [pre, prv] = committed_transposes(16, 32, &rows);
	for (segment, table) in [(WitnessSegment::Precommit, pre), (WitnessSegment::Private, prv)] {
		let reference = WiringTranspose::transpose(segment, table.size(), &rows);
		assert_eq!(table.keys_start, reference.keys_start);
		assert_eq!(table.flat_keys.len(), reference.flat_keys.len());
		for (got, expected) in table.flat_keys.iter().zip(&reference.flat_keys) {
			assert_eq!(got.constraint_idx, expected.constraint_idx);
			assert_eq!(got.operand_idx, expected.operand_idx);
		}
	}
	let lambda = B128::random(&mut rng);
	let weights = random_scalars::<B128>(&mut rng, rows.len());
	for length in [1, 1024, 1025, 4096] {
		let args = (&rows[..length], &weights[..length]);
		assert_eq!(
			public_contribution(args.0, &public, &lambda, args.1),
			evaluate_wiring_mle_public(args.0, &public, &lambda, args.1)
		);
	}
	let packed = build_mulcheck_witness(
		&GlobalAllocator,
		&rows,
		&public,
		precommit.as_view(),
		private.as_view(),
	);
	for (idx, row) in rows.iter().enumerate() {
		for (word, operand) in [(&packed.a, &row.a), (&packed.b, &row.b), (&packed.c, &row.c)] {
			let expected = eval_operand(&public, &precommit.as_view(), &private.as_view(), operand);
			assert_eq!(word.get(idx), expected);
		}
	}
}

#[test]
fn joint_pack_matches_scalar_padding_and_blinding() {
	for (log_len, len, dummy) in [(1, 1, 0), (3, 0, 2), (4, 5, 2), (4, 16, 0)] {
		let mut rng = StdRng::seed_from_u64(11);
		let values = random_scalars::<B128>(&mut rng, len);
		let mut rng = StdRng::seed_from_u64(21);
		let mut reference_rng = StdRng::seed_from_u64(21);
		let packed = crate::pack_and_blind_witness::<_, _, Packed128b>(
			&GlobalAllocator,
			log_len,
			&values,
			len,
			&crate::BlindingInfo { n_dummy_constraints: dummy },
			&mut rng,
		);
		let mut expected = values;
		for _ in 0..dummy {
			let first = B128::random(&mut reference_rng);
			let second = B128::random(&mut reference_rng);
			expected.extend([first, second, first * second]);
		}
		expected.resize(1 << log_len, B128::ZERO);
		for (idx, expected) in expected.into_iter().enumerate() {
			assert_eq!(packed.get(idx), expected);
		}
		assert_eq!(B128::random(&mut rng), B128::random(&mut reference_rng));
	}
}
