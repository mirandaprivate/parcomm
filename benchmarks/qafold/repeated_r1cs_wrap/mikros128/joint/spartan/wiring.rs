/// Count both committed segments together, then fill backwards. Each count becomes
/// a row end after the prefix sum and a row start after the reverse traversal.
/// This preserves key order without a temporary Vec per wire or a cursor copy.
pub fn committed_transposes(
	precommit_size: usize,
	private_size: usize,
	constraints: &[MulConstraint<WitnessIndex>],
) -> [WiringTranspose; 2] {
	let mut offsets = [vec![0u32; precommit_size], vec![0u32; private_size]];
	for MulConstraint { a, b, c } in constraints {
		for operand in [a, b, c] {
			for wire in operand.wires() {
				let segment = match wire.segment {
					WitnessSegment::Precommit => 0,
					WitnessSegment::Private => 1,
					WitnessSegment::Public => continue,
				};
				let count = &mut offsets[segment][wire.index as usize];
				*count = count.checked_add(1).expect("too many wiring keys");
			}
		}
	}
	let mut result = offsets.map(|mut keys_start| {
		let mut end = 0u32;
		for count in &mut keys_start {
			end = end.checked_add(*count).expect("too many wiring keys");
			*count = end;
		}
		let flat_keys = vec![Key { operand_idx: 0, constraint_idx: 0 }; end as usize];
		WiringTranspose {
			log_size: checked_log_2(keys_start.len()),
			keys_start,
			flat_keys,
		}
	});
	for (idx, MulConstraint { a, b, c }) in constraints.iter().enumerate().rev() {
		for (operand_idx, operand) in [a, b, c].into_iter().enumerate().rev() {
			for wire in operand.wires().iter().rev() {
				let transpose = match wire.segment {
					WitnessSegment::Precommit => &mut result[0],
					WitnessSegment::Private => &mut result[1],
					WitnessSegment::Public => continue,
				};
				let cursor = &mut transpose.keys_start[wire.index as usize];
				*cursor -= 1;
				transpose.flat_keys[*cursor as usize] = Key {
					operand_idx: operand_idx as u8,
					constraint_idx: u32::try_from(idx).expect("constraint index overflow"),
				};
			}
		}
	}
	result
}

/// The public contribution is linear in the weighted constraint rows, including
/// batching at lambda. Reuse the verifier's formula on contiguous row blocks.
pub fn public_contribution<F: Field>(
	constraints: &[MulConstraint<WitnessIndex>],
	public: &[F],
	lambda: &F,
	weights: &[F],
) -> F {
	use binius_spartan_verifier::wiring::evaluate_wiring_mle_public;
	const BLOCK: usize = 1024;
	assert_eq!(constraints.len(), weights.len());
	if constraints.len() <= BLOCK {
		return evaluate_wiring_mle_public(constraints, public, lambda, weights);
	}
	constraints
		.par_chunks(BLOCK)
		.zip(weights.par_chunks(BLOCK))
		.map(|(rows, tensor)| evaluate_wiring_mle_public(rows, public, lambda, tensor))
		.sum()
}
