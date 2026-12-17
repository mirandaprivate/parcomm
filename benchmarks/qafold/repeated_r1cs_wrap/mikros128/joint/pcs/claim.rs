		// The incoming claim is R(0) + R(1). Sum the cheaper side and
		// recover the other, including pairs padded with absent oracles.
		// Both lifted diagonal terms are already in the claim.
		let mut costs = [0usize; 2];
		for (i, node) in nodes.iter().enumerate() {
			if let Some(node) = node {
				costs[i & 1] += node.message.len();
			}
		}
		let side = usize::from(costs[1] <= costs[0]);
		let diagonal = nodes.iter().skip(side).step_by(2)
			.flatten().map(inner_product).sum::<F>();
		let y_1 = if side == 1 { diagonal } else { claim - diagonal };
		let mut y_inf = claim;
		for pair in nodes.chunks_exact(2) {
			match (&pair[0], &pair[1]) {
				(Some(lo), Some(hi)) => y_inf += cross_terms(lo, hi),
				(None, Some(_)) => unreachable!("absent oracles trail the present ones"),
				_ => {}
			}
		}

