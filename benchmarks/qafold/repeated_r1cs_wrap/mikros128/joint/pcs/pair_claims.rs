	let mut s = F::ZERO;
	let mut s_prime = F::ZERO;
	for (committed, transparent, layout) in izip!(&committed_oracles, &mut transparents, layouts) {
		let (ordinary, masked) = match &committed.mask {
			Some(mask) if transparent.log_len() > P::LOG_WIDTH => reverse_and_pair(
				committed.message.as_ref(), mask.as_ref(), transparent.as_mut(),
			),
			Some(mask) => {
				// A partial packed word may have unused lanes. Keep the
				// reference permutation and length-aware reductions here.
				permute_to_zk_commit_order(transparent.as_mut_view());
				(inner_product_par(&committed.message, transparent), inner_product_par(mask, transparent))
			}
			None => {
				debug_assert!(!layout.is_zk);
				let product = inner_product_par(&committed.message, transparent);
				(product, product)
			}
		};
		s += ordinary;
		s_prime += masked;
	}

