		let period = 1usize << (shape.log_period - P::LOG_WIDTH);
		let g = words_of(&small.message);
		let t = words_of(&small.transparent);
		let weight = P::broadcast(c_big);

		// In characteristic two the weights sum to one. On the overlap
		// small + weight * (big + small) costs one multiply instead of two.
		let span = period.min(2048);
		big.message.as_mut().par_chunks_mut(span)
			.zip_eq(big.transparent.as_mut().par_chunks_mut(span))
			.enumerate()
			.for_each(|(task, (left, right))| {
				let start = task * span;
				let pos = start & (period - 1);
				let mix = |dst: &mut [P], src: &[P], offset: usize| {
					let count = src.len().saturating_sub(offset).min(dst.len());
					let (overlap, rest) = dst.split_at_mut(count);
					if count > 0 {
						for (x, &y) in overlap.iter_mut().zip(&src[offset..offset + count]) {
							*x = y + weight * (*x + y);
						}
					}
					for x in rest {
						*x *= weight;
					}
				};
				mix(left, &g, pos);
				mix(right, &t, start);
			});
