				let end = first + part.instances * part.segment.n_words();
				let mut at = first;
				// A partial pack at the preceding family's end already has zero high lanes.
				while at < end && at % P::WIDTH != 0 {
					values[at / P::WIDTH]
						.set(at % P::WIDTH, part.word(at - first, &factors, prepared));
					at += 1;
				}
				if at < end {
					let full = end / P::WIDTH - values.len();
					let start = values.len();
					const BLOCK: usize = 1024;
					values.spare_capacity_mut()[..full]
						.par_chunks_mut(BLOCK)
						.enumerate()
						.for_each(|(idx, chunk)| {
							let mut local = at - first + idx * BLOCK * P::WIDTH;
							let width = part.segment.n_words();
							// Long runs share offsets across every pack of one instance.
							// Only packs that straddle instances use the per-lane lookup.
							if let Some(run) = part.run.filter(|_| width >= 2 * P::WIDTH) {
								let mut rest = chunk;
								while !rest.is_empty() {
									let instance = local / width;
									let pos = local % width;
									let n = ((width - pos) / P::WIDTH).min(rest.len());
									if n == 0 {
										rest[0].write(P::from_scalars((0..P::WIDTH).map(|j| {
											part.word(local + j, &factors, prepared)
										})));
										local += P::WIDTH;
										rest = &mut rest[1..];
										continue;
									}
									let offsets = run.offsets(instance);
									let (packs, tail) = rest.split_at_mut(n);
									for (i, slot) in packs.iter_mut().enumerate() {
										let base = pos + i * P::WIDTH;
										slot.write(P::from_scalars((0..P::WIDTH).map(|j| {
											part.run_word(base + j, &offsets, &factors, prepared)
										})));
									}
									local += n * P::WIDTH;
									rest = tail;
								}
							} else {
								for slot in chunk {
									slot.write(P::from_scalars(
										(0..P::WIDTH).map(|j| part.word(local + j, &factors, prepared)),
									));
									local += P::WIDTH;
								}
							}
						});
					// SAFETY: each disjoint chunk above writes all its slots. The run
					// loop consumes one crossing pack or n >= 1 whole packs per step.
					unsafe { values.set_len(start + full) };
					at = end / P::WIDTH * P::WIDTH;
					if at < end {
						values.push(P::from_scalars(
							(at..end).map(|i| part.word(i - first, &factors, prepared)),
						));
					}
				}
				first = end;
			}
			// Initialize only the remaining power-of-two padding. This can span
			// several GiB, so distribute its first writes across workers too.
			let padding = capacity - values.len();
			values.spare_capacity_mut()[..padding]
				.par_chunks_mut(4096)
				.for_each(|chunk| {
					for slot in chunk {
						slot.write(P::default());
					}
				});
			// SAFETY: the prefix was committed above and all padding is now initialized.
			unsafe { values.set_len(capacity) };
