// Regroup the rows of the lifted small node into tasks even if the
// whole domain is a single period. Only the first period contains t_S.
fn cross_terms<P, A, F>(lo: &IndexNode<P, A>, hi: &IndexNode<P, A>) -> F
where
	A: Allocator,
	F: Field,
	P: PackedField<Scalar = F>,
{
	let (_, big, small) = split(lo, hi);
	let shape = shape(big, small);
	if shape.log_period < P::LOG_WIDTH {
		let mut cross = F::ZERO;
		for x in 0..1usize << shape.n_big {
			let pos = x & ((1usize << shape.log_period) - 1);
			if pos < 1 << shape.n_small {
				cross += small.message.get(pos) * big.transparent.get(x);
			}
			if x < 1 << shape.n_small {
				cross += big.message.get(x) * small.transparent.get(x);
			}
		}
		return cross;
	}

	let g = words_of(&small.message);
	let t = words_of(&small.transparent);
	let period = 1usize << (shape.log_period - P::LOG_WIDTH);
	let big_g = big.message.as_ref();
	let big_t = big.transparent.as_ref();
	let span = g.len().min(2048);
	let per_block = g.len() / span;
	let jobs = per_block * (big_t.len() / period);
	let sum = (0..jobs)
		.into_par_iter()
		.map(|job| {
			let part = job % per_block * span;
			let start = job / per_block * period + part;
			let mut acc = <P as WideMul>::Output::default();
			for (&x, &y) in g[part..part+span].iter().zip(&big_t[start..start+span]) {
				acc += P::wide_mul(x, y);
			}
			if job < per_block {
				for (&x, &y) in t[part..part+span].iter().zip(&big_g[part..part+span]) {
					acc += P::wide_mul(x, y);
				}
			}
			acc
		})
		.sum::<<P as WideMul>::Output>();
	P::reduce(sum).iter().sum()
}
