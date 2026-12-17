// Reverse the transparent in place and consume both sides of each swap
// for the ordinary and masked claims before evicting the cache lines.
fn reverse_and_pair<P: PackedField>(
	message: &[P],
	mask: &[P],
	transparent: &mut [P],
) -> (P::Scalar, P::Scalar) {
	use binius_field::WideMul;
	use binius_utils::rayon::{
		prelude::*,
		task_size::{IndexedParallelIteratorExt, WorkPerItem},
	};

	assert_eq!(message.len(), mask.len());
	assert_eq!(message.len(), transparent.len());
	assert!(message.len() >= 2 && message.len().is_power_of_two());
	let n = message.len();
	let (lo, hi) = transparent.split_at_mut(n / 2);
	let zero = || (<P as WideMul>::Output::default(), <P as WideMul>::Output::default());
	let reverse = |x: P| P::from_fn(|lane| x.get(P::WIDTH - 1 - lane));
	let (plain, hidden) = lo.par_iter_mut()
		.zip_eq(hi.par_iter_mut().rev())
		.enumerate()
		.with_min_task(WorkPerItem::FieldMuls)
		.fold(zero, |(mut plain, mut hidden), (i, (left, right))| {
			let j = n - 1 - i;
			let (x, y) = (reverse(*right), reverse(*left));
			*left = x;
			*right = y;
			plain += P::wide_mul(message[i], x) + P::wide_mul(message[j], y);
			hidden += P::wide_mul(mask[i], x) + P::wide_mul(mask[j], y);
			(plain, hidden)
		})
		.reduce(zero, |(x, y), (u, v)| (x + u, y + v));
	(P::reduce(plain).iter().sum(), P::reduce(hidden).iter().sum())
}
