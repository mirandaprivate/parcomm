// Copyright 2026 The Binius Developers

//! The oracle-index rounds of the batched BaseFold sumcheck, run on the per-round buffers.
//!
//! The batched sumcheck runs on `G(X, Z) = Σ_r G_r↑(X) · eq(r, Z)` and `T(X, Z) = Σ_r T_r↑(X) ·
//! eq(r, Z)`, and binds the oracle-index variables `Z` first. Materializing `G` and `T` costs
//! `2^(n_vars + log_n_oracles)` entries each. These rounds instead bind `Z` directly on the
//! per-round buffers: each round pairs oracle `2k` with oracle `2k + 1`, writes the round
//! polynomial from the pair's cross terms, and folds the pair at the challenge into one buffer.
//!
//! ## Lift and repeat
//!
//! A node holds a message `g` and a transparent `t` of `n` variables each, and stands for
//!
//! ```text
//! G↑(x) = g[x mod 2^w]  if (x mod 2^w) < 2^n, else 0
//! T↑(x) = t[x]          if x < 2^n,           else 0
//! ```
//!
//! over `x < 2^n_vars`, where `w >= n` is the node's `log_w`: the message sits in the low `2^n`
//! entries of each `2^w` block, and the block repeats. For a round oracle `w = n + log_lift`.
//!
//! The merge of a pair is `lo + α(lo + hi)` of the two lifted functions. The larger node (by `n`)
//! has the larger `w`, so the merge is again a node of the same form with `n` and `w` of the larger
//! one, and it is written in place over the larger node's buffers.

use binius_alloc::Allocator;
use binius_field::{Field, PackedField, WideMul};
use std::borrow::Cow;
use binius_ip::sumcheck::RoundCoeffs;
use binius_ip_prover::sumcheck::round_evals::RoundEvals;
use binius_math::FieldBuffer;
use binius_utils::rayon::{
	prelude::*,
	task_size::{IndexedParallelIteratorExt, WorkPerItem},
};

/// One oracle's (or merged group's) message and transparent, with the repeat period of the message.
pub struct IndexNode<P: PackedField, A: Allocator> {
	/// The message `g`, of `n` variables.
	pub message: FieldBuffer<P, A::Vec<P>>,
	/// The transparent `t`, of the same `n` variables.
	pub transparent: FieldBuffer<P, A::Vec<P>>,
	/// `w`, the log of the message's repeat period.
	pub log_w: usize,
}

impl<P: PackedField, A: Allocator> IndexNode<P, A> {
	const fn log_len(&self) -> usize {
		self.message.log_len()
	}
}

/// Which side of a pair is the larger node.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Big {
	Lo,
	Hi,
}

/// Binds the oracle-index variables of `nodes`, which are indexed by oracle with absent trailing
/// oracles `None`, and returns the single merged node.
///
/// `round` is called once per bound variable with that round's polynomial and returns the verifier
/// challenge. The sum claim is `claim`, and the claim after the last round is returned too.
pub fn bind_oracle_index_variables<P, A, F>(
	mut nodes: Vec<Option<IndexNode<P, A>>>,
	mut claim: F,
	mut round: impl FnMut(&RoundCoeffs<F>) -> F,
) -> (IndexNode<P, A>, F)
where
	A: Allocator,
	F: Field,
	P: PackedField<Scalar = F>,
{
	assert!(nodes.len().is_power_of_two());
	while nodes.len() > 1 {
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

		let coeffs = RoundEvals::<F, 2>([y_1, y_inf]).interpolate(claim);
		let challenge = round(&coeffs);
		claim = coeffs.evaluate(&challenge);

		nodes = nodes
			.chunks_mut(2)
			.map(|pair| match (pair[0].take(), pair[1].take()) {
				(Some(lo), Some(hi)) => Some(fold_pair(lo, hi, challenge)),
				(Some(mut lo), None) => {
					// `lo + α(lo + 0)`
					let scale = P::broadcast(F::ONE + challenge);
					scale_in_place(&mut lo.message, scale);
					scale_in_place(&mut lo.transparent, scale);
					Some(lo)
				}
				(None, None) => None,
				(None, Some(_)) => unreachable!("absent oracles trail the present ones"),
			})
			.collect();
	}

	let node = nodes
		.pop()
		.flatten()
		.expect("the first oracle is always present");
	(node, claim)
}

fn scale_in_place<P: PackedField>(
	buffer: &mut FieldBuffer<P, impl std::ops::DerefMut<Target = [P]>>,
	scale: P,
) {
	buffer
		.as_mut()
		.par_iter_mut()
		.with_min_task(WorkPerItem::FieldMuls)
		.for_each(|word| *word *= scale);
}

/// `<g, t>` of one node.
fn inner_product<P: PackedField, A: Allocator>(node: &IndexNode<P, A>) -> P::Scalar {
	binius_math::inner_product::inner_product_par(&node.message, &node.transparent)
}

/// The geometry of merging a smaller node into a larger one.
struct Shape {
	n_big: usize,
	n_small: usize,
	/// `min(w_small, n_big)`: the repeat period of the small node's message, within `x < 2^n_big`.
	log_period: usize,
}

fn shape<P: PackedField, A: Allocator>(big: &IndexNode<P, A>, small: &IndexNode<P, A>) -> Shape {
	assert!(small.log_len() <= big.log_len());
	assert!(small.log_w <= big.log_w); // nested supports
	Shape {
		n_big: big.log_len(),
		n_small: small.log_len(),
		log_period: small.log_w.min(big.log_len()),
	}
}

const fn split<'a, P: PackedField, A: Allocator>(
	lo: &'a IndexNode<P, A>,
	hi: &'a IndexNode<P, A>,
) -> (Big, &'a IndexNode<P, A>, &'a IndexNode<P, A>) {
	if lo.log_len() >= hi.log_len() {
		(Big::Lo, lo, hi)
	} else {
		(Big::Hi, hi, lo)
	}
}

/// The small node's message lifted to a single block of the repeat, as words.
///
/// A node narrower than one packed word gets a single word, zero past its length.
fn words_of<P: PackedField>(
	buffer: &FieldBuffer<P, impl std::ops::Deref<Target = [P]>>,
) -> Cow<'_, [P]> {
	if buffer.log_len() >= P::LOG_WIDTH {
		Cow::Borrowed(buffer.as_ref())
	} else {
		Cow::Owned(vec![P::from_scalars(buffer.iter_scalars())])
	}
}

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

/// Folds `lo + α(lo + hi)` of the pair in place into the larger node's buffers.
fn fold_pair<P, A, F>(lo: IndexNode<P, A>, hi: IndexNode<P, A>, alpha: F) -> IndexNode<P, A>
where
	A: Allocator,
	F: Field,
	P: PackedField<Scalar = F>,
{
	let (big_side, mut big, small) = if lo.log_len() >= hi.log_len() {
		(Big::Lo, lo, hi)
	} else {
		(Big::Hi, hi, lo)
	};
	let shape = shape(&big, &small);

	// The result is `c_big · big + c_small · small↑`.
	let (c_big, c_small) = match big_side {
		Big::Lo => (F::ONE + alpha, alpha),
		Big::Hi => (alpha, F::ONE + alpha),
	};

	if shape.log_period >= P::LOG_WIDTH {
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
	} else {
		let period_mask = (1usize << shape.log_period) - 1;
		for x in 0..1usize << shape.n_big {
			let position = x & period_mask;
			let small_g = if position < 1 << shape.n_small {
				small.message.get(position)
			} else {
				F::ZERO
			};
			let small_t = if x < 1 << shape.n_small {
				small.transparent.get(x)
			} else {
				F::ZERO
			};
			big.message
				.set(x, c_big * big.message.get(x) + c_small * small_g);
			big.transparent
				.set(x, c_big * big.transparent.get(x) + c_small * small_t);
		}
	}
	big
}
