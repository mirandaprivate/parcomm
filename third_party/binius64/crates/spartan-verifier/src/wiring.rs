// Copyright 2025 Irreducible Inc.

use std::{any::TypeId, iter, rc::Rc, sync::Arc};

use binius_field::field::FieldOps;
use binius_iop::channel::TransparentEvalFn;
use binius_math::{multilinear::eq::eq_ind_partial_eval_scalars, univariate::evaluate_univariate};
use binius_spartan_frontend::constraint_system::{MulConstraint, WitnessIndex, WitnessSegment};

/// The padded matrix is shared with the prover and the symbolic verifier. Its sparse
/// segment indices contain only circuit and blinding rows, in the original row order.
#[derive(Debug)]
pub(crate) struct Wiring {
	pub(crate) constraints: Vec<MulConstraint<WitnessIndex>>,
	public: Segment,
	precommit: Segment,
	private: Segment,
	padding_start: usize,
	one_column: u32,
}

#[derive(Debug, Default)]
struct Segment {
	/// Each nonempty row records the three operand lengths in the flat column array.
	rows: Vec<(usize, [u32; 3])>,
	columns: Vec<u32>,
}

impl Segment {
	fn evaluate<F: FieldOps>(&self, rows: &[F], values: &[F]) -> [F; 3] {
		let mut acc = [F::zero(), F::zero(), F::zero()];
		let mut remaining = self.columns.as_slice();
		for &(row, lengths) in &self.rows {
			for (dst, len) in iter::zip(&mut acc, lengths) {
				if len == 0 {
					continue;
				}
				let (columns, tail) = remaining.split_at(len as usize);
				remaining = tail;
				let sum = match columns {
					&[column] => values[column as usize].clone(),
					_ => columns.iter().map(|&i| &values[i as usize]).sum::<F>(),
				};
				*dst += rows[row].clone() * sum;
			}
		}
		debug_assert!(remaining.is_empty());
		acc
	}
}

impl Wiring {
	pub(crate) fn new(
		constraints: Vec<MulConstraint<WitnessIndex>>,
		padding_start: usize,
		one_column: u32,
	) -> Self {
		let mut segments = [Segment::default(), Segment::default(), Segment::default()];
		for (row, MulConstraint { a, b, c }) in constraints[..padding_start].iter().enumerate() {
			let mut lengths = [[0u32; 3]; 3];
			for (slot, operand) in [a, b, c].into_iter().enumerate() {
				for wire in operand.wires() {
					let segment = match wire.segment {
						WitnessSegment::Public => 0,
						WitnessSegment::Precommit => 1,
						WitnessSegment::Private => 2,
					};
					segments[segment].columns.push(wire.index);
					let len = &mut lengths[segment][slot];
					*len = len.checked_add(1).expect("too many wires in one operand");
				}
			}
			for (segment, counts) in iter::zip(&mut segments, lengths) {
				if counts != [0; 3] {
					segment.rows.push((row, counts));
				}
			}
		}
		let [public, precommit, private] = segments;
		Self {
			constraints,
			public,
			precommit,
			private,
			padding_start,
			one_column,
		}
	}

	/// Only the row tensor and the batching challenge belong to an individual proof.
	/// The deferred closures own handles to the same shape and row tensor.
	pub(crate) fn evaluations<F: FieldOps + 'static>(
		self: &Arc<Self>,
		r_x: &[F],
		public: &[F],
		lambda: F,
	) -> (F, TransparentEvalFn<F>, TransparentEvalFn<F>) {
		let rows = Rc::new(eq_ind_partial_eval_scalars(r_x));
		// Symbolic channels allocate wires as they perform arithmetic. Keep their
		// original operation order, including additions of zero and the padding rows.
		let native = TypeId::of::<F>() == TypeId::of::<F::Scalar>();
		let value = if native {
			let mut acc = self.public.evaluate(&rows, public);
			if self.padding_start < rows.len() {
				// Every padding operand reads the same public column. Use its supplied
				// value so this also agrees with a direct scan on malformed inputs.
				let pad = rows[self.padding_start..].iter().sum::<F>()
					* &public[self.one_column as usize];
				for dst in &mut acc {
					*dst += &pad;
				}
			}
			evaluate_univariate(&acc, &lambda)
		} else {
			evaluate_wiring_mle_public(&self.constraints, public, &lambda, &rows)
		};
		let transparent = |segment| -> TransparentEvalFn<F> {
			let wiring = Arc::clone(self);
			let rows = Rc::clone(&rows);
			let lambda = lambda.clone();
			Box::new(move |point| {
				if !native {
					return evaluate_segment_wiring_mle(
						&wiring.constraints,
						segment,
						&lambda,
						&rows,
						point,
					);
				}
				let matrix = match segment {
					WitnessSegment::Precommit => &wiring.precommit,
					WitnessSegment::Private => &wiring.private,
					WitnessSegment::Public => unreachable!(),
				};
				let columns = eq_ind_partial_eval_scalars(point);
				evaluate_univariate(&matrix.evaluate(&rows, &columns), &lambda)
			})
		};
		(
			value,
			transparent(WitnessSegment::Precommit),
			transparent(WitnessSegment::Private),
		)
	}
}

/// Returns a closure that evaluates the wiring transparent polynomial for a specific segment.
///
/// The closure evaluates the wiring MLE at a challenge point drawn during the BaseFold opening.
/// The three operand contributions are batched together with the challenge `lambda`.
/// The multiplication constraints and the eq-indicator evaluation at `r_x` are shared via `Rc`.
/// Sharing lets the closure own them and be `'static`.
/// The opening is deferred, so the closure must outlive this call.
pub fn eval_transparent<F: FieldOps + 'static>(
	mul_constraints: Rc<[MulConstraint<WitnessIndex>]>,
	segment: WitnessSegment,
	r_x_tensor: Rc<[F]>,
	lambda: F,
) -> TransparentEvalFn<F> {
	Box::new(move |r_y: &[F]| {
		evaluate_segment_wiring_mle(&mul_constraints, segment, &lambda, &r_x_tensor, r_y)
	})
}

/// Evaluates the wiring MLE for a specific segment at a point (r_x, r_y).
///
/// `r_x_tensor` is the equality indicator expanded at r_x, one scalar per vertex.
/// Accepting it as a parameter avoids recomputing it for every segment sharing that r_x.
pub fn evaluate_segment_wiring_mle<F: FieldOps>(
	mul_constraints: &[MulConstraint<WitnessIndex>],
	segment: WitnessSegment,
	lambda: &F,
	r_x_tensor: &[F],
	r_y: &[F],
) -> F {
	let mut acc = [F::zero(), F::zero(), F::zero()];

	let r_y_tensor = eq_ind_partial_eval_scalars(r_y);
	for (r_x_tensor_i, MulConstraint { a, b, c }) in iter::zip(r_x_tensor, mul_constraints) {
		for (dst, operand) in iter::zip(&mut acc, [a, b, c]) {
			let r_y_tensor_sum = operand
				.wires()
				.iter()
				.flat_map(|index| {
					if index.segment == segment {
						Some(r_y_tensor[index.index as usize].clone())
					} else {
						None
					}
				})
				.sum::<F>();
			*dst += r_x_tensor_i.clone() * r_y_tensor_sum;
		}
	}

	evaluate_univariate(&acc, lambda)
}

/// Evaluates the public segment's contribution to the wiring MLE.
///
/// `r_x_tensor` is the eq-indicator partial evaluation at r_x.
pub fn evaluate_wiring_mle_public<F: FieldOps>(
	mul_constraints: &[MulConstraint<WitnessIndex>],
	public: &[F],
	lambda: &F,
	r_x_tensor: &[F],
) -> F {
	let mut acc = [F::zero(), F::zero(), F::zero()];
	for (r_x_tensor_i, MulConstraint { a, b, c }) in iter::zip(r_x_tensor, mul_constraints) {
		for (dst, operand) in iter::zip(&mut acc, [a, b, c]) {
			let public_sum = operand
				.wires()
				.iter()
				.flat_map(|index| {
					if index.segment == WitnessSegment::Public {
						Some(public[index.index as usize].clone())
					} else {
						None
					}
				})
				.sum::<F>();
			*dst += r_x_tensor_i.clone() * public_sum;
		}
	}

	evaluate_univariate(&acc, lambda)
}

#[cfg(test)]
mod tests {
	use binius_field::{Field, Ghash128b as F};
	use binius_spartan_frontend::constraint_system::{ConstraintSystem, Operand};

	use super::*;
	use crate::constraint_system::{BlindingInfo, ConstraintSystemPadded};

	#[test]
	fn indexed_wiring_matches_direct_scans() {
		let mixed = MulConstraint {
			a: Operand::new(
				[
					WitnessIndex::public(0),
					WitnessIndex::public(3),
					WitnessIndex::precommit(1),
					WitnessIndex::private(1),
					WitnessIndex::private(3),
				]
				.into_iter()
				.collect(),
			),
			b: Operand::new(
				[WitnessIndex::precommit(0), WitnessIndex::precommit(1)]
					.into_iter()
					.collect(),
			),
			c: WitnessIndex::private(2).into(),
		};
		let empty = MulConstraint {
			a: Operand::default(),
			b: Operand::default(),
			c: Operand::default(),
		};
		// Four blinding rows bring these cases to six and eight rows, respectively.
		for n_rows in [2, 4] {
			let mut constraints = vec![empty.clone(); n_rows];
			constraints[1] = mixed.clone();
			let cs = ConstraintSystem::new(vec![F::ZERO, F::ONE], 2, 2, 4, 2, constraints, 1);
			let padded = ConstraintSystemPadded::new(cs, BlindingInfo::default());
			let cloned = padded.clone();
			assert!(Arc::ptr_eq(padded.wiring.as_ref().unwrap(), cloned.wiring.as_ref().unwrap()));
			let matrix = cloned.mul_constraints();
			assert_eq!(matrix.len(), 8);
			// Deliberately vary the one column as well as the batching challenge.
			for lambda in [F::ZERO, F::ONE, F::new(23)] {
				let public = [F::new(5), lambda, F::new(17), F::new(19)];
				let point = [F::new(2), F::new(3), F::new(7)];
				let rows = eq_ind_partial_eval_scalars(&point);
				let (value, precommit, private) =
					padded.wiring.as_ref().unwrap().evaluations(&point, &public, lambda);
				assert_eq!(
					value,
					evaluate_wiring_mle_public(matrix, &public, &lambda, &rows)
				);
				let pre = [F::new(11), F::new(13), F::new(29)];
				let secret = [F::new(31), F::new(37), F::new(41), F::new(43)];
				for (segment, eval, at) in [
					(WitnessSegment::Precommit, precommit, pre.as_slice()),
					(WitnessSegment::Private, private, secret.as_slice()),
				] {
					assert_eq!(
						eval(at),
						evaluate_segment_wiring_mle(matrix, segment, &lambda, &rows, at)
					);
				}
			}
		}
	}
}
