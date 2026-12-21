//! Contract repeated implicit wiring without expanding template-local terms.
//! For a stride s, split each address at B = next_power_of_two(s). Instances
//! separated by B/gcd(B,s) start at the same low address. For a fixed residue
//! the low equality weights are shared, and an offset within the template
//! adds at most one carry to the high address. Row and private-word carries
//! are independent. This works for unaligned starts and incomplete last runs.

use binius_core::constraint_system::{
	ConstraintSystem, Operand, ValueIndex, ValueSegment,
	implicit::{Family, RowCounts},
};
use binius_field::FieldOps;
use binius_math::multilinear::eq::eq_ind_partial_eval_scalars;

use super::{EqFactors, LOG_OPERANDS};
use crate::reduction::OPERATION_ARITIES;

fn period(stride: usize) -> usize {
	let stride = stride.max(1);
	stride.next_power_of_two() >> stride.trailing_zeros()
}

/// Bound scratch space and leave singleton control circuits on the direct path.
pub(super) fn eligible(family: &Family) -> bool {
	const LIMIT: usize = 4096;
	let cs = &family.template;
	let mut strides = cs.row_counts().into_iter().chain([cs.n_private]);
	family.instances > 1
		&& cs.n_inout <= LIMIT
		&& strides.all(|s| s <= LIMIT && period(s) <= family.instances)
}

struct Axis<E> {
	bits: usize,
	low: Vec<E>,
	high: EqFactors<E>,
}

impl<E: FieldOps> Axis<E> {
	fn new(point: &[E], stride: usize) -> Self {
		let bits = stride.next_power_of_two().ilog2() as usize;
		let (low, high) = point.split_at(bits);
		Self {
			bits,
			low: eq_ind_partial_eval_scalars(low),
			high: EqFactors::new(high),
		}
	}

	const fn split(&self, index: usize) -> (usize, usize) {
		(index & (self.low.len() - 1), index >> self.bits)
	}
}

// The two indices of local are the row carry and the private-word carry.
// Keep separate lists per carry. A port often contributes to only one
// of the two row blocks, including when the template straddles both.
struct Coefficients<E> {
	fixed: [E; 2],
	local: [[E; 2]; 2],
	ports: [Vec<(ValueIndex, E)>; 2],
	slots: Vec<[Option<usize>; 2]>,
}

impl<E: FieldOps> Coefficients<E> {
	fn new(port_count: usize) -> Self {
		let zero = [E::zero(), E::zero()];
		Self {
			fixed: zero.clone(),
			local: [zero.clone(), zero],
			ports: [Vec::new(), Vec::new()],
			slots: vec![[None; 2]; port_count],
		}
	}

	fn add_port(&mut self, value: ValueIndex, carry: usize, weight: E) {
		let ports = &mut self.ports[carry];
		let slot = self.slots[value.index() as usize][carry].get_or_insert_with(|| {
			ports.push((value, E::zero()));
			ports.len() - 1
		});
		ports[*slot].1 += weight;
	}
}

pub(super) struct Weights<'a, E> {
	pub header: &'a ConstraintSystem,
	pub inner: &'a [E],
	pub outer: &'a [E],
	pub words: &'a EqFactors<E>,
	pub word_point: &'a [E],
	pub row_point: &'a [E],
}

impl<E: FieldOps> Weights<'_, E> {
	fn word(&self, index: ValueIndex) -> E {
		let absolute = self.header.word_offset(index);
		let public = self.header.n_public_values();
		let hidden = 1usize << (self.word_point.len() - 1);
		self.words.get(if absolute < public {
			absolute
		} else {
			hidden + (absolute - public)
		})
	}

	// Shift and constant weights depend on the challenge but not on the
	// alignment of an instance. Compute them once per template and proof.
	fn terms(
		&self,
		family: &Family,
		rows: &[&[Operand]],
		column: usize,
	) -> Vec<(usize, ValueIndex, E)> {
		let mut terms = Vec::new();
		for (row, operands) in rows.iter().enumerate() {
			for (offset, operand) in operands.iter().enumerate() {
				for term in operand {
					let slot = (term.inner().index() << LOG_OPERANDS) | (column + offset);
					let mut weight = self.inner[slot].clone() * &self.outer[term.outer().index()];
					let value = term.value_index;
					if value.segment() == ValueSegment::Constant {
						weight *= self.word(family.resolve(0, value));
					}
					terms.push((row, value, weight));
				}
			}
		}
		terms
	}

	/// Sum the low-coordinate terms once for all instances with these offsets.
	fn coefficients(
		port_count: usize,
		terms: &[(usize, ValueIndex, E)],
		(row_axis, row_low): (&Axis<E>, usize),
		(private, word_low): (&Axis<E>, usize),
	) -> Coefficients<E> {
		let mut coeff = Coefficients::new(port_count);
		for &(index, value, ref factor) in terms {
			let (lo, carry) = row_axis.split(row_low + index);
			let weight = factor.clone() * &row_axis.low[lo];
			match value.segment() {
				ValueSegment::Constant => coeff.fixed[carry] += weight,
				ValueSegment::Private => {
					let (pos, high) = private.split(word_low + value.index() as usize);
					coeff.local[carry][high] += weight * &private.low[pos];
				}
				ValueSegment::InOut => coeff.add_port(value, carry, weight),
				ValueSegment::Scratch => unreachable!("invalid scratch reference"),
			}
		}
		coeff
	}

	pub(super) fn contract(
		&self,
		family: &Family,
		next: &mut [usize; 4],
		accumulate: &mut impl FnMut(E, E),
	) {
		let cs = &family.template;
		let private = Axis::new(self.word_point, cs.n_private);
		let hidden = 1usize << (self.word_point.len() - 1);
		let private_start = if cs.n_private == 0 {
			0
		} else {
			hidden + family.resolve(0, ValueIndex::private(0)).index() as usize
		};
		let kinds: [Vec<&[Operand]>; 4] = [
			cs.zero_constraints
				.iter()
				.map(|row| row.0.as_slice())
				.collect(),
			cs.and_constraints
				.iter()
				.map(|row| row.0.as_slice())
				.collect(),
			cs.imul_constraints
				.iter()
				.map(|row| row.0.as_slice())
				.collect(),
			cs.bmul_constraints
				.iter()
				.map(|row| row.0.as_slice())
				.collect(),
		];
		for (kind, rows) in kinds.iter().enumerate() {
			let stride = rows.len();
			if stride == 0 {
				continue;
			}
			let column: usize = OPERATION_ARITIES[..kind].iter().sum();
			let row_axis = Axis::new(self.row_point, stride);
			let step = period(stride).max(period(cs.n_private));
			let terms = self.terms(family, rows, column);
			for phase in 0..step {
				let (row_low, _) = row_axis.split(next[kind] + phase * stride);
				let (word_low, _) = private.split(private_start + phase * cs.n_private);
				let row_blocks = 1 + usize::from(row_low + stride > row_axis.low.len());
				let word_blocks = 1 + usize::from(word_low + cs.n_private > private.low.len());
				let coeff = Self::coefficients(
					cs.n_inout,
					&terms,
					(&row_axis, row_low),
					(&private, word_low),
				);
				for instance in (phase..family.instances).step_by(step) {
					let (_, row_high) = row_axis.split(next[kind] + instance * stride);
					let (_, word_high) = private.split(private_start + instance * cs.n_private);
					let mut sum = coeff.fixed.clone();
					for block in 0..word_blocks {
						let word = private.high.get(word_high + block);
						for carry in 0..row_blocks {
							sum[carry] += coeff.local[carry][block].clone() * &word;
						}
					}
					for (total, ports) in sum.iter_mut().zip(&coeff.ports).take(row_blocks) {
						for (value, weight) in ports {
							*total += weight.clone() * self.word(family.resolve(instance, *value));
						}
					}
					for (carry, contribution) in sum.into_iter().take(row_blocks).enumerate() {
						accumulate(row_axis.high.get(row_high + carry), contribution);
					}
				}
			}
			next[kind] += stride * family.instances;
		}
	}
}
