// Copyright 2026 The Binius Developers

use std::sync::Arc;

use binius_core::constraint_system::{ConstraintSystem, InoutSegment, Operand, implicit::Implicit};
use binius_field::{BinaryField, FieldOps, WideMul, util::FieldFn};
use binius_math::{
	line::extrapolate_line,
	multilinear::{
		eq::{eq_ind_partial_eval_scalars, eq_ind_zero},
		sparse::{
			SparseBitVector, evaluate_sparse_b1_multilinear, evaluate_sparse_b1_multilinear_native,
		},
	},
};
use getset::{CopyGetters, Getters};

use super::LOG_SHIFT_COUNT;
use crate::reduction::{LOG_OPERANDS, log_constraint_point};

mod control;
mod factored;

/// The address bits below the word index: the operand column, then the inner and outer shift.
const LOG_TERM_BITS: usize = LOG_OPERANDS + 2 * LOG_SHIFT_COUNT;

/// The wiring matrix as two bit vectors, one per committed segment, with the widths of the point
/// they are read at.
///
/// With implicit templates the two vectors carry only the point widths. Their
/// index slices stay empty and the evaluator reads terms from the templates.
///
/// Each set bit is one operand term, at the address
///
/// ```text
/// bits, low to high:  operand (LOG_OPERANDS) | inner shift (9) | outer shift (9) | word | constraint
/// ```
///
/// A shift slot is [`Shift::index`](binius_core::constraint_system::Shift::index). The word index
/// is relative to its segment, `log_public_words` wide for the public vector and
/// `log_segment_words` wide for the hidden one. The constraint index is `log_constraint_point`
/// wide. The operand column runs over each operation's operands in `[zero, bitand, intmul,
/// binmul]` order. A term listed twice cancels.
///
/// The bit order is the order of the point the shift reduction evaluates the vectors at, so this
/// is the one place that fixes the layout.
///
/// # The wiring multilinear
///
/// As a [`FieldFn`], this evaluates the two vectors joined on the segment selector:
///
/// ```text
/// W = extrapolate_line(eq(0, r_y[log_public_words..]) · P(point_pub), H(point_hid), r_segment)
///
/// point_hid = operand_batch | r_s_inner | r_v_inner | r_s_outer | r_v_outer | r_y | r_x
/// point_pub = the same with r_y cut to log_public_words
/// ```
///
/// Its input is `r_segment` followed by `point_hid`. The public segment spans a prefix of the
/// word-index space, so its point drops the coordinates above it, which read as zero.
///
/// The bit-index factors every shift scalar is scaled by are left out: they depend on prover
/// messages, so [`check_eval`](super::check_eval) multiplies them in outside.
#[derive(Debug, Clone, Getters, CopyGetters)]
pub struct WiringInfo {
	/// Present only for the shared, unexpanded family representation.
	implicit: Option<Arc<Implicit>>,
	control: Option<Arc<control::Control>>,
	deferred_only: bool,
	/// The terms whose word lies in the public segment.
	#[getset(get = "pub")]
	public_segment: SparseBitVector<u128>,
	/// The terms whose word lies in the hidden segment.
	#[getset(get = "pub")]
	hidden_segment: SparseBitVector<u128>,
	/// The word-index variables the public segment spans.
	#[getset(get_copy = "pub")]
	log_public_words: usize,
	/// The word-index variables the shift reduction runs over, the wider of the two segments'
	/// spans: the length of `r_y`.
	#[getset(get_copy = "pub")]
	log_segment_words: usize,
	/// The constraint-index variables: the length of `r_x`.
	#[getset(get_copy = "pub")]
	log_constraint_point: usize,
}

impl WiringInfo {
	/// Lays out the wiring matrix of `cs`, with its inout values in `inout`.
	///
	/// # Panics
	///
	/// Panics if the wiring address requires more than 127 bits. This is a sparse
	/// coordinate width only. Neither segment allocates a dense hypercube.
	pub fn new(cs: &ConstraintSystem, inout: InoutSegment) -> Self {
		let log_public_words = cs.log_public_words(inout);
		let log_segment_words = cs.log_segment_words(inout);
		let log_constraint_point = log_constraint_point(cs);
		let log_words = [log_public_words, log_segment_words];
		let log_lens = log_words.map(|log_words| LOG_TERM_BITS + log_words + log_constraint_point);
		assert!(
			log_lens[1] < u128::BITS as usize,
			"the wiring address needs {} bits; at most 127 fit",
			log_lens[1]
		);

		// Each operand term's segment and address, in the column order the reduction batches.
		let n_public_words = cs.n_public_words(inout);
		let mut indices = [Vec::new(), Vec::new()];
		let mut push = |column: usize, constraint_index: usize, terms: &Operand| {
			for term in terms {
				let word = cs.word_offset(term.value_index);
				let (segment, word) = if word < n_public_words {
					(0, word)
				} else {
					(1, word - n_public_words)
				};
				let index = column as u128
					| (term.inner().index() as u128) << LOG_OPERANDS
					| (term.outer().index() as u128) << (LOG_OPERANDS + LOG_SHIFT_COUNT)
					| (word as u128) << LOG_TERM_BITS
					| (constraint_index as u128) << (LOG_TERM_BITS + log_words[segment]);
				indices[segment].push(index);
			}
		};

		/// Walks one operation, its operands at the columns from `first_column` on, and returns the
		/// column after its last.
		fn walk<C: AsRef<[Operand; ARITY]>, const ARITY: usize>(
			first_column: usize,
			constraints: &[C],
			push: &mut impl FnMut(usize, usize, &Operand),
		) -> usize {
			for (constraint_index, constraint) in constraints.iter().enumerate() {
				for (operand_index, terms) in constraint.as_ref().iter().enumerate() {
					push(first_column + operand_index, constraint_index, terms);
				}
			}
			first_column + ARITY
		}

		let column = walk(0, &cs.zero_constraints, &mut push);
		let column = walk(column, &cs.and_constraints, &mut push);
		let column = walk(column, &cs.imul_constraints, &mut push);
		walk(column, &cs.bmul_constraints, &mut push);

		let [public, hidden] = indices;
		let [public_log_len, hidden_log_len] = log_lens;
		Self {
			implicit: None,
			control: None,
			deferred_only: false,
			public_segment: SparseBitVector::new_wide(public_log_len, public),
			hidden_segment: SparseBitVector::new_wide(hidden_log_len, hidden),
			log_public_words,
			log_segment_words,
			log_constraint_point,
		}
	}

	/// Joins the two segments' evaluations at `r_segment`, each vector read by `eval`.
	fn eval<E: FieldOps>(&self, vals: &[E], eval: impl Fn(&SparseBitVector<u128>, &[E]) -> E) -> E {
		let (r_segment, point_hid) = vals.split_first().expect("the input leads with r_segment");
		assert_eq!(point_hid.len(), self.hidden_segment.log_len());

		let public_end = LOG_TERM_BITS + self.log_public_words;
		let r_y_end = LOG_TERM_BITS + self.log_segment_words;
		let point_pub = [&point_hid[..public_end], &point_hid[r_y_end..]].concat();
		let public_eval =
			eq_ind_zero(&point_hid[public_end..r_y_end]) * eval(&self.public_segment, &point_pub);
		let hidden_eval = eval(&self.hidden_segment, point_hid);
		extrapolate_line(public_eval, hidden_eval, r_segment.clone())
	}
}

/// Split an equality tensor into a few bounded tables, low coordinates first.
/// With a 26-bit word index this stores two small tables instead of 2^26 entries.
struct EqFactors<E> {
	low: Vec<E>,
	upper: Vec<Vec<E>>,
	width: usize,
}

impl<E: FieldOps> EqFactors<E> {
	fn new(point: &[E]) -> Self {
		let chunks = point.len().div_ceil(16).max(1);
		let width = point.len().div_ceil(chunks).max(1);
		let (low, rest) = point.split_at(width.min(point.len()));
		Self {
			low: eq_ind_partial_eval_scalars(low),
			upper: rest
				.chunks(width)
				.map(eq_ind_partial_eval_scalars)
				.collect(),
			width,
		}
	}

	#[inline]
	fn get(&self, mut index: usize) -> E {
		let mask = self.low.len() - 1;
		let mut weight = self.low[index & mask].clone();
		for upper in &self.upper {
			index >>= self.width;
			weight *= &upper[index & mask];
		}
		weight
	}
}

impl WiringInfo {
	/// The segment descriptors retain the point widths used by the shift verifier.
	/// All terms come from the shared family templates, without expanding addresses.
	pub fn new_implicit(cs: Arc<Implicit>) -> Self {
		let log_public_words = cs.header.log_public_words(InoutSegment::Public);
		let log_segment_words = cs.header.log_segment_words(InoutSegment::Public);
		let log_constraint_point = log_constraint_point(cs.as_ref());
		let segment = |width| {
			SparseBitVector::new_wide(LOG_TERM_BITS + width + log_constraint_point, Vec::new())
		};
		Self {
			public_segment: segment(log_public_words),
			hidden_segment: segment(log_segment_words),
			log_public_words,
			log_segment_words,
			log_constraint_point,
			implicit: Some(cs),
			control: None,
			deferred_only: false,
		}
	}

	pub(crate) fn release_implicit(&mut self) {
		self.implicit = None;
		self.control = None;
		self.deferred_only = true;
	}

	pub(crate) fn deferred_only(&self) -> bool {
		self.deferred_only
	}

	pub(crate) fn prepare_control(&mut self) {
		if let Some(cs) = &self.implicit {
			self.control = control::Control::prepare(cs, self.log_segment_words).map(Arc::new);
		}
	}

	/// Contract the public wiring at the very same point as the expanded matrix.
	/// The selector is the highest word coordinate. A public index has zero high
	/// bits, so a lookup includes its full zero-extension factor automatically.
	fn contract_implicit<E: FieldOps, const FACTOR: bool>(
		&self,
		cs: &Implicit,
		vals: &[E],
		mut accumulate: impl FnMut(E, E),
	) {
		let (segment, point) = vals.split_first().expect("missing segment selector");
		assert_eq!(point.len(), self.hidden_segment.log_len());
		let (inner, point) = point.split_at(LOG_OPERANDS + LOG_SHIFT_COUNT);
		let (outer, point) = point.split_at(LOG_SHIFT_COUNT);
		let (word, row) = point.split_at(self.log_segment_words);
		let inner = eq_ind_partial_eval_scalars(inner);
		let outer = eq_ind_partial_eval_scalars(outer);
		let word_point = [word, std::slice::from_ref(segment)].concat();
		let words = EqFactors::new(&word_point);
		let rows = EqFactors::new(row);
		let n_public = cs.header.n_public_words(InoutSegment::Public);
		let hidden_start = 1usize << self.log_segment_words;
		let [zero, and, imul, _] = crate::reduction::OPERATION_ARITIES;
		let mut next = [0usize; 4];
		let mut families = cs.families.iter();
		// Only call_native sums the prepared control separately.
		if FACTOR && let Some(control) = &self.control {
			next = control.counts;
			families.next();
		}
		for family in families {
			let template = &family.template;
			if FACTOR && factored::eligible(family) {
				let weights = factored::Weights {
					header: &cs.header,
					inner: &inner,
					outer: &outer,
					words: &words,
					word_point: &word_point,
					row_point: row,
				};
				weights.contract(family, &mut next, &mut accumulate);
				continue;
			}
			for instance in 0..family.instances {
				// Each operation has its own row space. Empty operands and empty
				// rows still occupy their original column and row positions.
				let mut visit = |kind: usize, start: usize, operands: &[Operand]| {
					let mut sum = E::zero();
					for (offset, terms) in operands.iter().enumerate() {
						let column = start + offset;
						for term in terms {
							let index = family.resolve(instance, term.value_index);
							let absolute = cs.header.word_offset(index);
							let address = if absolute < n_public {
								absolute
							} else {
								hidden_start + (absolute - n_public)
							};
							let slot = (term.inner().index() << LOG_OPERANDS) | column;
							sum += inner[slot].clone()
								* &outer[term.outer().index()]
								* words.get(address);
						}
					}
					accumulate(rows.get(next[kind]), sum);
					next[kind] += 1;
				};
				for row in &template.zero_constraints {
					visit(0, 0, &row.0);
				}
				for row in &template.and_constraints {
					visit(1, zero, &row.0);
				}
				for row in &template.imul_constraints {
					visit(2, zero + and, &row.0);
				}
				for row in &template.bmul_constraints {
					visit(3, zero + and + imul, &row.0);
				}
			}
		}
		assert_eq!(next, cs.counts, "implicit wiring row count mismatch");
	}
}

impl<F: BinaryField> FieldFn<F> for WiringInfo {
	fn call<E: FieldOps<Scalar = F> + From<F>>(&self, vals: &[E]) -> E {
		assert!(!self.deferred_only, "released wiring requires a computation proof");
		if let Some(cs) = &self.implicit {
			let mut total = E::zero();
			self.contract_implicit::<_, false>(cs, vals, |weight, sum| total += weight * sum);
			return total;
		}
		self.eval(vals, evaluate_sparse_b1_multilinear)
	}

	fn call_native(&self, vals: &[F]) -> F {
		assert!(!self.deferred_only, "released wiring requires a computation proof");
		if let Some(cs) = &self.implicit {
			let mut total = <F as WideMul>::Output::default();
			self.contract_implicit::<_, true>(cs, vals, |weight, sum| {
				total += F::wide_mul(weight, sum);
			});
			let rest = F::reduce(total);
			return match &self.control {
				Some(control) => rest + control.evaluate(vals, self.log_segment_words),
				None => rest,
			};
		}
		self.eval(vals, evaluate_sparse_b1_multilinear_native)
	}
}

#[cfg(test)]
mod tests {
	use std::array;

	use binius_core::{
		ShiftVariant,
		constraint_system::{
			AndConstraint, BmulConstraint, ImulConstraint, Shift, ShiftedValueIndex, ValueIndex,
			ValueSegment, ZeroConstraint,
		},
		word::Word,
	};
	use binius_field::Field;
	use binius_math::{multilinear::eq::eq_ind_partial_eval_scalars, test_utils::random_scalars};
	use rand::{RngExt, SeedableRng, rngs::StdRng};

	use super::*;
	use crate::config::B128;

	/// A system whose terms read every value segment, through two shifts each.
	///
	/// IMUL is optional, so the columns after it only line up if an empty run is still skipped.
	fn random_system(rng: &mut StdRng, with_imul: bool) -> ConstraintSystem {
		let constants = vec![Word::ZERO, Word::ONE, Word::ALL_ONE];
		let n_inout = 5;
		let n_private = 12;
		let term = |rng: &mut StdRng| {
			let value_index = match rng.random_range(0..3) {
				0 => ValueIndex::constant(rng.random_range(0..constants.len()) as u32),
				1 => ValueIndex::inout(rng.random_range(0..n_inout) as u32),
				_ => ValueIndex::private(rng.random_range(0..n_private) as u32),
			};
			let shift = |rng: &mut StdRng| Shift {
				variant: [ShiftVariant::Sll, ShiftVariant::Sar, ShiftVariant::Rotr32]
					[rng.random_range(0..3)],
				amount: rng.random_range(0..Word::BITS) as u8,
			};
			ShiftedValueIndex::new(value_index, [shift(rng), shift(rng)])
		};
		let operand = |rng: &mut StdRng| (0..rng.random_range(0..3)).map(|_| term(rng)).collect();

		ConstraintSystem {
			zero_constraints: (0..5)
				.map(|_| ZeroConstraint(array::from_fn(|_| operand(rng))))
				.collect(),
			and_constraints: (0..7)
				.map(|_| AndConstraint(array::from_fn(|_| operand(rng))))
				.collect(),
			imul_constraints: if with_imul {
				(0..3)
					.map(|_| ImulConstraint(array::from_fn(|_| operand(rng))))
					.collect()
			} else {
				Vec::new()
			},
			bmul_constraints: (0..3)
				.map(|_| BmulConstraint(array::from_fn(|_| operand(rng))))
				.collect(),
			constants,
			n_inout,
			n_private,
		}
	}

	/// The wiring multilinear as the tensor's defining sum: one weight table per axis, one product
	/// per term.
	///
	/// The value axis is the full `r_y | r_segment` indicator, the hidden segment in its high half,
	/// so it holds the padded reading against the builder's two cut segments.
	fn contract(cs: &ConstraintSystem, inout: InoutSegment, vals: &[B128]) -> B128 {
		let (&r_segment, point) = vals.split_first().unwrap();
		let r_y_len = cs.log_segment_words(inout);
		let (inner, rest) = point.split_at(LOG_OPERANDS + LOG_SHIFT_COUNT);
		let (outer, rest) = rest.split_at(LOG_SHIFT_COUNT);
		let (r_y, r_x) = rest.split_at(r_y_len);

		let inner = eq_ind_partial_eval_scalars(inner);
		let outer = eq_ind_partial_eval_scalars(outer);
		let value = eq_ind_partial_eval_scalars(&[r_y, &[r_segment]].concat());
		let constraint = eq_ind_partial_eval_scalars(r_x);

		let hidden = 1 << r_y_len;
		let address = |value_index: ValueIndex| {
			let index = value_index.index() as usize;
			match (value_index.segment(), inout) {
				(ValueSegment::Constant, _) => index,
				(ValueSegment::InOut, InoutSegment::Public) => cs.n_const() + index,
				(ValueSegment::InOut, InoutSegment::Hidden) => hidden + index,
				(ValueSegment::Private, InoutSegment::Public) => hidden + index,
				(ValueSegment::Private, InoutSegment::Hidden) => hidden + cs.n_inout + index,
				(ValueSegment::Scratch, _) => unreachable!(),
			}
		};

		// Each operation's first operand column, named rather than accumulated.
		let operations: [(usize, Vec<&[Operand]>); 4] = [
			(0, cs.zero_constraints.iter().map(|c| &c.0[..]).collect()),
			(1, cs.and_constraints.iter().map(|c| &c.0[..]).collect()),
			(4, cs.imul_constraints.iter().map(|c| &c.0[..]).collect()),
			(8, cs.bmul_constraints.iter().map(|c| &c.0[..]).collect()),
		];
		let mut acc = B128::ZERO;
		for (first_column, constraints) in operations {
			for (constraint_index, operands) in constraints.into_iter().enumerate() {
				for (operand_index, terms) in operands.iter().enumerate() {
					for term in terms {
						let column = first_column + operand_index;
						acc += constraint[constraint_index]
							* inner[(term.inner().index() << LOG_OPERANDS) | column]
							* outer[term.outer().index()]
							* value[address(term.value_index)];
					}
				}
			}
		}
		acc
	}

	#[test]
	fn the_wiring_bits_evaluate_to_the_contracted_tensor() {
		let mut rng = StdRng::seed_from_u64(31);
		for with_imul in [false, true] {
			let cs = random_system(&mut rng, with_imul);
			for inout in [InoutSegment::Public, InoutSegment::Hidden] {
				let wiring = WiringInfo::new(&cs, inout);
				let vals = random_scalars::<B128>(&mut rng, 1 + wiring.hidden_segment().log_len());

				let got = FieldFn::<B128>::call::<B128>(&wiring, &vals);
				// A vacuous claim would let a broken layout pass unnoticed.
				assert_ne!(got, B128::ZERO);
				assert_eq!(got, contract(&cs, inout, &vals), "{inout:?}, imul: {with_imul}");
				assert_eq!(got, FieldFn::<B128>::call_native(&wiring, &vals));
			}
		}
	}

	#[test]
	fn a_repeated_term_cancels() {
		// Two copies of one term sit at one address, and a bit set twice is clear.
		let term = ShiftedValueIndex::new(ValueIndex::private(1), [Shift::srl(7), Shift::srl(3)]);
		let mut cs = empty_system(0, 2);
		cs.and_constraints = vec![AndConstraint([vec![term, term], vec![term], vec![]])];
		let wiring = WiringInfo::new(&cs, InoutSegment::Public);
		assert!(wiring.public_segment().indices().is_empty());
		assert_eq!(wiring.hidden_segment().indices().len(), 1);
	}

	/// A system of `2^log_constraints` empty ZERO constraints over `2^log_words` private words.
	fn empty_system(log_constraints: usize, log_words: usize) -> ConstraintSystem {
		ConstraintSystem {
			constants: Vec::new(),
			n_inout: 0,
			n_private: 1 << log_words,
			zero_constraints: vec![ZeroConstraint::default(); 1 << log_constraints],
			and_constraints: Vec::new(),
			imul_constraints: Vec::new(),
			bmul_constraints: Vec::new(),
		}
	}

	#[test]
	fn a_63_bit_address_has_the_same_width() {
		let wiring = WiringInfo::new(&empty_system(15, 26), InoutSegment::Public);
		assert_eq!(wiring.hidden_segment().log_len(), 63);
	}

	#[test]
	fn high_constraint_bits_distinguish_terms_in_both_segments() {
		// With 26 word bits, row bits 15 and 16 occupy address bits 63 and 64.
		// Identical terms in these rows and row zero must not alias or cancel.
		let mut cs = empty_system(17, 26);
		cs.n_inout = 1;
		cs.constants.push(Word::ONE);
		let last = ValueIndex::private((cs.n_private - 1) as u32);
		let io = ValueIndex::inout(0);
		let constant = ValueIndex::constant(0);
		let rows = [0, 1 << 15, 1 << 16];
		for row in rows {
			cs.zero_constraints[row] = ZeroConstraint::plain([constant, io, last, io, io]);
		}
		cs.validate().unwrap();
		let mut rng = StdRng::seed_from_u64(413);
		for split in [InoutSegment::Public, InoutSegment::Hidden] {
			let wiring = WiringInfo::new(&cs, split);
			let width = cs.log_segment_words(split);
			assert_eq!(wiring.hidden_segment().log_len(), LOG_TERM_BITS + width + 17);
			let vals = random_scalars::<B128>(&mut rng, 1 + wiring.hidden_segment().log_len());
			let (&segment, point) = vals.split_first().unwrap();
			let (slots, point) = point.split_at(LOG_TERM_BITS);
			let (words, constraints) = point.split_at(width);
			// Direct tensor product, with no packed address and no dense word table.
			let weight = |coords: &[B128], index: usize| {
				coords.iter().enumerate().map(|(i, &x)| {
					if (index >> i) & 1 == 0 { B128::ONE - x } else { x }
				}).product::<B128>()
			};
			let (public, hidden) = match split {
				InoutSegment::Public => (
					weight(words, 0) + weight(words, 1),
					weight(words, cs.n_private - 1),
				),
				InoutSegment::Hidden => (
					weight(words, 0),
					weight(words, 0) + weight(words, cs.n_private),
				),
			};
			let expected = weight(slots, 0)
				* rows.into_iter().map(|row| weight(constraints, row)).sum::<B128>()
				* ((B128::ONE - segment) * public + segment * hidden);
			assert_ne!(expected, B128::ZERO);
			assert_eq!(FieldFn::<B128>::call::<B128>(&wiring, &vals), expected);
			assert_eq!(FieldFn::<B128>::call_native(&wiring, &vals), expected);
		}
	}

	#[test]
	fn factored_wiring_matches_direct_contraction_with_carries_and_port_aliases() {
		use binius_core::constraint_system::implicit::Family;

		let mut rng = StdRng::seed_from_u64(991);
		let mut header = empty_system(0, 13);
		header.zero_constraints.clear();
		header.n_inout = 3;
		header.constants = vec![Word::ZERO, Word::ONE];
		let mut families = Vec::new();
		let mut start = 1;
		// Mixed strides force both carries, unequal row spaces, empty kinds,
		// unaligned starts and tails shorter than the period.
		for (instances, private, zeros, ands) in [
			(1, 7, 3, 1),
			(17, 13, 11, 7),
			(37, 13, 11, 7),
			(67, 16, 8, 0),
			(19, 0, 5, 3),
			(3, 23, 5, 1),
		] {
			let mut cs = empty_system(0, 0);
			cs.constants = vec![Word::ONE];
			cs.n_private = private;
			cs.n_inout = 3;
			let port = ShiftedValueIndex::new(ValueIndex::inout(1), [Shift::srl(7), Shift::sll(3)]);
			let fixed = ShiftedValueIndex::plain(ValueIndex::constant(0));
			let last = if private == 0 {
				ValueIndex::inout(2)
			} else {
				ValueIndex::private((private - 1) as u32)
			};
			let local = ShiftedValueIndex::rotr(last, 21);
			cs.zero_constraints = (0..zeros)
				.map(|i| {
					ZeroConstraint::new([
						fixed,
						local,
						port,
						port,
						ShiftedValueIndex::plain(ValueIndex::inout(i % 3)),
					])
				})
				.collect();
			cs.and_constraints = vec![AndConstraint::abc([local], [port], [fixed]); ands];
			cs.imul_constraints =
				vec![ImulConstraint([vec![fixed], vec![], vec![port], vec![local]]); 3];
			cs.bmul_constraints = vec![
				BmulConstraint([
					vec![local],
					vec![fixed],
					vec![port],
					vec![],
					vec![],
					vec![local, port],
				]);
				4
			];
			let ports = (0..3 * instances)
				.map(|i| match i % 5 {
					0 => ValueIndex::constant(0),
					1 | 2 => ValueIndex::inout(0),
					_ => ValueIndex::private(rng.random_range(0..8192)),
				})
				.collect();
			let family = Family::new(
				Arc::new(cs),
				instances,
				vec![ValueIndex::constant(1)],
				ports,
				start,
			);
			assert_eq!(factored::eligible(&family), instances >= 17);
			families.push(family);
			start += private * instances;
		}
		let system = Implicit::new(header, families);
		system.validate().unwrap();
		let wiring = WiringInfo::new_implicit(Arc::new(system));
		for _ in 0..4 {
			let mut point = random_scalars::<B128>(&mut rng, 1 + wiring.hidden_segment().log_len());
			for selector in [point[0], B128::ZERO, B128::ONE] {
				point[0] = selector;
				let direct = FieldFn::<B128>::call::<B128>(&wiring, &point);
				assert_ne!(direct, B128::ZERO);
				assert_eq!(FieldFn::<B128>::call_native(&wiring, &point), direct);
			}
		}
	}

	#[test]
	fn implicit_wiring_matches_expanded_rows_with_shifted_aliases() {
		use binius_core::constraint_system::implicit::Family;

		// The operation uses two ZERO rows per instance but only one AND,
		// IMUL and BMUL row. A repeated operand cancels in the binary field.
		fn append(
			cs: &mut ConstraintSystem,
			constant: ValueIndex,
			port: ValueIndex,
			private: ValueIndex,
		) {
			let shifted = ShiftedValueIndex::new(port, [Shift::srl(7), Shift::sll(3)]);
			let local = ShiftedValueIndex::rotr(private, 21);
			let fixed = ShiftedValueIndex::plain(constant);
			cs.zero_constraints
				.push(ZeroConstraint::new([shifted, fixed, fixed]));
			cs.zero_constraints
				.push(ZeroConstraint::plain([constant, private]));
			cs.and_constraints
				.push(AndConstraint::abc([local], [shifted], [fixed]));
			cs.imul_constraints.push(ImulConstraint([
				vec![fixed],
				vec![shifted],
				vec![local],
				vec![],
			]));
			cs.bmul_constraints.push(BmulConstraint([
				vec![],
				vec![fixed],
				vec![local],
				vec![shifted],
				vec![],
				vec![shifted, local],
			]));
		}

		let visible = ValueIndex::inout(0);
		// First repeated ZERO has row bit 16 set, beyond address bit 63.
		let control_word = ValueIndex::private(1 << 25);
		let mut control = empty_system(16, 25);
		control.n_private += 1;
		control.constants = vec![Word::ZERO, Word::ONE];
		control.n_inout = 1;
		control.zero_constraints[0] = ZeroConstraint::plain([visible, control_word]);
		// Word blocks separated by 1024 share a cache slot, but not a multiplier.
		control.zero_constraints[(1 << 15) - 1] =
			ZeroConstraint::plain([ValueIndex::private(32767), control_word, ValueIndex::private(32766)]);
		control.zero_constraints[1 << 15] = ZeroConstraint::plain([ValueIndex::private(32768)]);
		append(&mut control, ValueIndex::constant(1), visible, control_word);
		let mut template = empty_system(0, 0);
		template.zero_constraints.clear();
		template.n_inout = 1;
		template.constants = vec![Word::ONE];
		append(
			&mut template,
			ValueIndex::constant(0),
			visible,
			ValueIndex::private(0),
		);
		let ports = [visible, control_word, visible];
		let start = control.n_private;
		let mut expanded = control.clone();
		expanded.n_private += ports.len();
		for (index, &port) in ports.iter().enumerate() {
			append(
				&mut expanded,
				ValueIndex::constant(1),
				port,
				ValueIndex::private((start + index) as u32),
			);
		}
		expanded.validate().unwrap();
		let header = ConstraintSystem {
			constants: expanded.constants.clone(),
			n_inout: expanded.n_inout,
			n_private: expanded.n_private,
			zero_constraints: vec![],
			and_constraints: vec![],
			imul_constraints: vec![],
			bmul_constraints: vec![],
		};
		let families = vec![
			Family::new(
				Arc::new(control),
				1,
				vec![ValueIndex::constant(0), ValueIndex::constant(1)],
				Arc::from([visible]),
				0,
			),
			Family::new(
				Arc::new(template),
				ports.len(),
				vec![ValueIndex::constant(1)],
				Arc::from(ports),
				start,
			),
		];
		let system = Implicit::new(header, families);
		system.validate().unwrap();
		let implicit = WiringInfo::new_implicit(Arc::new(system));
		let mut prepared = implicit.clone();
		prepared.prepare_control();
		assert!(prepared.control.is_some());
		let explicit = WiringInfo::new(&expanded, InoutSegment::Public);
		assert!(implicit.public_segment().indices().is_empty());
		assert!(implicit.hidden_segment().indices().is_empty());
		let mut rng = StdRng::seed_from_u64(112);
		let mut point = random_scalars::<B128>(&mut rng, 1 + explicit.hidden_segment().log_len());
		for selector in [point[0], B128::ZERO, B128::ONE] {
			point[0] = selector;
			let expected = FieldFn::<B128>::call_native(&explicit, &point);
			assert_ne!(expected, B128::ZERO);
			assert_eq!(FieldFn::<B128>::call_native(&implicit, &point), expected);
			assert_eq!(FieldFn::<B128>::call_native(&prepared, &point), expected);
			assert_eq!(FieldFn::<B128>::call::<B128>(&prepared, &point), expected);
			assert_eq!(FieldFn::<B128>::call::<B128>(&implicit, &point), expected);
		}
	}
}
