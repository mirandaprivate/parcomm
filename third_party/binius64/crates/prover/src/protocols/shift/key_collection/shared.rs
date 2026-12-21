//! Reuse template shift keys and keep challenge-dependent state bounded.
//! The global prefix retains every port alias. Private template wires have
//! disjoint owners and need only one key table per family.
use super::{KeyCollection, KeySegment, key::Key};
use crate::protocols::shift::{
	PreparedOperandClaims, SegmentWords, ShiftChallenge, monster::OuterSlotWeights,
	phase_1::SparseShiftRows,
};
use binius_alloc::{Allocator, VecLike};
use binius_core::{
	constraint_system::{
		InoutSegment, ValueIndex, ValueSegment,
		implicit::{Implicit, RowCounts},
	},
	word::Word,
};
use binius_field::{BinaryField, Field, PackedField, WideMul};
use binius_math::{FieldBuffer, FieldVec, multilinear::eq::eq_ind_partial_eval};
use binius_utils::{checked_arithmetics::log2_ceil_usize, rayon::prelude::*};

#[derive(Clone, Debug)]
pub(super) struct Run {
	pub(super) segment: KeySegment,
	pub(super) instances: usize,
	start: [usize; 4],
	stride: [usize; 4],
}

// The first index of each operand column in the shared equality tensor.
// ZERO, AND, IMUL and BMUL have separate global row counters.
impl Run {
	fn offsets(&self, instance: usize) -> [usize; 14] {
		let [z, a, i, b] = std::array::from_fn(|t| self.start[t] + instance * self.stride[t]);
		[z, a, a, a, i, i, i, i, b, b, b, b, b, b]
	}
}

impl KeyCollection {
	pub(crate) fn shared(&self) -> bool {
		!self.runs.is_empty()
	}

	/// A local plan is only built for the compiler's prefix-plus-private-tail
	/// layout. Noncanonical families (including any alias into the tail) use
	/// the original builder. The verifier always uses the entire relation.
	pub fn build_shared(cs: &Implicit) -> Self {
		cs.validate().expect("validated template relation");
		// The optional literal equations and all references to their words
		// belong to the global prefix, never to a repeated local run.
		let prefix_count = 1 + usize::from(!cs.literals().is_empty());
		let (controls, operations) = cs.families.split_at(prefix_count);
		if controls.iter().any(|f| f.instances != 1) || operations.is_empty() {
			return Self::build_implicit(cs);
		}
		let tail = operations
			.iter()
			.map(|f| f.instances * f.template.n_private)
			.sum::<usize>();
		let prefix = cs.header.n_private - tail;
		let mut end = prefix;
		for (idx, f) in cs.families.iter().enumerate() {
			for inst in 0..f.instances {
				for port in 0..f.template.n_inout {
					let src = f.resolve(inst, ValueIndex::inout(port as u32));
					if src.segment() == ValueSegment::Private && src.index() as usize >= prefix {
						return Self::build_implicit(cs);
					}
				}
			}
			if f.template.n_private != 0 {
				let start = f.resolve(0, ValueIndex::private(0)).index() as usize;
				if idx < prefix_count {
					if start + f.template.n_private > prefix {
						return Self::build_implicit(cs);
					}
				} else {
					if start != end {
						return Self::build_implicit(cs);
					}
					end += f.instances * f.template.n_private;
				}
			}
		}
		if end != cs.header.n_private || tail == 0 {
			return Self::build_implicit(cs);
		}

		// Project only the key builder's input. Do not delete rows, renumber
		// columns, change the verifier relation, or touch the original templates.
		let mut projected = cs.clone();
		projected.header.n_private = prefix;
		let mut runs = Vec::new();
		let mut start = [0usize; 4];
		for f in controls {
			for (offset, rows) in start.iter_mut().zip(f.template.row_counts()) {
				*offset += rows;
			}
		}
		for f in &mut projected.families[prefix_count..] {
			let stride = f.template.row_counts();
			if f.template.n_private != 0 {
				let segment = Self::build(&f.template, InoutSegment::Public).hidden;
				runs.push(Run {
					segment,
					instances: f.instances,
					start,
					stride,
				});
				let t = std::sync::Arc::make_mut(&mut f.template);
				for op in t
					.zero_constraints
					.iter_mut()
					.flat_map(|x| &mut x.0)
					.chain(t.and_constraints.iter_mut().flat_map(|x| &mut x.0))
					.chain(t.imul_constraints.iter_mut().flat_map(|x| &mut x.0))
					.chain(t.bmul_constraints.iter_mut().flat_map(|x| &mut x.0))
				{
					op.retain(|term| term.value_index.segment() != ValueSegment::Private);
				}
			}
			for j in 0..4 {
				start[j] += f.instances * stride[j];
			}
		}
		assert_eq!(start, cs.counts);
		projected.validate_constant_bindings().expect("projected literal bindings");
		let mut keys = Self::build_implicit(&projected);
		keys.runs = runs;
		keys
	}
}

// Each column uses its operation's global row offset. The wide result can
// be combined across shift pairs before reduction in the second phase.
#[inline(always)]
fn weighted<F: Field>(
	key: &Key,
	segment: &KeySegment,
	tensor: &[F],
	weights: &[F],
	base: &[usize; 14],
) -> <F as WideMul>::Output {
	let mut refs =
		segment.constraint_indices[key.range.start as usize..key.range.end as usize].iter();
	let mut wide = <F as WideMul>::Output::default();
	let Some(first) = refs.next() else {
		return wide;
	};
	let mut col = first.operand_index as usize;
	let mut sum = tensor[base[col] + first.constraint_index as usize];
	for r in refs {
		let next = r.operand_index as usize;
		if col != next {
			wide += F::wide_mul(sum, weights[col]);
			col = next;
			sum = F::ZERO;
		}
		sum += tensor[base[col] + r.constraint_index as usize];
	}
	wide + F::wide_mul(sum, weights[col])
}

// At most 32 MiB for each of the two nonrepeated segments, independent
// of the number of local template instances. Coefficients never cross proofs.
const CACHE_PREFIX: bool = option_env!("PARCOMM_SHIFT_RECOMPUTE").is_none();
const LIMIT: usize = 32 << 20;

struct Part<'a, F> {
	segment: &'a KeySegment,
	instances: usize,
	run: Option<&'a Run>,
	values: Option<Vec<F>>,
}

pub(crate) struct Bound<'a, F> {
	public: Part<'a, F>,
	hidden: Vec<Part<'a, F>>,
}

impl<'a, F: BinaryField> Part<'a, F> {
	fn bind<P: PackedField<Scalar = F>>(
		segment: &'a KeySegment,
		run: Option<&'a Run>,
		words: &[Word],
		prepared: &PreparedOperandClaims<F>,
	) -> (Self, Vec<P>) {
		let instances = run.map_or(1, |x| x.instances);
		let width = segment.n_words();
		assert_eq!(words.len(), instances * width);
		let mut part = Self {
			segment,
			instances,
			run,
			values: None,
		};
		if run.is_none() {
			if !CACHE_PREFIX || segment.keys.len() > LIMIT / size_of::<F>() {
				return (part, segment.build_g::<F, P>(words, prepared).into_vec());
			}
			// Large port fan-outs make the reference scan expensive. Keep their
			// coefficients, including words with no set bits, for phase two.
			part.values = Some(
				segment
					.keys
					.par_iter()
					.with_min_len(4096)
					.map(|key| {
						key.accumulate(
							&segment.constraint_indices,
							&prepared.r_x_tensor,
							&prepared.operand_weights,
						)
					})
					.collect(),
			);
		}

		const {
			assert!(P::WIDTH <= 8);
		}
		let packed_row = Word::BITS / P::WIDTH;
		let slots = segment.dense_shift_enc.len() * packed_row;
		let zeros = || vec![P::default(); slots];
		let masks: Vec<_> = (0..1usize << P::WIDTH)
			.map(|mask| P::make_mask((0..P::WIDTH).map(|i| mask & (1 << i) != 0)))
			.collect();
		let lane_mask = (1u64 << P::WIDTH) - 1;
		let cache = part.values.as_deref().unwrap_or(&[]);
		// Repeated tasks own whole instances. The global prefix instead uses
		// simple word ranges, indexed by their absolute position.
		let unit = if run.is_some() { width } else { 8192 };
		let sums = words
			.par_chunks(unit)
			.enumerate()
			.with_min_len((8192 / unit).max(1))
			.fold(zeros, |mut acc, (idx, slice)| {
				let (offsets, first) = match run {
					Some(r) => (r.offsets(idx), 0),
					None => ([0; 14], idx * unit),
				};
				for (j, word) in slice.iter().enumerate() {
					if word.0 == 0 {
						continue;
					}
					let range = &segment.key_ranges[first + j];
					for k in range.start as usize..range.end as usize {
						let key = &segment.keys[k];
						let a = if run.is_none() {
							cache[k]
						} else {
							F::reduce(weighted(
								key,
								segment,
								&prepared.r_x_tensor,
								&prepared.operand_weights,
								&offsets,
							))
						};
						let start = key.dense_shift_idx as usize * packed_row;
						let row = &mut acc[start..start + packed_row];
						let packed = P::broadcast(a);
						let mut bits = word.0;
						// Consume the occupied bytes in lane-sized groups.
						for chunk in row.chunks_exact_mut(8 / P::WIDTH) {
							if bits == 0 {
								break;
							}
							for dst in chunk {
								*dst += packed.select(&masks[(bits & lane_mask) as usize]);
								bits >>= P::WIDTH;
							}
						}
					}
				}
				acc
			})
			.reduce_with(|mut a, b| {
				a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
				a
			})
			.unwrap_or_else(zeros);
		(part, sums)
	}

	#[inline(always)]
	fn run_word(&self, index: usize, offsets: &[usize; 14], scalars: &[F],
		prepared: &PreparedOperandClaims<F>) -> F {
		let mut total = <F as WideMul>::Output::default();
		let stride = prepared.operand_weights.len();
		for key in self.segment.word_keys(index) {
			let pos = key.dense_shift_idx as usize * stride;
			total += weighted(
				key,
				self.segment,
				&prepared.r_x_tensor,
				&scalars[pos..pos + stride],
				offsets,
			);
		}
		F::reduce(total)
	}

	#[inline(always)]
	fn word(&self, index: usize, scalars: &[F], prepared: &PreparedOperandClaims<F>) -> F {
		let mut total = <F as WideMul>::Output::default();
		if let Some(cache) = &self.values {
			let range = &self.segment.key_ranges[index];
			let start = range.start as usize;
			for (i, key) in self.segment.word_keys(index).iter().enumerate() {
				total += F::wide_mul(cache[start + i], scalars[key.dense_shift_idx as usize]);
			}
		} else {
			let stride = prepared.operand_weights.len();
			if let Some(run) = self.run {
				let width = self.segment.n_words();
				let offsets = run.offsets(index / width);
				return self.run_word(index % width, &offsets, scalars, prepared);
			} else {
				for key in self.segment.word_keys(index) {
					let pos = key.dense_shift_idx as usize * stride;
					total += key.accumulate_wide(
						&self.segment.constraint_indices,
						&prepared.r_x_tensor,
						&scalars[pos..pos + stride],
					);
				}
			}
		}
		F::reduce(total)
	}
}

impl KeyCollection {
	pub(crate) fn bind<F: BinaryField, P: PackedField<Scalar = F>>(
		&self,
		words: SegmentWords<'_>,
		prepared: &PreparedOperandClaims<F>,
	) -> (SparseShiftRows<P>, Bound<'_, F>) {
		let (public, public_g) = Part::bind::<P>(&self.public, None, words.public, prepared);
		let (prefix, mut tail) = words.hidden.split_at(self.hidden.n_words());
		let (control, control_g) = Part::bind::<P>(&self.hidden, None, prefix, prepared);
		let mut hidden = vec![control];
		let mut rows = vec![public_g, control_g];
		for run in &self.runs {
			let (slice, rest) = tail.split_at(run.instances * run.segment.n_words());
			let (part, g) = Part::bind::<P>(&run.segment, Some(run), slice, prepared);
			hidden.push(part);
			rows.push(g);
			tail = rest;
		}
		assert!(tail.is_empty());
		let bound = Bound { public, hidden };
		let parts = std::iter::once(&bound.public).chain(&bound.hidden);
		let g = SparseShiftRows::from_parts(
			rows.iter()
				.zip(parts)
				.map(|(g, part)| (g.as_slice(), &part.segment.dense_shift_enc)),
		);
		(g, bound)
	}
}

impl<F: BinaryField> Bound<'_, F> {
	pub(crate) fn finish<P: PackedField<Scalar = F>, A: Allocator>(
		self,
		alloc: &A,
		prepared: &PreparedOperandClaims<F>,
		h: F,
		inner: &ShiftChallenge<F>,
		outer: &ShiftChallenge<F>,
	) -> (FieldVec<P, A>, FieldVec<P, A>) {
		let variant = eq_ind_partial_eval::<F>(&inner.variant);
		let amount = eq_ind_partial_eval::<F>(&inner.amount);
		let outer = OuterSlotWeights::<F>::new(outer);
		let fold = |parts: Vec<Part<'_, F>>| {
			let words = parts
				.iter()
				.map(|part| part.instances * part.segment.n_words())
				.sum::<usize>();
			let log = log2_ceil_usize(words);
			let capacity = 1 << log.saturating_sub(P::LOG_WIDTH);
			let mut values = alloc.alloc::<P>(capacity);
			let mut first = 0;
			// Each part has its own dense ordering of shift pairs. Handle
			// unaligned edges separately so a pack can straddle two families.
			for part in parts {
				let mut factors: Vec<F> = part
					.segment
					.dense_shift_enc
					.iter()
					.map(|[lo, hi]| {
						h * variant.as_ref()[lo.variant as usize]
							* amount.as_ref()[lo.amount as usize]
							* outer.weight(hi)
					})
					.collect::<Vec<_>>();
				if part.values.is_none() {
					factors = factors
						.into_iter()
						.flat_map(|scalar| {
							prepared
								.operand_weights
								.iter()
								.map(move |&weight| scalar * weight)
						})
						.collect();
				}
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
			FieldBuffer::new(log, values)
		};
		(fold(vec![self.public]), fold(self.hidden))
	}
}
