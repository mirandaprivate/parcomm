//! Index a single control template at setup. Unlike the repeated families,
//! this costs one entry per original term, never one per expanded instance.
//! Terms sharing a shift pair, operand and both high addresses have a common
//! multiplier. Their remaining row/word inner product needs one reduction.

use std::collections::HashMap;

use binius_core::constraint_system::{
	Operand,
	implicit::{Implicit, RowCounts},
};
use binius_field::{BinaryField, WideMul};
use binius_math::multilinear::eq::eq_ind_partial_eval_scalars;

use super::{EqFactors, LOG_OPERANDS, LOG_SHIFT_COUNT};
use crate::reduction::OPERATION_ARITIES;

// At most 512 KiB per low tensor over GHASH128. The two offsets fit in one u32.
const LOW: usize = 15;
const BLOCK: usize = 1 << LOW;

#[derive(Debug)]
struct Tile {
	row_hi: usize,
	word_hi: usize,
	inner: usize,
	outer: usize,
	entries: Box<[[u16; 2]]>,
}

#[derive(Debug)]
pub(super) struct Control {
	tiles: Vec<Tile>,
	pub counts: [usize; 4],
}

impl Control {
	pub fn prepare(cs: &Implicit, log_words: usize) -> Option<Self> {
		let family = cs.families.first()?;
		let template = &family.template;
		let counts = template.row_counts();
		if family.instances != 1 || counts.iter().sum::<usize>() < BLOCK {
			return None;
		}
		let public = cs.header.n_public_values();
		let mut tiles = Vec::new();
		let mut add = |row_hi: usize, first: usize, rows: &mut dyn Iterator<Item = &[Operand]>| {
			// Neighbouring constraints tend to read the same high word blocks.
			// Cache the bucket, not the weight. A collision falls back to the
			// exact key, and insertion order keeps the online scan deterministic.
			const SLOTS: usize = 1024;
			let mut recent = [usize::MAX; SLOTS];
			let mut index = HashMap::new();
			let mut groups = Vec::<((usize, usize, usize), Vec<[u16; 2]>)>::new();
			for (r, operands) in rows.enumerate() {
				for (col, terms) in operands.iter().enumerate() {
					for term in terms {
						let absolute = cs.header.word_offset(family.resolve(0, term.value_index));
						let word = if absolute < public {
							absolute
						} else {
							(1usize << log_words) + (absolute - public)
						};
						let inner = (term.inner().index() << LOG_OPERANDS) | (first + col);
						let outer = term.outer().index();
						let key = (word >> LOW, inner, outer);
						let slot = ((word >> LOW) ^ (inner * 31) ^ (outer * 127)) & (SLOTS - 1);
						let mut id = recent[slot];
						if id == usize::MAX || groups[id].0 != key {
							id = *index.entry(key).or_insert_with(|| {
								groups.push((key, Vec::new()));
								groups.len() - 1
							});
							recent[slot] = id;
						}
						groups[id].1.push([r as u16, (word % BLOCK) as u16]);
					}
				}
			}
			for ((word_hi, inner, outer), values) in groups {
				tiles.push(Tile {
					row_hi,
					word_hi,
					inner,
					outer,
					entries: values.into_boxed_slice(),
				});
			}
		};
		let mut first = 0;
		macro_rules! index {
			($rows:expr, $kind:expr) => {{
				for (row_hi, block) in $rows.chunks(BLOCK).enumerate() {
					add(row_hi, first, &mut block.iter().map(|row| row.0.as_slice()));
				}
				first += OPERATION_ARITIES[$kind];
			}};
		}
		index!(template.zero_constraints, 0);
		index!(template.and_constraints, 1);
		index!(template.imul_constraints, 2);
		index!(template.bmul_constraints, 3);
		debug_assert_eq!(first, OPERATION_ARITIES.iter().sum::<usize>());
		Some(Self { tiles, counts })
	}

	pub fn evaluate<F: BinaryField>(&self, vals: &[F], log_words: usize) -> F {
		let (selector, rest) = vals.split_first().unwrap();
		let (inner, rest) = rest.split_at(LOG_OPERANDS + LOG_SHIFT_COUNT);
		let (outer, rest) = rest.split_at(LOG_SHIFT_COUNT);
		let (word, row) = rest.split_at(log_words);
		let word = [word, std::slice::from_ref(selector)].concat();
		let inner = eq_ind_partial_eval_scalars(inner);
		let outer = eq_ind_partial_eval_scalars(outer);
		let (row_low, row_high) = row.split_at(LOW.min(row.len()));
		let (word_low, word_high) = word.split_at(LOW.min(word.len()));
		let rows = eq_ind_partial_eval_scalars(row_low);
		let words = eq_ind_partial_eval_scalars(word_low);
		let row_blocks = EqFactors::new(row_high);
		let word_blocks = EqFactors::new(word_high);
		let mut total = <F as WideMul>::Output::default();
		for tile in &self.tiles {
			let weight = inner[tile.inner]
				* outer[tile.outer]
				* row_blocks.get(tile.row_hi)
				* word_blocks.get(tile.word_hi);
			let mut dot = <F as WideMul>::Output::default();
			for &[r, w] in &tile.entries {
				dot += F::wide_mul(rows[r as usize], words[w as usize]);
			}
			total += F::wide_mul(weight, F::reduce(dot));
		}
		F::reduce(total)
	}
}
