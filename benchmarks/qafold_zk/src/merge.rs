//! Compile the collection into one native Binius64 constraint system.
//! Operation ports are aliases of control words, including outputs of hints.
//! Only the original private part of each operation needs additional storage.
use anyhow::{Context, Result, ensure};
#[cfg(test)]
use binius_core::{
    AndConstraint, BmulConstraint, ImulConstraint, Operand, ValueSegment, ZeroConstraint,
};
use binius_core::{ConstraintSystem, ValueIndex, ValueVec, ValueVecLayout, Word};
use std::collections::HashMap;
include!("implicit_compile.rs");

#[cfg(test)]
pub(crate) struct Block<'a> {
    pub cs: &'a ConstraintSystem,
    /// Control indices in instance-major order, one entry per local inout.
    pub ports: Vec<ValueIndex>,
}

const BINDING_WORDS: usize = 4;

/// Independent of the compiled constraints, which may already belong to the prover.
pub(crate) struct Layout {
    constants: Vec<Word>,
    literals: Vec<Word>,
    control_constants: Vec<Word>,
    control_inout: usize,
    control_private: usize,
    visible: Vec<ValueIndex>,
    // Offsets into the original control vector, in increasing storage order.
    skip: Vec<usize>,
    block_words: Vec<usize>,
    n_private: usize,
}

impl Layout {
    /// Take the designated public words in caller order, followed by the
    /// statement binding. The backend observes all of them in its transcript.
    /// Each callback writes only the local private words, instance by instance.
    pub fn assemble(
        &self,
        control: &ValueVec,
        binding: &[Word; BINDING_WORDS],
        mut fill_block: impl FnMut(usize, &mut [Word]) -> Result<()>,
    ) -> Result<ValueVec> {
        ensure!(
            control.inout().len() == self.control_inout
                && control.non_public().len() == self.control_private
                && control.public().len() == self.control_constants.len() + self.control_inout
                && control.public().starts_with(&self.control_constants),
            "control values do not match the merged layout"
        );
        let mut values = ValueVec::new(&ValueVecLayout {
            n_const: self.constants.len(),
            n_inout: self.visible.len() + BINDING_WORDS,
            n_witness: self.n_private,
            n_internal: 0,
            n_scratch: 0,
        });
        // Copy the public prefix. Populate template outputs directly in the trace.
        let mut cursor = 0u32;
        let mut append = |words: &[Word]| {
            for &word in words {
                *values.word_mut(cursor) = word;
                cursor += 1;
            }
        };
        append(&self.constants);
        for &index in &self.visible {
            append(&[control[index]]);
        }
        append(binding);
        let original = control.combined_witness();
        let mut start = self.control_constants.len();
        let private = values.non_public_mut();
        let mut pos = 0;
        for end in self
            .skip
            .iter()
            .copied()
            .chain(std::iter::once(original.len()))
        {
            let dst = &mut private[pos..pos + end - start];
            dst.copy_from_slice(&original[start..end]);
            pos += end - start;
            start = end + 1;
        }
        // The literal equations have one fixed witness between the control
        // and operation runs. They never consume an operation callback.
        private[pos..pos + self.literals.len()].copy_from_slice(&self.literals);
        pos += self.literals.len();
        for (i, &len) in self.block_words.iter().enumerate() {
            fill_block(i, &mut private[pos..pos + len])?;
            pos += len;
        }
        ensure!(pos == private.len(), "merged witness length");
        Ok(values)
    }
}

#[derive(Default)]
struct Constants {
    words: Vec<Word>,
    indices: HashMap<Word, ValueIndex>,
}

impl Constants {
    // Assignment order is fixed by the circuit, independent of map iteration.
    fn intern(&mut self, words: &[Word]) -> Result<Vec<ValueIndex>> {
        let mut indices = Vec::with_capacity(words.len());
        for &word in words {
            if let Some(&index) = self.indices.get(&word) {
                indices.push(index);
            } else {
                ensure!(
                    self.words.len() < ValueIndex::SEGMENT_CAPACITY as usize,
                    "merged constant segment too large"
                );
                let index = ValueIndex::constant(self.words.len() as u32);
                self.words.push(word);
                self.indices.insert(word, index);
                indices.push(index);
            }
        }
        Ok(indices)
    }
}

#[cfg(test)]
fn rows<const N: usize, T: AsRef<[Operand; N]>>(
    dst: &mut Vec<T>,
    src: &[T],
    build: fn([Operand; N]) -> T,
    rename: &impl Fn(ValueIndex) -> ValueIndex,
) {
    dst.extend(src.iter().map(|row| {
        build(row.as_ref().each_ref().map(|operand| {
            operand
                .iter()
                .copied()
                .map(|mut term| {
                    term.value_index = rename(term.value_index);
                    term
                })
                .collect()
        }))
    }));
}

#[cfg(test)]
fn append_constraints(
    dst: &mut ConstraintSystem,
    src: &ConstraintSystem,
    rename: impl Fn(ValueIndex) -> ValueIndex,
) {
    // Preserve both shifts and operand order, including low/high halves.
    rows(
        &mut dst.zero_constraints,
        &src.zero_constraints,
        ZeroConstraint,
        &rename,
    );
    rows(
        &mut dst.and_constraints,
        &src.and_constraints,
        AndConstraint,
        &rename,
    );
    rows(
        &mut dst.imul_constraints,
        &src.imul_constraints,
        ImulConstraint,
        &rename,
    );
    rows(
        &mut dst.bmul_constraints,
        &src.bmul_constraints,
        BmulConstraint,
        &rename,
    );
}

#[cfg(test)]
fn sizes(cs: &ConstraintSystem) -> [usize; 5] {
    [
        cs.n_private,
        cs.zero_constraints.len(),
        cs.and_constraints.len(),
        cs.imul_constraints.len(),
        cs.bmul_constraints.len(),
    ]
}

fn check_source(cs: &ConstraintSystem, index: ValueIndex) -> Result<()> {
    ensure!(
        (index.index() as usize) < cs.segment_len(index.segment()),
        "invalid control source {index:?}"
    );
    Ok(())
}

/// Only the selected nonconstant control words and the four binding words
/// are public. All other inouts become private, or alias an existing word.
#[cfg(test)]
pub fn merge(
    control: &ConstraintSystem,
    visible: &[ValueIndex],
    blocks: &[Block<'_>],
) -> Result<(ConstraintSystem, Layout)> {
    control.validate()?;
    ensure!(
        visible.len() <= ConstraintSystem::MAX_VALUES_PER_SEGMENT - BINDING_WORDS,
        "too many visible control words"
    );
    let mut skip = Vec::with_capacity(visible.len());
    for &index in visible {
        check_source(control, index)?;
        ensure!(
            index.segment() != ValueSegment::Constant,
            "visible constant"
        );
        skip.push(control.word_offset(index));
    }
    skip.sort_unstable();
    ensure!(
        skip.windows(2).all(|w| w[0] != w[1]),
        "duplicate visible word"
    );

    // Check the entire shape before allocating any expanded operand lists.
    let mut totals = sizes(control);
    totals[0] = control.n_private + control.n_inout - visible.len();
    let mut block_words = Vec::with_capacity(blocks.len());
    for block in blocks {
        let cs = block.cs;
        cs.validate()?;
        ensure!(
            cs.n_inout > 0 && block.ports.len().is_multiple_of(cs.n_inout),
            "incomplete operation ports"
        );
        for &index in &block.ports {
            check_source(control, index)?;
        }
        let count = block.ports.len() / cs.n_inout;
        let before = totals[0];
        for (total, len) in totals.iter_mut().zip(sizes(cs)) {
            *total = len
                .checked_mul(count)
                .and_then(|n| total.checked_add(n))
                .context("merged constraint dimensions overflow")?;
        }
        block_words.push(totals[0] - before);
    }
    let [n_private, zero, and, imul, bmul] = totals;
    ensure!(
        n_private <= ConstraintSystem::MAX_VALUES_PER_SEGMENT,
        "merged private segment exceeds Binius limit ({n_private} words)"
    );

    let mut constants = Constants::default();
    let mut map = constants.intern(&control.constants)?;
    map.resize(
        control.n_public_values() + control.n_private,
        ValueIndex::private(0),
    );
    for (i, &index) in visible.iter().enumerate() {
        map[control.word_offset(index)] = ValueIndex::inout(i as u32);
    }
    let mut next = 0u32;
    for index in &mut map[control.n_const()..] {
        if index.segment() == ValueSegment::Private {
            *index = ValueIndex::private(next);
            next += 1;
        }
    }
    let mut cs = ConstraintSystem {
        constants: Vec::new(),
        n_inout: visible.len() + BINDING_WORDS,
        n_private,
        zero_constraints: Vec::new(),
        and_constraints: Vec::new(),
        imul_constraints: Vec::new(),
        bmul_constraints: Vec::new(),
    };
    cs.zero_constraints.try_reserve_exact(zero)?;
    cs.and_constraints.try_reserve_exact(and)?;
    cs.imul_constraints.try_reserve_exact(imul)?;
    cs.bmul_constraints.try_reserve_exact(bmul)?;
    let source = |index| map[control.word_offset(index)];
    append_constraints(&mut cs, control, source);
    for block in blocks {
        let template = block.cs;
        let fixed = constants.intern(&template.constants)?;
        let mut ports = vec![ValueIndex::private(0); template.n_inout];
        for instance in block.ports.chunks_exact(template.n_inout) {
            for (slot, &index) in ports.iter_mut().zip(instance) {
                *slot = source(index);
            }
            append_constraints(&mut cs, template, |index| match index.segment() {
                ValueSegment::Constant => fixed[index.index() as usize],
                ValueSegment::InOut => ports[index.index() as usize],
                ValueSegment::Private => ValueIndex::private(next + index.index()),
                ValueSegment::Scratch => unreachable!("validated template has no scratch terms"),
            });
            next += template.n_private as u32;
        }
    }
    ensure!(next as usize == n_private, "merged private layout");
    cs.constants = constants.words;
    cs.validate()?;
    let layout = Layout {
        constants: cs.constants.clone(),
        literals: Vec::new(),
        control_constants: control.constants.clone(),
        control_inout: control.n_inout,
        control_private: control.n_private,
        visible: visible.to_vec(),
        skip,
        block_words,
        n_private,
    };
    Ok((cs, layout))
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::{Shift, ShiftedValueIndex};
    use binius_field::Ghash128b;

    fn empty(constants: &[u64], n_inout: usize, n_private: usize) -> ConstraintSystem {
        ValueVecLayout {
            n_const: constants.len(),
            n_inout,
            n_witness: n_private,
            n_internal: 0,
            n_scratch: 0,
        }
        .constraint_system_shape(constants.iter().copied().map(Word).collect())
    }

    fn template() -> ConstraintSystem {
        let [x, y, z] = [0, 1, 2].map(ValueIndex::inout);
        let [lo, hi, u, v, s] = [0, 1, 2, 3, 4].map(ValueIndex::private);
        let one = |index| vec![ShiftedValueIndex::plain(index)];
        let mut cs = empty(&[7, 42], 3, 5);
        cs.zero_constraints.push(ZeroConstraint::new([
            ShiftedValueIndex::new(x, [Shift::sll(1), Shift::srl(1)]),
            ShiftedValueIndex::plain(ValueIndex::constant(1)),
            ShiftedValueIndex::plain(s),
        ]));
        cs.and_constraints
            .push(AndConstraint::plain_abc([x], [y], [z]));
        cs.imul_constraints
            .push(ImulConstraint([x, y, lo, hi].map(one)));
        cs.bmul_constraints
            .push(BmulConstraint([x, y, y, x, u, v].map(one)));
        cs
    }

    fn private(x: u64, y: u64) -> [Word; 5] {
        let prod = u128::from(x) * u128::from(y);
        let field = |a: u64, b: u64| Ghash128b::new(u128::from(a) | (u128::from(b) << 64));
        let g = u128::from(field(x, y) * field(y, x));
        [
            prod as u64,
            (prod >> 64) as u64,
            g as u64,
            (g >> 64) as u64,
            ((x << 1) >> 1) ^ 42,
        ]
        .map(Word)
    }

    #[test]
    fn aliases_outputs_and_checks_every_constraint_kind() -> Result<()> {
        let [a, b, c, d, e, f] = [0, 1, 2, 3, 4, 5].map(ValueIndex::inout);
        let [x, y, t] = [0, 1, 2].map(ValueIndex::private);
        let mask = 0xffff_ffff_0000_ffff;
        let mut control = empty(&[mask, 7, 7], 6, 3);
        control.zero_constraints.push(ZeroConstraint::plain([f, t]));
        control
            .zero_constraints
            .push(ZeroConstraint::plain([t, ValueIndex::constant(2)]));
        let op = template();
        let blocks = [
            Block {
                cs: &op,
                ports: vec![a, b, x, x, ValueIndex::constant(0), e, e, d, y],
            },
            Block {
                cs: &op,
                ports: vec![c, c, c],
            },
        ];
        let visible = [d, a, b, c];
        let (cs, layout) = merge(&control, &visible, &blocks)?;
        assert_eq!(cs.constants, [mask, 7, 42].map(Word));
        assert_eq!(cs.n_inout, 8);
        assert_eq!(sizes(&cs), [5 + 4 * 5, 6, 4, 4, 4]);
        let m = 0xff81_1234_5656_7777;
        let n = 0xccff_abcd_1234_9876;
        let k = 0x81cc_ff00_0000_ffe1;
        let out = m & n & mask;
        let values = control.value_vec_from_data(
            &[m, n, 81, k, out, 7].map(Word),
            &[m & n, out & k, 7].map(Word),
        );
        let binding = [14, 15, 16, 17].map(Word);
        let assembled = layout.assemble(&values, &binding, |i, dst| {
            assert_eq!(dst.len(), [15, 5][i]);
            for (ports, private_words) in
                blocks[i].ports.chunks_exact(3).zip(dst.chunks_exact_mut(5))
            {
                let words = ports.iter().map(|&idx| values[idx]).collect::<Vec<_>>();
                private_words.copy_from_slice(&private(words[0].0, words[1].0));
                op.verify(&op.value_vec_from_data(&words, private_words))?;
            }
            Ok(())
        })?;
        assert_eq!(assembled.inout(), [k, m, n, 81, 14, 15, 16, 17].map(Word));
        assert_eq!(
            assembled.non_public()[..5],
            [out, 7, m & n, out & k, 7].map(Word)
        );
        cs.verify(&assembled)?;
        // Every local internal word participates, including the high halves.
        for i in 0..cs.n_private {
            let mut changed = assembled.clone();
            changed[ValueIndex::private(i as u32)].0 ^= 1;
            assert!(
                cs.verify(&changed).is_err(),
                "accepted altered private word {i}"
            );
        }
        let mut changed = assembled.clone();
        changed[ValueIndex::inout(1)].0 ^= 1;
        assert!(cs.verify(&changed).is_err());
        // Move a complete, locally valid private row to the wrong source.
        let mut splice = assembled;
        for (j, word) in private(81, 81).into_iter().enumerate() {
            splice[ValueIndex::private(5 + j as u32)] = word;
        }
        assert!(cs.verify(&splice).is_err());
        Ok(())
    }

    #[test]
    fn rejects_bad_shapes_and_sources_before_expanding() -> Result<()> {
        let control = empty(&[11], 1, 1);
        let op = template();
        let input = ValueIndex::inout(0);
        let secret = ValueIndex::private(0);
        for invalid in [
            ValueIndex::scratch(0),
            ValueIndex::private(1),
            ValueIndex::constant(1),
            ValueIndex::inout(1),
        ] {
            assert!(merge(&control, &[invalid], &[]).is_err());
            assert!(
                merge(
                    &control,
                    &[],
                    &[Block {
                        cs: &op,
                        ports: vec![input, input, invalid]
                    }]
                )
                .is_err()
            );
        }
        assert!(merge(&control, &[input, input], &[]).is_err());
        assert!(
            merge(
                &control,
                &[],
                &[Block {
                    cs: &op,
                    ports: vec![input]
                }]
            )
            .is_err()
        );
        let huge = empty(&[], 1, ConstraintSystem::MAX_VALUES_PER_SEGMENT);
        assert!(
            merge(
                &control,
                &[],
                &[Block {
                    cs: &huge,
                    ports: vec![input]
                }]
            )
            .is_err()
        );
        let (_, layout) = merge(
            &control,
            &[secret],
            &[Block {
                cs: &op,
                ports: vec![input; 3],
            }],
        )?;
        let binding = [Word(0); 4];
        let wrong = control.value_vec_from_data(&[], &[Word(0); 2]);
        assert!(layout.assemble(&wrong, &binding, |_, _| Ok(())).is_err());
        let correct = control.value_vec_from_data(&[Word(0)], &[Word(1)]);
        assert!(
            layout
                .assemble(&correct, &binding, |_, _| anyhow::bail!("fill failed"))
                .is_err()
        );
        Ok(())
    }
}
