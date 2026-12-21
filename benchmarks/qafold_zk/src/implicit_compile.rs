// Included in merge.rs. Dense merge is retained for differential tests.
use binius_core::constraint_system::implicit::{Family, Implicit};
use std::sync::Arc;

/// Keep the verifier's public word table bounded independently of the
/// number of distinct constants in the Section 6 control circuit.
pub(crate) fn compile_section6(
    control: Arc<ConstraintSystem>,
    visible: &[ValueIndex],
    blocks: &[(Arc<ConstraintSystem>, Arc<[ValueIndex]>)],
) -> Result<(Implicit, Layout)> {
    let (system, mut layout) = compile(control, visible, blocks)?;
    let system = system.bind_literals().map_err(anyhow::Error::msg)?;
    if !system.literals().is_empty() {
        layout.literals = std::mem::replace(&mut layout.constants, system.header.constants.clone());
        layout.n_private = system.header.n_private;
    }
    Ok((system, layout))
}

pub(crate) fn compile(
    control: Arc<ConstraintSystem>,
    visible: &[ValueIndex],
    blocks: &[(Arc<ConstraintSystem>, Arc<[ValueIndex]>)],
) -> Result<(Implicit, Layout)> {
    ensure!(
        visible == [0, 1, 2, 3].map(ValueIndex::inout) && control.n_inout >= 4,
        "the digest must lead the control inputs"
    );
    let mut constants = Constants::default();
    let control_constants = constants.intern(&control.constants)?;
    let identity = control.n_inout == 4
        && control_constants
            .iter()
            .enumerate()
            .all(|(i, &index)| index == ValueIndex::constant(i as u32));
    let mut n_private = control.n_inout - visible.len();
    let inputs: Arc<[ValueIndex]> = visible
        .iter()
        .copied()
        .chain((0..n_private).map(|i| ValueIndex::private(i as u32)))
        .collect();
    let mut families = vec![Family::new(
        control.clone(),
        1,
        control_constants,
        inputs,
        n_private,
    )];
    n_private = n_private
        .checked_add(control.n_private)
        .context("control size")?;
    let mut block_words = Vec::new();
    for (op, ports) in blocks {
        ensure!(
            op.n_inout != 0 && !ports.is_empty() && ports.len().is_multiple_of(op.n_inout),
            "incorrect template ports"
        );
        let instances = ports.len() / op.n_inout;
        let words = instances
            .checked_mul(op.n_private)
            .context("template size")?;
        let end = n_private.checked_add(words).context("trace size")?;
        ensure!(
            end <= Implicit::MAX_TRACE_WORDS,
            "implicit trace exceeds address budget ({end} words)"
        );
        for &index in ports.iter() {
            check_source(&control, index)?;
        }
        let mapped = if identity {
            ports.clone()
        } else {
            ports
                .iter()
                .map(|&index| families[0].resolve(0, index))
                .collect()
        };
        families.push(Family::new(
            op.clone(),
            instances,
            constants.intern(&op.constants)?,
            mapped,
            n_private,
        ));
        block_words.push(words);
        n_private = end;
    }
    let header = ValueVecLayout {
        n_const: constants.words.len(),
        n_inout: visible.len() + BINDING_WORDS,
        n_witness: n_private,
        n_internal: 0,
        n_scratch: 0,
    }
    .constraint_system_shape(constants.words.clone());
    let system = Implicit::new(header, families);
    let layout = Layout {
        constants: constants.words,
        literals: Vec::new(),
        control_constants: control.constants.clone(),
        control_inout: control.n_inout,
        control_private: control.n_private,
        visible: visible.to_vec(),
        skip: visible
            .iter()
            .map(|&idx| control.word_offset(idx))
            .collect(),
        block_words,
        n_private,
    };
    Ok((system, layout))
}

#[cfg(test)]
mod implicit_tests {
    use super::*;
    use binius_core::constraint_system::implicit::RowCounts;
    use binius_core::{Shift, ShiftedValueIndex};

    fn control_table() -> Arc<ConstraintSystem> {
        let mut words: Vec<Word> = (0..238).map(Word).collect();
        words.extend([Word::ALL_ONE, Word(0x0123_4567_89ab_cdef)]);
        let mut cs = ValueVecLayout {
            n_const: words.len(),
            n_inout: 5,
            n_witness: 1,
            n_internal: 0,
            n_scratch: 0,
        }
        .constraint_system_shape(words);
        cs.zero_constraints.push(ZeroConstraint::plain([
            ValueIndex::constant(238),
            ValueIndex::private(0),
        ]));
        Arc::new(cs)
    }

    #[test]
    fn section6_literals_bind_the_original_witness_and_repeated_ports() -> Result<()> {
        use binius_prover::KeyCollection;

        let control = control_table();
        let visible = [0, 1, 2, 3].map(ValueIndex::inout);
        let (small, _) = compile_section6(control.clone(), &visible, &[])?;
        assert_eq!(small.header.constants, control.constants);
        assert!(small.literals().is_empty());

        // A new 241st constant triggers the dictionary. The second literal
        // is shared with the control and the first port aliases a constant.
        let extra = Word(0xfedc_ba98_7654_3210);
        let mut op = ValueVecLayout {
            n_const: 2,
            n_inout: 2,
            n_witness: 1,
            n_internal: 0,
            n_scratch: 0,
        }
        .constraint_system_shape(vec![extra, control.constants[238]]);
        op.zero_constraints.push(ZeroConstraint::plain([
            ValueIndex::inout(0),
            ValueIndex::inout(1),
            ValueIndex::constant(0),
            ValueIndex::constant(1),
            ValueIndex::private(0),
        ]));
        let ports = [ValueIndex::constant(239), ValueIndex::inout(4)].repeat(256);
        let blocks = [(Arc::new(op), Arc::from(ports))];
        let (original, _) = compile(control.clone(), &visible, &blocks)?;
        let (system, layout) = compile_section6(control.clone(), &visible, &blocks)?;
        system.validate().map_err(anyhow::Error::msg)?;
        assert!(Arc::ptr_eq(&control, &system.families[0].template));
        assert!(Arc::ptr_eq(&blocks[0].0, &system.families[2].template));
        assert_eq!(system.header.n_const(), 240);
        assert_eq!(system.literals(), original.header.constants);
        assert_eq!(system.header.n_private, original.header.n_private + 241);
        assert_eq!(system.counts[0], original.counts[0] + 241);
        assert_eq!(
            system.families[2].resolve(255, ValueIndex::inout(0)),
            ValueIndex::private(2 + 239)
        );
        assert_eq!(
            system.families[2].resolve(255, ValueIndex::inout(1)),
            ValueIndex::private(0)
        );

        let trace = control.value_vec_from_data(&[1, 2, 3, 4, 7].map(Word), &[Word::ALL_ONE]);
        let mut witness = layout.assemble(&trace, &[Word(42); 4], |i, words| {
            assert_eq!(i, 0);
            assert_eq!(words.len(), 256);
            words.fill(control.constants[239] ^ Word(7) ^ extra ^ Word::ALL_ONE);
            Ok(())
        })?;
        assert_eq!(&witness.non_public()[2..243], system.literals());
        let mut dense = system.header.clone();
        for family in &system.families {
            for i in 0..family.instances {
                append_constraints(&mut dense, &family.template, |idx| family.resolve(i, idx));
            }
        }
        dense.verify(&witness)?;
        let keys = KeyCollection::build_shared(&system);
        assert_eq!(keys.hidden.n_words(), 243);
        assert_eq!(
            keys.shift_stats().1,
            KeyCollection::build_implicit(&system).shift_stats().1
        );
        #[cfg(feature = "preprocessed-wiring")]
        {
            let words: [Word; 8] = witness.inout().try_into()?;
            let prover_key = crate::native::Verifier::from_section6(system.clone())?;
            let proof = crate::native::Prover::new(&prover_key)?.prove(&prover_key, &witness)?;
            crate::native::Verifier::from_section6_online(system)?
                .verify_section6(&words, proof)?;
        }
        // The zero literal appears in no other constraint.
        witness.non_public_mut()[2] = Word::ONE;
        assert!(dense.verify(&witness).is_err());
        Ok(())
    }

    #[test]
    fn section6_literal_equations_and_aliases_are_checked() -> Result<()> {
        let mut control = control_table();
        Arc::make_mut(&mut control).constants.push(Word(241));
        let visible = [0, 1, 2, 3].map(ValueIndex::inout);
        let (system, _) = compile_section6(control, &visible, &[])?;
        let mut wrong = system.clone();
        wrong.header.constants.swap(0, 1);
        assert!(wrong.validate().is_err());
        let mut wrong = system.clone();
        let table = Arc::make_mut(&mut wrong.families[1].template);
        table.zero_constraints[238].0[0].pop();
        assert!(wrong.validate().is_err());
        let mut wrong = system.clone();
        let mut mapping: Vec<_> = (2..243).map(ValueIndex::private).collect();
        mapping.swap(238, 239);
        let mut inputs: Vec<_> = visible.into();
        inputs.push(ValueIndex::private(0));
        wrong.families[0] = Family::new(
            system.families[0].template.clone(),
            1,
            mapping,
            inputs.into(),
            1,
        );
        assert!(wrong.validate().is_err());
        assert!(wrong.validate_constant_bindings().is_err());
        Ok(())
    }

    #[test]
    fn a_large_repetition_uses_one_validated_template() -> Result<()> {
        let header = |n_inout, n_witness| {
            ValueVecLayout {
                n_const: 0,
                n_inout,
                n_witness,
                n_internal: 0,
                n_scratch: 0,
            }
            .constraint_system_shape(vec![])
        };
        let mut chip = header(1, 1 << 16);
        chip.zero_constraints.push(ZeroConstraint::plain([
            ValueIndex::inout(0),
            ValueIndex::private((1 << 16) - 1),
        ]));
        let template = Arc::new(chip);
        let rows = 1 << 12;
        let control = Arc::new(header(4, 0));
        let digest = [0, 1, 2, 3].map(ValueIndex::inout);
        let mut circuit = compile(
            control.clone(),
            &digest,
            &[(template.clone(), vec![digest[0]; rows].into())],
        )?
        .0;
        circuit.validate().map_err(anyhow::Error::msg)?;
        // A serialized dense CS of this declared size is still rejected.
        assert!(circuit.header.validate().is_err());
        assert_eq!(circuit.counts, [rows, 0, 0, 0]);
        assert_eq!(circuit.header.n_private, 1 << 28);
        assert!(Arc::ptr_eq(&template, &circuit.families[1].template));
        assert_eq!(
            circuit.families[1].resolve(rows - 1, ValueIndex::private((1 << 16) - 1)),
            ValueIndex::private((1 << 28) - 1)
        );
        circuit.header.n_private += 1;
        assert!(circuit.validate().is_err());
        assert!(
            compile(
                control,
                &digest,
                &[(template, vec![digest[0]; (1 << 13) + 1].into())]
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn template_assembly_preserves_aliases_and_both_shifts() -> Result<()> {
        let build = |n_inout, n_witness, constants: Vec<Word>| {
            ValueVecLayout {
                n_const: constants.len(),
                n_inout,
                n_witness,
                n_internal: 0,
                n_scratch: 0,
            }
            .constraint_system_shape(constants)
        };
        let control = Arc::new(build(5, 1, vec![Word(5), Word(5)]));
        let mut op = build(2, 1, vec![Word(5)]);
        op.zero_constraints.push(ZeroConstraint::new([
            ShiftedValueIndex::new(ValueIndex::inout(0), [Shift::sll(1), Shift::srl(1)]),
            ShiftedValueIndex::plain(ValueIndex::inout(1)),
            ShiftedValueIndex::plain(ValueIndex::private(0)),
        ]));
        let ports = vec![
            ValueIndex::inout(4),
            ValueIndex::constant(1),
            ValueIndex::private(0),
            ValueIndex::inout(1),
        ];
        let digest = [0, 1, 2, 3].map(ValueIndex::inout);
        let (reference, _) = merge(
            &control,
            &digest,
            &[Block {
                cs: &op,
                ports: ports.clone(),
            }],
        )?;
        let (system, layout) = compile(control.clone(), &digest, &[(Arc::new(op), ports.into())])?;
        system.validate().map_err(anyhow::Error::msg)?;
        assert_eq!(system.row_counts(), reference.row_counts());
        let trace = control.value_vec_from_data(&[1, 2, 3, 4, 7].map(Word), &[Word(9)]);
        let witness = layout.assemble(&trace, &[Word(42); 4], |_, words| {
            words.copy_from_slice(&[Word(7 ^ 5), Word(9 ^ 2)]);
            Ok(())
        })?;
        reference.verify(&witness)?;
        let family = &system.families[1];
        for (i, expected) in reference.zero_constraints.iter().enumerate() {
            for (index, term) in family.template.zero_constraints[0].0[0].iter().enumerate() {
                let mut resolved = *term;
                resolved.value_index = family.resolve(i, term.value_index);
                assert_eq!(resolved, expected.0[0][index]);
            }
        }
        let mut altered = system.clone();
        altered.counts[0] += 1;
        assert!(altered.validate().is_err());
        Ok(())
    }
}
