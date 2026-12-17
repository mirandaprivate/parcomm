//! Differential checks on compiled gates, including carry and alias attacks.
use super::*;

fn accepts(op: &Operation, ports: &[Word]) -> bool {
    assert_eq!(ports.len(), op.ports.len());
    let mut f = op.circuit.new_witness_filler();
    for (&wire, &word) in op.ports.iter().zip(ports) {
        f[wire] = word;
    }
    op.circuit.populate_wire_witness(&mut f).is_ok()
        && op.circuit.constraint_system().verify(f.value_vec()).is_ok()
}

fn guarded(guard: &Operation, op: &Operation, v: &[Word]) -> bool {
    v.chunks(LANES).all(|part| {
        let mut buf = [Word(0); LANES];
        buf[..part.len()].copy_from_slice(part);
        accepts(guard, &buf)
    }) && accepts(op, v)
}

#[test]
fn strict_range_on_every_lane() -> Result<()> {
    for p in [F65521, KOALA_BEAR] {
        let op = ranges(p)?;
        let mut v = [Word(p - 1); LANES];
        assert!(accepts(&op, &v));
        for j in 0..LANES {
            for bad in [p, p + 1, 1 << lane_width(p), 1 << 63, u64::MAX] {
                v[j] = Word(bad);
                assert!(!accepts(&op, &v), "p={p} lane={j}, bad={bad}");
            }
            v[j] = Word(0);
        }
        assert!(accepts(&op, &v));
    }
    Ok(())
}

#[test]
fn packed_add_matches_reference_including_carries() -> Result<()> {
    let mut seed = 0xa4093822299f31d0u64;
    for p in [F65521, KOALA_BEAR] {
        let old = Operation::sum_template(1, p, false)?;
        let op = sums(p)?;
        let guard = ranges(p)?;
        let mut v = [Word(0); 3 * LANES];
        for turn in 0..80 {
            for j in 0..LANES {
                let mut next = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed % p
                };
                let (x, y) = match turn {
                    0 => (0, 0),
                    1 => (p - 1, p - 1),
                    2 => (p - 1, 1),
                    3 => (p - 2, 1),
                    4..=19 => (p - 1, (turn >> (j % 4)) & 1),
                    _ => (next(), next()),
                };
                v[j] = Word(x);
                v[LANES + j] = Word(y);
                v[2 * LANES + j] = Word((x + y) % p);
            }
            assert!(accepts(&old, &v));
            assert!(guarded(&guard, &op, &v));
            let j = (turn as usize) % LANES + 2 * LANES;
            let original = v[j];
            for delta in [1, 2, p - 1] {
                v[j] = Word((original.0 + delta) % p);
                assert!(!guarded(&guard, &op, &v));
                assert!(!accepts(&old, &v));
            }
        }
        v.fill(Word(0));
        v[0] = Word(p);
        v[2 * LANES] = Word(p);
        assert!(accepts(&op, &v)); // Exact integer identities alone do not imply canonicality.
        assert!(!guarded(&guard, &op, &v));
    }
    Ok(())
}

#[test]
fn no_cancellation_or_lost_high_carry() -> Result<()> {
    let op = sums(F65521)?;
    for j in 0..LANES {
        let mut v = [Word(0); 3 * LANES];
        v[j] = Word(32768);
        v[LANES + j] = Word(32768);
        if j % 4 != 3 {
            v[2 * LANES + j + 1] = Word(1);
        }
        assert!(!accepts(&op, &v));
        v[2 * LANES + j] = Word(15);
        if j % 4 != 3 {
            v[2 * LANES + j + 1] = Word(0);
        }
        assert!(accepts(&op, &v));
    }
    Ok(())
}

#[test]
fn product_and_dot_output_and_inputs_guarded() -> Result<()> {
    for params in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
        let (p, d, _) = params;
        let guard = ranges(p)?;
        for terms in [1, dispatch::DOT_TERMS] {
            let op = product(params, terms)?;
            let old = Operation::direct_product(params, terms)?;
            let mut v = vec![Word(0); (2 * terms + 1) * d];
            for pair in v[..2 * terms * d].chunks_exact_mut(2 * d) {
                pair[0] = Word(p - 1);
                pair[d] = Word(p - 1);
            }
            v[2 * terms * d] = Word(terms as u64);
            assert!(guarded(&guard, &op, &v) && accepts(&old, &v));
            for i in 2 * terms * d..v.len() {
                v[i].0 += 1;
                assert!(!guarded(&guard, &op, &v));
                v[i].0 -= 1;
            }
            v.fill(Word(0));
            for j in [0, d, 2 * terms * d, v.len() - 1] {
                v[j] = Word(p);
                assert!(!guarded(&guard, &op, &v));
                v[j] = Word(0);
            }
        }
    }
    Ok(())
}

#[test]
fn arithmetic_routing_deduplicates_wires_and_includes_all_families() -> Result<()> {
    use binius_core::ValueVecLayout;
    let control = ValueVecLayout {
        n_const: 1,
        n_inout: 4,
        n_witness: 70,
        n_internal: 0,
        n_scratch: 0,
    }
    .constraint_system_shape(vec![Word(0)]);
    let unused = ValueIndex::inout(3);
    let x = ValueIndex::private(0);
    let y = ValueIndex::inout(0);
    let z = ValueIndex::constant(0);
    let w = ValueIndex::private(69);
    for params in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
        for dots in [0, 1] {
            let mut ops = vec![
                Operation::hash_pair_template(2, false)?,
                Operation::direct_product(params, 1)?,
                Operation::sum_template(1, params.0, false)?,
            ];
            if dots != 0 {
                ops.push(Operation::direct_product(params, dispatch::DOT_TERMS)?);
            }
            let mut blocks: Vec<Block> = ops
                .iter()
                .enumerate()
                .map(|(i, op)| {
                    let mut wires = vec![x; op.ports.len()];
                    *wires.last_mut().unwrap() = [unused, y, z, w][i];
                    (op.circuit.shared_constraints(), wires.into())
                })
                .collect();
            let bad = [(blocks[1].0.clone(), Arc::from([ValueIndex::private(70)]))];
            assert!(unique(&control, &bad).is_err());
            let old: Vec<_> = blocks.iter().map(|b| b.1.clone()).collect();
            let stats = |label: &str, ops: &[Operation]| {
                for (i, op) in ops.iter().enumerate().skip(1) {
                    let cs = op.circuit.constraint_system();
                    let [zero, and, imul, bmul] = cs.row_counts();
                    eprintln!(
                        "V13_GATE,{label},{},{i},{},{zero},{and},{imul},{bmul}",
                        params.0, cs.n_private
                    );
                }
            };
            if dots == 1 {
                stats("v11", &ops);
            }
            attach(&control, params, dots, &mut blocks, &mut ops)?;
            if dots == 1 {
                stats("v13", &ops);
            }
            for (before, after) in old.iter().zip(&blocks) {
                assert_eq!(before, &after.1);
            }
            let mut expected = vec![x, y, z];
            if dots != 0 {
                expected.push(w);
            }
            expected.resize(LANES, *expected.last().unwrap());
            assert_eq!(&*blocks.last().unwrap().1, &expected);
            assert_eq!(blocks.len(), ops.len());
        }
    }
    Ok(())
}

// Populate an actual merged trace, including the mandatory hash and
// extension-product families. The only forged value is the shared x=z=p.
#[test]
fn merged_guard_rejects_modulus_even_if_all_integer_sums_hold() -> Result<()> {
    use binius_circuits::blake3::ref_compress;
    use binius_core::ValueVecLayout;
    for params in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
        let mut ops = vec![
            Operation::hash_pair_template(2, false)?,
            Operation::direct_product(params, 1)?,
            Operation::sum_template(1, params.0, false)?,
        ];
        let visible = [0, 1, 2, 3].map(ValueIndex::inout);
        let control = Arc::new(
            ValueVecLayout {
                n_const: 0,
                n_inout: 4,
                n_witness: 10,
                n_internal: 0,
                n_scratch: 0,
            }
            .constraint_system_shape(vec![]),
        );
        let zero = ValueIndex::private(0);
        let alias = ValueIndex::private(1);
        let mut blocks = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let mut ports = vec![zero; op.ports.len()];
            if i == 0 {
                for j in 0..8 {
                    ports[54 + 2 * j..56 + 2 * j].fill(ValueIndex::private(j as u32 + 2));
                }
            } else if i == 2 {
                ports[0] = alias;
                ports[2 * LANES] = alias;
            }
            blocks.push((op.circuit.shared_constraints(), Arc::from(ports)));
        }
        attach(&control, params, 0, &mut blocks, &mut ops)?;
        let (implicit, layout) = merge::compile(control.clone(), &visible, &blocks)?;
        implicit.validate().map_err(anyhow::Error::msg)?;
        let flat: Vec<_> = blocks
            .iter()
            .map(|(cs, ports)| merge::Block {
                cs,
                ports: ports.to_vec(),
            })
            .collect();
        let (reference, _) = merge::merge(&control, &visible, &flat)?;
        assert_eq!(reference.row_counts(), implicit.row_counts());
        let (unguarded, _) = merge::merge(&control, &visible, &flat[..3])?;
        let guard = implicit.families.last().unwrap();
        let sum = &implicit.families[3];
        let source = sum.resolve(0, ValueIndex::inout(0));
        assert_eq!(
            source,
            sum.resolve(0, ValueIndex::inout((2 * LANES) as u32))
        );
        assert_eq!(source, guard.resolve(0, ValueIndex::inout(1)));
        let cv = ref_compress(&[0; 8], &[0; 16], 0, 0, 0);
        for x in [params.0 - 1, params.0] {
            let mut private = vec![Word(0), Word(x)];
            private.extend(cv.into_iter().map(|v| Word(v.into())));
            let raw = control.value_vec_from_data(&[Word(0); 4], &private);
            // The honest filler already rejects p. Splice in an independently
            // valid range witness for p-1 to exercise the actual merged gates.
            private[1] = Word(params.0 - 1);
            let substitute = control.value_vec_from_data(&[Word(0); 4], &private);
            let trace = layout.assemble(&raw, &[Word(7); 4], |i, dst| {
                let source = if i == 3 { &substitute } else { &raw };
                populate(&ops[i], &blocks[i].1, source, dst)
            })?;
            assert_eq!(reference.verify(&trace).is_ok(), x < params.0);
            // Dropping the last template would accept the forged equality.
            let truncated = unguarded
                .value_vec_from_data(trace.inout(), &trace.non_public()[..unguarded.n_private]);
            unguarded.verify(&truncated)?;
        }
    }
    Ok(())
}
