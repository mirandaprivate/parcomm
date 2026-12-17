//! Differential checks for the actual v11 templates used by the merged circuit.
use super::*;

fn accepts(op: &Operation, ports: &[Word]) -> bool {
    assert_eq!(ports.len(), op.ports.len());
    let mut filler = op.circuit.new_witness_filler();
    for (&wire, &word) in op.ports.iter().zip(ports) {
        filler[wire] = word;
    }
    op.circuit.populate_wire_witness(&mut filler).is_ok()
        && op
            .circuit
            .constraint_system()
            .verify(filler.value_vec())
            .is_ok()
}

// Independent schoolbook product in Z[X]/(X^degree - nr). Keep the entire
// dot product in u128 and reduce only once, after all polynomial folds.
fn reference(inputs: &[Word], (p, degree, nr): (u64, usize, u64)) -> Vec<Word> {
    let mut sums = vec![0u128; degree];
    for pair in inputs.chunks_exact(2 * degree) {
        let (lhs, rhs) = pair.split_at(degree);
        for (i, x) in lhs.iter().enumerate() {
            for (j, y) in rhs.iter().enumerate() {
                let weight = if i + j >= degree { nr } else { 1 };
                sums[(i + j) % degree] += u128::from(x.0) * u128::from(y.0) * u128::from(weight);
            }
        }
    }
    sums.into_iter()
        .map(|x| Word((x % u128::from(p)) as u64))
        .collect()
}

#[test]
fn karatsuba_matches_schoolbook_and_binds_each_residue() -> Result<()> {
    let mut seed = 0xa409_3822_299f_31d0u64;
    for params in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
        let (p, degree, _) = params;
        for terms in [1, 16] {
            let op = Operation::direct_product(params, terms)?;
            assert_eq!(
                op.circuit.constraint_system().n_imul_constraints(),
                if p == KOALA_BEAR && terms == 1 {
                    11
                } else {
                    9 * terms
                }
            );
            let end = 2 * degree * terms;
            for sample in 0..35 {
                let mut ports: Vec<_> = (0..end)
                    .map(|i| {
                        Word(match sample {
                            0 => p - 1,
                            1 => {
                                if i % 3 == 1 {
                                    0
                                } else {
                                    p - 1
                                }
                            }
                            2 => {
                                if i % degree == degree - 1 {
                                    p - 1
                                } else {
                                    1
                                }
                            }
                            _ => {
                                seed ^= seed << 13;
                                seed ^= seed >> 7;
                                seed ^= seed << 17;
                                seed % p
                            }
                        })
                    })
                    .collect();
                ports.extend(reference(&ports, params));
                assert!(accepts(&op, &ports), "p={p} terms={terms} sample={sample}");
                if sample == 0 {
                    // Every multiplicand is nonzero in this case. A change to
                    // any one input or output must invalidate the fixed claim.
                    for lane in 0..ports.len() {
                        let saved = ports[lane];
                        ports[lane] = Word((saved.0 + 1) % p);
                        assert!(!accepts(&op, &ports), "p={p} terms={terms} lane={lane}");
                        ports[lane] = saved;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn karatsuba_rejects_noncanonical_and_high_bits_in_every_lane() -> Result<()> {
    for params in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
        let (p, _, _) = params;
        let above_width = p.next_power_of_two();
        for terms in [1, 16] {
            let op = Operation::direct_product(params, terms)?;
            let mut ports = vec![Word::ZERO; op.ports.len()];
            assert!(accepts(&op, &ports));
            // The opposite factor is zero. An invalid input therefore cannot
            // be detected solely by comparing the final product to zero.
            for lane in 0..ports.len() {
                for invalid in [p, above_width - 1, above_width, 1u64 << 63, u64::MAX] {
                    ports[lane] = Word(invalid);
                    assert!(
                        !accepts(&op, &ports),
                        "p={p} terms={terms} lane={lane} invalid={invalid}"
                    );
                }
                ports[lane] = Word::ZERO;
            }
        }
    }
    Ok(())
}

// Report the actual lowered circuits including all carries, hints and bit checks.
// Keep the v10 reference local to this test, outside the new dispatch branch.
#[test]
fn compare_template_costs() -> Result<()> {
    use binius_frontend::CircuitBuilder;
    use opening_gadgets::raw_field::PrimeField;

    for params in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
        let (p, degree, nr) = params;
        for terms in [1, 16] {
            let b = CircuitBuilder::new();
            let f = PrimeField::new(&b, p);
            let ports: Vec<_> = (0..(2 * terms + 1) * degree)
                .map(|_| b.add_inout())
                .collect();
            let (inputs, output) = ports.split_at(2 * terms * degree);
            for &x in inputs {
                f.constrain(x);
            }
            let (lhs, rhs): (Vec<_>, Vec<_>) = inputs
                .chunks_exact(2 * degree)
                .map(|xy| (xy[..degree].to_vec(), xy[degree..].to_vec()))
                .unzip();
            f.constrain_ext_dot_grouped(&lhs, &rhs, nr, output);
            let reference = Operation::new(b, ports, 1)?;
            let candidate = Operation::direct_product(params, terms)?;
            for (v, op) in [(10, reference), (11, candidate)] {
                let cs = op.circuit.constraint_system();
                let [zero, and, imul, bmul] = cs.row_counts();
                assert_eq!(
                    imul,
                    terms
                        * if v == 10 {
                            16
                        } else if p == KOALA_BEAR && terms == 1 {
                            11
                        } else {
                            9
                        }
                );
                eprintln!(
                    "TEMPLATE_COST,{v},{p},{terms},{},{zero},{and},{imul},{bmul}",
                    cs.n_private
                );
            }
        }
    }
    Ok(())
}

// Verify all bucket offsets, including absent axes, the rounded fourth
// interval, and the 2^30 axis bound. Raw matrix area must still use IMUL.
#[test]
fn monomial_bucket_areas_match_integer_offsets() -> Result<()> {
    use binius_frontend::CircuitBuilder;
    use opening_gadgets::hidden_layout;
    let b = CircuitBuilder::new();
    let shapes: [[_; 2]; 2] = std::array::from_fn(|_| [b.add_inout(), b.add_inout()]);
    let mut ports = shapes.concat();
    let buckets = hidden_layout::constrain(&b, &shapes, 30, 37, 1 << 37);
    for bucket in buckets {
        let expected = b.add_inout();
        b.assert_eq("integer bucket offset", expected, bucket.offset);
        ports.push(expected);
    }
    let op = Operation::new(b, ports, 1)?;
    let cs = op.circuit.constraint_system();
    assert_eq!(cs.n_imul_constraints(), 2);
    // Other selector gates can also lower to BMUL.
    assert!(cs.n_bmul_constraints() >= 32);
    let parts = |mut n: u64| -> [u64; 4] {
        std::array::from_fn(|i| {
            if n == 0 {
                return 0;
            }
            if i == 3 {
                return n.next_power_of_two();
            }
            let x = 1 << n.ilog2();
            n -= x;
            x
        })
    };
    for dims in [
        [127, 49, 3, 5],
        [1, 1, 0, 0],
        [1 << 30, 64, 64, 1 << 30],
        [512, 512, 512, 512],
        [31, 31, 31, 1],
    ] {
        let areas: Vec<_> = dims
            .chunks_exact(2)
            .flat_map(|xy| {
                let cols = parts(xy[1]);
                parts(xy[0])
                    .into_iter()
                    .flat_map(move |x| cols.map(|y| x * y))
            })
            .collect();
        let mut values = dims.map(Word).to_vec();
        for (i, area) in areas.iter().enumerate() {
            let start = if *area == 0 {
                0
            } else {
                areas
                    .iter()
                    .enumerate()
                    .filter(|(j, a)| *a > area || (*a == area && *j < i))
                    .map(|(_, a)| *a)
                    .sum()
            };
            values.push(Word(start));
        }
        assert!(accepts(&op, &values));
        values[4].0 ^= 1;
        assert!(!accepts(&op, &values));
    }
    // The exact product exceeds the permitted padded layout.
    let mut oversized = vec![Word::ZERO; 36];
    oversized[0] = Word(1 << 30);
    oversized[1] = Word(1 << 30);
    assert!(!accepts(&op, &oversized));
    Ok(())
}
