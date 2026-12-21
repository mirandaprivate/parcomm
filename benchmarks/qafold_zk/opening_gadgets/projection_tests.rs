//! Component checks for the fixed-capacity terminal projection. Use the
//! production hint path, and check both circuits against a dense native TBV.
use anyhow::Result;
use binius_core::Word;
use binius_frontend::CircuitBuilder;
use mikros_qafold::{Digest, ProtocolHash};
use mikros_qafold::{FullPrime65521Ext8, ShortBaseField, koalabear::KoalaBearExt4};
use opening_gadgets::{
    collection_eo::Claim,
    dispatch, finalize_projection, hashes, hidden_layout, hidden_query,
    model_opening::FieldShape,
    model_wire::{MatrixShape, make_buckets},
};
use rand08::{SeedableRng, rngs::StdRng};

fn monomial<F: ShortBaseField>(index: usize, point: &[F]) -> F {
    point.iter().enumerate().fold(F::one(), |value, (i, x)| {
        if index >> i & 1 == 0 {
            value
        } else {
            value * *x
        }
    })
}

fn check<F: ShortBaseField>(
    dimension: usize,
    logical: usize,
    packed_log: usize,
    sizes: [[usize; 2]; 4],
) -> Result<()> {
    let field = FieldShape::for_modulus(F::MODULUS as u64)?;
    let mut rng = StdRng::seed_from_u64(0xcafe_1200 + dimension as u64);
    let mut sample = || F::sample_uniform(&mut rng);
    let batch = [sample(), sample()];
    let padding: Vec<_> = (0..logical).map(|_| sample()).collect();
    let mix = sample();
    let mut fold = vec![sample()];
    for i in 1..packed_log {
        fold.push(fold[i - 1] * fold[i - 1]);
    }
    fold.extend((packed_log..logical).map(|_| sample()));
    let points = sizes.map(|[rows, cols]| {
        let mut axis = |n| {
            (0..dimension)
                .map(|i| {
                    if (1usize << i) < n {
                        sample()
                    } else {
                        F::zero()
                    }
                })
                .collect::<Vec<_>>()
        };
        let row = axis(rows);
        let col = axis(cols);
        (row, col, if rows != 0 { sample() } else { F::zero() })
    });

    // Enumerate actual positions without using the circuit's interval,
    // window, prefix or tensor routines. The slot bits for batching are MSB-first.
    let weights = std::array::from_fn::<_, 4, _>(|slot| {
        let factor = |i: usize| {
            if slot >> (1 - i) & 1 == 0 {
                F::one() - batch[i]
            } else {
                batch[i]
            }
        };
        factor(0) * factor(1)
    });
    let mut claim = F::zero();
    for (slot, &(_, _, value)) in points.iter().enumerate() {
        claim += weights[slot] * value;
    }
    let shapes: Vec<_> = sizes
        .iter()
        .take_while(|size| size[0] != 0)
        .map(|&[rows, cols]| MatrixShape { rows, cols })
        .collect();
    let (occupied, buckets) = make_buckets(&shapes)?;
    let mut dense = vec![F::zero(); 1 << logical];
    let mut physical = vec![false; dense.len()];
    for tile in buckets {
        let (row, col, _) = &points[tile.matrix];
        for i in 0..tile.rows {
            for j in 0..tile.cols {
                let pos = tile.offset + i * tile.cols + j;
                dense[pos] = weights[tile.matrix]
                    * monomial(tile.row_offset + i, row)
                    * monomial(tile.col_offset + j, col);
                physical[pos] = i < tile.physical_rows && j < tile.physical_cols;
            }
        }
    }
    let mut scale = F::zero();
    let mut internal_pad = F::zero();
    for (pos, &coefficient) in dense.iter().enumerate() {
        let weight = monomial(pos, &fold);
        scale += coefficient * weight;
        if !physical[pos] {
            let correction = mix * monomial(pos, &padding) * weight;
            scale += correction;
            if pos < occupied {
                internal_pad += correction;
            }
        }
    }

    let mut builder = CircuitBuilder::new();
    // The dispatcher requires both mandatory chip types and a four-word digest.
    let digest = std::array::from_fn(|_| builder.add_inout());
    let shape_wires = sizes.map(|_| [builder.add_witness(), builder.add_witness()]);
    let tiles = hidden_layout::constrain(&builder, &shape_wires, dimension, logical, 1 << logical);
    let mut assigned = Vec::new();
    let mut allocate = |value: F| {
        let wires = field.alloc_private(&builder);
        assigned.push((wires.clone(), value));
        wires
    };
    let claims = points.map(|(row, col, value)| Claim {
        row: row.into_iter().map(&mut allocate).collect(),
        col: col.into_iter().map(&mut allocate).collect(),
        value: allocate(value),
    });
    let batch = batch.map(&mut allocate);
    let padding: Vec<_> = padding.into_iter().map(&mut allocate).collect();
    let mix = allocate(mix);
    let packed = allocate(fold[0]);
    let binary: Vec<_> = fold[packed_log..]
        .iter()
        .copied()
        .map(&mut allocate)
        .collect();
    // Keep the reference and shared circuit outputs separate. Their only
    // constraints are equality to the corresponding computed coefficients.
    let outputs: [[Vec<_>; 2]; 2] = std::array::from_fn(|_| {
        [claim, scale].map(|value| {
            let limbs: Vec<_> = (0..field.degree).map(|_| builder.add_witness()).collect();
            assigned.push((limbs.clone(), value));
            limbs
        })
    });
    let ((), schedule) = dispatch::collect_with_dots(|| {
        let hash = hashes::Blake3::new(&builder).finish(&mut builder);
        for (computed, word) in hashes::quad_words(&builder, &hash).into_iter().zip(digest) {
            builder.assert_eq("fixture digest", computed, word);
        }
        for (project, expected) in [hidden_query::terminal, hidden_query::terminal_shared]
            .into_iter()
            .zip(&outputs)
        {
            let query = project(
                &builder, field, &claims, &tiles, &batch, &padding, &mix, &packed, &binary,
            );
            assert_eq!(query.terms.len(), 1);
            let term = &query.terms[0];
            assert_eq!(term.offset, 0);
            assert!(term.factors.is_empty());
            for (actual, target) in [&query.claim, &term.scale].into_iter().zip(expected) {
                assert_eq!(actual.len(), field.degree);
                for (&limb, &reference) in actual.iter().zip(target) {
                    builder.assert_eq("native terminal coefficient", limb, reference);
                }
            }
        }
        finalize_projection(&builder, &digest);
        Ok(())
    })?;
    let circuit = builder.build();
    schedule.check(&circuit)?;
    let system = circuit.constraint_system();
    let mut witness = circuit.new_witness_filler();
    witness.pack_bytes_le(&digest, &ProtocolHash::digest([]));
    for (wires, shape) in shape_wires.iter().zip(sizes) {
        for (&wire, n) in wires.iter().zip(shape) {
            witness[wire] = Word(n as u64);
        }
    }
    for (wires, value) in assigned {
        field.fill(&mut witness, &wires, value);
    }
    circuit.populate_wire_witness(&mut witness)?;
    system.verify(witness.value_vec())?;

    // Change one canonical expected coefficient at a time. This checks
    // output binding independently of canonical representation checks.
    let expected = &outputs[1];
    for &wire in expected.iter().flatten() {
        let original = witness[wire];
        witness[wire] = Word((original.0 + 1) % field.modulus);
        assert!(system.verify(witness.value_vec()).is_err());
        witness[wire] = original;
    }
    if physical[..occupied].contains(&false) {
        assert_ne!(internal_pad, F::zero());
        field.fill(&mut witness, &expected[1], scale - internal_pad);
        assert!(system.verify(witness.value_vec()).is_err());
    }
    Ok(())
}

#[test]
fn shared_projection_matches_dense_and_rejects_changed_claims() -> Result<()> {
    for (dimension, logical, packed, sizes) in [
        // Fourth interval rounded from 3 to 4 on both axes. Mixed offsets,
        // singleton axes, empty slots and the unoccupied suffix are all live.
        (5, 11, 4, [[31, 31], [1, 9], [9, 1], [0, 0]]),
        (6, 11, 6, [[63, 15], [17, 31], [1, 64], [0, 0]]),
        // Exact dyadic fill with more reserved axis bits than logical bits.
        (11, 10, 1, [[32, 32], [0, 0], [0, 0], [0, 0]]),
        // Full-width final window, one-hot widths at the dimension bound.
        (4, 12, 3, [[7, 13], [1, 1], [15, 16], [16, 16]]),
    ] {
        check::<FullPrime65521Ext8>(dimension, logical, packed, sizes)?;
        check::<KoalaBearExt4>(dimension, logical, packed, sizes)?;
    }
    Ok(())
}
