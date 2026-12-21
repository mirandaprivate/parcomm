//! Capture dispatch counts with actual production tensors, without constructing
//! a four-model witness. Deliberately small slot counts check the affine law.
use anyhow::Result;
use binius_frontend::CircuitBuilder;
use opening_gadgets::{
    collection_eo::Claim,
    dispatch, finalize_projection,
    hashes::Blake3,
    hidden_layout, hidden_query,
    model_opening::FieldShape,
    raw_field::{F65521, KOALA_BEAR},
    unshared_query,
};

fn count(
    p: u64,
    log: usize,
    pack: usize,
    slots: usize,
    dim: usize,
    shared: bool,
) -> Result<[usize; 3]> {
    let (_, schedule) = dispatch::collect_with_dots(|| {
        let mut b = CircuitBuilder::new();
        let digest = std::array::from_fn(|_| b.add_inout());
        // A single empty hash satisfies the recorder's mandatory hash family.
        let _ = Blake3::new(&b).finish(&mut b);
        let f = FieldShape::for_modulus(p)?;
        let words = |n| (0..n).map(|_| f.alloc_private(&b)).collect::<Vec<_>>();
        let shapes: Vec<_> = (0..slots)
            .map(|_| [b.add_witness(), b.add_witness()])
            .collect();
        let tiles = hidden_layout::constrain(&b, &shapes, dim, log, 1 << log);
        let claims: Vec<_> = (0..slots)
            .map(|_| Claim {
                row: words(dim),
                col: words(dim),
                value: f.alloc_private(&b),
            })
            .collect();
        let terminal = if shared {
            hidden_query::terminal_shared
        } else {
            unshared_query::terminal_shared
        };
        let _ = terminal(
            &b,
            f,
            &claims,
            &tiles,
            &words(slots.ilog2() as usize),
            &words(log),
            &f.alloc_private(&b),
            &f.alloc_private(&b),
            &words(log - pack),
        );
        finalize_projection(&b, &digest);
        Ok(())
    })?;
    Ok([schedule.counts[1], schedule.dots, schedule.additions])
}

#[test]
fn hidden_query_costs() -> Result<()> {
    for (log, pack, slots, dim) in [
        (34, 4, 512, 18),
        (37, 6, 1024, 18),
        (14, 4, 8, 9),
        (17, 4, 8, 9),
    ] {
        for p in [F65521, KOALA_BEAR] {
            for shared in [false, true] {
                let first = count(p, log, pack, 1, dim, shared)?;
                let next = count(p, log, pack, 2, dim, shared)?;
                let check = count(p, log, pack, 4, dim, shared)?;
                let predicted = |n: usize| -> [usize; 3] {
                    std::array::from_fn(|i| first[i] + (n - 1) * (next[i] - first[i]))
                };
                assert_eq!(predicted(4), check);
                let [single, dots, sums] = predicted(slots);
                assert_eq!(dots, if shared { 2 * slots } else { 0 });
                eprintln!(
                    "QUERY_COST,{},{p},{log},{pack},{slots},{dim},{single},{dots},{sums}",
                    if shared { 12 } else { 11 }
                );
            }
        }
    }
    Ok(())
}

// Use the real v11/v12 operation hints and compare both terminal values.
// The separate proof tests constrain those hints through the full templates.
#[test]
fn equivalent_for_zero_factors_and_secret_boundaries() -> Result<()> {
    use binius_core::Word;
    for p in [F65521, KOALA_BEAR] {
        let (circuit, _) = dispatch::collect_with_dots(|| {
            let mut b = CircuitBuilder::new();
            let digest = std::array::from_fn(|_| b.add_inout());
            let _ = Blake3::new(&b).finish(&mut b);
            let f = FieldShape::for_modulus(p)?;
            let shapes = std::array::from_fn::<_, 2, _>(|_| [b.add_inout(), b.add_inout()]);
            let tiles = hidden_layout::constrain(&b, &shapes, 9, 17, 115200);
            let mut seed = 9u64;
            let mut word = || {
                (0..f.degree)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        b.add_constant_64(seed % p)
                    })
                    .collect::<Vec<_>>()
            };
            let claims: Vec<_> = (0..2)
                .map(|_| Claim {
                    row: (0..9).map(|_| word()).collect(),
                    col: (0..9).map(|_| word()).collect(),
                    value: word(),
                })
                .collect();
            let batch = [word()];
            let mut padding: Vec<_> = (0..17).map(|_| word()).collect();
            let mix = word();
            let mut packed = vec![b.add_constant_64(0); f.degree];
            packed[0] = b.add_constant_64(1);
            padding[0] = packed.clone();
            let first_factor = b.add_inout();
            padding[0][0] = first_factor;
            let binary: Vec<_> = (0..13).map(|_| word()).collect();
            let old = unshared_query::terminal_shared(
                &b, f, &claims, &tiles, &batch, &padding, &mix, &packed, &binary,
            );
            let new = hidden_query::terminal_shared(
                &b, f, &claims, &tiles, &batch, &padding, &mix, &packed, &binary,
            );
            assert_eq!(old.terms.len(), 1);
            assert_eq!(new.terms.len(), 1);
            assert_eq!(old.claim.len(), new.claim.len());
            assert_eq!(old.terms[0].scale.len(), new.terms[0].scale.len());
            for (x, y) in old.claim.iter().zip(&new.claim) {
                b.assert_eq("same batched claim", *x, *y);
            }
            for (x, y) in old.terms[0].scale.iter().zip(&new.terms[0].scale) {
                b.assert_eq("same hidden projection", *x, *y);
            }
            finalize_projection(&b, &digest);
            Ok((b.build(), shapes, digest, first_factor))
        })?;
        let (circuit, shapes, digest, first_factor) = circuit;
        for values in [
            [1, 1, 0, 0],
            [127, 49, 3, 5],
            [63, 31, 31, 63],
            [1, 512, 512, 1],
            [4, 1, 1, 4],
        ] {
            for first in [p - 1, 0, 23] {
                let mut fill = circuit.new_witness_filler();
                fill[first_factor] = Word(first);
                for x in digest {
                    fill[x] = Word::ZERO;
                }
                for (&x, y) in shapes.iter().flatten().zip(values) {
                    fill[x] = Word(y);
                }
                circuit.populate_wire_witness(&mut fill)?;
                circuit.constraint_system().verify(fill.value_vec())?;
            }
        }
    }
    Ok(())
}
