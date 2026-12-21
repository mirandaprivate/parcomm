//! Compare against the v11/v13 query relation using identical constrained
//! layouts and points. No model witness is needed by these tests.
use anyhow::Result;
use binius_core::Word;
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

#[test]
fn offset_suffix_preserves_terminal_query() -> Result<()> {
    for p in [F65521, KOALA_BEAR] {
        let (circuit, schedule) = dispatch::collect_with_dots(|| {
            let mut b = CircuitBuilder::new();
            let digest = std::array::from_fn(|_| b.add_inout());
            let _ = Blake3::new(&b).finish(&mut b);
            let f = FieldShape::for_modulus(p)?;
            let shapes = std::array::from_fn::<_, 2, _>(|_| [b.add_inout(), b.add_inout()]);
            let tiles = hidden_layout::constrain(&b, &shapes, 9, 17, 1 << 17);
            let mut state = 7717u64;
            let mut word = || {
                (0..f.degree)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        b.add_constant_64(state % p)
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
            let padding: Vec<_> = (0..17).map(|_| word()).collect();
            let mix = word();
            let packed = word();
            let mut binary: Vec<_> = (0..13).map(|_| word()).collect();
            let x = b.add_inout();
            binary[4] = vec![b.add_constant_64(0); f.degree];
            binary[4][0] = x;
            let old = unshared_query::terminal_shared(
                &b, f, &claims, &tiles, &batch, &padding, &mix, &packed, &binary,
            );
            let new = hidden_query::terminal_shared(
                &b, f, &claims, &tiles, &batch, &padding, &mix, &packed, &binary,
            );
            assert_eq!(old.terms.len(), 1);
            assert_eq!(new.terms.len(), 1);
            for i in 0..f.degree {
                b.assert_eq("batched claim", old.claim[i], new.claim[i]);
                b.assert_eq(
                    "terminal scale",
                    old.terms[0].scale[i],
                    new.terms[0].scale[i],
                );
            }
            finalize_projection(&b, &digest);
            Ok((b.build(), shapes, digest, x))
        })?;
        assert!(schedule.counts[1] > 0);
        let (circuit, shapes, digest, x) = circuit;
        for values in [
            [1, 1, 0, 0],
            [31, 31, 31, 31], // tight factor 8 and tied final intervals
            [15, 17, 1, 1],   // K = 256, last offset = 255
            [15, 273, 1, 1],  // K = 4096, last offset = 4095
            [255, 256, 1, 1],
            [255, 256, 256, 256], // K = 2^17 after rounding
            [256, 256, 255, 255],
            [511, 31, 31, 511],
            [512, 1, 1, 512],
        ] {
            for factor in [0, 1, p - 1, 483] {
                let mut fill = circuit.new_witness_filler();
                for wire in digest {
                    fill[wire] = Word::ZERO;
                }
                fill[x] = Word(factor);
                for (&wire, value) in shapes.iter().flatten().zip(values) {
                    fill[wire] = Word(value);
                }
                circuit.populate_wire_witness(&mut fill)?;
                circuit.constraint_system().verify(fill.value_vec())?;
            }
        }
    }
    Ok(())
}

// Count real dispatch calls. 128 and 256 slots both use the same four-window
// horizon as the archived 512 and 1024 slot statements. Only the public
// control graph is recorded, without allocating any proof tables.
#[test]
fn offset_window_costs() -> Result<()> {
    for (log, pack) in [(34usize, 4usize), (37, 6)] {
        for p in [F65521, KOALA_BEAR] {
            for slots in [128usize, 256] {
                let before = count(p, log, pack, slots, 18, false)?;
                let after = count(p, log, pack, slots, 18, true)?;
                let savings = 32 * slots * (log.div_ceil(4) - 5) - 4 * (log - 17);
                assert_eq!(after[0] + savings, before[0]);
                assert_eq!(after[1..], before[1..]);
                eprintln!(
                    "OFFSET_COST,{p},{log},{slots},{},{},{},{}",
                    before[0], after[0], after[1], after[2]
                );
            }
        }
    }
    Ok(())
}

// Optional, larger dispatch-only check. No b.build(), witness or PCS table.
#[test]
#[ignore = "records the two largest public query schedules"]
fn full_offset_schedule() -> Result<()> {
    for (log, pack, slots) in [(34usize, 4usize, 512usize), (37, 6, 1024)] {
        for p in [F65521, KOALA_BEAR] {
            let before = count(p, log, pack, slots, 18, false)?;
            let after = count(p, log, pack, slots, 18, true)?;
            let saved = 32 * slots * (log.div_ceil(4) - 5) - 4 * (log - 17);
            assert_eq!(after[0] + saved, before[0]);
            assert_eq!(before[1..], after[1..]);
            eprintln!(
                "MODEL_QUERY,{p},{log},{slots},{},{},{},{}",
                before[0], after[0], after[1], after[2]
            );
        }
    }
    Ok(())
}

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
