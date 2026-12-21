//! Negative tests for the joint trace opening. Each chip still satisfies
//! its own constraints after the attack, including all output checks.
use super::*;
use binius_circuits::blake3::{CHUNK_END, CHUNK_START, ROOT, ref_compress};

fn compression(message_word: u32) -> Vec<Word> {
    compression_block(
        crate::path_step::INITIAL,
        message_word,
        64,
        CHUNK_START | CHUNK_END | ROOT,
    )
}

fn compression_block(initial: [u32; 8], message_word: u32, bytes: u32, flag: u32) -> Vec<Word> {
    let message = [message_word; 16];
    let output = ref_compress(&initial, &message, 0, bytes, flag);
    initial
        .into_iter()
        .chain(message)
        .chain([0, bytes, flag])
        .chain(output)
        .map(|value| Word(u64::from(value)))
        .collect()
}

fn product(coefficient: u64) -> Vec<Word> {
    // (1 + coefficient * t^3) * (2 + t) in KoalaBear[t] / (t^4 - 3).
    [
        1,
        0,
        0,
        coefficient,
        2,
        1,
        0,
        0,
        (2 + 3 * coefficient) % KOALA_BEAR,
        1,
        0,
        (2 * coefficient) % KOALA_BEAR,
    ]
    .map(Word)
    .to_vec()
}

fn pair(first: Vec<Word>, second: Vec<Word>) -> Vec<Word> {
    assert_eq!(first.len(), second.len());
    first
        .into_iter()
        .zip(second)
        .flat_map(|(lo, hi)| [lo, hi])
        .collect()
}

#[test]
fn valid_operations_spliced_into_another_call_are_rejected() -> Result<()> {
    let words = [0x1234, 0x5678, 0xdef0, 0xabc1, 5, 6, 7, 8].map(Word);
    let inputs = [
        pair(compression(17), compression(53)),
        pair(product(7), product(13)),
    ];
    let ops = [Operation::hash(2)?, Operation::mul(2, (KOALA_BEAR, 4, 3))?];

    // Fix the call order in a small control circuit. Operation::new checks
    // every inout index, including the digest and both halves of every pair.
    let expected = [&words[..4], &inputs[0][..], &inputs[1][..]].concat();
    let builder = CircuitBuilder::new();
    let ports: Vec<_> = expected.iter().map(|_| builder.add_inout()).collect();
    for (&port, &value) in ports.iter().zip(&expected) {
        builder.assert_eq("fixed control port", port, builder.add_constant(value));
    }
    // Keep non-linear gates in the control chip even if equalities lower
    // exclusively to zero constraints.
    for offset in [0, 2] {
        builder.assert_eq(
            "digest intersection",
            builder.band(ports[offset], ports[offset + 1]),
            builder.add_constant(Word(words[offset].0 & words[offset + 1].0)),
        );
    }
    let control = Operation::new(builder, ports, 1)?;
    let systems = [
        control.circuit.constraint_system(),
        ops[0].circuit.constraint_system(),
        ops[1].circuit.constraint_system(),
    ];
    let verifier = Verifier::for_collection(systems, ops.each_ref().map(|op| op.group))?;
    let prover = Prover::new(&verifier);
    for splice in [None, Some(0usize), Some(1)] {
        let mut rows = inputs.clone();
        if let Some(index) = splice {
            // Swap complete calls, never just inputs or just outputs. This
            // also tests that the link argument checks order, not a multiset.
            for column in rows[index].chunks_exact_mut(2) {
                column.swap(0, 1);
            }
            assert_ne!(rows[index], inputs[index]);
        }
        let main = control
            .circuit
            .populate_batch(&GlobalAllocator, 0, |_, filler| {
                for (&port, &value) in control.ports.iter().zip(&expected) {
                    filler[port] = value;
                }
            })?;
        let tables = vec![main, ops[0].populate(&rows[0])?, ops[1].populate(&rows[1])?];
        for (cs, table) in systems.iter().zip(&tables) {
            for instance in 0..table.n_instances() {
                cs.verify(&table.instance_value_vec(instance, &cs.constants))?;
            }
        }
        // Generate a fresh proof for each permutation. Rejecting a mutated
        // proof byte would only test transcript integrity.
        let proof = prover.prove_collection(&verifier, &words, &mut tables.into_iter().map(Ok))?;
        let accepted = verifier.verify_collection(&words, proof);
        match splice {
            None => accepted?,
            Some(index) => assert!(accepted.is_err(), "accepted splice of group {index}"),
        }
    }
    Ok(())
}

#[test]
fn sum_rows_require_canonical_words_and_modular_results() -> Result<()> {
    for p in [F65521, KOALA_BEAR] {
        let op = Operation::sums(2, p)?;
        let cs = op.circuit.constraint_system();
        // Addition and subtraction both use (z,y,x) with z+y=x mod p.
        let valid = [p - 1, 3, 2, p - 1, 1, 2].map(Word);
        let check = |rows: &[Word]| -> Result<()> {
            let table = op.populate(rows)?;
            for j in 0..table.n_instances() {
                cs.verify(&table.instance_value_vec(j, &cs.constants))?;
            }
            Ok(())
        };
        check(&valid)?;
        for i in 0..valid.len() {
            let mut changed = valid;
            changed[i].0 += p;
            assert!(
                check(&changed).is_err(),
                "accepted noncanonical sum word {i}"
            );
            let mut changed = valid;
            changed[i].0 ^= 1;
            assert!(check(&changed).is_err(), "accepted altered sum word {i}");
        }
    }
    Ok(())
}

#[test]
fn sparse_joint_opening_rejects_swapped_hashes_products_and_valid_sum_splices() -> Result<()> {
    check_joint_splices(SpliceCase::Sparse)
}

#[test]
fn outer_matrix_routing_rejects_broken_hash_chains_and_arithmetic_splices() -> Result<()> {
    check_joint_splices(SpliceCase::Matrix)
}

#[test]
fn new_dot_table_cannot_be_replaced_with_another_valid_projection() -> Result<()> {
    check_joint_splices(SpliceCase::Dots)
}

#[test]
fn projected_wiring_binds_mask_bits_even_when_hash_payloads_agree() -> Result<()> {
    check_joint_splices(SpliceCase::Projected)
}

#[cfg(feature = "outer-paired-operations")]
#[test]
fn v6_projected_wiring_binds_second_hash_lane_and_quotient_products() -> Result<()> {
    check_joint_splices(SpliceCase::Paired)
}

#[test]
fn folded_template_rejects_out_of_range_inputs_and_equivalent_noncanonical_outputs() -> Result<()> {
    for params @ (p, d, _) in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
        for terms in [1, dispatch::DOT_TERMS] {
            let op = Operation::folded(2, params, terms)?;
            let cs = op.circuit.constraint_system();
            let check = |rows: &[Word]| -> Result<()> {
                let table = op.populate(rows)?;
                for j in 0..table.n_instances() {
                    cs.verify(&table.instance_value_vec(j, &cs.constants))?;
                }
                Ok(())
            };
            let mut rows = vec![Word(0); 2 * op.group.columns];
            check(&rows)?;
            for i in [
                0,
                2 * d + 1,
                2 * (2 * terms * d - 1),
                4 * terms * d,
                rows.len() - 1,
            ] {
                rows[i] = Word(p);
                assert!(check(&rows).is_err(), "noncanonical limb {i}");
                rows[i] = Word(0);
            }
        }
    }
    Ok(())
}

enum SpliceCase {
    Sparse,
    Matrix,
    Dots,
    Projected,
    #[cfg(feature = "outer-paired-operations")]
    Paired,
}

fn check_joint_splices(case: SpliceCase) -> Result<()> {
    let matrix = !matches!(case, SpliceCase::Sparse);
    let with_dots = matches!(case, SpliceCase::Dots);
    #[cfg(feature = "outer-paired-operations")]
    let paired = matches!(case, SpliceCase::Paired);
    #[cfg(not(feature = "outer-paired-operations"))]
    let paired = false;
    let projected = paired || matches!(case, SpliceCase::Projected);
    let words = [1, 2, 3, 4, 5, 6, 7, 8].map(Word);
    // Call 1 feeds calls 2 and 3, the latter a padding copy. The chain
    // crosses batches in the single-lane case and crosses the low/high
    // 32-bit lanes of one physical batch in v6.
    let first = compression_block(crate::path_step::INITIAL, 9, 64, CHUNK_START);
    let chaining = std::array::from_fn(|i| first[27 + i].0 as u32);
    let second = compression_block(chaining, 33, 64, CHUNK_END | ROOT);
    let calls = [compression(1), first, second.clone(), second];
    let hashes: Vec<_> = (0..calls[0].len())
        .flat_map(|column| calls.iter().map(move |p| p[column]))
        .collect();
    // In v6 the last product has two nonzero quotients. Swapping entire
    // tables moves the correct quotient witnesses with the wrong calls.
    let last = product(if paired { KOALA_BEAR.div_ceil(2) } else { 13 });
    let products = [product(7), product(11), last.clone(), last];
    let rows: Vec<_> = (0..products[0].len())
        .flat_map(|column| products.iter().map(move |p| p[column]))
        .collect();
    let ops = if paired {
        [
            Operation::hash_paired(2)?,
            Operation::folded_mode(3, (KOALA_BEAR, 4, 3), 1, true)?,
        ]
    } else {
        [
            Operation::hash_mode(3, projected)?,
            Operation::mul(3, (KOALA_BEAR, 4, 3))?,
        ]
    };
    let sums = Operation::sums_mode(3, KOALA_BEAR, paired)?;
    // Third row is a subtraction 9 - 5 = 4, stored as 4 + 5 = 9.
    let additions = [1, 2, 4, 4, 3, 4, 5, 5, 4, 6, 9, 9].map(Word);
    let dot_op = with_dots
        .then(|| Operation::folded(3, (KOALA_BEAR, 4, 3), dispatch::DOT_TERMS))
        .transpose()?;
    let mut dot_rows = vec![];
    if let Some(op) = &dot_op {
        // Each pair has the same nonzero first coordinate in all sixteen terms.
        for _ in 0..dispatch::DOT_TERMS {
            dot_rows.extend_from_slice(&[1, 2, 3, 3].map(Word));
            dot_rows.extend_from_slice(&[Word(0); 12]);
            dot_rows.extend_from_slice(&[1, 1, 1, 1].map(Word));
            dot_rows.extend_from_slice(&[Word(0); 12]);
        }
        dot_rows.extend_from_slice(&[16, 32, 48, 48].map(Word));
        dot_rows.extend_from_slice(&[Word(0); 12]);
        assert_eq!(dot_rows.len(), 4 * op.group.columns);
    }
    // Fixed masks are for this malicious-prover test only. Every auxiliary
    // pair occupies its own control port even for coincident payloads.
    let auxiliary: Vec<Word> = (0..if projected { dispatch::AUX_PAIRS } else { 0 })
        .flat_map(|i| [Word(0), Word(((i & 1) as u64) << 63)])
        .collect();
    let fixed = [
        &words[..4],
        &auxiliary,
        &hashes,
        &rows,
        &additions,
        &dot_rows,
    ]
    .concat();
    let builder = CircuitBuilder::new();
    let ports: Vec<_> = fixed
        .iter()
        .map(|&v| {
            let port = builder.add_inout();
            builder.assert_eq("fixed port", port, builder.add_constant(v));
            port
        })
        .collect();
    for i in [0, 2] {
        builder.assert_eq(
            "fixed and",
            builder.band(ports[i], ports[i + 1]),
            builder.add_constant(Word(words[i].0 & words[i + 1].0)),
        );
    }
    let control = Operation::new(builder, ports, 1)?;
    let cs = control.circuit.constraint_system();
    let mut systems = vec![
        cs,
        ops[0].circuit.constraint_system(),
        ops[1].circuit.constraint_system(),
        sums.circuit.constraint_system(),
    ];
    let mut batches = Batches::limited(ops.each_ref().map(|op| op.group), 1)?.with_hash_log(1)?;
    batches.sums = Some(sums.group);
    batches.packed_sums = paired && cfg!(feature = "outer-packed-sums");
    batches = batches.with_sum_log(1)?;
    if let Some(op) = &dot_op {
        systems.push(op.circuit.constraint_system());
        batches = batches.with_dots(op.group, 1)?;
    }
    batches.projected = projected;
    let paired_start = 4 + auxiliary.len();
    let (gather, shards) = control_shards::partition_sparse(
        cs,
        (0..fixed.len()).map(|i| {
            if i < paired_start {
                return ValueIndex::inout(i as u32);
            }
            let col = (i - paired_start) / 4;
            let lane = ((i - paired_start) % 4).min(2);
            let source = match (col, lane) {
                (0..=7, 2) => (27 + col) * 4 + 1,
                // All sixteen words of each test block use the same source.
                (8..=23, _) => 8 * 4 + lane,
                _ => col * 4 + lane,
            };
            assert_eq!(fixed[i], fixed[paired_start + source]);
            ValueIndex::inout((paired_start + source) as u32)
        }),
        matrix,
    )?;
    assert_eq!(gather.logical_prefix(), fixed.len());
    if matrix {
        assert!(gather.prefix < gather.logical_prefix());
    }
    let verifier = Verifier::with_gather(&systems, batches, &shards, &gather)?;
    let prover = Prover::new(&verifier);
    let attacks: &[&str] = if batches.packed_sums {
        &[
            "none",
            "replace mask",
            "break chain",
            "swap product",
            "replace sum",
            "replace sum mask",
        ]
    } else if paired {
        &["none", "replace mask", "break chain", "swap product"]
    } else if projected {
        &["none", "replace mask", "break chain"]
    } else if with_dots {
        &["none", "replace dot"]
    } else {
        &[
            "none",
            "swap hash",
            "replace hash",
            "break chain",
            "swap product",
            "replace sum",
        ]
    };
    for &attack in attacks {
        let main = control
            .circuit
            .populate_batch(&GlobalAllocator, 0, |_, filler| {
                for (&wire, &v) in control.ports.iter().zip(&fixed) {
                    filler[wire] = v;
                }
            })?;
        let values = main.instance_value_vec(0, &cs.constants);
        cs.verify(&values)?;
        let mut tables: Vec<_> = shards
            .iter()
            .map(|s| {
                shard_table(s, |i| {
                    gather.offsets.get(i).map_or(Word(0), |&offset| {
                        values.combined_witness()[offset as usize]
                    })
                })
            })
            .collect();
        let mut messages = hashes.clone();
        if attack == "replace mask" {
            // Flip bit 127 of an operation port, leaving the control
            // source unchanged. The local hash circuit must still accept.
            messages[if paired { 3 } else { 1 }].0 ^= 1 << 63;
        }
        if matches!(attack, "replace hash" | "break chain") {
            // Both the private message and its digest are valid for a
            // different row. Only the joint link can catch the change.
            let mut state = chaining;
            let mut word = 43;
            if attack == "break chain" {
                state[0] ^= 1;
                word = 33;
            }
            let changed = compression_block(state, word, 64, CHUNK_END | ROOT);
            for (column, value) in messages.chunks_exact_mut(4).zip(changed) {
                column[2..].fill(value);
            }
        }
        for slot in 1..=batches.hashes() + batches.products() {
            let (which, start, n) = batches.range(slot);
            let src = if which == 0 { &messages } else { &rows };
            let table = ops[which].populate_range(start, n, |i| src[i])?;
            let system = systems[1 + which];
            for j in 0..table.n_instances() {
                system.verify(&table.instance_value_vec(j, &system.constants))?;
            }
            tables.push(table);
        }
        if attack == "swap hash" {
            tables.swap(shards.len(), shards.len() + 1);
        }
        if attack == "swap product" {
            let first = shards.len() + batches.hashes();
            tables.swap(first, first + 1);
        }
        let mut last = additions;
        if attack == "replace sum mask" {
            // The sum relation ignores this bit. The projection must bind it.
            last[11].0 ^= 1 << 63;
        }
        if attack == "replace sum" {
            // Another locally valid subtraction 9 - 6 = 3.
            last[2..4].fill(Word(3));
            last[6..8].fill(Word(6));
        }
        for slot in
            batches.hashes() + batches.products() + 1..=batches.tables() - batches.dot_batches()
        {
            let (which, start, n) = batches.range(slot);
            assert_eq!(which, 2);
            let table = sums.populate_range(start, n, |i| last[i])?;
            for j in 0..table.n_instances() {
                systems[3].verify(&table.instance_value_vec(j, &systems[3].constants))?;
            }
            tables.push(table);
        }
        if let Some(op) = &dot_op {
            let mut src = dot_rows.clone();
            if attack == "replace dot" {
                // Change the input *and* the correct output of the last paired
                // row. Every local equation still holds, but the wiring must fail.
                src[2..4].fill(Word(4));
                let start = 4 * (op.group.columns - 4);
                src[start + 2..start + 4].fill(Word(49));
            }
            for slot in batches.tables() - batches.dot_batches() + 1..=batches.tables() {
                let (which, start, n) = batches.range(slot);
                assert_eq!(which, 3);
                let table = op.populate_range(start, n, |i| src[i])?;
                for j in 0..table.n_instances() {
                    systems[4].verify(&table.instance_value_vec(j, &systems[4].constants))?;
                }
                tables.push(table);
            }
        }
        let projection = projected.then(|| PackedProjection {
            ports: Arc::new(
                gather.offsets[..gather.prefix]
                    .iter()
                    .map(|&offset| values.combined_witness()[offset as usize])
                    .collect(),
            ),
            ids: Arc::new(gather.pair_ids.clone().unwrap()),
        });
        let proof = prover.prove_bound(
            &verifier,
            crate::binding::Statement::Collection(&words),
            &mut tables.into_iter().map(Ok),
            projection,
        )?;
        let result = verifier.verify_collection(&words, proof);
        if attack != "none" {
            assert!(result.is_err(), "accepted {attack}");
        } else {
            result?;
        }
    }
    Ok(())
}

#[test]
fn a_valid_but_different_private_pair_cannot_cross_shards() -> Result<()> {
    // Duplicate a tiny control relation to exercise the same cross-shard
    // link used for pairs referenced by separate subsets of constraints.
    let words = [1, 2, 3, 4, 5, 6, 7, 8].map(Word);
    let inputs = [
        pair(compression(0), compression(1)),
        pair(product(7), product(13)),
    ];
    let prefix = [&words[..4], &inputs[0][..], &inputs[1][..]].concat();
    let ops = [Operation::hash(2)?, Operation::mul(2, (KOALA_BEAR, 4, 3))?];
    let builder = CircuitBuilder::new();
    let wires: Vec<_> = prefix.iter().map(|_| builder.add_inout()).collect();
    let private = [builder.add_witness(), builder.add_witness()];
    for &value in wires.iter().chain(&private) {
        builder.assert_zero("fits 32 bits", builder.shr(value, 32));
    }
    for &value in &private {
        builder.assert_zero(
            "allowed to be 0 or 1",
            builder.band(value, builder.add_constant_64(!1)),
        );
    }
    let circuit = builder.build();
    let cs = circuit.constraint_system();
    assert!(cs.n_private >= 2);
    let shards: [Shard; 2] = std::array::from_fn(|_| {
        let part = cs.clone();
        // The local shards share an identical packed layout here. Keep
        // private words as such since no index remapping is needed.
        let pairs = (0..(part.n_inout + part.n_private).div_ceil(2)).collect();
        Shard { cs: part, pairs }
    });
    let verifier = Verifier::with_shards(
        [
            cs,
            ops[0].circuit.constraint_system(),
            ops[1].circuit.constraint_system(),
        ],
        ops.each_ref().map(|op| op.group),
        &shards,
    )?;
    let prover = Prover::new(&verifier);
    for altered in [false, true] {
        let mut tables = vec![];
        for index in 0..2 {
            let table = circuit.populate_batch(&GlobalAllocator, 0, |_, filler| {
                for (&port, &value) in wires.iter().zip(&prefix) {
                    filler[port] = value;
                }
                filler[private[0]] = Word(1);
                filler[private[1]] = Word(u64::from(altered && index == 1));
            })?;
            cs.verify(&table.instance_value_vec(0, &cs.constants))?;
            tables.push(table);
        }
        for (op, input) in ops.iter().zip(&inputs) {
            tables.push(op.populate(input)?);
        }
        let proof = prover.prove_collection(&verifier, &words, &mut tables.into_iter().map(Ok))?;
        assert_eq!(verifier.verify_collection(&words, proof).is_ok(), !altered);
    }
    Ok(())
}
