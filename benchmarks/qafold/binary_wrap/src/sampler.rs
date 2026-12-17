//! Transcript-derived QAFold row selection in a binary word circuit.

use binius_core::Word;
use binius_frontend::{CircuitBuilder, Hint, Wire};

use crate::hashes::{Blake3, Digest, word_bytes};

/// Replay the native truncated Fisher–Yates shuffle.
///
/// For each draw the circuit tries the next two consecutive counter values,
/// choosing the first accepted candidate. If both candidates are rejected,
/// the circuit rejects. A successful circuit therefore produces exactly the
/// native sequence, with a fixed upper bound on the number of hash gates.
pub fn sample_without_replacement(
    builder: &mut CircuitBuilder,
    seed: &Digest,
    count: usize,
    population: usize,
) -> Vec<Wire> {
    assert!(count > 0 && count <= population);
    if count == population {
        return (0..population)
            .map(|row| builder.add_constant_64(row as u64))
            .collect();
    }

    let mut prefix = Blake3::new(builder);
    prefix.append_const(builder, b"qafold-short-index/v1");
    let seed_bytes = word_bytes(builder, seed, 4);
    prefix.absorb(builder, &seed_bytes);

    let mut counter = builder.add_constant_64(0);
    let one = builder.add_constant_64(1);
    let mut swaps = Vec::with_capacity(count);
    let mut output = Vec::with_capacity(count);
    for offset in 0..count {
        let upper = population - offset;
        let (candidate, next_counter) = sample_below(builder, &prefix, counter, upper);
        counter = next_counter;
        // Trace this slot back through the prior swaps. At each reversal
        // the removed tail is strictly above the current slot, so the only
        // possible remapping is from the earlier selected slot to its tail.
        let mut row = candidate;
        for &(slot, tail) in swaps.iter().rev() {
            let equal = builder.icmp_ult(builder.bxor(row, slot), one);
            row = builder.select(equal, tail, row);
        }
        output.push(row);
        swaps.push((candidate, builder.add_constant_64((upper - 1) as u64)));
    }
    output
}

fn sample_below(
    builder: &mut CircuitBuilder,
    prefix: &Blake3,
    counter: Wire,
    upper: usize,
) -> (Wire, Wire) {
    let zero = builder.add_constant_64(0);
    let one = builder.add_constant_64(1);
    let first = candidate(builder, prefix, counter);
    let (next, carry) = builder.iadd_cin_cout(counter, one, zero);
    builder.assert_false("row-selection counter does not overflow", carry);
    if upper.is_power_of_two() {
        let mask = builder.add_constant_64((upper - 1) as u64);
        return (builder.band(first, mask), next);
    }

    // Here 2^64 is not divisible by upper and the limit fits in a word.
    let range = 1u128 << 64;
    let limit = builder.add_constant_64((range - range % upper as u128) as u64);
    let first_ok = builder.icmp_ult(first, limit);
    let second = candidate(builder, prefix, next);
    let used = builder.select(first_ok, first, second);
    builder.assert_true(
        "accepted row-selection candidate",
        builder.icmp_ult(used, limit),
    );
    let increment = builder.select(first_ok, zero, one);
    let (counter, carry) = builder.iadd_cin_cout(next, increment, zero);
    builder.assert_false("row-selection counter does not overflow", carry);
    (bounded_remainder(builder, used, upper), counter)
}

fn candidate(builder: &mut CircuitBuilder, prefix: &Blake3, counter: Wire) -> Wire {
    let mut hash = prefix.clone();
    let bytes = word_bytes(builder, &[counter], 8);
    hash.absorb(builder, &bytes);
    let digest = hash.finish(builder);
    builder.bxor(digest[0], builder.shl(digest[1], 32))
}

fn bounded_remainder(builder: &CircuitBuilder, word: Wire, upper: usize) -> Wire {
    let modulus = builder.add_constant_64(upper as u64);
    let divmod = builder.call_hint(DivMod, &[], &[word, modulus]);
    let (high, low) = builder.imul(divmod[0], modulus);
    builder.assert_zero("row-selection quotient product fits a word", high);
    let zero = builder.add_constant_64(0);
    let (sum, carry) = builder.iadd_cin_cout(low, divmod[1], zero);
    builder.assert_false(
        "row-selection quotient and remainder do not overflow",
        carry,
    );
    builder.assert_eq("row-selection Euclidean decomposition", sum, word);
    builder.assert_true(
        "row-selection remainder is canonical",
        builder.icmp_ult(divmod[1], modulus),
    );
    divmod[1]
}

struct DivMod;

impl Hint for DivMod {
    const NAME: &'static str = "parcomm-qafold/row-selection-divmod/v1";

    fn shape(&self, _: &[usize]) -> (usize, usize) {
        (2, 2)
    }

    fn execute(&self, _: &[usize], inputs: &[Word], outputs: &mut [Word]) {
        let value = inputs[0].as_u64();
        let upper = inputs[1].as_u64();
        outputs[0] = Word::from_u64(value / upper);
        outputs[1] = Word::from_u64(value % upper);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::verify::verify_constraints;
    use mikros_qafold::{ProtocolHash, Digest as _};
    use std::collections::BTreeMap;

    fn reference(seed: &[u8; 32], population: usize, count: usize) -> (Vec<u64>, usize) {
        let mut counter = 0u64;
        let mut max_attempts = 0;
        let mut swaps = BTreeMap::new();
        let mut rows = Vec::new();
        for offset in 0..count {
            let upper = (population - offset) as u128;
            let range = 1u128 << 64;
            let limit = range - range % upper;
            let start = counter;
            let slot = loop {
                let mut hash = ProtocolHash::new();
                hash.update(b"qafold-short-index/v1");
                hash.update(seed);
                hash.update(counter.to_le_bytes());
                counter += 1;
                let digest = hash.finalize();
                let candidate = u64::from_le_bytes(digest[..8].try_into().unwrap()) as u128;
                if candidate < limit {
                    break (candidate % upper) as u64;
                }
            };
            max_attempts = max_attempts.max((counter - start) as usize);
            let tail = upper as u64 - 1;
            rows.push(*swaps.get(&slot).unwrap_or(&slot));
            let replacement = *swaps.get(&tail).unwrap_or(&tail);
            swaps.insert(slot, replacement);
        }
        (rows, max_attempts)
    }

    fn check(
        population: usize,
        count: usize,
        seed: &[u8; 32],
        rows: &[u64],
        accepted: bool,
    ) -> (usize, usize) {
        let mut builder = CircuitBuilder::new();
        let seed_limbs: Digest = std::array::from_fn(|_| builder.add_witness());
        let indices = sample_without_replacement(&mut builder, &seed_limbs, count, population);
        let claimed: Vec<_> = indices.iter().map(|_| builder.add_inout()).collect();
        for (&row, &expected) in indices.iter().zip(&claimed) {
            builder.assert_eq("row selection agrees with native", row, expected);
        }
        let circuit = builder.build();
        let mut witness = circuit.new_witness_filler();
        for (&wire, limb) in seed_limbs.iter().zip(seed.chunks_exact(4)) {
            witness[wire] = Word::from_u64(u32::from_le_bytes(limb.try_into().unwrap()).into());
        }
        for (&wire, &row) in claimed.iter().zip(rows) {
            witness[wire] = Word::from_u64(row);
        }
        let populated = circuit.populate_wire_witness(&mut witness);
        if accepted {
            populated.unwrap();
            verify_constraints(circuit.constraint_system(), witness.value_vec()).unwrap();
            witness[claimed[0]] = Word::from_u64(rows[0] ^ 1);
            assert!(circuit.populate_wire_witness(&mut witness).is_err());
        } else {
            assert!(populated.is_err());
        }
        let system = circuit.constraint_system();
        (system.n_and_constraints(), system.n_imul_constraints())
    }

    #[test]
    fn reverse_swaps_match_native_for_sampled_and_all_rows() {
        let seed = [0x6a; 32];
        let (rows, attempts) = reference(&seed, 32, 25);
        assert_eq!(attempts, 1);
        check(32, 25, &seed, &rows, true);
        check(4, 4, &seed, &[0, 1, 2, 3], true);
    }

    #[test]
    #[ignore = "model-width circuit sizing"]
    fn row_selection_at_70b16_top_shape() {
        let seed = [0x73; 32];
        let (rows, attempts) = reference(&seed, 1 << 29, 513);
        assert_eq!(attempts, 1);
        let (and_words, multiply_words) = check(1 << 29, 513, &seed, &rows, true);
        println!(
            "513-of-2^29 row selection: {and_words} word ANDs, {multiply_words} integer multiplies"
        );
    }

    #[test]
    fn rejection_branch_matches_native_and_rejects_exhaustion() {
        // A large artificial population exercises the rare rejection branch
        // without changing the hash, the range, or the reference transcript.
        let population = (1usize << 63) + 17;
        let seeds = (0..=255).map(|byte| [byte; 32]);
        let mut cases = [None, None];
        for seed in seeds {
            let (rows, attempts) = reference(&seed, population, 3);
            match attempts {
                2 if cases[0].is_none() => cases[0] = Some((seed, rows)),
                3.. if cases[1].is_none() => cases[1] = Some((seed, rows)),
                _ => (),
            }
            if cases.iter().all(Option::is_some) {
                break;
            }
        }
        for (case, accepted) in cases.into_iter().zip([true, false]) {
            let (seed, rows) = case.unwrap();
            check(population, 3, &seed, &rows, accepted);
        }
    }
}
