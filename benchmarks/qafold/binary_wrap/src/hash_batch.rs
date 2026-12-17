//! Two BLAKE3 compression lanes per Binius64 word for equal-length inputs.
use binius_circuits::blake3::{blake3_compress_2x, IV, CHUNK_START, CHUNK_END, ROOT};
use binius_frontend::{CircuitBuilder, Wire};
use crate::hashes::{Digest, PARENT_DOMAIN, word_bytes};

fn pack(builder: &CircuitBuilder, lo: Wire, hi: Wire) -> Wire {
    builder.bxor(lo, builder.shl(hi, 32))
}

fn pack_constant(builder: &CircuitBuilder, lo: u32, hi: u32) -> Wire {
    builder.add_constant_64(u64::from(lo) | (u64::from(hi) << 32))
}

fn unpack(builder: &CircuitBuilder, words: Digest) -> [Digest; 2] {
    let mask = builder.add_constant_64(u32::MAX.into());
    [
        words.map(|word| builder.band(word, mask)),
        words.map(|word| builder.shr(word, 32)),
    ]
}

fn compress_pair(
    builder: &CircuitBuilder, states: &[Digest; 2], blocks: &[[Wire; 16]; 2],
    counters: [u64; 2], len: u32, flags: u32,
) -> [Digest; 2] {
    let cv = std::array::from_fn(|i| pack(builder, states[0][i], states[1][i]));
    let block = std::array::from_fn(|i| pack(builder, blocks[0][i], blocks[1][i]));
    let digest = blake3_compress_2x(builder, cv, block,
        pack_constant(builder, counters[0] as u32, counters[1] as u32),
        pack_constant(builder, (counters[0] >> 32) as u32, (counters[1] >> 32) as u32),
        pack_constant(builder, len, len), pack_constant(builder, flags, flags));
    unpack(builder, digest)
}

fn blake3_pair(builder: &mut CircuitBuilder, left: &[Wire], right: &[Wire]) -> [Digest; 2] {
    assert_eq!(left.len(), right.len());
    if left.len() > 1024 {
        return [left, right].map(|message| {
            let mut h = crate::hashes::Blake3::new(builder);
            h.absorb(builder, message);
            h.finish(builder)
        });
    }
    let zero = builder.add_constant_64(0);
    let mut states = [IV.map(|x| builder.add_constant_64(x.into())); 2];
    for index in 0..left.len().max(1).div_ceil(64) {
        let start = 64 * index;
        let len = (left.len() - start).min(64);
        let blocks = [left, right].map(|message| {
            let mut bytes = [zero; 64];
            bytes[..len].copy_from_slice(&message[start..start+len]);
            crate::hashes::block_words(builder, &bytes)
        });
        let mut flags = if index == 0 { CHUNK_START } else { 0 };
        if start + len == left.len() { flags |= CHUNK_END | ROOT; }
        states = compress_pair(builder, &states, &blocks, [0; 2], len as u32, flags);
    }
    states
}

pub(crate) fn authenticate_two_leaves(
    builder: &mut CircuitBuilder,
    mut leaves: [Digest; 2],
    indices: [Wire; 2],
    siblings: [&[[Wire; 4]]; 2],
    roots: [&Digest; 2],
) {
    let depth = siblings[0].len();
    assert_eq!(depth, siblings[1].len());
    assert!(depth < 64);
    let upper = builder.add_constant_64(1 << depth);
    for index in indices {
        builder.assert_true("sampled row index in range", builder.icmp_ult(index, upper));
    }

    let domain_label = b"domain";
    let prefix: Vec<_> = (domain_label.len() as u64)
        .to_le_bytes()
        .iter()
        .chain(domain_label)
        .chain((PARENT_DOMAIN.len() as u64).to_le_bytes().iter())
        .chain(PARENT_DOMAIN)
        .map(|&byte| builder.add_constant_64(u64::from(byte)))
        .collect();
    let mask = builder.add_constant_64(u32::MAX.into());
    for layer in 0..depth {
        let input = std::array::from_fn::<_, 2, _>(|lane| {
            let sibling: Digest = std::array::from_fn(|word| {
                let packed = siblings[lane][layer][word / 2];
                if word % 2 == 0 {
                    builder.band(packed, mask)
                } else {
                    builder.shr(packed, 32)
                }
            });
            let is_right = builder.shl(indices[lane], 63 - layer as u32);
            let left: Digest = std::array::from_fn(|word| {
                builder.select(is_right, sibling[word], leaves[lane][word])
            });
            let right: Digest = std::array::from_fn(|word| {
                builder.select(is_right, leaves[lane][word], sibling[word])
            });
            let mut message = prefix.clone();
            message.extend(word_bytes(builder, &left, 4));
            message.extend(word_bytes(builder, &right, 4));
            message
        });
        leaves = blake3_pair(builder, &input[0], &input[1]);
    }
    for (leaf, root) in leaves.iter().zip(roots) {
        for (&candidate, &expected) in leaf.iter().zip(root) {
            builder.assert_eq("sampled row Merkle root", candidate, expected);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::{verify::verify_constraints, word::Word};
    use mikros_qafold::{ProtocolHash, Digest as _};

    fn digest_words(bytes: &[u8]) -> [Word; 8] {
        std::array::from_fn(|i| {
            let word = u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
            Word::from_u64(word.into())
        })
    }

    #[test]
    fn independent_digests_match_and_bind_both_lanes() {
        for length in [0, 1, 63, 64, 65, 129, 320] {
            let mut builder = CircuitBuilder::new();
            let data = [37, 91].map(|seed| {
                (0..length)
                    .map(|i| (seed * i + seed + i / 3) as u8)
                    .collect::<Vec<_>>()
            });
            let wires = data.each_ref().map(|message| {
                message
                    .iter()
                    .map(|_| builder.add_witness())
                    .collect::<Vec<_>>()
            });
            let mask = builder.add_constant_64(0xff);
            let bytes = wires.each_ref().map(|lane| {
                lane.iter()
                    .map(|&word| builder.band(word, mask))
                    .collect::<Vec<_>>()
            });
            let outputs = blake3_pair(&mut builder, &bytes[0], &bytes[1]);
            let expected: [Digest; 2] =
                std::array::from_fn(|_| std::array::from_fn(|_| builder.add_inout()));
            for (computed, expected) in outputs.into_iter().zip(expected) {
                for (computed, expected) in computed.into_iter().zip(expected) {
                    builder.assert_eq("correct BLAKE3 digest word", computed, expected);
                }
            }

            let circuit = builder.build();
            let digests = data
                .each_ref()
                .map(|message| digest_words(&ProtocolHash::digest(message)));
            let check = |digests: [[Word; 8]; 2]| -> anyhow::Result<()> {
                let mut witness = circuit.new_witness_filler();
                for (lane, message) in wires.iter().zip(&data) {
                    for (&wire, &byte) in lane.iter().zip(message) {
                        witness[wire] = Word::from_u64(byte.into());
                    }
                }
                for (lane, digest) in expected.iter().zip(digests) {
                    for (&wire, word) in lane.iter().zip(digest) {
                        witness[wire] = word;
                    }
                }
                circuit.populate_wire_witness(&mut witness)?;
                verify_constraints(circuit.constraint_system(), &witness.into_value_vec())
                    .map_err(anyhow::Error::msg)
            };
            check(digests).unwrap();
            for lane in 0..2 {
                let mut changed = digests;
                changed[lane][3] = Word::from_u64(changed[lane][3].0 ^ 1);
                assert!(
                    check(changed).is_err(),
                    "changed digest accepted in lane {lane}"
                );
            }
        }
    }

    #[test]
    fn packed_compression_matches_native_circuit_with_distinct_counters() {
        use binius_circuits::blake3::blake3_compress;

        let mut builder = CircuitBuilder::new();
        let states = [(); 2].map(|()| [(); 8].map(|()| builder.add_witness()));
        let blocks = [(); 2].map(|()| [(); 16].map(|()| builder.add_witness()));
        let mask = builder.add_constant_64(u32::MAX.into());
        let masked_states = states.map(|state| state.map(|word| builder.band(word, mask)));
        let masked_blocks = blocks.map(|block| block.map(|word| builder.band(word, mask)));
        let counters = [0x1234_5678_9012_3456, 0xa987_6543_2100_5123];
        for final_block in [false, true] {
            let paired = compress_pair(
                &mut builder,
                &masked_states,
                &masked_blocks,
                counters,
                64, if final_block { CHUNK_END | ROOT } else { 0 },
            );
            for (lane, counter) in counters.into_iter().enumerate() {
                let flags = if final_block { CHUNK_END | ROOT } else { 0 };
                let scalar = blake3_compress(
                    &builder, masked_states[lane], masked_blocks[lane],
                    builder.add_constant_64(counter), builder.add_constant_64(64),
                    builder.add_constant_64(flags.into()),
                );
                for (actual, expected) in paired[lane].into_iter().zip(scalar) {
                    builder.assert_eq(
                        "packed compression equals native compression",
                        actual,
                        expected,
                    );
                }
            }
        }
        let circuit = builder.build();
        let mut witness = circuit.new_witness_filler();
        for (i, wire) in states
            .into_iter()
            .flatten()
            .chain(blocks.into_iter().flatten())
            .enumerate()
        {
            witness[wire] = Word::from_u64((i as u32).wrapping_mul(0x396b_20eb).into());
        }
        circuit.populate_wire_witness(&mut witness).unwrap();
        verify_constraints(circuit.constraint_system(), &witness.into_value_vec()).unwrap();
    }

    #[test]
    fn paired_paths_bind_each_leaf_to_its_own_root_and_index() {
        const DEPTH: usize = 3;
        let mut builder = CircuitBuilder::new();
        let leaves = [(); 2].map(|()| [(); 8].map(|()| builder.add_witness()));
        let indices = [(); 2].map(|()| builder.add_witness());
        let paths = [(); 2].map(|()| [(); DEPTH].map(|()| [(); 4].map(|()| builder.add_witness())));
        let roots = [(); 2].map(|()| [(); 8].map(|()| builder.add_inout()));
        let mask = builder.add_constant_64(u32::MAX.into());
        let leaf_words = leaves.map(|leaf| leaf.map(|word| builder.band(word, mask)));
        authenticate_two_leaves(
            &mut builder,
            leaf_words,
            indices,
            [&paths[0], &paths[1]],
            [&roots[0], &roots[1]],
        );

        let circuit = builder.build();
        let expected_indices = [1, 6];
        let leaf_bytes =
            [0xce, 0x46].map(|seed| std::array::from_fn::<_, 32, _>(|i| (seed + 23 * i) as u8));
        let path_bytes = [0xdd, 0x9f].map(|seed| {
            std::array::from_fn::<_, DEPTH, _>(|layer| {
                std::array::from_fn::<_, 32, _>(|i| (seed + 23 * i + 73 * layer) as u8)
            })
        });
        let expected_roots = std::array::from_fn(|lane| {
            let mut digest = leaf_bytes[lane];
            for (layer, sibling) in path_bytes[lane].iter().enumerate() {
                let mut hash = ProtocolHash::new();
                hash.update(6u64.to_le_bytes());
                hash.update(b"domain");
                hash.update((PARENT_DOMAIN.len() as u64).to_le_bytes());
                hash.update(PARENT_DOMAIN);
                let children = if expected_indices[lane] >> layer & 1 == 0 {
                    [&digest, sibling]
                } else {
                    [sibling, &digest]
                };
                for child in children {
                    hash.update(child);
                }
                digest = hash.finalize().into();
            }
            digest_words(&digest)
        });
        let check =
            |selected_indices: [u64; 2], expected_roots: [[Word; 8]; 2]| -> anyhow::Result<()> {
                let mut witness = circuit.new_witness_filler();
                for lane in 0..2 {
                    witness[indices[lane]] = Word::from_u64(selected_indices[lane]);
                    for (wire, word) in leaves[lane]
                        .into_iter()
                        .zip(digest_words(&leaf_bytes[lane]))
                    {
                        witness[wire] = word;
                    }
                    for (wires, bytes) in paths[lane].iter().zip(path_bytes[lane]) {
                        for (&wire, chunk) in wires.iter().zip(bytes.chunks_exact(8)) {
                            witness[wire] =
                                Word::from_u64(u64::from_le_bytes(chunk.try_into().unwrap()));
                        }
                    }
                    for (wire, word) in roots[lane].into_iter().zip(expected_roots[lane]) {
                        witness[wire] = word;
                    }
                }
                circuit.populate_wire_witness(&mut witness)?;
                verify_constraints(circuit.constraint_system(), &witness.into_value_vec())
                    .map_err(anyhow::Error::msg)
            };
        check(expected_indices, expected_roots).unwrap();
        for lane in 0..2 {
            let mut changed = expected_indices;
            changed[lane] ^= 1;
            assert!(check(changed, expected_roots).is_err());
            changed[lane] = expected_indices[lane] + (1 << DEPTH);
            assert!(check(changed, expected_roots).is_err());
            let mut changed = expected_roots;
            changed[lane][3] = Word::from_u64(changed[lane][3].0 ^ 1);
            assert!(check(expected_indices, changed).is_err());
        }
    }

    #[test]
    fn packed_pair_reduces_word_constraints() {
        use crate::hashes::Blake3;

        fn circuit_size(length: usize, packed: bool) -> [usize; 5] {
            let mut builder = CircuitBuilder::new();
            let mask = builder.add_constant_64(0xff);
            let input = [(); 2].map(|()| {
                (0..length)
                    .map(|_| builder.band(builder.add_witness(), mask))
                    .collect::<Vec<_>>()
            });
            let digests = if packed {
                blake3_pair(&mut builder, &input[0], &input[1])
            } else {
                input.each_ref().map(|message| {
                    let mut hash = Blake3::new(&builder);
                    hash.absorb(&mut builder, message);
                    hash.finish(&mut builder)
                })
            };
            for digest in digests {
                for word in digest {
                    builder.assert_eq("constrain both outputs", word, builder.add_inout());
                }
            }
            let circuit = builder.build();
            let system = circuit.constraint_system();
            let layout = &system.value_vec_layout;
            let and = system.n_and_constraints();
            [
                and,
                and + system.n_imul_constraints() + system.n_bmul_constraints(),
                layout.n_const + layout.n_inout + layout.n_witness + layout.n_internal,
                layout.n_witness + layout.n_internal,
                system.value_vec_len(),
            ]
        }
        for length in [64, 320] {
            let independent = circuit_size(length, false);
            let packed = circuit_size(length, true);
            eprintln!(
                "two {length}-byte BLAKE3 digests: {independent:?} -> {packed:?} \
                 [AND constraints, total word constraints, declared words, hidden unpadded words, value-vector length]"
            );
            assert!(packed[0] < independent[0]);
            assert!(packed[3] < independent[3]);
        }
    }

    #[test]
    fn zk_backend_verifies_paired_hash_and_rejects_either_changed_digest() {
        let mut builder = CircuitBuilder::new();
        let mask = builder.add_constant_64(0xff);
        let secret: [Wire; 2] = std::array::from_fn(|_| builder.add_witness());
        let [left, right] = secret.map(|wire| builder.band(wire, mask));
        let digests = blake3_pair(&mut builder, &[left], &[right]);
        let expected: [Digest; 2] = std::array::from_fn(|_| [(); 8].map(|()| builder.add_inout()));
        for (computed, expected) in digests
            .into_iter()
            .flatten()
            .zip(expected.into_iter().flatten())
        {
            builder.assert_eq("constrain both digests", computed, expected);
        }
        let circuit = builder.build();
        let mut witness = circuit.new_witness_filler();
        let mut expected_words = [[Word::from_u64(0); 8]; 2];
        for (lane, byte) in [142, 181].into_iter().enumerate() {
            witness[secret[lane]] = Word::from_u64(byte.into());
            expected_words[lane] = digest_words(&ProtocolHash::digest([byte]));
            for (wire, word) in expected[lane].into_iter().zip(expected_words[lane]) {
                witness[wire] = word;
            }
        }
        circuit.populate_wire_witness(&mut witness).unwrap();
        let values = witness.into_value_vec();
        let public = values.public().to_vec();
        let run = crate::backend::prove_and_verify(&circuit, values, 2).unwrap();
        crate::backend::verify(&circuit, &public, &run.proof, 2).unwrap();
        for digest in expected_words {
            let mut changed = public.clone();
            let matches: Vec<_> = public
                .iter()
                .enumerate()
                .filter(|(_, word)| **word == digest[0])
                .collect();
            let [(index, word)] = matches.as_slice() else {
                panic!("expected one public digest word")
            };
            changed[*index] = Word::from_u64(word.0 ^ 1);
            assert!(crate::backend::verify(&circuit, &changed, &run.proof, 2).is_err());
        }
    }
}
