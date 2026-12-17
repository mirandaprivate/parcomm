//! One-block BLAKE3-256 with 64 independent bit-sliced instances.
//!
//! Each circuit wire holds one bit position from 64 different messages. The
//! gadget uses XOR and AND on these bit planes, and rotations permute planes.

use binius_core::Word;
use binius_frontend::{CircuitBuilder, Wire};

type Word32 = [Wire; 32];

pub(crate) use binius_circuits::blake3::{IV, MSG_SCHEDULE as SIGMA};
const MIX: [[usize; 4]; 8] = [
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    [0, 5, 10, 15],
    [1, 6, 11, 12],
    [2, 7, 8, 13],
    [3, 4, 9, 14],
];

fn constant_word(builder: &CircuitBuilder, value: u32) -> Word32 {
    let zero = builder.add_constant(Word::ZERO);
    let one = builder.add_constant(Word::ALL_ONE);
    std::array::from_fn(|bit| if value >> bit & 1 == 0 { zero } else { one })
}

fn wrapping_add(builder: &CircuitBuilder, lhs: Word32, rhs: Word32) -> Word32 {
    let mut carry = builder.add_constant(Word::ZERO);
    std::array::from_fn(|bit| {
        let lhs_xor_carry = builder.bxor(lhs[bit], carry);
        let sum = builder.bxor(lhs_xor_carry, rhs[bit]);
        if bit < 31 {
            // A carry is the majority of the two input bits and the old
            // carry. Over F2, xy + xc + yc = (x+c)(y+c) + c.
            let rhs_xor_carry = builder.bxor(rhs[bit], carry);
            let both = builder.band(lhs_xor_carry, rhs_xor_carry);
            carry = builder.bxor(both, carry);
        }
        sum
    })
}

fn xor_rotate_right(builder: &CircuitBuilder, lhs: Word32, rhs: Word32, shift: usize) -> Word32 {
    std::array::from_fn(|bit| {
        let source = (bit + shift) % 32;
        builder.bxor(lhs[source], rhs[source])
    })
}

fn mix(
    builder: &CircuitBuilder,
    [va, vb, vc, vd]: [Word32; 4],
    [message0, message1]: [Word32; 2],
) -> [Word32; 4] {
    let va = wrapping_add(builder, wrapping_add(builder, va, vb), message0);
    let vd = xor_rotate_right(builder, vd, va, 16);
    let vc = wrapping_add(builder, vc, vd);
    let vb = xor_rotate_right(builder, vb, vc, 12);
    let va = wrapping_add(builder, wrapping_add(builder, va, vb), message1);
    let vd = xor_rotate_right(builder, vd, va, 8);
    let vc = wrapping_add(builder, vc, vd);
    let vb = xor_rotate_right(builder, vb, vc, 7);
    [va, vb, vc, vd]
}

/// Compute unkeyed BLAKE3-256 for 64 messages of exactly 64 bytes each.
/// The first index orders little-endian 32-bit words and the second orders
/// their least-significant-bit-first planes. Bit `lane` in every wire belongs
/// to message `lane`. The returned digest uses the same layout.
pub fn digest_block(builder: &CircuitBuilder, block: &[[Wire; 32]; 16]) -> [[Wire; 32]; 8] {
    let state = IV.map(|word| constant_word(builder, word));
    let final_block_iv = [IV[0], IV[1], IV[2], IV[3], 0, 0, 64, 1 | 2 | 8];
    let mut v: [Word32; 16] = std::array::from_fn(|word| {
        if word < 8 {
            state[word]
        } else {
            constant_word(builder, final_block_iv[word - 8])
        }
    });

    for schedule in SIGMA {
        for (positions, message_words) in MIX.into_iter().zip(schedule.chunks_exact(2)) {
            let mixed = mix(
                builder,
                positions.map(|word| v[word]),
                [block[message_words[0]], block[message_words[1]]],
            );
            for (word, value) in positions.into_iter().zip(mixed) {
                v[word] = value;
            }
        }
    }
    std::array::from_fn(|word| {
        std::array::from_fn(|bit| {
            builder.bxor(v[word][bit], v[word + 8][bit])
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mikros_qafold::{ProtocolHash, Digest};

    fn transpose<const BYTES: usize>(
        messages: &[[u8; BYTES]; 64],
        word: usize,
        bit: usize,
    ) -> Word {
        let byte = 4 * word + bit / 8;
        Word(
            messages
                .iter()
                .enumerate()
                .fold(0u64, |plane, (lane, bytes)| {
                    plane | (u64::from((bytes[byte] >> (bit % 8)) & 1) << lane)
                }),
        )
    }

    #[test]
    fn independent_lanes_match_blake3_and_bind_every_digest() {
        let builder = CircuitBuilder::new();
        let inputs = [(); 16].map(|()| [(); 32].map(|()| builder.add_witness()));
        let output = [(); 8].map(|()| [(); 32].map(|()| builder.add_inout()));
        let computed = digest_block(&builder, &inputs);
        for (&computed, &expected) in computed.iter().flatten().zip(output.iter().flatten()) {
            builder.assert_eq("BLAKE3 digest bit plane", computed, expected);
        }

        let circuit = builder.build();
        let system = circuit.constraint_system();
        assert_eq!(system.n_imul_constraints(), 0);
        assert_eq!(system.n_bmul_constraints(), 0);
        eprintln!(
            "64-way BLAKE3 circuit: {} AND, {} linear constraints",
            system.n_and_constraints(),
            system.n_zero_constraints()
        );

        let messages: [[u8; 64]; 64] = std::array::from_fn(|lane| match lane {
            0 => [0; 64],
            1 => [0xff; 64],
            _ => std::array::from_fn(|byte| (lane * 13 + byte * (lane + 1) + byte / 7) as u8),
        });
        let digests = messages.map(|bytes| <[u8; 32]>::from(ProtocolHash::digest(bytes)));
        let mut witness = circuit.new_witness_filler();
        for (word, bits) in inputs.iter().enumerate() {
            for (bit, &wire) in bits.iter().enumerate() {
                witness[wire] = transpose(&messages, word, bit);
            }
        }
        for (word, bits) in output.iter().enumerate() {
            for (bit, &wire) in bits.iter().enumerate() {
                witness[wire] = transpose(&digests, word, bit);
            }
        }
        circuit.populate_wire_witness(&mut witness).unwrap();
        system.verify(witness.value_vec()).unwrap();

        // Word-level equality must reject flipping a single digest bit in
        // any of the packed lanes. Leave the internal witness unchanged.
        let flipped_plane = output[3][17];
        for lane in [0, 31, 63] {
            witness[flipped_plane].0 ^= 1 << lane;
            assert!(system.verify(witness.value_vec()).is_err());
            witness[flipped_plane].0 ^= 1 << lane;
        }
    }
}
