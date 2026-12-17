//! BLAKE3-256 for one complete 64-byte message in an M4 circuit row.

use opening_gadgets::compress_cv;
use binius_frontend::{CircuitBuilder, Wire};

use crate::blake3::IV;

/// Compute unkeyed BLAKE3-256 over 16 little-endian 32-bit words.
/// This constrains the input wires' upper halves to zero and returns
/// eight canonical 32-bit words in little-endian digest order.
pub fn digest_block(builder: &CircuitBuilder, block: &[Wire; 16]) -> [Wire; 8] {
    let zero = builder.add_constant_64(0);
    for &word in block {
        builder.assert_eq("canonical BLAKE3 word", builder.shr(word, 32), zero);
    }

    let state = IV.map(|word| builder.add_constant_64(u64::from(word)));
    let len = builder.add_constant_64(64);
    let flags = builder.add_constant_64(1 | 2 | 8);
    compress_cv(builder, state, *block, zero, len, flags)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::Word;
    use mikros_qafold::{ProtocolHash, Digest};

    #[test]
    fn full_block_matches_native_digest_and_rejects_changed_words() {
        let builder = CircuitBuilder::new();
        let block = [(); 16].map(|()| builder.add_witness());
        let output = [(); 8].map(|()| builder.add_inout());
        let digest = digest_block(&builder, &block);
        for (computed, expected) in digest.into_iter().zip(output) {
            builder.assert_eq("BLAKE3 digest word", computed, expected);
        }

        let circuit = builder.build();
        let system = circuit.constraint_system();
        assert_eq!(system.n_imul_constraints(), 0);
        assert_eq!(system.n_bmul_constraints(), 0);
        eprintln!(
            "one-word-lane BLAKE3 circuit: {} AND, {} linear constraints",
            system.n_and_constraints(),
            system.n_zero_constraints()
        );

        let other = std::array::from_fn(|index| (73 * index + index / 5) as u8);
        for message in [[0; 64], [0xff; 64], other] {
            let expected = ProtocolHash::digest(message);
            let mut witness = circuit.new_witness_filler();
            for (wire, bytes) in block.into_iter().zip(message.chunks_exact(4)) {
                witness[wire] = Word(u32::from_le_bytes(bytes.try_into().unwrap()).into());
            }
            for (wire, bytes) in output.into_iter().zip(expected.chunks_exact(4)) {
                witness[wire] = Word(u32::from_le_bytes(bytes.try_into().unwrap()).into());
            }
            circuit.populate_wire_witness(&mut witness).unwrap();
            system.verify(witness.value_vec()).unwrap();

            witness[output[7]].0 ^= 1;
            assert!(system.verify(witness.value_vec()).is_err());
            witness[output[7]].0 ^= 1;

            witness[block[0]].0 ^= 1 << 32;
            assert!(system.verify(witness.value_vec()).is_err());
        }
    }
}
