//! One fixed QAFold top-row authentication step. The caller authenticates
//! the sequence of modes, directions, offsets and state transitions.

use binius_circuits::blake3::{blake3_compress_2x_seq, ref_compress};
use binius_frontend::{Circuit, CircuitBuilder, Wire};

pub const INITIAL: [u32; 8] = crate::blake3::IV;
use binius_circuits::blake3::{CHUNK_END, CHUNK_START, PARENT, ROOT};

const LEAF_LEN: usize = 75 + 128 * 16;
const LAST_STEP: usize = (LEAF_LEN - 1) / 128;
const TAIL: usize = LEAF_LEN % 128;
const PARENT_LEN: usize = 50 + 2 * 32;
const COMMITMENT_DOMAIN: &[u8] = b"parcomm/qafold/binary-wrap/hiding/v1";
const ROOT_START: usize = 78;
const SALT_START: usize = 130;
const COMMITMENT_LEN: usize = SALT_START + 32;

fn frame(dst: &mut Vec<u8>, label: &[u8], value: &[u8]) {
    dst.extend_from_slice(&(label.len() as u64).to_le_bytes());
    dst.extend_from_slice(label);
    dst.extend_from_slice(&(value.len() as u64).to_le_bytes());
    dst.extend_from_slice(value);
}

pub fn leaf_prefix() -> [u8; 75] {
    let mut bytes = Vec::new();
    frame(&mut bytes, b"domain", b"qafold-short/base-row/v1");
    frame(&mut bytes, b"width", &128u64.to_le_bytes());
    bytes.try_into().unwrap()
}

fn parent_prefix() -> [u8; 50] {
    let mut bytes = Vec::new();
    frame(&mut bytes, b"domain", b"qafold-short/merkle-inner/v1");
    bytes.try_into().unwrap()
}

/// Framing shared by the circuit and witness generator. The placeholders
/// start halfway through a word and are replaced by the raw root and salt.
fn commitment_frame() -> [u8; COMMITMENT_LEN] {
    let mut bytes = Vec::new();
    frame(&mut bytes, b"domain", COMMITMENT_DOMAIN);
    frame(&mut bytes, b"root", &[0; 32]);
    assert_eq!(bytes.len() - 32, ROOT_START);
    frame(&mut bytes, b"salt", &[0; 32]);
    bytes.try_into().unwrap()
}

pub struct Step {
    pub circuit: Circuit,
    /// Input and output states (eight little-endian u32 words apiece),
    /// mode, direction, leaf step, then the 32 private data words.
    pub wires: Vec<Wire>,
}

impl Step {
    pub fn new() -> Self {
        let builder = CircuitBuilder::new();
        let wires: Vec<_> = (0..19)
            .map(|_| builder.add_inout())
            .chain((0..32).map(|_| builder.add_witness()))
            .collect();
        let packed: [Wire; 8] = wires[..8].try_into().unwrap();
        let output: [Wire; 8] = wires[8..16].try_into().unwrap();
        let (mode, direction, step) = (wires[16], wires[17], wires[18]);
        let data: [Wire; 32] = wires[19..].try_into().unwrap();

        let c = |value: u64| builder.add_constant_64(value);
        let zero = c(0);
        let low = c(u32::MAX.into());
        // The high halves carry the completed left subtree over steps
        // 8..16. The projection links all 64 bits of every state word.
        let input = packed.map(|word| builder.band(word, low));
        let saved = packed.map(|word| builder.shr(word, 32));
        for word in data {
            builder.assert_zero("canonical u32", builder.shr(word, 32));
        }
        builder.assert_true("known path step", builder.icmp_ult(mode, c(5)));
        builder.assert_zero("direction bit", builder.shr(direction, 1));

        // M4 only needs the bitwise gates and linear wiring for these
        // selectors. Spread the comparison's significant bit to a full mask.
        let mask = |cond| builder.sar(cond, 63);
        let select = |cond, yes, no| builder.bxor(no, builder.band(cond, builder.bxor(yes, no)));
        let leaf = mask(builder.icmp_eq(mode, zero));
        let parent = mask(builder.icmp_eq(mode, c(1)));
        let noop = mask(builder.icmp_eq(mode, c(2)));
        let bind_root = mask(builder.icmp_eq(mode, c(3)));
        let bind_salt = mask(builder.icmp_eq(mode, c(4)));
        let binding = builder.bor(bind_root, bind_salt);
        builder.assert_zero("binding direction", builder.band(binding, direction));
        builder.assert_zero("binding offset", builder.band(binding, step));
        let right = mask(builder.shl(direction, 63));
        let first = builder.band(leaf, mask(builder.icmp_eq(step, zero)));
        let last = builder.band(leaf, mask(builder.icmp_eq(step, c(LAST_STEP as u64))));
        builder.assert_true(
            "leaf offset",
            builder.icmp_ule(builder.band(leaf, step), c(LAST_STEP as u64)),
        );
        let iv = INITIAL.map(|word| c(word.into()));
        for i in 0..8 {
            builder.assert_zero(
                "leaf IV",
                builder.band(first, builder.bxor(input[i], iv[i])),
            );
        }
        let carrying = builder.band(leaf, mask(builder.icmp_ule(c(8), step)));
        for word in saved {
            builder.assert_zero(
                "no pending subtree",
                builder.band(builder.bnot(carrying), word),
            );
        }
        // The 75-byte header and 75-byte final fragment both stop three
        // bytes into a word. The fourth byte is payload only in step zero.
        for (i, chunk) in leaf_prefix().chunks(4).enumerate() {
            let mut bytes = [0; 4];
            bytes[..chunk.len()].copy_from_slice(chunk);
            let expected = c(u32::from_le_bytes(bytes).into());
            let used = c((1u64 << (8 * chunk.len())) - 1);
            builder.assert_zero(
                "base-row header",
                builder.band(builder.band(first, used), builder.bxor(data[i], expected)),
            );
        }
        let no_data = builder.bor(noop, bind_root);
        for (i, &word) in data.iter().enumerate() {
            let unused = if i < 8 { no_data } else { builder.bnot(leaf) };
            builder.assert_zero("unused path data", builder.band(unused, word));
            if i >= TAIL / 4 {
                let tail = if i == TAIL / 4 {
                    builder.shr(word, (8 * (TAIL % 4)) as u32)
                } else {
                    word
                };
                builder.assert_zero("final row padding", builder.band(last, tail));
            }
        }

        // A parent starts a fresh hash. Its two child digests follow a
        // 50-byte header, so the digest words straddle word boundaries.
        let framed_words = |prefix: &[u8], byte_offset: usize, values: &[Wire]| {
            assert_eq!(byte_offset % 4, 2);
            let mut words = [zero; 32];
            for (i, chunk) in prefix.chunks(4).enumerate() {
                let mut bytes = [0; 4];
                bytes[..chunk.len()].copy_from_slice(chunk);
                words[i] = c(u32::from_le_bytes(bytes).into());
            }
            for (i, &word) in values.iter().enumerate() {
                let index = byte_offset / 4 + i;
                let high = builder.band(builder.shl(word, 16), low);
                words[index] = builder.bxor(words[index], high);
                words[index + 1] = builder.bxor(words[index + 1], builder.shr(word, 16));
            }
            words
        };
        let children: [Wire; 16] = std::array::from_fn(|i| {
            if i < 8 {
                select(right, data[i], input[i])
            } else {
                select(right, input[i - 8], data[i - 8])
            }
        });
        let parent_words = framed_words(&parent_prefix(), 50, &children);
        // The final two bytes of the salt length belong to the third
        // block. The root and salt each occupy eight private u32 words.
        let frame = commitment_frame();
        let root_words = framed_words(&frame[..128], ROOT_START, &input);
        let salt_words = framed_words(&frame[128..], SALT_START - 128, &data[..8]);
        let restart = builder.bor(parent, bind_root);
        let state = std::array::from_fn(|i| select(restart, iv[i], input[i]));
        let blocks = std::array::from_fn(|block| {
            std::array::from_fn(|j| {
                let i = 16 * block + j;
                let path_word = select(parent, parent_words[i], data[i]);
                let binding_word = select(bind_root, root_words[i], salt_words[i]);
                select(binding, binding_word, path_word)
            })
        });
        let at = |n| builder.band(leaf, mask(builder.icmp_eq(step, c(n))));
        let start_chunk = builder.band(leaf, mask(builder.icmp_eq(builder.band(step, c(7)), zero)));
        let chunk_end = builder.bor(at(7), at(15));
        let start = builder.bor(restart, start_chunk);
        let flags0 = select(
            bind_salt,
            c((CHUNK_END | ROOT).into()),
            builder.band(start, c(CHUNK_START.into())),
        );
        let flags1 = select(
            parent,
            c((CHUNK_END | ROOT).into()),
            builder.band(builder.bor(chunk_end, last), c(CHUNK_END.into())),
        );
        let computed = blake3_compress_2x_seq(
            &builder,
            state,
            blocks,
            builder.shr(builder.band(leaf, step), 3),
            [
                select(bind_salt, c((COMMITMENT_LEN - 128) as u64), c(64)),
                select(
                    parent,
                    c((PARENT_LEN - 64) as u64),
                    select(last, c((TAIL - 64) as u64), c(64)),
                ),
            ],
            [flags0, flags1],
        );
        let cv = computed.map(|value| builder.band(value, low));
        let joined = opening_gadgets::compress_cv(
            &builder,
            iv,
            std::array::from_fn(|i| if i < 8 { saved[i] } else { cv[i - 8] }),
            zero,
            c(64),
            select(last, c((PARENT | ROOT).into()), c(PARENT.into())),
        );
        for i in 0..8 {
            let next_saved = select(at(7), cv[i], select(at(15), joined[i], saved[i]));
            let current = select(chunk_end, iv[i], cv[i]);
            let combined = builder.bxor(current, builder.shl(next_saved, 32));
            let digest = select(
                last,
                joined[i],
                select(bind_salt, builder.shr(computed[i], 32), combined),
            );
            builder.assert_eq("path output", select(noop, input[i], digest), output[i]);
        }
        Self {
            circuit: builder.build(),
            wires,
        }
    }
}

pub fn native_step(packed: [u64; 8], mode: u64, dir: u64, step: u64, data: [u32; 32]) -> [u64; 8] {
    let input = packed.map(|x| x as u32);
    let saved = packed.map(|x| (x >> 32) as u32);
    let (state, message, offset, length) = match mode {
        0 => {
            assert!(step <= LAST_STEP as u64);
            (input, data, step as usize * 128, LEAF_LEN)
        }
        1 => {
            let sibling: [u32; 8] = data[..8].try_into().unwrap();
            let children = match dir {
                0 => [input, sibling],
                1 => [sibling, input],
                _ => panic!("invalid Merkle direction"),
            };
            let mut bytes = [0u8; 128];
            bytes[..50].copy_from_slice(&parent_prefix());
            for (chunk, word) in bytes[50..PARENT_LEN]
                .chunks_exact_mut(4)
                .zip(children.concat())
            {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
            let words = std::array::from_fn(|i| {
                u32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap())
            });
            (INITIAL, words, 0, PARENT_LEN)
        }
        2 => return packed,
        3 => {
            let mut frame = commitment_frame();
            for (chunk, word) in frame[ROOT_START..ROOT_START + 32]
                .chunks_exact_mut(4)
                .zip(input)
            {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
            let words = std::array::from_fn(|i| {
                u32::from_le_bytes(frame[i * 4..][..4].try_into().unwrap())
            });
            (INITIAL, words, 0, COMMITMENT_LEN)
        }
        4 => {
            let mut block = [0; 64];
            block[..COMMITMENT_LEN - 128].copy_from_slice(&commitment_frame()[128..]);
            for (chunk, word) in block[SALT_START - 128..COMMITMENT_LEN - 128]
                .chunks_exact_mut(4)
                .zip(data)
            {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
            let words = std::array::from_fn(|i| {
                u32::from_le_bytes(block[i * 4..][..4].try_into().unwrap())
            });
            return ref_compress(
                &input,
                &words,
                0,
                (COMMITMENT_LEN - 128) as u32,
                CHUNK_END | ROOT,
            )
            .map(u64::from);
        }
        _ => panic!("invalid path mode"),
    };
    let chunk = (offset / 1024) as u64;
    let start = if offset % 1024 == 0 { CHUNK_START } else { 0 };
    let first = ref_compress(&state, message[..16].try_into().unwrap(), chunk, 64, start);
    let end = (offset + 128).min(length);
    let flags = match mode {
        0 if end == length || end % 1024 == 0 => CHUNK_END,
        1 => CHUNK_END | ROOT,
        _ => 0,
    };
    let cv = ref_compress(
        &first,
        message[16..].try_into().unwrap(),
        chunk,
        (end - offset - 64) as u32,
        flags,
    );
    let joined = |flags| {
        ref_compress(
            &INITIAL,
            &std::array::from_fn(|i| if i < 8 { saved[i] } else { cv[i - 8] }),
            0,
            64,
            flags,
        )
    };
    let (next, pending) = match (mode, step) {
        (0, 7) => (INITIAL, cv),
        (0, 15) => (INITIAL, joined(PARENT)),
        (0, 16) => (joined(PARENT | ROOT), [0; 8]),
        _ => (cv, saved),
    };
    std::array::from_fn(|i| (u64::from(pending[i]) << 32) | u64::from(next[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::Word;
    use mikros_qafold::{Digest, ProtocolHash};

    fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
        assert_eq!(bytes.len(), N * 4);
        std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..][..4].try_into().unwrap()))
    }

    #[test]
    fn row_parent_and_padding_bind_framing_and_chaining() {
        let template = Step::new();
        let system = template.circuit.constraint_system();
        assert_eq!(system.n_imul_constraints(), 0);
        assert_eq!(system.n_bmul_constraints(), 0);
        let accepts = |input: [u64; 8], mode, dir, step, data: [u32; 32], out: [u64; 8]| {
            let mut witness = template.circuit.new_witness_filler();
            let values = input
                .into_iter()
                .chain(out)
                .map(u64::from)
                .chain([mode, dir, step])
                .chain(data.map(u64::from));
            for (&wire, value) in template.wires.iter().zip(values) {
                witness[wire] = Word(value);
            }
            template.circuit.populate_wire_witness(&mut witness).is_ok()
                && system.verify(witness.value_vec()).is_ok()
        };
        let mut payload = leaf_prefix().to_vec();
        payload.extend((0..2048).map(|i| (i * 51 + i / 31) as u8));
        let expected = ProtocolHash::digest(&payload);
        payload.resize(128 * 17, 0);
        let mut state = INITIAL.map(u64::from);
        for (idx, bytes) in payload.chunks_exact(128).enumerate() {
            let mut data = words(bytes);
            let next = native_step(state, 0, 0, idx as u64, data);
            assert!(accepts(state, 0, 0, idx as u64, data, next));
            if idx == 0 || idx == LAST_STEP {
                // Recompute both hashes after tampering with the framing.
                // Rejection must come from the header/padding checks.
                data[18] ^= if idx == 0 { 1 << 16 } else { 1 << 24 };
                let malicious = native_step(state, 0, 0, idx as u64, data);
                assert!(!accepts(state, 0, 0, idx as u64, data, malicious));
            }
            state = next;
        }
        assert_eq!(state, words::<8>(&expected).map(u64::from));
        let mut data = [0u32; 32];
        data[..8].copy_from_slice(&words::<8>(&[0xa7; 32]));
        for dir in 0..2 {
            let mut hash = ProtocolHash::new();
            hash.update(parent_prefix());
            if dir == 0 {
                hash.update(expected);
                hash.update([0xa7; 32]);
            } else {
                hash.update([0xa7; 32]);
                hash.update(expected);
            }
            let next = native_step(state, 1, dir, 0, data);
            assert_eq!(next, words::<8>(&hash.finalize()).map(u64::from));
            assert!(accepts(state, 1, dir, 0, data, next));
            assert!(!accepts(state, 1, dir ^ 1, 0, data, next));
        }
        assert!(accepts(state, 2, 0, 0, [0; 32], state));
        assert!(!accepts(state, 2, 0, 0, data, state));
        assert!(!accepts(state, 5, 0, 0, [0; 32], state));

        let salt = std::array::from_fn::<u8, 32, _>(|i| (11 * i + 23) as u8);
        let mut commitment = Vec::new();
        frame(
            &mut commitment,
            b"domain",
            b"parcomm/qafold/binary-wrap/hiding/v1",
        );
        frame(&mut commitment, b"root", &expected);
        frame(&mut commitment, b"salt", &salt);
        assert_eq!(commitment.len(), 162);
        let expected_binding = words::<8>(&ProtocolHash::digest(commitment)).map(u64::from);
        let first = native_step(state, 3, 0, 0, [0; 32]);
        assert!(accepts(state, 3, 0, 0, [0; 32], first));
        assert!(!accepts(state, 3, 0, 0, data, first));
        assert!(!accepts(state, 3, 0, 1, [0; 32], first));
        state[0] ^= 1;
        assert!(!accepts(state, 3, 0, 0, [0; 32], first));
        data[..8].copy_from_slice(&words::<8>(&salt));
        assert_eq!(native_step(first, 4, 0, 0, data), expected_binding);
        assert!(accepts(first, 4, 0, 0, data, expected_binding));
        assert!(!accepts(first, 4, 1, 0, data, expected_binding));
        data[7] ^= 1 << 31;
        assert!(!accepts(first, 4, 0, 0, data, expected_binding));
    }
}
