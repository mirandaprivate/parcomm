//! One 64-byte BLAKE3 root compression per lane.

use super::{Circuit, Word};
use flock_hash::BLAKE3_IV;
use std::array::from_fn;

const PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const MIXES: [[usize; 4]; 8] = [
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    [0, 5, 10, 15],
    [1, 6, 11, 12],
    [2, 7, 8, 13],
    [3, 4, 9, 14],
];

fn mix(c: &mut Circuit, s: &mut [Word; 16], [i, j, k, l]: [usize; 4], x: &Word, y: &Word) {
    for (word, first, second) in [(x, 16, 12), (y, 8, 7)] {
        let sum = c.add32(&s[i], &s[j]);
        s[i] = c.add32(&sum, word);
        s[l] = c.xor_word(&s[l], &s[i]);
        // Least-significant wire first, so left rotation of the wire
        // array implements a right rotation of the represented integer.
        s[l].rotate_left(first);
        s[k] = c.add32(&s[k], &s[l]);
        s[j] = c.xor_word(&s[j], &s[k]);
        s[j].rotate_left(second);
    }
}

pub fn compression(c: &mut Circuit) {
    let blocks: [[u32; 16]; 128] = from_fn(|lane| {
        from_fn(|i| {
            ((128 * i + lane + 1) as u32)
                .wrapping_mul(0x9e37_79b9)
                .rotate_left(i as u32)
        })
    });
    let message: [Word; 16] = from_fn(|i| c.input(&from_fn(|lane| blocks[lane][i]), 32));
    let hashes = blocks.map(|block| blake3::hash(block.map(u32::to_le_bytes).as_flattened()));
    let mut state: [Word; 16] = from_fn(|i| {
        let value = match i {
            0..=11 => BLAKE3_IV[i % 8],
            12 | 13 => 0, // block counter
            14 => 64,
            _ => 11, // CHUNK_START | CHUNK_END | ROOT
        };
        c.constant(value, 32)
    });
    let mut schedule = from_fn::<_, 16, _>(|i| i);
    for _ in 0..7 {
        for (indices, pair) in MIXES.into_iter().zip(schedule.chunks_exact(2)) {
            mix(c, &mut state, indices, &message[pair[0]], &message[pair[1]]);
        }
        schedule = PERMUTATION.map(|i| schedule[i]);
    }
    for i in 0..8 {
        let word = c.xor_word(&state[i], &state[i + 8]);
        let expected = from_fn(|lane| {
            let bytes = &hashes[lane].as_bytes()[4 * i..4 * i + 4];
            u32::from_le_bytes(bytes.try_into().unwrap())
        });
        c.output(&word, &expected);
    }
}
