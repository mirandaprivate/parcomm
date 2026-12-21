//! Byte-exact BLAKE3 for raw QAFold openings inside Binius64.

use binius_circuits::blake3::{blake3_compress, IV, CHUNK_START, CHUNK_END, PARENT, ROOT};
use binius_frontend::{CircuitBuilder, Wire};

use crate::hash_batch;

pub type Digest = [Wire; 8];

const BASE_ROW_DOMAIN: &[u8] = b"qafold-short/base-row/v1";
const EXTENSION_ROW_DOMAIN: &[u8] = b"qafold-short/extension-row/v1";
pub(crate) const PARENT_DOMAIN: &[u8] = b"qafold-short/merkle-inner/v1";
const TERMINAL_DOMAIN: &[u8] = b"qafold-short/terminal-vector/v1";
pub const COMMITMENT_DOMAIN: &[u8] = b"parcomm/qafold/binary-wrap/hiding/v1";

const BLOCK_BYTES: usize = 64;

/// Serialize the low bytes of each word in little-endian order.
pub fn word_bytes(builder: &CircuitBuilder, words: &[Wire], count: usize) -> Vec<Wire> {
    assert!(count <= 8);
    let mask = builder.add_constant_64(0xff);
    words
        .iter()
        .flat_map(|&word| {
            (0..count).map(move |index| {
                let shift = (index * 8) as u32;
                let shifted = if shift == 0 {
                    word
                } else {
                    builder.shr(word, shift)
                };
                builder.band(shifted, mask)
            })
        })
        .collect()
}

/// Pack the canonical eight 32-bit digest wires into four little-endian words.
pub fn quad_words(builder: &CircuitBuilder, digest: &Digest) -> [Wire; 4] {
    std::array::from_fn(|index| {
        builder.bxor(digest[2 * index], builder.shl(digest[2 * index + 1], 32))
    })
}

fn digest_bytes(builder: &CircuitBuilder, digest: &Digest) -> Vec<Wire> {
    word_bytes(builder, digest, 4)
}

fn row_prefix(builder: &mut CircuitBuilder, domain: &[u8], columns: usize) -> Blake3 {
    let mut hash = Blake3::new(builder);
    hash.frame_const(builder, b"domain", domain);
    hash.frame_const(builder, b"width", &(columns as u64).to_le_bytes());
    hash
}

pub(crate) fn hash_parent(
    builder: &mut CircuitBuilder,
    prefix: &Blake3,
    left: &Digest,
    right: &Digest,
) -> Digest {
    let mut hash = prefix.clone();
    for child in [left, right] {
        let bytes = digest_bytes(builder, child);
        hash.absorb(builder, &bytes);
    }
    hash.finish(builder)
}

/// Bind one sampled QAFold row to its round root. The caller supplies the
/// transcript-derived row index and separately checks canonical residues.
/// Each entry is a field symbol in canonical little-endian limb order.
pub fn authenticate_row(
    builder: &mut CircuitBuilder,
    row: &[Vec<Wire>],
    limb_bytes: usize,
    extension_round: bool,
    index: Wire,
    siblings: &[[Wire; 4]],
    root: &Digest,
) {
    assert!(!row.is_empty() && siblings.len() < 64);
    let domain = if extension_round {
        EXTENSION_ROW_DOMAIN
    } else {
        BASE_ROW_DOMAIN
    };
    let mut leaf = row_prefix(builder, domain, row.len());
    for symbol in row {
        let bytes = word_bytes(builder, symbol, limb_bytes);
        leaf.absorb(builder, &bytes);
    }
    let leaf = leaf.finish(builder);
    authenticate_leaf(builder, leaf, index, siblings, root);
}

/// Authenticate a leaf already hashed with its protocol-specific framing.
pub fn authenticate_leaf(
    builder: &mut CircuitBuilder,
    mut digest: Digest,
    index: Wire,
    siblings: &[[Wire; 4]],
    root: &Digest,
) {
    assert!(siblings.len() < 64);
    let mut prefix = Blake3::new(builder);
    prefix.frame_const(builder, b"domain", PARENT_DOMAIN);
    let upper = builder.add_constant_64(1 << siblings.len());
    builder.assert_true("sampled row index in range", builder.icmp_ult(index, upper));
    let mask = builder.add_constant_64(u32::MAX.into());
    for (layer, sibling) in siblings.iter().enumerate() {
        let sibling: Digest = std::array::from_fn(|word| {
            if word % 2 == 0 {
                builder.band(sibling[word / 2], mask)
            } else {
                builder.shr(sibling[word / 2], 32)
            }
        });
        let is_right = builder.shl(index, 63 - layer as u32);
        let left =
            std::array::from_fn(|word| builder.select(is_right, sibling[word], digest[word]));
        let right =
            std::array::from_fn(|word| builder.select(is_right, digest[word], sibling[word]));
        digest = hash_parent(builder, &prefix, &left, &right);
    }
    for (&candidate, &expected) in digest.iter().zip(root) {
        builder.assert_eq("sampled row Merkle root", candidate, expected);
    }
}

/// Keep the last block pending, including at exact chunk boundaries.
/// Stack entries are complete left subtrees, never root digests.
#[derive(Clone)]
pub struct Blake3 {
    state: Digest,
    buffer: Vec<Wire>,
    chunks: u32,
    blocks: u32,
    stack: Vec<Digest>,
}

fn initial(builder: &CircuitBuilder) -> Digest {
    IV.map(|word| builder.add_constant_64(word.into()))
}

fn parent(builder: &CircuitBuilder, left: Digest, right: Digest, root: bool) -> Digest {
    let mut block = [left[0]; 16];
    block[..8].copy_from_slice(&left);
    block[8..].copy_from_slice(&right);
    blake3_compress(builder, initial(builder), block, builder.add_constant_64(0),
        builder.add_constant_64(64),
        builder.add_constant_64((PARENT | if root { ROOT } else { 0 }).into()))
}

impl Blake3 {
    pub fn new(builder: &CircuitBuilder) -> Self {
        Self { state: initial(builder), buffer: Vec::with_capacity(64),
            chunks: 0, blocks: 0, stack: Vec::new() }
    }

    /// The caller constrains each byte to 0..=255.
    pub fn absorb(&mut self, builder: &mut CircuitBuilder, mut bytes: &[Wire]) {
        while !bytes.is_empty() {
            if self.buffer.len() == BLOCK_BYTES {
                self.compress(builder, false);
            }
            let take = bytes.len().min(BLOCK_BYTES - self.buffer.len());
            self.buffer.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
        }
    }

    pub fn append_const(&mut self, builder: &mut CircuitBuilder, bytes: &[u8]) {
        let wires: Vec<_> = bytes
            .iter()
            .map(|&byte| builder.add_constant_64(u64::from(byte)))
            .collect();
        self.absorb(builder, &wires);
    }

    pub fn frame(&mut self, builder: &mut CircuitBuilder, label: &[u8], bytes: &[Wire]) {
        self.frame_header(builder, label, bytes.len());
        self.absorb(builder, bytes);
    }

    pub fn frame_const(&mut self, builder: &mut CircuitBuilder, label: &[u8], bytes: &[u8]) {
        self.frame_header(builder, label, bytes.len());
        self.append_const(builder, bytes);
    }

    pub(crate) fn frame_header(&mut self, builder: &mut CircuitBuilder, label: &[u8], len: usize) {
        self.append_const(builder, &(label.len() as u64).to_le_bytes());
        self.append_const(builder, label);
        self.append_const(builder, &(len as u64).to_le_bytes());
    }

    pub fn finish(mut self, builder: &mut CircuitBuilder) -> Digest {
        self.compress(builder, true);
        while let Some(left) = self.stack.pop() {
            self.state = parent(builder, left, self.state, self.stack.is_empty());
        }
        self.state
    }

    pub(crate) fn hash_suffix_pair(
        &self, builder: &mut CircuitBuilder, suffixes: [&[Wire]; 2],
    ) -> [Digest; 2] {
        suffixes.map(|suffix| {
            let mut hash = self.clone();
            hash.absorb(builder, suffix);
            hash.finish(builder)
        })
    }

    fn compress(&mut self, builder: &CircuitBuilder, last: bool) {
        let mut flags = if self.blocks == 0 { CHUNK_START } else { 0 };
        if self.blocks == 15 || last { flags |= CHUNK_END; }
        if last && self.chunks == 0 { flags |= ROOT; }
        let len = builder.add_constant_64(self.buffer.len() as u64);
        self.buffer.resize(BLOCK_BYTES, builder.add_constant_64(0));
        self.state = blake3_compress(builder, self.state, block_words(builder, &self.buffer),
            builder.add_constant_64(self.chunks.into()), len, builder.add_constant_64(flags.into()));
        self.buffer.clear();
        self.blocks += 1;
        if !last && self.blocks == 16 {
            self.chunks = self.chunks.checked_add(1).expect("BLAKE3 circuit counter overflow");
            for _ in 0..self.chunks.trailing_zeros() {
                self.state = parent(builder, self.stack.pop().unwrap(), self.state, false);
            }
            self.stack.push(self.state);
            self.state = initial(builder);
            self.blocks = 0;
        }
    }
}

pub(crate) fn block_words(builder: &CircuitBuilder, bytes: &[Wire]) -> [Wire; 16] {
    std::array::from_fn(|index| {
        let bytes = &bytes[4 * index..4 * index + 4];
        builder.bxor_multi(&[
            bytes[0],
            builder.shl(bytes[1], 8),
            builder.shl(bytes[2], 16),
            builder.shl(bytes[3], 24),
        ])
    })
}

/// Rebuild the Merkle commitment to the complete authenticated top codeword.
/// Inputs are canonical field limbs in native column-major order.
pub fn base_tree(
    builder: &mut CircuitBuilder,
    encoded_entries: &[Wire],
    n_rows: usize,
    n_cols: usize,
    base_bytes: usize,
) -> Digest {
    assert!(n_rows.is_power_of_two() && n_cols != 0);
    assert_eq!(n_rows.checked_mul(n_cols), Some(encoded_entries.len()));

    let leaf_prefix = row_prefix(builder, BASE_ROW_DOMAIN, n_cols);
    let level: Vec<_> = (0..n_rows)
        .map(|row| {
            let mut leaf = leaf_prefix.clone();
            for column in encoded_entries.chunks_exact(n_rows) {
                let bytes = word_bytes(builder, &column[row..row + 1], base_bytes);
                leaf.absorb(builder, &bytes);
            }
            leaf.finish(builder)
        })
        .collect();

    merkle_tree(builder, level)
}

/// Rebuild a complete packed-field codeword tree from row-major field symbols.
pub fn packed_tree(
    builder: &mut CircuitBuilder,
    rows: &[Vec<Vec<Wire>>],
    limb_bytes: usize,
    extension_round: bool,
) -> Digest {
    assert!(rows.len().is_power_of_two());
    let leaves = packed_leaves(builder, rows, limb_bytes, extension_round);
    merkle_tree(builder, leaves)
}

pub(crate) fn authenticate_packed_rows(
    builder: &mut CircuitBuilder,
    rows: &[Vec<Vec<Wire>>],
    limb_bytes: usize,
    extension_round: bool,
    indices: &[Wire],
    paths: &[Vec<[Wire; 4]>],
    root: &Digest,
) {
    let leaves = packed_leaves(builder, rows, limb_bytes, extension_round);
    authenticate_leaves(builder, &leaves, indices, paths, root);
}

pub(crate) fn authenticate_leaves(
    builder: &mut CircuitBuilder,
    leaves: &[Digest],
    indices: &[Wire],
    paths: &[Vec<[Wire; 4]>],
    root: &Digest,
) {
    assert_eq!(leaves.len(), indices.len());
    assert_eq!(leaves.len(), paths.len());
    let paired = leaves.len() / 2 * 2;
    for first in (0..paired).step_by(2) {
        let second = first + 1;
        hash_batch::authenticate_two_leaves(
            builder,
            [leaves[first], leaves[second]],
            [indices[first], indices[second]],
            [&paths[first], &paths[second]],
            [root, root],
        );
    }
    if paired < leaves.len() {
        authenticate_leaf(
            builder,
            leaves[paired],
            indices[paired],
            &paths[paired],
            root,
        );
    }
}

pub(crate) fn packed_row_bytes(
    builder: &CircuitBuilder,
    row: &[Vec<Wire>],
    limb_bytes: usize,
) -> Vec<Wire> {
    row.iter()
        .flat_map(|symbol| word_bytes(builder, symbol, limb_bytes))
        .collect()
}

fn packed_leaves(
    builder: &mut CircuitBuilder,
    rows: &[Vec<Vec<Wire>>],
    limb_bytes: usize,
    extension_round: bool,
) -> Vec<Digest> {
    let columns = rows[0].len();
    assert!(columns != 0 && rows.iter().all(|row| row.len() == columns));
    let domain = if extension_round {
        EXTENSION_ROW_DOMAIN
    } else {
        BASE_ROW_DOMAIN
    };
    let prefix = row_prefix(builder, domain, columns);
    let mut pairs = rows.chunks_exact(2);
    let mut leaves = Vec::with_capacity(rows.len());
    for pair in &mut pairs {
        let left = packed_row_bytes(builder, &pair[0], limb_bytes);
        let right = packed_row_bytes(builder, &pair[1], limb_bytes);
        leaves.extend(prefix.hash_suffix_pair(builder, [&left, &right]));
    }
    if let [last] = pairs.remainder() {
        let mut hash = prefix;
        let bytes = packed_row_bytes(builder, last, limb_bytes);
        hash.absorb(builder, &bytes);
        leaves.push(hash.finish(builder));
    }
    leaves
}

/// Build the native QAFold Merkle tree from an ordered set of leaf digests.
pub fn merkle_tree(builder: &mut CircuitBuilder, mut level: Vec<Digest>) -> Digest {
    assert!(level.len().is_power_of_two());
    let mut parent_prefix = Blake3::new(builder);
    parent_prefix.frame_const(builder, b"domain", PARENT_DOMAIN);
    while level.len() > 2 {
        level = level
            .chunks_exact(4)
            .flat_map(|children| {
                let left = word_bytes(builder, &children[..2].concat(), 4);
                let right = word_bytes(builder, &children[2..].concat(), 4);
                parent_prefix.hash_suffix_pair(builder, [&left, &right])
            })
            .collect();
    }
    if level.len() == 2 {
        hash_parent(builder, &parent_prefix, &level[0], &level[1])
    } else {
        level[0]
    }
}

/// Native terminal-vector binding, including a separate frame per element.
pub fn terminal_vector(
    builder: &mut CircuitBuilder,
    values: &[Vec<Wire>],
    base_bytes: usize,
) -> Digest {
    let mut hash = Blake3::new(builder);
    hash.frame_const(builder, b"domain", TERMINAL_DOMAIN);
    hash.frame_const(builder, b"length", &(values.len() as u64).to_le_bytes());
    for coefficients in values {
        let bytes = word_bytes(builder, coefficients, base_bytes);
        hash.frame(builder, b"element", &bytes);
    }
    hash.finish(builder)
}

/// Randomized public commitment hiding the inner root. Use independent
/// uniform secret salt words. The verification circuit fixes its parameters.
pub fn hiding_commitment(builder: &mut CircuitBuilder, root: &Digest, salt: &[Wire; 4]) -> Digest {
    let mut hash = Blake3::new(builder);
    hash.frame_const(builder, b"domain", COMMITMENT_DOMAIN);
    let root_bytes = digest_bytes(builder, root);
    hash.frame(builder, b"root", &root_bytes);
    let salt_bytes = word_bytes(builder, salt, 8);
    hash.frame(builder, b"salt", &salt_bytes);
    hash.finish(builder)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::word::Word;
    use mikros_qafold::{ProtocolHash, Digest as _};

    fn frame(hash: &mut ProtocolHash, tag: &[u8], bytes: &[u8]) {
        hash.update((tag.len() as u64).to_le_bytes());
        hash.update(tag);
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }

    #[test]
    fn sampled_row_path_binds_index_limbs_and_siblings() {
        for (limb_bytes, degree, extension) in [(2, 8, false), (4, 4, true)] {
            let columns = 128usize;
            let limbs: Vec<_> = (0..columns * degree).map(|i| (23 * i + 7) as u64).collect();
            let siblings = [[0x73; 32], [0x36; 32], [0xbb; 32]];
            let row_index = 5;
            let mut leaf = ProtocolHash::new();
            let domain = if extension {
                EXTENSION_ROW_DOMAIN
            } else {
                BASE_ROW_DOMAIN
            };
            frame(&mut leaf, b"domain", domain);
            frame(&mut leaf, b"width", &(columns as u64).to_le_bytes());
            for limb in &limbs {
                leaf.update(&limb.to_le_bytes()[..limb_bytes]);
            }
            let mut reference = leaf.finalize();
            for (layer, sibling) in siblings.iter().enumerate() {
                let mut parent = ProtocolHash::new();
                frame(&mut parent, b"domain", PARENT_DOMAIN);
                if (row_index >> layer) & 1 == 0 {
                    parent.update(reference);
                    parent.update(sibling);
                } else {
                    parent.update(sibling);
                    parent.update(reference);
                }
                reference = parent.finalize();
            }
            let mut builder = CircuitBuilder::new();
            let row: Vec<Vec<_>> = (0..columns)
                .map(|_| (0..degree).map(|_| builder.add_witness()).collect())
                .collect();
            let path: Vec<[Wire; 4]> = siblings
                .iter()
                .map(|_| std::array::from_fn(|_| builder.add_witness()))
                .collect();
            let root = std::array::from_fn(|i| {
                builder.add_constant_64(
                    u32::from_le_bytes(reference[i * 4..i * 4 + 4].try_into().unwrap()).into(),
                )
            });
            let index = builder.add_witness();
            authenticate_row(
                &mut builder,
                &row,
                limb_bytes,
                extension,
                index,
                &path,
                &root,
            );
            let circuit = builder.build();
            for (bad_limb, bad_sibling, position) in [
                (0, 0, row_index),
                (1, 0, row_index),
                (0, 1, row_index),
                (0, 0, row_index ^ 1),
                (0, 0, row_index + 8),
            ] {
                let mut witness = circuit.new_witness_filler();
                witness[index] = Word::from_u64(position);
                for (&wire, &limb) in row.iter().flatten().zip(&limbs) {
                    witness[wire] = Word::from_u64(limb);
                }
                for (wires, bytes) in path.iter().zip(siblings) {
                    witness.pack_bytes_le(wires, &bytes);
                }
                witness[row[0][0]].0 ^= bad_limb;
                witness[path[0][0]].0 ^= bad_sibling;
                let accepted = circuit.populate_wire_witness(&mut witness).is_ok();
                assert_eq!(
                    accepted,
                    (bad_limb, bad_sibling, position) == (0, 0, row_index)
                );
                if accepted {
                    binius_core::ConstraintSystem::verify(circuit.constraint_system(), &witness.into_value_vec())
                        .unwrap();
                }
            }
        }
    }

    #[test]
    fn fixed_and_partial_final_blocks_match_native_hashes() {
        for count in [0usize, 1, 63, 64, 65, 128, 129, 1023, 1024, 1025, 2048, 2123, 4097] {
            let data: Vec<_> = (0..count).map(|index| (index * 19 + 7) as u8).collect();
            let expected = ProtocolHash::digest(&data);
            let mut builder = CircuitBuilder::new();
            // Make each byte depend on a true witness input so the compression
            // constraints, including carries, are exercised.
            let message: Vec<_> = data.iter().map(|_| builder.add_witness()).collect();
            let mut hash = Blake3::new(&builder);
            for chunk in message.chunks(19) {
                hash.absorb(&mut builder, chunk);
            }
            let actual = hash.finish(&mut builder);
            for (&word, bytes) in actual.iter().zip(expected.chunks_exact(4)) {
                builder.assert_eq(
                    "BLAKE3 digest",
                    word,
                    builder.add_constant_64(u32::from_le_bytes(bytes.try_into().unwrap()).into()),
                );
            }
            let circuit = builder.build();
            let mut witness = circuit.new_witness_filler();
            for (&wire, &byte) in message.iter().zip(&data) {
                witness[wire] = Word::from_u64(u64::from(byte));
            }
            circuit.populate_wire_witness(&mut witness).unwrap();
            binius_core::ConstraintSystem::verify(circuit.constraint_system(), &witness.into_value_vec()).unwrap();
        }
    }
}
