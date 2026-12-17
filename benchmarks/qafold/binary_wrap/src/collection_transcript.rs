//! Byte-exact Fiat–Shamir for the public-layout ParComm v3 protocol.
//! Secret scalars and Merkle roots are encoded as canonical JSON in circuit.

use anyhow::{Result, anyhow};
use binius_circuits::blake3::{blake3_compress, IV, CHUNK_START, CHUNK_END, PARENT, ROOT};
use binius_frontend::{CircuitBuilder, Wire};
use mikros_qafold::{ProtocolHash, Digest as _};

use crate::field::{F65521, KOALA_BEAR, PrimeField};
use crate::hashes::{Blake3, Digest, word_bytes};
use crate::pcs_algebra::Extension;


const CHALLENGE_ATTEMPTS: usize = 8;

pub struct Transcript {
    state: Digest,
    counter: Wire,
    modulus: u64,
    width: usize,
    context_domain: &'static [u8],
}

impl Transcript {
    pub fn new(builder: &mut CircuitBuilder, modulus: u64) -> Result<Self> {
        let (width, initial_domain, context_domain) = match modulus {
            F65521 => (
                2,
                b"parcomm-qafold/public/v1".as_slice(),
                b"parcomm/qafold/terminal/v2".as_slice(),
            ),
            KOALA_BEAR => (
                4,
                b"parcomm-koalabear-i16/public/v1".as_slice(),
                b"parcomm/koalabear-i16/terminal/v2".as_slice(),
            ),
            _ => return Err(anyhow!("unsupported ParComm transcript field")),
        };
        let hash = ProtocolHash::digest(initial_domain);
        let state = std::array::from_fn(|i| {
            builder.add_constant_64(
                u32::from_le_bytes(hash[4 * i..4 * i + 4].try_into().unwrap()).into(),
            )
        });
        Ok(Self {
            state,
            counter: builder.add_constant_64(0),
            modulus,
            width,
            context_domain,
        })
    }

    /// Public prefix ends just before the private root's opening '['.
    /// Public suffix begins immediately after its closing ']'.
    pub fn initial(
        &mut self,
        builder: &mut CircuitBuilder,
        collection_prefix: &[u8],
        root: &Digest,
        collection_suffix: &[u8],
        claims_json: &[u8],
    ) {
        let root = word_bytes(builder, root, 4);
        let elements = json_byte_array(builder, &root);
        let collection = PackedBytes::join(
            builder,
            vec![
                PackedBytes::constant(builder, collection_prefix),
                elements,
                PackedBytes::constant(builder, collection_suffix),
            ],
        );
        self.variable(builder, b"collection", collection);
        self.constant(builder, b"claims", claims_json);
    }

    /// serde_json encoding of a vector or fixed array of native Scalars.
    /// Each Scalar is represented as an array of 16 canonical bytes.
    pub fn object(&mut self, builder: &mut CircuitBuilder, label: &[u8], values: &[Extension]) {
        let values: Vec<_> = values
            .iter()
            .map(|value| {
                assert_eq!(value.len() * self.width, 16);
                let bytes = word_bytes(builder, value, self.width);
                json_byte_array(builder, &bytes)
            })
            .collect();
        self.variable(builder, label, json_array(builder, values));
    }

    pub fn scalar(&mut self, builder: &mut CircuitBuilder, label: &[u8], value: &Extension) {
        assert_eq!(value.len() * self.width, 16);
        let bytes = word_bytes(builder, value, self.width);
        self.state = self.hash_fixed(builder, label, &bytes, &self.state);
    }

    pub fn challenge(&mut self, builder: &mut CircuitBuilder, label: &[u8]) -> Extension {
        self.sample(builder, label, Acceptance::Uniform)
    }

    pub fn nonzero(&mut self, builder: &mut CircuitBuilder, label: &[u8]) -> Extension {
        self.sample(builder, label, Acceptance::Nonzero)
    }

    pub fn fold_challenge(&mut self, builder: &mut CircuitBuilder, packed_log: usize) -> Extension {
        self.sample(builder, b"eo-fold", Acceptance::Fold(packed_log.max(1)))
    }

    pub fn opening_context(&self, builder: &CircuitBuilder, block: usize) -> Vec<Wire> {
        let mut output = const_wires(builder, self.context_domain);
        output.extend(word_bytes(builder, &self.state, 4));
        output.extend(const_wires(builder, &(block as u64).to_le_bytes()));
        output
    }

    /// Fixed-length private byte string, framed like native Transcript::bytes.
    pub fn fixed(&mut self, builder: &mut CircuitBuilder, label: &[u8], data: &[Wire]) {
        self.state = self.hash_fixed(builder, label, data, &self.state);
    }

    pub fn digest(&self) -> Digest {
        self.state
    }

    fn prefix(&self, builder: &mut CircuitBuilder, label: &[u8], state: &Digest) -> Blake3 {
        let mut hash = Blake3::new(builder);
        let bytes = word_bytes(builder, state, 4);
        hash.absorb(builder, &bytes);
        hash.append_const(builder, &(label.len() as u64).to_le_bytes());
        hash.append_const(builder, label);
        hash
    }

    fn hash_fixed(
        &self,
        builder: &mut CircuitBuilder,
        label: &[u8],
        bytes: &[Wire],
        state: &Digest,
    ) -> Digest {
        let mut hash = self.prefix(builder, label, state);
        hash.append_const(builder, &(bytes.len() as u64).to_le_bytes());
        hash.absorb(builder, bytes);
        hash.finish(builder)
    }

    pub(crate) fn constant(&mut self, builder: &mut CircuitBuilder, label: &[u8], bytes: &[u8]) {
        let mut hash = self.prefix(builder, label, &self.state);
        hash.append_const(builder, &(bytes.len() as u64).to_le_bytes());
        hash.append_const(builder, bytes);
        self.state = hash.finish(builder);
    }

    fn variable(&mut self, builder: &mut CircuitBuilder, label: &[u8], data: PackedBytes) {
        let mut prefix = word_bytes(builder, &self.state, 4);
        prefix.extend(const_wires(builder, &(label.len() as u64).to_le_bytes()));
        prefix.extend(const_wires(builder, label));
        prefix.extend(word_bytes(builder, &[data.length], 8));
        let message = PackedBytes::fixed(builder, &prefix).concat(builder, data);
        self.state = variable_blake3(builder, message);
    }

    fn sample(
        &mut self,
        builder: &mut CircuitBuilder,
        label: &[u8],
        mode: Acceptance,
    ) -> Extension {
        let zero = builder.add_constant_64(0);
        let one = builder.add_constant_64(1);
        let yes = builder.add_constant_64(1 << 63);
        let modulus_wire = builder.add_constant_64(self.modulus);
        let degree = 16 / self.width;
        let mask = builder.add_constant_64(if self.width == 2 { 0xffff } else { 0x7fff_ffff });
        let mut chain_state = self.state;
        let mut chain_counter = self.counter;
        let mut selected_state = [zero; 8];
        let mut selected_counter = zero;
        let mut selected = vec![zero; degree];
        let mut found = zero;
        for _ in 0..CHALLENGE_ATTEMPTS {
            let counter_bytes = word_bytes(builder, &[chain_counter], 8);
            chain_state = self.hash_fixed(builder, label, &counter_bytes, &chain_state);
            let (next_counter, carry) = builder.iadd_cin_cout(chain_counter, one, zero);
            builder.assert_false("ParComm transcript counter overflow", carry);
            chain_counter = next_counter;
            let mut accepted = yes;
            let candidate: Vec<_> = (0..degree)
                .map(|limb| {
                    let offset = self.width * limb;
                    let word = chain_state[offset / 4];
                    let shifted = if offset % 4 == 0 {
                        word
                    } else {
                        builder.shr(word, 16)
                    };
                    let value = builder.band(shifted, mask);
                    accepted = builder.band(accepted, builder.icmp_ult(value, modulus_wire));
                    value
                })
                .collect();
            if !matches!(mode, Acceptance::Uniform) {
                let all_zero = candidate.iter().fold(yes, |acc, &value| {
                    builder.band(acc, builder.icmp_ult(value, one))
                });
                accepted = builder.band(accepted, builder.bxor(yes, all_zero));
            }
            if let Acceptance::Fold(log) = mode {
                let prime = PrimeField::new(builder, self.modulus);
                let nonresidue = if self.width == 2 { 17 } else { 3 };
                let minus_one = builder.add_constant_64(self.modulus - 1);
                // Rejected limbs could exceed p. Mask them before entering
                // modular arithmetic, which assumes canonical operands.
                let mut power: Vec<_> = candidate
                    .iter()
                    .map(|&limb| builder.select(accepted, limb, zero))
                    .collect();
                for i in 0..log {
                    let equals = power.iter().enumerate().fold(yes, |acc, (limb, &value)| {
                        let expected = if limb == 0 { minus_one } else { zero };
                        let equal = builder.icmp_ult(builder.bxor(value, expected), one);
                        builder.band(acc, equal)
                    });
                    accepted = builder.band(accepted, builder.bxor(yes, equals));
                    if i + 1 < log {
                        power = prime.ext_mul(&power, &power, nonresidue);
                    }
                }
            }
            let take = builder.band(accepted, builder.bxor(yes, found));
            for (previous, word) in selected_state.iter_mut().zip(chain_state) {
                *previous = builder.select(take, word, *previous);
            }
            selected_counter = builder.select(take, chain_counter, selected_counter);
            for (previous, word) in selected.iter_mut().zip(candidate) {
                *previous = builder.select(take, word, *previous);
            }
            found = builder.select(take, yes, found);
        }
        builder.assert_true("ParComm transcript rejection budget", found);
        self.state = selected_state;
        self.counter = selected_counter;
        selected
    }
}

#[derive(Clone, Copy)]
enum Acceptance {
    Uniform,
    Nonzero,
    Fold(usize),
}

fn const_wires(builder: &CircuitBuilder, bytes: &[u8]) -> Vec<Wire> {
    bytes
        .iter()
        .map(|&byte| builder.add_constant_64(byte.into()))
        .collect()
}

/// Little-endian words with a dynamic length. All backing bytes past that
/// length are zero, so two shifted strings can be concatenated by XOR.
struct PackedBytes {
    words: Vec<Wire>,
    length: Wire,
    minimum: usize,
    maximum: usize,
}

impl PackedBytes {
    fn constant(builder: &CircuitBuilder, bytes: &[u8]) -> Self {
        let words = bytes
            .chunks(8)
            .map(|chunk| {
                let mut word = [0; 8];
                word[..chunk.len()].copy_from_slice(chunk);
                builder.add_constant_64(u64::from_le_bytes(word))
            })
            .collect();
        Self {
            words,
            length: builder.add_constant_64(bytes.len() as u64),
            minimum: bytes.len(),
            maximum: bytes.len(),
        }
    }

    fn fixed(builder: &CircuitBuilder, bytes: &[Wire]) -> Self {
        let words = bytes
            .chunks(8)
            .map(|part| {
                let shifted: Vec<_> = part
                    .iter()
                    .enumerate()
                    .map(|(i, &byte)| {
                        if i == 0 {
                            byte
                        } else {
                            builder.shl(byte, (8 * i) as u32)
                        }
                    })
                    .collect();
                builder.bxor_multi(&shifted)
            })
            .collect();
        Self {
            words,
            length: builder.add_constant_64(bytes.len() as u64),
            minimum: bytes.len(),
            maximum: bytes.len(),
        }
    }

    fn concat(self, builder: &CircuitBuilder, right: Self) -> Self {
        let minimum = self.minimum + right.minimum;
        let maximum = self.maximum + right.maximum;
        let count = maximum.div_ceil(8);
        let zero = builder.add_constant_64(0);
        let mut shifted: Vec<_> = (0..count)
            .map(|i| shifted_word(builder, &right.words, i, self.minimum, zero))
            .collect();
        let travel = self.maximum - self.minimum;
        if travel > 0 {
            let lower_bound = builder.add_constant_64(self.minimum as u64);
            let (delta, _) = builder.isub_bin_bout(self.length, lower_bound, zero);
            for bit in 0..=travel.ilog2() {
                let enabled = builder.shl(delta, 63 - bit);
                shifted = shifted
                    .iter()
                    .enumerate()
                    .map(|(i, &word)| {
                        let shifted_word = shifted_word(builder, &shifted, i, 1usize << bit, zero);
                        builder.select(enabled, shifted_word, word)
                    })
                    .collect();
            }
        }
        for (part, prefix) in shifted.iter_mut().zip(self.words) {
            *part = builder.bxor(*part, prefix);
        }
        let length = if minimum == maximum {
            builder.add_constant_64(minimum as u64)
        } else {
            builder.iadd_cin_cout(self.length, right.length, zero).0
        };
        Self {
            words: shifted,
            length,
            minimum,
            maximum,
        }
    }

    fn join(builder: &CircuitBuilder, mut parts: Vec<Self>) -> Self {
        if parts.is_empty() {
            return Self::constant(builder, b"");
        }
        // Pair near-by parts rather than shifting an ever-growing prefix.
        while parts.len() > 1 {
            let mut next = Vec::with_capacity(parts.len().div_ceil(2));
            let mut level = parts.into_iter();
            while let Some(left) = level.next() {
                next.push(match level.next() {
                    Some(right) => left.concat(builder, right),
                    None => left,
                });
            }
            parts = next;
        }
        parts.pop().unwrap()
    }
}

fn shifted_word(
    builder: &CircuitBuilder,
    source: &[Wire],
    index: usize,
    bytes: usize,
    zero: Wire,
) -> Wire {
    let Some(index) = index.checked_sub(bytes / 8) else {
        return zero;
    };
    let word = source.get(index).copied().unwrap_or(zero);
    let bit = (bytes % 8) as u32 * 8;
    if bit == 0 {
        return word;
    }
    let high = builder.shl(word, bit);
    let low = match index.checked_sub(1).and_then(|i| source.get(i)) {
        Some(previous) => builder.shr(*previous, 64 - bit),
        None => zero,
    };
    builder.bxor(high, low)
}

fn json_byte_array(builder: &CircuitBuilder, bytes: &[Wire]) -> PackedBytes {
    let values = bytes
        .iter()
        .map(|&value| decimal_byte(builder, value))
        .collect();
    json_array(builder, values)
}

fn json_array(builder: &CircuitBuilder, values: Vec<PackedBytes>) -> PackedBytes {
    let mut parts = Vec::with_capacity(2 * values.len() + 2);
    parts.push(PackedBytes::constant(builder, b"["));
    for (i, value) in values.into_iter().enumerate() {
        if i != 0 {
            parts.push(PackedBytes::constant(builder, b","));
        }
        parts.push(value);
    }
    parts.push(PackedBytes::constant(builder, b"]"));
    PackedBytes::join(builder, parts)
}

fn decimal_byte(builder: &CircuitBuilder, byte: Wire) -> PackedBytes {
    let zero = builder.add_constant_64(0);
    let ten = builder.add_constant_64(10);
    let one_hundred = builder.add_constant_64(100);
    let ascii_zero = builder.add_constant_64(b'0'.into());
    let multiplier = builder.add_constant_64(205);
    // floor(205*x/2048) is floor(x/10) for the entire byte range.
    let (_, weighted) = builder.imul(byte, multiplier);
    let tens = builder.shr(weighted, 11);
    let (_, weighted) = builder.imul(tens, multiplier);
    let hundreds = builder.shr(weighted, 11);
    let (_, scaled_tens) = builder.imul(tens, ten);
    let (_, scaled_hundreds) = builder.imul(hundreds, ten);
    let units = builder.isub_bin_bout(byte, scaled_tens, zero).0;
    let tens = builder.isub_bin_bout(tens, scaled_hundreds, zero).0;
    let a = builder.bxor(ascii_zero, hundreds);
    let b = builder.bxor(ascii_zero, tens);
    let c = builder.bxor(ascii_zero, units);
    let two = builder.bxor(b, builder.shl(c, 8));
    let three = builder.bxor(a, builder.shl(two, 8));
    let short = builder.icmp_ult(byte, ten);
    let medium = builder.icmp_ult(byte, one_hundred);
    let word = builder.select(short, c, builder.select(medium, two, three));
    let one = builder.add_constant_64(1);
    let two = builder.add_constant_64(2);
    let three = builder.add_constant_64(3);
    let length = builder.select(short, one, builder.select(medium, two, three));
    PackedBytes {
        words: vec![word],
        length,
        minimum: 1,
        maximum: 3,
    }
}

/// Hash the private-length, zero-padded JSON encoding without disclosing
/// the number of chunks. Tree shape depends only on the public capacity.
/// Within each subtree an absent right child promotes the left child.
fn variable_blake3(builder: &mut CircuitBuilder, message: PackedBytes) -> Digest {
    assert!(message.maximum <= u32::MAX as usize);
    let c = |x: usize| builder.add_constant_64(x as u64);
    let zero = c(0);
    let low_mask = c(u32::MAX as usize);
    let iv = IV.map(|x| c(x as usize));
    let mut nodes = Vec::with_capacity(message.maximum.max(1).div_ceil(1024));
    for chunk in 0..message.maximum.max(1).div_ceil(1024) {
        let mut state = iv;
        let start = 1024 * chunk;
        let blocks = (message.maximum.max(1) - start).min(1024).div_ceil(64);
        for index in 0..blocks {
            let offset = start + 64 * index;
            let words = std::array::from_fn(|i| {
                let word = message.words.get(offset / 8 + i / 2).copied().unwrap_or(zero);
                if i % 2 == 0 { builder.band(word, low_mask) } else { builder.shr(word, 32) }
            });
            let active = if offset == 0 { None } else {
                Some(builder.icmp_ult(c(offset), message.length))
            };
            let last = builder.icmp_ult(message.length, c(offset + 65));
            let remaining = builder.isub_bin_bout(message.length, c(offset), zero).0;
            let len = builder.select(last, remaining, c(64));
            // Inactive rows are also constrained by M4. Never let an
            // underflowed subtraction enter a canonical 32-bit port.
            let len = active.map_or(len, |present| builder.select(present, len, zero));
            let base = if index == 0 { CHUNK_START } else { 0 };
            let normal = base | if index == 15 { CHUNK_END } else { 0 };
            let final_flags = base | CHUNK_END | if chunk == 0 { ROOT } else { 0 };
            let flags = builder.select(last, c(final_flags as usize), c(normal as usize));
            let next = blake3_compress(builder, state, words, c(chunk), len, flags);
            state = active.map_or(next, |present| std::array::from_fn(|i| {
                builder.select(present, next[i], state[i])
            }));
        }
        nodes.push(state);
    }
    let mut span = 1024;
    while nodes.len() > 1 {
        let mut next = Vec::with_capacity(nodes.len().div_ceil(2));
        for (index, pair) in nodes.chunks(2).enumerate() {
            if pair.len() == 1 {
                next.push(pair[0]);
                continue;
            }
            let present = builder.icmp_ult(c((2 * index + 1) * span), message.length);
            let flags = if index == 0 {
                builder.select(builder.icmp_ult(message.length, c(2 * span + 1)),
                    c((PARENT | ROOT) as usize), c(PARENT as usize))
            } else { c(PARENT as usize) };
            let block = std::array::from_fn(|i| pair[i / 8][i % 8]);
            let joined = blake3_compress(builder, iv, block, zero, c(64), flags);
            next.push(std::array::from_fn(|i| builder.select(present, joined[i], pair[0][i])));
        }
        nodes = next;
        span *= 2;
    }
    nodes[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::word::Word;
    use mikros_qafold::{FullPrime65521Ext8, ShortBaseField, koalabear::KoalaBearExt4};

    fn cpu_bytes(state: &mut [u8; 32], label: &[u8], bytes: &[u8]) {
        let mut hash = ProtocolHash::new();
        hash.update(*state);
        hash.update((label.len() as u64).to_le_bytes());
        hash.update(label);
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
        *state = hash.finalize().into();
    }

    fn cpu_challenge<F: ShortBaseField>(
        state: &mut [u8; 32],
        counter: &mut u64,
        label: &[u8],
        mode: Acceptance,
    ) -> F {
        for _ in 0..CHALLENGE_ATTEMPTS {
            cpu_bytes(state, label, &counter.to_le_bytes());
            *counter += 1;
            let Some(candidate) = F::from_uniform_bytes(&state[..16]) else {
                continue;
            };
            if !matches!(mode, Acceptance::Uniform) && candidate == F::zero() {
                continue;
            }
            if let Acceptance::Fold(log) = mode {
                let mut power = candidate;
                let mut valid = true;
                for _ in 0..log {
                    valid &= power != -F::one();
                    power *= power;
                }
                if !valid {
                    continue;
                }
            }
            return candidate;
        }
        panic!("reference rejection exceeded transcript budget");
    }

    fn check_field<F: ShortBaseField>(domain: &[u8]) {
        let modulus = F::MODULUS as u64;
        let width = if modulus == F65521 { 2 } else { 4 };
        // Exercise realistic const prefix and trailing fixed bytes.
        let mut prefix = br#"{"shapes":["#.to_vec();
        for i in 0..96 {
            if i != 0 {
                prefix.push(b',');
            }
            prefix.extend_from_slice(br#"{"rows":256,"cols":1024}"#);
        }
        prefix.extend_from_slice(br#"],"roots":["#);
        let suffix = b"]}";
        let claims = br#"[{"row":[[1,2,3]],"col":[],"value":[0]}]"#;
        let initial: [u8; 32] = ProtocolHash::digest(domain).into();
        let mut root = [0u8; 32];
        let mut counter = 0;
        let (mut state, batch) = (0..10_000u64)
            .find_map(|nonce| {
                root[0..8].copy_from_slice(&nonce.to_le_bytes());
                root[8..].copy_from_slice(&[0, 9, 10, 99, 100, 255].repeat(4));
                let mut collection = prefix.clone();
                collection.extend(serde_json::to_vec(&root).unwrap());
                collection.extend_from_slice(suffix);
                let mut state = initial;
                cpu_bytes(&mut state, b"collection", &collection);
                cpu_bytes(&mut state, b"claims", claims);
                counter = 0;
                let batch =
                    cpu_challenge::<F>(&mut state, &mut counter, b"batch", Acceptance::Uniform);
                (counter > 1).then_some((state, batch))
            })
            .unwrap();
        let pad = cpu_challenge::<F>(
            &mut state,
            &mut counter,
            b"padding-mix",
            Acceptance::Nonzero,
        );
        let scalar: Vec<[u8; 16]> = (0..3)
            .map(|j| {
                let mut encoded = [0; 16];
                for (i, bytes) in encoded.chunks_exact_mut(width).enumerate() {
                    let limb = (25_237 * j + 9139 * i + 53) as u64 % modulus;
                    bytes.copy_from_slice(&limb.to_le_bytes()[..width]);
                }
                encoded
            })
            .collect();
        cpu_bytes(
            &mut state,
            b"packed-positive",
            &serde_json::to_vec(&scalar).unwrap(),
        );
        let folded = cpu_challenge::<F>(&mut state, &mut counter, b"eo-fold", Acceptance::Fold(4));
        cpu_bytes(&mut state, b"terminal-value", &scalar[0]);

        let mut builder = CircuitBuilder::new();
        let root_wires = std::array::from_fn(|_| builder.add_witness());
        let mut assignments = Vec::new();
        let mut allocate = |values: &[u8; 16]| {
            values
                .chunks_exact(width)
                .map(|bytes| {
                    let wire = builder.add_witness();
                    let mut padded = [0; 8];
                    padded[..width].copy_from_slice(bytes);
                    assignments.push((wire, u64::from_le_bytes(padded)));
                    wire
                })
                .collect::<Extension>()
        };
        let scalar_wires: Vec<_> = scalar.iter().map(&mut allocate).collect();
        let expectations: Vec<_> = [batch, pad, folded]
            .into_iter()
            .map(|value| {
                let mut bytes = [0; 16];
                value.write_canonical_bytes(&mut bytes).unwrap();
                allocate(&bytes)
            })
            .collect();
        let mut transcript = Transcript::new(&mut builder, modulus).unwrap();
        transcript.initial(&mut builder, &prefix, &root_wires, suffix, claims);
        let actual_batch = transcript.challenge(&mut builder, b"batch");
        let actual_pad = transcript.nonzero(&mut builder, b"padding-mix");
        transcript.object(&mut builder, b"packed-positive", &scalar_wires);
        let actual_fold = transcript.fold_challenge(&mut builder, 4);
        transcript.scalar(&mut builder, b"terminal-value", &scalar_wires[0]);
        for (actual, expected) in [actual_batch, actual_pad, actual_fold]
            .iter()
            .zip(expectations)
        {
            for (&wire, expected) in actual.iter().zip(expected) {
                builder.assert_eq("ParComm transcript candidate", wire, expected);
            }
        }
        for (&wire, bytes) in transcript.state.iter().zip(state.chunks_exact(4)) {
            let expect =
                builder.add_constant_64(u32::from_le_bytes(bytes.try_into().unwrap()).into());
            builder.assert_eq("ParComm final transcript state", wire, expect);
        }
        let circuit = builder.build();
        let mut witness = circuit.new_witness_filler();
        for (wire, bytes) in root_wires.into_iter().zip(root.chunks_exact(4)) {
            witness[wire] = Word::from_u64(u32::from_le_bytes(bytes.try_into().unwrap()).into());
        }
        for (wire, value) in assignments {
            witness[wire] = Word::from_u64(value);
        }
        circuit.populate_wire_witness(&mut witness).unwrap();
        witness[scalar_wires[0][0]].0 ^= 1;
        assert!(circuit.populate_wire_witness(&mut witness).is_err());
    }

    #[test]
    fn json_transcript_matches_native_encoding_with_rejected_candidates() {
        check_field::<FullPrime65521Ext8>(b"parcomm-qafold/public/v1");
        check_field::<KoalaBearExt4>(b"parcomm-koalabear-i16/public/v1");
    }

    #[test]
    fn private_length_crosses_chunk_and_subtree_boundaries() {
        const MAX: usize = 3073;
        let mut builder = CircuitBuilder::new();
        let words: Vec<_> = (0..MAX.div_ceil(8)).map(|_| builder.add_witness()).collect();
        let length = builder.add_witness();
        let result = variable_blake3(&mut builder, PackedBytes {
            words: words.clone(), length, minimum: 0, maximum: MAX,
        });
        let expected = [(); 8].map(|_| builder.add_inout());
        for (wire, reference) in result.into_iter().zip(expected) {
            builder.assert_eq("BLAKE3 private length", wire, reference);
        }
        let circuit = builder.build();
        for len in [0, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 2049, 3072, MAX] {
            let mut data: Vec<_> = (0..len).map(|i| (i * 37 + i / 13) as u8).collect();
            let digest = ProtocolHash::digest(&data);
            data.resize(words.len() * 8, 0);
            let mut witness = circuit.new_witness_filler();
            witness[length] = Word::from_u64(len as u64);
            for (&word, bytes) in words.iter().zip(data.chunks_exact(8)) {
                witness[word] = Word::from_u64(u64::from_le_bytes(bytes.try_into().unwrap()));
            }
            for (wire, bytes) in expected.into_iter().zip(digest.chunks_exact(4)) {
                witness[wire] = Word::from_u64(u32::from_le_bytes(bytes.try_into().unwrap()).into());
            }
            circuit.populate_wire_witness(&mut witness).unwrap();
        }
    }

    #[test]
    fn variable_digest_handles_empty_and_full_blocks() {
        let mut builder = CircuitBuilder::new();
        let bytes: Vec<_> = (0..31).map(|_| builder.add_witness()).collect();
        let json = json_byte_array(&builder, &bytes);
        let digest = variable_blake3(&mut builder, json);
        let expected: Digest = std::array::from_fn(|_| builder.add_inout());
        for (wire, expected) in digest.into_iter().zip(expected) {
            builder.assert_eq("variable JSON digest", wire, expected);
        }
        let empty_input = PackedBytes::constant(&builder, b"");
        let empty_digest = variable_blake3(&mut builder, empty_input);
        let cpu_empty = ProtocolHash::digest(b"");
        for (wire, bytes) in empty_digest.into_iter().zip(cpu_empty.chunks_exact(4)) {
            let expected =
                builder.add_constant_64(u32::from_le_bytes(bytes.try_into().unwrap()).into());
            builder.assert_eq("empty digest", wire, expected);
        }
        let circuit = builder.build();
        for (first, count) in [(0, 0), (10, 1), (10, 2), (100, 31), (255, 31)] {
            let mut data = [0u8; 31];
            data[..count].fill(first);
            let digest = ProtocolHash::digest(serde_json::to_vec(&data).unwrap());
            let mut witness = circuit.new_witness_filler();
            for (&wire, byte) in bytes.iter().zip(data) {
                witness[wire] = Word::from_u64(byte.into());
            }
            for (wire, bytes) in expected.into_iter().zip(digest.chunks_exact(4)) {
                witness[wire] =
                    Word::from_u64(u32::from_le_bytes(bytes.try_into().unwrap()).into());
            }
            circuit.populate_wire_witness(&mut witness).unwrap();
        }
    }
}
