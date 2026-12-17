use binius_frontend::{CircuitBuilder, Wire};

use crate::field::{F65521, KOALA_BEAR, PrimeField};
use crate::hashes::{Blake3, Digest, word_bytes};

pub struct Transcript {
    hash: Blake3,
    counter: u64,
    width: usize,
}

impl Transcript {
    pub fn new(builder: &mut CircuitBuilder, width: usize) -> Self {
        let mut hash = Blake3::new(builder);
        hash.frame_const(builder, b"domain", b"brakefold/qafold-short-pcs/v2");
        Self {
            hash,
            counter: 0,
            width,
        }
    }

    pub fn public_bytes(&mut self, builder: &mut CircuitBuilder, label: &[u8], bytes: &[u8]) {
        self.hash.frame_const(builder, label, bytes);
    }

    pub fn bytes(&mut self, builder: &mut CircuitBuilder, label: &[u8], bytes: &[Wire]) {
        self.hash.frame(builder, label, bytes);
    }

    pub fn digest(&mut self, builder: &mut CircuitBuilder, label: &[u8], digest: &Digest) {
        let bytes = word_bytes(builder, digest, 4);
        self.hash.frame(builder, label, &bytes);
    }

    pub fn extension(&mut self, builder: &mut CircuitBuilder, label: &[u8], value: &[Wire]) {
        let bytes = word_bytes(builder, value, self.width);
        self.hash.frame(builder, label, &bytes);
    }

    pub fn extensions(&mut self, builder: &mut CircuitBuilder, label: &[u8], values: &[Vec<Wire>]) {
        self.public_bytes(builder, b"vector-label", label);
        self.public_bytes(
            builder,
            b"vector-length",
            &(values.len() as u64).to_le_bytes(),
        );
        for value in values {
            self.extension(builder, b"vector-element", value);
        }
    }

    fn derive(
        &self,
        builder: &mut CircuitBuilder,
        label: &[u8],
        coefficient: u64,
        attempt: u64,
    ) -> Digest {
        let mut hash = self.hash.clone();
        hash.frame_const(builder, b"challenge-label", label);
        hash.append_const(builder, &self.counter.to_le_bytes());
        hash.append_const(builder, &coefficient.to_le_bytes());
        hash.append_const(builder, &attempt.to_le_bytes());
        hash.finish(builder)
    }

    pub fn challenge_digest(&mut self, builder: &mut CircuitBuilder, label: &[u8]) -> Digest {
        let challenge = self.derive(builder, label, 0, 0);
        self.counter += 1;
        self.public_bytes(builder, b"digest-challenge-label", label);
        self.digest(builder, b"digest-challenge", &challenge);
        challenge
    }

    pub fn challenge(
        &mut self,
        builder: &mut CircuitBuilder,
        modulus: u64,
        degree: usize,
        label: &[u8],
    ) -> Vec<Wire> {
        let range = 1u128 << 64;
        let upper = (range - range % u128::from(modulus)) as u64;
        let value = (0..degree)
            .map(|coefficient| {
                let hash = self.derive(builder, label, coefficient as u64, 0);
                let word = builder.bxor(hash[0], builder.shl(hash[1], 32));
                let field = PrimeField::new(builder, modulus);
                // The fixed circuit accepts the attempt-zero subset of native openings.
                builder.assert_true("first coefficient sample accepted", field.lt(word, upper));
                field.reduce_word(word)
            })
            .collect::<Vec<_>>();
        self.counter += 1;
        self.public_bytes(builder, b"field-challenge-label", label);
        self.extension(builder, b"field-challenge", &value);
        value
    }

    /// Draw a native packed field symbol using the first accepted candidate.
    /// The fixed circuit rejects if all eight candidates are rejected.
    pub fn packed_challenge(
        &mut self,
        builder: &mut CircuitBuilder,
        modulus: u64,
        label: &[u8],
        require_nonzero: bool,
    ) -> Vec<Wire> {
        let (degree, limb_bits) = match modulus {
            F65521 => (8, 16),
            KOALA_BEAR => (4, 31),
            _ => panic!("unsupported packed field"),
        };
        assert_eq!(degree * self.width, 16);
        let zero = builder.add_constant_64(0);
        let yes = builder.add_constant_64(1 << 63);
        let mask = builder.add_constant_64((1 << limb_bits) - 1);
        let modulus_word = builder.add_constant_64(modulus);
        let one = builder.add_constant_64(1);
        let mut selected = vec![zero; degree];
        let mut found = zero;
        // Visit in reverse so an earlier valid candidate overwrites a later one.
        for attempt in (0..8).rev() {
            let hash = self.derive(builder, label, 0, attempt);
            let limbs: Vec<_> = (0..degree)
                .map(|index| {
                    let word = hash[index * self.width / 4];
                    let shift = (index * self.width % 4 * 8) as u32;
                    let limb = if shift == 0 {
                        word
                    } else {
                        builder.shr(word, shift)
                    };
                    builder.band(limb, mask)
                })
                .collect();
            let mut accepted = yes;
            let mut all_zero = yes;
            for &limb in &limbs {
                accepted = builder.band(accepted, builder.icmp_ult(limb, modulus_word));
                if require_nonzero {
                    all_zero = builder.band(all_zero, builder.icmp_ult(limb, one));
                }
            }
            if require_nonzero {
                accepted = builder.band(accepted, builder.bxor(yes, all_zero));
            }
            for (word, limb) in selected.iter_mut().zip(limbs) {
                *word = builder.select(accepted, limb, *word);
            }
            found = builder.select(accepted, yes, found);
        }
        builder.assert_true("a packed challenge candidate was accepted", found);
        self.counter += 1;
        self.public_bytes(builder, b"field-challenge-label", label);
        self.extension(builder, b"field-challenge", &selected);
        selected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::{verify::verify_constraints, word::Word};
    use mikros_qafold::{ProtocolHash, Digest as _};
    use mikros_qafold::{FullPrime65521Ext8, ShortBaseField, koalabear::KoalaBearExt4};

    fn frame(hash: &mut ProtocolHash, label: &[u8], data: &[u8]) {
        hash.update((label.len() as u64).to_le_bytes());
        hash.update(label);
        hash.update((data.len() as u64).to_le_bytes());
        hash.update(data);
    }

    fn sample<B: ShortBaseField>(
        hash: &ProtocolHash,
        label: &[u8],
        counter: u64,
        attempt: u64,
        nonzero: bool,
    ) -> Option<u128> {
        let mut derive = hash.clone();
        frame(&mut derive, b"challenge-label", label);
        derive.update(counter.to_le_bytes());
        derive.update(0u64.to_le_bytes());
        derive.update(attempt.to_le_bytes());
        let value = B::from_uniform_bytes(&derive.finalize())?.to_canonical_u128();
        (!nonzero || value != 0).then_some(value)
    }

    fn check_rejected_first_candidate<B: ShortBaseField>(width: usize) {
        let mut prefix = ProtocolHash::new();
        frame(&mut prefix, b"domain", b"brakefold/qafold-short-pcs/v2");
        let (nonce, mut prefix) = (0u64..10_000)
            .find_map(|nonce| {
                let mut hash = prefix.clone();
                frame(&mut hash, b"fixture", &nonce.to_le_bytes());
                sample::<B>(&hash, b"freivalds", 0, 0, false)
                    .is_none()
                    .then_some((nonce, hash))
            })
            .expect("test must cover a rejected first digest");
        let mut builder = CircuitBuilder::new();
        let nonce_wire = builder.add_witness();
        let mut transcript = Transcript::new(&mut builder, width);
        let bytes = word_bytes(&builder, &[nonce_wire], 8);
        transcript.hash.frame(&mut builder, b"fixture", &bytes);
        let modulus = B::MODULUS as u64;
        for (counter, (label, nonzero)) in
            [(b"freivalds".as_slice(), false), (b"litebullet-fold", true)]
                .into_iter()
                .enumerate()
        {
            let expected = (0..8)
                .find_map(|attempt| sample::<B>(&prefix, label, counter as u64, attempt, nonzero))
                .unwrap()
                .to_le_bytes();
            let actual = transcript.packed_challenge(&mut builder, modulus, label, nonzero);
            for (&wire, canonical) in actual.iter().zip(expected.chunks_exact(width)) {
                let mut word = [0; 8];
                word[..width].copy_from_slice(canonical);
                let expected_limb = builder.add_constant_64(u64::from_le_bytes(word));
                builder.assert_eq("native packed challenge", wire, expected_limb);
            }
            frame(&mut prefix, b"field-challenge-label", label);
            frame(&mut prefix, b"field-challenge", &expected);
        }
        let circuit = builder.build();
        let mut witness = circuit.new_witness_filler();
        witness[nonce_wire] = Word::from_u64(nonce);
        circuit.populate_wire_witness(&mut witness).unwrap();
        verify_constraints(circuit.constraint_system(), &witness.into_value_vec()).unwrap();
    }

    #[test]
    fn packed_challenge_uses_native_rejection_and_transcript_binding() {
        check_rejected_first_candidate::<FullPrime65521Ext8>(2);
        check_rejected_first_candidate::<KoalaBearExt4>(4);
    }
}
