//! One outer proof of a private v4 ParComm opening. The public statement
//! belongs to the verifier. No native bytes or salts are verifier inputs.
use crate::{
    collection::{Collection, Run},
    zk_iop::Verifier,
};
use anyhow::{Result, ensure};
use binius_core::Word;
use mikros_qafold::{ProtocolHash, Digest};
use mikros_qafold::{FullPrime65521Ext8, koalabear::KoalaBearExt4};
use opening_gadgets::{
    hidden::Private,
    model_wire::{ModelField, ModelWitness},
};
pub use opening_gadgets::{
    hidden::{Expected, Prior, Salt},
    model_wire::{Claim, Commitment},
};
use std::time::{Duration, Instant};

// Never reinterpret a v1 statement or proof with a different circuit.
// Only mikros128/prepare.py installs the versioned packed-control headers.
const _: () = assert!(!opening_gadgets::PACKED_CONTROL_V8);
const PROTOCOL: (&str, &[u8; 8], &[u8]) = if cfg!(feature = "outer-grouped-products") {
    (
        "parcomm-matrix-outer-v7",
        b"PCB3V007",
        b"ParComm/M4/collection-v4/outer-matrix/v7",
    )
} else if cfg!(feature = "outer-paired-operations") {
    (
        "parcomm-matrix-outer-v6",
        b"PCB3V006",
        b"ParComm/M4/collection-v4/outer-matrix/v6",
    )
} else if cfg!(feature = "outer-projected-wiring") {
    (
        "parcomm-matrix-outer-v5",
        b"PCB3V005",
        b"ParComm/M4/collection-v4/outer-matrix/v5",
    )
} else if cfg!(feature = "outer-shared-projections") {
    (
        "parcomm-matrix-outer-v4",
        b"PCB3V004",
        b"ParComm/M4/collection-v4/outer-matrix/v4",
    )
} else if cfg!(feature = "outer-dot-blocks") {
    (
        "parcomm-matrix-outer-v3",
        b"PCB3V003",
        b"ParComm/M4/collection-v4/outer-matrix/v3",
    )
} else if cfg!(feature = "outer-folded-products") {
    (
        "parcomm-matrix-outer-v2",
        b"PCB3V002",
        b"ParComm/M4/collection-v4/outer-matrix/v2",
    )
} else {
    (
        "parcomm-matrix-outer-v1",
        b"PCB3V001",
        b"ParComm/M4/collection-v4/outer-matrix/v1",
    )
};
pub const BACKEND: &str = PROTOCOL.0;
/// BLAKE3 compression, extension multiplication, base-field addition.
pub const BATCH_LOGS: [u8; 3] = [14, 14, 16];
pub const DOT_BATCH_LOG: usize = 10;
const MAGIC: &[u8; 8] = PROTOCOL.1;
const HEADER: usize = 8 + 32 + 8;
// From v5 onward the masked projection precedes the argument.
// Reject an isolated y before allocating the statement-specific verifier.
const PROJECTION_BYTES: usize = if cfg!(feature = "outer-projected-wiring") {
    16
} else {
    0
};

pub struct Statement {
    prior: Prior,
    expected: Expected,
    binding: [u8; 32],
}

/// All fields stay on the prover. The native proof covers the collection,
/// packed EO, the Merkle opening and every terminal check.
pub struct Opening {
    pub commitment: Commitment,
    pub claims: Vec<Claim>,
    pub root_salt: Salt,
    pub shape_salt: Salt,
    pub point_salt: Salt,
    pub value_salt: Salt,
    pub proof: Vec<u8>,
}

pub struct Wrapped {
    /// Includes the outer frame. No additional proof file is required.
    pub run: Run,
    pub decode: Duration,
    pub compile: Duration,
    pub control_shards: usize,
    pub rounds: Vec<(usize, usize)>,
    pub operations: [usize; 3],
    pub batches: [usize; 3],
    pub dot_blocks: usize,
    pub dot_batches: usize,
    pub ports: [usize; 2],
}

/// Reusable verifier for one public statement. The witness builder, private
/// opening and all temporary circuit construction data are absent here.
pub struct OuterVerifier {
    binding: [u8; 32],
    words: [Word; 8],
    verifier: Verifier,
    pub compile: Duration,
    pub setup: Duration,
}

impl Statement {
    pub fn new(prior: Prior, expected: Expected) -> Result<Self> {
        prior.geometry()?;
        let mut h = ProtocolHash::new();
        h.update(PROTOCOL.2);
        h.update(MAGIC);
        h.update(BATCH_LOGS);
        if cfg!(feature = "outer-dot-blocks") {
            h.update([
                opening_gadgets::dispatch::DOT_TERMS as u8,
                DOT_BATCH_LOG as u8,
            ]);
        }
        if cfg!(feature = "outer-projected-wiring") {
            h.update([127, opening_gadgets::dispatch::AUX_PAIRS as u8]);
        }
        if cfg!(feature = "outer-paired-operations") {
            h.update([2, 32]); // Hash lanes per row and quotient width.
        }
        if cfg!(feature = "outer-grouped-products") {
            h.update([39, 4]); // F65521 radix bits and KoalaBear group size.
        }
        h.update(serde_json::to_vec(&(&prior, &expected))?);
        Ok(Self {
            prior,
            expected,
            binding: h.finalize().into(),
        })
    }

    fn circuit(&self) -> Result<Collection> {
        // The very same digest used for early rejection in the wire format
        // is observed by the M4 transcript before the joint opening.
        match self.prior.field {
            ModelField::F65521Ext8 => Collection::prepare_outer::<FullPrime65521Ext8>(
                &self.prior,
                &self.expected,
                self.binding,
            ),
            ModelField::KoalaBearExt4 => Collection::prepare_outer::<KoalaBearExt4>(
                &self.prior,
                &self.expected,
                self.binding,
            ),
        }
    }

    pub fn wrap(&self, opening: Opening) -> Result<Wrapped> {
        let start = Instant::now();
        let Opening {
            commitment,
            claims,
            root_salt,
            shape_salt,
            point_salt,
            value_salt,
            proof,
        } = opening;
        let (private, bound) = Private::bind(
            &self.prior,
            &commitment,
            &claims,
            &root_salt,
            [shape_salt, point_salt, value_salt],
        )?;
        ensure!(
            bound == self.expected,
            "private claims differ from expected commitments"
        );
        let witness =
            ModelWitness::decode(self.prior.field, &self.prior.geometry()?, &claims, &proof)?;
        let root = commitment.roots[0]; // Private::bind checks the unique native root.
        drop((commitment, claims, proof));
        let decode = start.elapsed();
        let start = Instant::now();
        let circuit = self.circuit()?;
        let compile = start.elapsed();
        let [hashes, products] = circuit.counts();
        let [hash_batches, product_batches] = circuit.batch_counts();
        let [sums, sum_batches] = circuit.sum_counts();
        let [dot_blocks, dot_batches] = circuit.dot_counts();
        let ports = circuit.port_counts();
        let rounds = circuit.rounds.clone();
        let control_shards = circuit.control_count();
        let mut run = match witness {
            ModelWitness::F65521(w) => circuit.prove_hidden(&private, &root, &root_salt, &w)?,
            ModelWitness::KoalaBear(w) => circuit.prove_hidden(&private, &root, &root_salt, &w)?,
        };
        let start = Instant::now();
        run.proof = encode(&self.binding, &run.proof)?;
        run.prove += start.elapsed();
        Ok(Wrapped {
            run,
            decode,
            compile,
            control_shards,
            rounds,
            operations: [hashes, products, sums],
            batches: [hash_batches, product_batches, sum_batches],
            dot_blocks,
            dot_batches,
            ports,
        })
    }

    /// Cheap early rejection only. Authentication requires OuterVerifier::verify.
    pub fn check_frame(&self, proof: &[u8]) -> Result<()> {
        check(&self.binding, proof)
    }

    pub fn verifier(&self) -> Result<OuterVerifier> {
        let start = Instant::now();
        let circuit = self.circuit()?;
        let compile = start.elapsed();
        let start = Instant::now();
        let (verifier, words) = circuit.into_verifier()?;
        Ok(OuterVerifier {
            binding: self.binding,
            words,
            verifier,
            compile,
            setup: start.elapsed(),
        })
    }
}

impl OuterVerifier {
    pub fn verify(&self, mut proof: Vec<u8>) -> Result<()> {
        check(&self.binding, &proof)?;
        proof.drain(..HEADER);
        self.verifier.verify_collection(&self.words, proof)
    }
}

fn encode(binding: &[u8; 32], body: &[u8]) -> Result<Vec<u8>> {
    ensure!(body.len() > PROJECTION_BYTES, "empty outer proof");
    let mut proof = Vec::with_capacity(HEADER + body.len());
    proof.extend_from_slice(MAGIC);
    proof.extend_from_slice(binding);
    proof.extend_from_slice(&u64::try_from(body.len())?.to_le_bytes());
    proof.extend_from_slice(body);
    Ok(proof)
}

fn check(binding: &[u8; 32], proof: &[u8]) -> Result<()> {
    ensure!(
        proof.len() > HEADER + PROJECTION_BYTES && proof.starts_with(MAGIC),
        "invalid outer proof format"
    );
    ensure!(&proof[8..40] == binding, "outer statement mismatch");
    let len = u64::from_le_bytes(proof[40..HEADER].try_into()?);
    ensure!(
        usize::try_from(len)? == proof.len() - HEADER,
        "incorrect outer proof length"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framing_binds_version_statement_and_exact_body_length() -> Result<()> {
        let binding = [7; 32];
        let valid = encode(&binding, &[7; PROJECTION_BYTES + 3])?;
        check(&binding, &valid)?;
        assert!(encode(&binding, &[]).is_err());
        assert!(encode(&binding, &[0; PROJECTION_BYTES]).is_err());
        let mut prefix_only = valid[..HEADER + PROJECTION_BYTES].to_vec();
        prefix_only[40..HEADER].copy_from_slice(&(PROJECTION_BYTES as u64).to_le_bytes());
        assert!(check(&binding, &prefix_only).is_err());
        assert!(check(&[0; 32], &valid).is_err());
        for end in 0..valid.len() {
            assert!(check(&binding, &valid[..end]).is_err());
        }
        for index in 0..HEADER {
            let mut forged = valid.clone();
            forged[index] ^= 1;
            assert!(check(&binding, &forged).is_err());
        }
        let mut appended = valid;
        appended.push(0);
        assert!(check(&binding, &appended).is_err());
        Ok(())
    }
}
