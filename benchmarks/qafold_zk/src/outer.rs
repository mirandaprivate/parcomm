//! One outer proof of a private v4 ParComm opening. The public statement
//! belongs to the verifier. No native bytes or salts are verifier inputs.
use crate::collection::Run;
#[cfg(not(feature = "outer-single-packed"))]
use crate::{collection::Collection, zk_iop::Verifier};
#[cfg(feature = "outer-single-packed")]
use crate::{collection::single::Collection, native::Verifier};
const _: () =
    assert!(cfg!(feature = "outer-karatsuba") == opening_gadgets::hidden_layout::BINARY_AREAS);

const _: () = assert!(cfg!(feature = "outer-shared-query") == opening_gadgets::SHARED_QUERY);
#[cfg(all(feature = "outer-range-table", feature = "outer-shared-query"))]
compile_error!("v12 and v13 have distinct circuit schedules");
const _: () = assert!(cfg!(feature = "outer-offset-suffix") == opening_gadgets::OFFSET_SUFFIX);
use anyhow::{Result, ensure};
use binius_core::Word;
use mikros_qafold::{Digest, ProtocolHash};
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
const _: () = assert!(cfg!(feature = "outer-packed-control") == opening_gadgets::PACKED_CONTROL_V8);
const PROTOCOL: (&str, &[u8; 8], &[u8]) = if cfg!(feature = "outer-packed-guard") {
    (
        "parcomm-single-packed-v16",
        b"PCB3V016",
        b"ParComm/Binary/collection-v4/single-packed/v16",
    )
} else if cfg!(feature = "outer-blake3") {
    (
        "parcomm-single-packed-v15",
        b"PCB3V015",
        b"ParComm/Binary/collection-v4/single-packed/v15",
    )
} else if cfg!(feature = "outer-offset-suffix") {
    (
        "parcomm-single-packed-v14",
        b"PCB3V014",
        b"ParComm/Binary/collection-v4/single-packed/v14",
    )
} else if cfg!(feature = "outer-range-table") {
    (
        "parcomm-single-packed-v13",
        b"PCB3V013",
        b"ParComm/Binary/collection-v4/single-packed/v13",
    )
} else if cfg!(feature = "outer-shared-query") {
    (
        "parcomm-single-packed-v12",
        b"PCB3V012",
        b"ParComm/Binary/collection-v4/single-packed/v12",
    )
} else if cfg!(feature = "outer-karatsuba") {
    (
        "parcomm-single-packed-v11",
        b"PCB3V011",
        b"ParComm/Binary/collection-v4/single-packed/v11",
    )
} else if cfg!(feature = "outer-single-packed") {
    (
        "parcomm-single-packed-v10",
        b"PCB3V010",
        b"ParComm/Binary/collection-v4/single-packed/v10",
    )
} else if cfg!(feature = "outer-packed-sums") {
    (
        "parcomm-matrix-outer-v9",
        b"PCB3V009",
        b"ParComm/M4/collection-v4/outer-matrix/v9",
    )
} else if cfg!(feature = "outer-packed-control") {
    (
        "parcomm-matrix-outer-v8",
        b"PCB3V008",
        b"ParComm/M4/collection-v4/outer-matrix/v8",
    )
} else if cfg!(feature = "outer-grouped-products") {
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
pub const BATCH_LOGS: [u8; 3] = if cfg!(feature = "outer-single-packed") {
    [0; 3]
} else {
    [14, 14, 16]
};
pub const DOT_BATCH_LOG: usize = 10;
const MAGIC: &[u8; 8] = PROTOCOL.1;
const HEADER: usize = 8 + 32 + 8;
// From v5 onward the masked projection precedes the argument.
// Reject an isolated y before allocating the statement-specific verifier.
const PROJECTION_BYTES: usize =
    if cfg!(feature = "outer-projected-wiring") && !cfg!(feature = "outer-single-packed") {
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
        if cfg!(feature = "outer-karatsuba") {
            // v11 arithmetic and, optionally, the v12 shared prefix table and two dot blocks.
            h.update([
                2u8,
                64,
                opening_gadgets::dispatch::DOT_TERMS as u8,
                43,
                9,
                11,
                4,
                1,
            ]);
            if cfg!(feature = "outer-shared-query") {
                h.update([1u8, 2]);
            }
            if cfg!(feature = "outer-range-table") {
                h.update([64u8, 16, 32, 1]);
            }
            // Four-bit windows, eight strips of area per slot, predecessor selection.
            if cfg!(feature = "outer-offset-suffix") {
                h.update([4u8, 3, 1]);
            }
            // BLAKE3-256 for Merkle and Fiat-Shamir, 32-byte digests.
            if cfg!(feature = "outer-blake3") {
                h.update([3u8, 3, 32]);
            }
            // One canonicality constraint for each pair of 32-bit ports.
            if cfg!(feature = "outer-packed-guard") {
                h.update([35u8, 2]);
            }
        } else if cfg!(feature = "outer-single-packed") {
            // BLAKE3 lanes, sum lanes, dot length, radix bits, coefficient group.
            h.update([2u8, 64, opening_gadgets::dispatch::DOT_TERMS as u8, 39, 4]);
        } else {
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
