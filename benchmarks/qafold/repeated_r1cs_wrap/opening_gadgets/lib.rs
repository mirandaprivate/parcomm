//! Compatibility layer for the single-level PCS and v3 ParComm circuits.
//! The shared gadget files and their original tests belong to binary_wrap.
//! The new driver uses the same equations with the pinned Binius64 API.
extern crate binius_circuits as upstream;
extern crate self as binius_circuits;
extern crate self as parcomm_qafold_binary_wrap;

// The historical helpers take references to the compression inputs and
// use a public G primitive. Both interfaces changed in Binius64.
mod blake2s {
    use binius_frontend::{CircuitBuilder, Wire};
    pub fn blake2s_compress(
        b: &CircuitBuilder,
        state: &[Wire; 8],
        block: &[Wire; 16],
        lo: Wire,
        hi: Wire,
        last: Wire,
    ) -> [Wire; 8] {
        if crate::dispatch::active() {
            return crate::dispatch::compress(b, state, block, lo, hi, last);
        }
        crate::upstream::blake2s::blake2s_compress(b, *state, *block, lo, hi, last)
    }
    pub fn g_function(
        builder: &CircuitBuilder,
        mut a: Wire,
        mut b: Wire,
        mut c: Wire,
        mut d: Wire,
        x: Wire,
        y: Wire,
    ) -> (Wire, Wire, Wire, Wire) {
        for (word, r1, r2) in [(x, 16, 12), (y, 8, 7)] {
            a = builder.iadd_32(builder.iadd_32(a, b), word);
            d = builder.rotr32(builder.bxor(a, d), r1);
            c = builder.iadd_32(c, d);
            b = builder.rotr32(builder.bxor(b, c), r2);
        }
        (a, b, c, d)
    }
}

#[rustfmt::skip]
#[path = "../../binary_wrap/src/circuit.rs"]
pub mod circuit;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/field.rs"]
pub mod raw_field;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/hash_batch.rs"]
mod raw_hash_batch;
pub mod field;
mod hash_batch;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/hashes.rs"]
pub mod hashes;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/pcs_algebra.rs"]
pub mod pcs_algebra;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/transcript.rs"]
pub mod transcript;

// Include the complete native v3 collection verifier, using its original
// transcript framing, packed EO, recursive opening and Decide checks.
#[rustfmt::skip]
#[path = "../../binary_wrap/src/collection_eo.rs"]
pub mod collection_eo;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/collection_transcript.rs"]
pub mod collection_transcript;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/interleaved.rs"]
pub mod interleaved;
pub mod model_collection {
    include!(concat!(env!("OUT_DIR"), "/model_collection.rs"));
}
#[rustfmt::skip]
#[path = "../../binary_wrap/src/model_decide.rs"]
pub mod model_decide;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/model_opening.rs"]
pub mod model_opening;
pub mod model_pcs {
    include!(concat!(env!("OUT_DIR"), "/model_pcs.rs"));
}
#[rustfmt::skip]
#[path = "../../binary_wrap/src/model_wire.rs"]
pub mod model_wire;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/sampler.rs"]
pub mod sampler;

pub mod dispatch;
pub mod hidden;
pub mod hidden_layout;
#[cfg(not(feature = "test-projections"))]
mod hidden_query;
#[cfg(feature = "test-projections")]
pub mod hidden_query;
#[cfg(feature = "test-projections")]
pub fn finalize_projection(
    builder: &binius_frontend::CircuitBuilder,
    digest: &[binius_frontend::Wire; 4],
) {
    dispatch::finalize(builder, digest, &[]);
}
