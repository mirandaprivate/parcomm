//! Compatibility layer for the single-level PCS and v3 ParComm circuits.
//! The shared gadget files and their original tests belong to binary_wrap.
//! The new driver uses the same equations with the pinned Binius64 API.
extern crate binius_circuits as upstream;
extern crate self as binius_circuits;
extern crate self as parcomm_qafold_binary_wrap;

/// The upstream single-compression circuit packs intermediate round data
/// above the low 32-bit digest. Keep those bits out of hash chains and M4.
pub fn compress_cv(
    builder: &binius_frontend::CircuitBuilder,
    state: [binius_frontend::Wire; 8],
    block: [binius_frontend::Wire; 16],
    counter: binius_frontend::Wire,
    len: binius_frontend::Wire,
    flags: binius_frontend::Wire,
) -> [binius_frontend::Wire; 8] {
    let mask = builder.add_constant_64(u32::MAX.into());
    upstream::blake3::blake3_compress(builder, state, block, counter, len, flags)
        .map(|word| builder.band(word, mask))
}

// Route every compression through the same M4 port capture. One u32
// counter covers up to 2^32 chunks. The circuit rejects larger messages.
mod blake3 {
    pub use crate::upstream::blake3::{IV, CHUNK_START, CHUNK_END, PARENT, ROOT};
    use binius_frontend::{CircuitBuilder, Wire};

    pub fn blake3_compress(
        builder: &CircuitBuilder, state: [Wire; 8], block: [Wire; 16],
        counter: Wire, len: Wire, flags: Wire,
    ) -> [Wire; 8] {
        if crate::dispatch::active() {
            return crate::dispatch::compress(builder, &state, &block, counter, len, flags);
        }
        crate::compress_cv(builder, state, block, counter, len, flags)
    }
}

#[rustfmt::skip]
#[path = "../../binary_wrap/src/circuit.rs"]
pub mod circuit;
#[rustfmt::skip]
#[path = "../../binary_wrap/src/field.rs"]
pub mod raw_field;
#[rustfmt::skip]
#[path = "hash_batch.rs"]
mod hash_batch;
pub mod field;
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
#[cfg(feature = "section6")]
pub mod section6;
#[cfg(feature = "section6")]
mod section6_aux;
#[cfg(feature = "section6")]
mod section6_gkr;
#[cfg(feature = "section6")]
mod section6_relation;
pub const PACKED_CONTROL_V8: bool = cfg!(feature = "packed-control-v8");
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
