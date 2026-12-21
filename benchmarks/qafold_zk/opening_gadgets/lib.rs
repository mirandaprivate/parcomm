//! Compatibility layer for the single-level PCS and v3 ParComm circuits.
//! The raw verifier modules and fixtures live alongside the Section 6 circuits.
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
    pub use crate::upstream::blake3::{CHUNK_END, CHUNK_START, IV, PARENT, ROOT};
    use binius_frontend::{CircuitBuilder, Wire};

    pub fn blake3_compress(
        builder: &CircuitBuilder,
        state: [Wire; 8],
        block: [Wire; 16],
        counter: Wire,
        len: Wire,
        flags: Wire,
    ) -> [Wire; 8] {
        if crate::dispatch::active() {
            return crate::dispatch::compress(builder, &state, &block, counter, len, flags);
        }
        crate::compress_cv(builder, state, block, counter, len, flags)
    }
}

#[rustfmt::skip]
#[path = "raw/circuit.rs"]
pub mod circuit;
#[rustfmt::skip]
#[path = "raw/field.rs"]
pub mod raw_field;
#[rustfmt::skip]
mod hash_batch;
pub mod field;
#[rustfmt::skip]
#[path = "raw/hashes.rs"]
pub mod hashes;
#[rustfmt::skip]
#[path = "raw/pcs_algebra.rs"]
pub mod pcs_algebra;
#[rustfmt::skip]
#[path = "raw/transcript.rs"]
pub mod transcript;

// Include the complete native v3 collection verifier, using its original
// transcript framing, packed EO, recursive opening and Decide checks.
#[rustfmt::skip]
#[path = "raw/collection_eo.rs"]
pub mod collection_eo;
#[rustfmt::skip]
#[path = "raw/collection_transcript.rs"]
pub mod collection_transcript;
#[rustfmt::skip]
#[path = "raw/interleaved.rs"]
pub mod interleaved;
#[rustfmt::skip]
#[path = "raw/model_collection.rs"]
pub mod model_collection;
#[rustfmt::skip]
#[path = "raw/model_decide.rs"]
pub mod model_decide;
#[rustfmt::skip]
#[path = "raw/model_opening.rs"]
pub mod model_opening;
#[rustfmt::skip]
#[path = "raw/model_pcs.rs"]
pub mod model_pcs;
#[rustfmt::skip]
#[path = "raw/model_wire.rs"]
pub mod model_wire;
#[rustfmt::skip]
#[path = "raw/sampler.rs"]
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
#[cfg(feature = "section6")]
pub mod section6_shape;
pub const PACKED_CONTROL_V8: bool = cfg!(feature = "packed-control-v8");
pub mod hidden;
pub mod hidden_layout;
pub const OFFSET_SUFFIX: bool = cfg!(feature = "offset-suffix");
pub const SHARED_QUERY: bool = cfg!(feature = "shared-query");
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

#[cfg(feature = "test-projections")]
pub mod unshared_query;
