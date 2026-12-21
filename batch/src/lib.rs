//! ParComm commitments and collective openings for matrix evaluation claims.
//!
//! Start with [`validity_protocol`] for the fixed-capacity Jolt/Dory protocol
//! in Section 6. [`matrix_collection::DenseMatrixBva`] stores the signed matrix
//! entries and [`section6_data::Section6PublicCapacity`] sets the public bounds.
//!
//! * [`validity_shape`] checks the persistent shape descriptors. The verifier
//!   can check them once at registration or with each opening.
//! * [`validity_point`] checks the compilation of claim points into a tensor
//!   basis vector (TBV). [`hidden_packed_eo`] reduces the inner product and
//!   [`validity_final`] checks the TBV evaluation at the resulting point.
//! * [`section6_claim_collection`] collects the deferred auxiliary claims for
//!   [`section6_final_opening`]. The dense witness has its own Dory opening.
//!
//! For the standalone Packed EO kernels see [`bucketed_ip`]. The SmartPC
//! collection protocol has a separate entry point in [`parcomm`].

// Fixed-capacity collections and openings.
pub mod matrix_collection;
pub mod model_bva;
pub mod section6_claim_collection;
pub mod section6_data;
pub mod section6_final_opening;
pub mod section6_values;
pub mod validity_final;
pub mod validity_point;
pub mod validity_protocol;
pub mod validity_shape;

// Packed EO, hidden relations, and Dory commitments.
pub mod bucketed_ip;
pub mod fiat_shamir;
pub mod hidden_logup;
pub mod hidden_logup_union;
pub mod hidden_packed_eo;
pub mod hidden_relation;
pub mod hidden_relation_batch;
pub mod hidden_row_product;
pub mod jolt_dory;
mod jolt_dory_adapter;
pub mod structured_column;

// SmartPC commitments and reductions.
pub mod batchpcs;
pub mod bva;
pub mod litebullet_eo;
pub mod mat_to_bva;
pub mod parcomm;
pub mod point_lookup;
pub mod tbv;
pub mod tbvproof;
pub mod virtualpcs;

// Input generation and vector operations.
pub mod test_data;
pub mod utils;
pub mod xi_rev;

pub const BUCKET_PAR_THRESHOLD: usize = (1 << 20) as usize;

pub use poly_commit::MyInt;
