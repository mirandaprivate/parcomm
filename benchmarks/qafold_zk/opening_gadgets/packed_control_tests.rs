//! Compile the production projection with its private unit tests in isolation.
//! The shared binary_wrap library tests target the archived Binius verifier.
pub use opening_gadgets::{collection_eo, field, hidden_layout, model_opening, pcs_algebra};

#[allow(dead_code)]
mod hidden_query;
