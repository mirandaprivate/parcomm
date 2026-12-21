// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

mod ntt_lookup;
mod prove;
pub mod prover;
pub mod sumcheck_round_messages;

pub use ntt_lookup::NTTLookup;
pub use prove::prove;

/// Select the outer prover kernels once per process. Level zero is the prior implementation.
pub fn m4_cpu_level() -> u8 {
	static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
	*LEVEL.get_or_init(|| {
		let level = std::env::var("PARCOMM_M4_LEVEL").unwrap_or_else(|_| "4".into());
		level.parse().ok().filter(|v| *v <= 4).expect("PARCOMM_M4_LEVEL must be 0..4")
	})
}
