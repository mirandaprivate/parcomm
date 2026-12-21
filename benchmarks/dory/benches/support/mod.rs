//! Shared policy for the Section 6 Dory benchmark and example.
//! No bound is inferred from the witness, including in smoke runs.

use anyhow::{ensure, Context, Result};
use ark_std::rand::{rngs::OsRng, rngs::StdRng, SeedableRng};
use batch::{
    matrix_collection::DenseBvaDescriptor,
    model_bva::ModelPreset,
    section6_data::{Section6Layout, Section6PublicCapacity},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bounds {
    pub max_matrices: usize,
    pub max_buckets: usize,
    pub capacity_log: usize,
    pub point_width: usize,
}

impl Bounds {
    pub const SMOKE: Self = Self::new(8, 128, 12, 6);

    pub const fn new(
        max_matrices: usize,
        max_buckets: usize,
        capacity_log: usize,
        point_width: usize,
    ) -> Self {
        Self {
            max_matrices,
            max_buckets,
            capacity_log,
            point_width,
        }
    }

    pub fn for_model(preset: ModelPreset) -> Self {
        match preset {
            ModelPreset::Llama8bI8 | ModelPreset::Llama8bI16 => Self::new(512, 8192, 34, 18),
            ModelPreset::Llama70bI8 | ModelPreset::Llama70bI16 => Self::new(1024, 16384, 37, 18),
        }
    }

    pub fn capacity(self, bit_width: usize) -> Result<Section6PublicCapacity> {
        // Bound the Dory setup, row cover and 2^m lookup before any large allocation.
        // These are benchmark limits, not restrictions on the protocol API.
        ensure!(
            (1..=1 << 14).contains(&self.max_matrices),
            "--max-matrices must be in 1..=16384"
        );
        ensure!(
            (self.max_matrices..=1 << 18).contains(&self.max_buckets),
            "--max-buckets must be at least --max-matrices and at most 262144"
        );
        ensure!(
            (2..=37).contains(&self.capacity_log),
            "--capacity-log must be in 2..=37"
        );
        ensure!(
            (1..=18).contains(&self.point_width),
            "--point-width must be in 1..=18"
        );
        let logical_len = 1_usize
            .checked_shl(self.capacity_log as u32)
            .context("capacity exceeds the platform address space")?;
        Ok(Section6PublicCapacity::new(
            self.max_matrices,
            self.max_buckets,
            logical_len,
            self.point_width,
            self.max_matrices.max(2).next_power_of_two().ilog2() as usize,
            bit_width,
        )?)
    }

    pub fn report(self) {
        println!("max_matrices={}", self.max_matrices);
        println!("max_buckets={}", self.max_buckets);
        println!("capacity_log={}", self.capacity_log);
        println!("point_width={}", self.point_width);
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CapacityOptions {
    pub smoke: bool,
    pub max_matrices: Option<usize>,
    pub max_buckets: Option<usize>,
    pub capacity_log: Option<usize>,
    pub point_width: Option<usize>,
}

impl CapacityOptions {
    pub fn resolve(self, default: Bounds) -> Bounds {
        let base = if self.smoke { Bounds::SMOKE } else { default };
        Bounds {
            max_matrices: self.max_matrices.unwrap_or(base.max_matrices),
            max_buckets: self.max_buckets.unwrap_or(base.max_buckets),
            capacity_log: self.capacity_log.unwrap_or(base.capacity_log),
            point_width: self.point_width.unwrap_or(base.point_width),
        }
    }
}

pub fn checked_layout(
    descriptor: &DenseBvaDescriptor,
    capacity: &Section6PublicCapacity,
) -> Result<Section6Layout> {
    ensure!(
        descriptor.matrix_count() <= capacity.max_matrices,
        "input exceeds --max-matrices"
    );
    ensure!(
        descriptor.bucket_count() <= capacity.max_buckets,
        "input exceeds --max-buckets"
    );
    ensure!(
        descriptor.logical_len() <= capacity.logical_len,
        "input exceeds --capacity-log"
    );
    let max_side = 1_usize << capacity.point_width;
    ensure!(
        descriptor
            .matrix_shapes()
            .iter()
            .all(|&(rows, cols)| rows.max(cols) <= max_side),
        "input exceeds --point-width"
    );
    Ok(Section6Layout::from_descriptor_for_capacity(
        descriptor, capacity,
    )?)
}

/// Independent of the workload seed and of any public benchmark metadata.
pub fn prover_rng() -> Result<StdRng> {
    StdRng::from_rng(OsRng).context("obtain fresh prover randomness from the operating system")
}
