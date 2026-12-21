//! Persistent shape-descriptor commitments `(C_S, C_D, C_D')` and their
//! fixed-capacity validity reduction.
//!
//! At commit time the prover commits three fixed-capacity matrices on the
//! shared auxiliary grid (whose dimensions depend solely on
//! [`Section6PublicCapacity`]):
//!
//! * `C_S`: `[active_mat | is_last_mat | mu | nu]` (`cover x 4`),
//! * `C_D`: `[active_bucket | is_last_bucket | D_eta | D_Z]` (`cover x (2 + q + 2m)`),
//! * `C_D'`: `[D_eta' | D_Z' | k]` (`cover x (ell + 2m + 1)`).
//!
//! Only after `(capacity, C_S, C_D, C_D')` are fixed does the Fiat--Shamir
//! transcript derive `(theta, vartheta, omega, shift_alpha, shift_gamma)`.
//! The shape-validity reduction then commits one auxiliary matrix
//! `[Pi'_eta | Pi'_Q | W_theta | W_vartheta | w_z | offset_s]` and proves:
//!
//! * one batched identity reduction over the row cover enforcing Booleanity,
//!   first-row and capacity bounds, inactive-row zeroing, source and BVA mask
//!   alignment (`D_eta o D_Z = 0`, `D_eta' o D_Z' = 0`), ones-prefixes,
//!   exact row-weight equality `w_z = sum D_Z = sum D_Z'`, offset bit decoding
//!   `offset_s = sum 2^h D_eta'[h]`, and the `Pi'_eta` / `Pi'_Q` prefix chains;
//! * one degree-3 shift sumcheck enforcing prefix monotonicity for
//!   `(active_mat, is_last_mat)` and `(active_bucket, is_last_bucket)` plus
//!   contiguous aligned BVA offsets `(1 - is_last_bucket)(s + k) = s_next`
//!   (which implies `k_j | s_j` and `K = s_T + k_T <= K_hat` with no wraparound);
//! * one degree-5 power-grid coverage sumcheck certifying exact disjoint
//!   partitions of `[0, mu_tau) x [0, nu_tau)` and `1 <= tau_j <= t`;
//! * three 3-tuple lookup families appended to the opening's single joint LogUp:
//!   `(active_mat, mu, W_theta)`, `(active_mat, nu, W_vartheta)`, and
//!   `(active_bucket, w_z, k)`.

use std::fmt::{Display, Formatter};

use ark_bn254::Fr;
use ark_ff::{Field, One, PrimeField, Zero};
use ark_std::rand::RngCore;
use jolt_dory::DoryCommitment;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    hidden_logup::{HiddenLogUpError, MixedLogUpColumn, MixedLogUpColumnStatement},
    hidden_logup_union::{HiddenLogUpUnionProverFamilyData, HiddenLogUpUnionVerifierFamilyData},
    hidden_relation::{
        prove_hidden_sum_relation_deferred_with_public,
        verify_hidden_sum_relation_deferred_with_public, HiddenRelationError,
        HiddenRelationProverOpening, HiddenRelationReductionProof, HiddenRelationTable,
        HiddenRelationTableStatement, HiddenRelationVerifierOpening, OwnedPublicColumn,
        PublicRelationTable, RelationExpression,
    },
    hidden_relation_batch::{
        deduplicate_prover_hidden_tables, deduplicate_verifier_hidden_tables,
        prove_hidden_relations_batch_deferred, verify_hidden_relations_batch_deferred,
        HiddenRelationBatchProverItem, HiddenRelationBatchReductionProof,
        HiddenRelationBatchVerifierItem,
    },
    jolt_dory::{CommittedDoryFieldVector, DoryProverParameters, DoryVerifierParameters},
    matrix_collection::DenseBvaDescriptor,
    section6_data::{
        field_from_usize, PrivateShapeMetadata, Section6DataError, Section6DerivedMasks,
        Section6Layout, Section6PublicCapacity, Section6ShapeMasks,
    },
    section6_final_opening::{
        commit_section6_owned_field_matrix_on_grid_zk, Section6DoryGrid, Section6FinalOpeningError,
    },
    structured_column::{ColumnPattern, ColumnSegment, StructuredColumn, StructuredColumnError},
};

const SHAPE_DOMAIN: &[u8] = b"parcomm-shape-commit-v2";

/// Column indices inside persistent `C_S = [active_mat | is_last_mat | mu | nu]`.
pub struct ShapeDimsColumns;

impl ShapeDimsColumns {
    pub const ACTIVE_MAT: usize = 0;
    pub const IS_LAST_MAT: usize = 1;
    pub const MU: usize = 2;
    pub const NU: usize = 3;
    pub const LOGICAL_COLS: usize = 4;
    pub const PADDED_COLS: usize = 4;
}

/// Verifier-visible persistent shape statement `C_shape = (C_S, C_D, C_D')`.
///
/// Every dimension field is derived solely from [`Section6PublicCapacity`];
/// no realized matrix count, bucket count, occupied length, or bucket size is
/// exposed.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ShapeCommitStatement {
    /// `C_S`: commitment to `[active_mat | is_last_mat | mu | nu]`.
    pub dims_commitment: DoryCommitment,
    /// `C_D`: commitment to `[active_bucket | is_last_bucket | D_eta | D_Z]`.
    pub mask_commitment: DoryCommitment,
    /// `C_D'`: commitment to `[D_eta' | D_Z' | k]`.
    pub derived_commitment: DoryCommitment,
    /// Shared power-of-two row cover derived from public capacities.
    pub padded_rows: usize,
    /// Width `q = 2m + d` of `D_eta`.
    pub eta_width: usize,
    /// Width `2m` of `D_Z` and `D_Z'`.
    pub pair_width: usize,
    /// Width `ell = log_2(K_hat)` of `D_eta'`.
    pub offset_width: usize,
}

impl ShapeCommitStatement {
    pub fn mask_logical_cols(&self) -> usize {
        2 + self.eta_width + self.pair_width
    }

    pub fn mask_padded_cols(&self) -> usize {
        self.mask_logical_cols().next_power_of_two()
    }

    pub fn derived_logical_cols(&self) -> usize {
        self.offset_width + self.pair_width + 1
    }

    pub fn derived_padded_cols(&self) -> usize {
        self.derived_logical_cols().next_power_of_two()
    }

    pub fn validate(&self, capacity: &Section6PublicCapacity) -> Result<(), Section6DataError> {
        capacity.validate()?;
        if self.padded_rows != capacity.row_cover()?
            || self.eta_width != capacity.eta_width()
            || self.pair_width != capacity.pair_width()
            || self.offset_width != capacity.offset_width()
        {
            return Err(Section6DataError::InvalidLayout(
                "shape statement does not match the public capacity".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn dims_column(&self, column: usize) -> HiddenRelationTableStatement<'_> {
        HiddenRelationTableStatement::matrix_column(
            &self.dims_commitment,
            self.padded_rows,
            ShapeDimsColumns::LOGICAL_COLS,
            ShapeDimsColumns::PADDED_COLS,
            column,
        )
    }

    pub fn active_mat_column(&self) -> HiddenRelationTableStatement<'_> {
        self.dims_column(ShapeDimsColumns::ACTIVE_MAT)
    }

    pub fn is_last_mat_column(&self) -> HiddenRelationTableStatement<'_> {
        self.dims_column(ShapeDimsColumns::IS_LAST_MAT)
    }

    pub fn mu_column(&self) -> HiddenRelationTableStatement<'_> {
        self.dims_column(ShapeDimsColumns::MU)
    }

    pub fn nu_column(&self) -> HiddenRelationTableStatement<'_> {
        self.dims_column(ShapeDimsColumns::NU)
    }

    /// One column of `C_D`: `0` = `active_bucket`, `1` = `is_last_bucket`,
    /// `[2, 2 + q)` = `D_eta`, `[2 + q, 2 + q + 2m)` = `D_Z`.
    pub fn mask_column(&self, column: usize) -> HiddenRelationTableStatement<'_> {
        HiddenRelationTableStatement::matrix_column(
            &self.mask_commitment,
            self.padded_rows,
            self.mask_logical_cols(),
            self.mask_padded_cols(),
            column,
        )
    }

    pub fn active_bucket_column(&self) -> HiddenRelationTableStatement<'_> {
        self.mask_column(0)
    }

    pub fn is_last_bucket_column(&self) -> HiddenRelationTableStatement<'_> {
        self.mask_column(1)
    }

    pub fn d_eta_column(&self, coordinate: usize) -> HiddenRelationTableStatement<'_> {
        self.mask_column(2 + coordinate)
    }

    pub fn d_z_column(&self, coordinate: usize) -> HiddenRelationTableStatement<'_> {
        self.mask_column(2 + self.eta_width + coordinate)
    }

    /// One column of `C_D'`: `[0, ell)` = `D_eta'`, `[ell, ell + 2m)` = `D_Z'`,
    /// `ell + 2m` = `k`.
    pub fn derived_column(&self, column: usize) -> HiddenRelationTableStatement<'_> {
        HiddenRelationTableStatement::matrix_column(
            &self.derived_commitment,
            self.padded_rows,
            self.derived_logical_cols(),
            self.derived_padded_cols(),
            column,
        )
    }

    pub fn d_eta_prime_column(&self, coordinate: usize) -> HiddenRelationTableStatement<'_> {
        self.derived_column(coordinate)
    }

    pub fn d_z_prime_column(&self, coordinate: usize) -> HiddenRelationTableStatement<'_> {
        self.derived_column(self.offset_width + coordinate)
    }

    pub fn bucket_size_column(&self) -> HiddenRelationTableStatement<'_> {
        self.derived_column(self.offset_width + self.pair_width)
    }
}

/// Prover-only persistent committed shape state.
pub struct CommittedShapeMasks {
    capacity: Section6PublicCapacity,
    layout: Section6Layout,
    metadata: PrivateShapeMetadata,
    masks: Section6ShapeMasks,
    derived_masks: Section6DerivedMasks,
    /// Canonical padded dimensions `(mu_tilde, nu_tilde)` of every active matrix.
    matrix_dims: Vec<(usize, usize)>,
    statement: ShapeCommitStatement,
    dims_columns: Vec<CommittedDoryFieldVector>,
    mask_columns: Vec<CommittedDoryFieldVector>,
    derived_columns: Vec<CommittedDoryFieldVector>,
}

impl CommittedShapeMasks {
    pub fn capacity(&self) -> &Section6PublicCapacity {
        &self.capacity
    }

    pub fn layout(&self) -> &Section6Layout {
        &self.layout
    }

    pub fn metadata(&self) -> &PrivateShapeMetadata {
        &self.metadata
    }

    pub fn masks(&self) -> &Section6ShapeMasks {
        &self.masks
    }

    pub fn derived_masks(&self) -> &Section6DerivedMasks {
        &self.derived_masks
    }

    pub fn matrix_dims(&self) -> &[(usize, usize)] {
        &self.matrix_dims
    }

    pub fn statement(&self) -> &ShapeCommitStatement {
        &self.statement
    }

    fn column_table(
        columns: &[CommittedDoryFieldVector],
        column: usize,
    ) -> Option<HiddenRelationTable<'_>> {
        let committed = columns.get(column)?;
        Some(HiddenRelationTable {
            values: committed.matrix_column_values()?,
            committed,
        })
    }

    pub fn dims_table(&self, column: usize) -> Option<HiddenRelationTable<'_>> {
        Self::column_table(&self.dims_columns, column)
    }

    pub fn active_mat_table(&self) -> Option<HiddenRelationTable<'_>> {
        self.dims_table(ShapeDimsColumns::ACTIVE_MAT)
    }

    pub fn is_last_mat_table(&self) -> Option<HiddenRelationTable<'_>> {
        self.dims_table(ShapeDimsColumns::IS_LAST_MAT)
    }

    pub fn mu_table(&self) -> Option<HiddenRelationTable<'_>> {
        self.dims_table(ShapeDimsColumns::MU)
    }

    pub fn nu_table(&self) -> Option<HiddenRelationTable<'_>> {
        self.dims_table(ShapeDimsColumns::NU)
    }

    pub fn mask_table(&self, column: usize) -> Option<HiddenRelationTable<'_>> {
        Self::column_table(&self.mask_columns, column)
    }

    pub fn active_bucket_table(&self) -> Option<HiddenRelationTable<'_>> {
        self.mask_table(0)
    }

    pub fn is_last_bucket_table(&self) -> Option<HiddenRelationTable<'_>> {
        self.mask_table(1)
    }

    pub fn d_eta_table(&self, coordinate: usize) -> Option<HiddenRelationTable<'_>> {
        self.mask_table(2 + coordinate)
    }

    pub fn d_z_table(&self, coordinate: usize) -> Option<HiddenRelationTable<'_>> {
        self.mask_table(2 + self.capacity.eta_width() + coordinate)
    }

    pub fn derived_table(&self, column: usize) -> Option<HiddenRelationTable<'_>> {
        Self::column_table(&self.derived_columns, column)
    }

    pub fn d_eta_prime_table(&self, coordinate: usize) -> Option<HiddenRelationTable<'_>> {
        self.derived_table(coordinate)
    }

    pub fn d_z_prime_table(&self, coordinate: usize) -> Option<HiddenRelationTable<'_>> {
        self.derived_table(self.capacity.offset_width() + coordinate)
    }

    pub fn bucket_size_table(&self) -> Option<HiddenRelationTable<'_>> {
        self.derived_table(self.capacity.offset_width() + self.capacity.pair_width())
    }
}

/// Serializable shape-validity reduction with no lookup or PCS opening.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ShapeValidityProof {
    /// Commitment to `[Pi'_eta | Pi'_Q | W_theta | W_vartheta | w_z | offset_s]`.
    pub aux_commitment: DoryCommitment,
    pub identity: HiddenRelationBatchReductionProof,
    pub shift: HiddenRelationReductionProof,
    pub coverage: HiddenRelationReductionProof,
}

impl ShapeValidityProof {
    /// The shape reduction contributes no standalone physical Dory proof.
    pub fn physical_dory_proof_count(&self) -> usize {
        0
    }
}

/// Prover-side shape relation claims retained for the shared terminal batch.
pub struct ShapeValidityProverOpenings<'a> {
    pub identity: HiddenRelationProverOpening<'a>,
    pub shift: HiddenRelationProverOpening<'a>,
    pub coverage: HiddenRelationProverOpening<'a>,
}

/// Verifier-side shape relation claims retained for the shared terminal batch.
pub struct ShapeValidityVerifierOpenings<'a> {
    pub identity: HiddenRelationVerifierOpening<'a>,
    pub shift: HiddenRelationVerifierOpening<'a>,
    pub coverage: HiddenRelationVerifierOpening<'a>,
}

#[derive(Debug)]
pub enum ShapeValidityError {
    Data(Section6DataError),
    Relation(HiddenRelationError),
    LogUp(HiddenLogUpError),
    Opening(Section6FinalOpeningError),
    Encoding(String),
    ProofShape,
}

impl Display for ShapeValidityError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Data(error) => Display::fmt(error, formatter),
            Self::Relation(error) => Display::fmt(error, formatter),
            Self::LogUp(error) => Display::fmt(error, formatter),
            Self::Opening(error) => Display::fmt(error, formatter),
            Self::Encoding(message) => write!(formatter, "encoding failure: {message}"),
            Self::ProofShape => formatter.write_str("invalid shape validity proof"),
        }
    }
}

impl std::error::Error for ShapeValidityError {}

impl From<Section6DataError> for ShapeValidityError {
    fn from(error: Section6DataError) -> Self {
        Self::Data(error)
    }
}

impl From<HiddenRelationError> for ShapeValidityError {
    fn from(error: HiddenRelationError) -> Self {
        Self::Relation(error)
    }
}

impl From<HiddenLogUpError> for ShapeValidityError {
    fn from(error: HiddenLogUpError) -> Self {
        Self::LogUp(error)
    }
}

impl From<Section6FinalOpeningError> for ShapeValidityError {
    fn from(error: Section6FinalOpeningError) -> Self {
        Self::Opening(error)
    }
}

/// Commit `(C_S, C_D, C_D')` on the shared auxiliary grid under `capacity`.
pub fn commit_shape_masks_with_capacity_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    capacity: Section6PublicCapacity,
    layout: Section6Layout,
    metadata: PrivateShapeMetadata,
    matrix_dims: Vec<(usize, usize)>,
) -> Result<CommittedShapeMasks, ShapeValidityError> {
    layout.validate_against_capacity(&capacity)?;
    let masks = Section6ShapeMasks::from_metadata(&layout, &metadata)?;
    let derived_masks =
        Section6DerivedMasks::from_layout_with_offset_width(&layout, capacity.offset_width())?;
    commit_shape_tables_internal(
        parameters,
        grid,
        capacity,
        layout,
        metadata,
        masks,
        derived_masks,
        matrix_dims,
    )
}

#[allow(clippy::too_many_arguments)]
fn commit_shape_tables_internal(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    capacity: Section6PublicCapacity,
    layout: Section6Layout,
    metadata: PrivateShapeMetadata,
    masks: Section6ShapeMasks,
    derived_masks: Section6DerivedMasks,
    matrix_dims: Vec<(usize, usize)>,
) -> Result<CommittedShapeMasks, ShapeValidityError> {
    if matrix_dims.len() != layout.matrix_count {
        return Err(ShapeValidityError::Data(
            Section6DataError::InvalidMetadata(format!(
                "expected {} matrix dimension pairs, got {}",
                layout.matrix_count,
                matrix_dims.len()
            )),
        ));
    }
    let side = 1_usize << capacity.point_log();
    for (index, &(mu, nu)) in matrix_dims.iter().enumerate() {
        if mu == 0 || nu == 0 || mu > side || nu > side {
            return Err(ShapeValidityError::Data(
                Section6DataError::InvalidMetadata(format!(
                    "matrix {index} dimensions ({mu}, {nu}) exceed the 2^m bound {side}"
                )),
            ));
        }
    }

    let mat_count = layout.matrix_count;
    let bucket_count = layout.bucket_count;
    let cover = capacity.row_cover()?;
    let eta_width = capacity.eta_width();
    let pair_width = capacity.pair_width();
    let offset_width = capacity.offset_width();

    // C_S: [active_mat | is_last_mat | mu | nu] (cover x 4).
    let dims_len = cover
        .checked_mul(ShapeDimsColumns::PADDED_COLS)
        .ok_or(ShapeValidityError::Data(Section6DataError::LengthOverflow))?;
    let mut dims_values = vec![Fr::zero(); dims_len];
    for i in 0..mat_count {
        dims_values[ShapeDimsColumns::ACTIVE_MAT * cover + i] = Fr::one();
        dims_values[ShapeDimsColumns::MU * cover + i] = field_from_usize(matrix_dims[i].0);
        dims_values[ShapeDimsColumns::NU * cover + i] = field_from_usize(matrix_dims[i].1);
    }
    dims_values[ShapeDimsColumns::IS_LAST_MAT * cover + (mat_count - 1)] = Fr::one();
    let dims_columns = commit_section6_owned_field_matrix_on_grid_zk(
        parameters,
        grid,
        dims_values,
        cover,
        ShapeDimsColumns::LOGICAL_COLS,
        ShapeDimsColumns::PADDED_COLS,
    )?;
    let dims_commitment = dims_columns
        .first()
        .map(|column| column.commitment.clone())
        .ok_or(ShapeValidityError::ProofShape)?;

    // C_D: [active_bucket | is_last_bucket | D_eta | D_Z].
    let mask_logical_cols = 2 + eta_width + pair_width;
    let mask_padded_cols = mask_logical_cols.next_power_of_two();
    let mask_len = cover
        .checked_mul(mask_padded_cols)
        .ok_or(ShapeValidityError::Data(Section6DataError::LengthOverflow))?;
    let mut mask_values = vec![Fr::zero(); mask_len];
    mask_values
        .par_chunks_mut(cover)
        .take(mask_logical_cols)
        .enumerate()
        .for_each(|(column, chunk)| {
            if column == 0 {
                chunk[..bucket_count].fill(Fr::one());
            } else if column == 1 {
                chunk[bucket_count - 1] = Fr::one();
            } else if column < 2 + eta_width {
                let bit_col = column - 2;
                for (row, value) in chunk[..bucket_count].iter_mut().enumerate() {
                    if masks.d_eta.bit(row, bit_col) {
                        *value = Fr::one();
                    }
                }
            } else {
                let bit_col = column - 2 - eta_width;
                for (row, value) in chunk[..bucket_count].iter_mut().enumerate() {
                    if masks.d_z.bit(row, bit_col) {
                        *value = Fr::one();
                    }
                }
            }
        });
    let mask_columns = commit_section6_owned_field_matrix_on_grid_zk(
        parameters,
        grid,
        mask_values,
        cover,
        mask_logical_cols,
        mask_padded_cols,
    )?;
    let mask_commitment = mask_columns
        .first()
        .map(|column| column.commitment.clone())
        .ok_or(ShapeValidityError::ProofShape)?;

    // C_D': [D_eta' | D_Z' | k].
    let derived_logical_cols = offset_width + pair_width + 1;
    let derived_padded_cols = derived_logical_cols.next_power_of_two();
    let derived_len = cover
        .checked_mul(derived_padded_cols)
        .ok_or(ShapeValidityError::Data(Section6DataError::LengthOverflow))?;
    let mut derived_values = vec![Fr::zero(); derived_len];
    derived_values
        .par_chunks_mut(cover)
        .take(derived_logical_cols)
        .enumerate()
        .for_each(|(column, chunk)| {
            if column < offset_width {
                for (row, value) in chunk[..bucket_count].iter_mut().enumerate() {
                    if derived_masks.d_eta_prime.bit(row, column) {
                        *value = Fr::one();
                    }
                }
            } else if column < offset_width + pair_width {
                let bit_col = column - offset_width;
                for (row, value) in chunk[..bucket_count].iter_mut().enumerate() {
                    if derived_masks.d_z_prime.bit(row, bit_col) {
                        *value = Fr::one();
                    }
                }
            } else {
                for (row, value) in chunk[..bucket_count].iter_mut().enumerate() {
                    *value = field_from_usize(layout.bucket_sizes[row]);
                }
            }
        });
    let derived_columns = commit_section6_owned_field_matrix_on_grid_zk(
        parameters,
        grid,
        derived_values,
        cover,
        derived_logical_cols,
        derived_padded_cols,
    )?;
    let derived_commitment = derived_columns
        .first()
        .map(|column| column.commitment.clone())
        .ok_or(ShapeValidityError::ProofShape)?;

    let statement = ShapeCommitStatement {
        dims_commitment,
        mask_commitment,
        derived_commitment,
        padded_rows: cover,
        eta_width,
        pair_width,
        offset_width,
    };
    Ok(CommittedShapeMasks {
        capacity,
        layout,
        metadata,
        masks,
        derived_masks,
        matrix_dims,
        statement,
        dims_columns,
        mask_columns,
        derived_columns,
    })
}

/// Convenience tight-capacity constructor from a layout and metadata.
pub fn commit_shape_masks_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    layout: Section6Layout,
    metadata: PrivateShapeMetadata,
    matrix_dims: Vec<(usize, usize)>,
) -> Result<CommittedShapeMasks, ShapeValidityError> {
    let capacity = Section6PublicCapacity::from_layout(&layout)?;
    commit_shape_masks_with_capacity_on_grid_zk(
        parameters,
        grid,
        capacity,
        layout,
        metadata,
        matrix_dims,
    )
}

/// Convenience tight-capacity constructor from a dense BVA descriptor.
pub fn commit_shape_masks_from_descriptor_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    descriptor: &DenseBvaDescriptor,
    bit_width: usize,
) -> Result<CommittedShapeMasks, ShapeValidityError> {
    let capacity = Section6PublicCapacity::from_descriptor(descriptor, bit_width)?;
    commit_shape_masks_from_descriptor_for_capacity_on_grid_zk(
        parameters, grid, descriptor, capacity,
    )
}

/// Fixed-capacity constructor from a dense BVA descriptor.
pub fn commit_shape_masks_from_descriptor_for_capacity_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    descriptor: &DenseBvaDescriptor,
    capacity: Section6PublicCapacity,
) -> Result<CommittedShapeMasks, ShapeValidityError> {
    let layout = Section6Layout::from_descriptor_for_capacity(descriptor, &capacity)?;
    let metadata = PrivateShapeMetadata::from_descriptor(&layout, descriptor)?;
    let mut matrix_dims = vec![(0_usize, 0_usize); descriptor.matrix_count()];
    for bucket in descriptor.buckets() {
        let dims = &mut matrix_dims[bucket.matrix()];
        dims.0 = dims.0.max(
            bucket
                .row_offset()
                .checked_add(bucket.row_len())
                .ok_or(ShapeValidityError::Data(Section6DataError::LengthOverflow))?,
        );
        dims.1 = dims.1.max(
            bucket
                .col_offset()
                .checked_add(bucket.col_len())
                .ok_or(ShapeValidityError::Data(Section6DataError::LengthOverflow))?,
        );
    }
    commit_shape_masks_with_capacity_on_grid_zk(
        parameters,
        grid,
        capacity,
        layout,
        metadata,
        matrix_dims,
    )
}

/// Column offsets inside the per-opening shape auxiliary matrix
/// `[Pi'_eta | Pi'_Q | W_theta | W_vartheta | w_z | offset_s]`.
#[derive(Clone, Copy)]
struct ShapeAuxLayout {
    eta_width: usize,
    pair_width: usize,
}

impl ShapeAuxLayout {
    fn new(capacity: &Section6PublicCapacity) -> Self {
        Self {
            eta_width: capacity.eta_width(),
            pair_width: capacity.pair_width(),
        }
    }

    fn eta_prefix_col(self, h: usize) -> usize {
        h
    }

    fn q_prefix_col(self, h: usize) -> usize {
        self.eta_width - 1 + h
    }

    fn w_theta_col(self) -> usize {
        self.eta_width + self.pair_width - 2
    }

    fn w_vartheta_col(self) -> usize {
        self.w_theta_col() + 1
    }

    fn w_z_col(self) -> usize {
        self.w_theta_col() + 2
    }

    fn offset_s_col(self) -> usize {
        self.w_theta_col() + 3
    }

    fn logical_cols(self) -> usize {
        self.eta_width + self.pair_width + 2
    }

    fn padded_cols(self) -> usize {
        self.logical_cols().next_power_of_two()
    }
}

/// Padded column count of the validity auxiliary matrix.
pub fn shape_validity_aux_padded_cols(capacity: &Section6PublicCapacity) -> usize {
    ShapeAuxLayout::new(capacity).padded_cols()
}

/// Challenges sampled strictly AFTER `(capacity, C_S, C_D, C_D')` are fixed.
#[derive(Clone, Copy)]
struct ShapeChallenges {
    theta: Fr,
    vartheta: Fr,
    omega: Fr,
    shift_alpha: Fr,
    shift_gamma: Fr,
}

/// Combination weights sampled after the auxiliary matrix is committed.
#[derive(Clone, Copy)]
struct CombineChallenges {
    booleanity: Fr,
    bounds: Fr,
    inactive_zeroing: Fr,
    alignment: Fr,
    prefix: Fr,
    eta_chain: Fr,
    q_chain: Fr,
}

fn encode_with_length(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// Bind the public capacity and all three persistent shape commitments
/// `(C_S, C_D, C_D')` before sampling coverage or shift challenges.
fn shape_binding(
    capacity: &Section6PublicCapacity,
    statement: &ShapeCommitStatement,
) -> Result<[u8; 32], ShapeValidityError> {
    let mut hasher = Sha256::new();
    hasher.update(SHAPE_DOMAIN);
    let cap_bytes = bincode::serialize(capacity)
        .map_err(|error| ShapeValidityError::Encoding(error.to_string()))?;
    encode_with_length(&mut hasher, &cap_bytes);
    let statement_bytes = bincode::serialize(statement)
        .map_err(|error| ShapeValidityError::Encoding(error.to_string()))?;
    encode_with_length(&mut hasher, &statement_bytes);
    Ok(hasher.finalize().into())
}

fn validity_binding(
    binding: &[u8; 32],
    aux_commitment: &DoryCommitment,
) -> Result<[u8; 32], ShapeValidityError> {
    let mut hasher = Sha256::new();
    hasher.update(b"parcomm-shape-validity-aux-v2");
    hasher.update(binding);
    let aux_bytes = bincode::serialize(aux_commitment)
        .map_err(|error| ShapeValidityError::Encoding(error.to_string()))?;
    encode_with_length(&mut hasher, &aux_bytes);
    Ok(hasher.finalize().into())
}

fn sample_nontrivial(binding: &[u8; 32], tag: &[u8]) -> Fr {
    let mut counter = 0_u64;
    loop {
        let mut hasher = Sha256::new();
        hasher.update(b"parcomm-shape-challenge-v2");
        hasher.update(binding);
        hasher.update((tag.len() as u64).to_le_bytes());
        hasher.update(tag);
        hasher.update(counter.to_le_bytes());
        let candidate = Fr::from_le_bytes_mod_order(&hasher.finalize());
        if !candidate.is_zero() && candidate != Fr::one() {
            return candidate;
        }
        counter += 1;
    }
}

fn shape_challenges(binding: &[u8; 32]) -> ShapeChallenges {
    ShapeChallenges {
        theta: sample_nontrivial(binding, b"theta-row"),
        vartheta: sample_nontrivial(binding, b"vartheta-col"),
        omega: sample_nontrivial(binding, b"omega-source"),
        shift_alpha: sample_nontrivial(binding, b"shift-alpha"),
        shift_gamma: sample_nontrivial(binding, b"shift-gamma"),
    }
}

fn combine_challenges(binding: &[u8; 32]) -> CombineChallenges {
    CombineChallenges {
        booleanity: sample_nontrivial(binding, b"booleanity"),
        bounds: sample_nontrivial(binding, b"bounds"),
        inactive_zeroing: sample_nontrivial(binding, b"inactive-zeroing"),
        alignment: sample_nontrivial(binding, b"alignment"),
        prefix: sample_nontrivial(binding, b"prefix"),
        eta_chain: sample_nontrivial(binding, b"eta-chain"),
        q_chain: sample_nontrivial(binding, b"q-chain"),
    }
}

fn scoped_label(role: &[u8], binding: &[u8; 32]) -> Vec<u8> {
    let mut output = Vec::with_capacity(SHAPE_DOMAIN.len() + role.len() + 32 + 16);
    output.extend_from_slice(SHAPE_DOMAIN);
    output.extend_from_slice(&(role.len() as u64).to_le_bytes());
    output.extend_from_slice(role);
    output.extend_from_slice(binding);
    output
}

fn square_chain(base: Fr, len: usize) -> Vec<Fr> {
    let mut powers = Vec::with_capacity(len);
    let mut current = base;
    for _ in 0..len {
        powers.push(current);
        current.square_in_place();
    }
    powers
}

fn coverage_test_points(
    capacity: &Section6PublicCapacity,
    challenges: &ShapeChallenges,
) -> Vec<Fr> {
    let m = capacity.point_log();
    let mut points = square_chain(challenges.vartheta, m);
    points.extend(square_chain(challenges.theta, m));
    points.extend(square_chain(challenges.omega, capacity.tau_log()));
    points
}

fn structured_error(error: StructuredColumnError) -> ShapeValidityError {
    ShapeValidityError::Encoding(error.to_string())
}

/// Public columns determined solely by [`Section6PublicCapacity`] and
/// [`ShapeChallenges`].
struct ValidityPublicColumns {
    /// `1` on row `0`, `0` elsewhere.
    e_zero: OwnedPublicColumn,
    /// `0` on `[0, max_matrices)`, `1` on `[max_matrices, cover)`.
    mat_slot_zero: OwnedPublicColumn,
    /// `0` on `[0, max_buckets)`, `1` on `[max_buckets, cover)`.
    bucket_slot_zero: OwnedPublicColumn,
    /// `omega^j` on `[0, max_matrices)`, `0` afterwards.
    geo_omega: OwnedPublicColumn,
    /// `shift_alpha^j` on `[0, cover)`.
    geo_alpha: OwnedPublicColumn,
    /// `0` on row `0`, `shift_alpha^{j-1}` on `[1, cover)`.
    geo_alpha_shift: OwnedPublicColumn,
    /// Dimension-power lookup active column: `0` at row `0`, `1` on `1..=2^m`, `0` tail.
    dim_active: OwnedPublicColumn,
    /// Dimension-power lookup exponent column: `h` on `0..=2^m`, `0` tail.
    dim_exponent: OwnedPublicColumn,
    /// Dimension-power lookup `theta^h` (`1` on row `0` and tail).
    theta_power: OwnedPublicColumn,
    /// Dimension-power lookup `vartheta^h` (`1` on row `0` and tail).
    vartheta_power: OwnedPublicColumn,
    /// Bucket-size lookup parts `(active, w_z, k)` over row cover.
    size_active_parts: Vec<OwnedPublicColumn>,
    size_weight_parts: Vec<OwnedPublicColumn>,
    size_value_parts: Vec<OwnedPublicColumn>,
}

/// Prover-owned shape-validity auxiliary commitment and public tables.
pub struct ShapeValidityProverContext {
    aux_layout: ShapeAuxLayout,
    aux_columns: Vec<CommittedDoryFieldVector>,
    binding: [u8; 32],
    points: Vec<Fr>,
    challenges: ShapeChallenges,
    combine: CombineChallenges,
    publics: ValidityPublicColumns,
}

impl ShapeValidityProverContext {
    pub fn aux_commitment(&self) -> &DoryCommitment {
        &self.aux_columns[0].commitment
    }

    fn aux_table(&self, column: usize) -> Result<HiddenRelationTable<'_>, ShapeValidityError> {
        let committed = self
            .aux_columns
            .get(column)
            .ok_or(ShapeValidityError::ProofShape)?;
        Ok(HiddenRelationTable {
            values: committed
                .matrix_column_values()
                .ok_or(ShapeValidityError::ProofShape)?,
            committed,
        })
    }

    /// The three lookup families appended to the opening's single joint LogUp:
    /// `(active_mat, mu, W_theta)`, `(active_mat, nu, W_vartheta)`, and
    /// `(active_bucket, w_z, k)`.
    pub fn power_lookup_families<'a>(
        &'a self,
        committed: &'a CommittedShapeMasks,
    ) -> Result<Vec<HiddenLogUpUnionProverFamilyData<'a>>, ShapeValidityError> {
        let active_mat = committed
            .active_mat_table()
            .ok_or(ShapeValidityError::ProofShape)?;
        let mu = committed.mu_table().ok_or(ShapeValidityError::ProofShape)?;
        let nu = committed.nu_table().ok_or(ShapeValidityError::ProofShape)?;
        let w_theta = self.aux_table(self.aux_layout.w_theta_col())?;
        let w_vartheta = self.aux_table(self.aux_layout.w_vartheta_col())?;
        let active_bucket = committed
            .active_bucket_table()
            .ok_or(ShapeValidityError::ProofShape)?;
        let w_z = self.aux_table(self.aux_layout.w_z_col())?;
        let k = committed
            .bucket_size_table()
            .ok_or(ShapeValidityError::ProofShape)?;

        let theta_tables = vec![vec![
            MixedLogUpColumn::Public(self.publics.dim_active.table()),
            MixedLogUpColumn::Public(self.publics.dim_exponent.table()),
            MixedLogUpColumn::Public(self.publics.theta_power.table()),
        ]];
        let vartheta_tables = vec![vec![
            MixedLogUpColumn::Public(self.publics.dim_active.table()),
            MixedLogUpColumn::Public(self.publics.dim_exponent.table()),
            MixedLogUpColumn::Public(self.publics.vartheta_power.table()),
        ]];
        let size_tables = self
            .publics
            .size_active_parts
            .iter()
            .zip(&self.publics.size_weight_parts)
            .zip(&self.publics.size_value_parts)
            .map(|((active, weight), value)| {
                vec![
                    MixedLogUpColumn::Public(active.table()),
                    MixedLogUpColumn::Public(weight.table()),
                    MixedLogUpColumn::Public(value.table()),
                ]
            })
            .collect::<Vec<_>>();

        Ok(vec![
            HiddenLogUpUnionProverFamilyData {
                query_parts: vec![vec![
                    MixedLogUpColumn::Hidden(active_mat),
                    MixedLogUpColumn::Hidden(mu),
                    MixedLogUpColumn::Hidden(w_theta),
                ]],
                table_hidden_parts: vec![Vec::new(); theta_tables.len()],
                table_parts: theta_tables,
                query_hidden_parts: vec![vec![active_mat, mu, w_theta]],
            },
            HiddenLogUpUnionProverFamilyData {
                query_parts: vec![vec![
                    MixedLogUpColumn::Hidden(active_mat),
                    MixedLogUpColumn::Hidden(nu),
                    MixedLogUpColumn::Hidden(w_vartheta),
                ]],
                table_hidden_parts: vec![Vec::new(); vartheta_tables.len()],
                table_parts: vartheta_tables,
                query_hidden_parts: vec![vec![active_mat, nu, w_vartheta]],
            },
            HiddenLogUpUnionProverFamilyData {
                query_parts: vec![vec![
                    MixedLogUpColumn::Hidden(active_bucket),
                    MixedLogUpColumn::Hidden(w_z),
                    MixedLogUpColumn::Hidden(k),
                ]],
                table_hidden_parts: vec![Vec::new(); size_tables.len()],
                table_parts: size_tables,
                query_hidden_parts: vec![vec![active_bucket, w_z, k]],
            },
        ])
    }
}

/// Verifier-owned public data used by the deferred shape reductions.
pub struct ShapeValidityVerifierContext {
    aux_layout: ShapeAuxLayout,
    binding: [u8; 32],
    points: Vec<Fr>,
    challenges: ShapeChallenges,
    combine: CombineChallenges,
    publics: ValidityPublicColumns,
}

impl ShapeValidityVerifierContext {
    fn aux_statement<'a>(
        &self,
        capacity: &Section6PublicCapacity,
        proof: &'a ShapeValidityProof,
        column: usize,
    ) -> Result<HiddenRelationTableStatement<'a>, ShapeValidityError> {
        if column >= self.aux_layout.logical_cols() {
            return Err(ShapeValidityError::ProofShape);
        }
        Ok(HiddenRelationTableStatement::matrix_column(
            &proof.aux_commitment,
            capacity.row_cover()?,
            self.aux_layout.logical_cols(),
            self.aux_layout.padded_cols(),
            column,
        ))
    }

    pub fn power_lookup_families<'a>(
        &'a self,
        capacity: &Section6PublicCapacity,
        statement: &'a ShapeCommitStatement,
        proof: &'a ShapeValidityProof,
    ) -> Result<Vec<HiddenLogUpUnionVerifierFamilyData<'a>>, ShapeValidityError> {
        let active_mat = statement.active_mat_column();
        let mu = statement.mu_column();
        let nu = statement.nu_column();
        let w_theta = self.aux_statement(capacity, proof, self.aux_layout.w_theta_col())?;
        let w_vartheta = self.aux_statement(capacity, proof, self.aux_layout.w_vartheta_col())?;
        let active_bucket = statement.active_bucket_column();
        let w_z = self.aux_statement(capacity, proof, self.aux_layout.w_z_col())?;
        let k = statement.bucket_size_column();

        let theta_tables = vec![vec![
            MixedLogUpColumnStatement::Public(self.publics.dim_active.table()),
            MixedLogUpColumnStatement::Public(self.publics.dim_exponent.table()),
            MixedLogUpColumnStatement::Public(self.publics.theta_power.table()),
        ]];
        let vartheta_tables = vec![vec![
            MixedLogUpColumnStatement::Public(self.publics.dim_active.table()),
            MixedLogUpColumnStatement::Public(self.publics.dim_exponent.table()),
            MixedLogUpColumnStatement::Public(self.publics.vartheta_power.table()),
        ]];
        let size_tables = self
            .publics
            .size_active_parts
            .iter()
            .zip(&self.publics.size_weight_parts)
            .zip(&self.publics.size_value_parts)
            .map(|((active, weight), value)| {
                vec![
                    MixedLogUpColumnStatement::Public(active.table()),
                    MixedLogUpColumnStatement::Public(weight.table()),
                    MixedLogUpColumnStatement::Public(value.table()),
                ]
            })
            .collect::<Vec<_>>();

        Ok(vec![
            HiddenLogUpUnionVerifierFamilyData {
                query_parts: vec![vec![
                    MixedLogUpColumnStatement::Hidden(active_mat),
                    MixedLogUpColumnStatement::Hidden(mu),
                    MixedLogUpColumnStatement::Hidden(w_theta),
                ]],
                table_hidden_parts: vec![Vec::new(); theta_tables.len()],
                table_parts: theta_tables,
                query_hidden_parts: vec![vec![active_mat, mu, w_theta]],
            },
            HiddenLogUpUnionVerifierFamilyData {
                query_parts: vec![vec![
                    MixedLogUpColumnStatement::Hidden(active_mat),
                    MixedLogUpColumnStatement::Hidden(nu),
                    MixedLogUpColumnStatement::Hidden(w_vartheta),
                ]],
                table_hidden_parts: vec![Vec::new(); vartheta_tables.len()],
                table_parts: vartheta_tables,
                query_hidden_parts: vec![vec![active_mat, nu, w_vartheta]],
            },
            HiddenLogUpUnionVerifierFamilyData {
                query_parts: vec![vec![
                    MixedLogUpColumnStatement::Hidden(active_bucket),
                    MixedLogUpColumnStatement::Hidden(w_z),
                    MixedLogUpColumnStatement::Hidden(k),
                ]],
                table_hidden_parts: vec![Vec::new(); size_tables.len()],
                table_parts: size_tables,
                query_hidden_parts: vec![vec![active_bucket, w_z, k]],
            },
        ])
    }
}

fn validity_public_columns(
    capacity: &Section6PublicCapacity,
    challenges: &ShapeChallenges,
    materialize: bool,
) -> Result<ValidityPublicColumns, ShapeValidityError> {
    let cover = capacity.row_cover()?;
    let column = |padded_len: usize,
                  segments: Vec<ColumnSegment>|
     -> Result<StructuredColumn, ShapeValidityError> {
        StructuredColumn::with_zero_tail(padded_len, segments, Vec::new()).map_err(structured_error)
    };
    let owned =
        |col: StructuredColumn| -> OwnedPublicColumn { OwnedPublicColumn::new(col, materialize) };

    let e_zero = owned(column(
        cover,
        vec![ColumnSegment {
            len: 1,
            pattern: ColumnPattern::Constant(Fr::one()),
        }],
    )?);

    let mat_slot_zero = owned(column(
        cover,
        if capacity.max_matrices < cover {
            vec![
                ColumnSegment {
                    len: capacity.max_matrices,
                    pattern: ColumnPattern::Constant(Fr::zero()),
                },
                ColumnSegment {
                    len: cover - capacity.max_matrices,
                    pattern: ColumnPattern::Constant(Fr::one()),
                },
            ]
        } else {
            Vec::new()
        },
    )?);

    let bucket_slot_zero = owned(column(
        cover,
        if capacity.max_buckets < cover {
            vec![
                ColumnSegment {
                    len: capacity.max_buckets,
                    pattern: ColumnPattern::Constant(Fr::zero()),
                },
                ColumnSegment {
                    len: cover - capacity.max_buckets,
                    pattern: ColumnPattern::Constant(Fr::one()),
                },
            ]
        } else {
            Vec::new()
        },
    )?);

    let geo_omega = owned(column(
        cover,
        vec![ColumnSegment {
            len: capacity.max_matrices,
            pattern: ColumnPattern::Geometric {
                scale: Fr::one(),
                ratio: challenges.omega,
            },
        }],
    )?);

    let geo_alpha = owned(column(
        cover,
        vec![ColumnSegment {
            len: cover,
            pattern: ColumnPattern::Geometric {
                scale: Fr::one(),
                ratio: challenges.shift_alpha,
            },
        }],
    )?);

    let geo_alpha_shift = owned(column(
        cover,
        vec![
            ColumnSegment {
                len: 1,
                pattern: ColumnPattern::Constant(Fr::zero()),
            },
            ColumnSegment {
                len: cover - 1,
                pattern: ColumnPattern::Geometric {
                    scale: Fr::one(),
                    ratio: challenges.shift_alpha,
                },
            },
        ],
    )?);

    // Dimension-power lookup tables: row 0 = (0, 0, 1), rows 1..=2^m = (1, h, base^h),
    // tail = (0, 0, 1).
    let max_dim = 1_usize << capacity.point_log();
    let table_len = max_dim + 1;
    let table_cover = table_len.next_power_of_two();
    let tail_len = table_cover - table_len;
    let dim_active = owned(column(
        table_cover,
        vec![
            ColumnSegment {
                len: 1,
                pattern: ColumnPattern::Constant(Fr::zero()),
            },
            ColumnSegment {
                len: max_dim,
                pattern: ColumnPattern::Constant(Fr::one()),
            },
        ],
    )?);
    let dim_exponent = owned(column(
        table_cover,
        vec![ColumnSegment {
            len: table_len,
            pattern: ColumnPattern::RowIndex { start: Fr::zero() },
        }],
    )?);
    let mut theta_segments = vec![ColumnSegment {
        len: table_len,
        pattern: ColumnPattern::Geometric {
            scale: Fr::one(),
            ratio: challenges.theta,
        },
    }];
    let mut vartheta_segments = vec![ColumnSegment {
        len: table_len,
        pattern: ColumnPattern::Geometric {
            scale: Fr::one(),
            ratio: challenges.vartheta,
        },
    }];
    if tail_len != 0 {
        theta_segments.push(ColumnSegment {
            len: tail_len,
            pattern: ColumnPattern::Constant(Fr::one()),
        });
        vartheta_segments.push(ColumnSegment {
            len: tail_len,
            pattern: ColumnPattern::Constant(Fr::one()),
        });
    }
    let theta_power = owned(column(table_cover, theta_segments)?);
    let vartheta_power = owned(column(table_cover, vartheta_segments)?);

    // Bucket-size lookup table: row 0 = (0, 0, 0), row 1+w = (1, w, 2^w) for
    // w in 0..=min(2m, ell), tail = (0, 0, 0), split into row-cover parts.
    let size_table_len = capacity.max_bucket_log() + 2;
    let size_part_count = size_table_len.div_ceil(cover);
    let mut size_active_parts = Vec::with_capacity(size_part_count);
    let mut size_weight_parts = Vec::with_capacity(size_part_count);
    let mut size_value_parts = Vec::with_capacity(size_part_count);
    let two = Fr::from(2_u64);
    for part in 0..size_part_count {
        let first = part * cover;
        let live = (size_table_len - first).min(cover);
        if part == 0 {
            let active_len = live - 1;
            size_active_parts.push(owned(column(
                cover,
                vec![
                    ColumnSegment {
                        len: 1,
                        pattern: ColumnPattern::Constant(Fr::zero()),
                    },
                    ColumnSegment {
                        len: active_len,
                        pattern: ColumnPattern::Constant(Fr::one()),
                    },
                ],
            )?));
            size_weight_parts.push(owned(column(
                cover,
                vec![
                    ColumnSegment {
                        len: 1,
                        pattern: ColumnPattern::Constant(Fr::zero()),
                    },
                    ColumnSegment {
                        len: active_len,
                        pattern: ColumnPattern::RowIndex { start: Fr::zero() },
                    },
                ],
            )?));
            size_value_parts.push(owned(column(
                cover,
                vec![
                    ColumnSegment {
                        len: 1,
                        pattern: ColumnPattern::Constant(Fr::zero()),
                    },
                    ColumnSegment {
                        len: active_len,
                        pattern: ColumnPattern::Geometric {
                            scale: Fr::one(),
                            ratio: two,
                        },
                    },
                ],
            )?));
        } else {
            let w_start = first - 1;
            size_active_parts.push(owned(column(
                cover,
                vec![ColumnSegment {
                    len: live,
                    pattern: ColumnPattern::Constant(Fr::one()),
                }],
            )?));
            size_weight_parts.push(owned(column(
                cover,
                vec![ColumnSegment {
                    len: live,
                    pattern: ColumnPattern::RowIndex {
                        start: field_from_usize(w_start),
                    },
                }],
            )?));
            size_value_parts.push(owned(column(
                cover,
                vec![ColumnSegment {
                    len: live,
                    pattern: ColumnPattern::Geometric {
                        scale: two.pow([w_start as u64]),
                        ratio: two,
                    },
                }],
            )?));
        }
    }

    Ok(ValidityPublicColumns {
        e_zero,
        mat_slot_zero,
        bucket_slot_zero,
        geo_omega,
        geo_alpha,
        geo_alpha_shift,
        dim_active,
        dim_exponent,
        theta_power,
        vartheta_power,
        size_active_parts,
        size_weight_parts,
        size_value_parts,
    })
}

/// Symbolic operand references resolved by both prover and verifier.
#[derive(Clone, Copy)]
enum ShapeTableRef {
    ActiveMat,
    IsLastMat,
    ActiveBucket,
    IsLastBucket,
    DEta(usize),
    DZ(usize),
    DEtaPrime(usize),
    DZPrime(usize),
    BucketSize,
    EtaPrefix(usize),
    QPrefix(usize),
    WZ,
    OffsetS,
}

#[derive(Clone, Copy)]
enum ShapePublicRef {
    EZero,
    MatSlotZero,
    BucketSlotZero,
}

struct ShapeIdentityItem {
    hidden: Vec<ShapeTableRef>,
    publics: Vec<ShapePublicRef>,
    expression: RelationExpression,
}

fn expr_constant(value: Fr) -> RelationExpression {
    RelationExpression::constant(value)
}

fn expr_table(index: usize) -> RelationExpression {
    RelationExpression::table(index)
}

fn expr_one() -> RelationExpression {
    expr_constant(Fr::one())
}

/// The closed shape-validity identity batch in a fixed order shared by both sides.
fn shape_identity_items(
    capacity: &Section6PublicCapacity,
    points: &[Fr],
    combine: &CombineChallenges,
) -> Vec<ShapeIdentityItem> {
    let m = capacity.point_log();
    let q = capacity.eta_width();
    let pair = capacity.pair_width();
    let ell = capacity.offset_width();
    let align_len = pair.min(ell);
    let mut items = Vec::new();

    // 1. Booleanity of active/last flags and all four masks:
    //    sum_h w^h (B_h - B_h^2) = 0.
    {
        let mut hidden = vec![
            ShapeTableRef::ActiveMat,
            ShapeTableRef::IsLastMat,
            ShapeTableRef::ActiveBucket,
            ShapeTableRef::IsLastBucket,
        ];
        hidden.extend((0..q).map(ShapeTableRef::DEta));
        hidden.extend((0..pair).map(ShapeTableRef::DZ));
        hidden.extend((0..ell).map(ShapeTableRef::DEtaPrime));
        hidden.extend((0..pair).map(ShapeTableRef::DZPrime));
        let count = hidden.len();
        let mut expression = expr_constant(Fr::zero());
        let mut weight = Fr::one();
        for index in 0..count {
            expression = expression.add(
                expr_constant(weight)
                    .mul(expr_table(index).sub(expr_table(index).mul(expr_table(index)))),
            );
            weight *= combine.booleanity;
        }
        items.push(ShapeIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 2. Nonempty first row (`a_0 = 1`, `b_0 = 1`, `s_0 = 0`) and capacity
    //    slot bounds (`mat_slot_zero * a = 0`, `bucket_slot_zero * b = 0`).
    {
        let hidden = vec![
            ShapeTableRef::ActiveMat,
            ShapeTableRef::ActiveBucket,
            ShapeTableRef::OffsetS,
        ];
        let publics = vec![
            ShapePublicRef::EZero,
            ShapePublicRef::MatSlotZero,
            ShapePublicRef::BucketSlotZero,
        ];
        let w0 = Fr::one();
        let w1 = combine.bounds;
        let w2 = w1 * combine.bounds;
        let w3 = w2 * combine.bounds;
        let w4 = w3 * combine.bounds;
        let e0 = expr_table(3);
        let mat_z = expr_table(4);
        let bkt_z = expr_table(5);
        let expression = expr_constant(w0)
            .mul(e0.clone().mul(expr_one().sub(expr_table(0))))
            .add(expr_constant(w1).mul(e0.clone().mul(expr_one().sub(expr_table(1)))))
            .add(expr_constant(w2).mul(e0.mul(expr_table(2))))
            .add(expr_constant(w3).mul(mat_z.mul(expr_table(0))))
            .add(expr_constant(w4).mul(bkt_z.mul(expr_table(1))));
        items.push(ShapeIdentityItem {
            hidden,
            publics,
            expression,
        });
    }

    // 3. Inactive-bucket zeroing: (1 - active_bucket) * col = 0 on
    //    D_eta, D_Z, D_eta', D_Z', and k.
    {
        let mut hidden = vec![ShapeTableRef::ActiveBucket];
        hidden.extend((0..q).map(ShapeTableRef::DEta));
        hidden.extend((0..pair).map(ShapeTableRef::DZ));
        hidden.extend((0..ell).map(ShapeTableRef::DEtaPrime));
        hidden.extend((0..pair).map(ShapeTableRef::DZPrime));
        hidden.push(ShapeTableRef::BucketSize);
        let count = hidden.len();
        let mut sum = expr_constant(Fr::zero());
        let mut weight = Fr::one();
        for index in 1..count {
            sum = sum.add(expr_constant(weight).mul(expr_table(index)));
            weight *= combine.inactive_zeroing;
        }
        let expression = expr_one().sub(expr_table(0)).mul(sum);
        items.push(ShapeIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 4. Alignment: D_eta o D_Z = 0 on pair columns, D_eta' o D_Z' = 0 on
    //    min(2m, ell) columns (proving k_j | s_j), and D_Z'[h] = 0 for h >= ell.
    {
        let mut hidden = Vec::new();
        hidden.extend((0..pair).map(ShapeTableRef::DEta));
        hidden.extend((0..pair).map(ShapeTableRef::DZ));
        let d_eta_p_base = hidden.len();
        hidden.extend((0..align_len).map(ShapeTableRef::DEtaPrime));
        let d_z_p_base = hidden.len();
        hidden.extend((0..pair).map(ShapeTableRef::DZPrime));

        let mut expression = expr_constant(Fr::zero());
        let mut weight = Fr::one();
        for h in 0..pair {
            expression =
                expression.add(expr_constant(weight).mul(expr_table(h).mul(expr_table(pair + h))));
            weight *= combine.alignment;
        }
        for h in 0..align_len {
            expression = expression.add(
                expr_constant(weight)
                    .mul(expr_table(d_eta_p_base + h).mul(expr_table(d_z_p_base + h))),
            );
            weight *= combine.alignment;
        }
        for h in align_len..pair {
            expression = expression.add(expr_constant(weight).mul(expr_table(d_z_p_base + h)));
            weight *= combine.alignment;
        }
        items.push(ShapeIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 5. Ones-prefix structure of D_Z (per side) and D_Z' (full pair width).
    {
        let mut hidden = (0..pair).map(ShapeTableRef::DZ).collect::<Vec<_>>();
        let d_z_p_base = hidden.len();
        hidden.extend((0..pair).map(ShapeTableRef::DZPrime));
        let mut expression = expr_constant(Fr::zero());
        let mut weight = Fr::one();
        if m > 1 {
            for h in 1..pair {
                if h == m {
                    continue;
                }
                expression = expression.add(
                    expr_constant(weight).mul(expr_table(h).mul(expr_one().sub(expr_table(h - 1)))),
                );
                weight *= combine.prefix;
            }
        }
        for h in 1..pair {
            expression = expression.add(expr_constant(weight).mul(
                expr_table(d_z_p_base + h).mul(expr_one().sub(expr_table(d_z_p_base + h - 1))),
            ));
            weight *= combine.prefix;
        }
        items.push(ShapeIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 6. Row-weight equality (closes Bug #1):
    //    w_z = sum D_Z[h]  and  w_z = sum D_Z'[h].
    {
        let mut hidden = vec![ShapeTableRef::WZ];
        hidden.extend((0..pair).map(ShapeTableRef::DZ));
        let mut expression = expr_table(0);
        for h in 0..pair {
            expression = expression.sub(expr_table(1 + h));
        }
        items.push(ShapeIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }
    {
        let mut hidden = vec![ShapeTableRef::WZ];
        hidden.extend((0..pair).map(ShapeTableRef::DZPrime));
        let mut expression = expr_table(0);
        for h in 0..pair {
            expression = expression.sub(expr_table(1 + h));
        }
        items.push(ShapeIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 7. Offset integer decoding: offset_s = sum_{h=0}^{ell-1} 2^h D_eta'[h].
    {
        let mut hidden = vec![ShapeTableRef::OffsetS];
        hidden.extend((0..ell).map(ShapeTableRef::DEtaPrime));
        let mut expression = expr_table(0);
        let mut two_pow = Fr::one();
        for h in 0..ell {
            expression = expression.sub(expr_constant(two_pow).mul(expr_table(1 + h)));
            two_pow += two_pow;
        }
        items.push(ShapeIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 8. eta grand-product chain for power-grid coverage.
    {
        let mut hidden = (0..q - 1).map(ShapeTableRef::EtaPrefix).collect::<Vec<_>>();
        hidden.extend((0..q - 1).map(ShapeTableRef::DEta));
        let mut expression = expr_constant(Fr::zero());
        let mut weight = Fr::one();
        for h in 0..q - 1 {
            let factor =
                expr_one().add(expr_constant(points[h] - Fr::one()).mul(expr_table(q - 1 + h)));
            let previous = if h == 0 {
                expr_one()
            } else {
                expr_table(h - 1)
            };
            expression =
                expression.add(expr_constant(weight).mul(expr_table(h).sub(factor.mul(previous))));
            weight *= combine.eta_chain;
        }
        items.push(ShapeIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 9. Q grand-product chain for power-grid coverage.
    {
        let mut hidden = (0..pair - 1)
            .map(ShapeTableRef::QPrefix)
            .collect::<Vec<_>>();
        hidden.extend((0..pair - 1).map(ShapeTableRef::DZ));
        let mut expression = expr_constant(Fr::zero());
        let mut weight = Fr::one();
        for h in 0..pair - 1 {
            let factor = expr_one().add(expr_constant(points[h]).mul(expr_table(pair - 1 + h)));
            let previous = if h == 0 {
                expr_one()
            } else {
                expr_table(h - 1)
            };
            expression =
                expression.add(expr_constant(weight).mul(expr_table(h).sub(factor.mul(previous))));
            weight *= combine.q_chain;
        }
        items.push(ShapeIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    items
}

/// Degree-3 shift sumcheck over
/// `[active_mat (0), is_last_mat (1), active_bucket (2), is_last_bucket (3),
/// offset_s (4), k (5); geo_alpha (6), geo_alpha_shift (7)]`:
///
/// Combines:
/// 1. `active_mat[j] - active_mat[j+1] = is_last_mat[j]`,
/// 2. `active_bucket[j] - active_bucket[j+1] = is_last_bucket[j]`,
/// 3. `(1 - is_last_bucket[j]) * (offset_s[j] + k[j]) = offset_s[j+1]`.
fn shift_recurrence_expression(challenges: &ShapeChallenges) -> RelationExpression {
    let a = expr_table(0);
    let lm = expr_table(1);
    let b = expr_table(2);
    let lb = expr_table(3);
    let s = expr_table(4);
    let k = expr_table(5);
    let alpha = expr_table(6);
    let alpha_shift = expr_table(7);

    let rec_mat = alpha
        .clone()
        .mul(a.clone().sub(lm))
        .sub(alpha_shift.clone().mul(a));
    let rec_bucket = alpha
        .clone()
        .mul(b.clone().sub(lb.clone()))
        .sub(alpha_shift.clone().mul(b));
    let rec_offset = alpha
        .mul(expr_one().sub(lb))
        .mul(s.clone().add(k))
        .sub(alpha_shift.mul(s));

    let g1 = challenges.shift_gamma;
    let g2 = g1 * g1;
    rec_mat
        .add(expr_constant(g1).mul(rec_bucket))
        .add(expr_constant(g2).mul(rec_offset))
}

/// Degree-5 power-grid coverage sum over
/// `[D_eta[q-1] (0), Pi'_eta[q-2] (1), D_Z[2m-1] (2), Pi'_Q[2m-2] (3),
/// W_theta (4), W_vartheta (5), active_bucket (6); geo_omega (7)]`.
fn coverage_expression(
    points: &[Fr],
    pair: usize,
    challenges: &ShapeChallenges,
) -> RelationExpression {
    let q = points.len();
    let eta_last = expr_one().add(expr_constant(points[q - 1] - Fr::one()).mul(expr_table(0)));
    let q_last = expr_one().add(expr_constant(points[pair - 1]).mul(expr_table(2)));
    let scale = (Fr::one() - challenges.theta) * (Fr::one() - challenges.vartheta);
    let masked = expr_constant(scale)
        .mul(expr_table(6))
        .mul(eta_last)
        .mul(expr_table(1))
        .mul(q_last)
        .mul(expr_table(3));
    let target = expr_table(7)
        .mul(expr_one().sub(expr_table(4)))
        .mul(expr_one().sub(expr_table(5)));
    masked.sub(target)
}

/// Build `[Pi'_eta | Pi'_Q | W_theta | W_vartheta | w_z | offset_s]` over `cover`.
fn build_validity_aux_matrix(
    capacity: &Section6PublicCapacity,
    layout: &Section6Layout,
    masks: &Section6ShapeMasks,
    matrix_dims: &[(usize, usize)],
    points: &[Fr],
    challenges: &ShapeChallenges,
    cover: usize,
) -> Result<Vec<Fr>, ShapeValidityError> {
    let aux = ShapeAuxLayout::new(capacity);
    let q = capacity.eta_width();
    let pair = capacity.pair_width();
    let rows = layout.bucket_count;
    let padded_len = cover
        .checked_mul(aux.padded_cols())
        .ok_or(ShapeValidityError::Data(Section6DataError::LengthOverflow))?;
    let mut values = vec![Fr::zero(); padded_len];

    // Pi'_eta[h] = prod_{s <= h} (1 + (pt_s - 1) D_eta_s); padding rows carry 1.
    for h in 0..q - 1 {
        let column_start = aux.eta_prefix_col(h) * cover;
        let (before, tail) = values.split_at_mut(column_start);
        let current = &mut tail[..cover];
        let point = points[h];
        if h == 0 {
            current.par_iter_mut().enumerate().for_each(|(row, value)| {
                *value = if row < rows && masks.d_eta.bit(row, 0) {
                    point
                } else {
                    Fr::one()
                };
            });
        } else {
            let previous_start = aux.eta_prefix_col(h - 1) * cover;
            let previous = &before[previous_start..previous_start + cover];
            current
                .par_iter_mut()
                .zip(previous.par_iter())
                .enumerate()
                .for_each(|(row, (value, prev))| {
                    *value = if row < rows && masks.d_eta.bit(row, h) {
                        *prev * point
                    } else {
                        *prev
                    };
                });
        }
    }

    // Pi'_Q[h] = prod_{s <= h} (1 + D_Z_s pt_s); padding rows carry 1.
    for h in 0..pair - 1 {
        let column_start = aux.q_prefix_col(h) * cover;
        let (before, tail) = values.split_at_mut(column_start);
        let current = &mut tail[..cover];
        let one_plus_point = Fr::one() + points[h];
        if h == 0 {
            current.par_iter_mut().enumerate().for_each(|(row, value)| {
                *value = if row < rows && masks.d_z.bit(row, 0) {
                    one_plus_point
                } else {
                    Fr::one()
                };
            });
        } else {
            let previous_start = aux.q_prefix_col(h - 1) * cover;
            let previous = &before[previous_start..previous_start + cover];
            current
                .par_iter_mut()
                .zip(previous.par_iter())
                .enumerate()
                .for_each(|(row, (value, prev))| {
                    *value = if row < rows && masks.d_z.bit(row, h) {
                        *prev * one_plus_point
                    } else {
                        *prev
                    };
                });
        }
    }

    // W_theta and W_vartheta; inactive rows carry 1 matching (0, 0, 1).
    let w_theta_start = aux.w_theta_col() * cover;
    let w_vartheta_start = aux.w_vartheta_col() * cover;
    for (index, &(mu, nu)) in matrix_dims.iter().enumerate() {
        values[w_theta_start + index] = challenges.theta.pow([mu as u64]);
        values[w_vartheta_start + index] = challenges.vartheta.pow([nu as u64]);
    }
    for row in matrix_dims.len()..cover {
        values[w_theta_start + row] = Fr::one();
        values[w_vartheta_start + row] = Fr::one();
    }

    // w_z (row weight of D_Z / D_Z') and offset_s (decoded BVA bucket offsets).
    let w_z_start = aux.w_z_col() * cover;
    let offset_s_start = aux.offset_s_col() * cover;
    let gamma_prime = layout.gamma_prime();
    let offsets = layout.bucket_offsets()?;
    for row in 0..rows {
        values[w_z_start + row] = field_from_usize(gamma_prime[row]);
        values[offset_s_start + row] = field_from_usize(offsets[row]);
    }

    Ok(values)
}

/// Commit the shape-validity auxiliary matrix and retain its lookup tables.
pub fn prepare_shape_validity_prover_context(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    committed: &CommittedShapeMasks,
) -> Result<ShapeValidityProverContext, ShapeValidityError> {
    let capacity = &committed.capacity;
    let layout = &committed.layout;
    let cover = capacity.row_cover()?;
    let aux = ShapeAuxLayout::new(capacity);
    let binding = shape_binding(capacity, &committed.statement)?;
    let challenges = shape_challenges(&binding);
    let points = coverage_test_points(capacity, &challenges);
    let aux_values = build_validity_aux_matrix(
        capacity,
        layout,
        &committed.masks,
        &committed.matrix_dims,
        &points,
        &challenges,
        cover,
    )?;
    let aux_columns = commit_section6_owned_field_matrix_on_grid_zk(
        parameters,
        grid,
        aux_values,
        cover,
        aux.logical_cols(),
        aux.padded_cols(),
    )?;
    let aux_commitment = aux_columns
        .first()
        .map(|column| &column.commitment)
        .ok_or(ShapeValidityError::ProofShape)?;
    let binding = validity_binding(&binding, aux_commitment)?;
    let combine = combine_challenges(&binding);
    let publics = validity_public_columns(capacity, &challenges, true)?;
    Ok(ShapeValidityProverContext {
        aux_layout: aux,
        aux_columns,
        binding,
        points,
        challenges,
        combine,
        publics,
    })
}

fn resolve_public<'a>(
    publics: &'a ValidityPublicColumns,
    reference: &ShapePublicRef,
) -> PublicRelationTable<'a> {
    match reference {
        ShapePublicRef::EZero => publics.e_zero.table(),
        ShapePublicRef::MatSlotZero => publics.mat_slot_zero.table(),
        ShapePublicRef::BucketSlotZero => publics.bucket_slot_zero.table(),
    }
}

/// Reduce the shape identities, shift recurrence, and coverage check while
/// deferring all terminal PCS claims.
pub fn prove_shape_validity_deferred<'a>(
    parameters: &DoryProverParameters,
    committed: &'a CommittedShapeMasks,
    context: &'a ShapeValidityProverContext,
    rng: &mut impl RngCore,
) -> Result<(ShapeValidityProof, ShapeValidityProverOpenings<'a>), ShapeValidityError> {
    let capacity = &committed.capacity;
    let q = capacity.eta_width();
    let pair = capacity.pair_width();
    let aux = context.aux_layout;
    let resolve =
        |reference: &ShapeTableRef| -> Result<HiddenRelationTable<'a>, ShapeValidityError> {
            match reference {
                ShapeTableRef::ActiveMat => committed
                    .active_mat_table()
                    .ok_or(ShapeValidityError::ProofShape),
                ShapeTableRef::IsLastMat => committed
                    .is_last_mat_table()
                    .ok_or(ShapeValidityError::ProofShape),
                ShapeTableRef::ActiveBucket => committed
                    .active_bucket_table()
                    .ok_or(ShapeValidityError::ProofShape),
                ShapeTableRef::IsLastBucket => committed
                    .is_last_bucket_table()
                    .ok_or(ShapeValidityError::ProofShape),
                ShapeTableRef::DEta(h) => committed
                    .d_eta_table(*h)
                    .ok_or(ShapeValidityError::ProofShape),
                ShapeTableRef::DZ(h) => committed
                    .d_z_table(*h)
                    .ok_or(ShapeValidityError::ProofShape),
                ShapeTableRef::DEtaPrime(h) => committed
                    .d_eta_prime_table(*h)
                    .ok_or(ShapeValidityError::ProofShape),
                ShapeTableRef::DZPrime(h) => committed
                    .d_z_prime_table(*h)
                    .ok_or(ShapeValidityError::ProofShape),
                ShapeTableRef::BucketSize => committed
                    .bucket_size_table()
                    .ok_or(ShapeValidityError::ProofShape),
                ShapeTableRef::EtaPrefix(h) => context.aux_table(aux.eta_prefix_col(*h)),
                ShapeTableRef::QPrefix(h) => context.aux_table(aux.q_prefix_col(*h)),
                ShapeTableRef::WZ => context.aux_table(aux.w_z_col()),
                ShapeTableRef::OffsetS => context.aux_table(aux.offset_s_col()),
            }
        };

    let items = shape_identity_items(capacity, &context.points, &context.combine);
    let resolved_items = items
        .iter()
        .map(|item| {
            item.hidden
                .iter()
                .map(&resolve)
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, ShapeValidityError>>()?;
    let resolved_publics = items
        .iter()
        .map(|item| {
            item.publics
                .iter()
                .map(|r| resolve_public(&context.publics, r))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let batch_items = resolved_items
        .iter()
        .zip(&resolved_publics)
        .zip(&items)
        .map(
            |((tables, public_tables), item)| HiddenRelationBatchProverItem {
                tables,
                public_tables,
                expression: &item.expression,
            },
        )
        .collect::<Vec<_>>();
    let identity_tables = deduplicate_prover_hidden_tables(
        resolved_items
            .iter()
            .flat_map(|tables| tables.iter().copied()),
    );
    let (identity, identity_opening) = prove_hidden_relations_batch_deferred(
        &scoped_label(b"identity", &context.binding),
        parameters,
        &batch_items,
        rng,
    )?;
    let identity_opening = identity_opening
        .into_claims()
        .bind_tables(identity_tables)?;

    // Shift recurrence sumcheck: prefix monotonicity + contiguous BVA offsets.
    let shift_hidden = vec![
        resolve(&ShapeTableRef::ActiveMat)?,
        resolve(&ShapeTableRef::IsLastMat)?,
        resolve(&ShapeTableRef::ActiveBucket)?,
        resolve(&ShapeTableRef::IsLastBucket)?,
        resolve(&ShapeTableRef::OffsetS)?,
        resolve(&ShapeTableRef::BucketSize)?,
    ];
    let shift_publics = vec![
        context.publics.geo_alpha.table(),
        context.publics.geo_alpha_shift.table(),
    ];
    let shift_expr = shift_recurrence_expression(&context.challenges);
    let (shift, shift_opening) = prove_hidden_sum_relation_deferred_with_public(
        &scoped_label(b"shift", &context.binding),
        parameters,
        &shift_hidden,
        &shift_publics,
        &shift_expr,
        rng,
    )?;
    let shift_opening = shift_opening.into_claims().bind_tables(shift_hidden)?;

    // Power-grid coverage sumcheck.
    let coverage_hidden = vec![
        resolve(&ShapeTableRef::DEta(q - 1))?,
        resolve(&ShapeTableRef::EtaPrefix(q - 2))?,
        resolve(&ShapeTableRef::DZ(pair - 1))?,
        resolve(&ShapeTableRef::QPrefix(pair - 2))?,
        context.aux_table(aux.w_theta_col())?,
        context.aux_table(aux.w_vartheta_col())?,
        resolve(&ShapeTableRef::ActiveBucket)?,
    ];
    let coverage_publics = vec![context.publics.geo_omega.table()];
    let coverage_expr = coverage_expression(&context.points, pair, &context.challenges);
    let (coverage, coverage_opening) = prove_hidden_sum_relation_deferred_with_public(
        &scoped_label(b"coverage", &context.binding),
        parameters,
        &coverage_hidden,
        &coverage_publics,
        &coverage_expr,
        rng,
    )?;
    let coverage_opening = coverage_opening
        .into_claims()
        .bind_tables(coverage_hidden)?;

    Ok((
        ShapeValidityProof {
            aux_commitment: context.aux_commitment().clone(),
            identity,
            shift,
            coverage,
        },
        ShapeValidityProverOpenings {
            identity: identity_opening,
            shift: shift_opening,
            coverage: coverage_opening,
        },
    ))
}

/// Reconstruct the public shape-validity context from capacities and commitments only.
pub fn prepare_shape_validity_verifier_context(
    capacity: &Section6PublicCapacity,
    statement: &ShapeCommitStatement,
    proof: &ShapeValidityProof,
) -> Result<ShapeValidityVerifierContext, ShapeValidityError> {
    capacity.validate()?;
    statement.validate(capacity)?;
    let aux_layout = ShapeAuxLayout::new(capacity);
    let binding = shape_binding(capacity, statement)?;
    let challenges = shape_challenges(&binding);
    let points = coverage_test_points(capacity, &challenges);
    let binding = validity_binding(&binding, &proof.aux_commitment)?;
    let combine = combine_challenges(&binding);
    let publics = validity_public_columns(capacity, &challenges, false)?;
    Ok(ShapeValidityVerifierContext {
        aux_layout,
        binding,
        points,
        challenges,
        combine,
        publics,
    })
}

/// Verify the deferred shape reductions without performing a PCS opening.
pub fn verify_shape_validity_deferred<'a>(
    parameters: &DoryVerifierParameters,
    capacity: &Section6PublicCapacity,
    statement: &'a ShapeCommitStatement,
    proof: &'a ShapeValidityProof,
    context: &'a ShapeValidityVerifierContext,
) -> Result<ShapeValidityVerifierOpenings<'a>, ShapeValidityError> {
    let q = capacity.eta_width();
    let pair = capacity.pair_width();
    let aux = context.aux_layout;
    let resolve = |reference: &ShapeTableRef| -> Result<HiddenRelationTableStatement<'a>, ShapeValidityError> {
        Ok(match reference {
            ShapeTableRef::ActiveMat => statement.active_mat_column(),
            ShapeTableRef::IsLastMat => statement.is_last_mat_column(),
            ShapeTableRef::ActiveBucket => statement.active_bucket_column(),
            ShapeTableRef::IsLastBucket => statement.is_last_bucket_column(),
            ShapeTableRef::DEta(h) => statement.d_eta_column(*h),
            ShapeTableRef::DZ(h) => statement.d_z_column(*h),
            ShapeTableRef::DEtaPrime(h) => statement.d_eta_prime_column(*h),
            ShapeTableRef::DZPrime(h) => statement.d_z_prime_column(*h),
            ShapeTableRef::BucketSize => statement.bucket_size_column(),
            ShapeTableRef::EtaPrefix(h) => {
                context.aux_statement(capacity, proof, aux.eta_prefix_col(*h))?
            }
            ShapeTableRef::QPrefix(h) => {
                context.aux_statement(capacity, proof, aux.q_prefix_col(*h))?
            }
            ShapeTableRef::WZ => context.aux_statement(capacity, proof, aux.w_z_col())?,
            ShapeTableRef::OffsetS => context.aux_statement(capacity, proof, aux.offset_s_col())?,
        })
    };

    let items = shape_identity_items(capacity, &context.points, &context.combine);
    let resolved_items = items
        .iter()
        .map(|item| {
            item.hidden
                .iter()
                .map(&resolve)
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, ShapeValidityError>>()?;
    let resolved_publics = items
        .iter()
        .map(|item| {
            item.publics
                .iter()
                .map(|r| resolve_public(&context.publics, r))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let batch_items = resolved_items
        .iter()
        .zip(&resolved_publics)
        .zip(&items)
        .map(
            |((tables, public_tables), item)| HiddenRelationBatchVerifierItem {
                tables,
                public_tables,
                expression: &item.expression,
            },
        )
        .collect::<Vec<_>>();
    let identity_tables = deduplicate_verifier_hidden_tables(
        resolved_items
            .iter()
            .flat_map(|tables| tables.iter().copied()),
    );
    let identity_opening = verify_hidden_relations_batch_deferred(
        &scoped_label(b"identity", &context.binding),
        parameters,
        &batch_items,
        &proof.identity,
    )?;
    let identity_opening = identity_opening
        .into_claims()
        .bind_tables(identity_tables)?;

    let shift_hidden = vec![
        resolve(&ShapeTableRef::ActiveMat)?,
        resolve(&ShapeTableRef::IsLastMat)?,
        resolve(&ShapeTableRef::ActiveBucket)?,
        resolve(&ShapeTableRef::IsLastBucket)?,
        resolve(&ShapeTableRef::OffsetS)?,
        resolve(&ShapeTableRef::BucketSize)?,
    ];
    let shift_publics = vec![
        context.publics.geo_alpha.table(),
        context.publics.geo_alpha_shift.table(),
    ];
    let shift_expr = shift_recurrence_expression(&context.challenges);
    let shift_opening = verify_hidden_sum_relation_deferred_with_public(
        &scoped_label(b"shift", &context.binding),
        parameters,
        &shift_hidden,
        &shift_publics,
        &shift_expr,
        &proof.shift,
    )?;
    let shift_opening = shift_opening.into_claims().bind_tables(shift_hidden)?;

    let coverage_hidden = vec![
        resolve(&ShapeTableRef::DEta(q - 1))?,
        resolve(&ShapeTableRef::EtaPrefix(q - 2))?,
        resolve(&ShapeTableRef::DZ(pair - 1))?,
        resolve(&ShapeTableRef::QPrefix(pair - 2))?,
        context.aux_statement(capacity, proof, aux.w_theta_col())?,
        context.aux_statement(capacity, proof, aux.w_vartheta_col())?,
        resolve(&ShapeTableRef::ActiveBucket)?,
    ];
    let coverage_publics = vec![context.publics.geo_omega.table()];
    let coverage_expr = coverage_expression(&context.points, pair, &context.challenges);
    let coverage_opening = verify_hidden_sum_relation_deferred_with_public(
        &scoped_label(b"coverage", &context.binding),
        parameters,
        &coverage_hidden,
        &coverage_publics,
        &coverage_expr,
        &proof.coverage,
    )?;
    let coverage_opening = coverage_opening
        .into_claims()
        .bind_tables(coverage_hidden)?;

    Ok(ShapeValidityVerifierOpenings {
        identity: identity_opening,
        shift: shift_opening,
        coverage: coverage_opening,
    })
}

#[cfg(test)]
mod tests {
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    use super::*;
    use crate::{
        jolt_dory::setup_dory_parameters,
        section6_claim_collection::{
            Section6ProverClaimCollection, Section6VerifierClaimCollection,
        },
        section6_data::BooleanMask,
    };

    #[test]
    fn shape_power_tables_are_single_full_range_columns_with_active_flag() {
        let descriptor = DenseBvaDescriptor::from_shapes(&[(1023, 1023)]).unwrap();
        let capacity = Section6PublicCapacity::from_descriptor(&descriptor, 8).unwrap();
        assert!((1_usize << capacity.point_log()) + 1 > capacity.row_cover().unwrap());
        let challenges = ShapeChallenges {
            theta: Fr::from(5_u64),
            vartheta: Fr::from(7_u64),
            omega: Fr::from(11_u64),
            shift_alpha: Fr::from(13_u64),
            shift_gamma: Fr::from(17_u64),
        };

        let public = validity_public_columns(&capacity, &challenges, true).unwrap();
        let full_table_len = ((1_usize << capacity.point_log()) + 1).next_power_of_two();

        assert_eq!(public.dim_active.column.padded_len, full_table_len);
        assert_eq!(public.dim_exponent.column.padded_len, full_table_len);
        assert_eq!(public.theta_power.column.padded_len, full_table_len);
        assert_eq!(public.vartheta_power.column.padded_len, full_table_len);

        let active_len = (1_usize << capacity.point_log()) + 1;
        let dim_active = public.dim_active.values.as_ref().unwrap();
        let exponent = public.dim_exponent.values.as_ref().unwrap();
        let theta = public.theta_power.values.as_ref().unwrap();
        let vartheta = public.vartheta_power.values.as_ref().unwrap();
        // Row 0 is the inactive entry (0, 0, 1).
        assert_eq!(
            (dim_active[0], exponent[0], theta[0]),
            (Fr::zero(), Fr::zero(), Fr::one())
        );
        // Row 1..=2^m are active entries (1, h, base^h).
        assert_eq!(
            (
                dim_active[active_len - 1],
                exponent[active_len - 1],
                theta[active_len - 1]
            ),
            (
                Fr::one(),
                field_from_usize(active_len - 1),
                challenges.theta.pow([(active_len - 1) as u64])
            )
        );
        assert_eq!(
            vartheta[active_len - 1],
            challenges.vartheta.pow([(active_len - 1) as u64])
        );
        // Tail repeats (0, 0, 1).
        assert_eq!(
            (
                dim_active[active_len],
                exponent[active_len],
                theta[active_len]
            ),
            (Fr::zero(), Fr::zero(), Fr::one())
        );
    }

    #[test]
    fn shape_commit_and_validity_round_trip_with_capacity_slack() {
        let shapes = [(3, 5), (5, 2), (2, 7)];
        let descriptor = DenseBvaDescriptor::from_shapes(&shapes).unwrap();
        let capacity = Section6PublicCapacity::new(8, 32, 128, 4, 3, 8).unwrap();
        let grid = Section6DoryGrid::new(14).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(grid.num_vars());
        let mut rng = StdRng::seed_from_u64(0x5348_4150_455f_5631);

        let committed = commit_shape_masks_from_descriptor_for_capacity_on_grid_zk(
            &prover_parameters,
            &grid,
            &descriptor,
            capacity.clone(),
        )
        .unwrap();
        let context =
            prepare_shape_validity_prover_context(&prover_parameters, &grid, &committed).unwrap();
        let power_families = context.power_lookup_families(&committed).unwrap();
        assert_eq!(power_families.len(), 3);
        let (proof, prover_openings) =
            prove_shape_validity_deferred(&prover_parameters, &committed, &context, &mut rng)
                .unwrap();
        assert_eq!(proof.physical_dory_proof_count(), 0);
        let verifier_context =
            prepare_shape_validity_verifier_context(&capacity, committed.statement(), &proof)
                .unwrap();
        let verifier_openings = verify_shape_validity_deferred(
            &verifier_parameters,
            &capacity,
            committed.statement(),
            &proof,
            &verifier_context,
        )
        .unwrap();
        assert_eq!(
            prover_openings.identity.evaluation_commitments(),
            verifier_openings.identity.evaluation_commitments()
        );
        assert_eq!(
            prover_openings.shift.evaluation_commitments(),
            verifier_openings.shift.evaluation_commitments()
        );
        assert_eq!(
            prover_openings.coverage.evaluation_commitments(),
            verifier_openings.coverage.evaluation_commitments()
        );

        let mut prover_claims = Section6ProverClaimCollection::new();
        prover_claims
            .push_relation(&prover_openings.identity, &grid)
            .unwrap();
        prover_claims
            .push_relation(&prover_openings.shift, &grid)
            .unwrap();
        prover_claims
            .push_relation(&prover_openings.coverage, &grid)
            .unwrap();

        let mut verifier_claims = Section6VerifierClaimCollection::new();
        verifier_claims
            .push_relation(&verifier_openings.identity, &grid)
            .unwrap();
        verifier_claims
            .push_relation(&verifier_openings.shift, &grid)
            .unwrap();
        verifier_claims
            .push_relation(&verifier_openings.coverage, &grid)
            .unwrap();
        assert_eq!(prover_claims.len(), verifier_claims.len());

        // Tampering with any persistent commitment must break verification.
        for tamper_kind in 0..3 {
            let mut tampered = committed.statement().clone();
            match tamper_kind {
                0 => tampered.dims_commitment = proof.aux_commitment.clone(),
                1 => tampered.mask_commitment = proof.aux_commitment.clone(),
                _ => tampered.derived_commitment = proof.aux_commitment.clone(),
            }
            let tampered_result = prepare_shape_validity_verifier_context(
                &capacity, &tampered, &proof,
            )
            .and_then(|ctx| {
                verify_shape_validity_deferred(
                    &verifier_parameters,
                    &capacity,
                    &tampered,
                    &proof,
                    &ctx,
                )
                .map(|_| ())
            });
            assert!(tampered_result.is_err());
        }
    }

    #[test]
    fn validity_rejects_wrong_matrix_dimensions() {
        let shapes = [(3, 5), (5, 2), (2, 7)];
        let descriptor = DenseBvaDescriptor::from_shapes(&shapes).unwrap();
        let grid = Section6DoryGrid::new(12).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(grid.num_vars());
        let mut rng = StdRng::seed_from_u64(0x5348_4150_455f_5632);

        let layout = Section6Layout::from_descriptor(&descriptor, 8).unwrap();
        let capacity = Section6PublicCapacity::from_layout(&layout).unwrap();
        let metadata = PrivateShapeMetadata::from_descriptor(&layout, &descriptor).unwrap();
        let mut wrong_dims = descriptor.matrix_shapes().to_vec();
        wrong_dims[0].0 += 1;
        let committed = commit_shape_masks_with_capacity_on_grid_zk(
            &prover_parameters,
            &grid,
            capacity.clone(),
            layout,
            metadata,
            wrong_dims,
        )
        .unwrap();
        let result = prepare_shape_validity_prover_context(&prover_parameters, &grid, &committed)
            .and_then(|context| {
                prove_shape_validity_deferred(&prover_parameters, &committed, &context, &mut rng)
                    .map(|(proof, _)| proof)
            })
            .and_then(|proof| {
                prepare_shape_validity_verifier_context(&capacity, committed.statement(), &proof)
                    .and_then(|context| {
                        verify_shape_validity_deferred(
                            &verifier_parameters,
                            &capacity,
                            committed.statement(),
                            &proof,
                            &context,
                        )
                        .map(|_| ())
                    })
            });
        assert!(result.is_err());
    }

    #[test]
    fn validity_rejects_mismatched_dz_and_dz_prime_weights() {
        // Soundness regression test for Bug #1: mismatching D_Z and D_Z' row
        // weights must fail the shape-validity identity check.
        let shapes = [(3, 5), (5, 2)];
        let descriptor = DenseBvaDescriptor::from_shapes(&shapes).unwrap();
        let layout = Section6Layout::from_descriptor(&descriptor, 8).unwrap();
        let capacity = Section6PublicCapacity::from_layout(&layout).unwrap();
        let grid = Section6DoryGrid::new(12).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(grid.num_vars());
        let mut rng = StdRng::seed_from_u64(0x5348_4150_455f_5633);

        let metadata = PrivateShapeMetadata::from_descriptor(&layout, &descriptor).unwrap();
        let masks = Section6ShapeMasks::from_metadata(&layout, &metadata).unwrap();
        let mut bad_derived =
            Section6DerivedMasks::from_layout_with_offset_width(&layout, capacity.offset_width())
                .unwrap();
        // Flip the top active bit of bucket 0's D_Z' so sum(D_Z') != sum(D_Z).
        let top_bit = layout.bucket_sizes[0].ilog2() as usize - 1;
        bad_derived.d_z_prime = BooleanMask::from_fn(
            bad_derived.d_z_prime.rows,
            bad_derived.d_z_prime.cols,
            |row, col| {
                if row == 0 && col == top_bit {
                    false
                } else {
                    bad_derived.d_z_prime.bit(row, col)
                }
            },
        )
        .unwrap();
        let mut matrix_dims = vec![(0_usize, 0_usize); descriptor.matrix_count()];
        for bucket in descriptor.buckets() {
            let dims = &mut matrix_dims[bucket.matrix()];
            dims.0 = dims.0.max(bucket.row_offset() + bucket.row_len());
            dims.1 = dims.1.max(bucket.col_offset() + bucket.col_len());
        }
        let committed = commit_shape_tables_internal(
            &prover_parameters,
            &grid,
            capacity.clone(),
            layout,
            metadata,
            masks,
            bad_derived,
            matrix_dims,
        )
        .unwrap();
        let result = prepare_shape_validity_prover_context(&prover_parameters, &grid, &committed)
            .and_then(|context| {
                prove_shape_validity_deferred(&prover_parameters, &committed, &context, &mut rng)
                    .map(|(proof, _)| proof)
            })
            .and_then(|proof| {
                prepare_shape_validity_verifier_context(&capacity, committed.statement(), &proof)
                    .and_then(|context| {
                        verify_shape_validity_deferred(
                            &verifier_parameters,
                            &capacity,
                            committed.statement(),
                            &proof,
                            &context,
                        )
                        .map(|_| ())
                    })
            });
        assert!(result.is_err());
    }

    #[test]
    fn validity_rejects_bad_bva_offset_gap() {
        // Tampering with D_eta' on bucket 1 so s_1 != s_0 + k_0 must fail the
        // contiguous aligned offset shift recurrence.
        let shapes = [(3, 5), (5, 2)];
        let descriptor = DenseBvaDescriptor::from_shapes(&shapes).unwrap();
        let layout = Section6Layout::from_descriptor(&descriptor, 8).unwrap();
        let capacity = Section6PublicCapacity::new(
            layout.matrix_count,
            layout.bucket_count,
            (layout.logical_len * 2).max(8),
            layout.point_width,
            layout.tau_width,
            layout.bit_width,
        )
        .unwrap();
        let grid = Section6DoryGrid::new(13).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(grid.num_vars());
        let mut rng = StdRng::seed_from_u64(0x5348_4150_455f_5634);

        let metadata = PrivateShapeMetadata::from_descriptor(&layout, &descriptor).unwrap();
        let masks = Section6ShapeMasks::from_metadata(&layout, &metadata).unwrap();
        let mut bad_derived =
            Section6DerivedMasks::from_layout_with_offset_width(&layout, capacity.offset_width())
                .unwrap();
        // Flip the highest bit of bucket 1's BVA offset so s_1 is still aligned
        // to k_1, still < K_hat, but leaves a gap after bucket 0.
        let high_bit = capacity.offset_width() - 1;
        bad_derived.d_eta_prime = BooleanMask::from_fn(
            bad_derived.d_eta_prime.rows,
            bad_derived.d_eta_prime.cols,
            |row, col| {
                if row == 1 && col == high_bit {
                    !bad_derived.d_eta_prime.bit(row, col)
                } else {
                    bad_derived.d_eta_prime.bit(row, col)
                }
            },
        )
        .unwrap();
        let mut matrix_dims = vec![(0_usize, 0_usize); descriptor.matrix_count()];
        for bucket in descriptor.buckets() {
            let dims = &mut matrix_dims[bucket.matrix()];
            dims.0 = dims.0.max(bucket.row_offset() + bucket.row_len());
            dims.1 = dims.1.max(bucket.col_offset() + bucket.col_len());
        }
        let committed = commit_shape_tables_internal(
            &prover_parameters,
            &grid,
            capacity.clone(),
            layout,
            metadata,
            masks,
            bad_derived,
            matrix_dims,
        )
        .unwrap();
        let result = prepare_shape_validity_prover_context(&prover_parameters, &grid, &committed)
            .and_then(|context| {
                prove_shape_validity_deferred(&prover_parameters, &committed, &context, &mut rng)
                    .map(|(proof, _)| proof)
            })
            .and_then(|proof| {
                prepare_shape_validity_verifier_context(&capacity, committed.statement(), &proof)
                    .and_then(|context| {
                        verify_shape_validity_deferred(
                            &verifier_parameters,
                            &capacity,
                            committed.statement(),
                            &proof,
                            &context,
                        )
                        .map(|_| ())
                    })
            });
        assert!(result.is_err());
    }
}
