//! TBV compilation argument: per-opening validity of `(eta, Z)` and value
//! commitment `C_V`.
//!
//! Under fixed public capacities [`Section6PublicCapacity`], the prover
//! commits:
//!
//! * `C_X`: the claim-point matrix `X` (`cover x 2m`),
//! * `C_V`: the claimed-value vector `u` (`cover`),
//! * `C_zeta`: the compiled TBV `[eta | Z]` (`cover x (1 + 2m)`),
//! * `aux`: `[X' | Pi'_eta | gamma_r]` (`cover x (2m + q)`),
//! * `keys`: `[q_key | t_key | V]` (`cover x 3`) after challenges
//!   `(vartheta, theta_z)` are fixed.
//!
//! All active-prefix masking uses the persistent committed indicators
//! `active_mat` (from `C_S`) and `active_bucket` (from `C_D`), so no realized
//! matrix count `t` or bucket count `T` enters public statements or public
//! tables.

use std::fmt::{Display, Formatter};

use ark_bn254::Fr;
use ark_ff::{Field, One, PrimeField, Zero};
use ark_serialize::CanonicalSerialize;
use ark_std::rand::RngCore;
use jolt_dory::DoryCommitment;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    hidden_logup::{
        HiddenLogUpError, HiddenLogUpHeterogeneousProverOpeningState,
        HiddenLogUpHeterogeneousReductionProof, HiddenLogUpHeterogeneousVerifierOpeningState,
        MixedLogUpColumn, MixedLogUpColumnStatement,
    },
    hidden_logup_union::{
        prove_hidden_logup_union_family_data_deferred_on_grid,
        verify_hidden_logup_union_family_data_deferred_on_grid, HiddenLogUpUnionError,
        HiddenLogUpUnionProverFamilyData, HiddenLogUpUnionVerifierFamilyData,
    },
    hidden_relation::{
        HiddenRelationError, HiddenRelationTable, HiddenRelationTableStatement, OwnedPublicColumn,
        PublicRelationTable, RelationExpression,
    },
    hidden_relation_batch::{HiddenRelationBatchProverItem, HiddenRelationBatchVerifierItem},
    jolt_dory::{CommittedDoryFieldVector, DoryProverParameters, DoryVerifierParameters},
    section6_data::{
        field_from_usize, validate_claims, Section6DataError, Section6Layout, Section6MatrixClaim,
        Section6PointWitness, Section6PublicCapacity,
    },
    section6_final_opening::{
        commit_section6_field_matrix_columns_on_grid_zk,
        commit_section6_field_vector_view_on_grid_zk, Section6DoryGrid, Section6FinalOpeningError,
    },
    structured_column::{ColumnPattern, ColumnSegment, StructuredColumn},
    validity_shape::{CommittedShapeMasks, ShapeCommitStatement},
};

const POINT_DOMAIN: &[u8] = b"parcomm-tbv-compilation-v2";

#[derive(Debug)]
pub enum PointCompilationError {
    Data(Section6DataError),
    Relation(HiddenRelationError),
    LogUp(HiddenLogUpError),
    LogUpUnion(HiddenLogUpUnionError),
    Opening(Section6FinalOpeningError),
    Encoding(String),
    InvalidWitness(String),
    ProofShape,
}

impl Display for PointCompilationError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Data(error) => Display::fmt(error, formatter),
            Self::Relation(error) => Display::fmt(error, formatter),
            Self::LogUp(error) => Display::fmt(error, formatter),
            Self::LogUpUnion(error) => Display::fmt(error, formatter),
            Self::Opening(error) => Display::fmt(error, formatter),
            Self::Encoding(message) => write!(formatter, "encoding failure: {message}"),
            Self::InvalidWitness(message) => {
                write!(formatter, "invalid point compilation witness: {message}")
            }
            Self::ProofShape => formatter.write_str("invalid point compilation proof shape"),
        }
    }
}

impl std::error::Error for PointCompilationError {}

impl From<Section6DataError> for PointCompilationError {
    fn from(error: Section6DataError) -> Self {
        Self::Data(error)
    }
}

impl From<HiddenRelationError> for PointCompilationError {
    fn from(error: HiddenRelationError) -> Self {
        Self::Relation(error)
    }
}

impl From<HiddenLogUpError> for PointCompilationError {
    fn from(error: HiddenLogUpError) -> Self {
        Self::LogUp(error)
    }
}

impl From<HiddenLogUpUnionError> for PointCompilationError {
    fn from(error: HiddenLogUpUnionError) -> Self {
        Self::LogUpUnion(error)
    }
}

impl From<Section6FinalOpeningError> for PointCompilationError {
    fn from(error: Section6FinalOpeningError) -> Self {
        Self::Opening(error)
    }
}

/// Verifier-visible statement for the committed claim-value vector `C_V`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ClaimValueStatement {
    pub commitment: DoryCommitment,
    pub padded_rows: usize,
}

impl ClaimValueStatement {
    pub fn validate(&self, capacity: &Section6PublicCapacity) -> Result<(), Section6DataError> {
        capacity.validate()?;
        if self.padded_rows != capacity.row_cover()? {
            return Err(Section6DataError::InvalidClaim(
                "claim value statement does not match the public capacity".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn table(&self) -> HiddenRelationTableStatement<'_> {
        HiddenRelationTableStatement::vector(&self.commitment, self.padded_rows)
    }
}

/// Prover-only committed claimed-value vector `u` (`C_V`), padded with zeros
/// beyond `t` to the fixed public row cover.
pub struct CommittedClaimValues {
    statement: ClaimValueStatement,
    committed: CommittedDoryFieldVector,
    values: Vec<Fr>,
}

impl CommittedClaimValues {
    pub fn statement(&self) -> &ClaimValueStatement {
        &self.statement
    }

    pub fn values(&self) -> &[Fr] {
        &self.values
    }

    pub fn committed(&self) -> &CommittedDoryFieldVector {
        &self.committed
    }

    pub fn table(&self) -> HiddenRelationTable<'_> {
        HiddenRelationTable {
            values: &self.values,
            committed: &self.committed,
        }
    }
}

/// Commit the claimed-value vector `u` (`C_V`) padded to `capacity.row_cover()`.
pub fn commit_claim_values_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    capacity: &Section6PublicCapacity,
    layout: &Section6Layout,
    claims: &[Section6MatrixClaim<Fr>],
) -> Result<CommittedClaimValues, PointCompilationError> {
    layout.validate_against_capacity(capacity)?;
    validate_claims(layout, claims)?;
    let cover = capacity.row_cover()?;
    let mut values = vec![Fr::zero(); cover];
    for (row, claim) in claims.iter().enumerate() {
        values[row] = claim.value;
    }
    let committed = commit_section6_field_vector_view_on_grid_zk(parameters, grid, &values)?;
    let statement = ClaimValueStatement {
        commitment: committed.commitment.clone(),
        padded_rows: cover,
    };
    Ok(CommittedClaimValues {
        statement,
        committed,
        values,
    })
}

/// Verifier-visible statement for the committed point matrix `C_X`.
///
/// Only capacity-derived padded dimensions appear here; the active matrix count
/// `t` is hidden.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PointMatrixStatement {
    pub commitment: DoryCommitment,
    pub padded_rows: usize,
    pub padded_cols: usize,
}

impl PointMatrixStatement {
    pub fn validate(&self, capacity: &Section6PublicCapacity) -> Result<(), Section6DataError> {
        capacity.validate()?;
        if self.padded_rows != capacity.row_cover()?
            || self.padded_cols != capacity.pair_width().next_power_of_two()
        {
            return Err(Section6DataError::InvalidPoint(
                "point matrix statement does not match the public capacity".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn column(&self, logical_cols: usize, column: usize) -> HiddenRelationTableStatement<'_> {
        HiddenRelationTableStatement::matrix_column(
            &self.commitment,
            self.padded_rows,
            logical_cols,
            self.padded_cols,
            column,
        )
    }
}

/// Prover-only committed point matrix retained across the opening batch.
pub struct CommittedPointMatrix {
    statement: PointMatrixStatement,
    columns: Vec<CommittedDoryFieldVector>,
}

impl CommittedPointMatrix {
    pub fn statement(&self) -> &PointMatrixStatement {
        &self.statement
    }

    pub fn table(&self, column: usize) -> Option<HiddenRelationTable<'_>> {
        let committed = self.columns.get(column)?;
        Some(HiddenRelationTable {
            values: committed.matrix_column_values()?,
            committed,
        })
    }
}

/// Verifier-visible statement for the compiled TBV `[eta | Z]`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TbvStatement {
    pub commitment: DoryCommitment,
    pub padded_rows: usize,
    /// Width `2m` of the `Z` block.
    pub pair_width: usize,
}

impl TbvStatement {
    pub fn logical_cols(&self) -> usize {
        1 + self.pair_width
    }

    pub fn padded_cols(&self) -> usize {
        self.logical_cols().next_power_of_two()
    }

    pub fn validate(&self, capacity: &Section6PublicCapacity) -> Result<(), Section6DataError> {
        capacity.validate()?;
        if self.padded_rows != capacity.row_cover()? || self.pair_width != capacity.pair_width() {
            return Err(Section6DataError::InvalidPoint(
                "TBV statement does not match the public capacity".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn eta_column(&self) -> HiddenRelationTableStatement<'_> {
        HiddenRelationTableStatement::matrix_column(
            &self.commitment,
            self.padded_rows,
            self.logical_cols(),
            self.padded_cols(),
            0,
        )
    }

    pub fn z_column(&self, coordinate: usize) -> HiddenRelationTableStatement<'_> {
        HiddenRelationTableStatement::matrix_column(
            &self.commitment,
            self.padded_rows,
            self.logical_cols(),
            self.padded_cols(),
            1 + coordinate,
        )
    }
}

/// Prover-only committed TBV `[eta | Z]`.
pub struct CommittedTbv {
    statement: TbvStatement,
    columns: Vec<CommittedDoryFieldVector>,
}

impl CommittedTbv {
    pub fn statement(&self) -> &TbvStatement {
        &self.statement
    }

    fn table(&self, column: usize) -> Option<HiddenRelationTable<'_>> {
        let committed = self.columns.get(column)?;
        Some(HiddenRelationTable {
            values: committed.matrix_column_values()?,
            committed,
        })
    }

    pub fn eta_table(&self) -> Option<HiddenRelationTable<'_>> {
        self.table(0)
    }

    pub fn z_table(&self, coordinate: usize) -> Option<HiddenRelationTable<'_>> {
        self.table(1 + coordinate)
    }
}

/// Column offsets inside the committed auxiliary matrix
/// `[X' | Pi'_eta | gamma_r]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PointAuxColumns {
    pub pair_width: usize,
    pub eta_width: usize,
}

impl PointAuxColumns {
    pub fn new(pair_width: usize, eta_width: usize) -> Self {
        Self {
            pair_width,
            eta_width,
        }
    }

    pub fn x_selected(self, coordinate: usize) -> usize {
        coordinate
    }

    pub fn eta_prefix(self, coordinate: usize) -> usize {
        self.pair_width + coordinate
    }

    pub fn gamma_r(self) -> usize {
        self.pair_width + self.eta_width - 1
    }

    pub fn count(self) -> usize {
        self.pair_width + self.eta_width
    }

    pub fn padded_cols(self) -> usize {
        self.count().next_power_of_two()
    }
}

/// Verifier-visible statement for the committed auxiliary matrix.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PointAuxStatement {
    pub commitment: DoryCommitment,
    pub padded_rows: usize,
    pub pair_width: usize,
    pub eta_width: usize,
}

impl PointAuxStatement {
    pub fn columns(&self) -> PointAuxColumns {
        PointAuxColumns::new(self.pair_width, self.eta_width)
    }

    pub fn validate(&self, capacity: &Section6PublicCapacity) -> Result<(), Section6DataError> {
        capacity.validate()?;
        if self.pair_width != capacity.pair_width()
            || self.eta_width != capacity.eta_width()
            || self.padded_rows != capacity.row_cover()?
        {
            return Err(Section6DataError::InvalidPoint(
                "point auxiliary statement does not match the public capacity".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn column(&self, column: usize) -> HiddenRelationTableStatement<'_> {
        HiddenRelationTableStatement::matrix_column(
            &self.commitment,
            self.padded_rows,
            self.columns().count(),
            self.columns().padded_cols(),
            column,
        )
    }
}

/// Prover-only committed auxiliary matrix.
pub struct CommittedPointAux {
    statement: PointAuxStatement,
    columns: Vec<CommittedDoryFieldVector>,
}

impl CommittedPointAux {
    pub fn statement(&self) -> &PointAuxStatement {
        &self.statement
    }

    pub fn table(&self, column: usize) -> Option<HiddenRelationTable<'_>> {
        let committed = self.columns.get(column)?;
        Some(HiddenRelationTable {
            values: committed.matrix_column_values()?,
            committed,
        })
    }
}

/// Column offsets inside the committed key matrix `[q_key | t_key | V]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PointKeyColumns;

impl PointKeyColumns {
    pub const Q_KEY: usize = 0;
    pub const T_KEY: usize = 1;
    pub const POWER: usize = 2;
    pub const COUNT: usize = 3;

    pub fn padded_cols() -> usize {
        Self::COUNT.next_power_of_two()
    }
}

/// Verifier-visible statement for the committed key matrix.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PointKeyStatement {
    pub commitment: DoryCommitment,
    pub padded_rows: usize,
}

impl PointKeyStatement {
    pub fn validate(&self, capacity: &Section6PublicCapacity) -> Result<(), Section6DataError> {
        capacity.validate()?;
        if self.padded_rows != capacity.row_cover()? {
            return Err(Section6DataError::InvalidPoint(
                "point key statement does not match the public capacity".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn column(&self, column: usize) -> HiddenRelationTableStatement<'_> {
        HiddenRelationTableStatement::matrix_column(
            &self.commitment,
            self.padded_rows,
            PointKeyColumns::COUNT,
            PointKeyColumns::padded_cols(),
            column,
        )
    }
}

/// Prover-only committed key matrix.
pub struct CommittedPointKeys {
    statement: PointKeyStatement,
    columns: Vec<CommittedDoryFieldVector>,
}

impl CommittedPointKeys {
    pub fn statement(&self) -> &PointKeyStatement {
        &self.statement
    }

    pub fn table(&self, column: usize) -> Option<HiddenRelationTable<'_>> {
        let committed = self.columns.get(column)?;
        Some(HiddenRelationTable {
            values: committed.matrix_column_values()?,
            committed,
        })
    }
}

/// Serializable point-compilation reduction with no PCS opening embedded.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PointCompilationProof {
    pub aux: PointAuxStatement,
    pub keys: PointKeyStatement,
    pub lookup: HiddenLogUpHeterogeneousReductionProof,
}

/// Prover-side deferred openings produced by one point compilation.
pub struct PointProverOpenings<'a> {
    pub lookup: HiddenLogUpHeterogeneousProverOpeningState<'a>,
}

/// Verifier-side deferred openings mirroring the prover structure.
pub struct PointVerifierOpenings<'a> {
    pub lookup: HiddenLogUpHeterogeneousVerifierOpeningState<'a>,
}

/// Challenges derived after `C_X`, `C_V`, `C_zeta`, and `aux` are committed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PointChallenges {
    pub vartheta: Fr,
    pub theta_z: Fr,
    pub eta_combine: Fr,
    pub zeroing_combine: Fr,
}

fn encode_with_length(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn encode_serde<T: Serialize>(hasher: &mut Sha256, value: &T) -> Result<(), PointCompilationError> {
    let bytes = bincode::serialize(value)
        .map_err(|error| PointCompilationError::Encoding(error.to_string()))?;
    encode_with_length(hasher, &bytes);
    Ok(())
}

fn sample_nontrivial(binding: &[u8; 32], tag: &[u8]) -> Fr {
    let mut counter = 0_u64;
    loop {
        let mut hasher = Sha256::new();
        hasher.update(b"parcomm-tbv-compilation-challenge-v2");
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

/// Derive compilation challenges solely from public capacities and commitments.
#[allow(clippy::too_many_arguments)]
pub fn derive_point_challenges(
    label: &[u8],
    capacity: &Section6PublicCapacity,
    shape_statement: &ShapeCommitStatement,
    x_statement: &PointMatrixStatement,
    value_statement: &ClaimValueStatement,
    tbv_statement: &TbvStatement,
    aux_statement: &PointAuxStatement,
    batch_point: &[Fr],
) -> Result<(PointChallenges, [u8; 32]), PointCompilationError> {
    let mut hasher = Sha256::new();
    hasher.update(POINT_DOMAIN);
    encode_with_length(&mut hasher, label);
    encode_serde(&mut hasher, capacity)?;
    encode_serde(&mut hasher, shape_statement)?;
    encode_serde(&mut hasher, x_statement)?;
    encode_serde(&mut hasher, value_statement)?;
    encode_serde(&mut hasher, tbv_statement)?;
    encode_serde(&mut hasher, aux_statement)?;
    let mut point_bytes = Vec::new();
    for coordinate in batch_point {
        coordinate
            .serialize_compressed(&mut point_bytes)
            .map_err(|error| PointCompilationError::Encoding(error.to_string()))?;
    }
    encode_with_length(&mut hasher, &point_bytes);
    let binding: [u8; 32] = hasher.finalize().into();
    let challenges = PointChallenges {
        vartheta: sample_nontrivial(&binding, b"vartheta-source"),
        theta_z: sample_nontrivial(&binding, b"theta-compaction"),
        eta_combine: sample_nontrivial(&binding, b"eta-combine"),
        zeroing_combine: sample_nontrivial(&binding, b"zeroing-combine"),
    };
    Ok((challenges, binding))
}

fn key_binding(
    binding: &[u8; 32],
    keys: &PointKeyStatement,
) -> Result<[u8; 32], PointCompilationError> {
    let mut hasher = Sha256::new();
    hasher.update(b"parcomm-tbv-compilation-keys-v2");
    hasher.update(binding);
    encode_serde(&mut hasher, keys)?;
    Ok(hasher.finalize().into())
}

fn scoped_label(role: &[u8], binding: &[u8; 32]) -> Vec<u8> {
    let mut output = Vec::with_capacity(POINT_DOMAIN.len() + role.len() + 32 + 16);
    output.extend_from_slice(POINT_DOMAIN);
    output.extend_from_slice(&(role.len() as u64).to_le_bytes());
    output.extend_from_slice(role);
    output.extend_from_slice(binding);
    output
}

/// Commit the claim-point matrix `X` (`C_X`) padded to `capacity.row_cover()`.
pub fn commit_point_matrix_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    capacity: &Section6PublicCapacity,
    layout: &Section6Layout,
    claims: &[Section6MatrixClaim<Fr>],
) -> Result<CommittedPointMatrix, PointCompilationError> {
    layout.validate_against_capacity(capacity)?;
    validate_claims(layout, claims)?;
    let rows = capacity.row_cover()?;
    let m = capacity.point_log();
    let pair = capacity.pair_width();
    let column_values = (0..pair)
        .map(|col| {
            let mut column = vec![Fr::zero(); rows];
            for (row, claim) in claims.iter().enumerate() {
                column[row] = if col < m {
                    claim.right_point[col]
                } else {
                    claim.left_point[col - m]
                };
            }
            column
        })
        .collect::<Vec<_>>();
    let column_slices = column_values.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let padded_cols = pair.next_power_of_two();
    let columns = commit_section6_field_matrix_columns_on_grid_zk(
        parameters,
        grid,
        &column_slices,
        padded_cols,
    )?;
    let commitment = columns
        .first()
        .map(|column| column.commitment.clone())
        .ok_or(PointCompilationError::ProofShape)?;
    Ok(CommittedPointMatrix {
        statement: PointMatrixStatement {
            commitment,
            padded_rows: rows,
            padded_cols,
        },
        columns,
    })
}

/// Commit the compiled TBV `[eta | Z]` on the shared grid.
pub fn commit_tbv_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    capacity: &Section6PublicCapacity,
    witness: &Section6PointWitness<Fr>,
) -> Result<CommittedTbv, PointCompilationError> {
    let rows = capacity.row_cover()?;
    let pair = capacity.pair_width();
    if witness.eta.padded_len != rows
        || witness.z.padded_rows != rows
        || witness.z.logical_cols != pair
    {
        return Err(PointCompilationError::InvalidWitness(
            "TBV witness does not match the capacity row cover".to_owned(),
        ));
    }
    let mut column_slices = Vec::with_capacity(1 + pair);
    column_slices.push(witness.eta.values.as_slice());
    column_slices.extend(witness.z.padded_columns());
    let padded_cols = (1 + pair).next_power_of_two();
    let columns = commit_section6_field_matrix_columns_on_grid_zk(
        parameters,
        grid,
        &column_slices,
        padded_cols,
    )?;
    let commitment = columns
        .first()
        .map(|column| column.commitment.clone())
        .ok_or(PointCompilationError::ProofShape)?;
    Ok(CommittedTbv {
        statement: TbvStatement {
            commitment,
            padded_rows: rows,
            pair_width: pair,
        },
        columns,
    })
}

/// Commit the auxiliary matrix `[X' | Pi'_eta | gamma_r]`.
pub fn commit_point_aux_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    capacity: &Section6PublicCapacity,
    witness: &Section6PointWitness<Fr>,
) -> Result<CommittedPointAux, PointCompilationError> {
    let rows = capacity.row_cover()?;
    let pair = capacity.pair_width();
    let eta_width = capacity.eta_width();
    if witness.x_selected.padded_rows != rows
        || witness.x_selected.logical_cols != pair
        || witness.eta_prefix.padded_rows != rows
        || witness.eta_prefix.logical_cols != eta_width - 1
        || witness.gamma_r.padded_len != rows
    {
        return Err(PointCompilationError::InvalidWitness(
            "point auxiliary witness does not match the capacity row cover".to_owned(),
        ));
    }
    let columns_layout = PointAuxColumns::new(pair, eta_width);
    let mut column_slices = Vec::with_capacity(columns_layout.count());
    column_slices.extend(witness.x_selected.padded_columns());
    column_slices.extend(witness.eta_prefix.padded_columns());
    column_slices.push(witness.gamma_r.values.as_slice());
    debug_assert_eq!(column_slices.len(), columns_layout.count());
    let columns = commit_section6_field_matrix_columns_on_grid_zk(
        parameters,
        grid,
        &column_slices,
        columns_layout.padded_cols(),
    )?;
    let commitment = columns
        .first()
        .map(|column| column.commitment.clone())
        .ok_or(PointCompilationError::ProofShape)?;
    Ok(CommittedPointAux {
        statement: PointAuxStatement {
            commitment,
            padded_rows: rows,
            pair_width: pair,
            eta_width,
        },
        columns,
    })
}

/// Build and commit `[q_key | t_key | V]` after compilation challenges are fixed.
#[allow(clippy::too_many_arguments)]
pub fn commit_point_keys_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    label: &[u8],
    shapes: &CommittedShapeMasks,
    x: &CommittedPointMatrix,
    values: &CommittedClaimValues,
    tbv: &CommittedTbv,
    aux: &CommittedPointAux,
    batch_point: &[Fr],
) -> Result<CommittedPointKeys, PointCompilationError> {
    let capacity = shapes.capacity();
    let layout = shapes.layout();
    let rows = layout.bucket_count;
    let cover = capacity.row_cover()?;
    let pair = capacity.pair_width();
    let (challenges, _) = derive_point_challenges(
        label,
        capacity,
        shapes.statement(),
        x.statement(),
        values.statement(),
        tbv.statement(),
        aux.statement(),
        batch_point,
    )?;
    let metadata = shapes.metadata();
    let aux_columns = aux.statement.columns();

    let mut vartheta_powers = Vec::with_capacity(pair);
    let mut current = challenges.vartheta;
    for _ in 0..pair {
        vartheta_powers.push(current);
        current *= challenges.vartheta;
    }

    let mut q_key = vec![Fr::zero(); cover];
    for h in 0..pair {
        let column = aux
            .table(aux_columns.x_selected(h))
            .ok_or(PointCompilationError::ProofShape)?;
        let weight = vartheta_powers[h];
        for (value, entry) in q_key.iter_mut().zip(column.values) {
            *value += weight * entry;
        }
    }
    for (row, value) in q_key.iter_mut().take(rows).enumerate() {
        *value += field_from_usize::<Fr>(metadata.tau[row]);
    }

    let mut t_key = vec![Fr::zero(); cover];
    for h in 0..pair {
        let column = x.table(h).ok_or(PointCompilationError::ProofShape)?;
        let weight = vartheta_powers[h];
        for (value, entry) in t_key.iter_mut().zip(column.values) {
            *value += weight * entry;
        }
    }
    for (row, value) in t_key.iter_mut().take(layout.matrix_count).enumerate() {
        *value += field_from_usize::<Fr>(row + 1);
    }

    // V = theta_z^{gamma_r}; inactive rows carry exponent-zero pair (0, 1).
    let mut power = vec![Fr::one(); cover];
    for (row, value) in power.iter_mut().take(rows).enumerate() {
        *value = challenges.theta_z.pow([metadata.gamma_r[row] as u64]);
    }

    let column_slices = [q_key.as_slice(), t_key.as_slice(), power.as_slice()];
    let columns = commit_section6_field_matrix_columns_on_grid_zk(
        parameters,
        grid,
        &column_slices,
        PointKeyColumns::padded_cols(),
    )?;
    let commitment = columns
        .first()
        .map(|column| column.commitment.clone())
        .ok_or(PointCompilationError::ProofShape)?;
    Ok(CommittedPointKeys {
        statement: PointKeyStatement {
            commitment,
            padded_rows: cover,
        },
        columns,
    })
}

/// Public columns determined solely by [`Section6PublicCapacity`] and
/// [`PointChallenges`].
pub struct PointPublicTables {
    /// `i + 1` on `[0, max_matrices)`, `0` afterwards (masked by committed `active_mat`).
    pub source_row_ids: OwnedPublicColumn,
    /// Table parts enumerating exponents `h in [0, m]`.
    pub exponent_parts: Vec<OwnedPublicColumn>,
    /// Table parts enumerating `theta_z^h`.
    pub power_parts: Vec<OwnedPublicColumn>,
}

impl PointPublicTables {
    pub fn derive(
        capacity: &Section6PublicCapacity,
        challenges: &PointChallenges,
        materialize: bool,
    ) -> Result<Self, PointCompilationError> {
        capacity.validate()?;
        let cover = capacity.row_cover()?;
        let column =
            |segments: Vec<ColumnSegment>| -> Result<StructuredColumn, PointCompilationError> {
                StructuredColumn::with_zero_tail(cover, segments, Vec::new())
                    .map_err(|error| PointCompilationError::Encoding(error.to_string()))
            };
        let owned = |col: StructuredColumn| -> OwnedPublicColumn {
            OwnedPublicColumn::new(col, materialize)
        };

        let source_row_ids = owned(column(vec![ColumnSegment {
            len: capacity.max_matrices,
            pattern: ColumnPattern::RowIndex { start: Fr::one() },
        }])?);

        let table_len = capacity.point_log() + 1;
        let part_count = table_len.div_ceil(cover);
        let mut exponent_parts = Vec::with_capacity(part_count);
        let mut power_parts = Vec::with_capacity(part_count);
        for part in 0..part_count {
            let first = part * cover;
            let live = (table_len - first).min(cover);
            let mut exponent_segments = vec![ColumnSegment {
                len: live,
                pattern: ColumnPattern::RowIndex {
                    start: field_from_usize(first),
                },
            }];
            let mut power_segments = vec![ColumnSegment {
                len: live,
                pattern: ColumnPattern::Geometric {
                    scale: challenges.theta_z.pow([first as u64]),
                    ratio: challenges.theta_z,
                },
            }];
            if live < cover {
                exponent_segments.push(ColumnSegment {
                    len: cover - live,
                    pattern: ColumnPattern::Constant(Fr::zero()),
                });
                power_segments.push(ColumnSegment {
                    len: cover - live,
                    pattern: ColumnPattern::Constant(Fr::one()),
                });
            }
            exponent_parts.push(owned(column(exponent_segments)?));
            power_parts.push(owned(column(power_segments)?));
        }

        Ok(Self {
            source_row_ids,
            exponent_parts,
            power_parts,
        })
    }
}

/// Symbolic operand references resolved by both prover and verifier.
#[derive(Clone, Copy)]
enum PointTableRef {
    ActiveMat,
    ActiveBucket,
    DEta(usize),
    DZ(usize),
    X(usize),
    ClaimValue,
    AuxX(usize),
    EtaPrefix(usize),
    GammaR,
    TbvEta,
    TbvZ(usize),
    QKey,
    TKey,
    Power,
}

#[derive(Clone, Copy)]
enum PointPublicRef {
    SourceRowIds,
}

struct PointIdentityItem {
    hidden: Vec<PointTableRef>,
    publics: Vec<PointPublicRef>,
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

/// The closed compilation identity batch shared by both sides.
fn point_identity_items(
    capacity: &Section6PublicCapacity,
    challenges: &PointChallenges,
    batch_point: &[Fr],
) -> Vec<PointIdentityItem> {
    let m = capacity.point_log();
    let pair = capacity.pair_width();
    let q = capacity.eta_width();
    let d = capacity.tau_log();
    let mut items = Vec::new();

    // 1. Inactive-matrix zeroing of claimed values `u` and source points `X`:
    //    (1 - active_mat) * (u + sum_h w^{h+1} X[h]) = 0.
    {
        let mut hidden = vec![PointTableRef::ActiveMat, PointTableRef::ClaimValue];
        hidden.extend((0..pair).map(PointTableRef::X));
        let mut weighted = expr_table(1);
        let mut weight = challenges.zeroing_combine;
        for h in 0..pair {
            weighted = weighted.add(expr_constant(weight).mul(expr_table(2 + h)));
            weight *= challenges.zeroing_combine;
        }
        items.push(PointIdentityItem {
            hidden,
            publics: Vec::new(),
            expression: expr_one().sub(expr_table(0)).mul(weighted),
        });
    }

    // 2. Inactive-bucket zeroing of gathered source points `X'`:
    //    (1 - active_bucket) * sum_h w^h X'[h] = 0.
    {
        let mut hidden = vec![PointTableRef::ActiveBucket];
        hidden.extend((0..pair).map(PointTableRef::AuxX));
        let mut weighted = expr_constant(Fr::zero());
        let mut weight = Fr::one();
        for h in 0..pair {
            weighted = weighted.add(expr_constant(weight).mul(expr_table(1 + h)));
            weight *= challenges.zeroing_combine;
        }
        items.push(PointIdentityItem {
            hidden,
            publics: Vec::new(),
            expression: expr_one().sub(expr_table(0)).mul(weighted),
        });
    }

    // 3. gamma_r = sum_{h<m} D_Z[h].
    {
        let mut hidden = vec![PointTableRef::GammaR];
        hidden.extend((0..m).map(PointTableRef::DZ));
        let mut expression = expr_table(0);
        for h in 0..m {
            expression = expression.sub(expr_table(1 + h));
        }
        items.push(PointIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 4. q_key = active_bucket + <D_tau, 2> + <X', vartheta-powers>.
    {
        let mut hidden = vec![PointTableRef::QKey, PointTableRef::ActiveBucket];
        hidden.extend((0..d).map(|bit| PointTableRef::DEta(pair + bit)));
        hidden.extend((0..pair).map(PointTableRef::AuxX));
        let mut expression = expr_table(0).sub(expr_table(1));
        for bit in 0..d {
            expression = expression.sub(
                expr_constant(field_from_usize::<Fr>(1_usize << bit)).mul(expr_table(2 + bit)),
            );
        }
        let mut weight = challenges.vartheta;
        for h in 0..pair {
            expression = expression.sub(expr_constant(weight).mul(expr_table(2 + d + h)));
            weight *= challenges.vartheta;
        }
        items.push(PointIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 5. t_key = active_mat * source_row_ids + <X, vartheta-powers>.
    {
        let mut hidden = vec![PointTableRef::TKey, PointTableRef::ActiveMat];
        hidden.extend((0..pair).map(PointTableRef::X));
        let row_ids = 2 + pair;
        let mut expression = expr_table(0).sub(expr_table(1).mul(expr_table(row_ids)));
        let mut weight = challenges.vartheta;
        for h in 0..pair {
            expression = expression.sub(expr_constant(weight).mul(expr_table(2 + h)));
            weight *= challenges.vartheta;
        }
        items.push(PointIdentityItem {
            hidden,
            publics: vec![PointPublicRef::SourceRowIds],
            expression,
        });
    }

    // 6. Eta chain: Pi'_eta[h] = F_h * Pi'_eta[h-1].
    {
        let mut hidden = (0..q - 1).map(PointTableRef::EtaPrefix).collect::<Vec<_>>();
        hidden.extend((0..q - 1).map(PointTableRef::DEta));
        hidden.extend((0..pair.min(q - 1)).map(PointTableRef::AuxX));
        let deta_base = q - 1;
        let x_base = 2 * (q - 1);
        let mut expression = expr_constant(Fr::zero());
        let mut weight = Fr::one();
        for h in 0..q - 1 {
            let factor = if h < pair {
                expr_one()
                    .sub(expr_table(deta_base + h))
                    .add(expr_table(deta_base + h).mul(expr_table(x_base + h)))
            } else {
                expr_one().add(
                    expr_constant(batch_point[h - pair] - Fr::one()).mul(expr_table(deta_base + h)),
                )
            };
            let previous = if h == 0 {
                expr_one()
            } else {
                expr_table(h - 1)
            };
            expression =
                expression.add(expr_constant(weight).mul(expr_table(h).sub(factor.mul(previous))));
            weight *= challenges.eta_combine;
        }
        items.push(PointIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    // 7. Chain closure masked by committed active_bucket:
    //    eta = active_bucket * (1 + (x_{d-1} - 1) D_eta[q-1]) * Pi'_eta[q-2].
    {
        let hidden = vec![
            PointTableRef::TbvEta,
            PointTableRef::ActiveBucket,
            PointTableRef::EtaPrefix(q - 2),
            PointTableRef::DEta(q - 1),
        ];
        let factor =
            expr_one().add(expr_constant(batch_point[d - 1] - Fr::one()).mul(expr_table(3)));
        items.push(PointIdentityItem {
            hidden,
            publics: Vec::new(),
            expression: expr_table(0).sub(expr_table(1).mul(factor).mul(expr_table(2))),
        });
    }

    // 8. Compaction identity for Z.
    {
        let mut hidden = (0..pair).map(PointTableRef::TbvZ).collect::<Vec<_>>();
        hidden.extend((0..pair).map(PointTableRef::DZ));
        hidden.extend((0..pair).map(PointTableRef::AuxX));
        hidden.push(PointTableRef::Power);
        let dz_base = pair;
        let x_base = 2 * pair;
        let power = 3 * pair;
        let mut expression = expr_constant(Fr::zero());
        let mut weight = Fr::one();
        for c in 0..pair {
            expression = expression.add(expr_constant(weight).mul(expr_table(c)));
            weight *= challenges.theta_z;
        }
        let mut weight = Fr::one();
        for h in 0..m {
            expression = expression.sub(
                expr_constant(weight)
                    .mul(expr_table(dz_base + h))
                    .mul(expr_table(x_base + h)),
            );
            weight *= challenges.theta_z;
        }
        let inverse_shift = challenges
            .theta_z
            .pow([m as u64])
            .inverse()
            .expect("theta_z is nonzero");
        let mut row_block = expr_constant(Fr::zero());
        let mut weight = challenges.theta_z.pow([m as u64]);
        for h in 0..m {
            row_block = row_block.add(
                expr_constant(weight)
                    .mul(expr_table(dz_base + m + h))
                    .mul(expr_table(x_base + m + h)),
            );
            weight *= challenges.theta_z;
        }
        expression = expression.sub(
            expr_constant(inverse_shift)
                .mul(expr_table(power))
                .mul(row_block),
        );
        items.push(PointIdentityItem {
            hidden,
            publics: Vec::new(),
            expression,
        });
    }

    items
}

/// Caller-owned backing storage for one deferred identity batch.
pub struct IdentityPlan<'a, T> {
    items: Vec<IdentityPlanItem<'a, T>>,
}

struct IdentityPlanItem<'a, T> {
    tables: Vec<T>,
    publics: Vec<PublicRelationTable<'a>>,
    expression: RelationExpression,
}

impl<'a, T> IdentityPlan<'a, T> {
    pub(crate) fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub(crate) fn push(
        &mut self,
        tables: Vec<T>,
        publics: Vec<PublicRelationTable<'a>>,
        expression: RelationExpression,
    ) {
        self.items.push(IdentityPlanItem {
            tables,
            publics,
            expression,
        });
    }

    pub(crate) fn prover_items(&'a self) -> Vec<HiddenRelationBatchProverItem<'a>>
    where
        T: AsProverTable<'a>,
    {
        self.items
            .iter()
            .map(|item| HiddenRelationBatchProverItem {
                tables: T::as_table_slice(&item.tables),
                public_tables: &item.publics,
                expression: &item.expression,
            })
            .collect()
    }

    pub(crate) fn verifier_items(&'a self) -> Vec<HiddenRelationBatchVerifierItem<'a>>
    where
        T: AsVerifierTable<'a>,
    {
        self.items
            .iter()
            .map(|item| HiddenRelationBatchVerifierItem {
                tables: T::as_table_slice(&item.tables),
                public_tables: &item.publics,
                expression: &item.expression,
            })
            .collect()
    }
}

pub(crate) trait AsProverTable<'a>: Sized {
    fn as_table_slice(tables: &'a [Self]) -> &'a [HiddenRelationTable<'a>];
}

impl<'a> AsProverTable<'a> for HiddenRelationTable<'a> {
    fn as_table_slice(tables: &'a [Self]) -> &'a [HiddenRelationTable<'a>] {
        tables
    }
}

pub(crate) trait AsVerifierTable<'a>: Sized {
    fn as_table_slice(tables: &'a [Self]) -> &'a [HiddenRelationTableStatement<'a>];
}

impl<'a> AsVerifierTable<'a> for HiddenRelationTableStatement<'a> {
    fn as_table_slice(tables: &'a [Self]) -> &'a [HiddenRelationTableStatement<'a>] {
        tables
    }
}

pub type PointProverPlan<'a> = IdentityPlan<'a, HiddenRelationTable<'a>>;
pub type PointVerifierPlan<'a> = IdentityPlan<'a, HiddenRelationTableStatement<'a>>;

fn resolve_prover_table<'a>(
    shapes: &'a CommittedShapeMasks,
    x: &'a CommittedPointMatrix,
    values: &'a CommittedClaimValues,
    tbv: &'a CommittedTbv,
    aux: &'a CommittedPointAux,
    keys: &'a CommittedPointKeys,
    reference: &PointTableRef,
) -> Result<HiddenRelationTable<'a>, PointCompilationError> {
    let aux_columns = aux.statement.columns();
    let table = match reference {
        PointTableRef::ActiveMat => shapes.active_mat_table(),
        PointTableRef::ActiveBucket => shapes.active_bucket_table(),
        PointTableRef::DEta(h) => shapes.d_eta_table(*h),
        PointTableRef::DZ(h) => shapes.d_z_table(*h),
        PointTableRef::X(h) => x.table(*h),
        PointTableRef::ClaimValue => Some(values.table()),
        PointTableRef::AuxX(h) => aux.table(aux_columns.x_selected(*h)),
        PointTableRef::EtaPrefix(h) => aux.table(aux_columns.eta_prefix(*h)),
        PointTableRef::GammaR => aux.table(aux_columns.gamma_r()),
        PointTableRef::TbvEta => tbv.eta_table(),
        PointTableRef::TbvZ(c) => tbv.z_table(*c),
        PointTableRef::QKey => keys.table(PointKeyColumns::Q_KEY),
        PointTableRef::TKey => keys.table(PointKeyColumns::T_KEY),
        PointTableRef::Power => keys.table(PointKeyColumns::POWER),
    };
    table.ok_or(PointCompilationError::ProofShape)
}

#[allow(clippy::too_many_arguments)]
fn resolve_verifier_table<'a>(
    capacity: &Section6PublicCapacity,
    shape_statement: &'a ShapeCommitStatement,
    x_statement: &'a PointMatrixStatement,
    value_statement: &'a ClaimValueStatement,
    tbv_statement: &'a TbvStatement,
    aux_statement: &'a PointAuxStatement,
    key_statement: &'a PointKeyStatement,
    reference: &PointTableRef,
) -> HiddenRelationTableStatement<'a> {
    let aux_columns = aux_statement.columns();
    match reference {
        PointTableRef::ActiveMat => shape_statement.active_mat_column(),
        PointTableRef::ActiveBucket => shape_statement.active_bucket_column(),
        PointTableRef::DEta(h) => shape_statement.d_eta_column(*h),
        PointTableRef::DZ(h) => shape_statement.d_z_column(*h),
        PointTableRef::X(h) => x_statement.column(capacity.pair_width(), *h),
        PointTableRef::ClaimValue => value_statement.table(),
        PointTableRef::AuxX(h) => aux_statement.column(aux_columns.x_selected(*h)),
        PointTableRef::EtaPrefix(h) => aux_statement.column(aux_columns.eta_prefix(*h)),
        PointTableRef::GammaR => aux_statement.column(aux_columns.gamma_r()),
        PointTableRef::TbvEta => tbv_statement.eta_column(),
        PointTableRef::TbvZ(c) => tbv_statement.z_column(*c),
        PointTableRef::QKey => key_statement.column(PointKeyColumns::Q_KEY),
        PointTableRef::TKey => key_statement.column(PointKeyColumns::T_KEY),
        PointTableRef::Power => key_statement.column(PointKeyColumns::POWER),
    }
}

fn resolve_public<'a>(
    publics: &'a PointPublicTables,
    reference: &PointPublicRef,
) -> PublicRelationTable<'a> {
    match reference {
        PointPublicRef::SourceRowIds => publics.source_row_ids.table(),
    }
}

/// Build the caller-owned prover identity plan for one point compilation.
#[allow(clippy::too_many_arguments)]
pub fn build_point_prover_plan<'a>(
    shapes: &'a CommittedShapeMasks,
    x: &'a CommittedPointMatrix,
    values: &'a CommittedClaimValues,
    tbv: &'a CommittedTbv,
    aux: &'a CommittedPointAux,
    keys: &'a CommittedPointKeys,
    publics: &'a PointPublicTables,
    challenges: &PointChallenges,
    batch_point: &[Fr],
) -> Result<PointProverPlan<'a>, PointCompilationError> {
    let items = point_identity_items(shapes.capacity(), challenges, batch_point);
    let mut plan = IdentityPlan::new();
    for item in items {
        let tables = item
            .hidden
            .iter()
            .map(|reference| resolve_prover_table(shapes, x, values, tbv, aux, keys, reference))
            .collect::<Result<Vec<_>, _>>()?;
        let public_tables = item
            .publics
            .iter()
            .map(|reference| resolve_public(publics, reference))
            .collect::<Vec<_>>();
        plan.push(tables, public_tables, item.expression);
    }
    Ok(plan)
}

/// Build the caller-owned verifier identity plan for one point compilation.
#[allow(clippy::too_many_arguments)]
pub fn build_point_verifier_plan<'a>(
    capacity: &Section6PublicCapacity,
    shape_statement: &'a ShapeCommitStatement,
    x_statement: &'a PointMatrixStatement,
    value_statement: &'a ClaimValueStatement,
    tbv_statement: &'a TbvStatement,
    aux_statement: &'a PointAuxStatement,
    key_statement: &'a PointKeyStatement,
    publics: &'a PointPublicTables,
    challenges: &PointChallenges,
    batch_point: &[Fr],
) -> Result<PointVerifierPlan<'a>, PointCompilationError> {
    value_statement.validate(capacity)?;
    aux_statement.validate(capacity)?;
    key_statement.validate(capacity)?;
    let items = point_identity_items(capacity, challenges, batch_point);
    let mut plan = IdentityPlan::new();
    for item in items {
        let tables = item
            .hidden
            .iter()
            .map(|reference| {
                resolve_verifier_table(
                    capacity,
                    shape_statement,
                    x_statement,
                    value_statement,
                    tbv_statement,
                    aux_statement,
                    key_statement,
                    reference,
                )
            })
            .collect::<Vec<_>>();
        let public_tables = item
            .publics
            .iter()
            .map(|reference| resolve_public(publics, reference))
            .collect::<Vec<_>>();
        plan.push(tables, public_tables, item.expression);
    }
    Ok(plan)
}

/// Reduce the complete point compilation while deferring every Dory opening.
#[allow(clippy::too_many_arguments)]
pub fn prove_point_compilation_deferred<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    shapes: &'a CommittedShapeMasks,
    x: &'a CommittedPointMatrix,
    values: &'a CommittedClaimValues,
    tbv: &'a CommittedTbv,
    aux: &'a CommittedPointAux,
    keys: &'a CommittedPointKeys,
    publics: &'a PointPublicTables,
    batch_point: &[Fr],
    rng: &mut impl RngCore,
) -> Result<(PointCompilationProof, PointProverOpenings<'a>), PointCompilationError> {
    prove_point_compilation_with_lookup_families_deferred(
        label,
        parameters,
        grid,
        shapes,
        x,
        values,
        tbv,
        aux,
        keys,
        publics,
        batch_point,
        Vec::new(),
        rng,
    )
}

/// Reduce point compilation together with additional tagged lookup families.
#[allow(clippy::too_many_arguments)]
pub fn prove_point_compilation_with_lookup_families_deferred<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    shapes: &'a CommittedShapeMasks,
    x: &'a CommittedPointMatrix,
    values: &'a CommittedClaimValues,
    tbv: &'a CommittedTbv,
    aux: &'a CommittedPointAux,
    keys: &'a CommittedPointKeys,
    publics: &'a PointPublicTables,
    batch_point: &[Fr],
    mut additional_lookup_families: Vec<HiddenLogUpUnionProverFamilyData<'a>>,
    rng: &mut impl RngCore,
) -> Result<(PointCompilationProof, PointProverOpenings<'a>), PointCompilationError> {
    let capacity = shapes.capacity();
    let (_, binding) = derive_point_challenges(
        label,
        capacity,
        shapes.statement(),
        x.statement(),
        values.statement(),
        tbv.statement(),
        aux.statement(),
        batch_point,
    )?;
    let binding = key_binding(&binding, keys.statement())?;

    let q_key_table = keys
        .table(PointKeyColumns::Q_KEY)
        .ok_or(PointCompilationError::ProofShape)?;
    let t_key_table = keys
        .table(PointKeyColumns::T_KEY)
        .ok_or(PointCompilationError::ProofShape)?;
    let source_query = vec![vec![MixedLogUpColumn::Hidden(q_key_table)]];
    let source_tables = vec![vec![MixedLogUpColumn::Hidden(t_key_table)]];
    let gamma_r_table = aux
        .table(aux.statement.columns().gamma_r())
        .ok_or(PointCompilationError::ProofShape)?;
    let power_table = keys
        .table(PointKeyColumns::POWER)
        .ok_or(PointCompilationError::ProofShape)?;
    let power_query = vec![vec![
        MixedLogUpColumn::Hidden(gamma_r_table),
        MixedLogUpColumn::Hidden(power_table),
    ]];
    let power_tables = publics
        .exponent_parts
        .iter()
        .zip(&publics.power_parts)
        .map(|(exponent, value)| {
            vec![
                MixedLogUpColumn::Public(exponent.table()),
                MixedLogUpColumn::Public(value.table()),
            ]
        })
        .collect::<Vec<_>>();
    let mut families = vec![
        HiddenLogUpUnionProverFamilyData {
            query_parts: source_query,
            table_parts: source_tables,
            query_hidden_parts: vec![vec![q_key_table]],
            table_hidden_parts: vec![vec![t_key_table]],
        },
        HiddenLogUpUnionProverFamilyData {
            query_parts: power_query,
            table_hidden_parts: vec![Vec::new(); power_tables.len()],
            table_parts: power_tables,
            query_hidden_parts: vec![vec![gamma_r_table, power_table]],
        },
    ];
    families.append(&mut additional_lookup_families);
    let (lookup, lookup_state) = prove_hidden_logup_union_family_data_deferred_on_grid(
        &scoped_label(b"lookup-union", &binding),
        parameters,
        grid,
        &families,
        rng,
    )?;

    Ok((
        PointCompilationProof {
            aux: aux.statement.clone(),
            keys: keys.statement.clone(),
            lookup,
        },
        PointProverOpenings {
            lookup: lookup_state,
        },
    ))
}

/// Verify the deferred point compilation from public capacities and commitments only.
#[allow(clippy::too_many_arguments)]
pub fn verify_point_compilation_deferred<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    grid: &Section6DoryGrid,
    capacity: &Section6PublicCapacity,
    shape_statement: &'a ShapeCommitStatement,
    x_statement: &'a PointMatrixStatement,
    value_statement: &'a ClaimValueStatement,
    tbv_statement: &'a TbvStatement,
    publics: &'a PointPublicTables,
    batch_point: &[Fr],
    proof: &'a PointCompilationProof,
) -> Result<PointVerifierOpenings<'a>, PointCompilationError> {
    verify_point_compilation_with_lookup_families_deferred(
        label,
        parameters,
        grid,
        capacity,
        shape_statement,
        x_statement,
        value_statement,
        tbv_statement,
        publics,
        batch_point,
        proof,
        Vec::new(),
    )
}

/// Verify point compilation together with additional tagged lookup families.
#[allow(clippy::too_many_arguments)]
pub fn verify_point_compilation_with_lookup_families_deferred<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    grid: &Section6DoryGrid,
    capacity: &Section6PublicCapacity,
    shape_statement: &'a ShapeCommitStatement,
    x_statement: &'a PointMatrixStatement,
    value_statement: &'a ClaimValueStatement,
    tbv_statement: &'a TbvStatement,
    publics: &'a PointPublicTables,
    batch_point: &[Fr],
    proof: &'a PointCompilationProof,
    mut additional_lookup_families: Vec<HiddenLogUpUnionVerifierFamilyData<'a>>,
) -> Result<PointVerifierOpenings<'a>, PointCompilationError> {
    capacity.validate()?;
    shape_statement.validate(capacity)?;
    x_statement.validate(capacity)?;
    value_statement.validate(capacity)?;
    tbv_statement.validate(capacity)?;
    proof.aux.validate(capacity)?;
    proof.keys.validate(capacity)?;
    let (_, binding) = derive_point_challenges(
        label,
        capacity,
        shape_statement,
        x_statement,
        value_statement,
        tbv_statement,
        &proof.aux,
        batch_point,
    )?;
    let binding = key_binding(&binding, &proof.keys)?;

    let source_query = vec![vec![MixedLogUpColumnStatement::Hidden(
        proof.keys.column(PointKeyColumns::Q_KEY),
    )]];
    let source_tables = vec![vec![MixedLogUpColumnStatement::Hidden(
        proof.keys.column(PointKeyColumns::T_KEY),
    )]];
    let power_query = vec![vec![
        MixedLogUpColumnStatement::Hidden(proof.aux.column(proof.aux.columns().gamma_r())),
        MixedLogUpColumnStatement::Hidden(proof.keys.column(PointKeyColumns::POWER)),
    ]];
    let power_tables = publics
        .exponent_parts
        .iter()
        .zip(&publics.power_parts)
        .map(|(exponent, value)| {
            vec![
                MixedLogUpColumnStatement::Public(exponent.table()),
                MixedLogUpColumnStatement::Public(value.table()),
            ]
        })
        .collect::<Vec<_>>();
    let mut families = vec![
        HiddenLogUpUnionVerifierFamilyData {
            query_parts: source_query,
            table_parts: source_tables,
            query_hidden_parts: vec![vec![proof.keys.column(PointKeyColumns::Q_KEY)]],
            table_hidden_parts: vec![vec![proof.keys.column(PointKeyColumns::T_KEY)]],
        },
        HiddenLogUpUnionVerifierFamilyData {
            query_parts: power_query,
            table_hidden_parts: vec![Vec::new(); power_tables.len()],
            table_parts: power_tables,
            query_hidden_parts: vec![vec![
                proof.aux.column(proof.aux.columns().gamma_r()),
                proof.keys.column(PointKeyColumns::POWER),
            ]],
        },
    ];
    families.append(&mut additional_lookup_families);
    let lookup = verify_hidden_logup_union_family_data_deferred_on_grid(
        &scoped_label(b"lookup-union", &binding),
        parameters,
        grid,
        &families,
        &proof.lookup,
    )?;

    Ok(PointVerifierOpenings { lookup })
}

#[cfg(test)]
mod tests {
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    use super::*;
    use crate::{
        hidden_relation_batch::{
            prove_hidden_relations_batch_deferred, verify_hidden_relations_batch_deferred,
        },
        jolt_dory::setup_dory_parameters,
        matrix_collection::DenseBvaDescriptor,
        section6_claim_collection::{
            Section6ProverClaimCollection, Section6VerifierClaimCollection,
        },
        section6_final_opening::{prove_section6_final_opening, verify_section6_final_opening},
        validity_shape::commit_shape_masks_from_descriptor_for_capacity_on_grid_zk,
    };

    fn field_values(start: u64, len: usize) -> Vec<Fr> {
        (0..len)
            .map(|index| Fr::from(start + index as u64))
            .collect()
    }

    #[test]
    fn point_compilation_round_trips_and_defers_all_openings() {
        let shapes = [(3, 5), (5, 2)];
        let descriptor = DenseBvaDescriptor::from_shapes(&shapes).unwrap();
        let capacity = Section6PublicCapacity::new(4, 16, 64, 3, 2, 8).unwrap();
        let grid = Section6DoryGrid::new(13).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(grid.num_vars());
        let mut rng = StdRng::seed_from_u64(0x504f_494e_545f_5631);

        let committed_shapes = commit_shape_masks_from_descriptor_for_capacity_on_grid_zk(
            &prover_parameters,
            &grid,
            &descriptor,
            capacity.clone(),
        )
        .unwrap();
        let layout = committed_shapes.layout().clone();
        let metadata = committed_shapes.metadata().clone();
        let m = capacity.point_log();
        let claims = vec![
            Section6MatrixClaim::from_unpadded(
                m,
                &field_values(11, 2),
                &field_values(21, 3),
                Fr::from(31_u64),
            )
            .unwrap(),
            Section6MatrixClaim::from_unpadded(
                m,
                &field_values(41, 3),
                &field_values(51, 1),
                Fr::from(61_u64),
            )
            .unwrap(),
        ];
        let batch_point = (0..capacity.tau_log())
            .map(|bit| Fr::from((101 + 3 * bit) as u64))
            .collect::<Vec<_>>();

        let x =
            commit_point_matrix_on_grid_zk(&prover_parameters, &grid, &capacity, &layout, &claims)
                .unwrap();
        let values =
            commit_claim_values_on_grid_zk(&prover_parameters, &grid, &capacity, &layout, &claims)
                .unwrap();
        let witness = Section6PointWitness::compile_for_capacity(
            &capacity,
            &layout,
            &descriptor,
            &metadata,
            &claims,
            &batch_point,
        )
        .unwrap();
        let tbv = commit_tbv_on_grid_zk(&prover_parameters, &grid, &capacity, &witness).unwrap();
        let aux =
            commit_point_aux_on_grid_zk(&prover_parameters, &grid, &capacity, &witness).unwrap();
        let keys = commit_point_keys_on_grid_zk(
            &prover_parameters,
            &grid,
            b"point-test",
            &committed_shapes,
            &x,
            &values,
            &tbv,
            &aux,
            &batch_point,
        )
        .unwrap();
        let (challenges, _) = derive_point_challenges(
            b"point-test",
            &capacity,
            committed_shapes.statement(),
            x.statement(),
            values.statement(),
            tbv.statement(),
            aux.statement(),
            &batch_point,
        )
        .unwrap();
        let prover_publics = PointPublicTables::derive(&capacity, &challenges, true).unwrap();
        let prover_plan = build_point_prover_plan(
            &committed_shapes,
            &x,
            &values,
            &tbv,
            &aux,
            &keys,
            &prover_publics,
            &challenges,
            &batch_point,
        )
        .unwrap();
        let (identity_proof, prover_identity_opening) = prove_hidden_relations_batch_deferred(
            b"point-test-id",
            &prover_parameters,
            &prover_plan.prover_items(),
            &mut rng,
        )
        .unwrap();
        let (proof, prover_openings) = prove_point_compilation_deferred(
            b"point-test",
            &prover_parameters,
            &grid,
            &committed_shapes,
            &x,
            &values,
            &tbv,
            &aux,
            &keys,
            &prover_publics,
            &batch_point,
            &mut rng,
        )
        .unwrap();

        let verifier_publics = PointPublicTables::derive(&capacity, &challenges, false).unwrap();
        let verifier_plan = build_point_verifier_plan(
            &capacity,
            committed_shapes.statement(),
            x.statement(),
            values.statement(),
            tbv.statement(),
            &proof.aux,
            &proof.keys,
            &verifier_publics,
            &challenges,
            &batch_point,
        )
        .unwrap();
        let verifier_identity_opening = verify_hidden_relations_batch_deferred(
            b"point-test-id",
            &verifier_parameters,
            &verifier_plan.verifier_items(),
            &identity_proof,
        )
        .unwrap();
        let verifier_openings = verify_point_compilation_deferred(
            b"point-test",
            &verifier_parameters,
            &grid,
            &capacity,
            committed_shapes.statement(),
            x.statement(),
            values.statement(),
            tbv.statement(),
            &verifier_publics,
            &batch_point,
            &proof,
        )
        .unwrap();

        let mut prover_claims = Section6ProverClaimCollection::new();
        prover_claims
            .push_relation(&prover_identity_opening, &grid)
            .unwrap();
        for opening in prover_openings.lookup.relation_openings().unwrap() {
            prover_claims.push_relation(&opening, &grid).unwrap();
        }
        let mut verifier_claims = Section6VerifierClaimCollection::new();
        verifier_claims
            .push_relation(&verifier_identity_opening, &grid)
            .unwrap();
        for opening in verifier_openings.lookup.relation_openings().unwrap() {
            verifier_claims.push_relation(&opening, &grid).unwrap();
        }

        let opening_proof = prove_section6_final_opening(
            b"point-test-final",
            b"point-test-binding",
            &prover_parameters,
            &grid,
            &prover_claims.claims(),
            &mut rng,
        )
        .unwrap();
        verify_section6_final_opening(
            b"point-test-final",
            b"point-test-binding",
            &verifier_parameters,
            &grid,
            &verifier_claims.claims(),
            &opening_proof,
        )
        .unwrap();
    }
}
