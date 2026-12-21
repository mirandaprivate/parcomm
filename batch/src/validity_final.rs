//! TBV evaluation argument: per-opening validity of hidden `C_{bar b}` from
//! persistent committed masks `C_D'` (`D_eta'`, `D_Z'`) and `active_bucket`
//! (from `C_D`), with zero public layout tables.
//!
//! After Packed EO fixes the folding point `y in (F \ {0, -1})^ell`, the prover
//! commits one auxiliary matrix `[Pi'_{eta'} | eta' | Z' | P_0..P_{2m}]` and
//! proves:
//!
//! * the offset grand-product chain `Pi'_{eta'}` over committed `D_eta'`
//!   closing to `eta' = active_bucket * (1 + (y_{ell-1} - 1) D_eta'[ell-1]) * Pi'_{eta'}[ell-2]`;
//! * `Z'_c = y_c * D_Z'[c]` directly against committed `D_Z'`;
//! * `P_0 = eta o eta'` and `P_{c+1} = P_c o (1 + Z_c o Z'_c)` against
//!   committed `C_zeta = [eta | Z]`;
//! * opening `v = P_{2m}` at the all-half point against `cover^{-1} C_{bar b}`
//!   in the single terminal Dory batch.

use std::fmt::{Display, Formatter};

use ark_bn254::Fr;
use ark_ff::{Field, One, PrimeField, Zero};
use ark_std::rand::RngCore;
use jolt_crypto::{Bn254G1, JoltGroup};
use jolt_dory::DoryCommitment;
use jolt_field::Fr as JoltFr;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    hidden_packed_eo::{HiddenPackedEoProverState, HiddenPackedEoVerification},
    hidden_relation::{
        HiddenRelationError, HiddenRelationProverOpening, HiddenRelationTable,
        HiddenRelationTableStatement, HiddenRelationVerifierOpening, HiddenScalarWitness,
        RelationExpression,
    },
    hidden_relation_batch::{
        prove_hidden_relations_batch_deferred, verify_hidden_relations_batch_deferred,
        HiddenRelationBatchReductionProof,
    },
    jolt_dory::{CommittedDoryFieldVector, DoryProverParameters, DoryVerifierParameters},
    section6_data::{
        field_from_usize, Section6DataError, Section6FinalWitness, Section6PublicCapacity,
    },
    section6_final_opening::{
        commit_section6_field_matrix_columns_on_grid_zk,
        resolve_section6_hidden_relation_prover_claim,
        resolve_section6_hidden_relation_verifier_claim, ResolvedSection6FieldProverClaim,
        ResolvedSection6FieldVerifierClaim, Section6DoryGrid, Section6FinalOpeningError,
    },
    validity_point::{CommittedTbv, IdentityPlan, PointCompilationError, TbvStatement},
    validity_shape::{CommittedShapeMasks, ShapeCommitStatement},
};

const FINAL_DOMAIN: &[u8] = b"parcomm-tbv-evaluation-v2";

#[derive(Debug)]
pub enum FinalEvaluationError {
    Data(Section6DataError),
    Relation(HiddenRelationError),
    Opening(Section6FinalOpeningError),
    Point(PointCompilationError),
    InvalidWitness(String),
    ProofShape,
}

impl Display for FinalEvaluationError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Data(error) => Display::fmt(error, formatter),
            Self::Relation(error) => Display::fmt(error, formatter),
            Self::Opening(error) => Display::fmt(error, formatter),
            Self::Point(error) => Display::fmt(error, formatter),
            Self::InvalidWitness(message) => {
                write!(formatter, "invalid final evaluation witness: {message}")
            }
            Self::ProofShape => formatter.write_str("invalid final evaluation proof shape"),
        }
    }
}

impl std::error::Error for FinalEvaluationError {}

impl From<Section6DataError> for FinalEvaluationError {
    fn from(error: Section6DataError) -> Self {
        Self::Data(error)
    }
}

impl From<HiddenRelationError> for FinalEvaluationError {
    fn from(error: HiddenRelationError) -> Self {
        Self::Relation(error)
    }
}

impl From<Section6FinalOpeningError> for FinalEvaluationError {
    fn from(error: Section6FinalOpeningError) -> Self {
        Self::Opening(error)
    }
}

impl From<PointCompilationError> for FinalEvaluationError {
    fn from(error: PointCompilationError) -> Self {
        Self::Point(error)
    }
}

/// Column offsets inside the committed final auxiliary matrix
/// `[Pi'_{eta'} (ell - 1) | eta' (1) | Z' (2m) | P_0..P_{2m} (2m + 1)]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FinalAuxColumns {
    /// Width `ell = log_2(K_hat)` of `D_eta'`.
    pub offset_width: usize,
    /// Width `2m` of the `Z'` block and the chain step count.
    pub pair_width: usize,
}

impl FinalAuxColumns {
    pub fn new(offset_width: usize, pair_width: usize) -> Self {
        Self {
            offset_width,
            pair_width,
        }
    }

    pub fn eta_prime_prefix(self, coordinate: usize) -> usize {
        coordinate
    }

    pub fn eta_prime(self) -> usize {
        self.offset_width - 1
    }

    pub fn z_prime(self, coordinate: usize) -> usize {
        self.offset_width + coordinate
    }

    pub fn p(self, coordinate: usize) -> usize {
        self.offset_width + self.pair_width + coordinate
    }

    /// The final per-bucket vector `v` is the last chain column.
    pub fn v(self) -> usize {
        self.p(self.pair_width)
    }

    pub fn count(self) -> usize {
        self.offset_width + 2 * self.pair_width + 1
    }

    pub fn padded_cols(self) -> usize {
        self.count().next_power_of_two()
    }
}

/// Verifier-visible statement for the committed final auxiliary matrix.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FinalAuxStatement {
    pub commitment: DoryCommitment,
    pub padded_rows: usize,
    pub offset_width: usize,
    pub pair_width: usize,
}

impl FinalAuxStatement {
    pub fn columns(&self) -> FinalAuxColumns {
        FinalAuxColumns::new(self.offset_width, self.pair_width)
    }

    pub fn validate(&self, capacity: &Section6PublicCapacity) -> Result<(), Section6DataError> {
        capacity.validate()?;
        if self.offset_width != capacity.offset_width()
            || self.pair_width != capacity.pair_width()
            || self.padded_rows != capacity.row_cover()?
        {
            return Err(Section6DataError::InvalidPoint(
                "final auxiliary statement does not match the public capacity".to_owned(),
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

/// Prover-only committed final auxiliary matrix.
pub struct CommittedFinalAux {
    statement: FinalAuxStatement,
    columns: Vec<CommittedDoryFieldVector>,
}

impl CommittedFinalAux {
    pub fn statement(&self) -> &FinalAuxStatement {
        &self.statement
    }

    pub fn table(&self, column: usize) -> Option<HiddenRelationTable<'_>> {
        let committed = self.columns.get(column)?;
        Some(HiddenRelationTable {
            values: committed.matrix_column_values()?,
            committed,
        })
    }

    pub fn v_table(&self) -> Option<HiddenRelationTable<'_>> {
        self.table(self.statement.columns().v())
    }
}

/// Commit the final auxiliary matrix for one compiled final witness.
pub fn commit_final_aux_on_grid_zk(
    parameters: &DoryProverParameters,
    grid: &Section6DoryGrid,
    capacity: &Section6PublicCapacity,
    witness: &Section6FinalWitness<Fr>,
) -> Result<CommittedFinalAux, FinalEvaluationError> {
    let rows = capacity.row_cover()?;
    let ell = capacity.offset_width();
    let pair = capacity.pair_width();
    if witness.eta_prime_prefix.padded_rows != rows
        || witness.eta_prime_prefix.logical_cols != ell - 1
        || witness.eta_prime.padded_len != rows
        || witness.z_prime.padded_rows != rows
        || witness.z_prime.logical_cols != pair
        || witness.p.padded_rows != rows
        || witness.p.logical_cols != pair + 1
    {
        return Err(FinalEvaluationError::InvalidWitness(
            "final witness covers do not match the public capacity".to_owned(),
        ));
    }
    let columns_layout = FinalAuxColumns::new(ell, pair);
    let mut column_slices = Vec::with_capacity(columns_layout.count());
    column_slices.extend(witness.eta_prime_prefix.padded_columns());
    column_slices.push(witness.eta_prime.values.as_slice());
    column_slices.extend(witness.z_prime.padded_columns());
    column_slices.extend(witness.p.padded_columns());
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
        .ok_or(FinalEvaluationError::ProofShape)?;
    Ok(CommittedFinalAux {
        statement: FinalAuxStatement {
            commitment,
            padded_rows: rows,
            offset_width: ell,
            pair_width: pair,
        },
        columns,
    })
}

/// Serializable final reduction with no PCS opening embedded in it.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FinalEvaluationProof {
    pub aux: FinalAuxStatement,
    /// Joint point-compilation and final-evaluation identity reduction.
    pub joint_identity: HiddenRelationBatchReductionProof,
}

/// Prover-side deferred openings produced by the final reduction.
pub struct FinalProverOpenings<'a> {
    pub joint_identity: HiddenRelationProverOpening<'a>,
    pub average: HiddenScalarWitness,
    pub all_half_point: Vec<Fr>,
}

impl FinalProverOpenings<'_> {
    pub fn resolve_v_terminal_claim<'b>(
        &self,
        final_aux: &'b CommittedFinalAux,
        grid: &Section6DoryGrid,
    ) -> Result<ResolvedSection6FieldProverClaim<'b>, FinalEvaluationError> {
        let table = final_aux
            .v_table()
            .ok_or(FinalEvaluationError::ProofShape)?;
        let point = self
            .all_half_point
            .iter()
            .copied()
            .map(JoltFr::from)
            .collect::<Vec<_>>();
        Ok(resolve_section6_hidden_relation_prover_claim(
            table, &point, grid,
        )?)
    }
}

/// Verifier-side deferred openings mirroring the prover structure.
pub struct FinalVerifierOpenings<'a> {
    pub joint_identity: HiddenRelationVerifierOpening<'a>,
    pub average_commitment: Bn254G1,
    pub all_half_point: Vec<Fr>,
    v_statement: HiddenRelationTableStatement<'a>,
}

impl FinalVerifierOpenings<'_> {
    pub fn resolve_v_terminal_claim(
        &self,
        grid: &Section6DoryGrid,
    ) -> Result<ResolvedSection6FieldVerifierClaim<'_>, FinalEvaluationError> {
        let point = self
            .all_half_point
            .iter()
            .copied()
            .map(JoltFr::from)
            .collect::<Vec<_>>();
        Ok(resolve_section6_hidden_relation_verifier_claim(
            self.v_statement,
            &point,
            self.average_commitment,
            grid,
        )?)
    }
}

pub type FinalProverPlan<'a> = IdentityPlan<'a, HiddenRelationTable<'a>>;
pub type FinalVerifierPlan<'a> = IdentityPlan<'a, HiddenRelationTableStatement<'a>>;

struct FinalIdentityItem {
    hidden: Vec<FinalTableRef>,
    expression: RelationExpression,
}

#[derive(Clone, Copy)]
enum FinalTableRef {
    ActiveBucket,
    DEtaPrime(usize),
    DZPrime(usize),
    FinEtaPrimePrefix(usize),
    FinEtaPrime,
    FinZPrime(usize),
    FinP(usize),
    TbvEta,
    TbvZ(usize),
}

fn eta_prime_combine_challenge(
    transcript_state: &[u8],
    final_aux_commitment: &DoryCommitment,
) -> Result<Fr, FinalEvaluationError> {
    let aux_bytes = bincode::serialize(final_aux_commitment)
        .map_err(|error| FinalEvaluationError::InvalidWitness(error.to_string()))?;
    let mut counter = 0_u64;
    loop {
        let mut hasher = Sha256::new();
        hasher.update(FINAL_DOMAIN);
        hasher.update(b"eta-prime-combine-v2");
        hasher.update(transcript_state);
        hasher.update((aux_bytes.len() as u64).to_le_bytes());
        hasher.update(&aux_bytes);
        hasher.update(counter.to_le_bytes());
        let candidate = Fr::from_le_bytes_mod_order(&hasher.finalize());
        if !candidate.is_zero() && candidate != Fr::one() {
            return Ok(candidate);
        }
        counter += 1;
    }
}

/// The closed final identity batch over committed masks only (zero public tables).
fn final_identity_items(
    offset_width: usize,
    pair_width: usize,
    y: &[Fr],
    eta_prime_combine: Fr,
) -> Vec<FinalIdentityItem> {
    let mut items = Vec::new();
    let one = RelationExpression::constant(Fr::one());

    // 1. Offset grand-product prefix chain over committed D_eta':
    //    Pi'_{eta'}[h] = (1 + (y_h - 1) D_eta'[h]) * prev  for h in 0..ell-1.
    {
        let prefix_len = offset_width - 1;
        let mut hidden = (0..prefix_len)
            .map(FinalTableRef::FinEtaPrimePrefix)
            .collect::<Vec<_>>();
        hidden.extend((0..prefix_len).map(FinalTableRef::DEtaPrime));
        let mut expression = RelationExpression::constant(Fr::zero());
        let mut weight = Fr::one();
        for h in 0..prefix_len {
            let factor = one.clone().add(
                RelationExpression::constant(y[h] - Fr::one())
                    .mul(RelationExpression::table(prefix_len + h)),
            );
            let previous = if h == 0 {
                one.clone()
            } else {
                RelationExpression::table(h - 1)
            };
            expression = expression.add(
                RelationExpression::constant(weight)
                    .mul(RelationExpression::table(h).sub(factor.mul(previous))),
            );
            weight *= eta_prime_combine;
        }
        items.push(FinalIdentityItem { hidden, expression });
    }

    // 2. Chain closure masked by committed active_bucket:
    //    eta' = active_bucket * (1 + (y_{ell-1} - 1) D_eta'[ell-1]) * Pi'_{eta'}[ell-2].
    {
        let hidden = vec![
            FinalTableRef::FinEtaPrime,
            FinalTableRef::ActiveBucket,
            FinalTableRef::FinEtaPrimePrefix(offset_width - 2),
            FinalTableRef::DEtaPrime(offset_width - 1),
        ];
        let factor = one.clone().add(
            RelationExpression::constant(y[offset_width - 1] - Fr::one())
                .mul(RelationExpression::table(3)),
        );
        items.push(FinalIdentityItem {
            hidden,
            expression: RelationExpression::table(0).sub(
                RelationExpression::table(1)
                    .mul(factor)
                    .mul(RelationExpression::table(2)),
            ),
        });
    }

    // 3. Z'_c = y_c * D_Z'[c] against committed D_Z'.
    for coordinate in 0..pair_width {
        let scale = y.get(coordinate).copied().unwrap_or_else(Fr::zero);
        items.push(FinalIdentityItem {
            hidden: vec![
                FinalTableRef::FinZPrime(coordinate),
                FinalTableRef::DZPrime(coordinate),
            ],
            expression: RelationExpression::table(0)
                .sub(RelationExpression::constant(scale).mul(RelationExpression::table(1))),
        });
    }

    // 4. P_0 = eta o eta'.
    items.push(FinalIdentityItem {
        hidden: vec![
            FinalTableRef::FinP(0),
            FinalTableRef::TbvEta,
            FinalTableRef::FinEtaPrime,
        ],
        expression: RelationExpression::table(0)
            .sub(RelationExpression::table(1).mul(RelationExpression::table(2))),
    });

    // 5. P_{c+1} = P_c o (1 + Z_c o Z'_c); last column is v.
    for coordinate in 0..pair_width {
        items.push(FinalIdentityItem {
            hidden: vec![
                FinalTableRef::FinP(coordinate + 1),
                FinalTableRef::FinP(coordinate),
                FinalTableRef::TbvZ(coordinate),
                FinalTableRef::FinZPrime(coordinate),
            ],
            expression: RelationExpression::table(0).sub(
                RelationExpression::table(1).mul(
                    one.clone()
                        .add(RelationExpression::table(2).mul(RelationExpression::table(3))),
                ),
            ),
        });
    }

    items
}

fn resolve_prover_table<'a>(
    shapes: &'a CommittedShapeMasks,
    tbv: &'a CommittedTbv,
    final_aux: &'a CommittedFinalAux,
    reference: &FinalTableRef,
) -> Result<HiddenRelationTable<'a>, FinalEvaluationError> {
    let final_columns = final_aux.statement.columns();
    let table = match reference {
        FinalTableRef::ActiveBucket => shapes.active_bucket_table(),
        FinalTableRef::DEtaPrime(h) => shapes.d_eta_prime_table(*h),
        FinalTableRef::DZPrime(h) => shapes.d_z_prime_table(*h),
        FinalTableRef::FinEtaPrimePrefix(h) => final_aux.table(final_columns.eta_prime_prefix(*h)),
        FinalTableRef::FinEtaPrime => final_aux.table(final_columns.eta_prime()),
        FinalTableRef::FinZPrime(coordinate) => final_aux.table(final_columns.z_prime(*coordinate)),
        FinalTableRef::FinP(coordinate) => final_aux.table(final_columns.p(*coordinate)),
        FinalTableRef::TbvEta => tbv.eta_table(),
        FinalTableRef::TbvZ(coordinate) => tbv.z_table(*coordinate),
    };
    table.ok_or(FinalEvaluationError::ProofShape)
}

fn resolve_verifier_table<'a>(
    shape_statement: &'a ShapeCommitStatement,
    tbv_statement: &'a TbvStatement,
    final_statement: &'a FinalAuxStatement,
    reference: &FinalTableRef,
) -> HiddenRelationTableStatement<'a> {
    let final_columns = final_statement.columns();
    match reference {
        FinalTableRef::ActiveBucket => shape_statement.active_bucket_column(),
        FinalTableRef::DEtaPrime(h) => shape_statement.d_eta_prime_column(*h),
        FinalTableRef::DZPrime(h) => shape_statement.d_z_prime_column(*h),
        FinalTableRef::FinEtaPrimePrefix(h) => {
            final_statement.column(final_columns.eta_prime_prefix(*h))
        }
        FinalTableRef::FinEtaPrime => final_statement.column(final_columns.eta_prime()),
        FinalTableRef::FinZPrime(coordinate) => {
            final_statement.column(final_columns.z_prime(*coordinate))
        }
        FinalTableRef::FinP(coordinate) => final_statement.column(final_columns.p(*coordinate)),
        FinalTableRef::TbvEta => tbv_statement.eta_column(),
        FinalTableRef::TbvZ(coordinate) => tbv_statement.z_column(*coordinate),
    }
}

/// Build the caller-owned prover identity plan for the final reduction.
pub fn build_final_prover_plan<'a>(
    capacity: &Section6PublicCapacity,
    shapes: &'a CommittedShapeMasks,
    tbv: &'a CommittedTbv,
    final_aux: &'a CommittedFinalAux,
    y: &[Fr],
    transcript_state: &[u8],
) -> Result<FinalProverPlan<'a>, FinalEvaluationError> {
    if y.len() != capacity.offset_width() {
        return Err(FinalEvaluationError::InvalidWitness(format!(
            "final point length mismatch: expected {}, got {}",
            capacity.offset_width(),
            y.len()
        )));
    }
    let combine = eta_prime_combine_challenge(transcript_state, &final_aux.statement.commitment)?;
    let items = final_identity_items(capacity.offset_width(), capacity.pair_width(), y, combine);
    let mut plan = IdentityPlan::new();
    for item in items {
        let tables = item
            .hidden
            .iter()
            .map(|reference| resolve_prover_table(shapes, tbv, final_aux, reference))
            .collect::<Result<Vec<_>, _>>()?;
        plan.push(tables, Vec::new(), item.expression);
    }
    Ok(plan)
}

/// Build the caller-owned verifier identity plan for the final reduction.
pub fn build_final_verifier_plan<'a>(
    capacity: &Section6PublicCapacity,
    shape_statement: &'a ShapeCommitStatement,
    tbv_statement: &'a TbvStatement,
    final_statement: &'a FinalAuxStatement,
    y: &[Fr],
    transcript_state: &[u8],
) -> Result<FinalVerifierPlan<'a>, FinalEvaluationError> {
    shape_statement.validate(capacity)?;
    tbv_statement.validate(capacity)?;
    final_statement.validate(capacity)?;
    if y.len() != capacity.offset_width() {
        return Err(FinalEvaluationError::ProofShape);
    }
    let combine = eta_prime_combine_challenge(transcript_state, &final_statement.commitment)?;
    let items = final_identity_items(capacity.offset_width(), capacity.pair_width(), y, combine);
    let mut plan = IdentityPlan::new();
    for item in items {
        let tables = item
            .hidden
            .iter()
            .map(|reference| {
                resolve_verifier_table(shape_statement, tbv_statement, final_statement, reference)
            })
            .collect::<Vec<_>>();
        plan.push(tables, Vec::new(), item.expression);
    }
    Ok(plan)
}

fn scoped_label(label: &[u8], role: &[u8], transcript_state: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(
        FINAL_DOMAIN.len() + label.len() + role.len() + transcript_state.len() + 24,
    );
    output.extend_from_slice(FINAL_DOMAIN);
    output.extend_from_slice(&(label.len() as u64).to_le_bytes());
    output.extend_from_slice(label);
    output.extend_from_slice(&(role.len() as u64).to_le_bytes());
    output.extend_from_slice(role);
    output.extend_from_slice(&(transcript_state.len() as u64).to_le_bytes());
    output.extend_from_slice(transcript_state);
    output
}

fn all_half_point(row_count: usize) -> Result<Vec<Fr>, FinalEvaluationError> {
    if !row_count.is_power_of_two() {
        return Err(FinalEvaluationError::InvalidWitness(
            "the row cover must be a power of two".to_owned(),
        ));
    }
    let half = Fr::from(2_u64)
        .inverse()
        .ok_or(FinalEvaluationError::ProofShape)?;
    Ok(vec![half; row_count.ilog2() as usize])
}

/// Reduce the final TBV evaluation while deferring every Dory opening.
#[allow(clippy::too_many_arguments)]
pub fn prove_final_evaluation_deferred<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    capacity: &Section6PublicCapacity,
    tbv: &'a CommittedTbv,
    final_aux: &'a CommittedFinalAux,
    identity_prefix: Option<&'a FinalProverPlan<'a>>,
    plan: &'a FinalProverPlan<'a>,
    packed: &HiddenPackedEoProverState,
    rng: &mut impl RngCore,
) -> Result<(FinalEvaluationProof, FinalProverOpenings<'a>), FinalEvaluationError> {
    let rows = capacity.row_cover()?;
    if packed.challenges.len() != capacity.offset_width() {
        return Err(FinalEvaluationError::InvalidWitness(format!(
            "Packed EO fixed {} challenges, capacity needs {}",
            packed.challenges.len(),
            capacity.offset_width()
        )));
    }
    if final_aux.statement.padded_rows != rows
        || tbv.statement().padded_rows != rows
        || tbv.statement().pair_width != capacity.pair_width()
    {
        return Err(FinalEvaluationError::InvalidWitness(
            "committed statements do not share the capacity row cover".to_owned(),
        ));
    }

    let mut batch_items = identity_prefix
        .map(FinalProverPlan::prover_items)
        .unwrap_or_default();
    batch_items.extend(plan.prover_items());
    let identity_role = if identity_prefix.is_some() {
        b"joint-point-final-identity".as_slice()
    } else {
        b"final-identity".as_slice()
    };
    let identity_label = scoped_label(label, identity_role, &packed.transcript_state);
    let (identity, identity_opening) =
        prove_hidden_relations_batch_deferred(&identity_label, parameters, &batch_items, rng)?;

    let v_table = final_aux
        .v_table()
        .ok_or(FinalEvaluationError::ProofShape)?;
    let inverse_row_count = field_from_usize::<Fr>(rows)
        .inverse()
        .ok_or(FinalEvaluationError::ProofShape)?;
    let average_value = v_table
        .values
        .iter()
        .copied()
        .fold(Fr::zero(), |sum, value| sum + value)
        * inverse_row_count;
    if average_value * field_from_usize::<Fr>(rows) != packed.b_reduced.value {
        return Err(FinalEvaluationError::InvalidWitness(
            "the final TBV average does not match the Packed EO reduction".to_owned(),
        ));
    }
    let inverse_row_count_jolt = JoltFr::from(inverse_row_count);
    let average = HiddenScalarWitness {
        value: average_value,
        commitment: packed
            .b_reduced
            .commitment
            .scalar_mul(&inverse_row_count_jolt),
        blind: packed.b_reduced.blind * inverse_row_count_jolt,
    };

    Ok((
        FinalEvaluationProof {
            aux: final_aux.statement.clone(),
            joint_identity: identity,
        },
        FinalProverOpenings {
            joint_identity: identity_opening,
            average,
            all_half_point: all_half_point(rows)?,
        },
    ))
}

/// Verify the deferred final reduction from capacities and commitments only.
#[allow(clippy::too_many_arguments)]
pub fn verify_final_evaluation_deferred<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    grid: &Section6DoryGrid,
    capacity: &Section6PublicCapacity,
    tbv_statement: &'a TbvStatement,
    identity_prefix: Option<&'a FinalVerifierPlan<'a>>,
    plan: &'a FinalVerifierPlan<'a>,
    packed: &HiddenPackedEoVerification,
    proof: &'a FinalEvaluationProof,
) -> Result<FinalVerifierOpenings<'a>, FinalEvaluationError> {
    let _ = grid;
    capacity.validate()?;
    tbv_statement.validate(capacity)?;
    proof.aux.validate(capacity)?;
    let rows = capacity.row_cover()?;
    if packed.challenges.len() != capacity.offset_width() {
        return Err(FinalEvaluationError::ProofShape);
    }

    let mut batch_items = identity_prefix
        .map(FinalVerifierPlan::verifier_items)
        .unwrap_or_default();
    batch_items.extend(plan.verifier_items());
    let identity_role = if identity_prefix.is_some() {
        b"joint-point-final-identity".as_slice()
    } else {
        b"final-identity".as_slice()
    };
    let identity_label = scoped_label(label, identity_role, &packed.transcript_state);
    let identity = verify_hidden_relations_batch_deferred(
        &identity_label,
        parameters,
        &batch_items,
        &proof.joint_identity,
    )?;

    let inverse_row_count = field_from_usize::<Fr>(rows)
        .inverse()
        .ok_or(FinalEvaluationError::ProofShape)?;
    let average_commitment = packed
        .b_reduced_commitment
        .scalar_mul(&JoltFr::from(inverse_row_count));

    Ok(FinalVerifierOpenings {
        joint_identity: identity,
        average_commitment,
        all_half_point: all_half_point(rows)?,
        v_statement: proof.aux.column(proof.aux.columns().v()),
    })
}

#[cfg(test)]
mod tests {
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    use super::*;
    use crate::{
        hidden_packed_eo::HiddenPackedEoProverState,
        jolt_dory::setup_dory_parameters,
        matrix_collection::DenseBvaDescriptor,
        section6_claim_collection::{
            Section6ProverClaimCollection, Section6VerifierClaimCollection,
        },
        section6_data::{Section6MatrixClaim, Section6PointWitness},
        section6_final_opening::{prove_section6_final_opening, verify_section6_final_opening},
        validity_point::commit_tbv_on_grid_zk,
        validity_shape::commit_shape_masks_from_descriptor_for_capacity_on_grid_zk,
    };

    fn field_values(start: u64, len: usize) -> Vec<Fr> {
        (0..len)
            .map(|index| Fr::from(start + index as u64))
            .collect()
    }

    #[test]
    fn final_evaluation_round_trips_from_committed_masks_only() {
        let shapes = [(3, 5), (5, 2), (2, 7)];
        let descriptor = DenseBvaDescriptor::from_shapes(&shapes).unwrap();
        let capacity = Section6PublicCapacity::new(8, 32, 128, 4, 3, 8).unwrap();
        let grid = Section6DoryGrid::new(14).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(grid.num_vars());
        let mut rng = StdRng::seed_from_u64(0x4649_4e41_4c5f_5632);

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
            Section6MatrixClaim::from_unpadded(
                m,
                &field_values(71, 1),
                &field_values(81, 3),
                Fr::from(91_u64),
            )
            .unwrap(),
        ];
        let batch_point = (0..capacity.tau_log())
            .map(|bit| Fr::from((101 + 3 * bit) as u64))
            .collect::<Vec<_>>();
        let point_witness = Section6PointWitness::compile_for_capacity(
            &capacity,
            &layout,
            &descriptor,
            &metadata,
            &claims,
            &batch_point,
        )
        .unwrap();
        let tbv =
            commit_tbv_on_grid_zk(&prover_parameters, &grid, &capacity, &point_witness).unwrap();

        let y = field_values(17, capacity.offset_width());
        let y_inv = y.iter().map(|v| v.inverse().unwrap()).collect::<Vec<_>>();
        let final_witness =
            Section6FinalWitness::compile_for_capacity(&capacity, &layout, &point_witness, &y)
                .unwrap();
        let final_aux =
            commit_final_aux_on_grid_zk(&prover_parameters, &grid, &capacity, &final_witness)
                .unwrap();

        let a_reduced = HiddenScalarWitness::commit(&prover_parameters, Fr::from(7_u64), &mut rng);
        let b_reduced =
            HiddenScalarWitness::commit(&prover_parameters, final_witness.evaluation, &mut rng);
        let transcript_state = [0x5Au8; 32];
        let packed_prover = HiddenPackedEoProverState {
            a_reduced: a_reduced.clone(),
            b_reduced: b_reduced.clone(),
            challenges: y.clone(),
            challenges_inv: y_inv.clone(),
            transcript_state,
        };
        let packed_verifier = HiddenPackedEoVerification {
            a_reduced_commitment: a_reduced.commitment,
            b_reduced_commitment: b_reduced.commitment,
            challenges: y.clone(),
            challenges_inv: y_inv,
            transcript_state,
        };

        let prover_plan = build_final_prover_plan(
            &capacity,
            &committed_shapes,
            &tbv,
            &final_aux,
            &y,
            &transcript_state,
        )
        .unwrap();
        let (proof, prover_openings) = prove_final_evaluation_deferred(
            b"final-test",
            &prover_parameters,
            &capacity,
            &tbv,
            &final_aux,
            None,
            &prover_plan,
            &packed_prover,
            &mut rng,
        )
        .unwrap();

        let verifier_plan = build_final_verifier_plan(
            &capacity,
            committed_shapes.statement(),
            tbv.statement(),
            &proof.aux,
            &y,
            &transcript_state,
        )
        .unwrap();
        let verifier_openings = verify_final_evaluation_deferred(
            b"final-test",
            &verifier_parameters,
            &grid,
            &capacity,
            tbv.statement(),
            None,
            &verifier_plan,
            &packed_verifier,
            &proof,
        )
        .unwrap();

        let mut prover_claims = Section6ProverClaimCollection::new();
        prover_claims
            .push_relation(&prover_openings.joint_identity, &grid)
            .unwrap();
        let v_prover = prover_openings
            .resolve_v_terminal_claim(&final_aux, &grid)
            .unwrap();
        let mut final_prover_claims = prover_claims.claims();
        final_prover_claims.push(v_prover.as_claim(&prover_openings.average));

        let mut verifier_claims = Section6VerifierClaimCollection::new();
        verifier_claims
            .push_relation(&verifier_openings.joint_identity, &grid)
            .unwrap();
        let v_verifier = verifier_openings.resolve_v_terminal_claim(&grid).unwrap();
        let mut final_verifier_claims = verifier_claims.claims();
        final_verifier_claims.push(v_verifier.as_claim());

        let opening_proof = prove_section6_final_opening(
            b"final-test-open",
            b"final-test-binding",
            &prover_parameters,
            &grid,
            &final_prover_claims,
            &mut rng,
        )
        .unwrap();
        verify_section6_final_opening(
            b"final-test-open",
            b"final-test-binding",
            &verifier_parameters,
            &grid,
            &final_verifier_claims,
            &opening_proof,
        )
        .unwrap();
    }
}
