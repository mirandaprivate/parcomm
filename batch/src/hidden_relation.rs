//! Zero-knowledge algebraic relations over Dory-committed field tables.
//!
//! [`prove_hidden_relation`] checks a row-wise identity and
//! [`prove_hidden_sum_relation`] checks a sum over rows. A committed sumcheck
//! reduces each claim to a single point. BlindFold checks the terminal
//! relation against Pedersen commitments to the hidden evaluations.
//!
//! The deferred variants return opening claims for
//! [`prove_hidden_relation_openings_batch`]. For scalar commitments, see
//! [`prove_hidden_scalar_relation`].

use std::fmt::{Display, Formatter};

use ark_bn254::Fr as ArkFr;
use ark_ff::{One, Zero};
use ark_serialize::CanonicalSerialize;
use ark_std::rand::RngCore;
use jolt_blindfold::{
    prove as prove_blindfold, BlindFoldProof, BlindFoldProtocol, BlindFoldWitness,
};
use jolt_claims::{constant, opening, Expr};
use jolt_crypto::{Bn254G1, HomomorphicCommitment, JoltGroup, Pedersen, VectorCommitment};
use jolt_field::{Fr, FromPrimitiveInt, RandomSampling};
use jolt_poly::{EqPolynomial, UnivariatePoly};
use jolt_sumcheck::{
    CommittedSumcheckBuilder, CommittedSumcheckProof, SumcheckDomainSpec, SumcheckProof,
    SumcheckStatement,
};
use jolt_transcript::domain::{Label, LabelWithCount, U64Word};
use jolt_transcript::{Blake2bTranscript, Transcript};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    jolt_dory::{
        commitment_binding_bytes, CommittedDoryFieldVector, DoryBackendError, DoryProverParameters,
        DoryVerifierParameters, HiddenFieldVectorDoryProof,
    },
    jolt_dory_adapter::DenseI8DoryError,
    structured_column::StructuredColumn,
};

mod openings;
mod scalar;

pub(crate) use openings::matrix_column_point;
pub use openings::{
    prove_hidden_relation_opening, prove_hidden_relation_openings_batch,
    verify_hidden_relation_opening, verify_hidden_relation_openings_batch,
};
pub use scalar::{
    combine_hidden_linear_commitments, combine_hidden_linear_witness, prove_hidden_linear_relation,
    prove_hidden_scalar_relation, verify_hidden_linear_relation, verify_hidden_scalar_relation,
};

/// A polynomial expression over relation operands.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RelationExpression {
    Constant(Fr),
    Table(usize),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
enum RelationCheck {
    Identity,
    Sum,
}

impl RelationExpression {
    pub fn constant(value: ArkFr) -> Self {
        Self::Constant(Fr::from(value))
    }

    pub fn table(index: usize) -> Self {
        Self::Table(index)
    }

    pub fn add(self, rhs: Self) -> Self {
        Self::Add(Box::new(self), Box::new(rhs))
    }

    pub fn sub(self, rhs: Self) -> Self {
        Self::Sub(Box::new(self), Box::new(rhs))
    }

    pub fn mul(self, rhs: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(rhs))
    }

    fn degree(&self) -> usize {
        match self {
            Self::Constant(_) => 0,
            Self::Table(_) => 1,
            Self::Add(left, right) | Self::Sub(left, right) => left.degree().max(right.degree()),
            Self::Mul(left, right) => left.degree() + right.degree(),
        }
    }

    fn validate(&self, table_count: usize) -> Result<(), HiddenRelationError> {
        match self {
            Self::Constant(_) => Ok(()),
            Self::Table(index) if *index < table_count => Ok(()),
            Self::Table(index) => Err(HiddenRelationError::InvalidTableIndex {
                index: *index,
                table_count,
            }),
            Self::Add(left, right) | Self::Sub(left, right) | Self::Mul(left, right) => {
                left.validate(table_count)?;
                right.validate(table_count)
            }
        }
    }

    fn evaluate(&self, table_values: &[Fr]) -> Fr {
        match self {
            Self::Constant(value) => *value,
            Self::Table(index) => table_values[*index],
            Self::Add(left, right) => left.evaluate(table_values) + right.evaluate(table_values),
            Self::Sub(left, right) => left.evaluate(table_values) - right.evaluate(table_values),
            Self::Mul(left, right) => left.evaluate(table_values) * right.evaluate(table_values),
        }
    }

    fn affine_form(&self, table_count: usize) -> Result<(Fr, Vec<Fr>), HiddenRelationError> {
        self.validate(table_count)?;
        if self.degree() > 1 {
            return Err(HiddenRelationError::NonAffineRelation);
        }
        let mut basis = vec![Fr::zero(); table_count];
        let constant = self.evaluate(&basis);
        let coefficients = (0..table_count)
            .map(|index| {
                basis[index] = Fr::one();
                let coefficient = self.evaluate(&basis) - constant;
                basis[index] = Fr::zero();
                coefficient
            })
            .collect();
        Ok((constant, coefficients))
    }

    fn claim_expression(&self) -> Expr<Fr, usize> {
        match self {
            Self::Constant(value) => constant(*value),
            Self::Table(index) => opening(*index),
            Self::Add(left, right) => left.claim_expression() + right.claim_expression(),
            Self::Sub(left, right) => left.claim_expression() - right.claim_expression(),
            Self::Mul(left, right) => left.claim_expression() * right.claim_expression(),
        }
    }
}

/// One prover-side operand and its existing hiding Dory commitment.
#[derive(Clone, Copy)]
pub struct HiddenRelationTable<'a> {
    pub values: &'a [ArkFr],
    pub committed: &'a CommittedDoryFieldVector,
}

/// One verifier-known operand table.
///
/// Expression table indices list hidden tables first and public tables second.
#[derive(Clone, Copy)]
pub enum PublicRelationTable<'a> {
    /// Dense entries; verification folds the full table, so this variant is
    /// reserved for tables whose length is already logarithmic.
    Dense(&'a [ArkFr]),
    /// A piecewise-regular description evaluated in `O(polylog)` time.
    Structured {
        column: &'a StructuredColumn,
        /// Prover-materialized entries; the verifier passes `None`.
        values: Option<&'a [ArkFr]>,
    },
}

/// One owned structured public column with optional prover entries.
#[derive(Clone, Debug)]
pub struct OwnedPublicColumn {
    pub column: StructuredColumn,
    /// Dense entries; the prover materializes them, the verifier stores None.
    pub values: Option<Vec<ArkFr>>,
}

impl OwnedPublicColumn {
    pub fn new(column: StructuredColumn, materialize: bool) -> Self {
        let values = materialize.then(|| column.materialize());
        Self { column, values }
    }

    pub fn table(&self) -> PublicRelationTable<'_> {
        PublicRelationTable::Structured {
            column: &self.column,
            values: self.values.as_deref(),
        }
    }
}

impl<'a> PublicRelationTable<'a> {
    pub fn structured(column: &'a StructuredColumn, values: Option<&'a [ArkFr]>) -> Self {
        Self::Structured { column, values }
    }

    pub fn logical_len(&self) -> usize {
        match self {
            Self::Dense(values) => values.len(),
            Self::Structured { column, .. } => column.padded_len,
        }
    }

    /// Dense entries for the prover's round-polynomial evaluation.
    fn prover_values(&self) -> Result<&'a [ArkFr], HiddenRelationError> {
        match self {
            Self::Dense(values) => Ok(values),
            Self::Structured { values, .. } => values.ok_or_else(|| {
                HiddenRelationError::Encoding(
                    "structured public table is missing prover entries".to_owned(),
                )
            }),
        }
    }

    pub(crate) fn transcript_digest(&self) -> Result<[u8; 32], HiddenRelationError> {
        match self {
            Self::Dense(values) => public_table_digest(values),
            Self::Structured { column, .. } => column
                .digest()
                .map_err(|error| HiddenRelationError::Encoding(error.to_string())),
        }
    }

    /// The table MLE at the sumcheck point, without linear-time folding for
    /// structured tables.
    fn evaluate(&self, point: &[Fr]) -> Result<Fr, HiddenRelationError> {
        match self {
            Self::Dense(values) => evaluate_public_table(values, point),
            Self::Structured { column, .. } => column
                .mle_eval(point)
                .map_err(|error| HiddenRelationError::Encoding(error.to_string())),
        }
    }
}

/// The verifier-side commitment metadata for one relation operand.
#[derive(Clone, Copy)]
pub struct HiddenRelationTableStatement<'a> {
    pub commitment: &'a jolt_dory::DoryCommitment,
    pub logical_len: usize,
    pub matrix: Option<HiddenMatrixColumn>,
}

/// Position of one logical column in a single column-major matrix commitment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiddenMatrixColumn {
    pub logical_cols: usize,
    pub padded_cols: usize,
    pub column: usize,
}

impl<'a> HiddenRelationTableStatement<'a> {
    pub fn vector(commitment: &'a jolt_dory::DoryCommitment, logical_len: usize) -> Self {
        Self {
            commitment,
            logical_len,
            matrix: None,
        }
    }

    pub fn matrix_column(
        commitment: &'a jolt_dory::DoryCommitment,
        logical_len: usize,
        logical_cols: usize,
        padded_cols: usize,
        column: usize,
    ) -> Self {
        Self {
            commitment,
            logical_len,
            matrix: Some(HiddenMatrixColumn {
                logical_cols,
                padded_cols,
                column,
            }),
        }
    }
}

impl<'a> From<&'a CommittedDoryFieldVector> for HiddenRelationTableStatement<'a> {
    fn from(committed: &'a CommittedDoryFieldVector) -> Self {
        Self {
            commitment: &committed.commitment,
            logical_len: committed.logical_len,
            matrix: committed.matrix.as_ref().map(|matrix| HiddenMatrixColumn {
                logical_cols: matrix.logical_cols,
                padded_cols: matrix.padded_cols,
                column: committed.matrix_column,
            }),
        }
    }
}

/// Native Dory batch opening for the standalone-vector operands of a relation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenVectorDoryBatchProof {
    pub opening: HiddenFieldVectorDoryProof,
    pub blind_delta: Fr,
}

/// Native Dory batch opening for all whole matrices of one padded width.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenMatrixDoryBatchProof {
    pub padded_cols: usize,
    pub column_evaluation_commitments: Vec<Vec<Bn254G1>>,
    pub opening: HiddenFieldVectorDoryProof,
    pub blind_delta: Fr,
}

/// A complete hidden zero-test proof for one polynomial relation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenRelationProof {
    pub sumcheck: CommittedSumcheckProof<Bn254G1>,
    pub vector_dory_batch: Option<HiddenVectorDoryBatchProof>,
    pub matrix_dory_batches: Vec<HiddenMatrixDoryBatchProof>,
    pub evaluation_commitments: Vec<Bn254G1>,
    pub blindfold_transcript_state: [u8; 32],
    pub blindfold: BlindFoldProof<Fr, Bn254G1>,
}

/// Sumcheck and BlindFold portion of a hidden relation proof.
///
/// The PCS openings are deliberately kept out of this object so callers can
/// collect every terminal MLE claim before opening commitments in a batch.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenRelationReductionProof {
    pub sumcheck: CommittedSumcheckProof<Bn254G1>,
    pub evaluation_commitments: Vec<Bn254G1>,
    pub blindfold_transcript_state: [u8; 32],
    pub blindfold: BlindFoldProof<Fr, Bn254G1>,
}

/// PCS part of a hidden relation proof, produced only after reduction.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenRelationOpeningProof {
    pub vector_dory_batch: Option<HiddenVectorDoryBatchProof>,
    pub matrix_dory_batches: Vec<HiddenMatrixDoryBatchProof>,
}

/// One common-point group in a phase-level batch opening.
///
/// `relation_indices` is the deterministic, input-order partition of the
/// deferred reductions. `opening_binding` commits to the ordered outer
/// bindings of those reductions and is also used as the native Dory batch
/// transcript binding.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenRelationOpeningBatchGroupProof {
    pub relation_indices: Vec<usize>,
    pub opening_binding: [u8; 32],
    pub opening: HiddenRelationOpeningProof,
}

/// Phase-level PCS openings for a collection of deferred hidden relations.
///
/// Relations with the same logical length and terminal row point share one
/// native Dory vector batch and one native Dory batch per matrix width.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenRelationOpeningBatchProof {
    pub groups: Vec<HiddenRelationOpeningBatchGroupProof>,
}

/// Prover-only terminal MLE claims retained until the phase batch opening.
#[derive(Clone)]
pub struct HiddenRelationProverOpening<'a> {
    hidden_tables: Vec<HiddenRelationTable<'a>>,
    logical_len: usize,
    row_point: Vec<Fr>,
    evaluations: Vec<Fr>,
    evaluation_commitments: Vec<Bn254G1>,
    evaluation_blinds: Vec<Fr>,
    outer_binding: Vec<u8>,
}

/// Prover-owned terminal claims without references to the committed tables.
///
/// Protocols that create auxiliary tables can retain this small object next to
/// their owned auxiliary witnesses, then bind fresh table views immediately
/// before the phase-level Dory opening. This avoids self-referential state and
/// does not clone the source or auxiliary vectors.
#[derive(Clone)]
pub struct HiddenRelationProverOpeningClaims {
    logical_len: usize,
    row_point: Vec<Fr>,
    evaluations: Vec<Fr>,
    evaluation_commitments: Vec<Bn254G1>,
    evaluation_blinds: Vec<Fr>,
    outer_binding: Vec<u8>,
}

impl<'a> HiddenRelationProverOpening<'a> {
    pub fn hidden_tables(&self) -> &[HiddenRelationTable<'a>] {
        &self.hidden_tables
    }

    pub fn logical_len(&self) -> usize {
        self.logical_len
    }

    pub fn row_point(&self) -> &[Fr] {
        &self.row_point
    }

    pub fn evaluations(&self) -> &[Fr] {
        &self.evaluations
    }

    pub fn evaluation_commitments(&self) -> &[Bn254G1] {
        &self.evaluation_commitments
    }

    pub fn evaluation_blinds(&self) -> &[Fr] {
        &self.evaluation_blinds
    }

    pub fn outer_binding(&self) -> &[u8] {
        &self.outer_binding
    }

    /// Detach the small terminal claims from their borrowed committed tables.
    pub fn into_claims(self) -> HiddenRelationProverOpeningClaims {
        HiddenRelationProverOpeningClaims {
            logical_len: self.logical_len,
            row_point: self.row_point,
            evaluations: self.evaluations,
            evaluation_commitments: self.evaluation_commitments,
            evaluation_blinds: self.evaluation_blinds,
            outer_binding: self.outer_binding,
        }
    }
}

impl HiddenRelationProverOpeningClaims {
    pub fn logical_len(&self) -> usize {
        self.logical_len
    }

    pub fn row_point(&self) -> &[Fr] {
        &self.row_point
    }

    pub fn evaluations(&self) -> &[Fr] {
        &self.evaluations
    }

    pub fn evaluation_commitments(&self) -> &[Bn254G1] {
        &self.evaluation_commitments
    }

    pub fn evaluation_blinds(&self) -> &[Fr] {
        &self.evaluation_blinds
    }

    pub fn outer_binding(&self) -> &[u8] {
        &self.outer_binding
    }

    pub fn table_count(&self) -> usize {
        self.evaluations.len()
    }

    /// Reattach the exact committed tables in reduction order.
    pub fn bind_tables<'a>(
        &self,
        hidden_tables: Vec<HiddenRelationTable<'a>>,
    ) -> Result<HiddenRelationProverOpening<'a>, HiddenRelationError> {
        let pending = HiddenRelationProverOpening {
            hidden_tables,
            logical_len: self.logical_len,
            row_point: self.row_point.clone(),
            evaluations: self.evaluations.clone(),
            evaluation_commitments: self.evaluation_commitments.clone(),
            evaluation_blinds: self.evaluation_blinds.clone(),
            outer_binding: self.outer_binding.clone(),
        };
        validate_prover_opening(&pending)?;
        Ok(pending)
    }
}

/// Commitment-only verifier claims retained until the phase batch opening.
#[derive(Clone)]
pub struct HiddenRelationVerifierOpening<'a> {
    hidden_tables: Vec<HiddenRelationTableStatement<'a>>,
    logical_len: usize,
    row_point: Vec<Fr>,
    evaluation_commitments: Vec<Bn254G1>,
    outer_binding: Vec<u8>,
}

/// Commitment-only terminal claims detached from borrowed table descriptors.
#[derive(Clone)]
pub struct HiddenRelationVerifierOpeningClaims {
    logical_len: usize,
    row_point: Vec<Fr>,
    evaluation_commitments: Vec<Bn254G1>,
    outer_binding: Vec<u8>,
}

impl<'a> HiddenRelationVerifierOpening<'a> {
    pub fn hidden_tables(&self) -> &[HiddenRelationTableStatement<'a>] {
        &self.hidden_tables
    }

    pub fn logical_len(&self) -> usize {
        self.logical_len
    }

    pub fn row_point(&self) -> &[Fr] {
        &self.row_point
    }

    pub fn evaluation_commitments(&self) -> &[Bn254G1] {
        &self.evaluation_commitments
    }

    pub fn outer_binding(&self) -> &[u8] {
        &self.outer_binding
    }

    #[cfg(test)]
    pub(crate) fn from_test_parts(
        hidden_tables: Vec<HiddenRelationTableStatement<'a>>,
        logical_len: usize,
        row_point: Vec<Fr>,
        evaluation_commitments: Vec<Bn254G1>,
        outer_binding: Vec<u8>,
    ) -> Result<Self, HiddenRelationError> {
        let opening = Self {
            hidden_tables,
            logical_len,
            row_point,
            evaluation_commitments,
            outer_binding,
        };
        validate_verifier_opening(&opening)?;
        Ok(opening)
    }

    /// Detach terminal claims so a caller can own the table descriptors itself.
    pub fn into_claims(self) -> HiddenRelationVerifierOpeningClaims {
        HiddenRelationVerifierOpeningClaims {
            logical_len: self.logical_len,
            row_point: self.row_point,
            evaluation_commitments: self.evaluation_commitments,
            outer_binding: self.outer_binding,
        }
    }
}

impl HiddenRelationVerifierOpeningClaims {
    pub fn logical_len(&self) -> usize {
        self.logical_len
    }

    pub fn row_point(&self) -> &[Fr] {
        &self.row_point
    }

    pub fn evaluation_commitments(&self) -> &[Bn254G1] {
        &self.evaluation_commitments
    }

    pub fn outer_binding(&self) -> &[u8] {
        &self.outer_binding
    }

    pub fn table_count(&self) -> usize {
        self.evaluation_commitments.len()
    }

    /// Reattach commitment metadata in the exact reduction order.
    pub fn bind_tables<'a>(
        &self,
        hidden_tables: Vec<HiddenRelationTableStatement<'a>>,
    ) -> Result<HiddenRelationVerifierOpening<'a>, HiddenRelationError> {
        let pending = HiddenRelationVerifierOpening {
            hidden_tables,
            logical_len: self.logical_len,
            row_point: self.row_point.clone(),
            evaluation_commitments: self.evaluation_commitments.clone(),
            outer_binding: self.outer_binding.clone(),
        };
        validate_verifier_opening(&pending)?;
        Ok(pending)
    }
}

/// One hidden scalar and the Pedersen opening retained by the prover.
#[derive(Clone, Debug)]
pub struct HiddenScalarWitness {
    pub value: ArkFr,
    pub commitment: Bn254G1,
    pub blind: Fr,
}

impl HiddenScalarWitness {
    pub fn commit(parameters: &DoryProverParameters, value: ArkFr, rng: &mut impl RngCore) -> Self {
        let blind = Fr::random(rng);
        let commitment =
            Pedersen::<Bn254G1>::commit(&parameters.blindfold, &[Fr::from(value)], &blind);
        Self {
            value,
            commitment,
            blind,
        }
    }
}

/// BlindFold proof of a polynomial relation among Pedersen-committed scalars.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenScalarRelationProof {
    pub sumcheck: CommittedSumcheckProof<Bn254G1>,
    pub blindfold_transcript_state: [u8; 32],
    pub blindfold: BlindFoldProof<Fr, Bn254G1>,
}

/// Opening of the aggregate blinding in one affine Pedersen relation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLinearRelationProof {
    pub blind_delta: Fr,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HiddenRelationError {
    EmptyTables,
    InvalidLogicalLength(usize),
    TableLength {
        table: usize,
        expected: usize,
        actual: usize,
    },
    InvalidTableIndex {
        index: usize,
        table_count: usize,
    },
    PedersenCapacity {
        required: usize,
        available: usize,
    },
    NonZeroRelation,
    NonAffineRelation,
    ProofShape,
    Dory(DenseI8DoryError),
    Sumcheck(String),
    BlindFold(String),
    Encoding(String),
}

impl Display for HiddenRelationError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for HiddenRelationError {}

impl From<DenseI8DoryError> for HiddenRelationError {
    fn from(error: DenseI8DoryError) -> Self {
        Self::Dory(error)
    }
}

impl From<DoryBackendError> for HiddenRelationError {
    fn from(error: DoryBackendError) -> Self {
        Self::Dory(DenseI8DoryError::Dory(error.to_string()))
    }
}

/// Prove that the multilinear extension of `expression` is identically zero.
pub fn prove_hidden_relation(
    label: &[u8],
    parameters: &DoryProverParameters,
    tables: &[HiddenRelationTable<'_>],
    expression: &RelationExpression,
    rng: &mut impl RngCore,
) -> Result<HiddenRelationProof, HiddenRelationError> {
    prove_hidden_relation_with_public(label, parameters, tables, &[], expression, rng)
}

/// Prove an identity relation over hidden operands followed by verifier-known operands.
pub fn prove_hidden_relation_with_public(
    label: &[u8],
    parameters: &DoryProverParameters,
    hidden_tables: &[HiddenRelationTable<'_>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    rng: &mut impl RngCore,
) -> Result<HiddenRelationProof, HiddenRelationError> {
    prove_hidden_relation_complete_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        RelationCheck::Identity,
        rng,
    )
}

/// Prove that the Boolean-hypercube sum of `expression` is zero.
pub fn prove_hidden_sum_relation(
    label: &[u8],
    parameters: &DoryProverParameters,
    tables: &[HiddenRelationTable<'_>],
    expression: &RelationExpression,
    rng: &mut impl RngCore,
) -> Result<HiddenRelationProof, HiddenRelationError> {
    prove_hidden_sum_relation_with_public(label, parameters, tables, &[], expression, rng)
}

/// Prove a Boolean-hypercube sum relation with verifier-known operand tables.
pub fn prove_hidden_sum_relation_with_public(
    label: &[u8],
    parameters: &DoryProverParameters,
    hidden_tables: &[HiddenRelationTable<'_>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    rng: &mut impl RngCore,
) -> Result<HiddenRelationProof, HiddenRelationError> {
    prove_hidden_relation_complete_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        RelationCheck::Sum,
        rng,
    )
}

/// Reduce a sum relation whose Boolean-hypercube sum is a hidden committed
/// scalar instead of the public constant zero.
///
/// The claimed sum is appended to the committed sumcheck output row, so
/// BlindFold binds the input claim to its existing Pedersen commitment. The
/// returned Dory opening still contains only the actual table evaluations.
pub fn prove_hidden_claimed_sum_relation_deferred<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    tables: &[HiddenRelationTable<'a>],
    expression: &RelationExpression,
    claimed_sum: &HiddenScalarWitness,
    rng: &mut impl RngCore,
) -> Result<
    (
        HiddenRelationReductionProof,
        HiddenRelationProverOpening<'a>,
    ),
    HiddenRelationError,
> {
    prove_hidden_relation_deferred_with_check(
        label,
        parameters,
        tables,
        &[],
        expression,
        RelationCheck::Sum,
        Some(claimed_sum),
        rng,
    )
}

/// Reduce an identity relation without opening any Dory commitment.
pub fn prove_hidden_relation_deferred<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    tables: &[HiddenRelationTable<'a>],
    expression: &RelationExpression,
    rng: &mut impl RngCore,
) -> Result<
    (
        HiddenRelationReductionProof,
        HiddenRelationProverOpening<'a>,
    ),
    HiddenRelationError,
> {
    prove_hidden_relation_deferred_with_check(
        label,
        parameters,
        tables,
        &[],
        expression,
        RelationCheck::Identity,
        None,
        rng,
    )
}

/// Reduce an identity relation with verifier-known tables without PCS opening.
pub fn prove_hidden_relation_deferred_with_public<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    hidden_tables: &[HiddenRelationTable<'a>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    rng: &mut impl RngCore,
) -> Result<
    (
        HiddenRelationReductionProof,
        HiddenRelationProverOpening<'a>,
    ),
    HiddenRelationError,
> {
    prove_hidden_relation_deferred_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        RelationCheck::Identity,
        None,
        rng,
    )
}

/// Reduce a sum relation without opening any Dory commitment.
pub fn prove_hidden_sum_relation_deferred<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    tables: &[HiddenRelationTable<'a>],
    expression: &RelationExpression,
    rng: &mut impl RngCore,
) -> Result<
    (
        HiddenRelationReductionProof,
        HiddenRelationProverOpening<'a>,
    ),
    HiddenRelationError,
> {
    prove_hidden_relation_deferred_with_check(
        label,
        parameters,
        tables,
        &[],
        expression,
        RelationCheck::Sum,
        None,
        rng,
    )
}

/// Reduce a sum relation with verifier-known tables without PCS opening.
pub fn prove_hidden_sum_relation_deferred_with_public<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    hidden_tables: &[HiddenRelationTable<'a>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    rng: &mut impl RngCore,
) -> Result<
    (
        HiddenRelationReductionProof,
        HiddenRelationProverOpening<'a>,
    ),
    HiddenRelationError,
> {
    prove_hidden_relation_deferred_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        RelationCheck::Sum,
        None,
        rng,
    )
}

fn prove_hidden_relation_complete_with_check(
    label: &[u8],
    parameters: &DoryProverParameters,
    hidden_tables: &[HiddenRelationTable<'_>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    check: RelationCheck,
    rng: &mut impl RngCore,
) -> Result<HiddenRelationProof, HiddenRelationError> {
    let (reduction, pending) = prove_hidden_relation_deferred_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        check,
        None,
        rng,
    )?;
    let opening = prove_hidden_relation_opening(parameters, pending, rng)?;
    Ok(HiddenRelationProof {
        sumcheck: reduction.sumcheck,
        vector_dory_batch: opening.vector_dory_batch,
        matrix_dory_batches: opening.matrix_dory_batches,
        evaluation_commitments: reduction.evaluation_commitments,
        blindfold_transcript_state: reduction.blindfold_transcript_state,
        blindfold: reduction.blindfold,
    })
}

fn prove_hidden_relation_deferred_with_check<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    hidden_tables: &[HiddenRelationTable<'a>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    check: RelationCheck,
    claimed_sum: Option<&HiddenScalarWitness>,
    rng: &mut impl RngCore,
) -> Result<
    (
        HiddenRelationReductionProof,
        HiddenRelationProverOpening<'a>,
    ),
    HiddenRelationError,
> {
    let logical_len = validate_prover_tables(hidden_tables, public_tables, expression)?;
    let table_count = hidden_tables.len() + public_tables.len();
    let num_vars = logical_len.trailing_zeros() as usize;
    let degree = expression.degree() + usize::from(check == RelationCheck::Identity);
    if degree == 0 {
        return Err(HiddenRelationError::ProofShape);
    }
    if let Some(claimed_sum) = claimed_sum {
        if check != RelationCheck::Sum
            || !Pedersen::<Bn254G1>::verify(
                &parameters.blindfold,
                &claimed_sum.commitment,
                &[Fr::from(claimed_sum.value)],
                &claimed_sum.blind,
            )
        {
            return Err(HiddenRelationError::ProofShape);
        }
    }
    validate_capacity(
        parameters.blindfold.message_generators.len(),
        degree,
        table_count + usize::from(claimed_sum.is_some()),
    )?;

    let statements = hidden_tables
        .iter()
        .map(|table| HiddenRelationTableStatement::from(table.committed))
        .collect::<Vec<_>>();
    let public_digests = public_table_digests(public_tables)?;
    let mut transcript = relation_transcript(
        label,
        &statements,
        &public_digests,
        expression,
        logical_len,
        check,
        claimed_sum.map(|claim| &claim.commitment),
    )?;
    let zero_test_point = if check == RelationCheck::Identity {
        transcript.challenge_vector(num_vars)
    } else {
        Vec::new()
    };
    let mut current_tables = hidden_tables
        .iter()
        .map(|table| {
            table
                .values
                .iter()
                .copied()
                .map(Fr::from)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for table in public_tables {
        current_tables.push(
            table
                .prover_values()?
                .iter()
                .copied()
                .map(Fr::from)
                .collect::<Vec<_>>(),
        );
    }
    let mut current_eq = if check == RelationCheck::Identity {
        EqPolynomial::<Fr>::evals(&zero_test_point, None)
    } else {
        vec![Fr::one(); logical_len]
    };
    let mut running_claim = claimed_sum
        .map(|claim| Fr::from(claim.value))
        .unwrap_or_else(Fr::zero);
    let mut sumcheck_builder =
        CommittedSumcheckBuilder::<Fr, Pedersen<Bn254G1>, _>::new(&parameters.blindfold, &mut *rng)
            .map_err(|error| HiddenRelationError::Sumcheck(error.to_string()))?;
    let mut sumcheck_point = Vec::with_capacity(num_vars);

    for _ in 0..num_vars {
        let round = relation_round_polynomial(&current_tables, &current_eq, expression, degree)?;
        if round.evaluate(Fr::zero()) + round.evaluate(Fr::one()) != running_claim {
            return Err(HiddenRelationError::NonZeroRelation);
        }
        let challenge = sumcheck_builder
            .commit_round(&round, &mut transcript)
            .map_err(|error| HiddenRelationError::Sumcheck(error.to_string()))?;
        running_claim = round.evaluate(challenge);
        bind_all(&mut current_tables, challenge)?;
        bind_one(&mut current_eq, challenge)?;
        sumcheck_point.push(challenge);
    }

    let evaluations = current_tables
        .iter()
        .map(|table| {
            table
                .first()
                .copied()
                .ok_or(HiddenRelationError::ProofShape)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut output_values = evaluations.clone();
    if let Some(claimed_sum) = claimed_sum {
        output_values.push(Fr::from(claimed_sum.value));
    }
    let (sumcheck, sumcheck_witness) = sumcheck_builder
        .finish(&output_values, &mut transcript)
        .map_err(|error| HiddenRelationError::Sumcheck(error.to_string()))?;
    let SumcheckProof::Committed(sumcheck) = sumcheck else {
        return Err(HiddenRelationError::ProofShape);
    };

    let outer_binding = relation_outer_binding(
        label,
        &statements,
        &public_digests,
        expression,
        logical_len,
        &zero_test_point,
        &sumcheck,
        check,
        claimed_sum.map(|claim| &claim.commitment),
    )?;
    let mut evaluation_commitments = Vec::with_capacity(table_count);
    let mut evaluation_blinds = Vec::with_capacity(table_count);
    for (table_index, &evaluation) in evaluations[..hidden_tables.len()].iter().enumerate() {
        if let Some(previous) = (0..table_index).find(|&previous| {
            same_committed_matrix_column(
                hidden_tables[previous].committed,
                hidden_tables[table_index].committed,
            )
        }) {
            if evaluations[previous] != evaluation {
                return Err(HiddenRelationError::ProofShape);
            }
            evaluation_commitments.push(evaluation_commitments[previous]);
            evaluation_blinds.push(evaluation_blinds[previous]);
            continue;
        }
        let evaluation_blind = Fr::random(&mut *rng);
        evaluation_commitments.push(Pedersen::<Bn254G1>::commit(
            &parameters.blindfold,
            &[evaluation],
            &evaluation_blind,
        ));
        evaluation_blinds.push(evaluation_blind);
    }
    for &evaluation in &evaluations[hidden_tables.len()..] {
        evaluation_commitments.push(Pedersen::<Bn254G1>::commit(
            &parameters.blindfold,
            &[evaluation],
            &Fr::zero(),
        ));
        evaluation_blinds.push(Fr::zero());
    }
    let mut all_evaluation_commitments = evaluation_commitments.clone();
    let mut all_evaluation_blinds = evaluation_blinds.clone();
    if let Some(claimed_sum) = claimed_sum {
        all_evaluation_commitments.push(claimed_sum.commitment);
        all_evaluation_blinds.push(claimed_sum.blind);
    }
    let opening_coefficients =
        bind_evaluation_commitments(&mut transcript, &all_evaluation_commitments);
    let final_evaluation = combine_scalars(&output_values, &opening_coefficients);
    let final_evaluation_blind = combine_scalars(&all_evaluation_blinds, &opening_coefficients);

    let protocol = build_protocol(
        expression,
        degree,
        num_vars,
        parameters.blindfold.message_generators.len(),
        &zero_test_point,
        &sumcheck_point,
        &sumcheck,
        &all_evaluation_commitments,
        &opening_coefficients,
        check,
        claimed_sum.is_some(),
        &mut relation_transcript(
            label,
            &statements,
            &public_digests,
            expression,
            logical_len,
            check,
            claimed_sum.map(|claim| &claim.commitment),
        )?,
    )?;
    let assigned = protocol
        .assign_witness(
            &[SumcheckDomainSpec::BooleanHypercube],
            &[&sumcheck_witness],
            &[final_evaluation],
            &[final_evaluation_blind],
            &mut *rng,
        )
        .map_err(|error| HiddenRelationError::BlindFold(error.to_string()))?;
    let blindfold_transcript_state = transcript.state();
    let blindfold = prove_blindfold::<Fr, Pedersen<Bn254G1>, _, _>(
        &parameters.blindfold,
        &protocol,
        &mut transcript,
        BlindFoldWitness {
            rows: &assigned.rows,
            blindings: &assigned.blindings,
            eval_outputs: &[final_evaluation],
            eval_blindings: &[final_evaluation_blind],
        },
        &mut *rng,
    )
    .map_err(|error| HiddenRelationError::BlindFold(error.to_string()))?;

    let hidden_evaluation_commitments = evaluation_commitments[..hidden_tables.len()].to_vec();
    let hidden_evaluation_blinds = evaluation_blinds[..hidden_tables.len()].to_vec();
    let hidden_evaluations = evaluations[..hidden_tables.len()].to_vec();
    Ok((
        HiddenRelationReductionProof {
            sumcheck,
            evaluation_commitments: hidden_evaluation_commitments.clone(),
            blindfold_transcript_state,
            blindfold,
        },
        HiddenRelationProverOpening {
            hidden_tables: hidden_tables.to_vec(),
            logical_len,
            row_point: sumcheck_point,
            evaluations: hidden_evaluations,
            evaluation_commitments: hidden_evaluation_commitments,
            evaluation_blinds: hidden_evaluation_blinds,
            outer_binding,
        },
    ))
}

/// Verify a hidden zero-test without receiving any operand evaluation scalar.
pub fn verify_hidden_relation(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    tables: &[HiddenRelationTableStatement<'_>],
    expression: &RelationExpression,
    proof: &HiddenRelationProof,
) -> Result<(), HiddenRelationError> {
    verify_hidden_relation_with_public(label, parameters, tables, &[], expression, proof)
}

/// Verify an identity relation with verifier-known operand tables.
pub fn verify_hidden_relation_with_public(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    hidden_tables: &[HiddenRelationTableStatement<'_>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    proof: &HiddenRelationProof,
) -> Result<(), HiddenRelationError> {
    verify_hidden_relation_complete_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        proof,
        RelationCheck::Identity,
    )
}

/// Verify a hidden Boolean-hypercube sum relation.
pub fn verify_hidden_sum_relation(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    tables: &[HiddenRelationTableStatement<'_>],
    expression: &RelationExpression,
    proof: &HiddenRelationProof,
) -> Result<(), HiddenRelationError> {
    verify_hidden_sum_relation_with_public(label, parameters, tables, &[], expression, proof)
}

/// Verify a Boolean-hypercube sum relation with verifier-known operand tables.
pub fn verify_hidden_sum_relation_with_public(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    hidden_tables: &[HiddenRelationTableStatement<'_>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    proof: &HiddenRelationProof,
) -> Result<(), HiddenRelationError> {
    verify_hidden_relation_complete_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        proof,
        RelationCheck::Sum,
    )
}

/// Verify an identity reduction and return its commitment-only PCS claims.
pub fn verify_hidden_relation_deferred<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    tables: &[HiddenRelationTableStatement<'a>],
    expression: &RelationExpression,
    proof: &HiddenRelationReductionProof,
) -> Result<HiddenRelationVerifierOpening<'a>, HiddenRelationError> {
    verify_hidden_relation_deferred_with_check(
        label,
        parameters,
        tables,
        &[],
        expression,
        proof,
        RelationCheck::Identity,
        None,
    )
}

/// Verify an identity reduction with public tables and defer its PCS opening.
pub fn verify_hidden_relation_deferred_with_public<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    hidden_tables: &[HiddenRelationTableStatement<'a>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    proof: &HiddenRelationReductionProof,
) -> Result<HiddenRelationVerifierOpening<'a>, HiddenRelationError> {
    verify_hidden_relation_deferred_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        proof,
        RelationCheck::Identity,
        None,
    )
}

/// Verify a sum reduction and return its commitment-only PCS claims.
pub fn verify_hidden_sum_relation_deferred<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    tables: &[HiddenRelationTableStatement<'a>],
    expression: &RelationExpression,
    proof: &HiddenRelationReductionProof,
) -> Result<HiddenRelationVerifierOpening<'a>, HiddenRelationError> {
    verify_hidden_relation_deferred_with_check(
        label,
        parameters,
        tables,
        &[],
        expression,
        proof,
        RelationCheck::Sum,
        None,
    )
}

/// Verify a sum reduction with public tables and defer its PCS opening.
pub fn verify_hidden_sum_relation_deferred_with_public<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    hidden_tables: &[HiddenRelationTableStatement<'a>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    proof: &HiddenRelationReductionProof,
) -> Result<HiddenRelationVerifierOpening<'a>, HiddenRelationError> {
    verify_hidden_relation_deferred_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        proof,
        RelationCheck::Sum,
        None,
    )
}

/// Verify a deferred sum relation against a hidden committed input claim.
pub fn verify_hidden_claimed_sum_relation_deferred<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    tables: &[HiddenRelationTableStatement<'a>],
    expression: &RelationExpression,
    claimed_sum_commitment: &Bn254G1,
    proof: &HiddenRelationReductionProof,
) -> Result<HiddenRelationVerifierOpening<'a>, HiddenRelationError> {
    verify_hidden_relation_deferred_with_check(
        label,
        parameters,
        tables,
        &[],
        expression,
        proof,
        RelationCheck::Sum,
        Some(claimed_sum_commitment),
    )
}

fn verify_hidden_relation_complete_with_check(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    hidden_tables: &[HiddenRelationTableStatement<'_>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    proof: &HiddenRelationProof,
    check: RelationCheck,
) -> Result<(), HiddenRelationError> {
    let reduction = HiddenRelationReductionProof {
        sumcheck: proof.sumcheck.clone(),
        evaluation_commitments: proof.evaluation_commitments.clone(),
        blindfold_transcript_state: proof.blindfold_transcript_state,
        blindfold: proof.blindfold.clone(),
    };
    let pending = verify_hidden_relation_deferred_with_check(
        label,
        parameters,
        hidden_tables,
        public_tables,
        expression,
        &reduction,
        check,
        None,
    )?;
    verify_hidden_relation_opening(
        parameters,
        pending,
        &HiddenRelationOpeningProof {
            vector_dory_batch: proof.vector_dory_batch.clone(),
            matrix_dory_batches: proof.matrix_dory_batches.clone(),
        },
    )
}

fn verify_hidden_relation_deferred_with_check<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    hidden_tables: &[HiddenRelationTableStatement<'a>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
    proof: &HiddenRelationReductionProof,
    check: RelationCheck,
    claimed_sum_commitment: Option<&Bn254G1>,
) -> Result<HiddenRelationVerifierOpening<'a>, HiddenRelationError> {
    let logical_len = validate_verifier_tables(hidden_tables, public_tables, expression)?;
    let table_count = hidden_tables.len() + public_tables.len();
    let num_vars = logical_len.trailing_zeros() as usize;
    let degree = expression.degree() + usize::from(check == RelationCheck::Identity);
    if degree == 0 {
        return Err(HiddenRelationError::ProofShape);
    }
    if claimed_sum_commitment.is_some() && check != RelationCheck::Sum {
        return Err(HiddenRelationError::ProofShape);
    }
    validate_capacity(
        parameters.blindfold.message_generators.len(),
        degree,
        table_count + usize::from(claimed_sum_commitment.is_some()),
    )?;
    if proof.evaluation_commitments.len() != hidden_tables.len() {
        return Err(HiddenRelationError::ProofShape);
    }

    let public_digests = public_table_digests(public_tables)?;
    let mut transcript = relation_transcript(
        label,
        hidden_tables,
        &public_digests,
        expression,
        logical_len,
        check,
        claimed_sum_commitment,
    )?;
    let zero_test_point = if check == RelationCheck::Identity {
        transcript.challenge_vector(num_vars)
    } else {
        Vec::new()
    };
    let consistency = SumcheckProof::<Fr, Bn254G1>::Committed(proof.sumcheck.clone())
        .verify_committed_consistency(SumcheckStatement::new(num_vars, degree), &mut transcript)
        .map_err(|error| HiddenRelationError::Sumcheck(error.to_string()))?;
    let sumcheck_point = consistency.challenges();
    let outer_binding = relation_outer_binding(
        label,
        hidden_tables,
        &public_digests,
        expression,
        logical_len,
        &zero_test_point,
        &proof.sumcheck,
        check,
        claimed_sum_commitment,
    )?;
    let hidden_evaluation_commitments = &proof.evaluation_commitments;
    let mut evaluation_commitments = hidden_evaluation_commitments.clone();
    for table in public_tables {
        let evaluation = table.evaluate(&sumcheck_point)?;
        evaluation_commitments.push(Pedersen::<Bn254G1>::commit(
            &parameters.blindfold,
            &[evaluation],
            &Fr::zero(),
        ));
    }
    let mut all_evaluation_commitments = evaluation_commitments.clone();
    if let Some(commitment) = claimed_sum_commitment {
        all_evaluation_commitments.push(*commitment);
    }
    let opening_coefficients =
        bind_evaluation_commitments(&mut transcript, &all_evaluation_commitments);

    let protocol = build_protocol_from_consistency(
        expression,
        degree,
        num_vars,
        parameters.blindfold.message_generators.len(),
        &zero_test_point,
        &sumcheck_point,
        consistency,
        &proof.sumcheck,
        &all_evaluation_commitments,
        &opening_coefficients,
        check,
        claimed_sum_commitment.is_some(),
    )?;
    if transcript.state() != proof.blindfold_transcript_state {
        return Err(HiddenRelationError::Encoding(
            "BlindFold transcript prefix mismatch".to_owned(),
        ));
    }
    protocol
        .verify::<Pedersen<Bn254G1>, _>(&proof.blindfold, &parameters.blindfold, &mut transcript)
        .map_err(|error| HiddenRelationError::BlindFold(format!("{error:?}")))?;
    Ok(HiddenRelationVerifierOpening {
        hidden_tables: hidden_tables.to_vec(),
        logical_len,
        row_point: sumcheck_point,
        evaluation_commitments: hidden_evaluation_commitments.to_vec(),
        outer_binding,
    })
}

fn build_protocol(
    expression: &RelationExpression,
    degree: usize,
    num_vars: usize,
    row_len: usize,
    zero_test_point: &[Fr],
    sumcheck_point: &[Fr],
    sumcheck: &CommittedSumcheckProof<Bn254G1>,
    evaluation_commitments: &[Bn254G1],
    opening_coefficients: &[Fr],
    check: RelationCheck,
    hidden_input_claim: bool,
    consistency_transcript: &mut Blake2bTranscript<Fr>,
) -> Result<BlindFoldProtocol<Fr, Bn254G1>, HiddenRelationError> {
    if check == RelationCheck::Identity {
        let _ = consistency_transcript.challenge_vector(num_vars);
    }
    let consistency = SumcheckProof::<Fr, Bn254G1>::Committed(sumcheck.clone())
        .verify_committed_consistency(
            SumcheckStatement::new(num_vars, degree),
            consistency_transcript,
        )
        .map_err(|error| HiddenRelationError::Sumcheck(error.to_string()))?;
    let replayed_coefficients =
        bind_evaluation_commitments(consistency_transcript, evaluation_commitments);
    if replayed_coefficients != opening_coefficients {
        return Err(HiddenRelationError::Encoding(
            "relation opening batching challenge mismatch".to_owned(),
        ));
    }
    build_protocol_from_consistency(
        expression,
        degree,
        num_vars,
        row_len,
        zero_test_point,
        sumcheck_point,
        consistency,
        sumcheck,
        evaluation_commitments,
        opening_coefficients,
        check,
        hidden_input_claim,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_protocol_from_consistency(
    expression: &RelationExpression,
    degree: usize,
    num_vars: usize,
    row_len: usize,
    zero_test_point: &[Fr],
    sumcheck_point: &[Fr],
    consistency: jolt_sumcheck::CommittedSumcheckConsistency<Fr, Bn254G1>,
    sumcheck: &CommittedSumcheckProof<Bn254G1>,
    evaluation_commitments: &[Bn254G1],
    opening_coefficients: &[Fr],
    check: RelationCheck,
    hidden_input_claim: bool,
) -> Result<BlindFoldProtocol<Fr, Bn254G1>, HiddenRelationError> {
    if opening_coefficients.len() != evaluation_commitments.len() {
        return Err(HiddenRelationError::ProofShape);
    }
    let eq_evaluation = if check == RelationCheck::Identity {
        EqPolynomial::<Fr>::mle(zero_test_point, sumcheck_point)
    } else {
        Fr::one()
    };
    let table_count = evaluation_commitments.len() - usize::from(hidden_input_claim);
    expression.validate(table_count)?;
    let output_expression = constant(eq_evaluation) * expression.claim_expression();
    let opening_ids = (0..evaluation_commitments.len()).collect::<Vec<_>>();
    let input_expression = if hidden_input_claim {
        opening(table_count)
    } else {
        constant(Fr::zero())
    };
    let mut builder = BlindFoldProtocol::<Fr, Bn254G1>::builder::<usize, (), usize>()
        .stage("hidden-relation-zero-test")
        .sumcheck(SumcheckStatement::new(num_vars, degree))
        .domain(SumcheckDomainSpec::BooleanHypercube)
        .consistency(consistency)
        .output_claim_rows(opening_ids.clone(), row_len, sumcheck.output_claims.clone())
        .input_claim(input_expression)
        .output_claim(output_expression)
        .finish_stage()
        .map_err(|error| HiddenRelationError::BlindFold(error.to_string()))?;
    builder = builder.final_opening(
        opening_ids,
        opening_coefficients.to_vec(),
        combine_commitments(evaluation_commitments, opening_coefficients),
    );
    builder
        .build()
        .map_err(|error| HiddenRelationError::BlindFold(error.to_string()))
}

fn validate_prover_opening(
    pending: &HiddenRelationProverOpening<'_>,
) -> Result<(), HiddenRelationError> {
    let table_count = pending.hidden_tables.len();
    if pending.evaluations.len() != table_count
        || pending.evaluation_commitments.len() != table_count
        || pending.evaluation_blinds.len() != table_count
    {
        return Err(HiddenRelationError::ProofShape);
    }
    for table in &pending.hidden_tables {
        if table.values.len() != pending.logical_len
            || table.committed.logical_len != pending.logical_len
        {
            return Err(HiddenRelationError::ProofShape);
        }
    }
    Ok(())
}

fn validate_verifier_opening(
    pending: &HiddenRelationVerifierOpening<'_>,
) -> Result<(), HiddenRelationError> {
    if pending.evaluation_commitments.len() != pending.hidden_tables.len()
        || pending
            .hidden_tables
            .iter()
            .any(|table| table.logical_len != pending.logical_len)
    {
        return Err(HiddenRelationError::ProofShape);
    }
    Ok(())
}

fn same_committed_matrix_column(
    left: &CommittedDoryFieldVector,
    right: &CommittedDoryFieldVector,
) -> bool {
    match (&left.matrix, &right.matrix) {
        (Some(left_matrix), Some(right_matrix)) => {
            left_matrix.commitment == right_matrix.commitment
                && left.matrix_column == right.matrix_column
        }
        _ => false,
    }
}

fn validate_prover_tables(
    hidden_tables: &[HiddenRelationTable<'_>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
) -> Result<usize, HiddenRelationError> {
    let statements = hidden_tables
        .iter()
        .map(|table| HiddenRelationTableStatement::from(table.committed))
        .collect::<Vec<_>>();
    let logical_len = validate_verifier_tables(&statements, public_tables, expression)?;
    for (index, table) in hidden_tables.iter().enumerate() {
        if table.values.len() != logical_len {
            return Err(HiddenRelationError::TableLength {
                table: index,
                expected: logical_len,
                actual: table.values.len(),
            });
        }
        if let Some(matrix) = &table.committed.matrix {
            if matrix.padded_rows != logical_len
                || matrix.logical_cols == 0
                || matrix.logical_cols > matrix.padded_cols
                || table.committed.matrix_column >= matrix.logical_cols
                || matrix.values[table.committed.matrix_column * logical_len
                    ..(table.committed.matrix_column + 1) * logical_len]
                    != *table.values
            {
                return Err(HiddenRelationError::ProofShape);
            }
        }
    }
    for (public_index, table) in public_tables.iter().enumerate() {
        if table.prover_values()?.len() != logical_len {
            return Err(HiddenRelationError::TableLength {
                table: hidden_tables.len() + public_index,
                expected: logical_len,
                actual: table.prover_values()?.len(),
            });
        }
    }
    Ok(logical_len)
}

fn validate_verifier_tables(
    hidden_tables: &[HiddenRelationTableStatement<'_>],
    public_tables: &[PublicRelationTable<'_>],
    expression: &RelationExpression,
) -> Result<usize, HiddenRelationError> {
    let logical_len = hidden_tables
        .first()
        .map(|table| table.logical_len)
        .or_else(|| public_tables.first().map(|table| table.logical_len()))
        .ok_or(HiddenRelationError::EmptyTables)?;
    if logical_len < 2 || !logical_len.is_power_of_two() {
        return Err(HiddenRelationError::InvalidLogicalLength(logical_len));
    }
    for (index, table) in hidden_tables.iter().enumerate() {
        if table.logical_len != logical_len {
            return Err(HiddenRelationError::TableLength {
                table: index,
                expected: logical_len,
                actual: table.logical_len,
            });
        }
        if let Some(matrix) = table.matrix {
            if matrix.logical_cols == 0
                || matrix.padded_cols == 0
                || matrix.logical_cols > matrix.padded_cols
                || !matrix.padded_cols.is_power_of_two()
                || matrix.column >= matrix.logical_cols
            {
                return Err(HiddenRelationError::ProofShape);
            }
        }
    }
    for (public_index, table) in public_tables.iter().enumerate() {
        if table.logical_len() != logical_len {
            return Err(HiddenRelationError::TableLength {
                table: hidden_tables.len() + public_index,
                expected: logical_len,
                actual: table.logical_len(),
            });
        }
    }
    expression.validate(hidden_tables.len() + public_tables.len())?;
    Ok(logical_len)
}

fn public_table_digests(
    tables: &[PublicRelationTable<'_>],
) -> Result<Vec<[u8; 32]>, HiddenRelationError> {
    tables
        .iter()
        .map(|table| table.transcript_digest())
        .collect()
}

fn public_table_digest(values: &[ArkFr]) -> Result<[u8; 32], HiddenRelationError> {
    let mut hasher = Sha256::new();
    hasher.update(b"parcomm-hidden-relation-public-table-v1");
    hasher.update((values.len() as u64).to_le_bytes());
    let mut encoded = Vec::new();
    for value in values {
        encoded.clear();
        value
            .serialize_compressed(&mut encoded)
            .map_err(|error| HiddenRelationError::Encoding(error.to_string()))?;
        hasher.update((encoded.len() as u64).to_le_bytes());
        hasher.update(&encoded);
    }
    Ok(hasher.finalize().into())
}

fn evaluate_public_table(values: &[ArkFr], point: &[Fr]) -> Result<Fr, HiddenRelationError> {
    if values.len() < 2
        || !values.len().is_power_of_two()
        || point.len() != values.len().trailing_zeros() as usize
    {
        return Err(HiddenRelationError::ProofShape);
    }
    let mut current = values.iter().copied().map(Fr::from).collect::<Vec<_>>();
    for &challenge in point {
        bind_one(&mut current, challenge)?;
    }
    current
        .first()
        .copied()
        .ok_or(HiddenRelationError::ProofShape)
}

fn validate_capacity(
    available: usize,
    degree: usize,
    table_count: usize,
) -> Result<(), HiddenRelationError> {
    let required = (degree + 1).max(table_count.min(available));
    if degree + 1 > available {
        return Err(HiddenRelationError::PedersenCapacity {
            required,
            available,
        });
    }
    Ok(())
}

fn relation_round_polynomial(
    tables: &[Vec<Fr>],
    eq: &[Fr],
    expression: &RelationExpression,
    degree: usize,
) -> Result<UnivariatePoly<Fr>, HiddenRelationError> {
    let length = eq.len();
    if length < 2 || !length.is_power_of_two() || tables.iter().any(|table| table.len() != length) {
        return Err(HiddenRelationError::ProofShape);
    }
    let half = length / 2;
    let points = (0..=degree)
        .map(|point| Fr::from_u64(point as u64))
        .collect::<Vec<_>>();
    let evaluations = (0..half)
        .into_par_iter()
        .with_min_len(64)
        .fold(
            || (vec![Fr::zero(); degree + 1], vec![Fr::zero(); tables.len()]),
            |(mut partial, mut operand_values), row| {
                for (&point, value) in points.iter().zip(&mut partial) {
                    operand_values
                        .iter_mut()
                        .zip(tables)
                        .for_each(|(operand, table)| {
                            *operand = line(table[row], table[row + half], point);
                        });
                    *value +=
                        line(eq[row], eq[row + half], point) * expression.evaluate(&operand_values);
                }
                (partial, operand_values)
            },
        )
        .map(|(partial, _)| partial)
        .reduce(
            || vec![Fr::zero(); degree + 1],
            |mut left, right| {
                left.iter_mut()
                    .zip(right)
                    .for_each(|(left, right)| *left += right);
                left
            },
        );
    Ok(UnivariatePoly::from_evals(&evaluations))
}

fn bind_all(tables: &mut [Vec<Fr>], challenge: Fr) -> Result<(), HiddenRelationError> {
    if tables
        .iter()
        .any(|table| table.len() < 2 || !table.len().is_power_of_two())
    {
        return Err(HiddenRelationError::ProofShape);
    }
    tables.par_iter_mut().for_each(|table| {
        let half = table.len() / 2;
        let (left, right) = table.split_at_mut(half);
        left.par_iter_mut()
            .zip(right.par_iter())
            .for_each(|(left, &right)| *left = line(*left, right, challenge));
        table.truncate(half);
    });
    Ok(())
}

fn bind_one(values: &mut Vec<Fr>, challenge: Fr) -> Result<(), HiddenRelationError> {
    if values.len() < 2 || !values.len().is_power_of_two() {
        return Err(HiddenRelationError::ProofShape);
    }
    let half = values.len() / 2;
    for index in 0..half {
        values[index] = line(values[index], values[index + half], challenge);
    }
    values.truncate(half);
    Ok(())
}

fn line(left: Fr, right: Fr, point: Fr) -> Fr {
    left + point * (right - left)
}

fn relation_transcript(
    label: &[u8],
    hidden_tables: &[HiddenRelationTableStatement<'_>],
    public_digests: &[[u8; 32]],
    expression: &RelationExpression,
    logical_len: usize,
    check: RelationCheck,
    claimed_sum_commitment: Option<&Bn254G1>,
) -> Result<Blake2bTranscript<Fr>, HiddenRelationError> {
    let mut transcript = Blake2bTranscript::<Fr>::new(b"parcomm-hidden-relation-v2");
    transcript.append(&Label(b"hidden_relation_statement"));
    transcript.append(&LabelWithCount(b"relation_label", label.len() as u64));
    transcript.append_bytes(label);
    transcript.append_labeled(b"logical_len", &U64Word(logical_len as u64));
    transcript.append_labeled(
        b"relation_check",
        &U64Word(u64::from(check == RelationCheck::Sum)),
    );
    if let Some(commitment) = claimed_sum_commitment {
        transcript.append(&Label(b"hidden_sum_claim"));
        transcript.append_labeled(b"hidden_sum_claim_commitment", commitment);
    }
    transcript.append(&LabelWithCount(
        b"relation_tables",
        hidden_tables.len() as u64,
    ));
    for table in hidden_tables {
        transcript.append_labeled(b"relation_table_commitment", table.commitment);
        transcript.append_labeled(
            b"relation_table_logical_len",
            &U64Word(table.logical_len as u64),
        );
        let (logical_cols, padded_cols, column) = table
            .matrix
            .map(|matrix| (matrix.logical_cols, matrix.padded_cols, matrix.column))
            .unwrap_or((0, 0, 0));
        transcript.append_labeled(
            b"relation_matrix_logical_cols",
            &U64Word(logical_cols as u64),
        );
        transcript.append_labeled(b"relation_matrix_cols", &U64Word(padded_cols as u64));
        transcript.append_labeled(b"relation_matrix_col", &U64Word(column as u64));
    }
    if !public_digests.is_empty() {
        transcript.append(&LabelWithCount(
            b"relation_public_tables",
            public_digests.len() as u64,
        ));
        for digest in public_digests {
            transcript.append(&LabelWithCount(b"rel_public_digest", digest.len() as u64));
            transcript.append_bytes(digest);
        }
    }
    let expression_bytes = bincode::serialize(expression)
        .map_err(|error| HiddenRelationError::Encoding(error.to_string()))?;
    transcript.append(&LabelWithCount(
        b"relation_expression",
        expression_bytes.len() as u64,
    ));
    transcript.append_bytes(&expression_bytes);
    Ok(transcript)
}

fn relation_outer_binding(
    label: &[u8],
    hidden_tables: &[HiddenRelationTableStatement<'_>],
    public_digests: &[[u8; 32]],
    expression: &RelationExpression,
    logical_len: usize,
    zero_test_point: &[Fr],
    sumcheck: &CommittedSumcheckProof<Bn254G1>,
    check: RelationCheck,
    claimed_sum_commitment: Option<&Bn254G1>,
) -> Result<Vec<u8>, HiddenRelationError> {
    let commitments = hidden_tables
        .iter()
        .map(|table| {
            let matrix = table
                .matrix
                .map(|matrix| (matrix.logical_cols, matrix.padded_cols, matrix.column));
            (
                commitment_binding_bytes(table.commitment),
                table.logical_len,
                matrix,
            )
        })
        .collect::<Vec<_>>();
    let encoded = if let Some(commitment) = claimed_sum_commitment {
        bincode::serialize(&(
            b"parcomm-hidden-relation-claimed-sum-binding-v1".as_slice(),
            label,
            logical_len,
            commitments,
            public_digests,
            expression,
            check,
            commitment,
            zero_test_point,
            sumcheck,
        ))
    } else if public_digests.is_empty() {
        bincode::serialize(&(
            label,
            logical_len,
            commitments,
            expression,
            check,
            zero_test_point,
            sumcheck,
        ))
    } else {
        bincode::serialize(&(
            b"parcomm-hidden-relation-public-binding-v1".as_slice(),
            label,
            logical_len,
            commitments,
            public_digests,
            expression,
            check,
            zero_test_point,
            sumcheck,
        ))
    };
    encoded.map_err(|error| HiddenRelationError::Encoding(error.to_string()))
}

fn bind_evaluation_commitments(
    transcript: &mut Blake2bTranscript<Fr>,
    commitments: &[Bn254G1],
) -> Vec<Fr> {
    transcript.append(&LabelWithCount(b"rel_eval_coms", commitments.len() as u64));
    for commitment in commitments {
        transcript.append_labeled(b"rel_eval_com", commitment);
    }
    let mut challenge = transcript.challenge();
    while challenge.is_zero() {
        transcript.append_labeled(b"rel_retry", &U64Word(1));
        challenge = transcript.challenge();
    }
    let mut coefficient = Fr::one();
    (0..commitments.len())
        .map(|_| {
            let current = coefficient;
            coefficient *= challenge;
            current
        })
        .collect()
}

fn combine_scalars(values: &[Fr], coefficients: &[Fr]) -> Fr {
    values
        .iter()
        .zip(coefficients)
        .map(|(&value, coefficient)| value * coefficient)
        .sum()
}

fn combine_commitments(commitments: &[Bn254G1], coefficients: &[Fr]) -> Bn254G1 {
    Bn254G1::msm(commitments, coefficients)
}

#[cfg(test)]
mod tests;
