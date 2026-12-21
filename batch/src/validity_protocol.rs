//! End-to-end orchestration for the closed fixed-capacity Section 6 protocol.
//!
//! At commit time, the prover fixes a public [`Section6PublicCapacity`] and
//! commits four persistent Dory commitments `(C_a, C_S, C_D, C_D')`:
//!
//! * `C_a`: the dense native short-integer BVA zero-padded implicitly to `K_hat`;
//! * `C_S`: `[active_mat | is_last_mat | mu | nu]` padded to `cover`;
//! * `C_D`: `[active_bucket | is_last_bucket | D_eta | D_Z]` padded to `cover`;
//! * `C_D'`: `[D_eta' | D_Z' | k]` padded to `cover`.
//!
//! Each opening commits the claim-point matrix `C_X` and claimed-value vector
//! `C_V`, derives the tensor batching point `x in (F \ {0, -1})^d` from
//! `(commit_statement, C_X, C_V)` without revealing any claimed values, binds
//! `c_norm = Eval(u, x) / scale(x)` in a hiding Pedersen commitment opened
//! against `C_V` in the terminal Dory batch, runs hidden-claim Packed
//! EO-LiteBullet against `C_c = scale(x) * C_{c_norm}` over length `K_hat`,
//! certifies shape validity (either once at commit time via
//! [`prove_shape_registration`] / [`verify_commit_registration`] or inline per
//! opening via [`prove_validity_opening`] / [`verify_validity_opening`]) and
//! TBV compilation/evaluation purely from the persistent commitments, opens
//! `C_a` directly, and discharges every other deferred claim in one terminal
//! Dory batch (2 physical Dory proofs and 1 physical LogUp reduction per opening).

use std::{convert::Infallible, fmt::Display, time::Instant};

use ark_bn254::Fr;
use ark_ff::{One, PrimeField, Zero};
use ark_std::rand::{CryptoRng, RngCore};
use jolt_crypto::{Bn254G1, JoltGroup};
use jolt_dory::DoryCommitment;
use jolt_field::Fr as JoltFr;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    bucketed_ip::{
        BvaI16Source, BvaI8Geometry, BvaI8Source, BvaInteger, BvaLayout, PaddingWorkCounters,
        StreamingEoProfile, TensorBasisVector,
    },
    hidden_logup::{HiddenLogUpError, HiddenLogUpHeterogeneousReductionProof},
    hidden_logup_union::{
        prove_hidden_logup_union_family_data_deferred_on_grid,
        verify_hidden_logup_union_family_data_deferred_on_grid, HiddenLogUpUnionError,
    },
    hidden_packed_eo::{
        prove_hidden_bva_i16_opening_profiled, prove_hidden_bva_opening_profiled,
        prove_hidden_packed_shortint_reduction_hidden_claim,
        verify_hidden_packed_reduction_hidden_claim, verify_hidden_shortint_bva_opening_profiled,
        HiddenBvaOpeningProof, HiddenBvaOpeningProverProfile, HiddenBvaOpeningVerifierProfile,
        HiddenPackedEoError, HiddenPackedEoProof, HiddenPackedEoProverError,
        HiddenPackedEoProverState,
    },
    hidden_relation::HiddenScalarWitness,
    jolt_dory::{
        normalize_monomial_mle_claim, CommittedDoryBva, DenseI16BvaSource, DenseI8BvaSource,
        DoryProverParameters, DoryVerifierParameters,
    },
    matrix_collection::DenseMatrixBva,
    section6_claim_collection::{Section6ProverClaimCollection, Section6VerifierClaimCollection},
    section6_data::{
        monomial_weight, validate_claims, Section6DataError, Section6FinalWitness,
        Section6MatrixClaim, Section6PointWitness, Section6PublicCapacity,
    },
    section6_final_opening::{
        commit_section6_bva_i16_on_grid_zk, commit_section6_bva_i8_on_grid_zk,
        prove_section6_final_opening_profiled, verify_section6_final_opening_profiled,
        Section6DoryGrid, Section6FinalOpeningError, Section6FinalOpeningProof,
        Section6FinalOpeningProverProfile, Section6FinalOpeningVerifierProfile,
    },
    validity_final::{
        build_final_prover_plan, build_final_verifier_plan, commit_final_aux_on_grid_zk,
        prove_final_evaluation_deferred, verify_final_evaluation_deferred, FinalAuxColumns,
        FinalEvaluationError, FinalEvaluationProof,
    },
    validity_point::{
        build_point_prover_plan, build_point_verifier_plan, commit_claim_values_on_grid_zk,
        commit_point_aux_on_grid_zk, commit_point_keys_on_grid_zk, commit_point_matrix_on_grid_zk,
        commit_tbv_on_grid_zk, derive_point_challenges,
        prove_point_compilation_with_lookup_families_deferred,
        verify_point_compilation_with_lookup_families_deferred, ClaimValueStatement,
        PointAuxColumns, PointCompilationError, PointCompilationProof, PointKeyColumns,
        PointMatrixStatement, PointPublicTables, TbvStatement,
    },
    validity_shape::{
        commit_shape_masks_from_descriptor_for_capacity_on_grid_zk,
        prepare_shape_validity_prover_context, prepare_shape_validity_verifier_context,
        prove_shape_validity_deferred, shape_validity_aux_padded_cols,
        verify_shape_validity_deferred, CommittedShapeMasks, ShapeCommitStatement,
        ShapeDimsColumns, ShapeValidityError, ShapeValidityProof,
    },
};

const TERMINAL_OPENING_ROLE: &[u8] = b"validity-terminal-opening-v3";
const SHAPE_REGISTRATION_LOOKUP_DOMAIN: &[u8] = b"parcomm-validity-shape-registration-lookup-v1";
const SHAPE_REGISTRATION_TERMINAL_ROLE: &[u8] = b"validity-shape-registration-terminal-v1";

/// Zero-copy BVA source view extending a dense BVA with an implicit zero suffix
/// up to a fixed public power-of-two capacity `K_hat`.
struct CapacityBvaSource<'a, Integer: BvaInteger> {
    inner: &'a DenseMatrixBva<Integer>,
    layout: BvaLayout,
}

impl<'a, Integer: BvaInteger> CapacityBvaSource<'a, Integer> {
    fn new(
        inner: &'a DenseMatrixBva<Integer>,
        capacity: &Section6PublicCapacity,
    ) -> Result<Self, ValidityProtocolError> {
        let layout = inner
            .descriptor()
            .layout()
            .clone()
            .with_logical_len(capacity.logical_len)
            .map_err(|error| {
                ValidityProtocolError::Data(Section6DataError::Backend(error.to_string()))
            })?;
        Ok(Self { inner, layout })
    }
}

impl BvaI8Source for CapacityBvaSource<'_, i8> {
    type Error = Infallible;

    fn layout(&self) -> &BvaLayout {
        &self.layout
    }

    fn vector_geometry(&self, vector_index: usize) -> Option<BvaI8Geometry> {
        BvaI8Source::vector_geometry(self.inner, vector_index)
    }

    fn materialized_padding_entries(&self) -> usize {
        BvaI8Source::materialized_padding_entries(self.inner)
    }

    fn indexed_vectors(&self) -> Option<Vec<&[i8]>> {
        BvaI8Source::indexed_vectors(self.inner)
    }

    fn for_each_vector(&mut self, visit: &mut dyn FnMut(usize, &[i8])) -> Result<(), Self::Error> {
        if let Some(vectors) = BvaI8Source::indexed_vectors(self.inner) {
            for (index, vector) in vectors.into_iter().enumerate() {
                visit(index, vector);
            }
        }
        Ok(())
    }
}

impl DenseI8BvaSource for CapacityBvaSource<'_, i8> {
    fn dense_values(&self) -> &[i8] {
        self.inner.dense_values()
    }
}

impl BvaI16Source for CapacityBvaSource<'_, i16> {
    type Error = Infallible;

    fn layout(&self) -> &BvaLayout {
        &self.layout
    }

    fn vector_geometry(&self, vector_index: usize) -> Option<BvaI8Geometry> {
        BvaI16Source::vector_geometry(self.inner, vector_index)
    }

    fn materialized_padding_entries(&self) -> usize {
        BvaI16Source::materialized_padding_entries(self.inner)
    }

    fn indexed_vectors(&self) -> Option<Vec<&[i16]>> {
        BvaI16Source::indexed_vectors(self.inner)
    }

    fn for_each_vector(&mut self, visit: &mut dyn FnMut(usize, &[i16])) -> Result<(), Self::Error> {
        if let Some(vectors) = BvaI16Source::indexed_vectors(self.inner) {
            for (index, vector) in vectors.into_iter().enumerate() {
                visit(index, vector);
            }
        }
        Ok(())
    }
}

impl DenseI16BvaSource for CapacityBvaSource<'_, i16> {
    fn dense_values(&self) -> &[i16] {
        self.inner.dense_values()
    }
}

/// Public persistent commit-phase statement `(capacity, C_a, C_shape)`.
///
/// The verifier must pin the agreed capacity and commitments. Tight capacities
/// derived from a descriptor reveal the exact matrix and bucket counts.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ValidityCommitStatement {
    pub capacity: Section6PublicCapacity,
    pub shape: ShapeCommitStatement,
    pub bva_commitment: DoryCommitment,
}

impl ValidityCommitStatement {
    /// `C_a` plus persistent `C_shape = (C_S, C_D, C_D')`.
    pub fn physical_dory_commitment_count(&self) -> usize {
        4
    }
}

/// Public per-opening statement `(C_X, C_V)` binding evaluation points and
/// claimed values without exposing either in plaintext.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ValidityOpeningStatement {
    pub x: PointMatrixStatement,
    pub values: ClaimValueStatement,
}

/// Prover-side committed state retained across openings.
pub struct CommittedOpeningCollection {
    statement: ValidityCommitStatement,
    shapes: CommittedShapeMasks,
    bva: CommittedDoryBva,
}

impl CommittedOpeningCollection {
    pub fn statement(&self) -> &ValidityCommitStatement {
        &self.statement
    }

    pub fn shapes(&self) -> &CommittedShapeMasks {
        &self.shapes
    }

    pub fn bva(&self) -> &CommittedDoryBva {
        &self.bva
    }
}

/// Fixed-capacity committed state whose validity proof is included in opening.
pub struct CommittedValidityCollection {
    opening: CommittedOpeningCollection,
}

impl CommittedValidityCollection {
    pub fn statement(&self) -> &ValidityCommitStatement {
        self.opening.statement()
    }

    pub fn shapes(&self) -> &CommittedShapeMasks {
        self.opening.shapes()
    }

    pub fn bva(&self) -> &CommittedDoryBva {
        self.opening.bva()
    }

    pub fn opening(&self) -> &CommittedOpeningCollection {
        &self.opening
    }
}

/// Standalone commit-time zero-knowledge proof certifying persistent
/// `C_shape = (C_S, C_D, C_D')` under a fixed public capacity.
///
/// Verifying this proof once via [`verify_commit_registration`] produces a
/// [`RegisteredCommitStatement`] that can verify arbitrarily many amortized
/// openings from [`prove_opening`] via [`verify_registered_opening`] without
/// repeating shape validity per opening.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ShapeRegistrationProof {
    pub shape_validity: ShapeValidityProof,
    pub power_lookup: HiddenLogUpHeterogeneousReductionProof,
    pub terminal_opening: Section6FinalOpeningProof,
}

impl ShapeRegistrationProof {
    /// One terminal auxiliary Dory proof discharges all deferred shape and LogUp claims.
    pub fn physical_dory_proof_count(&self) -> usize {
        self.terminal_opening.physical_dory_proof_count()
    }

    /// All three shape-power and bucket-size lookups share one LogUp union.
    pub fn physical_logup_reduction_count(&self) -> usize {
        1
    }
}

/// Mutually exclusive prover timings for standalone commit-time shape registration.
#[derive(Clone, Copy, Debug)]
pub struct ShapeRegistrationProfile {
    pub terminal_open: Section6FinalOpeningProverProfile,
    pub validation_seconds: f64,
    pub shape_prepare_seconds: f64,
    pub shape_prove_seconds: f64,
    pub lookup_prove_seconds: f64,
    pub terminal_claim_collection_seconds: f64,
    pub terminal_open_seconds: f64,
    pub total_seconds: f64,
    pub terminal_claim_count: usize,
}

/// Mutually exclusive verifier timings for standalone commit-time shape registration.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShapeRegistrationVerifierProfile {
    pub terminal_open: Section6FinalOpeningVerifierProfile,
    pub statement_validation_seconds: f64,
    pub shape_prepare_seconds: f64,
    pub shape_verify_seconds: f64,
    pub lookup_verify_seconds: f64,
    pub terminal_claim_collection_seconds: f64,
    pub terminal_open_verify_seconds: f64,
    pub total_seconds: f64,
    pub terminal_claim_count: usize,
}

/// Persistent commit statement whose `C_shape = (C_S, C_D, C_D')` has been
/// certified by [`verify_commit_registration`].
///
/// The inner field stays private so callers cannot obtain a registered handle
/// without verifying a [`ShapeRegistrationProof`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegisteredCommitStatement {
    statement: ValidityCommitStatement,
}

impl RegisteredCommitStatement {
    pub fn statement(&self) -> &ValidityCommitStatement {
        &self.statement
    }

    pub fn capacity(&self) -> &Section6PublicCapacity {
        &self.statement.capacity
    }
}

/// Commit-phase timings for the persistent commitments.
#[derive(Clone, Copy, Debug)]
pub struct ValidityCommitProfile {
    pub shape_commit_seconds: f64,
    pub validity_prove_seconds: f64,
    pub bva_commit_seconds: f64,
}

/// Serializable opening proof with all values and shapes hidden; only the BVA
/// opening and the terminal batch contain physical Dory proofs.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ValidityOpeningProof {
    /// Deferred shape-validity reduction against persistent `(C_S, C_D, C_D')`.
    pub shape_validity: Option<ShapeValidityProof>,
    /// Per-opening evaluation-point commitment `C_X`.
    pub x: PointMatrixStatement,
    /// Per-opening claimed-value commitment `C_V`.
    pub values: ClaimValueStatement,
    /// Hiding Pedersen commitment to `c_norm = Eval(u, x) / scale(x)` opened
    /// against `C_V` in the terminal Dory batch; `C_c = scale(x) * C_{c_norm}`.
    pub normalized_claim_commitment: Bn254G1,
    pub tbv: TbvStatement,
    pub point: PointCompilationProof,
    pub packed_eo: HiddenPackedEoProof,
    pub final_eval: FinalEvaluationProof,
    pub bva_opening: HiddenBvaOpeningProof,
    pub terminal_opening: Section6FinalOpeningProof,
}

impl ValidityOpeningProof {
    /// Extract the per-opening commitment statement `(C_X, C_V)`.
    pub fn opening_statement(&self) -> ValidityOpeningStatement {
        ValidityOpeningStatement {
            x: self.x.clone(),
            values: self.values.clone(),
        }
    }

    /// One dense BVA opening plus one terminal auxiliary batch opening.
    pub fn physical_dory_proof_count(&self) -> usize {
        1 + self.auxiliary_terminal_dory_proof_count()
    }

    /// Every deferred auxiliary claim shares this one terminal opening.
    pub fn auxiliary_terminal_dory_proof_count(&self) -> usize {
        self.terminal_opening.physical_dory_proof_count()
    }

    /// Count the GT commitments serialized by all opening-time auxiliary matrices.
    pub fn auxiliary_dory_commitment_count(&self) -> usize {
        let lookup_commitments = self
            .point
            .lookup
            .domains
            .iter()
            .map(|domain| {
                [
                    &domain.auxiliary_commitments.query_keys,
                    &domain.auxiliary_commitments.table_keys,
                    &domain.auxiliary_commitments.multiplicities,
                    &domain.auxiliary_commitments.query_inverses,
                    &domain.auxiliary_commitments.table_inverses,
                ]
                .into_iter()
                .filter(|commitment| commitment.is_some())
                .count()
            })
            .sum::<usize>();
        6 + usize::from(self.shape_validity.is_some()) + lookup_commitments
    }

    /// Every source, point-power, shape-power, and bucket-size lookup shares this proof.
    pub fn physical_logup_reduction_count(&self) -> usize {
        1
    }
}

/// Prover profile for the integrated shape, Packed EO, and terminal stages.
#[derive(Clone, Debug)]
pub struct ValidityOpeningProfile {
    pub padding: PaddingWorkCounters,
    pub packed_eo: StreamingEoProfile,
    pub bva_open: HiddenBvaOpeningProverProfile,
    pub terminal_open: Section6FinalOpeningProverProfile,
    pub validation_seconds: f64,
    pub shape_prepare_seconds: f64,
    pub shape_prove_seconds: f64,
    pub batch_point_seconds: f64,
    pub x_commit_seconds: f64,
    pub point_witness_seconds: f64,
    pub tbv_commit_seconds: f64,
    pub point_aux_commit_seconds: f64,
    pub keys_commit_seconds: f64,
    pub point_prove_seconds: f64,
    pub packed_binding_seconds: f64,
    pub tbv_reconstruct_seconds: f64,
    pub packed_eo_seconds: f64,
    pub virtual_tbv_drop_seconds: f64,
    pub bva_open_seconds: f64,
    pub point_witness_drop_seconds: f64,
    pub final_witness_seconds: f64,
    pub final_aux_commit_seconds: f64,
    pub final_witness_drop_seconds: f64,
    pub final_prove_seconds: f64,
    pub terminal_claim_collection_seconds: f64,
    pub terminal_open_seconds: f64,
    pub result_assembly_seconds: f64,
    pub terminal_claim_count: usize,
}

/// Public verifier output after the terminal Dory proof accepts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidityOpeningVerification {
    /// Hiding Pedersen commitment `C_c = scale(x) * C_{c_norm}` to the
    /// aggregate batched claim `c = Eval(u, x)`.
    pub aggregated_claim_commitment: Bn254G1,
    pub terminal_claim_count: usize,
}

/// Mutually exclusive verifier timings for one Section 6 opening.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ValidityOpeningVerifierProfile {
    pub bva_open: HiddenBvaOpeningVerifierProfile,
    pub terminal_open: Section6FinalOpeningVerifierProfile,
    pub statement_validation_seconds: f64,
    pub shape_prepare_seconds: f64,
    pub shape_verify_seconds: f64,
    pub batch_point_seconds: f64,
    pub point_prepare_seconds: f64,
    pub point_verify_seconds: f64,
    pub packed_eo_verify_seconds: f64,
    pub bva_open_verify_seconds: f64,
    pub final_prepare_seconds: f64,
    pub final_verify_seconds: f64,
    pub terminal_claim_collection_seconds: f64,
    pub terminal_open_verify_seconds: f64,
    pub result_assembly_seconds: f64,
    pub total_seconds: f64,
}

#[derive(Debug)]
pub enum ValidityProtocolError {
    Data(Section6DataError),
    Shape(ShapeValidityError),
    Point(PointCompilationError),
    Final(FinalEvaluationError),
    LogUp(HiddenLogUpError),
    LogUpUnion(HiddenLogUpUnionError),
    PackedProver(HiddenPackedEoProverError<Infallible>),
    PackedVerifier(HiddenPackedEoError),
    Opening(Section6FinalOpeningError),
    ClaimShape,
    OpeningStatementMismatch,
    MissingShapeValidityProof,
    UnexpectedShapeValidityProof,
    Encoding(String),
    LengthOverflow,
}

impl Display for ValidityProtocolError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ValidityProtocolError {}

impl From<Section6DataError> for ValidityProtocolError {
    fn from(error: Section6DataError) -> Self {
        Self::Data(error)
    }
}

impl From<ShapeValidityError> for ValidityProtocolError {
    fn from(error: ShapeValidityError) -> Self {
        Self::Shape(error)
    }
}

impl From<PointCompilationError> for ValidityProtocolError {
    fn from(error: PointCompilationError) -> Self {
        Self::Point(error)
    }
}

impl From<FinalEvaluationError> for ValidityProtocolError {
    fn from(error: FinalEvaluationError) -> Self {
        Self::Final(error)
    }
}

impl From<HiddenLogUpError> for ValidityProtocolError {
    fn from(error: HiddenLogUpError) -> Self {
        Self::LogUp(error)
    }
}

impl From<HiddenLogUpUnionError> for ValidityProtocolError {
    fn from(error: HiddenLogUpUnionError) -> Self {
        Self::LogUpUnion(error)
    }
}

impl From<HiddenPackedEoProverError<Infallible>> for ValidityProtocolError {
    fn from(error: HiddenPackedEoProverError<Infallible>) -> Self {
        Self::PackedProver(error)
    }
}

impl From<HiddenPackedEoError> for ValidityProtocolError {
    fn from(error: HiddenPackedEoError) -> Self {
        Self::PackedVerifier(error)
    }
}

impl From<Section6FinalOpeningError> for ValidityProtocolError {
    fn from(error: Section6FinalOpeningError) -> Self {
        Self::Opening(error)
    }
}

/// Native short-integer storage supported by the Section 6 prover path.
pub trait Section6Integer: BvaInteger {
    fn commit_bva_on_grid(
        parameters: &DoryProverParameters,
        grid: &Section6DoryGrid,
        source: &DenseMatrixBva<Self>,
        capacity: &Section6PublicCapacity,
    ) -> Result<CommittedDoryBva, ValidityProtocolError>;

    #[allow(clippy::too_many_arguments)]
    fn prove_packed_hidden_claim<R: RngCore>(
        parameters: &DoryProverParameters,
        source: &DenseMatrixBva<Self>,
        capacity: &Section6PublicCapacity,
        tbv: &TensorBasisVector<Fr>,
        claimed: &HiddenScalarWitness,
        matrix_commitment: &DoryCommitment,
        outer_binding: &[u8],
        rng: &mut R,
    ) -> Result<
        (
            HiddenPackedEoProof,
            HiddenPackedEoProverState,
            PaddingWorkCounters,
            StreamingEoProfile,
        ),
        ValidityProtocolError,
    >;

    fn open_bva<R: RngCore>(
        parameters: &DoryProverParameters,
        source: &DenseMatrixBva<Self>,
        capacity: &Section6PublicCapacity,
        committed: &CommittedDoryBva,
        packed: &HiddenPackedEoProverState,
        rng: &mut R,
    ) -> Result<(HiddenBvaOpeningProof, HiddenBvaOpeningProverProfile), ValidityProtocolError>;
}

impl Section6Integer for i8 {
    fn commit_bva_on_grid(
        parameters: &DoryProverParameters,
        grid: &Section6DoryGrid,
        source: &DenseMatrixBva<Self>,
        capacity: &Section6PublicCapacity,
    ) -> Result<CommittedDoryBva, ValidityProtocolError> {
        let padded = CapacityBvaSource::new(source, capacity)?;
        Ok(commit_section6_bva_i8_on_grid_zk(
            parameters,
            grid,
            &padded,
            capacity.bit_width,
        )?)
    }

    fn prove_packed_hidden_claim<R: RngCore>(
        parameters: &DoryProverParameters,
        source: &DenseMatrixBva<Self>,
        capacity: &Section6PublicCapacity,
        tbv: &TensorBasisVector<Fr>,
        claimed: &HiddenScalarWitness,
        matrix_commitment: &DoryCommitment,
        outer_binding: &[u8],
        rng: &mut R,
    ) -> Result<
        (
            HiddenPackedEoProof,
            HiddenPackedEoProverState,
            PaddingWorkCounters,
            StreamingEoProfile,
        ),
        ValidityProtocolError,
    > {
        let mut padded = CapacityBvaSource::new(source, capacity)?;
        Ok(
            prove_hidden_packed_shortint_reduction_hidden_claim::<i8, _>(
                parameters,
                &mut padded,
                tbv,
                claimed,
                capacity.bit_width,
                matrix_commitment,
                outer_binding,
                rng,
            )?,
        )
    }

    fn open_bva<R: RngCore>(
        parameters: &DoryProverParameters,
        source: &DenseMatrixBva<Self>,
        capacity: &Section6PublicCapacity,
        committed: &CommittedDoryBva,
        packed: &HiddenPackedEoProverState,
        rng: &mut R,
    ) -> Result<(HiddenBvaOpeningProof, HiddenBvaOpeningProverProfile), ValidityProtocolError> {
        let padded = CapacityBvaSource::new(source, capacity)?;
        Ok(prove_hidden_bva_opening_profiled(
            parameters, &padded, committed, packed, rng,
        )?)
    }
}

impl Section6Integer for i16 {
    fn commit_bva_on_grid(
        parameters: &DoryProverParameters,
        grid: &Section6DoryGrid,
        source: &DenseMatrixBva<Self>,
        capacity: &Section6PublicCapacity,
    ) -> Result<CommittedDoryBva, ValidityProtocolError> {
        let padded = CapacityBvaSource::new(source, capacity)?;
        Ok(commit_section6_bva_i16_on_grid_zk(
            parameters,
            grid,
            &padded,
            capacity.bit_width,
        )?)
    }

    fn prove_packed_hidden_claim<R: RngCore>(
        parameters: &DoryProverParameters,
        source: &DenseMatrixBva<Self>,
        capacity: &Section6PublicCapacity,
        tbv: &TensorBasisVector<Fr>,
        claimed: &HiddenScalarWitness,
        matrix_commitment: &DoryCommitment,
        outer_binding: &[u8],
        rng: &mut R,
    ) -> Result<
        (
            HiddenPackedEoProof,
            HiddenPackedEoProverState,
            PaddingWorkCounters,
            StreamingEoProfile,
        ),
        ValidityProtocolError,
    > {
        let mut padded = CapacityBvaSource::new(source, capacity)?;
        Ok(
            prove_hidden_packed_shortint_reduction_hidden_claim::<i16, _>(
                parameters,
                &mut padded,
                tbv,
                claimed,
                capacity.bit_width,
                matrix_commitment,
                outer_binding,
                rng,
            )?,
        )
    }

    fn open_bva<R: RngCore>(
        parameters: &DoryProverParameters,
        source: &DenseMatrixBva<Self>,
        capacity: &Section6PublicCapacity,
        committed: &CommittedDoryBva,
        packed: &HiddenPackedEoProverState,
        rng: &mut R,
    ) -> Result<(HiddenBvaOpeningProof, HiddenBvaOpeningProverProfile), ValidityProtocolError> {
        let padded = CapacityBvaSource::new(source, capacity)?;
        Ok(prove_hidden_bva_i16_opening_profiled(
            parameters, &padded, committed, packed, rng,
        )?)
    }
}

/// Minimum Dory grid covering every auxiliary matrix, lookup domain, and
/// BlindFold row under `capacity`.
pub fn validity_auxiliary_dory_log(
    capacity: &Section6PublicCapacity,
) -> Result<usize, ValidityProtocolError> {
    capacity.validate()?;
    let rows = capacity.row_cover()?;
    let pair = capacity.pair_width();
    let ell = capacity.offset_width();
    let dims_cols = ShapeDimsColumns::PADDED_COLS;
    let mask_cols = (2 + capacity.eta_width() + pair)
        .checked_next_power_of_two()
        .ok_or(ValidityProtocolError::LengthOverflow)?;
    let derived_cols = (ell + pair + 1)
        .checked_next_power_of_two()
        .ok_or(ValidityProtocolError::LengthOverflow)?;
    let shape_aux_cols = shape_validity_aux_padded_cols(capacity);
    let x_cols = pair
        .checked_next_power_of_two()
        .ok_or(ValidityProtocolError::LengthOverflow)?;
    let tbv_cols = (1 + pair)
        .checked_next_power_of_two()
        .ok_or(ValidityProtocolError::LengthOverflow)?;
    let point_aux_cols = PointAuxColumns::new(pair, capacity.eta_width()).padded_cols();
    let key_cols = PointKeyColumns::padded_cols();
    let final_cols = FinalAuxColumns::new(ell, pair).padded_cols();

    let point_table_parts = (capacity.point_log() + 1).div_ceil(rows);
    let size_table_parts = (capacity.max_bucket_log() + 2).div_ceil(rows);
    let shape_table_len = 1_usize
        .checked_shl(capacity.point_log() as u32)
        .and_then(|length| length.checked_add(1))
        .ok_or(ValidityProtocolError::LengthOverflow)?;
    let full_shape_table_cover = shape_table_len
        .checked_next_power_of_two()
        .ok_or(ValidityProtocolError::LengthOverflow)?;
    let short_table_parts = 1_usize
        .checked_add(point_table_parts)
        .and_then(|parts| parts.checked_add(size_table_parts))
        .and_then(|parts| parts.checked_add(if full_shape_table_cover == rows { 2 } else { 0 }))
        .ok_or(ValidityProtocolError::LengthOverflow)?;
    // Five query families (source, point_power, shape_theta, shape_vartheta, bucket_size)
    // live on the `rows` domain.
    let short_lookup_cols = short_table_parts
        .max(5)
        .checked_next_power_of_two()
        .ok_or(ValidityProtocolError::LengthOverflow)?;
    let widest_cols = dims_cols
        .max(mask_cols)
        .max(derived_cols)
        .max(shape_aux_cols)
        .max(x_cols)
        .max(tbv_cols)
        .max(point_aux_cols)
        .max(key_cols)
        .max(final_cols)
        .max(short_lookup_cols);
    let row_domain_len = rows
        .checked_mul(widest_cols)
        .ok_or(ValidityProtocolError::LengthOverflow)?;
    let shape_table_domain_len = if full_shape_table_cover == rows {
        0
    } else {
        full_shape_table_cover
            .checked_mul(2)
            .ok_or(ValidityProtocolError::LengthOverflow)?
    };
    let auxiliary_len = row_domain_len.max(shape_table_domain_len);
    let auxiliary_log = auxiliary_len.ilog2() as usize;

    // Max relation degree is 5 (coverage sumcheck), requiring 6 Pedersen
    // generators; grid log >= 6 yields 2^3 = 8 generators.
    let blindfold_grid_log = 6;
    Ok(auxiliary_log.max(blindfold_grid_log).max(2))
}

/// Minimum setup size covering the independent BVA and auxiliary grids.
pub fn validity_required_dory_log(
    capacity: &Section6PublicCapacity,
) -> Result<usize, ValidityProtocolError> {
    let auxiliary_log = validity_auxiliary_dory_log(capacity)?;
    let source_log = validity_bva_dory_log(capacity)?;
    Ok(source_log.max(auxiliary_log).max(2))
}

fn validity_bva_dory_log(
    capacity: &Section6PublicCapacity,
) -> Result<usize, ValidityProtocolError> {
    capacity.validate()?;
    Ok((capacity.logical_len.ilog2() as usize).max(2))
}

/// Commit a collection under an explicit fixed public capacity `(C_a, C_S, C_D, C_D')`.
pub fn commit_validity_collection_with_capacity<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    source: &DenseMatrixBva<Integer>,
    capacity: Section6PublicCapacity,
    rng: &mut impl RngCore,
) -> Result<CommittedValidityCollection, ValidityProtocolError> {
    Ok(commit_validity_collection_with_capacity_profiled(parameters, source, capacity, rng)?.0)
}

/// Commit under an explicit fixed public capacity and report stage timings.
pub fn commit_validity_collection_with_capacity_profiled<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    source: &DenseMatrixBva<Integer>,
    capacity: Section6PublicCapacity,
    _rng: &mut impl RngCore,
) -> Result<(CommittedValidityCollection, ValidityCommitProfile), ValidityProtocolError> {
    let (opening, profile) =
        commit_opening_collection_with_capacity_profiled(parameters, source, capacity)?;
    Ok((CommittedValidityCollection { opening }, profile))
}

/// Convenience tight-capacity commit (deriving public capacity from `source`).
/// This discloses shape counts. Use [`commit_validity_collection_with_capacity`]
/// with independently selected bounds for shape privacy.
pub fn commit_validity_collection<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    source: &DenseMatrixBva<Integer>,
    bit_width: usize,
    rng: &mut impl RngCore,
) -> Result<CommittedValidityCollection, ValidityProtocolError> {
    let capacity = Section6PublicCapacity::from_descriptor(source.descriptor(), bit_width)?;
    commit_validity_collection_with_capacity(parameters, source, capacity, rng)
}

/// Convenience tight-capacity profiled commit.
/// This discloses shape counts. Use [`commit_validity_collection_with_capacity_profiled`]
/// with independently selected bounds for shape privacy.
pub fn commit_validity_collection_profiled<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    source: &DenseMatrixBva<Integer>,
    bit_width: usize,
    rng: &mut impl RngCore,
) -> Result<(CommittedValidityCollection, ValidityCommitProfile), ValidityProtocolError> {
    let capacity = Section6PublicCapacity::from_descriptor(source.descriptor(), bit_width)?;
    commit_validity_collection_with_capacity_profiled(parameters, source, capacity, rng)
}

/// Commit the persistent state `(C_a, C_S, C_D, C_D')` under an explicit capacity.
pub fn commit_opening_collection_with_capacity<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    source: &DenseMatrixBva<Integer>,
    capacity: Section6PublicCapacity,
) -> Result<CommittedOpeningCollection, ValidityProtocolError> {
    Ok(commit_opening_collection_with_capacity_profiled(parameters, source, capacity)?.0)
}

/// Commit the persistent state under an explicit capacity and retain timings.
pub fn commit_opening_collection_with_capacity_profiled<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    source: &DenseMatrixBva<Integer>,
    capacity: Section6PublicCapacity,
) -> Result<(CommittedOpeningCollection, ValidityCommitProfile), ValidityProtocolError> {
    capacity.validate()?;
    let auxiliary_grid = Section6DoryGrid::new(validity_auxiliary_dory_log(&capacity)?)?;
    let bva_grid = Section6DoryGrid::new(validity_bva_dory_log(&capacity)?)?;

    let shape_started = Instant::now();
    let shapes = commit_shape_masks_from_descriptor_for_capacity_on_grid_zk(
        parameters,
        &auxiliary_grid,
        source.descriptor(),
        capacity.clone(),
    )?;
    let shape_commit_seconds = shape_started.elapsed().as_secs_f64();

    let bva_started = Instant::now();
    let bva = Integer::commit_bva_on_grid(parameters, &bva_grid, source, &capacity)?;
    let bva_commit_seconds = bva_started.elapsed().as_secs_f64();

    let statement = ValidityCommitStatement {
        capacity,
        shape: shapes.statement().clone(),
        bva_commitment: bva.commitment.clone(),
    };
    Ok((
        CommittedOpeningCollection {
            statement,
            shapes,
            bva,
        },
        ValidityCommitProfile {
            shape_commit_seconds,
            validity_prove_seconds: 0.0,
            bva_commit_seconds,
        },
    ))
}

/// Convenience tight-capacity opening commit.
/// This discloses shape counts. Use [`commit_opening_collection_with_capacity`]
/// with independently selected bounds for shape privacy.
pub fn commit_opening_collection<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    source: &DenseMatrixBva<Integer>,
    bit_width: usize,
) -> Result<CommittedOpeningCollection, ValidityProtocolError> {
    let capacity = Section6PublicCapacity::from_descriptor(source.descriptor(), bit_width)?;
    commit_opening_collection_with_capacity(parameters, source, capacity)
}

/// Convenience tight-capacity profiled opening commit.
/// This discloses shape counts. Use [`commit_opening_collection_with_capacity_profiled`]
/// with independently selected bounds for shape privacy.
pub fn commit_opening_collection_profiled<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    source: &DenseMatrixBva<Integer>,
    bit_width: usize,
) -> Result<(CommittedOpeningCollection, ValidityCommitProfile), ValidityProtocolError> {
    let capacity = Section6PublicCapacity::from_descriptor(source.descriptor(), bit_width)?;
    commit_opening_collection_with_capacity_profiled(parameters, source, capacity)
}

/// Prove standalone commit-time shape validity for persistent `C_shape = (C_S, C_D, C_D')`.
/// Use a fresh, secretly seeded cryptographic RNG, independent of the input and transcript.
pub fn prove_shape_registration(
    parameters: &DoryProverParameters,
    committed: &CommittedOpeningCollection,
    rng: &mut (impl RngCore + CryptoRng),
) -> Result<ShapeRegistrationProof, ValidityProtocolError> {
    Ok(prove_shape_registration_profiled(parameters, committed, rng)?.0)
}

/// Prove standalone commit-time shape validity and retain mutually exclusive stage timings.
/// Use a fresh, secretly seeded cryptographic RNG, independent of the input and transcript.
pub fn prove_shape_registration_profiled(
    parameters: &DoryProverParameters,
    committed: &CommittedOpeningCollection,
    rng: &mut (impl RngCore + CryptoRng),
) -> Result<(ShapeRegistrationProof, ShapeRegistrationProfile), ValidityProtocolError> {
    let total_started = Instant::now();
    let validation_started = Instant::now();
    let capacity = &committed.statement.capacity;
    capacity.validate()?;
    committed
        .shapes
        .layout()
        .validate_against_capacity(capacity)?;
    validate_committed_state(committed)?;
    let grid = Section6DoryGrid::new(validity_auxiliary_dory_log(capacity)?)?;
    let validation_seconds = validation_started.elapsed().as_secs_f64();

    let shape_prepare_started = Instant::now();
    let shape_context =
        prepare_shape_validity_prover_context(parameters, &grid, &committed.shapes)?;
    let shape_prepare_seconds = shape_prepare_started.elapsed().as_secs_f64();

    let shape_prove_started = Instant::now();
    let (shape_validity, shape_openings) =
        prove_shape_validity_deferred(parameters, &committed.shapes, &shape_context, rng)?;
    let shape_prove_seconds = shape_prove_started.elapsed().as_secs_f64();

    let lookup_prove_started = Instant::now();
    let reg_binding =
        shape_registration_binding(capacity, committed.shapes.statement(), &shape_validity)?;
    let lookup_label = shape_registration_lookup_label(&reg_binding);
    let families = shape_context.power_lookup_families(&committed.shapes)?;
    let (power_lookup, lookup_state) = prove_hidden_logup_union_family_data_deferred_on_grid(
        &lookup_label,
        parameters,
        &grid,
        &families,
        rng,
    )?;
    let lookup_prove_seconds = lookup_prove_started.elapsed().as_secs_f64();

    let terminal_claim_collection_started = Instant::now();
    let mut terminal_claims = Section6ProverClaimCollection::new();
    terminal_claims.push_relation(&shape_openings.identity, &grid)?;
    terminal_claims.push_relation(&shape_openings.shift, &grid)?;
    terminal_claims.push_relation(&shape_openings.coverage, &grid)?;
    let lookup_openings = lookup_state.relation_openings()?;
    for opening in &lookup_openings {
        terminal_claims.push_relation(opening, &grid)?;
    }
    let final_claims = terminal_claims.claims();
    let terminal_claim_count = final_claims.len();
    let terminal_binding = shape_registration_terminal_binding(&reg_binding, &power_lookup)?;
    let terminal_claim_collection_seconds =
        terminal_claim_collection_started.elapsed().as_secs_f64();

    let terminal_open_started = Instant::now();
    let (terminal_opening, terminal_open_profile) = prove_section6_final_opening_profiled(
        SHAPE_REGISTRATION_TERMINAL_ROLE,
        &terminal_binding,
        parameters,
        &grid,
        &final_claims,
        rng,
    )?;
    let terminal_open_seconds = terminal_open_started.elapsed().as_secs_f64();

    let total_seconds = total_started.elapsed().as_secs_f64();
    Ok((
        ShapeRegistrationProof {
            shape_validity,
            power_lookup,
            terminal_opening,
        },
        ShapeRegistrationProfile {
            terminal_open: terminal_open_profile,
            validation_seconds,
            shape_prepare_seconds,
            shape_prove_seconds,
            lookup_prove_seconds,
            terminal_claim_collection_seconds,
            terminal_open_seconds,
            total_seconds,
            terminal_claim_count,
        },
    ))
}

/// Verify a standalone commit-time shape-registration proof against `(capacity, C_shape)`.
pub fn verify_shape_registration(
    parameters: &DoryVerifierParameters,
    capacity: &Section6PublicCapacity,
    shape: &ShapeCommitStatement,
    proof: &ShapeRegistrationProof,
) -> Result<(), ValidityProtocolError> {
    verify_shape_registration_profiled(parameters, capacity, shape, proof)?;
    Ok(())
}

/// Verify a standalone commit-time shape-registration proof and retain stage timings.
pub fn verify_shape_registration_profiled(
    parameters: &DoryVerifierParameters,
    capacity: &Section6PublicCapacity,
    shape: &ShapeCommitStatement,
    proof: &ShapeRegistrationProof,
) -> Result<ShapeRegistrationVerifierProfile, ValidityProtocolError> {
    let total_started = Instant::now();
    let statement_validation_started = Instant::now();
    capacity.validate()?;
    shape.validate(capacity)?;
    let grid = Section6DoryGrid::new(validity_auxiliary_dory_log(capacity)?)?;
    let statement_validation_seconds = statement_validation_started.elapsed().as_secs_f64();

    let shape_prepare_started = Instant::now();
    let shape_context =
        prepare_shape_validity_verifier_context(capacity, shape, &proof.shape_validity)?;
    let shape_prepare_seconds = shape_prepare_started.elapsed().as_secs_f64();

    let shape_verify_started = Instant::now();
    let shape_openings = verify_shape_validity_deferred(
        parameters,
        capacity,
        shape,
        &proof.shape_validity,
        &shape_context,
    )?;
    let shape_verify_seconds = shape_verify_started.elapsed().as_secs_f64();

    let lookup_verify_started = Instant::now();
    let reg_binding = shape_registration_binding(capacity, shape, &proof.shape_validity)?;
    let lookup_label = shape_registration_lookup_label(&reg_binding);
    let families = shape_context.power_lookup_families(capacity, shape, &proof.shape_validity)?;
    let lookup_state = verify_hidden_logup_union_family_data_deferred_on_grid(
        &lookup_label,
        parameters,
        &grid,
        &families,
        &proof.power_lookup,
    )?;
    let lookup_verify_seconds = lookup_verify_started.elapsed().as_secs_f64();

    let terminal_claim_collection_started = Instant::now();
    let mut terminal_claims = Section6VerifierClaimCollection::new();
    terminal_claims.push_relation(&shape_openings.identity, &grid)?;
    terminal_claims.push_relation(&shape_openings.shift, &grid)?;
    terminal_claims.push_relation(&shape_openings.coverage, &grid)?;
    let lookup_openings = lookup_state.relation_openings()?;
    for opening in &lookup_openings {
        terminal_claims.push_relation(opening, &grid)?;
    }
    let final_claims = terminal_claims.claims();
    let terminal_claim_count = final_claims.len();
    let terminal_binding = shape_registration_terminal_binding(&reg_binding, &proof.power_lookup)?;
    let terminal_claim_collection_seconds =
        terminal_claim_collection_started.elapsed().as_secs_f64();

    let terminal_open_verify_started = Instant::now();
    let terminal_open_profile = verify_section6_final_opening_profiled(
        SHAPE_REGISTRATION_TERMINAL_ROLE,
        &terminal_binding,
        parameters,
        &grid,
        &final_claims,
        &proof.terminal_opening,
    )?;
    let terminal_open_verify_seconds = terminal_open_verify_started.elapsed().as_secs_f64();

    let total_seconds = total_started.elapsed().as_secs_f64();
    Ok(ShapeRegistrationVerifierProfile {
        terminal_open: terminal_open_profile,
        statement_validation_seconds,
        shape_prepare_seconds,
        shape_verify_seconds,
        lookup_verify_seconds,
        terminal_claim_collection_seconds,
        terminal_open_verify_seconds,
        total_seconds,
        terminal_claim_count,
    })
}

/// Verify commit-time shape registration and return a certified commit handle
/// reusable across arbitrarily many [`verify_registered_opening`] calls.
pub fn verify_commit_registration(
    parameters: &DoryVerifierParameters,
    statement: &ValidityCommitStatement,
    proof: &ShapeRegistrationProof,
) -> Result<RegisteredCommitStatement, ValidityProtocolError> {
    Ok(verify_commit_registration_profiled(parameters, statement, proof)?.0)
}

/// Verify commit-time shape registration and retain verifier timings.
pub fn verify_commit_registration_profiled(
    parameters: &DoryVerifierParameters,
    statement: &ValidityCommitStatement,
    proof: &ShapeRegistrationProof,
) -> Result<(RegisteredCommitStatement, ShapeRegistrationVerifierProfile), ValidityProtocolError> {
    let profile = verify_shape_registration_profiled(
        parameters,
        &statement.capacity,
        &statement.shape,
        proof,
    )?;
    Ok((
        RegisteredCommitStatement {
            statement: statement.clone(),
        },
        profile,
    ))
}

/// Execute the complete closed fixed-capacity hidden-value prover flow.
/// Use a fresh, secretly seeded cryptographic RNG, independent of the input and transcript.
pub fn prove_validity_opening<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    committed: &CommittedValidityCollection,
    source: &mut DenseMatrixBva<Integer>,
    claims: &[Section6MatrixClaim<Fr>],
    rng: &mut (impl RngCore + CryptoRng),
) -> Result<(ValidityOpeningProof, ValidityOpeningProfile), ValidityProtocolError> {
    prove_opening_with_shape_validity(parameters, committed.opening(), source, claims, rng)
}

/// Execute the integrated shape-validity and hidden-value opening prover flow.
/// Use a fresh, secretly seeded cryptographic RNG, independent of the input and transcript.
pub fn prove_opening_with_shape_validity<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    committed: &CommittedOpeningCollection,
    source: &mut DenseMatrixBva<Integer>,
    claims: &[Section6MatrixClaim<Fr>],
    rng: &mut (impl RngCore + CryptoRng),
) -> Result<(ValidityOpeningProof, ValidityOpeningProfile), ValidityProtocolError> {
    prove_opening_internal(parameters, committed, source, claims, true, rng)
}

/// Execute the opening flow without generating the shape-validity reduction.
/// Use a fresh, secretly seeded cryptographic RNG, independent of the input and transcript.
pub fn prove_opening<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    committed: &CommittedOpeningCollection,
    source: &mut DenseMatrixBva<Integer>,
    claims: &[Section6MatrixClaim<Fr>],
    rng: &mut (impl RngCore + CryptoRng),
) -> Result<(ValidityOpeningProof, ValidityOpeningProfile), ValidityProtocolError> {
    prove_opening_internal(parameters, committed, source, claims, false, rng)
}

fn prove_opening_internal<Integer: Section6Integer>(
    parameters: &DoryProverParameters,
    committed: &CommittedOpeningCollection,
    source: &mut DenseMatrixBva<Integer>,
    claims: &[Section6MatrixClaim<Fr>],
    include_shape_validity: bool,
    rng: &mut impl RngCore,
) -> Result<(ValidityOpeningProof, ValidityOpeningProfile), ValidityProtocolError> {
    let validation_started = Instant::now();
    let capacity = committed.statement.capacity.clone();
    let layout = committed.shapes.layout().clone();
    layout.validate_against_capacity(&capacity)?;
    layout.validate_descriptor(source.descriptor())?;
    validate_claims(&layout, claims)?;
    validate_committed_state(committed)?;
    let grid = Section6DoryGrid::new(validity_auxiliary_dory_log(&capacity)?)?;
    let cover = capacity.row_cover()?;
    let validation_seconds = validation_started.elapsed().as_secs_f64();

    let shape_prepare_started = Instant::now();
    let shape_context = if include_shape_validity {
        Some(prepare_shape_validity_prover_context(
            parameters,
            &grid,
            &committed.shapes,
        )?)
    } else {
        None
    };
    let shape_prepare_seconds = shape_prepare_started.elapsed().as_secs_f64();
    let shape_prove_started = Instant::now();
    let shape_reduction = match shape_context.as_ref() {
        Some(context) => Some(prove_shape_validity_deferred(
            parameters,
            &committed.shapes,
            context,
            rng,
        )?),
        None => None,
    };
    let shape_prove_seconds = shape_prove_started.elapsed().as_secs_f64();

    // Commit evaluation points `C_X` and claimed values `C_V` BEFORE deriving
    // the batching point `x`.
    let x_commit_started = Instant::now();
    let x = commit_point_matrix_on_grid_zk(parameters, &grid, &capacity, &layout, claims)?;
    let values = commit_claim_values_on_grid_zk(parameters, &grid, &capacity, &layout, claims)?;
    let x_commit_seconds = x_commit_started.elapsed().as_secs_f64();

    let batch_point_started = Instant::now();
    let (batch_point, batch_binding) =
        derive_batch_point(&committed.statement, x.statement(), values.statement())?;
    let claimed_values = claims.iter().map(|claim| claim.value).collect::<Vec<_>>();
    let aggregated_claim = aggregate_claim_values(&claimed_values, &batch_point);
    // Normalize `Eval(u, x)` on the `cover`-length vector `C_V` to standard MLE.
    let x_padded = padded_batch_point(&batch_point, cover)?;
    let normalized_claim_mle = normalize_monomial_mle_claim(&x_padded, aggregated_claim)
        .map_err(|_| ValidityProtocolError::ClaimShape)?;
    let normalized_claim_witness =
        HiddenScalarWitness::commit(parameters, normalized_claim_mle.value, rng);
    let scale_jolt = JoltFr::from(normalized_claim_mle.scale);
    let aggregated_claim_witness = HiddenScalarWitness {
        value: aggregated_claim,
        commitment: normalized_claim_witness.commitment.scalar_mul(&scale_jolt),
        blind: normalized_claim_witness.blind * scale_jolt,
    };
    let batch_point_seconds = batch_point_started.elapsed().as_secs_f64();

    let point_witness_started = Instant::now();
    let point_witness = Section6PointWitness::compile_for_capacity(
        &capacity,
        &layout,
        source.descriptor(),
        committed.shapes.metadata(),
        claims,
        &batch_point,
    )?;
    let point_witness_seconds = point_witness_started.elapsed().as_secs_f64();
    debug_assert_eq!(point_witness.aggregated_claim, aggregated_claim);

    let tbv_commit_started = Instant::now();
    let tbv = commit_tbv_on_grid_zk(parameters, &grid, &capacity, &point_witness)?;
    let tbv_commit_seconds = tbv_commit_started.elapsed().as_secs_f64();
    let point_aux_commit_started = Instant::now();
    let aux = commit_point_aux_on_grid_zk(parameters, &grid, &capacity, &point_witness)?;
    let point_aux_commit_seconds = point_aux_commit_started.elapsed().as_secs_f64();
    let keys_commit_started = Instant::now();
    let keys = commit_point_keys_on_grid_zk(
        parameters,
        &grid,
        &batch_binding,
        &committed.shapes,
        &x,
        &values,
        &tbv,
        &aux,
        &batch_point,
    )?;
    let keys_commit_seconds = keys_commit_started.elapsed().as_secs_f64();

    let point_prove_started = Instant::now();
    let (challenges, _) = derive_point_challenges(
        &batch_binding,
        &capacity,
        committed.shapes.statement(),
        x.statement(),
        values.statement(),
        tbv.statement(),
        aux.statement(),
        &batch_point,
    )?;
    let point_publics = PointPublicTables::derive(&capacity, &challenges, true)?;
    let point_plan = build_point_prover_plan(
        &committed.shapes,
        &x,
        &values,
        &tbv,
        &aux,
        &keys,
        &point_publics,
        &challenges,
        &batch_point,
    )?;
    let shape_lookup_families = match shape_context.as_ref() {
        Some(context) => context.power_lookup_families(&committed.shapes)?,
        None => Vec::new(),
    };
    let (point_proof, point_openings) = prove_point_compilation_with_lookup_families_deferred(
        &batch_binding,
        parameters,
        &grid,
        &committed.shapes,
        &x,
        &values,
        &tbv,
        &aux,
        &keys,
        &point_publics,
        &batch_point,
        shape_lookup_families,
        rng,
    )?;
    let point_prove_seconds = point_prove_started.elapsed().as_secs_f64();

    // Hidden-claim Packed EO-LiteBullet against `C_c = scale * C_{c_norm}` over `K_hat`.
    let packed_binding_started = Instant::now();
    let shape_validity = shape_reduction.as_ref().map(|(proof, _)| proof);
    let packed_binding = packed_stage_binding(
        &batch_binding,
        &normalized_claim_witness.commitment,
        tbv.statement(),
        &point_proof,
        shape_validity,
    )?;
    let packed_binding_seconds = packed_binding_started.elapsed().as_secs_f64();
    let tbv_reconstruct_started = Instant::now();
    let virtual_tbv = point_witness.reconstruct_tbv_for_capacity(&layout, &capacity)?;
    let tbv_reconstruct_seconds = tbv_reconstruct_started.elapsed().as_secs_f64();
    let packed_eo_started = Instant::now();
    let (packed_eo, packed_state, padding, packed_profile) = Integer::prove_packed_hidden_claim(
        parameters,
        source,
        &capacity,
        &virtual_tbv,
        &aggregated_claim_witness,
        &committed.statement.bva_commitment,
        &packed_binding,
        rng,
    )?;
    let packed_eo_seconds = packed_eo_started.elapsed().as_secs_f64();
    let virtual_tbv_drop_started = Instant::now();
    drop(virtual_tbv);
    let virtual_tbv_drop_seconds = virtual_tbv_drop_started.elapsed().as_secs_f64();
    let bva_open_started = Instant::now();
    let (bva_opening, bva_open_profile) = Integer::open_bva(
        parameters,
        source,
        &capacity,
        &committed.bva,
        &packed_state,
        rng,
    )?;
    let bva_open_seconds = bva_open_started.elapsed().as_secs_f64();

    // TBV evaluation identities purely against persistent committed `(C_D, C_D')`.
    let final_witness_started = Instant::now();
    let final_witness = Section6FinalWitness::compile_for_capacity(
        &capacity,
        &layout,
        &point_witness,
        &packed_state.challenges,
    )?;
    let final_witness_seconds = final_witness_started.elapsed().as_secs_f64();
    let point_witness_drop_started = Instant::now();
    drop(point_witness);
    let point_witness_drop_seconds = point_witness_drop_started.elapsed().as_secs_f64();
    let final_aux_commit_started = Instant::now();
    let final_aux = commit_final_aux_on_grid_zk(parameters, &grid, &capacity, &final_witness)?;
    let final_aux_commit_seconds = final_aux_commit_started.elapsed().as_secs_f64();
    let final_witness_drop_started = Instant::now();
    drop(final_witness);
    let final_witness_drop_seconds = final_witness_drop_started.elapsed().as_secs_f64();
    let final_prove_started = Instant::now();
    let final_plan = build_final_prover_plan(
        &capacity,
        &committed.shapes,
        &tbv,
        &final_aux,
        &packed_state.challenges,
        &packed_state.transcript_state,
    )?;
    let (final_eval, final_openings) = prove_final_evaluation_deferred(
        &batch_binding,
        parameters,
        &capacity,
        &tbv,
        &final_aux,
        Some(&point_plan),
        &final_plan,
        &packed_state,
        rng,
    )?;
    let final_prove_seconds = final_prove_started.elapsed().as_secs_f64();

    // Collect every deferred auxiliary claim (including `C_V` opening to `C_{c_norm}`
    // and `v` opening to `C_{bar b}/cover`) into one terminal Dory opening.
    let terminal_claim_collection_started = Instant::now();
    let mut terminal_claims = Section6ProverClaimCollection::new();
    if let Some((_, openings)) = shape_reduction.as_ref() {
        terminal_claims.push_relation(&openings.identity, &grid)?;
        terminal_claims.push_relation(&openings.shift, &grid)?;
        terminal_claims.push_relation(&openings.coverage, &grid)?;
    }
    terminal_claims.push_field(
        values.values(),
        values.committed(),
        &normalized_claim_mle.point_msb,
        normalized_claim_witness.clone(),
        &grid,
    )?;
    let lookup_openings = point_openings
        .lookup
        .relation_openings()
        .map_err(PointCompilationError::LogUp)?;
    for opening in &lookup_openings {
        terminal_claims.push_relation(opening, &grid)?;
    }
    terminal_claims.push_relation(&final_openings.joint_identity, &grid)?;
    let v_claim = final_openings.resolve_v_terminal_claim(&final_aux, &grid)?;
    let terminal_binding = terminal_stage_binding(
        &packed_binding,
        shape_validity,
        &packed_eo,
        &final_eval,
        &bva_opening,
    )?;
    let mut final_claims = terminal_claims.claims();
    final_claims.push(v_claim.as_claim(&final_openings.average));
    let terminal_claim_count = final_claims.len();
    let terminal_claim_collection_seconds =
        terminal_claim_collection_started.elapsed().as_secs_f64();
    let terminal_open_started = Instant::now();
    let (terminal_opening, terminal_open_profile) = prove_section6_final_opening_profiled(
        TERMINAL_OPENING_ROLE,
        &terminal_binding,
        parameters,
        &grid,
        &final_claims,
        rng,
    )?;
    let terminal_open_seconds = terminal_open_started.elapsed().as_secs_f64();

    let result_assembly_started = Instant::now();
    let shape_validity = shape_reduction.map(|(proof, _)| proof);
    let proof = ValidityOpeningProof {
        shape_validity,
        x: x.statement().clone(),
        values: values.statement().clone(),
        normalized_claim_commitment: normalized_claim_witness.commitment,
        tbv: tbv.statement().clone(),
        point: point_proof,
        packed_eo,
        final_eval,
        bva_opening,
        terminal_opening,
    };
    let result_assembly_seconds = result_assembly_started.elapsed().as_secs_f64();
    Ok((
        proof,
        ValidityOpeningProfile {
            padding,
            packed_eo: packed_profile,
            bva_open: bva_open_profile,
            terminal_open: terminal_open_profile,
            validation_seconds,
            shape_prepare_seconds,
            shape_prove_seconds,
            batch_point_seconds,
            x_commit_seconds,
            point_witness_seconds,
            tbv_commit_seconds,
            point_aux_commit_seconds,
            keys_commit_seconds,
            point_prove_seconds,
            packed_binding_seconds,
            tbv_reconstruct_seconds,
            packed_eo_seconds,
            virtual_tbv_drop_seconds,
            bva_open_seconds,
            point_witness_drop_seconds,
            final_witness_seconds,
            final_aux_commit_seconds,
            final_witness_drop_seconds,
            final_prove_seconds,
            terminal_claim_collection_seconds,
            terminal_open_seconds,
            result_assembly_seconds,
            terminal_claim_count,
        },
    ))
}

/// Verify a closed fixed-capacity hidden-value opening against
/// `(commit_statement, opening_statement)` including shape validity.
pub fn verify_validity_opening(
    parameters: &DoryVerifierParameters,
    statement: &ValidityCommitStatement,
    opening_statement: &ValidityOpeningStatement,
    proof: &ValidityOpeningProof,
) -> Result<ValidityOpeningVerification, ValidityProtocolError> {
    Ok(verify_opening_internal(parameters, statement, opening_statement, proof, true)?.0)
}

/// Verify an amortized opening against a commit statement already certified by
/// [`verify_commit_registration`], without requiring a repeated per-opening
/// shape-validity reduction.
pub fn verify_registered_opening(
    parameters: &DoryVerifierParameters,
    registered: &RegisteredCommitStatement,
    opening_statement: &ValidityOpeningStatement,
    proof: &ValidityOpeningProof,
) -> Result<ValidityOpeningVerification, ValidityProtocolError> {
    Ok(verify_opening_internal(
        parameters,
        registered.statement(),
        opening_statement,
        proof,
        false,
    )?
    .0)
}

/// Verify an amortized opening against a [`RegisteredCommitStatement`] and
/// retain mutually exclusive timings.
pub fn verify_registered_opening_profiled(
    parameters: &DoryVerifierParameters,
    registered: &RegisteredCommitStatement,
    opening_statement: &ValidityOpeningStatement,
    proof: &ValidityOpeningProof,
) -> Result<(ValidityOpeningVerification, ValidityOpeningVerifierProfile), ValidityProtocolError> {
    verify_opening_internal(
        parameters,
        registered.statement(),
        opening_statement,
        proof,
        false,
    )
}

/// Verify an opening that intentionally omits shape validity (requires external
/// prior certification of `statement.shape`; prefer [`verify_registered_opening`]).
pub fn verify_opening(
    parameters: &DoryVerifierParameters,
    statement: &ValidityCommitStatement,
    opening_statement: &ValidityOpeningStatement,
    proof: &ValidityOpeningProof,
) -> Result<ValidityOpeningVerification, ValidityProtocolError> {
    Ok(verify_opening_internal(parameters, statement, opening_statement, proof, false)?.0)
}

/// Verify a closed fixed-capacity opening and retain mutually exclusive timings.
pub fn verify_validity_opening_profiled(
    parameters: &DoryVerifierParameters,
    statement: &ValidityCommitStatement,
    opening_statement: &ValidityOpeningStatement,
    proof: &ValidityOpeningProof,
) -> Result<(ValidityOpeningVerification, ValidityOpeningVerifierProfile), ValidityProtocolError> {
    verify_opening_internal(parameters, statement, opening_statement, proof, true)
}

/// Verify a non-validating opening and retain mutually exclusive timings.
pub fn verify_opening_profiled(
    parameters: &DoryVerifierParameters,
    statement: &ValidityCommitStatement,
    opening_statement: &ValidityOpeningStatement,
    proof: &ValidityOpeningProof,
) -> Result<(ValidityOpeningVerification, ValidityOpeningVerifierProfile), ValidityProtocolError> {
    verify_opening_internal(parameters, statement, opening_statement, proof, false)
}

fn verify_opening_internal(
    parameters: &DoryVerifierParameters,
    statement: &ValidityCommitStatement,
    opening_statement: &ValidityOpeningStatement,
    proof: &ValidityOpeningProof,
    require_shape_validity: bool,
) -> Result<(ValidityOpeningVerification, ValidityOpeningVerifierProfile), ValidityProtocolError> {
    let total_started = Instant::now();
    let statement_validation_started = Instant::now();
    let capacity = &statement.capacity;
    capacity.validate()?;
    statement.shape.validate(capacity)?;
    if proof.x != opening_statement.x || proof.values != opening_statement.values {
        return Err(ValidityProtocolError::OpeningStatementMismatch);
    }
    let grid = Section6DoryGrid::new(validity_auxiliary_dory_log(capacity)?)?;
    let cover = capacity.row_cover()?;
    proof.x.validate(capacity)?;
    proof.values.validate(capacity)?;
    proof.tbv.validate(capacity)?;
    match (require_shape_validity, proof.shape_validity.is_some()) {
        (true, false) => return Err(ValidityProtocolError::MissingShapeValidityProof),
        (false, true) => return Err(ValidityProtocolError::UnexpectedShapeValidityProof),
        _ => {}
    }
    let statement_validation_seconds = statement_validation_started.elapsed().as_secs_f64();

    let shape_prepare_started = Instant::now();
    let shape_context = proof
        .shape_validity
        .as_ref()
        .map(|validity| {
            prepare_shape_validity_verifier_context(capacity, &statement.shape, validity)
        })
        .transpose()?;
    let shape_prepare_seconds = shape_prepare_started.elapsed().as_secs_f64();
    let shape_verify_started = Instant::now();
    let shape_openings = match (proof.shape_validity.as_ref(), shape_context.as_ref()) {
        (Some(validity), Some(context)) => Some(verify_shape_validity_deferred(
            parameters,
            capacity,
            &statement.shape,
            validity,
            context,
        )?),
        (None, None) => None,
        _ => return Err(ValidityProtocolError::ClaimShape),
    };
    let shape_verify_seconds = shape_verify_started.elapsed().as_secs_f64();

    let batch_point_started = Instant::now();
    let (batch_point, batch_binding) = derive_batch_point(statement, &proof.x, &proof.values)?;
    let x_padded = padded_batch_point(&batch_point, cover)?;
    let normalized_claim_mle = normalize_monomial_mle_claim(&x_padded, Fr::one())
        .map_err(|_| ValidityProtocolError::ClaimShape)?;
    let aggregated_claim_commitment = proof
        .normalized_claim_commitment
        .scalar_mul(&JoltFr::from(normalized_claim_mle.scale));
    let batch_point_seconds = batch_point_started.elapsed().as_secs_f64();

    let point_prepare_started = Instant::now();
    let (challenges, _) = derive_point_challenges(
        &batch_binding,
        capacity,
        &statement.shape,
        &proof.x,
        &proof.values,
        &proof.tbv,
        &proof.point.aux,
        &batch_point,
    )?;
    let point_publics = PointPublicTables::derive(capacity, &challenges, false)?;
    let point_plan = build_point_verifier_plan(
        capacity,
        &statement.shape,
        &proof.x,
        &proof.values,
        &proof.tbv,
        &proof.point.aux,
        &proof.point.keys,
        &point_publics,
        &challenges,
        &batch_point,
    )?;
    let point_prepare_seconds = point_prepare_started.elapsed().as_secs_f64();
    let point_verify_started = Instant::now();
    let shape_lookup_families = match (shape_context.as_ref(), proof.shape_validity.as_ref()) {
        (Some(context), Some(validity)) => {
            context.power_lookup_families(capacity, &statement.shape, validity)?
        }
        (None, None) => Vec::new(),
        _ => return Err(ValidityProtocolError::ClaimShape),
    };
    let point_openings = verify_point_compilation_with_lookup_families_deferred(
        &batch_binding,
        parameters,
        &grid,
        capacity,
        &statement.shape,
        &proof.x,
        &proof.values,
        &proof.tbv,
        &point_publics,
        &batch_point,
        &proof.point,
        shape_lookup_families,
    )?;
    let point_verify_seconds = point_verify_started.elapsed().as_secs_f64();

    let packed_eo_verify_started = Instant::now();
    let packed_binding = packed_stage_binding(
        &batch_binding,
        &proof.normalized_claim_commitment,
        &proof.tbv,
        &proof.point,
        proof.shape_validity.as_ref(),
    )?;
    let packed = verify_hidden_packed_reduction_hidden_claim(
        parameters,
        &statement.bva_commitment,
        capacity.logical_len,
        aggregated_claim_commitment,
        capacity.bit_width,
        &packed_binding,
        &proof.packed_eo,
    )?;
    let packed_eo_verify_seconds = packed_eo_verify_started.elapsed().as_secs_f64();
    let bva_open_verify_started = Instant::now();
    let bva_open_profile = verify_hidden_shortint_bva_opening_profiled(
        parameters,
        &statement.bva_commitment,
        capacity.logical_len,
        capacity.bit_width,
        &packed,
        &proof.bva_opening,
    )?;
    let bva_open_verify_seconds = bva_open_verify_started.elapsed().as_secs_f64();

    let final_prepare_started = Instant::now();
    let final_plan = build_final_verifier_plan(
        capacity,
        &statement.shape,
        &proof.tbv,
        &proof.final_eval.aux,
        &packed.challenges,
        &packed.transcript_state,
    )?;
    let final_prepare_seconds = final_prepare_started.elapsed().as_secs_f64();
    let final_verify_started = Instant::now();
    let final_openings = verify_final_evaluation_deferred(
        &batch_binding,
        parameters,
        &grid,
        capacity,
        &proof.tbv,
        Some(&point_plan),
        &final_plan,
        &packed,
        &proof.final_eval,
    )?;
    let final_verify_seconds = final_verify_started.elapsed().as_secs_f64();

    let terminal_claim_collection_started = Instant::now();
    let mut terminal_claims = Section6VerifierClaimCollection::new();
    if let Some(openings) = shape_openings.as_ref() {
        terminal_claims.push_relation(&openings.identity, &grid)?;
        terminal_claims.push_relation(&openings.shift, &grid)?;
        terminal_claims.push_relation(&openings.coverage, &grid)?;
    }
    terminal_claims.push_field(
        &proof.values.commitment,
        cover,
        &normalized_claim_mle.point_msb,
        proof.normalized_claim_commitment,
        &grid,
    )?;
    let lookup_openings = point_openings
        .lookup
        .relation_openings()
        .map_err(PointCompilationError::LogUp)?;
    for opening in &lookup_openings {
        terminal_claims.push_relation(opening, &grid)?;
    }
    terminal_claims.push_relation(&final_openings.joint_identity, &grid)?;
    let v_claim = final_openings.resolve_v_terminal_claim(&grid)?;
    let terminal_binding = terminal_stage_binding(
        &packed_binding,
        proof.shape_validity.as_ref(),
        &proof.packed_eo,
        &proof.final_eval,
        &proof.bva_opening,
    )?;
    let mut final_claims = terminal_claims.claims();
    final_claims.push(v_claim.as_claim());
    let terminal_claim_count = final_claims.len();
    let terminal_claim_collection_seconds =
        terminal_claim_collection_started.elapsed().as_secs_f64();
    let terminal_open_verify_started = Instant::now();
    let terminal_open_profile = verify_section6_final_opening_profiled(
        TERMINAL_OPENING_ROLE,
        &terminal_binding,
        parameters,
        &grid,
        &final_claims,
        &proof.terminal_opening,
    )?;
    let terminal_open_verify_seconds = terminal_open_verify_started.elapsed().as_secs_f64();

    let result_assembly_started = Instant::now();
    let verification = ValidityOpeningVerification {
        aggregated_claim_commitment,
        terminal_claim_count,
    };
    let result_assembly_seconds = result_assembly_started.elapsed().as_secs_f64();
    let total_seconds = total_started.elapsed().as_secs_f64();
    Ok((
        verification,
        ValidityOpeningVerifierProfile {
            bva_open: bva_open_profile,
            terminal_open: terminal_open_profile,
            statement_validation_seconds,
            shape_prepare_seconds,
            shape_verify_seconds,
            batch_point_seconds,
            point_prepare_seconds,
            point_verify_seconds,
            packed_eo_verify_seconds,
            bva_open_verify_seconds,
            final_prepare_seconds,
            final_verify_seconds,
            terminal_claim_collection_seconds,
            terminal_open_verify_seconds,
            result_assembly_seconds,
            total_seconds,
        },
    ))
}

fn validate_committed_state(
    committed: &CommittedOpeningCollection,
) -> Result<(), ValidityProtocolError> {
    if committed.shapes.statement() != &committed.statement.shape
        || committed.bva.commitment != committed.statement.bva_commitment
        || committed.shapes.capacity() != &committed.statement.capacity
    {
        return Err(ValidityProtocolError::ClaimShape);
    }
    Ok(())
}

/// `c = sum_j u_j * prod_{bit set in j} point_bit`, the monomial tensor batching.
fn aggregate_claim_values(claimed_values: &[Fr], batch_point: &[Fr]) -> Fr {
    let mut aggregated = Fr::zero();
    for (index, value) in claimed_values.iter().enumerate() {
        aggregated += *value * monomial_weight(batch_point, index);
    }
    aggregated
}

/// Zero-pad `batch_point` (length `d`) to `log_2(cover)` low-bit-first
/// coordinates for evaluating the `cover`-length vector `C_V`.
fn padded_batch_point(batch_point: &[Fr], cover: usize) -> Result<Vec<Fr>, ValidityProtocolError> {
    let cover_log = cover.ilog2() as usize;
    if batch_point.len() > cover_log {
        return Err(ValidityProtocolError::ClaimShape);
    }
    let mut padded = batch_point.to_vec();
    padded.resize(cover_log, Fr::zero());
    Ok(padded)
}

/// Derive the tensor batching point `x in (F \ {0, -1})^d` solely from
/// commitments `(commit_statement, C_X, C_V)`.
fn derive_batch_point(
    statement: &ValidityCommitStatement,
    x_statement: &PointMatrixStatement,
    value_statement: &ClaimValueStatement,
) -> Result<(Vec<Fr>, [u8; 32]), ValidityProtocolError> {
    let mut hasher = Sha256::new();
    hasher.update(b"parcomm-validity-batch-point-v3");
    append_serialized(&mut hasher, statement)?;
    append_serialized(&mut hasher, x_statement)?;
    append_serialized(&mut hasher, value_statement)?;
    let binding: [u8; 32] = hasher.finalize().into();
    let neg_one = -Fr::one();
    let mut point = Vec::with_capacity(statement.capacity.tau_log());
    for bit in 0..statement.capacity.tau_log() {
        let mut counter = 0_u64;
        loop {
            let mut candidate = Sha256::new();
            candidate.update(b"parcomm-validity-batch-point-sample-v3");
            candidate.update(binding);
            candidate.update((bit as u64).to_le_bytes());
            candidate.update(counter.to_le_bytes());
            let coordinate = Fr::from_le_bytes_mod_order(&candidate.finalize());
            if !coordinate.is_zero() && coordinate != neg_one {
                point.push(coordinate);
                break;
            }
            counter += 1;
        }
    }
    Ok((point, binding))
}

fn shape_registration_binding(
    capacity: &Section6PublicCapacity,
    shape: &ShapeCommitStatement,
    shape_validity: &ShapeValidityProof,
) -> Result<[u8; 32], ValidityProtocolError> {
    let mut hasher = Sha256::new();
    hasher.update(b"parcomm-validity-shape-registration-v1");
    append_serialized(&mut hasher, capacity)?;
    append_serialized(&mut hasher, shape)?;
    append_serialized(&mut hasher, shape_validity)?;
    Ok(hasher.finalize().into())
}

fn shape_registration_lookup_label(reg_binding: &[u8; 32]) -> Vec<u8> {
    let mut label = Vec::with_capacity(SHAPE_REGISTRATION_LOOKUP_DOMAIN.len() + 32);
    label.extend_from_slice(SHAPE_REGISTRATION_LOOKUP_DOMAIN);
    label.extend_from_slice(reg_binding);
    label
}

fn shape_registration_terminal_binding(
    reg_binding: &[u8; 32],
    power_lookup: &HiddenLogUpHeterogeneousReductionProof,
) -> Result<[u8; 32], ValidityProtocolError> {
    let mut hasher = Sha256::new();
    hasher.update(b"parcomm-validity-shape-registration-terminal-v1");
    hasher.update(reg_binding);
    append_serialized(&mut hasher, power_lookup)?;
    Ok(hasher.finalize().into())
}

fn packed_stage_binding(
    batch_binding: &[u8; 32],
    normalized_claim_commitment: &Bn254G1,
    tbv_statement: &TbvStatement,
    point: &PointCompilationProof,
    shape_validity: Option<&ShapeValidityProof>,
) -> Result<[u8; 32], ValidityProtocolError> {
    let mut hasher = Sha256::new();
    hasher.update(b"parcomm-validity-packed-stage-v3");
    hasher.update(batch_binding);
    append_serialized(&mut hasher, normalized_claim_commitment)?;
    append_serialized(&mut hasher, tbv_statement)?;
    append_serialized(&mut hasher, point)?;
    append_serialized(&mut hasher, &shape_validity)?;
    Ok(hasher.finalize().into())
}

fn terminal_stage_binding(
    packed_binding: &[u8; 32],
    shape_validity: Option<&ShapeValidityProof>,
    packed: &HiddenPackedEoProof,
    final_eval: &FinalEvaluationProof,
    bva: &HiddenBvaOpeningProof,
) -> Result<[u8; 32], ValidityProtocolError> {
    let mut hasher = Sha256::new();
    hasher.update(b"parcomm-validity-terminal-stage-v3");
    hasher.update(packed_binding);
    append_serialized(&mut hasher, &shape_validity)?;
    append_serialized(&mut hasher, packed)?;
    append_serialized(&mut hasher, final_eval)?;
    append_serialized(&mut hasher, bva)?;
    Ok(hasher.finalize().into())
}

fn append_serialized<T: Serialize>(
    hasher: &mut Sha256,
    value: &T,
) -> Result<(), ValidityProtocolError> {
    let encoded = bincode::serialize(value)
        .map_err(|error| ValidityProtocolError::Encoding(error.to_string()))?;
    hasher.update((encoded.len() as u64).to_le_bytes());
    hasher.update(encoded);
    Ok(())
}

#[cfg(test)]
mod tests {
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    use super::*;
    use crate::{
        jolt_dory::setup_dory_parameters,
        matrix_collection::{matrix_mle_evaluate, DenseI8Matrix, DenseMatrixBva},
    };

    fn sample_matrices(seed: u64, shapes: &[(usize, usize)]) -> Vec<DenseI8Matrix> {
        let mut rng = StdRng::seed_from_u64(seed);
        shapes
            .iter()
            .map(|&(rows, cols)| {
                let values = (0..rows * cols)
                    .map(|_| ((rng.next_u32() % 17) as i32 - 8) as i8)
                    .collect::<Vec<_>>();
                DenseI8Matrix::new((rows, cols), values).unwrap()
            })
            .collect()
    }

    fn point_for(matrix: &DenseI8Matrix, seed: u64, width: usize) -> (Vec<Fr>, Vec<Fr>) {
        let row_log = matrix.shape().0.next_power_of_two().ilog2() as usize;
        let col_log = matrix.shape().1.next_power_of_two().ilog2() as usize;
        assert!(row_log <= width && col_log <= width);
        let mut rng = StdRng::seed_from_u64(seed);
        let sample = |len: usize, rng: &mut StdRng| {
            (0..len)
                .map(|_| Fr::from((rng.next_u32() % 97 + 1) as u64))
                .collect::<Vec<_>>()
        };
        (sample(row_log, &mut rng), sample(col_log, &mut rng))
    }

    #[test]
    fn validity_protocol_round_trips() {
        let shapes = [(31_usize, 31_usize), (15, 13), (4, 4)];
        let matrices = sample_matrices(0xA11C_E5, &shapes);
        let mut source = DenseMatrixBva::from_matrices(&matrices).unwrap();
        let capacity = Section6PublicCapacity::from_descriptor(source.descriptor(), 8).unwrap();
        let setup_log = validity_required_dory_log(&capacity).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(setup_log);
        let mut rng = StdRng::seed_from_u64(0x5641_4c49_4449_5459);

        let (committed, commit_profile) =
            commit_opening_collection_profiled(&prover_parameters, &source, 8).unwrap();
        assert!(commit_profile.shape_commit_seconds >= 0.0);
        assert_eq!(commit_profile.validity_prove_seconds, 0.0);
        assert_eq!(committed.statement().physical_dory_commitment_count(), 4);

        let (private_committed, private_profile) =
            commit_validity_collection_profiled(&prover_parameters, &source, 8, &mut rng).unwrap();
        assert_eq!(private_profile.validity_prove_seconds, 0.0);

        let m = committed.statement().capacity.point_log();
        let claims = matrices
            .iter()
            .enumerate()
            .map(|(index, matrix)| {
                let (row_point, col_point) = point_for(matrix, 900 + index as u64, m);
                let value = matrix_mle_evaluate(matrix, &row_point, &col_point).unwrap();
                Section6MatrixClaim::from_unpadded(m, &row_point, &col_point, value).unwrap()
            })
            .collect::<Vec<_>>();

        let (proof, profile) = prove_validity_opening(
            &prover_parameters,
            &private_committed,
            &mut source,
            &claims,
            &mut rng,
        )
        .unwrap();
        let opening_statement = proof.opening_statement();
        assert!(profile.terminal_claim_count > 0);
        assert_eq!(proof.physical_dory_proof_count(), 2);
        assert_eq!(proof.physical_logup_reduction_count(), 1);
        assert_eq!(
            proof
                .shape_validity
                .as_ref()
                .expect("shape-validity proof")
                .physical_dory_proof_count(),
            0
        );

        let verification = verify_validity_opening(
            &verifier_parameters,
            private_committed.statement(),
            &opening_statement,
            &proof,
        )
        .unwrap();
        assert_eq!(
            verification.terminal_claim_count,
            profile.terminal_claim_count
        );

        // Tampering with the opening statement C_V must be rejected.
        let mut bad_stmt = opening_statement.clone();
        bad_stmt.values.commitment = proof.x.commitment.clone();
        assert!(matches!(
            verify_validity_opening(
                &verifier_parameters,
                private_committed.statement(),
                &bad_stmt,
                &proof,
            ),
            Err(ValidityProtocolError::OpeningStatementMismatch)
        ));

        // Tampering with C_V inside both statement and proof must be rejected.
        let mut bad_cv_proof = proof.clone();
        bad_cv_proof.values.commitment = proof.x.commitment.clone();
        assert!(verify_validity_opening(
            &verifier_parameters,
            private_committed.statement(),
            &bad_cv_proof.opening_statement(),
            &bad_cv_proof,
        )
        .is_err());

        // Tampering with C_{c_norm} must be rejected.
        let mut bad_c = proof.clone();
        bad_c.normalized_claim_commitment = proof.packed_eo.a_reduced_commitment;
        assert!(verify_validity_opening(
            &verifier_parameters,
            private_committed.statement(),
            &opening_statement,
            &bad_c,
        )
        .is_err());

        // Proving with a wrong claimed value must be rejected.
        let mut wrong_claims = claims.clone();
        wrong_claims[0].value += Fr::from(1_u64);
        assert!(prove_validity_opening(
            &prover_parameters,
            &private_committed,
            &mut source,
            &wrong_claims,
            &mut rng,
        )
        .is_err());

        // Tampering with TBV commitment must be rejected.
        let mut bad_proof = proof.clone();
        bad_proof.tbv.commitment = proof.x.commitment.clone();
        assert!(verify_validity_opening(
            &verifier_parameters,
            private_committed.statement(),
            &opening_statement,
            &bad_proof,
        )
        .is_err());

        // Tampering with joint Point/Final identity must be rejected.
        let mut bad_joint = proof.clone();
        bad_joint
            .final_eval
            .joint_identity
            .relation
            .blindfold_transcript_state[0] ^= 1;
        assert!(verify_validity_opening(
            &verifier_parameters,
            private_committed.statement(),
            &opening_statement,
            &bad_joint,
        )
        .is_err());

        // Tampering with shape identity, shift, or coverage must be rejected.
        for kind in 0..3 {
            let mut bad_shape = proof.clone();
            let sv = bad_shape
                .shape_validity
                .as_mut()
                .expect("shape-validity proof");
            match kind {
                0 => sv.identity.relation.blindfold_transcript_state[0] ^= 1,
                1 => sv.shift.blindfold_transcript_state[0] ^= 1,
                _ => sv.coverage.blindfold_transcript_state[0] ^= 1,
            }
            assert!(verify_validity_opening(
                &verifier_parameters,
                private_committed.statement(),
                &opening_statement,
                &bad_shape,
            )
            .is_err());
        }

        // Tampering with persistent C_S, C_D, or C_D' must be rejected.
        for kind in 0..3 {
            let mut bad_commit = private_committed.statement().clone();
            match kind {
                0 => bad_commit.shape.dims_commitment = proof.x.commitment.clone(),
                1 => bad_commit.shape.mask_commitment = proof.x.commitment.clone(),
                _ => bad_commit.shape.derived_commitment = proof.x.commitment.clone(),
            }
            assert!(verify_validity_opening(
                &verifier_parameters,
                &bad_commit,
                &opening_statement,
                &proof,
            )
            .is_err());
        }

        // Tampering with LogUp domain must be rejected.
        let mut bad_lookup = proof.clone();
        let query_domain = bad_lookup
            .point
            .lookup
            .domains
            .iter_mut()
            .find(|domain| domain.auxiliary_commitments.query_inverses.is_some())
            .expect("query lookup domain");
        query_domain.auxiliary_commitments.query_inverses = Some(proof.x.commitment.clone());
        assert!(verify_validity_opening(
            &verifier_parameters,
            private_committed.statement(),
            &opening_statement,
            &bad_lookup,
        )
        .is_err());

        // Tampering with terminal opening must be rejected.
        let mut bad_terminal = proof.clone();
        bad_terminal.terminal_opening.blindfold_transcript_state[0] ^= 1;
        assert!(verify_validity_opening(
            &verifier_parameters,
            private_committed.statement(),
            &opening_statement,
            &bad_terminal,
        )
        .is_err());

        // Missing shape validity proof must be rejected.
        let mut missing_shape = proof.clone();
        missing_shape.shape_validity = None;
        assert!(matches!(
            verify_validity_opening(
                &verifier_parameters,
                private_committed.statement(),
                &opening_statement,
                &missing_shape,
            ),
            Err(ValidityProtocolError::MissingShapeValidityProof)
        ));
    }

    #[test]
    fn validity_protocol_hides_shape_counts_and_sizes_under_fixed_capacity() {
        // Two completely different matrix collections with distinct t, T, K, N,
        // bucket sizes, and dimensions share one fixed public capacity.
        let capacity = Section6PublicCapacity::new(8, 32, 256, 4, 3, 8).unwrap();
        let setup_log = validity_required_dory_log(&capacity).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(setup_log);
        let mut rng = StdRng::seed_from_u64(0x5052_4956_4143_5931);

        let shapes_a = [(3_usize, 5_usize), (2, 7)];
        let shapes_b = [(4_usize, 4_usize), (3, 3), (5, 2), (2, 2), (1, 3)];
        let matrices_a = sample_matrices(0x1111, &shapes_a);
        let matrices_b = sample_matrices(0x2222, &shapes_b);
        let mut source_a = DenseMatrixBva::from_matrices(&matrices_a).unwrap();
        let mut source_b = DenseMatrixBva::from_matrices(&matrices_b).unwrap();

        // Confirm the two collections genuinely differ in t, T, K, and N.
        assert_ne!(
            source_a.descriptor().matrix_count(),
            source_b.descriptor().matrix_count()
        );
        assert_ne!(
            source_a.descriptor().bucket_count(),
            source_b.descriptor().bucket_count()
        );
        assert_ne!(
            source_a.descriptor().layout().active_len(),
            source_b.descriptor().layout().active_len()
        );

        let committed_a = commit_validity_collection_with_capacity(
            &prover_parameters,
            &source_a,
            capacity.clone(),
            &mut rng,
        )
        .unwrap();
        let committed_b = commit_validity_collection_with_capacity(
            &prover_parameters,
            &source_b,
            capacity.clone(),
            &mut rng,
        )
        .unwrap();

        let make_claims = |matrices: &[DenseI8Matrix], seed_base: u64| {
            let m = capacity.point_log();
            matrices
                .iter()
                .enumerate()
                .map(|(index, matrix)| {
                    let (row_point, col_point) = point_for(matrix, seed_base + index as u64, m);
                    let value = matrix_mle_evaluate(matrix, &row_point, &col_point).unwrap();
                    Section6MatrixClaim::from_unpadded(m, &row_point, &col_point, value).unwrap()
                })
                .collect::<Vec<_>>()
        };
        let claims_a = make_claims(&matrices_a, 100);
        let claims_b = make_claims(&matrices_b, 200);

        let (proof_a, _) = prove_validity_opening(
            &prover_parameters,
            &committed_a,
            &mut source_a,
            &claims_a,
            &mut rng,
        )
        .unwrap();
        let (proof_b, _) = prove_validity_opening(
            &prover_parameters,
            &committed_b,
            &mut source_b,
            &claims_b,
            &mut rng,
        )
        .unwrap();

        verify_validity_opening(
            &verifier_parameters,
            committed_a.statement(),
            &proof_a.opening_statement(),
            &proof_a,
        )
        .unwrap();
        verify_validity_opening(
            &verifier_parameters,
            committed_b.statement(),
            &proof_b.opening_statement(),
            &proof_b,
        )
        .unwrap();

        // Fixed-capacity shape privacy: both persistent statements and full
        // opening proofs have identical serialized byte lengths.
        assert_eq!(
            bincode::serialize(committed_a.statement()).unwrap().len(),
            bincode::serialize(committed_b.statement()).unwrap().len(),
        );
        assert_eq!(
            bincode::serialize(&proof_a).unwrap().len(),
            bincode::serialize(&proof_b).unwrap().len(),
        );
    }

    #[test]
    fn validity_protocol_round_trips_native_i16() {
        let shapes = [(3_usize, 3_usize), (2, 2)];
        let mut source = DenseMatrixBva::<i16>::from_i16_fn(&shapes, |matrix, row, col| {
            let magnitude = 17_000 + (matrix * 101 + row * 7 + col) as i16;
            if (row + col).is_multiple_of(2) {
                magnitude
            } else {
                -magnitude
            }
        })
        .unwrap();
        let capacity = Section6PublicCapacity::new(4, 16, 64, 3, 2, 16).unwrap();
        let setup_log = validity_required_dory_log(&capacity).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(setup_log);
        let mut rng = StdRng::seed_from_u64(0x4931_3653_4543_5436);
        let committed = commit_validity_collection_with_capacity(
            &prover_parameters,
            &source,
            capacity.clone(),
            &mut rng,
        )
        .unwrap();
        let point_log = capacity.point_log();
        let claims = shapes
            .iter()
            .enumerate()
            .map(|(matrix, &(rows, cols))| {
                let row_point = (0..rows.next_power_of_two().ilog2() as usize)
                    .map(|coordinate| Fr::from((matrix * 19 + coordinate + 2) as u64))
                    .collect::<Vec<_>>();
                let col_point = (0..cols.next_power_of_two().ilog2() as usize)
                    .map(|coordinate| Fr::from((matrix * 23 + coordinate + 5) as u64))
                    .collect::<Vec<_>>();
                let value = source
                    .matrix_mle_evaluate(matrix, &row_point, &col_point)
                    .unwrap();
                Section6MatrixClaim::from_unpadded(point_log, &row_point, &col_point, value)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let (proof, profile) = prove_validity_opening(
            &prover_parameters,
            &committed,
            &mut source,
            &claims,
            &mut rng,
        )
        .unwrap();
        let verification = verify_validity_opening(
            &verifier_parameters,
            committed.statement(),
            &proof.opening_statement(),
            &proof,
        )
        .unwrap();
        assert_eq!(
            verification.terminal_claim_count,
            profile.terminal_claim_count
        );
        assert_eq!(proof.physical_dory_proof_count(), 2);
    }

    #[test]
    fn commit_time_shape_registration_verifies_multiple_openings_and_rejects_tampering() {
        let shapes = [(31_usize, 31_usize), (15, 13), (4, 4)];
        let matrices = sample_matrices(0x5245_4731, &shapes);
        let mut source = DenseMatrixBva::from_matrices(&matrices).unwrap();
        let capacity = Section6PublicCapacity::new(8, 32, 2048, 5, 3, 8).unwrap();
        let setup_log = validity_required_dory_log(&capacity).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(setup_log);
        let mut rng = StdRng::seed_from_u64(0x5245_475f_444f_5259);

        let committed =
            commit_opening_collection_with_capacity(&prover_parameters, &source, capacity.clone())
                .unwrap();

        let (registration, reg_profile) =
            prove_shape_registration_profiled(&prover_parameters, &committed, &mut rng).unwrap();
        assert_eq!(registration.physical_dory_proof_count(), 1);
        assert_eq!(registration.physical_logup_reduction_count(), 1);
        assert!(reg_profile.terminal_claim_count > 0);

        let (registered, reg_verify_profile) = verify_commit_registration_profiled(
            &verifier_parameters,
            committed.statement(),
            &registration,
        )
        .unwrap();
        assert_eq!(
            reg_verify_profile.terminal_claim_count,
            reg_profile.terminal_claim_count
        );
        assert_eq!(registered.statement(), committed.statement());

        // Two distinct amortized openings reuse one registration without
        // repeating per-opening shape validity.
        let m = capacity.point_log();
        for opening_index in 0..2_u64 {
            let claims = matrices
                .iter()
                .enumerate()
                .map(|(index, matrix)| {
                    let (row_point, col_point) =
                        point_for(matrix, 2000 + opening_index * 100 + index as u64, m);
                    let value = matrix_mle_evaluate(matrix, &row_point, &col_point).unwrap();
                    Section6MatrixClaim::from_unpadded(m, &row_point, &col_point, value).unwrap()
                })
                .collect::<Vec<_>>();
            let (proof, _) = prove_opening(
                &prover_parameters,
                &committed,
                &mut source,
                &claims,
                &mut rng,
            )
            .unwrap();
            assert!(proof.shape_validity.is_none());
            assert_eq!(proof.physical_dory_proof_count(), 2);

            verify_registered_opening(
                &verifier_parameters,
                &registered,
                &proof.opening_statement(),
                &proof,
            )
            .unwrap();

            // Tampering with C_V or opening statement must fail.
            let mut bad_stmt = proof.opening_statement();
            bad_stmt.values.commitment = proof.x.commitment.clone();
            assert!(matches!(
                verify_registered_opening(&verifier_parameters, &registered, &bad_stmt, &proof),
                Err(ValidityProtocolError::OpeningStatementMismatch)
            ));
        }

        // An inline shape-validity opening must be rejected by verify_registered_opening
        // (strict mode separation).
        let claims = matrices
            .iter()
            .enumerate()
            .map(|(index, matrix)| {
                let (row_point, col_point) = point_for(matrix, 3000 + index as u64, m);
                let value = matrix_mle_evaluate(matrix, &row_point, &col_point).unwrap();
                Section6MatrixClaim::from_unpadded(m, &row_point, &col_point, value).unwrap()
            })
            .collect::<Vec<_>>();
        let (inline_proof, _) = prove_opening_with_shape_validity(
            &prover_parameters,
            &committed,
            &mut source,
            &claims,
            &mut rng,
        )
        .unwrap();
        assert!(matches!(
            verify_registered_opening(
                &verifier_parameters,
                &registered,
                &inline_proof.opening_statement(),
                &inline_proof,
            ),
            Err(ValidityProtocolError::UnexpectedShapeValidityProof)
        ));

        // Tampering with persistent C_S, C_D, or C_D' must break registration.
        for kind in 0..3 {
            let mut bad_commit = committed.statement().clone();
            match kind {
                0 => {
                    bad_commit.shape.dims_commitment =
                        registration.shape_validity.aux_commitment.clone()
                }
                1 => {
                    bad_commit.shape.mask_commitment =
                        registration.shape_validity.aux_commitment.clone()
                }
                _ => {
                    bad_commit.shape.derived_commitment =
                        registration.shape_validity.aux_commitment.clone()
                }
            }
            assert!(
                verify_commit_registration(&verifier_parameters, &bad_commit, &registration)
                    .is_err()
            );
        }

        // Tampering with registration shape reduction, lookup, or terminal opening must fail.
        let mut bad_shape = registration.clone();
        bad_shape.shape_validity.coverage.blindfold_transcript_state[0] ^= 1;
        assert!(verify_commit_registration(
            &verifier_parameters,
            committed.statement(),
            &bad_shape,
        )
        .is_err());

        let mut bad_lookup = registration.clone();
        bad_lookup.power_lookup.domains[0]
            .identity_reduction
            .relation
            .blindfold_transcript_state[0] ^= 1;
        assert!(verify_commit_registration(
            &verifier_parameters,
            committed.statement(),
            &bad_lookup,
        )
        .is_err());

        let mut bad_terminal = registration.clone();
        bad_terminal.terminal_opening.blindfold_transcript_state[0] ^= 1;
        assert!(verify_commit_registration(
            &verifier_parameters,
            committed.statement(),
            &bad_terminal,
        )
        .is_err());
    }

    #[test]
    fn commit_time_shape_registration_hides_shape_counts_under_fixed_capacity() {
        let capacity = Section6PublicCapacity::new(8, 32, 256, 4, 3, 8).unwrap();
        let setup_log = validity_required_dory_log(&capacity).unwrap();
        let (prover_parameters, verifier_parameters) = setup_dory_parameters(setup_log);
        let mut rng = StdRng::seed_from_u64(0x5245_475f_4849_4445);

        let matrices_a = sample_matrices(0x3333, &[(3, 5), (2, 7)]);
        let matrices_b = sample_matrices(0x4444, &[(4, 4), (3, 3), (5, 2), (2, 2), (1, 3)]);
        let mut source_a = DenseMatrixBva::from_matrices(&matrices_a).unwrap();
        let mut source_b = DenseMatrixBva::from_matrices(&matrices_b).unwrap();

        let committed_a = commit_opening_collection_with_capacity(
            &prover_parameters,
            &source_a,
            capacity.clone(),
        )
        .unwrap();
        let committed_b = commit_opening_collection_with_capacity(
            &prover_parameters,
            &source_b,
            capacity.clone(),
        )
        .unwrap();

        let reg_a = prove_shape_registration(&prover_parameters, &committed_a, &mut rng).unwrap();
        let reg_b = prove_shape_registration(&prover_parameters, &committed_b, &mut rng).unwrap();

        let registered_a =
            verify_commit_registration(&verifier_parameters, committed_a.statement(), &reg_a)
                .unwrap();
        let registered_b =
            verify_commit_registration(&verifier_parameters, committed_b.statement(), &reg_b)
                .unwrap();

        // Cross-swapping registration proofs across distinct models must fail.
        assert!(
            verify_commit_registration(&verifier_parameters, committed_a.statement(), &reg_b)
                .is_err()
        );
        assert!(
            verify_commit_registration(&verifier_parameters, committed_b.statement(), &reg_a)
                .is_err()
        );

        let make_claims = |matrices: &[DenseI8Matrix], seed_base: u64| {
            let m = capacity.point_log();
            matrices
                .iter()
                .enumerate()
                .map(|(index, matrix)| {
                    let (row_point, col_point) = point_for(matrix, seed_base + index as u64, m);
                    let value = matrix_mle_evaluate(matrix, &row_point, &col_point).unwrap();
                    Section6MatrixClaim::from_unpadded(m, &row_point, &col_point, value).unwrap()
                })
                .collect::<Vec<_>>()
        };
        let (open_a, _) = prove_opening(
            &prover_parameters,
            &committed_a,
            &mut source_a,
            &make_claims(&matrices_a, 400),
            &mut rng,
        )
        .unwrap();
        let (open_b, _) = prove_opening(
            &prover_parameters,
            &committed_b,
            &mut source_b,
            &make_claims(&matrices_b, 500),
            &mut rng,
        )
        .unwrap();

        verify_registered_opening(
            &verifier_parameters,
            &registered_a,
            &open_a.opening_statement(),
            &open_a,
        )
        .unwrap();
        verify_registered_opening(
            &verifier_parameters,
            &registered_b,
            &open_b.opening_statement(),
            &open_b,
        )
        .unwrap();

        assert_eq!(
            bincode::serialize(&reg_a).unwrap().len(),
            bincode::serialize(&reg_b).unwrap().len(),
        );
        assert_eq!(
            bincode::serialize(&open_a).unwrap().len(),
            bincode::serialize(&open_b).unwrap().len(),
        );
    }

    #[test]
    fn auxiliary_grid_covers_single_full_shape_power_tables() {
        let descriptor = crate::matrix_collection::DenseBvaDescriptor::from_shapes(&[(
            (1_usize << 15) - 1,
            (1_usize << 15) - 1,
        )])
        .unwrap();
        let capacity = Section6PublicCapacity::from_descriptor(&descriptor, 8).unwrap();
        let full_table_cover = ((1_usize << capacity.point_log()) + 1).next_power_of_two();
        let full_table_required_entries = full_table_cover * 2;
        let grid_log = validity_auxiliary_dory_log(&capacity).unwrap();
        assert!((1_usize << grid_log) >= full_table_required_entries);
    }
}
