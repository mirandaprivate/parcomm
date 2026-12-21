//! Hidden LogUp over Dory-committed tuple columns.
//!
//! [`prove_hidden_logup`] handles a single lookup and [`prove_hidden_logup_parts`]
//! handles several parts of equal length. For tagged parts of different lengths,
//! [`prove_hidden_logup_heterogeneous_parts_deferred_on_grid`] groups the
//! reductions by length and shares the challenges across groups.
//!
//! The prover fixes the source commitments before tuple compression, then
//! commits to compressed keys and multiplicities before the denominator
//! challenge. Each domain uses one batch inversion. The identity and sum
//! reductions produce claims that the caller can open together.

use std::collections::HashMap;
use std::fmt::{Display, Formatter};

use ark_bn254::Fr as ArkFr;
use ark_ff::{batch_inversion, One, Zero};
use ark_serialize::CanonicalSerialize;
use ark_std::rand::RngCore;
use jolt_crypto::{Bn254G1, Pedersen, VectorCommitment};
use jolt_dory::DoryCommitment;
use jolt_field::Fr as JoltFr;
use jolt_transcript::domain::{Label, LabelWithCount, U64Word};
use jolt_transcript::{Blake2bTranscript, Transcript};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::hidden_relation::{
    prove_hidden_relation_openings_batch, verify_hidden_relation_openings_batch,
    HiddenRelationError, HiddenRelationOpeningBatchProof, HiddenRelationProverOpening,
    HiddenRelationProverOpeningClaims, HiddenRelationReductionProof, HiddenRelationTable,
    HiddenRelationTableStatement, HiddenRelationVerifierOpening,
    HiddenRelationVerifierOpeningClaims, HiddenScalarWitness, PublicRelationTable,
    RelationExpression,
};
use crate::hidden_relation_batch::{
    deduplicate_prover_hidden_tables, deduplicate_verifier_hidden_tables,
    prove_hidden_relations_batch_deferred, prove_hidden_sum_relations_batch_deferred,
    verify_hidden_relations_batch_deferred, verify_hidden_sum_relations_batch_deferred,
    HiddenRelationBatchProverItem, HiddenRelationBatchReductionProof,
    HiddenRelationBatchVerifierItem,
};
use crate::jolt_dory::{
    commit_field_matrix_column_slices_zk, commit_field_vector_zk, CommittedDoryFieldVector,
    DoryProverParameters, DoryVerifierParameters,
};
use crate::section6_final_opening::{
    commit_section6_field_matrix_columns_on_grid_zk, Section6DoryGrid,
};

mod heterogeneous;
mod parts;

pub use heterogeneous::{
    prove_hidden_logup_heterogeneous_parts_deferred_on_grid,
    verify_hidden_logup_heterogeneous_parts_deferred_on_grid,
};
pub use parts::{
    prove_hidden_logup_parts, prove_hidden_logup_parts_deferred,
    prove_hidden_logup_parts_deferred_on_grid, verify_hidden_logup_parts,
    verify_hidden_logup_parts_deferred, verify_hidden_logup_parts_deferred_on_grid,
};

const LOGUP_TRANSCRIPT_DOMAIN: &[u8] = b"parcomm-hidden-logup-v1";
const LOGUP_RELATION_DOMAIN: &[u8] = b"parcomm-hidden-logup-relation-v1";

/// The Dory commitments created by one LogUp proof after the source tuples are fixed.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLogUpAuxCommitments {
    pub query_keys: DoryCommitment,
    pub table_keys: DoryCommitment,
    pub multiplicities: DoryCommitment,
    pub query_inverses: DoryCommitment,
    pub table_inverses: DoryCommitment,
}

/// A hidden LogUp proof. No source value, multiplicity, inverse, challenge, or
/// evaluation scalar is serialized here.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLogUpProof {
    pub auxiliary_commitments: HiddenLogUpAuxCommitments,
    pub identity_reduction: HiddenRelationBatchReductionProof,
    pub sum_reduction: HiddenRelationBatchReductionProof,
    pub relation_opening: HiddenRelationOpeningBatchProof,
}

/// Serializable single-part LogUp reduction without any PCS opening.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLogUpReductionProof {
    pub auxiliary_commitments: HiddenLogUpAuxCommitments,
    pub identity_reduction: HiddenRelationBatchReductionProof,
    pub sum_reduction: HiddenRelationBatchReductionProof,
}

/// Auxiliary commitments for a multipart LogUp. Each field commits one
/// complete column-major part matrix.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLogUpPartsAuxCommitments {
    pub query_keys: DoryCommitment,
    pub table_keys: DoryCommitment,
    pub multiplicities: DoryCommitment,
    pub query_inverses: DoryCommitment,
    pub table_inverses: DoryCommitment,
}

/// A multipart LogUp proof with one batch for every identity family and one
/// global fractional-sum batch across all query and table parts.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLogUpPartsProof {
    pub auxiliary_commitments: HiddenLogUpPartsAuxCommitments,
    pub identity_reduction: HiddenRelationBatchReductionProof,
    pub sum_reduction: HiddenRelationBatchReductionProof,
    pub relation_opening: HiddenRelationOpeningBatchProof,
}

/// Serializable multipart LogUp reduction without any PCS opening.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLogUpPartsReductionProof {
    pub auxiliary_commitments: HiddenLogUpPartsAuxCommitments,
    pub identity_reduction: HiddenRelationBatchReductionProof,
    pub sum_reduction: HiddenRelationBatchReductionProof,
}

/// Auxiliary commitments for one native-length domain of a heterogeneous
/// LogUp. An absent side has no commitment and no relation operands.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLogUpDomainAuxCommitments {
    pub query_keys: Option<DoryCommitment>,
    pub table_keys: Option<DoryCommitment>,
    pub multiplicities: Option<DoryCommitment>,
    pub query_inverses: Option<DoryCommitment>,
    pub table_inverses: Option<DoryCommitment>,
}

/// Reduction for one native-length domain. Its sum remains hidden and is
/// linked globally after every native domain has been reduced.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLogUpDomainReductionProof {
    pub auxiliary_commitments: HiddenLogUpDomainAuxCommitments,
    pub identity_reduction: HiddenRelationBatchReductionProof,
    pub sum_reduction: HiddenRelationReductionProof,
    pub claimed_sum_commitment: Bn254G1,
}

/// One logical LogUp over parts with different native power-of-two lengths.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HiddenLogUpHeterogeneousReductionProof {
    pub domains: Vec<HiddenLogUpDomainReductionProof>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HiddenLogUpSide {
    Query,
    Table,
}

/// One prover-side tuple column. Hidden and public columns may appear in any
/// tuple position; their position determines the tuple-compression coefficient.
#[derive(Clone, Copy)]
pub enum MixedLogUpColumn<'a> {
    Hidden(HiddenRelationTable<'a>),
    Public(PublicRelationTable<'a>),
}

/// One verifier-side tuple column. Public vectors are part of the statement and
/// are evaluated directly by the verifier in the key-definition relation.
#[derive(Clone, Copy)]
pub enum MixedLogUpColumnStatement<'a> {
    Hidden(HiddenRelationTableStatement<'a>),
    Public(PublicRelationTable<'a>),
}

/// One tagged prover part. Columns within a part share a native length, while
/// different parts may use different lengths.
#[derive(Clone, Copy)]
pub struct TaggedMixedLogUpProverPart<'columns, 'source> {
    pub tag: ArkFr,
    pub columns: &'columns [MixedLogUpColumn<'source>],
}

/// Commitment-only counterpart of [`TaggedMixedLogUpProverPart`].
#[derive(Clone, Copy)]
pub struct TaggedMixedLogUpVerifierPart<'columns, 'source> {
    pub tag: ArkFr,
    pub columns: &'columns [MixedLogUpColumnStatement<'source>],
}

/// Prover-owned LogUp state retained until all phase openings are collected.
pub struct HiddenLogUpProverOpeningState<'a> {
    relation_claims: [HiddenRelationProverOpeningClaims; 2],
    tables: HiddenLogUpProverTables<'a>,
}

enum HiddenLogUpProverTables<'a> {
    Single(HiddenLogUpSingleProverTables<'a>),
    Parts(HiddenLogUpPartsProverTables<'a>),
}

struct HiddenLogUpSingleProverTables<'a> {
    query_hidden_tables: Vec<HiddenRelationTable<'a>>,
    table_hidden_tables: Vec<HiddenRelationTable<'a>>,
    query_keys: Vec<ArkFr>,
    table_keys: Vec<ArkFr>,
    multiplicities: Vec<ArkFr>,
    query_inverses: Vec<ArkFr>,
    table_inverses: Vec<ArkFr>,
    committed_query_keys: CommittedDoryFieldVector,
    committed_table_keys: CommittedDoryFieldVector,
    committed_multiplicities: CommittedDoryFieldVector,
    committed_query_inverses: CommittedDoryFieldVector,
    committed_table_inverses: CommittedDoryFieldVector,
}

struct HiddenLogUpPartsProverTables<'a> {
    logical_len: usize,
    query_hidden_parts: Vec<Vec<HiddenRelationTable<'a>>>,
    table_hidden_parts: Vec<Vec<HiddenRelationTable<'a>>>,
    query_keys: Vec<Vec<ArkFr>>,
    table_keys: Vec<Vec<ArkFr>>,
    multiplicities: Vec<Vec<ArkFr>>,
    all_inverses: Vec<ArkFr>,
    committed_query_keys: Vec<CommittedDoryFieldVector>,
    committed_table_keys: Vec<CommittedDoryFieldVector>,
    committed_multiplicities: Vec<CommittedDoryFieldVector>,
    committed_query_inverses: Vec<CommittedDoryFieldVector>,
    committed_table_inverses: Vec<CommittedDoryFieldVector>,
}

/// Commitment-only LogUp claims retained by the verifier until phase opening.
pub struct HiddenLogUpVerifierOpeningState<'a> {
    relation_claims: [HiddenRelationVerifierOpeningClaims; 2],
    tables: HiddenLogUpVerifierTables<'a>,
}

/// Prover-retained heterogeneous LogUp state. Auxiliary vectors are owned by
/// their native-length domain and rebound only when terminal claims are read.
pub struct HiddenLogUpHeterogeneousProverOpeningState<'a> {
    relation_claims: Vec<[HiddenRelationProverOpeningClaims; 2]>,
    domains: Vec<HiddenLogUpHeterogeneousProverDomain<'a>>,
}

struct HiddenLogUpHeterogeneousProverDomain<'a> {
    query_hidden_parts: Vec<Vec<HiddenRelationTable<'a>>>,
    table_hidden_parts: Vec<Vec<HiddenRelationTable<'a>>>,
    query_keys: Vec<Vec<ArkFr>>,
    table_keys: Vec<Vec<ArkFr>>,
    multiplicities: Vec<Vec<ArkFr>>,
    query_inverses: Vec<Vec<ArkFr>>,
    table_inverses: Vec<Vec<ArkFr>>,
    committed_query_keys: Vec<CommittedDoryFieldVector>,
    committed_table_keys: Vec<CommittedDoryFieldVector>,
    committed_multiplicities: Vec<CommittedDoryFieldVector>,
    committed_query_inverses: Vec<CommittedDoryFieldVector>,
    committed_table_inverses: Vec<CommittedDoryFieldVector>,
}

/// Commitment-only heterogeneous LogUp terminal state.
pub struct HiddenLogUpHeterogeneousVerifierOpeningState<'a> {
    relation_openings: Vec<HiddenRelationVerifierOpening<'a>>,
}

struct HiddenLogUpHeterogeneousVerifierDomain<'columns, 'source> {
    query_sources: Vec<TaggedMixedLogUpVerifierPart<'columns, 'source>>,
    table_sources: Vec<TaggedMixedLogUpVerifierPart<'columns, 'source>>,
    query_keys: Vec<HiddenRelationTableStatement<'source>>,
    table_keys: Vec<HiddenRelationTableStatement<'source>>,
    multiplicities: Vec<HiddenRelationTableStatement<'source>>,
    query_inverses: Vec<HiddenRelationTableStatement<'source>>,
    table_inverses: Vec<HiddenRelationTableStatement<'source>>,
}

enum HiddenLogUpVerifierTables<'a> {
    Single(HiddenLogUpSingleVerifierTables<'a>),
    Parts(HiddenLogUpPartsVerifierTables<'a>),
}

struct HiddenLogUpSingleVerifierTables<'a> {
    query_hidden_tables: Vec<HiddenRelationTableStatement<'a>>,
    table_hidden_tables: Vec<HiddenRelationTableStatement<'a>>,
    query_key: HiddenRelationTableStatement<'a>,
    table_key: HiddenRelationTableStatement<'a>,
    multiplicities: HiddenRelationTableStatement<'a>,
    query_inverses: HiddenRelationTableStatement<'a>,
    table_inverses: HiddenRelationTableStatement<'a>,
}

struct HiddenLogUpPartsVerifierTables<'a> {
    query_hidden_parts: Vec<Vec<HiddenRelationTableStatement<'a>>>,
    table_hidden_parts: Vec<Vec<HiddenRelationTableStatement<'a>>>,
    query_keys: Vec<HiddenRelationTableStatement<'a>>,
    table_keys: Vec<HiddenRelationTableStatement<'a>>,
    multiplicities: Vec<HiddenRelationTableStatement<'a>>,
    query_inverses: Vec<HiddenRelationTableStatement<'a>>,
    table_inverses: Vec<HiddenRelationTableStatement<'a>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HiddenLogUpError {
    EmptyTuple,
    EmptyParts {
        side: HiddenLogUpSide,
    },
    TupleWidth {
        query: usize,
        table: usize,
    },
    InvalidLogicalLength(usize),
    ColumnLength {
        side: HiddenLogUpSide,
        column: usize,
        expected: usize,
        actual: usize,
    },
    SourceValueLength {
        side: HiddenLogUpSide,
        column: usize,
        expected: usize,
        actual: usize,
    },
    PartTupleWidth {
        side: HiddenLogUpSide,
        part: usize,
        expected: usize,
        actual: usize,
    },
    PartColumnLength {
        side: HiddenLogUpSide,
        part: usize,
        column: usize,
        expected: usize,
        actual: usize,
    },
    PartSourceValueLength {
        side: HiddenLogUpSide,
        part: usize,
        column: usize,
        expected: usize,
        actual: usize,
    },
    ZeroCompressionChallenge,
    MissingQueryTuple {
        query_index: usize,
    },
    MultiplicityOverflow {
        table_index: usize,
    },
    SingularDenominator {
        side: HiddenLogUpSide,
        index: usize,
    },
    SingularPartDenominator {
        side: HiddenLogUpSide,
        part: usize,
        index: usize,
    },
    ProofShape,
    Encoding(String),
    Dory(String),
    Relation(HiddenRelationError),
}

impl Display for HiddenLogUpError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for HiddenLogUpError {}

impl From<HiddenRelationError> for HiddenLogUpError {
    fn from(error: HiddenRelationError) -> Self {
        Self::Relation(error)
    }
}

impl HiddenLogUpProverOpeningState<'_> {
    /// Reconstruct the two terminal relation openings without copying table data.
    pub fn relation_openings(
        &self,
    ) -> Result<[HiddenRelationProverOpening<'_>; 2], HiddenLogUpError> {
        let (identity_tables, sum_tables) = match &self.tables {
            HiddenLogUpProverTables::Single(tables) => {
                let mut identity_tables = Vec::new();
                identity_tables.extend(tables.query_hidden_tables.iter().copied());
                identity_tables.push(HiddenRelationTable {
                    values: &tables.query_keys,
                    committed: &tables.committed_query_keys,
                });
                identity_tables.extend(tables.table_hidden_tables.iter().copied());
                identity_tables.push(HiddenRelationTable {
                    values: &tables.table_keys,
                    committed: &tables.committed_table_keys,
                });
                identity_tables.extend([
                    HiddenRelationTable {
                        values: &tables.query_keys,
                        committed: &tables.committed_query_keys,
                    },
                    HiddenRelationTable {
                        values: &tables.query_inverses,
                        committed: &tables.committed_query_inverses,
                    },
                    HiddenRelationTable {
                        values: &tables.table_keys,
                        committed: &tables.committed_table_keys,
                    },
                    HiddenRelationTable {
                        values: &tables.table_inverses,
                        committed: &tables.committed_table_inverses,
                    },
                ]);
                let sum_tables = vec![
                    HiddenRelationTable {
                        values: &tables.query_inverses,
                        committed: &tables.committed_query_inverses,
                    },
                    HiddenRelationTable {
                        values: &tables.multiplicities,
                        committed: &tables.committed_multiplicities,
                    },
                    HiddenRelationTable {
                        values: &tables.table_inverses,
                        committed: &tables.committed_table_inverses,
                    },
                ];
                (identity_tables, sum_tables)
            }
            HiddenLogUpProverTables::Parts(tables) => {
                let mut identity_tables = Vec::new();
                for (part, hidden_tables) in tables.query_hidden_parts.iter().enumerate() {
                    identity_tables.extend(hidden_tables.iter().copied());
                    identity_tables.push(HiddenRelationTable {
                        values: &tables.query_keys[part],
                        committed: &tables.committed_query_keys[part],
                    });
                }
                for (part, hidden_tables) in tables.table_hidden_parts.iter().enumerate() {
                    identity_tables.extend(hidden_tables.iter().copied());
                    identity_tables.push(HiddenRelationTable {
                        values: &tables.table_keys[part],
                        committed: &tables.committed_table_keys[part],
                    });
                }
                for part in 0..tables.query_keys.len() {
                    identity_tables.push(HiddenRelationTable {
                        values: &tables.query_keys[part],
                        committed: &tables.committed_query_keys[part],
                    });
                    identity_tables.push(HiddenRelationTable {
                        values: inverse_part(&tables.all_inverses, part, tables.logical_len),
                        committed: &tables.committed_query_inverses[part],
                    });
                }
                for part in 0..tables.table_keys.len() {
                    identity_tables.push(HiddenRelationTable {
                        values: &tables.table_keys[part],
                        committed: &tables.committed_table_keys[part],
                    });
                    identity_tables.push(HiddenRelationTable {
                        values: inverse_part(
                            &tables.all_inverses,
                            tables.query_keys.len() + part,
                            tables.logical_len,
                        ),
                        committed: &tables.committed_table_inverses[part],
                    });
                }

                let mut sum_tables = Vec::new();
                for part in 0..tables.query_keys.len() {
                    sum_tables.push(HiddenRelationTable {
                        values: inverse_part(&tables.all_inverses, part, tables.logical_len),
                        committed: &tables.committed_query_inverses[part],
                    });
                }
                for part in 0..tables.table_keys.len() {
                    sum_tables.push(HiddenRelationTable {
                        values: &tables.multiplicities[part],
                        committed: &tables.committed_multiplicities[part],
                    });
                    sum_tables.push(HiddenRelationTable {
                        values: inverse_part(
                            &tables.all_inverses,
                            tables.query_keys.len() + part,
                            tables.logical_len,
                        ),
                        committed: &tables.committed_table_inverses[part],
                    });
                }
                (identity_tables, sum_tables)
            }
        };
        Ok([
            self.relation_claims[0]
                .bind_tables(deduplicate_prover_hidden_tables(identity_tables))?,
            self.relation_claims[1].bind_tables(deduplicate_prover_hidden_tables(sum_tables))?,
        ])
    }
}

impl HiddenLogUpProverOpeningState<'_> {
    /// Replace temporary multipart source descriptors with equivalent
    /// longer-lived hidden table views.
    ///
    /// Public columns are intentionally absent because terminal PCS openings
    /// only use hidden tables. This is useful when tuple normalization adds
    /// temporary public tag or zero columns.
    pub fn rebind_parts_hidden_tables<'a>(
        self,
        query_hidden_parts: Vec<Vec<HiddenRelationTable<'a>>>,
        table_hidden_parts: Vec<Vec<HiddenRelationTable<'a>>>,
    ) -> Result<HiddenLogUpProverOpeningState<'a>, HiddenLogUpError> {
        let HiddenLogUpProverTables::Parts(tables) = self.tables else {
            return Err(HiddenLogUpError::ProofShape);
        };
        if !same_prover_hidden_parts(&tables.query_hidden_parts, &query_hidden_parts)
            || !same_prover_hidden_parts(&tables.table_hidden_parts, &table_hidden_parts)
        {
            return Err(HiddenLogUpError::ProofShape);
        }
        let HiddenLogUpPartsProverTables {
            logical_len,
            query_hidden_parts: _,
            table_hidden_parts: _,
            query_keys,
            table_keys,
            multiplicities,
            all_inverses,
            committed_query_keys,
            committed_table_keys,
            committed_multiplicities,
            committed_query_inverses,
            committed_table_inverses,
        } = tables;
        Ok(HiddenLogUpProverOpeningState {
            relation_claims: self.relation_claims,
            tables: HiddenLogUpProverTables::Parts(HiddenLogUpPartsProverTables {
                logical_len,
                query_hidden_parts,
                table_hidden_parts,
                query_keys,
                table_keys,
                multiplicities,
                all_inverses,
                committed_query_keys,
                committed_table_keys,
                committed_multiplicities,
                committed_query_inverses,
                committed_table_inverses,
            }),
        })
    }
}

impl<'a> HiddenLogUpVerifierOpeningState<'a> {
    /// Return the two commitment-only terminal claims in transcript order.
    pub fn relation_openings(
        &self,
    ) -> Result<[HiddenRelationVerifierOpening<'a>; 2], HiddenLogUpError> {
        let (identity_tables, sum_tables) = match &self.tables {
            HiddenLogUpVerifierTables::Single(tables) => {
                let mut identity_tables = tables.query_hidden_tables.clone();
                identity_tables.push(tables.query_key);
                identity_tables.extend(tables.table_hidden_tables.iter().copied());
                identity_tables.push(tables.table_key);
                identity_tables.extend([
                    tables.query_key,
                    tables.query_inverses,
                    tables.table_key,
                    tables.table_inverses,
                ]);
                let sum_tables = vec![
                    tables.query_inverses,
                    tables.multiplicities,
                    tables.table_inverses,
                ];
                (identity_tables, sum_tables)
            }
            HiddenLogUpVerifierTables::Parts(tables) => {
                let mut identity_tables = Vec::new();
                for (part, hidden_tables) in tables.query_hidden_parts.iter().enumerate() {
                    identity_tables.extend(hidden_tables.iter().copied());
                    identity_tables.push(tables.query_keys[part]);
                }
                for (part, hidden_tables) in tables.table_hidden_parts.iter().enumerate() {
                    identity_tables.extend(hidden_tables.iter().copied());
                    identity_tables.push(tables.table_keys[part]);
                }
                for part in 0..tables.query_keys.len() {
                    identity_tables.push(tables.query_keys[part]);
                    identity_tables.push(tables.query_inverses[part]);
                }
                for part in 0..tables.table_keys.len() {
                    identity_tables.push(tables.table_keys[part]);
                    identity_tables.push(tables.table_inverses[part]);
                }
                let mut sum_tables = tables.query_inverses.clone();
                for part in 0..tables.table_keys.len() {
                    sum_tables.push(tables.multiplicities[part]);
                    sum_tables.push(tables.table_inverses[part]);
                }
                (identity_tables, sum_tables)
            }
        };
        Ok([
            self.relation_claims[0]
                .bind_tables(deduplicate_verifier_hidden_tables(identity_tables))?,
            self.relation_claims[1].bind_tables(deduplicate_verifier_hidden_tables(sum_tables))?,
        ])
    }
}

impl HiddenLogUpVerifierOpeningState<'_> {
    /// Replace temporary multipart source descriptors with equivalent
    /// longer-lived hidden commitment statements.
    pub fn rebind_parts_hidden_tables<'a>(
        self,
        proof: &'a HiddenLogUpPartsReductionProof,
        query_hidden_parts: Vec<Vec<HiddenRelationTableStatement<'a>>>,
        table_hidden_parts: Vec<Vec<HiddenRelationTableStatement<'a>>>,
    ) -> Result<HiddenLogUpVerifierOpeningState<'a>, HiddenLogUpError> {
        let HiddenLogUpVerifierTables::Parts(tables) = self.tables else {
            return Err(HiddenLogUpError::ProofShape);
        };
        if !same_verifier_hidden_parts(&tables.query_hidden_parts, &query_hidden_parts)
            || !same_verifier_hidden_parts(&tables.table_hidden_parts, &table_hidden_parts)
        {
            return Err(HiddenLogUpError::ProofShape);
        }
        let logical_len = tables
            .query_keys
            .first()
            .ok_or(HiddenLogUpError::ProofShape)?
            .logical_len;
        let query_keys = auxiliary_matrix_statements(
            &proof.auxiliary_commitments.query_keys,
            logical_len,
            tables.query_keys.len(),
        );
        let table_keys = auxiliary_matrix_statements(
            &proof.auxiliary_commitments.table_keys,
            logical_len,
            tables.table_keys.len(),
        );
        let multiplicities = auxiliary_matrix_statements(
            &proof.auxiliary_commitments.multiplicities,
            logical_len,
            tables.multiplicities.len(),
        );
        let query_inverses = auxiliary_matrix_statements(
            &proof.auxiliary_commitments.query_inverses,
            logical_len,
            tables.query_inverses.len(),
        );
        let table_inverses = auxiliary_matrix_statements(
            &proof.auxiliary_commitments.table_inverses,
            logical_len,
            tables.table_inverses.len(),
        );
        if !same_verifier_tables(&tables.query_keys, &query_keys)
            || !same_verifier_tables(&tables.table_keys, &table_keys)
            || !same_verifier_tables(&tables.multiplicities, &multiplicities)
            || !same_verifier_tables(&tables.query_inverses, &query_inverses)
            || !same_verifier_tables(&tables.table_inverses, &table_inverses)
        {
            return Err(HiddenLogUpError::ProofShape);
        }
        let HiddenLogUpPartsVerifierTables {
            query_hidden_parts: _,
            table_hidden_parts: _,
            query_keys: _,
            table_keys: _,
            multiplicities: _,
            query_inverses: _,
            table_inverses: _,
        } = tables;
        Ok(HiddenLogUpVerifierOpeningState {
            relation_claims: self.relation_claims,
            tables: HiddenLogUpVerifierTables::Parts(HiddenLogUpPartsVerifierTables {
                query_hidden_parts,
                table_hidden_parts,
                query_keys,
                table_keys,
                multiplicities,
                query_inverses,
                table_inverses,
            }),
        })
    }
}

fn same_prover_hidden_parts(
    left: &[Vec<HiddenRelationTable<'_>>],
    right: &[Vec<HiddenRelationTable<'_>>],
) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left_part, right_part)| {
            left_part.len() == right_part.len()
                && left_part.iter().zip(right_part).all(|(left, right)| {
                    left.values.len() == right.values.len()
                        && left.values.as_ptr() == right.values.as_ptr()
                        && std::ptr::eq(left.committed, right.committed)
                })
        })
}

fn same_verifier_hidden_parts(
    left: &[Vec<HiddenRelationTableStatement<'_>>],
    right: &[Vec<HiddenRelationTableStatement<'_>>],
) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left_part, right_part)| {
            left_part.len() == right_part.len()
                && left_part.iter().zip(right_part).all(|(left, right)| {
                    std::ptr::eq(left.commitment, right.commitment)
                        && left.logical_len == right.logical_len
                        && left.matrix == right.matrix
                })
        })
}

fn same_verifier_tables(
    left: &[HiddenRelationTableStatement<'_>],
    right: &[HiddenRelationTableStatement<'_>],
) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.commitment == right.commitment
                && left.logical_len == right.logical_len
                && left.matrix == right.matrix
        })
}

impl HiddenLogUpHeterogeneousProverOpeningState<'_> {
    /// Reconstruct the constant number of native-domain terminal relations.
    pub fn relation_openings(
        &self,
    ) -> Result<Vec<HiddenRelationProverOpening<'_>>, HiddenLogUpError> {
        if self.relation_claims.len() != self.domains.len() {
            return Err(HiddenLogUpError::ProofShape);
        }
        let mut openings = Vec::with_capacity(2 * self.domains.len());
        for (claims, domain) in self.relation_claims.iter().zip(&self.domains) {
            let mut identity_tables = Vec::new();
            for (part, hidden) in domain.query_hidden_parts.iter().enumerate() {
                identity_tables.extend(hidden.iter().copied());
                identity_tables.push(HiddenRelationTable {
                    values: &domain.query_keys[part],
                    committed: &domain.committed_query_keys[part],
                });
            }
            for (part, hidden) in domain.table_hidden_parts.iter().enumerate() {
                identity_tables.extend(hidden.iter().copied());
                identity_tables.push(HiddenRelationTable {
                    values: &domain.table_keys[part],
                    committed: &domain.committed_table_keys[part],
                });
            }
            for part in 0..domain.query_keys.len() {
                identity_tables.push(HiddenRelationTable {
                    values: &domain.query_keys[part],
                    committed: &domain.committed_query_keys[part],
                });
                identity_tables.push(HiddenRelationTable {
                    values: &domain.query_inverses[part],
                    committed: &domain.committed_query_inverses[part],
                });
            }
            for part in 0..domain.table_keys.len() {
                identity_tables.push(HiddenRelationTable {
                    values: &domain.table_keys[part],
                    committed: &domain.committed_table_keys[part],
                });
                identity_tables.push(HiddenRelationTable {
                    values: &domain.table_inverses[part],
                    committed: &domain.committed_table_inverses[part],
                });
            }

            let mut sum_tables = Vec::new();
            for part in 0..domain.query_inverses.len() {
                sum_tables.push(HiddenRelationTable {
                    values: &domain.query_inverses[part],
                    committed: &domain.committed_query_inverses[part],
                });
            }
            for part in 0..domain.table_inverses.len() {
                sum_tables.push(HiddenRelationTable {
                    values: &domain.multiplicities[part],
                    committed: &domain.committed_multiplicities[part],
                });
                sum_tables.push(HiddenRelationTable {
                    values: &domain.table_inverses[part],
                    committed: &domain.committed_table_inverses[part],
                });
            }
            openings
                .push(claims[0].bind_tables(deduplicate_prover_hidden_tables(identity_tables))?);
            openings.push(claims[1].bind_tables(deduplicate_prover_hidden_tables(sum_tables))?);
        }
        Ok(openings)
    }
}

impl<'a> HiddenLogUpHeterogeneousVerifierOpeningState<'a> {
    pub fn relation_openings(
        &self,
    ) -> Result<Vec<HiddenRelationVerifierOpening<'a>>, HiddenLogUpError> {
        Ok(self.relation_openings.clone())
    }
}

/// Produce the native relation-opening batch proof for deferred LogUp states.
///
/// Section 6 should instead forward [`HiddenLogUpProverOpeningState::relation_openings`]
/// to its shared-grid terminal accumulator.
pub fn prove_hidden_logup_openings_batch(
    parameters: &DoryProverParameters,
    states: &[&HiddenLogUpProverOpeningState<'_>],
    rng: &mut impl RngCore,
) -> Result<HiddenRelationOpeningBatchProof, HiddenLogUpError> {
    if states.is_empty() {
        return Err(HiddenLogUpError::ProofShape);
    }
    let mut pending = Vec::with_capacity(2 * states.len());
    for state in states {
        pending.extend(state.relation_openings()?);
    }
    Ok(prove_hidden_relation_openings_batch(
        parameters, &pending, rng,
    )?)
}

/// Verify the native relation-opening batch proof for deferred LogUp states.
///
/// Section 6 should instead forward [`HiddenLogUpVerifierOpeningState::relation_openings`]
/// to its shared-grid terminal accumulator.
pub fn verify_hidden_logup_openings_batch(
    parameters: &DoryVerifierParameters,
    states: &[&HiddenLogUpVerifierOpeningState<'_>],
    proof: &HiddenRelationOpeningBatchProof,
) -> Result<(), HiddenLogUpError> {
    if states.is_empty() {
        return Err(HiddenLogUpError::ProofShape);
    }
    let mut pending = Vec::with_capacity(2 * states.len());
    for state in states {
        pending.extend(state.relation_openings()?);
    }
    Ok(verify_hidden_relation_openings_batch(
        parameters, &pending, proof,
    )?)
}

/// Prove a tuple lookup. Query and table columns must use the same power-of-two
/// cover. Padding is therefore an ordinary tuple chosen by the caller, typically
/// a fixed sentinel. A row identifier is not a special protocol input: add it as
/// an ordinary tuple column whenever the lookup must be row-local.
pub fn prove_hidden_logup(
    label: &[u8],
    parameters: &DoryProverParameters,
    query_columns: &[HiddenRelationTable<'_>],
    table_columns: &[HiddenRelationTable<'_>],
    rng: &mut impl RngCore,
) -> Result<HiddenLogUpProof, HiddenLogUpError> {
    let query_columns = query_columns
        .iter()
        .map(|column| {
            MixedLogUpColumn::Hidden(HiddenRelationTable {
                values: column.values,
                committed: column.committed,
            })
        })
        .collect::<Vec<_>>();
    let table_columns = table_columns
        .iter()
        .map(|column| {
            MixedLogUpColumn::Hidden(HiddenRelationTable {
                values: column.values,
                committed: column.committed,
            })
        })
        .collect::<Vec<_>>();
    prove_mixed_hidden_logup(label, parameters, &query_columns, &table_columns, rng)
}

/// Reduce a hidden tuple lookup while deferring all terminal Dory openings.
pub fn prove_hidden_logup_deferred<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    query_columns: &[HiddenRelationTable<'a>],
    table_columns: &[HiddenRelationTable<'a>],
    rng: &mut impl RngCore,
) -> Result<(HiddenLogUpReductionProof, HiddenLogUpProverOpeningState<'a>), HiddenLogUpError> {
    let query_columns = query_columns
        .iter()
        .copied()
        .map(MixedLogUpColumn::Hidden)
        .collect::<Vec<_>>();
    let table_columns = table_columns
        .iter()
        .copied()
        .map(MixedLogUpColumn::Hidden)
        .collect::<Vec<_>>();
    prove_mixed_hidden_logup_deferred(label, parameters, &query_columns, &table_columns, rng)
}

/// Prove a tuple lookup whose source columns may independently be hidden or
/// verifier-known. Source columns are bound before tuple compression, key and
/// multiplicity commitments are bound before beta, and all denominators are
/// inverted in one batch.
pub fn prove_mixed_hidden_logup(
    label: &[u8],
    parameters: &DoryProverParameters,
    query_columns: &[MixedLogUpColumn<'_>],
    table_columns: &[MixedLogUpColumn<'_>],
    rng: &mut impl RngCore,
) -> Result<HiddenLogUpProof, HiddenLogUpError> {
    let (reduction, pending) =
        prove_mixed_hidden_logup_deferred(label, parameters, query_columns, table_columns, rng)?;
    let relation_opening = prove_hidden_logup_openings_batch(parameters, &[&pending], rng)?;
    Ok(HiddenLogUpProof {
        auxiliary_commitments: reduction.auxiliary_commitments,
        identity_reduction: reduction.identity_reduction,
        sum_reduction: reduction.sum_reduction,
        relation_opening,
    })
}

/// Reduce a mixed hidden/public tuple lookup without opening any commitment.
pub fn prove_mixed_hidden_logup_deferred<'a>(
    label: &[u8],
    parameters: &DoryProverParameters,
    query_columns: &[MixedLogUpColumn<'a>],
    table_columns: &[MixedLogUpColumn<'a>],
    rng: &mut impl RngCore,
) -> Result<(HiddenLogUpReductionProof, HiddenLogUpProverOpeningState<'a>), HiddenLogUpError> {
    let logical_len = validate_mixed_prover_columns(query_columns, table_columns)?;
    let query_statements = prover_column_statements(query_columns);
    let table_statements = prover_column_statements(table_columns);

    let (mut transcript, compression_challenge) = source_transcript_and_challenge_mixed(
        label,
        &query_statements,
        &table_statements,
        logical_len,
    )?;
    let query_slices = query_columns
        .iter()
        .map(mixed_prover_values)
        .collect::<Result<Vec<_>, _>>()?;
    let table_slices = table_columns
        .iter()
        .map(mixed_prover_values)
        .collect::<Result<Vec<_>, _>>()?;
    let query_keys = compress_tuple_columns(&query_slices, compression_challenge, logical_len);
    let table_keys = compress_tuple_columns(&table_slices, compression_challenge, logical_len);
    let multiplicities = compute_multiplicities(&query_keys, &table_keys)?;

    let committed_query_keys = commit_auxiliary(parameters, &query_keys)?;
    let committed_table_keys = commit_auxiliary(parameters, &table_keys)?;
    let committed_multiplicities = commit_auxiliary(parameters, &multiplicities)?;
    let denominator_challenge = append_pre_beta_commitments_and_challenge(
        &mut transcript,
        logical_len,
        &committed_query_keys.commitment,
        &committed_table_keys.commitment,
        &committed_multiplicities.commitment,
    );
    let (query_inverses, table_inverses) =
        batch_inverse_denominators(&query_keys, &table_keys, denominator_challenge)?;
    let committed_query_inverses = commit_auxiliary(parameters, &query_inverses)?;
    let committed_table_inverses = commit_auxiliary(parameters, &table_inverses)?;

    let (query_hidden, query_public, query_expression) = prover_key_relation_inputs(
        query_columns,
        &query_keys,
        &committed_query_keys,
        compression_challenge,
    );
    let (table_hidden, table_public, table_expression) = prover_key_relation_inputs(
        table_columns,
        &table_keys,
        &committed_table_keys,
        compression_challenge,
    );
    let inverse_expression = inverse_expression(denominator_challenge);
    let query_inverse_tables = [
        HiddenRelationTable {
            values: &query_keys,
            committed: &committed_query_keys,
        },
        HiddenRelationTable {
            values: &query_inverses,
            committed: &committed_query_inverses,
        },
    ];
    let table_inverse_tables = [
        HiddenRelationTable {
            values: &table_keys,
            committed: &committed_table_keys,
        },
        HiddenRelationTable {
            values: &table_inverses,
            committed: &committed_table_inverses,
        },
    ];
    let sum_balance_tables = [
        HiddenRelationTable {
            values: &query_inverses,
            committed: &committed_query_inverses,
        },
        HiddenRelationTable {
            values: &multiplicities,
            committed: &committed_multiplicities,
        },
        HiddenRelationTable {
            values: &table_inverses,
            committed: &committed_table_inverses,
        },
    ];
    let sum_expression = sum_balance_expression();
    let identity_items = [
        HiddenRelationBatchProverItem {
            tables: &query_hidden,
            public_tables: &query_public,
            expression: &query_expression,
        },
        HiddenRelationBatchProverItem {
            tables: &table_hidden,
            public_tables: &table_public,
            expression: &table_expression,
        },
        HiddenRelationBatchProverItem {
            tables: &query_inverse_tables,
            public_tables: &[],
            expression: &inverse_expression,
        },
        HiddenRelationBatchProverItem {
            tables: &table_inverse_tables,
            public_tables: &[],
            expression: &inverse_expression,
        },
    ];
    let (identity_reduction, identity_pending) = prove_hidden_relations_batch_deferred(
        &relation_label(label, b"identity-batch"),
        parameters,
        &identity_items,
        rng,
    )?;
    let sum_items = [HiddenRelationBatchProverItem {
        tables: &sum_balance_tables,
        public_tables: &[],
        expression: &sum_expression,
    }];
    let (sum_reduction, sum_pending) = prove_hidden_sum_relations_batch_deferred(
        &relation_label(label, b"sum-batch"),
        parameters,
        &sum_items,
        rng,
    )?;

    let reduction = HiddenLogUpReductionProof {
        auxiliary_commitments: HiddenLogUpAuxCommitments {
            query_keys: committed_query_keys.commitment.clone(),
            table_keys: committed_table_keys.commitment.clone(),
            multiplicities: committed_multiplicities.commitment.clone(),
            query_inverses: committed_query_inverses.commitment.clone(),
            table_inverses: committed_table_inverses.commitment.clone(),
        },
        identity_reduction,
        sum_reduction,
    };
    let pending = HiddenLogUpProverOpeningState {
        relation_claims: [identity_pending.into_claims(), sum_pending.into_claims()],
        tables: HiddenLogUpProverTables::Single(HiddenLogUpSingleProverTables {
            query_hidden_tables: hidden_prover_tables(query_columns),
            table_hidden_tables: hidden_prover_tables(table_columns),
            query_keys,
            table_keys,
            multiplicities,
            query_inverses,
            table_inverses,
            committed_query_keys,
            committed_table_keys,
            committed_multiplicities,
            committed_query_inverses,
            committed_table_inverses,
        }),
    };
    Ok((reduction, pending))
}

/// Verify a hidden tuple lookup from source commitment metadata and the proof's
/// auxiliary commitments. No source tuple or auxiliary witness is provided.
pub fn verify_hidden_logup(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    query_columns: &[HiddenRelationTableStatement<'_>],
    table_columns: &[HiddenRelationTableStatement<'_>],
    proof: &HiddenLogUpProof,
) -> Result<(), HiddenLogUpError> {
    let query_columns = query_columns
        .iter()
        .copied()
        .map(MixedLogUpColumnStatement::Hidden)
        .collect::<Vec<_>>();
    let table_columns = table_columns
        .iter()
        .copied()
        .map(MixedLogUpColumnStatement::Hidden)
        .collect::<Vec<_>>();
    verify_mixed_hidden_logup(label, parameters, &query_columns, &table_columns, proof)
}

/// Verify a hidden LogUp reduction and return commitment-only opening claims.
pub fn verify_hidden_logup_deferred<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    query_columns: &[HiddenRelationTableStatement<'a>],
    table_columns: &[HiddenRelationTableStatement<'a>],
    proof: &'a HiddenLogUpReductionProof,
) -> Result<HiddenLogUpVerifierOpeningState<'a>, HiddenLogUpError> {
    let query_columns = query_columns
        .iter()
        .copied()
        .map(MixedLogUpColumnStatement::Hidden)
        .collect::<Vec<_>>();
    let table_columns = table_columns
        .iter()
        .copied()
        .map(MixedLogUpColumnStatement::Hidden)
        .collect::<Vec<_>>();
    verify_mixed_hidden_logup_deferred(label, parameters, &query_columns, &table_columns, proof)
}

/// Verify a tuple lookup with an arbitrary hidden/public source-column layout.
/// Public values are statement data, not proof data, and their MLE evaluations
/// are recomputed by the hidden-relation verifier.
pub fn verify_mixed_hidden_logup(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    query_columns: &[MixedLogUpColumnStatement<'_>],
    table_columns: &[MixedLogUpColumnStatement<'_>],
    proof: &HiddenLogUpProof,
) -> Result<(), HiddenLogUpError> {
    let reduction = HiddenLogUpReductionProof {
        auxiliary_commitments: proof.auxiliary_commitments.clone(),
        identity_reduction: proof.identity_reduction.clone(),
        sum_reduction: proof.sum_reduction.clone(),
    };
    let pending = verify_mixed_hidden_logup_deferred(
        label,
        parameters,
        query_columns,
        table_columns,
        &reduction,
    )?;
    verify_hidden_logup_openings_batch(parameters, &[&pending], &proof.relation_opening)
}

/// Verify a mixed LogUp reduction without reading any witness or PCS opening.
pub fn verify_mixed_hidden_logup_deferred<'a>(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    query_columns: &[MixedLogUpColumnStatement<'a>],
    table_columns: &[MixedLogUpColumnStatement<'a>],
    proof: &'a HiddenLogUpReductionProof,
) -> Result<HiddenLogUpVerifierOpeningState<'a>, HiddenLogUpError> {
    let logical_len = validate_mixed_statement_columns(query_columns, table_columns)?;
    let (mut transcript, compression_challenge) =
        source_transcript_and_challenge_mixed(label, query_columns, table_columns, logical_len)?;
    let denominator_challenge = append_pre_beta_commitments_and_challenge(
        &mut transcript,
        logical_len,
        &proof.auxiliary_commitments.query_keys,
        &proof.auxiliary_commitments.table_keys,
        &proof.auxiliary_commitments.multiplicities,
    );

    let query_key_statement =
        auxiliary_statement(&proof.auxiliary_commitments.query_keys, logical_len);
    let table_key_statement =
        auxiliary_statement(&proof.auxiliary_commitments.table_keys, logical_len);
    let multiplicity_statement =
        auxiliary_statement(&proof.auxiliary_commitments.multiplicities, logical_len);
    let query_inverse_statement =
        auxiliary_statement(&proof.auxiliary_commitments.query_inverses, logical_len);
    let table_inverse_statement =
        auxiliary_statement(&proof.auxiliary_commitments.table_inverses, logical_len);

    let (query_hidden, query_public, query_expression) =
        verifier_key_relation_inputs(query_columns, query_key_statement, compression_challenge);
    let (table_hidden, table_public, table_expression) =
        verifier_key_relation_inputs(table_columns, table_key_statement, compression_challenge);
    let inverse_expression = inverse_expression(denominator_challenge);
    let query_inverse_tables = [query_key_statement, query_inverse_statement];
    let table_inverse_tables = [table_key_statement, table_inverse_statement];
    let identity_items = [
        HiddenRelationBatchVerifierItem {
            tables: &query_hidden,
            public_tables: &query_public,
            expression: &query_expression,
        },
        HiddenRelationBatchVerifierItem {
            tables: &table_hidden,
            public_tables: &table_public,
            expression: &table_expression,
        },
        HiddenRelationBatchVerifierItem {
            tables: &query_inverse_tables,
            public_tables: &[],
            expression: &inverse_expression,
        },
        HiddenRelationBatchVerifierItem {
            tables: &table_inverse_tables,
            public_tables: &[],
            expression: &inverse_expression,
        },
    ];
    let identity_pending = verify_hidden_relations_batch_deferred(
        &relation_label(label, b"identity-batch"),
        parameters,
        &identity_items,
        &proof.identity_reduction,
    )?;
    let sum_tables = [
        query_inverse_statement,
        multiplicity_statement,
        table_inverse_statement,
    ];
    let sum_expression = sum_balance_expression();
    let sum_items = [HiddenRelationBatchVerifierItem {
        tables: &sum_tables,
        public_tables: &[],
        expression: &sum_expression,
    }];
    let sum_pending = verify_hidden_sum_relations_batch_deferred(
        &relation_label(label, b"sum-batch"),
        parameters,
        &sum_items,
        &proof.sum_reduction,
    )?;

    let relation_claims = [identity_pending.into_claims(), sum_pending.into_claims()];
    Ok(HiddenLogUpVerifierOpeningState {
        relation_claims,
        tables: HiddenLogUpVerifierTables::Single(HiddenLogUpSingleVerifierTables {
            query_hidden_tables: hidden_statement_tables(query_columns),
            table_hidden_tables: hidden_statement_tables(table_columns),
            query_key: query_key_statement,
            table_key: table_key_statement,
            multiplicities: multiplicity_statement,
            query_inverses: query_inverse_statement,
            table_inverses: table_inverse_statement,
        }),
    })
}

fn inverse_part(values: &[ArkFr], part: usize, logical_len: usize) -> &[ArkFr] {
    &values[part * logical_len..(part + 1) * logical_len]
}

fn parts_sum_balance_expression(
    query_part_count: usize,
    table_part_count: usize,
) -> RelationExpression {
    let query_sum = (0..query_part_count)
        .fold(RelationExpression::constant(ArkFr::zero()), |sum, index| {
            sum.add(RelationExpression::table(index))
        });
    (0..table_part_count).fold(query_sum, |balance, part| {
        let multiplicity = query_part_count + 2 * part;
        balance.sub(
            RelationExpression::table(multiplicity)
                .mul(RelationExpression::table(multiplicity + 1)),
        )
    })
}

fn batched_inverse_expression(
    part_count: usize,
    beta: ArkFr,
    batch_challenge: ArkFr,
) -> RelationExpression {
    let mut expression = RelationExpression::constant(ArkFr::zero());
    let mut coefficient = ArkFr::one();
    for part in 0..part_count {
        let key = RelationExpression::table(2 * part);
        let inverse = RelationExpression::table(2 * part + 1);
        let equation = inverse
            .mul(RelationExpression::constant(beta).add(key))
            .sub(RelationExpression::constant(ArkFr::one()));
        expression = expression.add(RelationExpression::constant(coefficient).mul(equation));
        coefficient *= batch_challenge;
    }
    expression
}

fn interleave_statements<'a>(
    left: &[HiddenRelationTableStatement<'a>],
    right: &[HiddenRelationTableStatement<'a>],
) -> Vec<HiddenRelationTableStatement<'a>> {
    left.iter()
        .zip(right)
        .flat_map(|(left, right)| [*left, *right])
        .collect()
}

fn validate_mixed_prover_columns(
    query_columns: &[MixedLogUpColumn<'_>],
    table_columns: &[MixedLogUpColumn<'_>],
) -> Result<usize, HiddenLogUpError> {
    let query_statements = prover_column_statements(query_columns);
    let table_statements = prover_column_statements(table_columns);
    let logical_len = validate_mixed_statement_columns(&query_statements, &table_statements)?;
    for (side, columns) in [
        (HiddenLogUpSide::Query, query_columns),
        (HiddenLogUpSide::Table, table_columns),
    ] {
        for (column, source) in columns.iter().enumerate() {
            if let MixedLogUpColumn::Hidden(source) = source {
                if source.values.len() != logical_len {
                    return Err(HiddenLogUpError::SourceValueLength {
                        side,
                        column,
                        expected: logical_len,
                        actual: source.values.len(),
                    });
                }
            }
        }
    }
    Ok(logical_len)
}

fn validate_mixed_statement_columns(
    query_columns: &[MixedLogUpColumnStatement<'_>],
    table_columns: &[MixedLogUpColumnStatement<'_>],
) -> Result<usize, HiddenLogUpError> {
    if query_columns.is_empty() || table_columns.is_empty() {
        return Err(HiddenLogUpError::EmptyTuple);
    }
    if query_columns.len() != table_columns.len() {
        return Err(HiddenLogUpError::TupleWidth {
            query: query_columns.len(),
            table: table_columns.len(),
        });
    }
    let logical_len = mixed_statement_len(&query_columns[0]);
    if logical_len < 2 || !logical_len.is_power_of_two() {
        return Err(HiddenLogUpError::InvalidLogicalLength(logical_len));
    }
    for (side, columns) in [
        (HiddenLogUpSide::Query, query_columns),
        (HiddenLogUpSide::Table, table_columns),
    ] {
        for (column, statement) in columns.iter().enumerate() {
            let actual = mixed_statement_len(statement);
            if actual != logical_len {
                return Err(HiddenLogUpError::ColumnLength {
                    side,
                    column,
                    expected: logical_len,
                    actual,
                });
            }
        }
    }
    Ok(logical_len)
}

fn mixed_prover_values<'a>(column: &MixedLogUpColumn<'a>) -> Result<&'a [ArkFr], HiddenLogUpError> {
    match column {
        MixedLogUpColumn::Hidden(column) => Ok(column.values),
        MixedLogUpColumn::Public(column) => match column {
            PublicRelationTable::Dense(values) => Ok(values),
            PublicRelationTable::Structured { values, .. } => values.ok_or_else(|| {
                HiddenLogUpError::Encoding(
                    "structured public column is missing prover entries".to_owned(),
                )
            }),
        },
    }
}

fn hidden_prover_tables<'a>(columns: &[MixedLogUpColumn<'a>]) -> Vec<HiddenRelationTable<'a>> {
    columns
        .iter()
        .filter_map(|column| match column {
            MixedLogUpColumn::Hidden(table) => Some(*table),
            MixedLogUpColumn::Public(_) => None,
        })
        .collect()
}

fn hidden_statement_tables<'a>(
    columns: &[MixedLogUpColumnStatement<'a>],
) -> Vec<HiddenRelationTableStatement<'a>> {
    columns
        .iter()
        .filter_map(|column| match column {
            MixedLogUpColumnStatement::Hidden(table) => Some(*table),
            MixedLogUpColumnStatement::Public(_) => None,
        })
        .collect()
}

fn prover_column_statements<'a>(
    columns: &[MixedLogUpColumn<'a>],
) -> Vec<MixedLogUpColumnStatement<'a>> {
    columns
        .iter()
        .map(|column| match column {
            MixedLogUpColumn::Hidden(column) => MixedLogUpColumnStatement::Hidden(
                HiddenRelationTableStatement::from(column.committed),
            ),
            MixedLogUpColumn::Public(column) => MixedLogUpColumnStatement::Public(*column),
        })
        .collect()
}

fn mixed_statement_len(column: &MixedLogUpColumnStatement<'_>) -> usize {
    match column {
        MixedLogUpColumnStatement::Hidden(column) => column.logical_len,
        MixedLogUpColumnStatement::Public(column) => column.logical_len(),
    }
}

#[cfg(test)]
fn source_transcript_and_challenge(
    label: &[u8],
    query_columns: &[HiddenRelationTableStatement<'_>],
    table_columns: &[HiddenRelationTableStatement<'_>],
    logical_len: usize,
) -> Result<(Blake2bTranscript<JoltFr>, ArkFr), HiddenLogUpError> {
    let query_columns = query_columns
        .iter()
        .copied()
        .map(MixedLogUpColumnStatement::Hidden)
        .collect::<Vec<_>>();
    let table_columns = table_columns
        .iter()
        .copied()
        .map(MixedLogUpColumnStatement::Hidden)
        .collect::<Vec<_>>();
    source_transcript_and_challenge_mixed(label, &query_columns, &table_columns, logical_len)
}

fn source_transcript_and_challenge_mixed(
    label: &[u8],
    query_columns: &[MixedLogUpColumnStatement<'_>],
    table_columns: &[MixedLogUpColumnStatement<'_>],
    logical_len: usize,
) -> Result<(Blake2bTranscript<JoltFr>, ArkFr), HiddenLogUpError> {
    let mut transcript = Blake2bTranscript::<JoltFr>::new(LOGUP_TRANSCRIPT_DOMAIN);
    transcript.append(&Label(b"lu_sources"));
    transcript.append(&LabelWithCount(b"lu_label", label.len() as u64));
    transcript.append_bytes(label);
    transcript.append_labeled(b"lu_len", &U64Word(logical_len as u64));
    transcript.append(&LabelWithCount(
        b"lu_query_cols",
        query_columns.len() as u64,
    ));
    for statement in query_columns {
        append_source_column(&mut transcript, HiddenLogUpSide::Query, statement)?;
    }
    transcript.append(&LabelWithCount(
        b"lu_table_cols",
        table_columns.len() as u64,
    ));
    for statement in table_columns {
        append_source_column(&mut transcript, HiddenLogUpSide::Table, statement)?;
    }
    let challenge = ArkFr::from(transcript.challenge());
    if challenge.is_zero() {
        return Err(HiddenLogUpError::ZeroCompressionChallenge);
    }
    Ok((transcript, challenge))
}

fn append_source_column(
    transcript: &mut Blake2bTranscript<JoltFr>,
    side: HiddenLogUpSide,
    statement: &MixedLogUpColumnStatement<'_>,
) -> Result<(), HiddenLogUpError> {
    match (side, statement) {
        (HiddenLogUpSide::Query, MixedLogUpColumnStatement::Hidden(statement)) => {
            transcript.append_labeled(b"lu_query_com", statement.commitment);
            transcript.append_labeled(b"lu_query_len", &U64Word(statement.logical_len as u64));
        }
        (HiddenLogUpSide::Table, MixedLogUpColumnStatement::Hidden(statement)) => {
            transcript.append_labeled(b"lu_table_com", statement.commitment);
            transcript.append_labeled(b"lu_table_len", &U64Word(statement.logical_len as u64));
        }
        (HiddenLogUpSide::Query, MixedLogUpColumnStatement::Public(statement)) => {
            let digest = statement
                .transcript_digest()
                .map_err(HiddenLogUpError::Relation)?;
            transcript.append(&LabelWithCount(b"lu_query_pub", digest.len() as u64));
            transcript.append_bytes(&digest);
            transcript.append_labeled(
                b"lu_query_pub_len",
                &U64Word(statement.logical_len() as u64),
            );
        }
        (HiddenLogUpSide::Table, MixedLogUpColumnStatement::Public(statement)) => {
            let digest = statement
                .transcript_digest()
                .map_err(HiddenLogUpError::Relation)?;
            transcript.append(&LabelWithCount(b"lu_table_pub", digest.len() as u64));
            transcript.append_bytes(&digest);
            transcript.append_labeled(
                b"lu_table_pub_len",
                &U64Word(statement.logical_len() as u64),
            );
        }
    }
    Ok(())
}

fn prover_key_relation_inputs<'source, 'output>(
    columns: &[MixedLogUpColumn<'source>],
    key_values: &'output [ArkFr],
    committed_key: &'output CommittedDoryFieldVector,
    challenge: ArkFr,
) -> (
    Vec<HiddenRelationTable<'output>>,
    Vec<PublicRelationTable<'output>>,
    RelationExpression,
)
where
    'source: 'output,
{
    let mut hidden = columns
        .iter()
        .filter_map(|column| match column {
            MixedLogUpColumn::Hidden(column) => Some(HiddenRelationTable {
                values: column.values,
                committed: column.committed,
            }),
            MixedLogUpColumn::Public(_) => None,
        })
        .collect::<Vec<_>>();
    hidden.push(HiddenRelationTable {
        values: key_values,
        committed: committed_key,
    });
    let public = columns
        .iter()
        .filter_map(|column| match column {
            MixedLogUpColumn::Hidden(_) => None,
            MixedLogUpColumn::Public(column) => Some(*column),
        })
        .collect::<Vec<_>>();
    let expression = mixed_key_zero_expression(
        columns
            .iter()
            .map(|column| matches!(column, MixedLogUpColumn::Hidden(_))),
        challenge,
    );
    (hidden, public, expression)
}

fn verifier_key_relation_inputs<'a>(
    columns: &[MixedLogUpColumnStatement<'a>],
    key_statement: HiddenRelationTableStatement<'a>,
    challenge: ArkFr,
) -> (
    Vec<HiddenRelationTableStatement<'a>>,
    Vec<PublicRelationTable<'a>>,
    RelationExpression,
) {
    let mut hidden = columns
        .iter()
        .filter_map(|column| match column {
            MixedLogUpColumnStatement::Hidden(column) => Some(*column),
            MixedLogUpColumnStatement::Public(_) => None,
        })
        .collect::<Vec<_>>();
    hidden.push(key_statement);
    let public = columns
        .iter()
        .filter_map(|column| match column {
            MixedLogUpColumnStatement::Hidden(_) => None,
            MixedLogUpColumnStatement::Public(column) => Some(*column),
        })
        .collect::<Vec<_>>();
    let expression = mixed_key_zero_expression(
        columns
            .iter()
            .map(|column| matches!(column, MixedLogUpColumnStatement::Hidden(_))),
        challenge,
    );
    (hidden, public, expression)
}

fn mixed_key_zero_expression(
    hidden_positions: impl IntoIterator<Item = bool>,
    challenge: ArkFr,
) -> RelationExpression {
    let hidden_positions = hidden_positions.into_iter().collect::<Vec<_>>();
    let hidden_count = hidden_positions.iter().filter(|&&hidden| hidden).count();
    let mut hidden_index = 0;
    let mut public_index = 0;
    let mut coefficient = ArkFr::one();
    let compressed = hidden_positions.into_iter().fold(
        RelationExpression::constant(ArkFr::zero()),
        |sum, hidden| {
            let table_index = if hidden {
                let index = hidden_index;
                hidden_index += 1;
                index
            } else {
                let index = hidden_count + 1 + public_index;
                public_index += 1;
                index
            };
            let term = RelationExpression::constant(coefficient)
                .mul(RelationExpression::table(table_index));
            coefficient *= challenge;
            sum.add(term)
        },
    );
    RelationExpression::table(hidden_count).sub(compressed)
}

fn append_pre_beta_commitments_and_challenge(
    transcript: &mut Blake2bTranscript<JoltFr>,
    logical_len: usize,
    query_keys: &DoryCommitment,
    table_keys: &DoryCommitment,
    multiplicities: &DoryCommitment,
) -> ArkFr {
    transcript.append(&Label(b"lu_pre_beta"));
    transcript.append_labeled(b"lu_query_keys", query_keys);
    transcript.append_labeled(b"lu_table_keys", table_keys);
    transcript.append_labeled(b"lu_mult", multiplicities);
    transcript.append_labeled(b"lu_aux_len", &U64Word(logical_len as u64));
    ArkFr::from(transcript.challenge())
}

fn compression_coefficients(tuple_width: usize, challenge: ArkFr) -> Vec<ArkFr> {
    let mut power = ArkFr::one();
    (0..tuple_width)
        .map(|_| {
            let coefficient = power;
            power *= challenge;
            coefficient
        })
        .collect()
}

fn compress_tuple_columns(
    columns: &[&[ArkFr]],
    challenge: ArkFr,
    logical_len: usize,
) -> Vec<ArkFr> {
    let coefficients = compression_coefficients(columns.len(), challenge);
    (0..logical_len)
        .into_par_iter()
        .map(|index| {
            columns
                .iter()
                .zip(&coefficients)
                .map(|(column, coefficient)| column[index] * coefficient)
                .sum()
        })
        .collect()
}

fn compute_multiplicities(
    query_keys: &[ArkFr],
    table_keys: &[ArkFr],
) -> Result<Vec<ArkFr>, HiddenLogUpError> {
    let mut first_table_position = HashMap::with_capacity(table_keys.len());
    for (index, key) in table_keys.iter().copied().enumerate() {
        first_table_position.entry(key).or_insert(index);
    }
    let mut counts = vec![0_u64; table_keys.len()];
    for (query_index, key) in query_keys.iter().enumerate() {
        let Some(&table_index) = first_table_position.get(key) else {
            return Err(HiddenLogUpError::MissingQueryTuple { query_index });
        };
        counts[table_index] = counts[table_index]
            .checked_add(1)
            .ok_or(HiddenLogUpError::MultiplicityOverflow { table_index })?;
    }
    Ok(counts.into_iter().map(ArkFr::from).collect())
}

fn batch_inverse_denominators(
    query_keys: &[ArkFr],
    table_keys: &[ArkFr],
    beta: ArkFr,
) -> Result<(Vec<ArkFr>, Vec<ArkFr>), HiddenLogUpError> {
    let mut denominators = query_keys
        .iter()
        .chain(table_keys)
        .map(|key| beta + key)
        .collect::<Vec<_>>();
    for (index, denominator) in denominators.iter().enumerate() {
        if denominator.is_zero() {
            let (side, local_index) = if index < query_keys.len() {
                (HiddenLogUpSide::Query, index)
            } else {
                (HiddenLogUpSide::Table, index - query_keys.len())
            };
            return Err(HiddenLogUpError::SingularDenominator {
                side,
                index: local_index,
            });
        }
    }
    batch_inversion(&mut denominators);
    let table_inverses = denominators.split_off(query_keys.len());
    Ok((denominators, table_inverses))
}

fn inverse_expression(beta: ArkFr) -> RelationExpression {
    RelationExpression::table(1)
        .mul(RelationExpression::constant(beta).add(RelationExpression::table(0)))
        .sub(RelationExpression::constant(ArkFr::one()))
}

fn sum_balance_expression() -> RelationExpression {
    RelationExpression::table(0).sub(RelationExpression::table(1).mul(RelationExpression::table(2)))
}

fn commit_auxiliary(
    parameters: &DoryProverParameters,
    values: &[ArkFr],
) -> Result<CommittedDoryFieldVector, HiddenLogUpError> {
    commit_field_vector_zk(parameters, values)
        .map_err(|error| HiddenLogUpError::Dory(error.to_string()))
}

fn commit_auxiliary_matrix(
    parameters: &DoryProverParameters,
    grid: Option<&Section6DoryGrid>,
    columns: &[Vec<ArkFr>],
) -> Result<Vec<CommittedDoryFieldVector>, HiddenLogUpError> {
    let columns = columns.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let padded_cols = columns.len().next_power_of_two();
    match grid {
        Some(grid) => {
            commit_section6_field_matrix_columns_on_grid_zk(parameters, grid, &columns, padded_cols)
                .map_err(|error| HiddenLogUpError::Dory(error.to_string()))
        }
        None => commit_field_matrix_column_slices_zk(parameters, &columns, padded_cols)
            .map_err(|error| HiddenLogUpError::Dory(error.to_string())),
    }
}

fn commit_inverse_matrix(
    parameters: &DoryProverParameters,
    grid: Option<&Section6DoryGrid>,
    values: &[ArkFr],
    first_part: usize,
    part_count: usize,
    logical_len: usize,
) -> Result<Vec<CommittedDoryFieldVector>, HiddenLogUpError> {
    let columns = (0..part_count)
        .map(|part| inverse_part(values, first_part + part, logical_len))
        .collect::<Vec<_>>();
    let padded_cols = part_count.next_power_of_two();
    match grid {
        Some(grid) => {
            commit_section6_field_matrix_columns_on_grid_zk(parameters, grid, &columns, padded_cols)
                .map_err(|error| HiddenLogUpError::Dory(error.to_string()))
        }
        None => commit_field_matrix_column_slices_zk(parameters, &columns, padded_cols)
            .map_err(|error| HiddenLogUpError::Dory(error.to_string())),
    }
}

fn validate_part_matrices_fit_grid(
    logical_len: usize,
    query_part_count: usize,
    table_part_count: usize,
    grid: &Section6DoryGrid,
) -> Result<(), HiddenLogUpError> {
    let padded_parts = query_part_count
        .next_power_of_two()
        .max(table_part_count.next_power_of_two());
    let matrix_len = logical_len
        .checked_mul(padded_parts)
        .ok_or(HiddenLogUpError::ProofShape)?;
    if matrix_len > grid.logical_len() {
        return Err(HiddenLogUpError::ProofShape);
    }
    Ok(())
}

fn auxiliary_matrix_statements<'a>(
    commitment: &'a DoryCommitment,
    logical_len: usize,
    part_count: usize,
) -> Vec<HiddenRelationTableStatement<'a>> {
    (0..part_count)
        .map(|part| {
            HiddenRelationTableStatement::matrix_column(
                commitment,
                logical_len,
                part_count,
                part_count.next_power_of_two(),
                part,
            )
        })
        .collect()
}

fn auxiliary_statement<'a>(
    commitment: &'a DoryCommitment,
    logical_len: usize,
) -> HiddenRelationTableStatement<'a> {
    HiddenRelationTableStatement::vector(commitment, logical_len)
}

fn relation_label(instance_label: &[u8], phase: &[u8]) -> Vec<u8> {
    let mut label =
        Vec::with_capacity(LOGUP_RELATION_DOMAIN.len() + 16 + instance_label.len() + phase.len());
    label.extend_from_slice(LOGUP_RELATION_DOMAIN);
    label.extend_from_slice(&(instance_label.len() as u64).to_le_bytes());
    label.extend_from_slice(instance_label);
    label.extend_from_slice(&(phase.len() as u64).to_le_bytes());
    label.extend_from_slice(phase);
    label
}

#[cfg(test)]
mod tests;
