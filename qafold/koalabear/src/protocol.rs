#[cfg(feature = "section6")]
#[path = "../../section6/protocol.rs"]
pub mod section6;
use crate::{
    Result, check,
    eo::{self, EoProof},
    field::*,
    layout::{Layout, Shape},
    tbv::{self, Claim},
    transcript::Transcript,
};
use bincode::Options;
use mikros_qafold::{
    packed_koalabear::{PackedCommitWorkspace, PackedData, PackedPcs, InterleavedPcs, InterleavedData},
    qafold_short_pc::ShortQaFoldCommitment,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub chunk_log: usize,
    /// 0 reads historical chunked commitments; 1..=7 selects one global root.
    #[serde(default, skip_serializing_if = "legacy_terminal")]
    pub interleave_log: usize,
    pub packed_log: usize,
    pub query_rf_bits: usize,
    /// Zero selects the legacy tail. Missing fields in old JSON preserve that profile.
    #[serde(default, skip_serializing_if = "legacy_terminal")]
    pub terminal_log: usize,
    /// Number of joint opening and generator-check switches. Zero uses the legacy proof.
    #[serde(default, skip_serializing_if = "legacy_terminal")]
    pub merged_switches: usize,
}
fn legacy_terminal(value: &usize) -> bool { *value == 0 }
impl Default for Config {
    fn default() -> Self {
        Self {
            chunk_log: 30,
            interleave_log: 7,
            packed_log: 4,
            query_rf_bits: 100,
            terminal_log: 10,
            merged_switches: 0,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Commitment {
    pub version: u32,
    pub config: Config,
    pub shapes: Vec<Shape>,
    pub parameter_digest: [u8; 32],
    pub roots: Vec<[u8; 32]>,
}
pub struct Parameters {
    pub layout: Layout,
    pub config: Config,
    pcs: Option<PackedPcs>,
    interleaved: Option<InterleavedPcs>,
    pub block_len: usize,
    hidden: Option<HiddenInstance>,
}

/// Only upper bounds are public. The exact layout remains in the native
/// witness bundle and must be checked again inside the outer relation.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HiddenCapacity {
    pub slots: usize,
    pub dimension_log: usize,
    pub logical_log: usize,
    pub max_entries: usize,
}

impl HiddenCapacity {
    pub(crate) fn constrain(&self, layout: &mut Layout, config: &Config) -> Result<()> {
        check(
            self.slots.is_power_of_two()
                && (2..=65536).contains(&self.slots)
                && (4..=30).contains(&self.dimension_log)
                && (10..=37).contains(&self.logical_log)
                && (1..=1usize << self.logical_log).contains(&self.max_entries)
                && (1..=7).contains(&config.interleave_log)
                && self.logical_log <= InterleavedPcs::MAX_COLUMN_INPUT_LOG + config.interleave_log
                && config.terminal_log != 0,
            "invalid hidden capacity or interleaved configuration",
        )?;
        let logical = 1usize << self.logical_log;
        if config.merged_switches != 0 {
            // The initial interleaving and each subsequent code switch
            // divide the row count by the column count. Pack only once.
            let packing_log = B::EXTENSION_DEGREE.ilog2() as usize;
            let max_terminal = if config.merged_switches == 1 { 21 } else { 16 };
            check(
                config.merged_switches <= 2
                    && (1..=max_terminal).contains(&config.terminal_log)
                    && self.logical_log == packing_log
                        + (1 + config.merged_switches) * config.interleave_log
                        + config.terminal_log,
                "merged QAFold switch count or terminal size does not match hidden capacity",
            )?;
        }
        let rounded_bound = (self.max_entries as u128 * 256).div_ceil(225);
        check(
            rounded_bound.next_power_of_two() == logical as u128
                && self.max_entries as u128 <= (self.slots as u128) << (2 * self.dimension_log),
            "hidden capacity inconsistent with entry bound",
        )?;
        check(
            layout.shapes.len() <= self.slots && layout.logical <= logical,
            "layout exceeds hidden capacity",
        )?;
        let dimension = 1usize << self.dimension_log;
        let mut remaining = self.max_entries;
        for shape in &layout.shapes {
            check(
                shape.rows <= dimension && shape.cols <= dimension,
                "matrix dimension exceeds hidden capacity",
            )?;
            let entries = shape.rows.checked_mul(shape.cols).ok_or("matrix size overflow")?;
            remaining = remaining.checked_sub(entries).ok_or("entry count exceeds hidden capacity")?;
        }
        layout.logical = logical;
        Ok(())
    }
}

struct HiddenInstance {
    slots: usize,
    merged_switches: usize,
    records: Option<(Vec<u8>, Vec<u8>)>,
}
pub struct Committed {
    pub statement: Commitment,
    values: Vec<i16>,
    states: Vec<PackedData>,
    interleaved: Option<InterleavedData>,
}
impl Committed {
    /// Retain at most this many bytes of the interleaved tree's digests.
    /// Commit and opening workspace are separate from the retained budget.
    pub fn retain_native_tree_bytes(&mut self, limit: usize) -> Result<usize> {
        let data = self.interleaved.as_mut().ok_or("native tree cache requires interleaving")?;
        Ok(data.retain_tree_bytes(limit))
    }
    pub fn values(&self) -> &[i16] {
        &self.values
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockOpening {
    pub value: Scalar,
    pub proof: Vec<u8>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proof {
    pub eo: EoProof,
    pub openings: Vec<BlockOpening>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProverProfile {
    pub native_openings: usize,
    pub terminal_batch_folding_seconds: f64,
    pub terminal_batch_binding_seconds: f64,
    pub conversion_seconds: f64,
    pub packed_eo_seconds: f64,
    pub pcs_open_seconds: f64,
    pub eo: eo::EoTimings,
    pub pcs_projection_seconds: f64,
    pub pcs_reconstruction_seconds: f64,
    pub pcs_sumcheck_seconds: f64,
    pub pcs_native_opening_seconds: f64,
    pub pcs_decide_seconds: f64,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VerifierProfile {
    pub native_openings: usize,
    pub authenticated_roots: usize,
    pub conversion_eo_seconds: f64,
    pub pcs_seconds: f64,
}
const MAX_PROOF_BYTES: u64 = 256 * 1024 * 1024;
impl Proof {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_PROOF_BYTES)
            .serialize(self)?)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        check(
            bytes.len() as u64 <= MAX_PROOF_BYTES,
            "oversize ParComm proof",
        )?;
        Ok(bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_PROOF_BYTES)
            .reject_trailing_bytes()
            .deserialize(bytes)?)
    }
}
impl Parameters {
    pub fn new(shapes: &[Shape], config: Config) -> Result<Self> {
        Self::build(shapes, config, None)
    }
    pub fn new_hidden(shapes: &[Shape], config: Config, capacity: HiddenCapacity) -> Result<Self> {
        Self::build(shapes, config, Some(capacity))
    }
    fn build(shapes: &[Shape], config: Config, capacity: Option<HiddenCapacity>) -> Result<Self> {
        check(
            (10..=30).contains(&config.chunk_log)
                && (1..=6).contains(&config.packed_log)
                && (32..=120).contains(&config.query_rf_bits)
                && (config.merged_switches == 1 || config.terminal_log <= 16)
                && config.interleave_log <= 7,
            "invalid ParComm config",
        )?;
        check(
            config.merged_switches == 0 || capacity.is_some(),
            "merged switches require hidden capacity",
        )?;
        let mut layout = Layout::new(shapes)?;
        if let Some(capacity) = capacity {
            capacity.constrain(&mut layout, &config)?;
        }
        let hidden = capacity.map(|c| HiddenInstance {
            slots: c.slots,
            merged_switches: config.merged_switches,
            records: None,
        });
        let limit = if config.terminal_log == 0 { 0 } else { 1usize << config.terminal_log };
        if config.interleave_log != 0 {
            let log_n = layout.logical.ilog2() as usize;
            let columns = 1usize << config.interleave_log;
            let pcs = if config.merged_switches == 0 {
                InterleavedPcs::new(log_n, columns, config.query_rf_bits, [0x51; 32], limit)?
            } else {
                InterleavedPcs::new_merged(
                    log_n, columns, config.query_rf_bits, [0x51; 32], limit, config.merged_switches,
                )?
            };
            return Ok(Self { block_len: layout.logical, layout, config, hidden,
                pcs: None, interleaved: Some(pcs) });
        }
        let chunk_log = config.chunk_log.min(layout.logical.ilog2() as usize);
        let block_len = 1usize << chunk_log;
        check(layout.logical / block_len <= 128, "at most 128 legacy PCS blocks are supported")?;
        let pcs = PackedPcs::new_with_terminal_limit(chunk_log, 32, config.query_rf_bits, [0x51;32], limit)?;
        Ok(Self { layout, config, pcs: Some(pcs), interleaved: None, block_len, hidden })
    }

    /// Use the exact external encodings for both proving and native self-check.
    /// Only the outer verifier proves these commitments match the private data.
    pub fn bind_hidden_records(&mut self, prior: Vec<u8>, claims: Vec<u8>) -> Result<()> {
        let hidden = self.hidden.as_mut().ok_or("hidden capacity required")?;
        check(hidden.records.is_none(), "hidden records already bound")?;
        check(!prior.is_empty() && !claims.is_empty(), "empty hidden record")?;
        hidden.records = Some((prior, claims));
        Ok(())
    }
    fn parameter_digest(&self) -> [u8;32] {
        if let Some(pcs) = &self.interleaved { pcs.parameter_digest() }
        else { self.pcs.as_ref().unwrap().parameter_digest() }
    }
    pub fn interleave_columns(&self) -> usize {
        self.interleaved.as_ref().map_or(0, InterleavedPcs::columns)
    }
    pub fn commit(&self, values: Vec<i16>) -> Result<Committed> {
        self.layout.validate_values(&values)?;
        self.commit_unchecked(values)
    }
    fn commit_unchecked(&self, values: Vec<i16>) -> Result<Committed> {
        if self.interleaved.is_some() {
            return self.commit_interleaved(values, false);
        }
        let mut states = Vec::new();
        let mut roots = Vec::new();
        for block in 0..self.layout.logical / self.block_len {
            let block_start = Instant::now();
            let source = |index| small(values.get(block * self.block_len + index).copied().unwrap_or(0));
            let state = if self.layout.logical > self.block_len {
                self.pcs.as_ref().unwrap().commit_from_fn(source)?
            } else {
                self.pcs.as_ref().unwrap().commit((0..self.block_len).into_par_iter().map(source).collect())?
            };
            roots.push(state.commitment().root);
            states.push(state);
            eprintln!(
                "stage=commit_block block={block} seconds={}",
                block_start.elapsed().as_secs_f64()
            );
        }
        let statement = Commitment {
            version: 2,
            config: self.config.clone(),
            shapes: self.layout.shapes.clone(),
            parameter_digest: self.parameter_digest(),
            roots,
        };
        Ok(Committed {
            statement,
            values,
            states, interleaved: None,
        })
    }
    fn commit_interleaved(&self, values: Vec<i16>, full_recompute: bool) -> Result<Committed> {
        let pcs = self.interleaved.as_ref().ok_or("full-recompute requires an interleaved commitment")?;
        let data = pcs.commit_from_signed(&values, full_recompute)?;
        let statement = Commitment { version: 3, config: self.config.clone(),
            shapes: self.layout.shapes.clone(), parameter_digest: self.parameter_digest(),
            roots: vec![data.commitment().root] };
        Ok(Committed { statement, values, states: Vec::new(), interleaved: Some(data) })
    }
    /// Cache the whole row-major matrix during each encoding, then release it.
    /// Opening reconstructs it again; no codeword/tree is retained across phases.
    pub fn commit_full_recomputed(&self, values: Vec<i16>) -> Result<Committed> {
        self.layout.validate_values(&values)?;
        self.commit_interleaved(values, true)
    }
    /// Keep roots and compact input only. All later reconstruction is online proving.
    pub fn commit_recomputed(&self, values: Vec<i16>) -> Result<Committed> {
        self.layout.validate_values(&values)?;
        if self.interleaved.is_some() {
            let mut committed = self.commit_unchecked(values)?;
            committed.interleaved.as_mut().unwrap().discard_tree();
            return Ok(committed);
        }
        if self.layout.logical <= self.block_len { return self.commit_unchecked(values); }
        let mut roots = Vec::new();
        let mut zero_root = None;
        let mut workspace = PackedCommitWorkspace::default();
        for block in 0..self.layout.logical / self.block_len {
            if block * self.block_len >= values.len() {
                if let Some(root) = zero_root { roots.push(root); continue; }
            }
            let state = self.pcs.as_ref().unwrap().commit_from_fn_reusing(|index|
                small(values.get(block * self.block_len + index).copied().unwrap_or(0)), &mut workspace)?;
            let root = state.commitment().root;
            if block * self.block_len >= values.len() { zero_root = Some(root); }
            roots.push(root);
            state.recycle(&mut workspace);
        }
        // EO must not overlap the reusable original-block allocation.
        drop(workspace);
        Ok(Committed { statement: Commitment {
            version: 2, config: self.config.clone(), shapes: self.layout.shapes.clone(),
            parameter_digest: self.parameter_digest(), roots,
        }, values, states: Vec::new(), interleaved: None })
    }
    fn validate_statement(&self, statement: &Commitment) -> Result<()> {
        check(
            statement.version == if self.interleaved.is_some() { 3 } else { 2 }
                && statement.config == self.config
                && self.config.merged_switches == self.hidden.as_ref().map_or(0, |h| h.merged_switches)
                && statement.shapes == self.layout.shapes
                && statement.parameter_digest == self.parameter_digest()
                && statement.roots.len() == self.layout.logical / self.block_len,
            "commitment/parameter mismatch",
        )
    }
    fn transcript(&self, statement: &Commitment, claims: &[Claim]) -> Result<Transcript> {
        self.validate_statement(statement)?;
        tbv::validate_claims(&self.layout, claims)?;
        let mut transcript = Transcript::new();
        if let Some(hidden) = &self.hidden {
            let (prior, expected) = hidden.records.as_ref().ok_or("missing hidden commitments")?;
            transcript.bytes(b"hidden-collection-v1", prior);
            transcript.bytes(b"hidden-claims-v1", expected);
        } else {
            transcript.object(b"collection", statement)?;
            transcript.object(b"claims", &claims)?;
        }
        Ok(transcript)
    }
    fn query(&self, claims: &[Claim], transcript: &mut Transcript) -> Result<tbv::Query> {
        match &self.hidden {
            Some(hidden) => tbv::compile_slots(&self.layout, claims, transcript, hidden.slots),
            None => tbv::compile(&self.layout, claims, transcript),
        }
    }
    pub fn prove(&self, committed: Committed, claims: &[Claim]) -> Result<(Proof, ProverProfile)> {
        let mut profile = ProverProfile::default();
        let start = Instant::now();
        let mut transcript = self.transcript(&committed.statement, claims)?;
        let query = self.query(claims, &mut transcript)?;
        profile.conversion_seconds = start.elapsed().as_secs_f64();
        self.prove_query(committed, query, transcript, profile)
    }
    fn prove_query(
        &self, committed: Committed, query: tbv::Query, mut transcript: Transcript,
        mut profile: ProverProfile,
    ) -> Result<(Proof, ProverProfile)> {
        let start = Instant::now();
        let (eo, terminal, timings) = eo::prove(
            &committed.values,
            self.layout.logical,
            1 << self.config.packed_log,
            &query,
            &mut transcript,
        )?;
        profile.packed_eo_seconds = start.elapsed().as_secs_f64();
        profile.eo = timings;
        let start = Instant::now();
        let context = opening_context(transcript.state(), 0);
        let native_values = committed.values;
        let (actual, wire, timings, folding_ms, binding_ms) = if let Some(pcs) = &self.interleaved {
            let data = committed.interleaved.ok_or("missing interleaved prover state")?;
            let opened = pcs.open_from_signed(data, &terminal.point_msb, &context, &native_values)?;
            let wire = opened.to_bytes()?;
            (opened.claimed_value, wire, opened.timings, 0.0, 0.0)
        } else if committed.statement.roots.len() > 1 {
            let source = |block, index| small(native_values.get(block * self.block_len + index).copied().unwrap_or(0));
            let opened = if committed.states.is_empty() {
                let roots = committed.statement.roots.iter().map(|&root| ShortQaFoldCommitment { root }).collect();
                self.pcs.as_ref().unwrap().open_batch_recomputed_from_fn(roots, &terminal.point_msb, &context, source)?
            } else {
                self.pcs.as_ref().unwrap().open_batch_from_fn(committed.states, &terminal.point_msb, &context, source)?
            };
            let wire = opened.to_bytes()?;
            (
                opened.claimed_value,
                wire,
                opened.timings,
                opened.folding_ms,
                opened.binding_ms,
            )
        } else {
            drop(native_values);
            let opened = self.pcs.as_ref().unwrap().open(
                committed.states.into_iter().next().unwrap(),
                &terminal.point_msb,
                &context,
            )?;
            let wire = opened.to_bytes()?;
            (opened.claimed_value, wire, opened.timings, 0.0, 0.0)
        };
        profile.pcs_projection_seconds = timings.projection_ms / 1000.0;
        profile.pcs_reconstruction_seconds = timings.reconstruction_ms / 1000.0;
        profile.pcs_sumcheck_seconds = timings.sumcheck_ms / 1000.0;
        profile.pcs_native_opening_seconds = timings.native_opening_ms / 1000.0;
        profile.pcs_decide_seconds = timings.decide_ms / 1000.0;
        profile.terminal_batch_folding_seconds = folding_ms / 1000.0;
        profile.terminal_batch_binding_seconds = binding_ms / 1000.0;
        profile.native_openings = 1;
        let openings = vec![BlockOpening {
            value: actual.into(),
            proof: wire,
        }];
        check(
            actual * terminal.scale == terminal.value,
            "QAFold/EO terminal mismatch",
        )?;
        profile.pcs_open_seconds = start.elapsed().as_secs_f64();
        Ok((Proof { eo, openings }, profile))
    }
    /// Witness-free verifier: only parameters, persistent public commitment,
    /// caller-supplied evaluation claims, and the serialized proof are needed.
    pub fn verify(
        &self,
        statement: &Commitment,
        claims: &[Claim],
        proof: &Proof,
    ) -> Result<VerifierProfile> {
        let start = Instant::now();
        let mut transcript = self.transcript(statement, claims)?;
        check(proof.openings.len() == 1, "PCS opening count")?;
        let query = self.query(claims, &mut transcript)?;
        let terminal = eo::verify(
            &proof.eo,
            self.layout.logical,
            1 << self.config.packed_log,
            &query,
            &mut transcript,
        )?;
        self.verify_terminal(statement, proof, terminal, transcript, start.elapsed().as_secs_f64())
    }
    fn verify_terminal(
        &self, statement: &Commitment, proof: &Proof, terminal: eo::Terminal,
        transcript: Transcript, conversion_eo_seconds: f64,
    ) -> Result<VerifierProfile> {
        check(proof.openings.len() == 1, "PCS opening count")?;
        let start = Instant::now();
        let opening = &proof.openings[0];
        let actual = opening.value.field()?;
        let context = opening_context(transcript.state(), 0);
        let roots = statement
            .roots
            .iter()
            .map(|&root| ShortQaFoldCommitment { root })
            .collect::<Vec<_>>();
        if let Some(pcs) = &self.interleaved {
            pcs.verify(&roots[0], &terminal.point_msb, actual, &opening.proof, &context)?;
        } else if roots.len() > 1 {
            self.pcs.as_ref().unwrap().verify_batch(
                &roots,
                &terminal.point_msb,
                actual,
                &opening.proof,
                &context,
            )?;
        } else {
            self.pcs.as_ref().unwrap().verify(
                &roots[0],
                &terminal.point_msb,
                actual,
                &opening.proof,
                &context,
            )?;
        }
        check(
            actual * terminal.scale == terminal.value,
            "PCS terminal aggregate rejected",
        )?;
        Ok(VerifierProfile {
            native_openings: 1,
            authenticated_roots: roots.len(),
            conversion_eo_seconds,
            pcs_seconds: start.elapsed().as_secs_f64(),
        })
    }
}
fn opening_context(state: [u8; 32], block: usize) -> Vec<u8> {
    let mut bytes = b"parcomm/koalabear-i16/terminal/v2".to_vec();
    bytes.extend_from_slice(&state);
    bytes.extend_from_slice(&(block as u64).to_le_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hidden_capacity() -> HiddenCapacity {
        HiddenCapacity {
            slots: 2,
            dimension_log: 5,
            logical_log: 10,
            max_entries: 900,
        }
    }

    #[test]
    fn hidden_capacity_enforces_all_public_bounds() {
        let cap = hidden_capacity();
        let config = Config::default();
        let shape = Shape { rows: 3, cols: 5 };
        let layout = Layout::new(&[shape]).unwrap();
        for invalid in [
            HiddenCapacity { slots: 1, ..cap },
            HiddenCapacity { slots: 3, ..cap },
            HiddenCapacity { dimension_log: 3, ..cap },
            HiddenCapacity { dimension_log: 4, ..cap }, // 2 x 16 x 16 < 900
            HiddenCapacity { max_entries: 901, ..cap }, // upper bound rounds to 2048
            HiddenCapacity { max_entries: 0, ..cap },
            HiddenCapacity { logical_log: 13, ..cap },
        ] {
            assert!(invalid.constrain(&mut layout.clone(), &config).is_err());
        }
        for invalid in [
            vec![shape; 3],
            vec![Shape { rows: 33, cols: 1 }],
            vec![Shape { rows: 1, cols: 33 }],
            vec![Shape { rows: 30, cols: 30 }, Shape { rows: 1, cols: 1 }],
        ] {
            assert!(cap.constrain(&mut Layout::new(&invalid).unwrap(), &config).is_err());
        }
        let mut exact = Layout::new(&[Shape { rows: 30, cols: 30 }]).unwrap();
        cap.constrain(&mut exact, &config).unwrap();
        let mut enlarged = layout;
        HiddenCapacity { dimension_log: 7, logical_log: 13, max_entries: 7200, ..cap }
            .constrain(&mut enlarged, &config)
            .unwrap();
        assert_eq!(enlarged.logical, 8192);
    }

    #[test]
    fn merged_switches_are_opt_in_and_preserve_legacy_encodings() {
        let old = r#"{"chunk_log":30,"interleave_log":7,"packed_log":4,"query_rf_bits":100,"terminal_log":10}"#;
        let config = Config::default();
        assert_eq!(serde_json::from_str::<Config>(old).unwrap(), config);
        assert_eq!(serde_json::to_string(&config).unwrap(), old);
        assert_eq!(
            bincode::serialize(&config).unwrap(),
            bincode::serialize(&[30usize, 7, 4, 100, 10]).unwrap()
        );
        let switched = Config { merged_switches: 2, ..config };
        let json = serde_json::to_string(&switched).unwrap();
        assert!(json.ends_with(r#","merged_switches":2}"#));
        assert_eq!(serde_json::from_str::<Config>(&json).unwrap(), switched);
    }

    #[test]
    fn merged_switches_require_exact_hidden_geometry() {
        let capacity = hidden_capacity();
        let shapes = [Shape { rows: 3, cols: 5 }];
        let packing_log = B::EXTENSION_DEGREE.ilog2() as usize;
        for merged_switches in [1, 2] {
            let config = Config {
                merged_switches,
                interleave_log: 1,
                terminal_log: capacity.logical_log - packing_log - (1 + merged_switches),
                ..Config::default()
            };
            assert!(Parameters::new(&shapes, config.clone()).is_err());
            for (interleave_log, terminal_log) in [
                (0, config.terminal_log),
                (8, config.terminal_log),
                (1, 0),
                (1, config.terminal_log - 1),
                (1, config.terminal_log + 1),
                (1, usize::MAX),
            ] {
                let invalid = Config { interleave_log, terminal_log, ..config.clone() };
                assert!(Parameters::new_hidden(&shapes, invalid, capacity).is_err());
            }
            // Check the 8B and 70B geometry without allocating model-scale parameters.
            for logical_log in [33, 37] {
                let cap = HiddenCapacity {
                    dimension_log: 20,
                    logical_log,
                    max_entries: 225usize << (logical_log - 8),
                    ..capacity
                };
                let profile = Config {
                    merged_switches,
                    terminal_log: logical_log - packing_log - (1 + merged_switches) * 7,
                    ..Config::default()
                };
                cap.constrain(&mut Layout::new(&shapes).unwrap(), &profile).unwrap();
            }
        }
        for merged_switches in [3, usize::MAX] {
            let invalid = Config { merged_switches, ..Config::default() };
            assert!(Parameters::new_hidden(&shapes, invalid, capacity).is_err());
        }
    }

    #[test]
    fn merged_switches_bind_the_selected_proof_mode() {
        let capacity = hidden_capacity();
        let shapes = [Shape { rows: 3, cols: 5 }];
        let points = [(vec![F::from_u64(3); 2], vec![F::from_u64(7); 3])];
        for merged_switches in [1, 2] {
            let config = Config {
                merged_switches,
                interleave_log: 1,
                terminal_log: capacity.logical_log - B::EXTENSION_DEGREE.ilog2() as usize
                    - (1 + merged_switches),
                ..Config::default()
            };
            let legacy = Config { merged_switches: 0, ..config.clone() };
            let mut params = Parameters::new_hidden(&shapes, config, capacity).unwrap();
            let mut previous = Parameters::new_hidden(&shapes, legacy, capacity).unwrap();
            for p in [&mut params, &mut previous] {
                p.bind_hidden_records(b"prior".to_vec(), b"claims".to_vec()).unwrap();
            }
            let values = params.layout.encode(&[vec![2; 15]]).unwrap();
            let claims = tbv::evaluate_claims(&params.layout, &values, &points).unwrap();
            let old_statement = previous.commit(values.clone()).unwrap().statement;
            let committed = params.commit_recomputed(values.clone()).unwrap();
            let statement = committed.statement.clone();
            let (proof, _) = params.prove(committed, &claims).unwrap();
            params.verify(&statement, &claims, &proof).unwrap();
            // Keep only the top four levels. Opening must recover the same
            // paths and the same merged proof, even when all rows are queried.
            let mut capped = params.commit(values).unwrap();
            assert_eq!(capped.retain_native_tree_bytes(512).unwrap(), 15 * 32);
            assert_eq!(capped.statement, statement);
            let (capped_proof, _) = params.prove(capped, &claims).unwrap();
            assert_eq!(capped_proof.to_bytes().unwrap(), proof.to_bytes().unwrap());
            assert!(previous.verify(&old_statement, &claims, &proof).is_err());
            let mut altered = statement.clone();
            altered.config.merged_switches = 3 - merged_switches;
            assert!(params.verify(&altered, &claims, &proof).is_err());
            params.config.merged_switches = altered.config.merged_switches;
            assert!(params.verify(&altered, &claims, &proof).is_err());
        }
    }

    #[test]
    fn hidden_self_check_binds_record_bytes_and_fixed_slots() {
        let mut params = Parameters::new_hidden(
            &[Shape { rows: 3, cols: 5 }],
            Config { interleave_log: 1, terminal_log: 6, ..Config::default() },
            hidden_capacity(),
        ).unwrap();
        let values = params.layout.encode(&[vec![2; 15]]).unwrap();
        let points = [(vec![F::from_u64(3); 2], vec![F::from_u64(7); 3])];
        let claims = tbv::evaluate_claims(&params.layout, &values, &points).unwrap();
        let committed = params.commit(values).unwrap();
        let statement = committed.statement.clone();
        assert!(params.transcript(&statement, &claims).is_err());
        params.bind_hidden_records(b"prior".to_vec(), b"claims".to_vec()).unwrap();
        assert!(params.bind_hidden_records(vec![1], vec![2]).is_err());
        let mut transcript = params.transcript(&statement, &claims).unwrap();
        let mut expected = Transcript::new();
        expected.bytes(b"hidden-collection-v1", b"prior");
        expected.bytes(b"hidden-claims-v1", b"claims");
        let expected_weight = F::one() - expected.challenge(b"batch");
        assert_eq!(
            params.query(&claims, &mut transcript).unwrap().claim,
            expected_weight * claims[0].value.field().unwrap()
        );
        let (proof, _) = params.prove(committed, &claims).unwrap();
        params.verify(&statement, &claims, &proof).unwrap();
        for records in [
            (b"prior ".to_vec(), b"claims".to_vec()),
            (b"prior".to_vec(), b"claims ".to_vec()),
        ] {
            params.hidden.as_mut().unwrap().records = Some(records);
            assert!(params.verify(&statement, &claims, &proof).is_err());
        }
    }

    #[test]
    fn padding_is_a_proved_predicate_not_only_a_local_check() {
        let params = Parameters::new(&[Shape { rows: 31, cols: 31 }], Config::default()).unwrap();
        let values = params.layout.encode(&[vec![1; 31 * 31]]).unwrap();
        let point = (vec![F::from_u64(3); 5], vec![F::from_u64(7); 5]);
        let claims = tbv::evaluate_claims(&params.layout, &values, &[point]).unwrap();
        let mut corrupt = values;
        let bucket = params
            .layout
            .buckets
            .iter()
            .find(|bucket| bucket.rows > bucket.physical_rows || bucket.cols > bucket.physical_cols)
            .unwrap();
        let index = if bucket.cols > bucket.physical_cols {
            bucket.offset + bucket.physical_cols
        } else {
            bucket.offset + bucket.physical_rows * bucket.cols
        };
        corrupt[index] = 1;
        assert!(params.commit(corrupt.clone()).is_err());
        let committed = params.commit_unchecked(corrupt).unwrap();
        assert!(params.prove(committed, &claims).is_err());
    }
    #[test]
    fn implicit_suffix_is_checked_by_the_same_relation() {
        let params = Parameters::new(&[Shape { rows: 3, cols: 5 }], Config::default()).unwrap();
        let mut values = params.layout.encode(&[vec![2; 15]]).unwrap();
        let claims = tbv::evaluate_claims(
            &params.layout,
            &values,
            &[(vec![F::from_u64(3); 2], vec![F::from_u64(7); 3])],
        )
        .unwrap();
        values.resize(params.layout.logical, 0);
        values[params.layout.logical - 1] = 1;
        let committed = params.commit_unchecked(values).unwrap();
        assert!(params.prove(committed, &claims).is_err());
    }
}
