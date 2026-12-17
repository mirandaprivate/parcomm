//! Decoding of native version-3 witness messages.
//! These messages still need to be bound by the binary verifier.
use crate::collection_eo::Bucket;
use anyhow::{Context, Result, ensure};
use mikros_qafold::{
    FullPrime65521Ext8, ShortBaseField,
    koalabear::KoalaBearExt4,
    qafold_short_pc::{ShortQaDecideProof, ShortQaFoldOpeningProof},
};
use serde::{Deserialize, Serialize};

const FIELD_BYTES: usize = 16;
const MAX_PROOF_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ModelField {
    #[serde(rename = "f65521-ext8")]
    F65521Ext8,
    #[serde(rename = "koalabear-ext4")]
    KoalaBearExt4,
}

impl ModelField {
    pub fn lanes(self) -> usize {
        match self {
            Self::F65521Ext8 => 8,
            Self::KoalaBearExt4 => 4,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub chunk_log: usize,
    pub interleave_log: usize,
    pub packed_log: usize,
    pub query_rf_bits: usize,
    pub terminal_log: usize,
    #[serde(default, skip_serializing_if = "no_merged")]
    pub merged_switches: usize,
}

fn no_merged(count: &usize) -> bool {
    *count == 0
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixShape {
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Commitment {
    pub version: u32,
    pub config: Config,
    pub shapes: Vec<MatrixShape>,
    pub parameter_digest: [u8; 32],
    pub roots: Vec<[u8; 32]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Claim {
    pub row: Vec<[u8; FIELD_BYTES]>,
    pub col: Vec<[u8; FIELD_BYTES]>,
    pub value: [u8; FIELD_BYTES],
}

pub struct EoWitness<F> {
    pub positive: Vec<F>,
    pub negative: Vec<F>,
    pub rounds: Vec<[F; 2]>,
    pub value: F,
    pub query: F,
}

pub struct InterleavedWitness<F: ShortBaseField> {
    pub claimed_value: F,
    pub evaluations: Vec<F>,
    pub positive: Vec<F>,
    pub negative: Vec<F>,
    pub rounds: Vec<[F; 2]>,
    pub final_value: F,
    pub opening: ShortQaFoldOpeningProof<F>,
    pub single_switch_root: Option<[u8; 32]>,
    pub decide: ShortQaDecideProof<F>,
}

pub struct OpeningWitness<F: ShortBaseField> {
    pub eo: EoWitness<F>,
    pub interleaved: InterleavedWitness<F>,
}

pub enum ModelWitness {
    F65521(OpeningWitness<FullPrime65521Ext8>),
    KoalaBear(OpeningWitness<KoalaBearExt4>),
}

#[derive(Debug)]
pub struct Geometry {
    pub logical_log: usize,
    pub interleave_log: usize,
    pub packed_log: usize,
    pub rf_bits: usize,
    pub terminal_log: usize,
    pub merged_switches: usize,
}

impl Geometry {
    // Both fields share this public input bound. The four-lane profile
    // has the larger packed row count at the same logical length.
    pub(crate) const MAX_COLUMN_INPUT_LOG: usize =
        mikros_qafold::packed_koalabear::InterleavedPcs::MAX_COLUMN_INPUT_LOG;

    pub fn from_statement(statement: &Commitment, claims: &[Claim]) -> Result<Self> {
        ensure!(
            statement.version == 3 && statement.roots.len() == 1,
            "expected native v3 single-root commitment"
        );
        ensure!(
            !statement.shapes.is_empty() && statement.shapes.len() <= 65536,
            "invalid matrix count"
        );
        ensure!(
            statement.shapes.len() == claims.len(),
            "claim count differs from shapes"
        );
        let config = &statement.config;
        ensure!(
            (10..=30).contains(&config.chunk_log)
                && (1..=7).contains(&config.interleave_log)
                && (1..=6).contains(&config.packed_log)
                && (32..=120).contains(&config.query_rf_bits)
                && config.terminal_log <= 16
                && config.merged_switches == 0,
            "invalid native parameters"
        );
        let mut size = 0u64;
        for (shape, claim) in statement.shapes.iter().zip(claims) {
            let rows: u64 = partition(shape.rows)?
                .iter()
                .map(|&(_, size)| size as u64)
                .sum();
            let cols: u64 = partition(shape.cols)?
                .iter()
                .map(|&(_, size)| size as u64)
                .sum();
            ensure!(
                shape.rows.next_power_of_two().ilog2() as usize == claim.row.len()
                    && shape.cols.next_power_of_two().ilog2() as usize == claim.col.len(),
                "claim point shape mismatch"
            );
            size += rows * cols;
            ensure!(size <= 1 << 37, "layout exceeds native PCS capacity");
        }
        let logical_log = size.max(1024).next_power_of_two().ilog2() as usize;
        ensure!(
            logical_log - config.interleave_log <= Self::MAX_COLUMN_INPUT_LOG,
            "native interleave column too large"
        );
        Ok(Self {
            logical_log,
            interleave_log: config.interleave_log,
            packed_log: config.packed_log,
            rf_bits: config.query_rf_bits,
            terminal_log: config.terminal_log,
            merged_switches: 0,
        })
    }
}

pub fn make_buckets(shapes: &[MatrixShape]) -> Result<(usize, Vec<Bucket>)> {
    let mut buckets = Vec::new();
    for (matrix, shape) in shapes.iter().enumerate() {
        let rows = partition(shape.rows)?;
        let cols = partition(shape.cols)?;
        for &(row_offset, rows) in &rows {
            for &(col_offset, cols) in &cols {
                buckets.push(Bucket {
                    matrix,
                    row_offset,
                    col_offset,
                    rows,
                    cols,
                    physical_rows: rows.min(shape.rows - row_offset),
                    physical_cols: cols.min(shape.cols - col_offset),
                    offset: 0,
                });
            }
        }
    }
    buckets.sort_by_key(|b| {
        (
            std::cmp::Reverse(b.rows * b.cols),
            b.matrix,
            b.row_offset,
            b.col_offset,
        )
    });
    let mut active = 0;
    for bucket in &mut buckets {
        let count = bucket.rows * bucket.cols;
        ensure!(active % count == 0, "unaligned public BVA bucket");
        bucket.offset = active;
        active += count;
        ensure!(active <= 1 << 37, "public BVA capacity overflow");
    }
    Ok((active, buckets))
}

fn partition(exact: usize) -> Result<Vec<(usize, usize)>> {
    ensure!((1..=1 << 30).contains(&exact), "invalid matrix dimension");
    let mut remaining = exact;
    let mut intervals = Vec::new();
    for interval in 0..4 {
        if remaining == 0 {
            break;
        }
        let size = 1 << remaining.ilog2();
        let padded = if interval == 3 && remaining > size {
            2 * size
        } else {
            size
        };
        intervals.push((exact - remaining, padded));
        remaining -= size;
    }
    Ok(intervals)
}

impl ModelWitness {
    pub fn decode(
        field: ModelField,
        geometry: &Geometry,
        claims: &[Claim],
        bytes: &[u8],
    ) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_PROOF_BYTES,
            "oversize native ParComm proof"
        );
        match field {
            ModelField::F65521Ext8 => Ok(Self::F65521(decode_native(
                geometry,
                field.lanes(),
                claims,
                bytes,
            )?)),
            ModelField::KoalaBearExt4 => Ok(Self::KoalaBear(decode_native(
                geometry,
                field.lanes(),
                claims,
                bytes,
            )?)),
        }
    }
}

pub(crate) fn decode_native<F: ShortBaseField<Extension = F>>(
    g: &Geometry,
    lanes: usize,
    claims: &[Claim],
    bytes: &[u8],
) -> Result<OpeningWitness<F>> {
    ensure!(g.packed_log <= g.logical_log, "invalid packed EO geometry");
    for claim in claims {
        for value in claim
            .row
            .iter()
            .chain(&claim.col)
            .chain(std::iter::once(&claim.value))
        {
            ensure!(
                F::from_canonical_bytes(value).is_some(),
                "noncanonical public claim"
            );
        }
    }
    let mut input = Reader(bytes);
    let eo_cross_count = (1 << g.packed_log) - 1;
    let eo_round_count = g.logical_log - g.packed_log;
    input.expect_count(eo_cross_count)?;
    let positive = input.fields(eo_cross_count)?;
    input.expect_count(eo_cross_count)?;
    let negative = input.fields(eo_cross_count)?;
    input.expect_count(eo_round_count)?;
    let rounds = input.pairs(eo_round_count)?;
    let eo = EoWitness {
        positive,
        negative,
        rounds,
        value: input.field()?,
        query: input.field()?,
    };
    input.expect_count(1)?;
    let claimed_value = input.field()?;
    let interleaved = InterleavedWitness::decode_with_mode(
        lanes,
        g.logical_log,
        g.interleave_log,
        claimed_value,
        input.blob()?,
        g.merged_switches,
    )?;
    input.finish()?;
    Ok(OpeningWitness { eo, interleaved })
}

impl<F: ShortBaseField<Extension = F>> InterleavedWitness<F> {
    pub fn decode(
        lanes: usize,
        logical_log: usize,
        column_log: usize,
        claimed_value: F,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::decode_with_mode(lanes, logical_log, column_log, claimed_value, bytes, 0)
    }

    fn decode_with_mode(
        lanes: usize,
        logical_log: usize,
        column_log: usize,
        claimed_value: F,
        bytes: &[u8],
        merged_switches: usize,
    ) -> Result<Self> {
        ensure!(
            lanes.is_power_of_two() && (1..=7).contains(&column_log),
            "invalid PCS packing geometry"
        );
        let row_log = logical_log
            .checked_sub(column_log + lanes.ilog2() as usize)
            .context("invalid PCS geometry")?;
        let mut interleaved = Reader(bytes);
        ensure!(
            merged_switches <= 2
                && interleaved.take(8)?
                    == if merged_switches > 0 {
                        b"QAMERGE1"
                    } else {
                        b"QAINTLV1"
                    },
            "invalid interleaved magic"
        );
        ensure!(
            interleaved.field::<F>()? == claimed_value,
            "inconsistent interleaved claim value"
        );
        let evaluations = interleaved.fields(lanes)?;
        let positive = interleaved.fields((1 << column_log) - 1)?;
        let negative = interleaved.fields((1 << column_log) - 1)?;
        let rounds = interleaved.pairs(row_log)?;
        let final_value = interleaved.field()?;
        let opening = ShortQaFoldOpeningProof::from_bytes(interleaved.blob()?)?;
        let single_switch_root = if merged_switches != 0 {
            Some(interleaved.take(32)?.try_into()?)
        } else {
            None
        };
        let decide = ShortQaDecideProof::from_bytes(interleaved.blob()?)?;
        interleaved.finish()?;
        if merged_switches != 0 {
            ensure!(
                opening.extension_rounds.is_empty()
                    && opening.base_vector.is_empty()
                    && decide.rounds.len() == merged_switches
                    && decide.rounds.iter().enumerate().all(|(i, round)| {
                        round.carry_rows.is_some()
                            && round.next_carry_root.is_some() == (i + 1 < merged_switches)
                    }),
                "unexpected merged switch layout"
            );
        }
        Ok(Self {
            claimed_value,
            evaluations,
            positive,
            negative,
            rounds,
            final_value,
            opening,
            single_switch_root,
            decide,
        })
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (part, rest) = self
            .0
            .split_at_checked(count)
            .context("truncated native proof")?;
        self.0 = rest;
        Ok(part)
    }

    fn length(&mut self) -> Result<usize> {
        let count = u64::from_le_bytes(self.take(8)?.try_into()?);
        usize::try_from(count).context("native length exceeds usize")
    }

    fn expect_count(&mut self, count: usize) -> Result<()> {
        ensure!(self.length()? == count, "incorrect native proof dimension");
        Ok(())
    }

    fn blob(&mut self) -> Result<&'a [u8]> {
        let count = self.length()?;
        self.take(count)
    }

    fn field<F: ShortBaseField>(&mut self) -> Result<F> {
        F::from_canonical_bytes(self.take(FIELD_BYTES)?)
            .context("noncanonical native field element")
    }

    fn fields<F: ShortBaseField>(&mut self, count: usize) -> Result<Vec<F>> {
        (0..count).map(|_| self.field()).collect()
    }

    fn pairs<F: ShortBaseField>(&mut self, count: usize) -> Result<Vec<[F; 2]>> {
        (0..count)
            .map(|_| Ok([self.field()?, self.field()?]))
            .collect()
    }

    fn finish(self) -> Result<()> {
        ensure!(self.0.is_empty(), "trailing native proof data");
        Ok(())
    }
}
