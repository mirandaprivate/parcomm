//! Fixed-capacity opening relation for an independently certified model.
//! A verifier must pin the four external commitments. The raw shape tables
//! and X/V never enter this circuit. Do not accept a self-selected prior.
use crate::{
    collection_eo::{self, EoProof, Query, Term},
    collection_transcript::Transcript,
    dispatch,
    hashes::{self, Digest},
    hidden::Capacity,
    model_collection::CollectionCircuit,
    model_opening::{FieldShape, OpeningShape},
    model_pcs::{NativeWires, allocate_root},
    model_wire::{self, Config, Geometry, ModelField},
    pcs_algebra::{Extension, PcsAlgebra},
    section6_aux, section6_relation,
};
use anyhow::{Context, Result, ensure};
use binius_core::Word;
use binius_frontend::{Circuit, CircuitBuilder, Wire, WitnessFiller};
use mikros_qafold::ShortBaseField;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

type Root = [u8; 32];
const DOMAIN: &[u8] = b"ParComm/padded-projection/section6/v2";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Statement {
    pub version: u32,
    pub field: ModelField,
    pub capacity: Capacity,
    pub config: Config,
    pub parameter_digest: Root,
    pub aux_parameters: Root,
    pub aux_interleave_log: usize,
    pub value_root: Root,
    pub shape_root: Root,
    pub points: Root,
    pub values: Root,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Private {
    salts: [Root; 4],
    roots: [Root; 5],
    shape_digest: Root,
    combined: [u8; 16],
    scalars: Vec<[u8; 16]>,
}

pub struct Control {
    pub circuit: Circuit,
    field: FieldShape,
    geometry: Geometry,
    public: Root,
    digest: [Wire; 4],
    roots: [Digest; 5],
    salts: [Digest; 4],
    shape_digest: Digest,
    combined: Extension,
    eo: EoProof,
    scalars: Vec<Extension>,
    native_value: Extension,
    large: NativeWires,
    small: section6_aux::AuxWires,
}

fn absorb(builder: &mut CircuitBuilder, t: &mut Transcript, label: &[u8], digest: Digest) {
    let bytes = hashes::word_bytes(builder, &digest, 4);
    t.fixed(builder, label, &bytes);
}
fn seal(
    builder: &mut CircuitBuilder,
    f: FieldShape,
    context: Digest,
    salt: Digest,
    root: Digest,
    label: &[u8],
) -> Result<Digest> {
    let mut t = Transcript::new(builder, f.modulus)?;
    t.constant(builder, b"mode", DOMAIN);
    absorb(builder, &mut t, b"context", context);
    absorb(builder, &mut t, b"salt", salt);
    absorb(builder, &mut t, label, root);
    Ok(t.digest())
}

impl Statement {
    fn geometry(&self) -> Result<Geometry> {
        self.capacity.validate()?;
        let c = &self.config;
        let logical_log = self.capacity.logical_log;
        ensure!(
            self.version == 2
                && c.merged_switches == 2
                && c.query_rf_bits == 100
                && (1..=7).contains(&c.interleave_log)
                && (1..=16).contains(&c.terminal_log)
                && (1..=6).contains(&c.packed_log)
                && (10..=30).contains(&c.chunk_log)
                && logical_log - c.interleave_log <= Geometry::MAX_COLUMN_INPUT_LOG
                && logical_log
                    == self.field.lanes().ilog2() as usize + 3 * c.interleave_log + c.terminal_log,
            "unsupported Section 6 profile"
        );
        Ok(Geometry {
            logical_log,
            interleave_log: c.interleave_log,
            packed_log: c.packed_log,
            rf_bits: c.query_rf_bits,
            terminal_log: c.terminal_log,
            merged_switches: c.merged_switches,
        })
    }
}

/// Compile from public parameters and four salts' commitments only.
pub fn prepare<F: ShortBaseField<Extension = F>>(s: &Statement) -> Result<Control> {
    let g = s.geometry()?;
    let cap = s.capacity;
    let rows = cap.slots * 16;
    ensure!(
        (rows as u128) < F::MODULUS,
        "lookup multiplicities can wrap"
    );
    let (pp, setup) = CollectionCircuit::parameters::<F>(s.field, &g)?;
    let shape = OpeningShape::from_parameters(&pp)?;
    let f = shape.field;
    ensure!(
        pp.parameter_digest == s.parameter_digest
            && f.degree == s.field.lanes()
            && shape.rounds.len() == 3,
        "wrong large QAFold parameters"
    );
    let widths = section6_relation::widths(cap.dimension_log, g.logical_log);
    let ap = section6_aux::Profile::new(rows, widths, f.modulus, Some(s.aux_interleave_log))
        .context("invalid Ligero interleave")?;
    ensure!(
        ap.digest() == s.aux_parameters,
        "incorrect auxiliary parameters"
    );
    let mut b = CircuitBuilder::new();
    let digest = std::array::from_fn(|_| b.add_inout());
    let roots = std::array::from_fn(|_| allocate_root(&b));
    let salts = std::array::from_fn(|_| allocate_root(&b));
    let shape_digest = allocate_root(&b);
    let mut ctx = Transcript::new(&mut b, f.modulus)?;
    ctx.constant(&mut b, b"mode", DOMAIN);
    ctx.constant(&mut b, b"large-parameters", &s.parameter_digest);
    ctx.constant(&mut b, b"aux-parameters", &s.aux_parameters);
    absorb(&mut b, &mut ctx, b"shape-bit-tables", shape_digest);
    absorb(&mut b, &mut ctx, b"shape-oracle", roots[1]);
    let labels: [&[u8]; 4] = [b"C_a", b"C_shape", b"C_X", b"C_V"];
    let expected = [s.value_root, s.shape_root, s.points, s.values];
    for i in 0..4 {
        let actual = seal(&mut b, f, ctx.digest(), salts[i], roots[i], labels[i])?;
        for (j, wire) in hashes::quad_words(&b, &actual).into_iter().enumerate() {
            let word = u64::from_le_bytes(expected[i][8 * j..8 * j + 8].try_into()?);
            let constant = b.add_constant_64(word);
            b.assert_eq("Section 6 salted commitment", wire, constant);
            if i == 0 {
                b.assert_eq("Section 6 public digest", wire, digest[j]);
            }
        }
    }
    let mut t = Transcript::new(&mut b, f.modulus)?;
    t.constant(&mut b, b"mode", DOMAIN);
    for (label, value) in [
        b"prior/a".as_slice(),
        b"prior/shape",
        b"inputs/X",
        b"inputs/V",
    ]
    .into_iter()
    .zip(expected)
    {
        t.constant(&mut b, label, &value);
    }
    let batch: Vec<_> = (0..cap.slots.ilog2())
        .map(|_| t.fold_challenge(&mut b, 1))
        .collect();
    let combined = f.alloc_private(&b);
    t.scalar(&mut b, b"s6/combined", &combined);
    let crosses = (1 << g.packed_log) - 1;
    let eo = EoProof {
        positive: (0..crosses).map(|_| f.alloc_private(&b)).collect(),
        negative: (0..crosses).map(|_| f.alloc_private(&b)).collect(),
        rounds: (g.packed_log..g.logical_log)
            .map(|_| std::array::from_fn(|_| f.alloc_private(&b)))
            .collect(),
        value: f.alloc_private(&b),
        query: f.alloc_private(&b),
    };
    t.object(&mut b, b"packed-positive", &eo.positive);
    t.object(&mut b, b"packed-negative", &eo.negative);
    let packed = t.fold_challenge(&mut b, g.packed_log);
    let mut binary = Vec::new();
    for cross in &eo.rounds {
        t.object(&mut b, b"binary-cross", cross);
        binary.push(t.fold_challenge(&mut b, 1));
    }
    // The row sumcheck below checks this exact wire. The scalar EO replay
    // uses it as the single terminal term, with no hidden bucket expansion.
    let query = Query {
        claim: combined.clone(),
        terms: vec![Term {
            offset: 0,
            scale: eo.query.clone(),
            factors: vec![],
        }],
    };
    let terminal = collection_eo::verify(
        &b,
        f.modulus,
        g.logical_log,
        g.packed_log,
        &query,
        &eo,
        &packed,
        &binary,
    )?;
    t.scalar(&mut b, b"terminal-value", &eo.value);
    t.scalar(&mut b, b"terminal-query", &eo.query);
    let context = t.opening_context(&b, 0);
    let native_value = f.alloc_private(&b);
    let mut y = vec![packed];
    {
        let alg = PcsAlgebra::new(&b, f.modulus, f.degree, f.nonresidue);
        alg.assert_eq(
            "EO to PCS",
            &alg.mul(&native_value, &terminal.scale),
            &terminal.value,
        );
        for i in 1..g.packed_log {
            y.push(alg.mul(&y[i - 1], &y[i - 1]));
        }
    }
    y.extend(binary);
    absorb(&mut b, &mut t, b"s6/trace", roots[4]);
    let log = rows.ilog2() as usize;
    // 4 roots, depth cubic rounds plus 8 children per layer, then degree 6.
    let n = 4
        + (0..log).map(|depth| 4 * depth + 8).sum::<usize>()
        + 7 * log
        + widths.iter().sum::<usize>();
    let scalars: Vec<_> = (0..n).map(|_| f.alloc_private(&b)).collect();
    let mut input = scalars.iter().cloned();
    let reduced = section6_relation::reduce(
        &mut b,
        &mut t,
        f,
        cap.dimension_log,
        &batch,
        &y,
        [eo.query.clone(), combined.clone()],
        &mut input,
    )?;
    ensure!(input.next().is_none(), "excess Section 6 wires");
    let mut point = reduced.point;
    point.extend(reduced.column);
    let small = section6_aux::constrain(
        &mut b,
        ap,
        f,
        roots[1..].try_into()?,
        &point,
        &reduced.weights,
        &reduced.value,
        t.digest(),
    )?;
    let large = NativeWires::constrain_with_mode(
        &mut b,
        &pp,
        &setup,
        &shape,
        &roots[0],
        &context,
        &terminal.point_msb,
        &native_value,
        true,
    )?;
    dispatch::finalize(&b, &digest, &shape.rounds);
    Ok(Control {
        circuit: b.build(),
        field: f,
        geometry: g,
        public: s.value_root,
        digest,
        roots,
        salts,
        shape_digest,
        combined,
        eo,
        scalars,
        native_value,
        large,
        small,
    })
}

impl Control {
    pub fn fill<F: ShortBaseField<Extension = F>>(&self, dir: &Path) -> Result<WitnessFiller<'_>> {
        let field = self.field;
        ensure!(
            F::MODULUS == field.modulus as u128,
            "wrong native witness field"
        );
        let v: Private = serde_json::from_slice(&fs::read(dir.join("private.json"))?)?;
        ensure!(
            v.scalars.len() == self.scalars.len(),
            "wrong Section 6 scalar count"
        );
        let native = model_wire::decode_native::<F>(
            &self.geometry,
            field.degree,
            &[],
            &fs::read(dir.join("large.bin"))?,
        )?;
        let mut out = self.circuit.new_witness_filler();
        out.pack_bytes_le(&self.digest, &self.public);
        for (dst, src) in self
            .roots
            .iter()
            .zip(v.roots)
            .chain(self.salts.iter().zip(v.salts))
            .chain(std::iter::once((&self.shape_digest, v.shape_digest)))
        {
            for (&wire, bytes) in dst.iter().zip(src.chunks_exact(4)) {
                out[wire] = Word(u32::from_le_bytes(bytes.try_into()?) as u64);
            }
        }
        for (wires, bytes) in self
            .scalars
            .iter()
            .zip(v.scalars)
            .chain(std::iter::once((&self.combined, v.combined)))
        {
            field.fill(
                &mut out,
                wires,
                F::from_canonical_bytes(&bytes).context("invalid Section 6 scalar")?,
            );
        }
        for (wires, element) in self
            .eo
            .positive
            .iter()
            .zip(native.eo.positive)
            .chain(self.eo.negative.iter().zip(native.eo.negative))
            .chain(
                self.eo
                    .rounds
                    .iter()
                    .flatten()
                    .zip(native.eo.rounds.into_iter().flatten()),
            )
            .chain([
                (&self.eo.value, native.eo.value),
                (&self.eo.query, native.eo.query),
                (&self.native_value, native.interleaved.claimed_value),
            ])
        {
            field.fill(&mut out, wires, element);
        }
        self.large.fill(&mut out, &native.interleaved)?;
        self.small
            .fill::<F>(&mut out, &fs::read(dir.join("small.bin"))?)?;
        self.circuit.populate_wire_witness(&mut out)?;
        Ok(out)
    }
}
