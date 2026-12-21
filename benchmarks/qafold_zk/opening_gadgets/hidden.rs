//! Private matrix collection statement. Only the capacities, protocol parameters
//! and four independently salted commitments cross the verifier boundary.
use crate::{
    collection_eo,
    collection_transcript::Transcript,
    hashes::{self, Blake3},
    hidden_layout, hidden_query,
    model_collection::CollectionCircuit,
    model_opening::{FieldShape, OpeningShape},
    model_pcs::{RootWires, hiding_digest},
    model_wire::{Claim, Commitment, Config, Geometry, ModelField, make_buckets},
};
use anyhow::{Result, ensure};
use binius_core::Word;
use binius_frontend::{CircuitBuilder, Wire, WitnessFiller};
use mikros_qafold::ShortBaseField;
use mikros_qafold::{Digest, ProtocolHash};
use serde::{Deserialize, Serialize};

pub type Salt = [u8; 32];
const DOMAINS: [&[u8]; 3] = [b"ParComm/v4/C_S", b"ParComm/v4/C_X", b"ParComm/v4/C_V"];

mod digest_hex {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};
    pub fn serialize<S: Serializer>(v: &[u8; 32], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&hex::encode(v))
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        let text = String::deserialize(d)?;
        let mut out = [0; 32];
        hex::decode_to_slice(&text, &mut out).map_err(D::Error::custom)?;
        if hex::encode(out) != text {
            return Err(D::Error::custom("noncanonical hex"));
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Capacity {
    pub slots: usize,
    pub dimension_log: usize,
    pub logical_log: usize,
    pub max_entries: u64,
}

impl Capacity {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (2..=65536).contains(&self.slots)
                && self.slots.is_power_of_two()
                && (4..=30).contains(&self.dimension_log)
                && (10..=37).contains(&self.logical_log),
            "invalid public slot or dimension bound"
        );
        let logical = 1u64 << self.logical_log;
        ensure!(
            (1..=logical).contains(&self.max_entries)
                && self.max_entries as u128 <= (self.slots as u128) << (2 * self.dimension_log),
            "invalid public entry bound"
        );
        // sigma = 4. Round the rational 256 N_hat / 225 up to a power of two.
        ensure!(
            (256 * self.max_entries).div_ceil(225).next_power_of_two() == logical,
            "BVA capacity differs from the declared entry bound"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prior {
    pub version: u32,
    pub field: ModelField,
    pub capacity: Capacity,
    pub config: Config,
    #[serde(with = "digest_hex")]
    pub parameter_digest: [u8; 32],
    #[serde(with = "digest_hex")]
    pub digest: [u8; 32],
    #[serde(with = "digest_hex")]
    pub shape_digest: [u8; 32],
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expected {
    #[serde(with = "digest_hex")]
    pub point_digest: [u8; 32],
    #[serde(with = "digest_hex")]
    pub value_digest: [u8; 32],
}

fn commitment(domain: &[u8], context: &[u8; 32], salt: &Salt, array: &[u8]) -> [u8; 32] {
    let mut h = ProtocolHash::new();
    h.update(domain);
    h.update(context);
    h.update(salt);
    h.update(array);
    h.finalize().into()
}

impl Prior {
    pub fn geometry(&self) -> Result<Geometry> {
        self.capacity.validate()?;
        let c = &self.config;
        let logical_log = self.capacity.logical_log;
        ensure!(
            self.version == 4
                && (10..=30).contains(&c.chunk_log)
                && (1..=7).contains(&c.interleave_log)
                && logical_log - c.interleave_log <= Geometry::MAX_COLUMN_INPUT_LOG
                && (1..=6).contains(&c.packed_log)
                && c.query_rf_bits == 100
                && c.merged_switches <= 2
                && (1..=if c.merged_switches == 1 { 21 } else { 16 }).contains(&c.terminal_log)
                && (c.merged_switches == 0
                    || logical_log
                        == self.field.lanes().ilog2() as usize
                            + (1 + c.merged_switches) * c.interleave_log
                            + c.terminal_log),
            "unsupported hidden profile"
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

    fn context(&self) -> Result<[u8; 32]> {
        Ok(ProtocolHash::digest(serde_json::to_vec(&(
            self.version,
            self.field,
            self.capacity,
            &self.config,
            self.parameter_digest,
            self.digest,
        ))?)
        .into())
    }

    pub fn commit(
        field: ModelField,
        capacity: Capacity,
        native: &Commitment,
        salt: &Salt,
        shape_salt: &Salt,
    ) -> Result<Self> {
        capacity.validate()?;
        ensure!(
            native.version == 3
                && native.roots.len() == 1
                && !native.shapes.is_empty()
                && native.shapes.len() <= capacity.slots,
            "invalid native collection"
        );
        let mut prior = Self {
            version: 4,
            field,
            capacity,
            config: native.config.clone(),
            parameter_digest: native.parameter_digest,
            digest: hiding_digest(&native.roots[0], salt),
            shape_digest: [0; 32],
        };
        prior.geometry()?;
        let mut count = 0u128;
        for s in &native.shapes {
            ensure!(
                (1..=1 << capacity.dimension_log).contains(&s.rows)
                    && (1..=1 << capacity.dimension_log).contains(&s.cols),
                "shape outside capacity"
            );
            count += (s.rows as u128) * (s.cols as u128);
        }
        ensure!(
            count <= capacity.max_entries as u128
                && make_buckets(&native.shapes)?.0 <= 1 << capacity.logical_log,
            "entry count outside capacity"
        );
        prior.shape_digest = commitment(
            DOMAINS[0],
            &prior.context()?,
            shape_salt,
            &shape_bytes(native, capacity.slots),
        );
        Ok(prior)
    }
}

fn shape_bytes(native: &Commitment, slots: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(16 * slots);
    for s in &native.shapes {
        data.extend_from_slice(&(s.rows as u64).to_le_bytes());
        data.extend_from_slice(&(s.cols as u64).to_le_bytes());
    }
    data.resize(16 * slots, 0);
    data
}

/// Private prover state. Never deserialize this type at the verification boundary.
pub struct Private {
    arrays: [Vec<u8>; 3],
    salts: [Salt; 3],
}

impl Private {
    pub fn bind(
        prior: &Prior,
        native: &Commitment,
        claims: &[Claim],
        root_salt: &Salt,
        salts: [Salt; 3],
    ) -> Result<(Self, Expected)> {
        ensure!(
            Prior::commit(prior.field, prior.capacity, native, root_salt, &salts[0])? == *prior,
            "private collection differs from prior"
        );
        ensure!(claims.len() == native.shapes.len(), "incorrect claim count");
        let cap = prior.capacity;
        let mut points = Vec::new();
        let mut values = Vec::new();
        let width = 16 / prior.field.lanes();
        let modulus = if width == 2 {
            crate::field::F65521
        } else {
            crate::field::KOALA_BEAR
        };
        for (s, c) in native.shapes.iter().zip(claims) {
            for word in c.row.iter().chain(&c.col).chain(std::iter::once(&c.value)) {
                for limb in word.chunks_exact(width) {
                    let mut x = [0; 8];
                    x[..width].copy_from_slice(limb);
                    ensure!(
                        u64::from_le_bytes(x) < modulus,
                        "noncanonical private claim"
                    );
                }
            }
            for (axis, coordinates) in [(s.rows, &c.row), (s.cols, &c.col)] {
                ensure!(
                    coordinates.len() == axis.next_power_of_two().ilog2() as usize,
                    "bad point dimension"
                );
                let end = points.len() + 16 * cap.dimension_log;
                for x in coordinates {
                    points.extend_from_slice(x);
                }
                points.resize(end, 0);
            }
            values.extend_from_slice(&c.value);
        }
        points.resize(32 * cap.slots * cap.dimension_log, 0);
        values.resize(16 * cap.slots, 0);
        let context = prior.context()?;
        let expected = Expected {
            point_digest: commitment(DOMAINS[1], &context, &salts[1], &points),
            value_digest: commitment(DOMAINS[2], &context, &salts[2], &values),
        };
        Ok((
            Self {
                arrays: [shape_bytes(native, cap.slots), points, values],
                salts,
            },
            expected,
        ))
    }
}

pub struct Metadata {
    shapes: Vec<[Wire; 2]>,
    claims: Vec<collection_eo::Claim>,
    salts: [[Wire; 4]; 3],
    field: FieldShape,
}

impl Metadata {
    fn words(&self) -> [Vec<Wire>; 3] {
        [
            self.shapes.iter().flatten().copied().collect(),
            self.claims
                .iter()
                .flat_map(|c| c.row.iter().chain(&c.col).flatten().copied())
                .collect(),
            self.claims
                .iter()
                .flat_map(|c| c.value.iter().copied())
                .collect(),
        ]
    }

    fn widths(&self) -> [usize; 3] {
        [8, self.field.limb_bytes, self.field.limb_bytes]
    }

    pub fn fill(&self, filler: &mut WitnessFiller<'_>, data: &Private) -> Result<()> {
        for (i, list) in self.words().into_iter().enumerate() {
            let width = self.widths()[i];
            ensure!(
                list.len() * width == data.arrays[i].len(),
                "wrong private array length"
            );
            for (wire, bytes) in list.into_iter().zip(data.arrays[i].chunks_exact(width)) {
                let mut word = [0; 8];
                word[..width].copy_from_slice(bytes);
                filler[wire] = Word(u64::from_le_bytes(word));
            }
            filler.pack_bytes_le(&self.salts[i], &data.salts[i]);
        }
        Ok(())
    }

    /// Bind the private arrays and derive the canonical bucket wires in
    /// the same circuit. This also allows testing the relation without PCS setup.
    pub fn constrain(
        builder: &mut CircuitBuilder,
        prior: &Prior,
        expected: &Expected,
        field: FieldShape,
    ) -> Result<(Self, Vec<hidden_layout::Bucket>)> {
        prior.geometry()?;
        let cap = prior.capacity;
        ensure!(
            field.degree == prior.field.lanes() && field.degree * field.limb_bytes == 16,
            "wrong private claim encoding"
        );
        let mut shapes = Vec::with_capacity(cap.slots);
        let mut claims = Vec::with_capacity(cap.slots);
        let zero = builder.add_constant_64(0);
        for _ in 0..cap.slots {
            let shape = [builder.add_witness(), builder.add_witness()];
            let axis = |len| {
                (0..cap.dimension_log)
                    .map(|bit| {
                        let coordinate = field.alloc_private(builder);
                        let used = builder.icmp_ult(builder.add_constant_64(1 << bit), len);
                        for &word in &coordinate {
                            builder.assert_zero(
                                "right-padded point",
                                builder.select(used, zero, word),
                            );
                        }
                        coordinate
                    })
                    .collect()
            };
            let value = field.alloc_private(builder);
            let active = builder.icmp_ne(shape[0], zero);
            for &word in &value {
                builder.assert_zero("inactive value", builder.select(active, zero, word));
            }
            claims.push(collection_eo::Claim {
                row: axis(shape[0]),
                col: axis(shape[1]),
                value,
            });
            shapes.push(shape);
        }
        let salts = std::array::from_fn(|_| std::array::from_fn(|_| builder.add_witness()));
        let meta = Self {
            shapes,
            claims,
            salts,
            field,
        };
        let context = prior.context()?;
        let digests = [
            prior.shape_digest,
            expected.point_digest,
            expected.value_digest,
        ];
        for (i, list) in meta.words().into_iter().enumerate() {
            let mut h = Blake3::new(builder);
            h.append_const(builder, DOMAINS[i]);
            h.append_const(builder, &context);
            let salt = hashes::word_bytes(builder, &meta.salts[i], 8);
            h.absorb(builder, &salt);
            let bytes = hashes::word_bytes(builder, &list, meta.widths()[i]);
            h.absorb(builder, &bytes);
            let computed = h.finish(builder);
            for (wire, chunk) in computed.into_iter().zip(digests[i].chunks_exact(4)) {
                let constant =
                    builder.add_constant_64(u32::from_le_bytes(chunk.try_into()?).into());
                builder.assert_eq("private metadata commitment", wire, constant);
            }
        }
        let tiles = hidden_layout::constrain(
            builder,
            &meta.shapes,
            cap.dimension_log,
            cap.logical_log,
            cap.max_entries,
        );
        Ok((meta, tiles))
    }
}

/// This constructor has no parameter for private data. Even the number of
/// matrices and the number of sampled rows follow only the public capacities.
pub fn prepare<F: ShortBaseField<Extension = F>>(
    prior: &Prior,
    expected: &Expected,
) -> Result<(CollectionCircuit, Metadata)> {
    prepare_impl::<F, false>(prior, expected)
}

/// Same private v4 statement with a different terminal projection circuit.
pub fn prepare_shared<F: ShortBaseField<Extension = F>>(
    prior: &Prior,
    expected: &Expected,
) -> Result<(CollectionCircuit, Metadata)> {
    prepare_impl::<F, true>(prior, expected)
}

fn prepare_impl<F: ShortBaseField<Extension = F>, const SHARE: bool>(
    prior: &Prior,
    expected: &Expected,
) -> Result<(CollectionCircuit, Metadata)> {
    let g = prior.geometry()?;
    let (parameters, setup) = CollectionCircuit::parameters::<F>(prior.field, &g)?;
    ensure!(
        parameters.parameter_digest == prior.parameter_digest,
        "incorrect parameter digest"
    );
    let shape = OpeningShape::from_parameters(&parameters)?;
    let field = shape.field;
    let top = shape
        .rounds
        .first()
        .ok_or_else(|| anyhow::anyhow!("empty opening geometry"))?;
    ensure!(
        field.degree == prior.field.lanes()
            && top.columns == 1 << g.interleave_log
            && top.message_rows * top.columns * field.degree == 1 << g.logical_log
            && parameters.security_bits == g.rf_bits
            && (g.merged_switches == 0 || shape.rounds.len() == 1 + g.merged_switches)
            && parameters.sequence.terminal_message_limit() == 1 << g.terminal_log,
        "wrong fixed-capacity PCS parameters"
    );
    let mut builder = CircuitBuilder::new();
    let root = RootWires::allocate(&mut builder);
    let (metadata, tiles) = Metadata::constrain(&mut builder, prior, expected, field)?;
    let cap = prior.capacity;
    let mut transcript = Transcript::new(&mut builder, field.modulus)?;
    transcript.constant(
        &mut builder,
        b"hidden-collection-v1",
        &serde_json::to_vec(prior)?,
    );
    transcript.constant(
        &mut builder,
        b"hidden-claims-v1",
        &serde_json::to_vec(expected)?,
    );
    let batch: Vec<_> = (0..cap.slots.ilog2())
        .map(|_| transcript.challenge(&mut builder, b"batch"))
        .collect();
    let padding: Vec<_> = (0..g.logical_log)
        .map(|_| transcript.challenge(&mut builder, b"padding-point"))
        .collect();
    let mix = transcript.nonzero(&mut builder, b"padding-mix");
    let circuit = CollectionCircuit::finish(
        builder,
        root,
        transcript,
        &g,
        &parameters,
        &setup,
        &shape,
        |builder, packed, binary| {
            let terminal = if SHARE {
                hidden_query::terminal_shared
            } else {
                hidden_query::terminal
            };
            Ok(terminal(
                builder,
                field,
                &metadata.claims,
                &tiles,
                &batch,
                &padding,
                &mix,
                packed,
                binary,
            ))
        },
    )?;
    Ok((circuit, metadata))
}
