//! End-to-end collection wrapper. All traces use InoutSegment::Hidden.
//! Only the first four control words and the statement digest are public.
use crate::packed_projection::PackedProjection;
#[path = "hash_paired.rs"]
mod hash_paired;
#[path = "packed_sums.rs"]
mod packed_sums;
use crate::{
    binding::{Batches, Group},
    control_shards::{self, Gather, Shard},
    zk_iop::{Prover, Verifier},
};
use anyhow::{Result, ensure};
use binius_alloc::GlobalAllocator;
use binius_core::{InoutSegment, ValueTable, ValueVecLayout, Word, constraint_system::ValueIndex};
use binius_frontend::{Circuit, CircuitBuilder, Wire};
use mikros_qafold::ShortBaseField;
use mikros_qafold::{Digest, ProtocolHash};
use opening_gadgets::{
    dispatch,
    hidden::{self, Expected, Metadata, Prior, Private},
    model_collection::{CollectionCircuit, PublicCommitment},
    model_wire::{Claim, ModelField, OpeningWitness},
    raw_field::{F65521, KOALA_BEAR, PrimeField},
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn shard_table(shard: &Shard, read: impl Fn(usize) -> Word) -> ValueTable<Vec<Word>> {
    let layout = ValueVecLayout {
        n_const: shard.cs.n_const(),
        n_inout: shard.cs.n_inout,
        n_witness: 0,
        n_internal: 0,
        n_scratch: 0,
    };
    let words = shard
        .pairs
        .iter()
        .flat_map(|&pair| [read(2 * pair), read(2 * pair + 1)])
        .collect::<Vec<_>>();
    ValueTable::from_hidden_words(layout, 0, words)
}

struct Operation {
    circuit: Circuit,
    ports: Vec<Wire>,
    group: Group,
}
impl Operation {
    fn new(builder: CircuitBuilder, ports: Vec<Wire>, count: usize) -> Result<Self> {
        let circuit = builder.build();
        ensure!(
            ports.len() == circuit.constraint_system().n_inout,
            "unexpected chip ports"
        );
        for (i, &wire) in ports.iter().enumerate() {
            ensure!(
                circuit.witness_index(wire) == ValueIndex::inout(i as u32),
                "reordered chip ports"
            );
        }
        Ok(Self {
            circuit,
            group: Group {
                count,
                columns: ports.len(),
            },
            ports,
        })
    }

    // Repeated operation templates are lane-independent. In projected
    // mode the control trace also constrains bit 63 of every raw word
    // to zero. The paired high lane alone carries the fresh mask bit.
    fn payload(b: &CircuitBuilder, ports: &[Wire], projected: bool) -> Vec<Wire> {
        if !projected {
            return ports.to_vec();
        }
        ports.iter().map(|&w| b.shr(b.shl(w, 1), 1)).collect()
    }

    #[cfg(test)]
    fn hash(count: usize) -> Result<Self> {
        Self::hash_mode(count, false)
    }

    fn hash_mode(count: usize, projected: bool) -> Result<Self> {
        let builder = CircuitBuilder::new();
        let raw: Vec<_> = (0..35).map(|_| builder.add_inout()).collect();
        let ports = Self::payload(&builder, &raw, projected);
        for &word in &ports {
            builder.assert_zero("canonical u32", builder.shr(word, 32));
        }
        let result = opening_gadgets::compress_cv(
            &builder,
            ports[..8].try_into().unwrap(),
            ports[8..24].try_into().unwrap(),
            ports[24],
            ports[25],
            ports[26],
        );
        for (v, &port) in result.into_iter().zip(&ports[27..]) {
            builder.assert_eq("compression result", v, port);
        }
        Self::new(builder, raw, count)
    }

    fn mul(count: usize, (p, n, nr): (u64, usize, u64)) -> Result<Self> {
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, p);
        let ports: Vec<_> = (0..3 * n).map(|_| builder.add_inout()).collect();
        for &word in &ports {
            field.constrain(word);
        }
        let result = field.ext_dot(&[ports[..n].to_vec()], &[ports[n..2 * n].to_vec()], n, nr);
        for (v, &port) in result.into_iter().zip(&ports[2 * n..]) {
            builder.assert_eq("extension product", v, port);
        }
        Self::new(builder, ports, count)
    }

    /// A single product or a fixed dot block. Every input must be canonical.
    /// A quotient check constrains the residue explicitly. Earlier versions
    /// instead equate it to the full word produced by canonical reduction.
    #[cfg(test)]
    fn folded(count: usize, params: (u64, usize, u64), terms: usize) -> Result<Self> {
        Self::folded_mode(count, params, terms, false)
    }

    fn folded_mode(
        count: usize,
        params: (u64, usize, u64),
        terms: usize,
        projected: bool,
    ) -> Result<Self> {
        Self::folded_impl(
            count,
            params,
            terms,
            projected,
            projected && cfg!(feature = "outer-grouped-products"),
        )
    }

    #[cfg(feature = "outer-single-packed")]
    fn direct_product(params: (u64, usize, u64), terms: usize) -> Result<Self> {
        Self::folded_impl(1, params, terms, false, true)
    }

    fn folded_impl(
        count: usize,
        (p, n, nr): (u64, usize, u64),
        terms: usize,
        projected: bool,
        grouped: bool,
    ) -> Result<Self> {
        ensure!(
            terms == 1 || terms == dispatch::DOT_TERMS,
            "invalid dot width"
        );
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, p);
        let raw: Vec<_> = (0..(2 * terms + 1) * n)
            .map(|_| builder.add_inout())
            .collect();
        let ports = Self::payload(&builder, &raw, projected);
        let (inputs, output) = ports.split_at(2 * n * terms);
        let karatsuba = grouped && !projected && cfg!(feature = "outer-karatsuba");
        if !karatsuba {
            for &wire in inputs {
                field.constrain(wire);
            }
        }
        let (x, y): (Vec<_>, Vec<_>) = inputs
            .chunks_exact(2 * n)
            .map(|pair| (pair[..n].to_vec(), pair[n..].to_vec()))
            .unzip();
        if karatsuba {
            field.constrain_karatsuba(&x, &y, nr, output);
        } else if grouped {
            field.constrain_ext_dot_grouped(&x, &y, nr, output);
        } else if projected && cfg!(feature = "outer-paired-operations") {
            field.constrain_ext_dot_quotient(&x, &y, nr, output);
        } else {
            let result = field.ext_dot_folded(&x, &y, n, nr);
            for (&word, &port) in result.iter().zip(output) {
                builder.assert_eq("folded extension output", word, port);
            }
        }
        Self::new(builder, raw, count)
    }

    #[cfg(test)]
    fn sums(count: usize, modulus: u64) -> Result<Self> {
        Self::sums_mode(count, modulus, false)
    }

    fn sums_mode(count: usize, modulus: u64, projected: bool) -> Result<Self> {
        if projected && cfg!(feature = "outer-packed-sums") {
            return Self::packed_sums(count, modulus);
        }
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, modulus);
        let raw: Vec<_> = (0..3).map(|_| builder.add_inout()).collect();
        let ports = Self::payload(&builder, &raw, projected);
        field.constrain(ports[0]);
        field.constrain(ports[1]);
        // Addition of canonical residues produces a canonical result. The
        // third port is tied to that exact word, including its high bits.
        builder.assert_eq("modular sum", field.add(ports[0], ports[1]), ports[2]);
        Self::new(builder, raw, count)
    }

    fn populate(&self, src: &[Word]) -> Result<ValueTable<Vec<Word>>> {
        let rows = self.group.count.next_multiple_of(2);
        ensure!(
            src.len() == rows * self.group.columns,
            "incomplete private ports"
        );
        self.populate_range(0, rows, |index| src[index])
    }

    fn populate_range(
        &self,
        start: usize,
        rows: usize,
        read: impl Fn(usize) -> Word + Send + Sync,
    ) -> Result<ValueTable<Vec<Word>>> {
        let stride = self.group.count.next_multiple_of(2);
        ensure!(
            start.is_multiple_of(2)
                && rows >= 2
                && rows.is_multiple_of(2)
                && start.checked_add(rows).is_some_and(|end| end <= stride),
            "invalid packed operation range"
        );
        // Padding consists of valid repeated operations. Only active pairs
        // get nonzero weights in the joint projection.
        if self.ports.len() != self.group.columns {
            // Physical port j holds a contiguous stripe of one logical
            // column. Its low/high M4 words always come from the same pair.
            let lanes = crate::binding::SUM_LANES;
            ensure!(
                self.group.columns == 3 && self.ports.len() == 3 * lanes,
                "invalid packed sum ports"
            );
            let instances = crate::binding::padded_rows(rows, lanes) / lanes;
            return Ok(self.circuit.populate_batch_parallel(
                &GlobalAllocator,
                instances.ilog2() as usize,
                |instance, filler| {
                    for (port, &wire) in self.ports.iter().enumerate() {
                        let row = (port % lanes) * instances + instance;
                        // Fill unused pairs with the last valid masked pair.
                        let local = if row < rows {
                            row
                        } else {
                            rows - 2 + instance % 2
                        };
                        filler[wire] = read((port / lanes) * stride + start + local);
                    }
                },
            )?);
        }
        let count = rows.next_power_of_two();
        let log = count.ilog2() as usize;
        if binius_m4_prover::m4_cpu_level() < 3 {
            return Ok(self.circuit.populate_batch_parallel(
                &GlobalAllocator,
                log,
                |index, filler| {
                    for (port, &wire) in self.ports.iter().enumerate() {
                        filler[wire] = read(port * stride + start + index % rows);
                    }
                },
            )?);
        }
        // Spread small batches over workers while retaining contiguous writes.
        // The padded range is shorter than two copies of the active rows.
        let workers = binius_utils::rayon::current_num_threads().max(1);
        let stripe = (count / workers.next_power_of_two()).clamp(8, 256);
        Ok(self.circuit.populate_batch_parallel_with_stripe_width(
            &GlobalAllocator,
            log,
            stripe,
            |index, filler| {
                let local = if index < rows { index } else { index - rows };
                let offset = start + local;
                for (port, &wire) in self.ports.iter().enumerate() {
                    filler[wire] = read(port * stride + offset);
                }
            },
        )?)
    }
}

pub struct Collection {
    control: CollectionCircuit,
    masks: dispatch::ProjectionMasks,
    metadata: Option<Metadata>,
    digest: [u8; 32],
    shards: Vec<Shard>,
    gather: Option<Gather>,
    batches: Batches,
    hash_calls: usize,
    ops: [Operation; 2],
    sums: Option<Operation>,
    dots: Option<Operation>,
    recompute_merkle: bool,
    words: [Word; 8],
    pub rounds: Vec<(usize, usize)>,
}

pub struct Run {
    pub setup: Duration,
    pub witness: Duration,
    pub prove: Duration,
    pub verify: Duration,
    pub proof: Vec<u8>,
}
impl Collection {
    pub fn prepare<F: ShortBaseField<Extension = F>>(
        public: &PublicCommitment,
        claims: &[Claim],
    ) -> Result<Self> {
        let (control, schedule) =
            dispatch::collect(|| CollectionCircuit::prepare::<F>(public, claims))?;
        let mut h = ProtocolHash::new();
        h.update(b"ParComm/M4/collection-v3/public/v1");
        h.update(serde_json::to_vec(&(public, claims))?);
        Self::from_control(
            control,
            schedule,
            None,
            public.field,
            public.digest,
            h.finalize().into(),
            None,
        )
    }

    pub fn prepare_hidden<F: ShortBaseField<Extension = F>>(
        prior: &Prior,
        expected: &Expected,
    ) -> Result<Self> {
        let build = || hidden::prepare::<F>(prior, expected);
        let ((control, metadata), schedule) = if cfg!(feature = "sparse-wiring") {
            dispatch::collect_sparse(cfg!(feature = "batch-additions"), build)?
        } else {
            dispatch::collect(build)?
        };
        let mut h = ProtocolHash::new();
        if cfg!(feature = "matrix-routing") && schedule.is_sparse() {
            h.update(b"ParComm/M4/collection-v4/hidden/matrix-routing/v1");
        } else if schedule.is_sparse() {
            h.update(b"ParComm/M4/collection-v4/hidden/sparse-wiring/v1");
        } else {
            h.update(b"ParComm/M4/collection-v4/hidden/v1");
        }
        h.update(serde_json::to_vec(&(prior, expected))?);
        Self::from_control(
            control,
            schedule,
            Some(metadata),
            prior.field,
            prior.digest,
            h.finalize().into(),
            None,
        )
    }

    /// The outer wire format fixes both the routing and the three row limits.
    /// Legacy feature flags and build environment must not change this circuit.
    pub(crate) fn prepare_outer<F: ShortBaseField<Extension = F>>(
        prior: &Prior,
        expected: &Expected,
        digest: [u8; 32],
    ) -> Result<Self> {
        let build = || {
            if cfg!(feature = "outer-shared-projections") {
                hidden::prepare_shared::<F>(prior, expected)
            } else {
                hidden::prepare::<F>(prior, expected)
            }
        };
        let ((control, metadata), schedule) = if cfg!(feature = "outer-projected-wiring") {
            dispatch::collect_projected(build)?
        } else if cfg!(feature = "outer-dot-blocks") {
            dispatch::collect_with_dots(build)?
        } else {
            dispatch::collect_sparse(true, build)?
        };
        ensure!(
            schedule.is_sparse()
                && schedule.additions > 0
                && !schedule.rounds.is_empty()
                && schedule.counts.iter().all(|&n| n > 0),
            "incomplete outer operation schedule"
        );
        Self::from_control(
            control,
            schedule,
            Some(metadata),
            prior.field,
            prior.digest,
            digest,
            Some(crate::outer::BATCH_LOGS),
        )
    }

    fn from_control(
        control: CollectionCircuit,
        schedule: dispatch::Schedule,
        metadata: Option<Metadata>,
        field: ModelField,
        root_digest: [u8; 32],
        digest: [u8; 32],
        fixed_logs: Option<[u8; 3]>,
    ) -> Result<Self> {
        schedule.check(&control.circuit)?;
        let expected = match field {
            ModelField::F65521Ext8 => (F65521, 8, 17),
            ModelField::KoalaBearExt4 => (KOALA_BEAR, 4, 3),
        };
        ensure!(expected == schedule.field, "incorrect repeated field");
        let [hashes, products] = schedule.counts;
        eprintln!("blake3_compressions={hashes} extension_products={products}");
        let projected = schedule.projected;
        ensure!(
            !projected || fixed_logs.is_some() && cfg!(feature = "outer-projected-wiring"),
            "projected port schedule requires projected outer protocol"
        );
        let mut schedule = schedule;
        let hash_op = if projected && cfg!(feature = "outer-paired-operations") {
            schedule.pad_paired_hash_columns()?;
            Operation::hash_paired(2 * hashes.div_ceil(4))?
        } else {
            Operation::hash_mode(hashes, projected)?
        };
        let ops = [
            hash_op,
            if fixed_logs.is_some() && cfg!(feature = "outer-folded-products") {
                Operation::folded_mode(products, expected, 1, projected)?
            } else {
                Operation::mul(products, expected)?
            },
        ];
        let groups = ops.each_ref().map(|op| op.group);
        let [hash_log, product_log, sum_log] = if let Some(logs) = fixed_logs {
            logs.map(|log| Some(usize::from(log)))
        } else if schedule.is_sparse() {
            [
                option_env!("PARCOMM_M4_HASH_LOG")
                    .map(str::parse)
                    .transpose()?,
                option_env!("PARCOMM_M4_PRODUCT_LOG")
                    .map(str::parse)
                    .transpose()?,
                option_env!("PARCOMM_M4_SUM_LOG")
                    .map(str::parse)
                    .transpose()?,
            ]
        } else {
            [None; 3]
        };
        let mut batches = match product_log {
            Some(log) => Batches::limited(groups, log)?,
            None => Batches::full(groups),
        };
        batches.projected = projected;
        if let Some(log) = hash_log {
            batches = batches.with_hash_log(log)?;
            eprintln!(
                "hash_batches={} product_batches={}",
                batches.hashes(),
                batches.products()
            );
        }
        let sums = if schedule.additions > 0 {
            ensure!(schedule.is_sparse(), "addition table needs sparse routing");
            let op = Operation::sums_mode(schedule.additions, expected.0, projected)?;
            batches.sums = Some(op.group);
            batches.packed_sums = projected && cfg!(feature = "outer-packed-sums");
            if let Some(log) = sum_log {
                batches = batches.with_sum_log(log)?;
            }
            eprintln!("modular_sums={}", op.group.count);
            Some(op)
        } else {
            None
        };
        let dots = if schedule.dots > 0 {
            ensure!(
                fixed_logs.is_some() && cfg!(feature = "outer-dot-blocks"),
                "unexpected dot table"
            );
            let op =
                Operation::folded_mode(schedule.dots, expected, dispatch::DOT_TERMS, projected)?;
            batches = batches.with_dots(op.group, crate::outer::DOT_BATCH_LOG)?;
            Some(op)
        } else {
            None
        };
        let words = std::array::from_fn(|i| {
            let src = if i < 4 {
                root_digest.as_slice()
            } else {
                digest.as_slice()
            };
            let start = 8 * (i % 4);
            Word(u64::from_le_bytes(
                src[start..start + 8].try_into().unwrap(),
            ))
        });
        let cs = control.circuit.constraint_system();
        let bits = cs.log_segment_words(InoutSegment::Hidden)
            + binius_verifier::reduction::log_constraint_point(cs);
        let (gather, shards) = if schedule.is_sparse() {
            let (map, shards) = control_shards::partition_sparse(
                cs,
                schedule.source_indices(&control.circuit),
                fixed_logs.is_some() || cfg!(feature = "matrix-routing"),
            )?;
            (Some(map), shards)
        } else if bits > 41 {
            (None, control_shards::partition(cs)?)
        } else {
            (None, vec![])
        };
        eprintln!("control_shards={}", shards.len().max(1));
        Ok(Self {
            control,
            masks: schedule.masks,
            metadata,
            digest: root_digest,
            shards,
            gather,
            batches,
            hash_calls: hashes,
            ops,
            sums,
            dots,
            recompute_merkle: fixed_logs.is_some(),
            words,
            rounds: schedule.rounds,
        })
    }

    pub fn counts(&self) -> [usize; 2] {
        [self.hash_calls, self.ops[1].group.count]
    }

    pub fn batch_counts(&self) -> [usize; 2] {
        [self.batches.hashes(), self.batches.products()]
    }

    /// Includes the four digest words. Counts depend only on the fixed circuit.
    pub fn port_counts(&self) -> [usize; 2] {
        match &self.gather {
            Some(map) => [map.logical_prefix(), map.prefix],
            None => [self.control.circuit.constraint_system().n_inout; 2],
        }
    }

    pub fn sum_counts(&self) -> [usize; 2] {
        [
            self.sums.as_ref().map_or(0, |op| op.group.count),
            self.batches.additions(),
        ]
    }

    pub fn dot_counts(&self) -> [usize; 2] {
        [
            self.dots.as_ref().map_or(0, |op| op.group.count),
            self.batches.dot_batches(),
        ]
    }

    pub fn control_count(&self) -> usize {
        self.shards.len().max(1)
    }
    fn setup(&self) -> Result<Verifier> {
        let systems = [
            self.control.circuit.constraint_system(),
            self.ops[0].circuit.constraint_system(),
            self.ops[1].circuit.constraint_system(),
        ];
        let groups = self.ops.each_ref().map(|op| op.group);
        if let Some(map) = &self.gather {
            let mut systems = systems.to_vec();
            if let Some(op) = &self.sums {
                systems.push(op.circuit.constraint_system());
            }
            if let Some(op) = &self.dots {
                systems.push(op.circuit.constraint_system());
            }
            Verifier::with_gather(&systems, self.batches, &self.shards, map)
        } else if self.shards.is_empty() {
            Verifier::for_collection(systems, groups)
        } else {
            Verifier::with_shards(systems, groups, &self.shards)
        }
    }

    fn tables<F: ShortBaseField<Extension = F>>(
        self,
        data: Option<&Private>,
        root: &[u8; 32],
        salt: &[u8; 32],
        witness: &OpeningWitness<F>,
    ) -> Result<(
        impl Iterator<Item = Result<ValueTable<Vec<Word>>>> + use<F>,
        Option<PackedProjection>,
    )> {
        let filler = self
            .control
            .fill_with(&self.digest, root, salt, witness, |filler| {
                self.masks.fill(filler);
                match (&self.metadata, data) {
                    (Some(meta), Some(private)) => meta.fill(filler, private),
                    (None, None) => Ok(()),
                    _ => anyhow::bail!("inconsistent collection privacy mode"),
                }
            })?;
        let values = filler.into_value_vec();
        self.control.circuit.constraint_system().verify(&values)?;
        let data = values.inout();
        ensure!(
            data.get(..4) == Some(&self.words[..4]),
            "unexpected digest encoding"
        );
        let mut tables = vec![];
        let hidden =
            &values.combined_witness()[self.control.circuit.constraint_system().n_const()..];
        let words = self
            .gather
            .as_ref()
            .map_or(hidden.len(), |g| g.offsets.len());
        let read = |index: usize| {
            // Only the high half of the final pair can be padding.
            if index == words && index % 2 == 1 {
                return Word(0);
            }
            match &self.gather {
                Some(g) => values.combined_witness()[g.offsets[index] as usize],
                None => hidden[index],
            }
        };
        if self.shards.is_empty() {
            ensure!(self.gather.is_none(), "missing routed control trace");
            tables.push(ValueTable::from_hidden_words(
                self.control.circuit.value_vec_layout().clone(),
                0,
                hidden.to_vec(),
            ));
        } else {
            for shard in &self.shards {
                tables.push(shard_table(shard, read));
            }
        }
        // Keep only the operation ports, not the expanded BLAKE3 / field
        // witnesses. Release the control circuit and routing map before
        // starting the first chip. The prover consumes exactly one table
        // at a time and keeps the existing joint masked opening.
        let ports = if let Some(map) = &self.gather {
            (0..map.prefix).map(read).collect::<Vec<_>>()
        } else {
            data.to_vec()
        };
        let ports = Arc::new(ports);
        let pair_ids = self.gather.and_then(|map| map.pair_ids).map(Arc::new);
        let batches = self.batches;
        let (ops, sums, dots) = (self.ops, self.sums, self.dots);
        let expected: usize = batches
            .groups()
            .map(|g| g.columns * g.count.next_multiple_of(2))
            .sum();
        let logical = pair_ids.as_ref().map_or(ports.len(), |ids| 2 * ids.len());
        let mut pos = batches.prefix_words();
        ensure!(logical == expected + pos, "unexpected operation port count");
        let projection = if batches.projected {
            Some(PackedProjection {
                ports: Arc::clone(&ports),
                ids: Arc::clone(
                    pair_ids
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("missing masked selector"))?,
                ),
            })
        } else {
            None
        };
        let operations = (1..=batches.tables()).map(move |slot| {
            let (which, start, rows) = batches.range(slot);
            let op = match which {
                2 => sums.as_ref(),
                3 => dots.as_ref(),
                _ => ops.get(which),
            }
            .ok_or_else(|| anyhow::anyhow!("missing operation table"))?;
            let stride = op.group.count.next_multiple_of(2);
            let end = pos + op.group.columns * stride;
            ensure!(end <= logical, "incomplete operation ports");
            let table = if let Some(ids) = &pair_ids {
                // Gather only this batch. The same public selector is used
                // transposed by shard_links for the joint opening.
                op.populate_range(start, rows, |i| {
                    let word = pos + i;
                    ports[2 * ids[word / 2] as usize + word % 2]
                })?
            } else if start == 0 && rows == stride {
                op.populate(&ports[pos..end])?
            } else {
                op.populate_range(start, rows, |i| ports[pos + i])?
            };
            if start + rows == stride {
                pos = end;
            }
            Ok(table)
        });
        Ok((tables.into_iter().map(Ok).chain(operations), projection))
    }

    pub fn prove<F: ShortBaseField<Extension = F>>(
        self,
        public: &PublicCommitment,
        root: &[u8; 32],
        salt: &[u8; 32],
        witness: &OpeningWitness<F>,
    ) -> Result<Run> {
        ensure!(public.digest == self.digest, "wrong root commitment");
        self.prove_inner(None, root, salt, witness)
    }

    pub fn prove_hidden<F: ShortBaseField<Extension = F>>(
        self,
        data: &Private,
        root: &[u8; 32],
        salt: &[u8; 32],
        witness: &OpeningWitness<F>,
    ) -> Result<Run> {
        self.prove_inner(Some(data), root, salt, witness)
    }

    fn prove_inner<F: ShortBaseField<Extension = F>>(
        self,
        data: Option<&Private>,
        root: &[u8; 32],
        salt: &[u8; 32],
        witness: &OpeningWitness<F>,
    ) -> Result<Run> {
        let start = Instant::now();
        let verifier = self.setup()?;
        let prover = if self.recompute_merkle {
            Prover::for_outer(&verifier)?
        } else {
            Prover::new(&verifier)
        };
        let setup = start.elapsed();
        let start = Instant::now();
        let words = self.words;
        let (tables, projection) = self.tables(data, root, salt, witness)?;
        let mut tables = Some(tables);
        let mut witness = start.elapsed();
        let mut deferred = Duration::ZERO;
        let start = Instant::now();
        let mut stream = std::iter::from_fn(|| {
            let begin = Instant::now();
            let table = tables.as_mut()?.next();
            if table.is_none() {
                // Release ports before the joint PCS opening.
                tables = None;
            }
            deferred += begin.elapsed();
            table
        });
        let proof = prover.prove_bound(
            &verifier,
            crate::binding::Statement::Collection(&words),
            &mut stream,
            projection,
        )?;
        let prove = start.elapsed() - deferred;
        witness += deferred;
        drop(prover);
        let start = Instant::now();
        verifier.verify_collection(&words, proof.clone())?;
        let verify = start.elapsed();
        Ok(Run {
            setup,
            witness,
            prove,
            proof,
            verify,
        })
    }

    pub(crate) fn into_verifier(self) -> Result<(Verifier, [Word; 8])> {
        let verifier = self.setup()?;
        Ok((verifier, self.words))
    }

    pub fn verify(self, proof: Vec<u8>) -> Result<(Duration, Duration)> {
        let start = Instant::now();
        let (verifier, words) = self.into_verifier()?;
        let setup = start.elapsed();
        let start = Instant::now();
        verifier.verify_collection(&words, proof)?;
        Ok((setup, start.elapsed()))
    }
}

#[cfg(test)]
#[path = "collection_splice.rs"]
mod splice;

#[cfg(all(test, feature = "outer-grouped-products"))]
#[test]
fn grouped_product_layouts_preserve_the_smaller_padded_sizes() -> Result<()> {
    use binius_m4_verifier::BatchCommitLayout;
    // Upper bounds in GF(2^128) elements per physical instance, including
    // power-of-two padding. Crossing either threshold doubles the buffer.
    for (params, padded) in [
        ((F65521, 8, 17), [128, 1024]),
        ((KOALA_BEAR, 4, 3), [64, 1024]),
    ] {
        for (terms, limit) in [1, dispatch::DOT_TERMS].into_iter().zip(padded) {
            let op = Operation::folded_mode(1024, params, terms, true)?;
            let layout =
                BatchCommitLayout::for_constraint_system(op.circuit.constraint_system(), 10);
            assert!((1usize << layout.log_witness_elems) <= 1024 * limit);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../opening_gadgets/projection_tests.rs"]
mod projection_tests;

#[cfg(feature = "outer-single-packed")]
#[path = "single.rs"]
pub(crate) mod single;

#[cfg(feature = "outer-section6")]
#[path = "section6.rs"]
pub mod section6;
