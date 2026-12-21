//! Compose the M4 IOP directly with Iron Spartan. Only the algebraic
//! verifier runs in the wrapper. The trace and wrapper oracles share a
//! masked BaseFold opening, so no BaseFold verifier circuit is synthesized.
use crate::additive_fri::{OuterChallenger, OuterHashSuite};
use crate::{
    additive_fri::{self, LOG_RATE, MaskedProver, MaskedVerifier},
    binding::{Batches, Group, Layout, Statement},
    capture::Capture,
    control_shards::Shard,
    packed_projection::PackedProjection,
    path_step::Step,
    paths::PublicPath,
    shard_links::{self, Route},
};
use anyhow::{Context, Result, ensure};
use binius_alloc::GlobalAllocator;
use binius_core::{
    ValueTable, Word,
    constraint_system::{ConstraintSystem, InoutSegment},
};
use binius_field::{Field, Ghash128b as F, arch::OptimalPackedB128 as Packed};
use binius_iop::channel::{
    IOPVerifierChannel, TransparentEvalFn,
    oracle_setup::{DummyElem, OracleSetupChannel},
};
use binius_iop_prover::channel::IOPProverChannel;
use binius_ip::channel::WordIPVerifierChannel;
use binius_ip_prover::channel::{IPProverChannel, WordIPProverChannel};
use binius_m4_prover::IOPProver as ChipProver;
use binius_m4_verifier::{BatchCommitLayout, IOPVerifier as ChipVerifier};
use binius_prover::protocols::shift::KeyCollection;
use binius_spartan_frontend::{
    compiler::compile,
    constraint_system::{BlindingInfo, WitnessLayout},
};
use binius_spartan_prover::{
    IOPProver as OuterProver,
    wrapper::{ReplayChannel, ZKWrappedProverChannel},
};
use binius_spartan_verifier::{
    IOPVerifier as OuterVerifier,
    constraint_system::ConstraintSystemPadded,
    wrapper::{IronSpartanBuilderChannel, ZKWrappedVerifierChannel},
};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::protocols::shift::WiringEvalClaim;
use std::{collections::HashMap, ptr, sync::Arc, time::Instant};

/// Keep a fixed transcript for symbolic setup and replay. Conditioned on
/// success the first admissible candidate is uniform outside GF(2^64).
/// All three independent candidates lie in the subfield with probability 2^-192.
fn projection_challenge(candidates: [F; 3]) -> Result<F> {
    candidates
        .into_iter()
        .find(|x| x.pow([0, 1]) != *x)
        .context("no full-degree projection challenge")
}

// Jointly prove the operation projection, the source projection and
// the original public digest / cross-shard chains. Sampling alpha AFTER
// y prevents cancellation of the two y claims in characteristic two.
fn projection_target(digest: F, y: F, alpha: F) -> F {
    (F::ONE + alpha) * y + alpha * alpha * digest
}

/// A logical batch always has its own slot in the transcript. Only its
/// immutable verifier and prover templates can be reused across slots.
struct VerifierSlot {
    chip: Arc<ChipVerifier>,
    first_for_system: usize,
}

pub struct Verifier {
    chips: Vec<VerifierSlot>,
    binding: Layout,
    routes: Vec<Arc<Route>>,
    outer: OuterVerifier<F>,
    layout: Arc<WitnessLayout<F>>,
    pcs: MaskedVerifier,
}

pub struct Prover {
    chips: Vec<Arc<ChipProver>>,
    outer: OuterProver<F>,
    pcs: MaskedProver,
    recompute_merkle: bool,
}

/// The builder and prover replay only allocate the public target slot.
/// The actual verifier always recomputes the target from *its own* public
/// statement and FS samples. The proof contains no advice for this slot.
fn reduce<'a, C>(
    chips: &'a [VerifierSlot],
    binding: Layout,
    routes: &[Arc<Route>],
    channel: &mut C,
    y: F,
    public_target: impl FnOnce(&C, &[C::Elem; 3], Option<&C::Elem>) -> Result<(F, [F; 3])>,
) -> Result<Vec<WiringEvalClaim<'a, C::Elem>>>
where
    C: IOPVerifierChannel<F> + WordIPVerifierChannel<F>,
    C::Elem: From<F>,
{
    let mut traces = Vec::with_capacity(chips.len());
    let mut claims = Vec::with_capacity(chips.len());
    for VerifierSlot { chip, .. } in chips {
        let mut tap = Capture {
            inner: &mut *channel,
            first: None,
        };
        claims.push(chip.verify_chip(&mut tap)?);
        traces.push(tap.first.context("missing trace commitment")?);
    }
    // Sample only after all chip traces have been committed. The same
    // binding challenge is used on both sides of every private link.
    let challenges = channel.sample_array::<3>();
    let projected = binding.projected();
    let alpha = projected.map(|_| {
        channel.observe_one(y);
        let [a] = channel.sample_array::<1>();
        a
    });
    let (expected, public_coords) = public_target(channel, &challenges, alpha.as_ref())?;
    let target = channel.observe_one(expected);
    let operands = traces.into_iter().enumerate().map(|(index, trace)| {
        // Transparent coefficients only depend on public samples. Lift
        // them as constants to avoid recording arithmetic in the wrapper.
        let coords = public_coords.map(C::Elem::from);
        let eval: TransparentEvalFn<C::Elem> = if let Some(route) = routes.get(index) {
            let route = Arc::clone(route);
            Box::new(move |point| match projected {
                Some(pairs) => route.projected_evaluate(point, &coords[0], &coords[1], pairs),
                None => route.evaluate(point, &coords[0]),
            })
        } else {
            let slot = logical_index(index, routes.len());
            Box::new(move |point| binding.evaluate(slot, &coords, point))
        };
        (trace, eval)
    });
    channel.verify_multi_oracle_relation(operands, target)?;
    Ok(claims)
}

// A split control trace still has a single instance per shard.
// The hash and product batches follow the last control shard.
fn logical_index(index: usize, shards: usize) -> usize {
    if shards == 0 {
        index
    } else if index < shards {
        0
    } else {
        index + 1 - shards
    }
}

impl Verifier {
    pub(crate) fn new(step: &Step, paths: usize) -> Result<Self> {
        ensure!(paths >= 2 && paths.is_multiple_of(2), "invalid path count");
        Self::setup(step.circuit.constraint_system(), Layout::Paths(paths / 2))
    }

    pub fn for_openings(cs: &ConstraintSystem, count: usize) -> Result<Self> {
        ensure!(
            count >= 2 && count.is_power_of_two() && cs.n_inout > 0,
            "invalid opening batch"
        );
        cs.validate()?;
        Self::setup(
            cs,
            Layout::Openings {
                count,
                columns: cs.n_inout,
            },
        )
    }

    fn setup(cs: &ConstraintSystem, binding: Layout) -> Result<Self> {
        Self::setup_many(&[cs], binding, vec![])
    }

    pub(crate) fn for_collection(
        systems: [&ConstraintSystem; 3],
        groups: [Group; 2],
    ) -> Result<Self> {
        Self::with_shards(systems, groups, &[])
    }

    pub(crate) fn with_shards(
        systems: [&ConstraintSystem; 3],
        groups: [Group; 2],
        shards: &[Shard],
    ) -> Result<Self> {
        Self::setup_collection(
            &systems,
            Batches::full(groups),
            shards,
            systems[0].n_inout,
            systems[0].n_hidden_words(InoutSegment::Hidden),
            None,
        )
    }

    pub(crate) fn with_gather(
        systems: &[&ConstraintSystem],
        batches: Batches,
        shards: &[Shard],
        map: &crate::control_shards::Gather,
    ) -> Result<Self> {
        ensure!(!shards.is_empty(), "missing sparse control constraints");
        Self::setup_collection(
            systems,
            batches,
            shards,
            map.prefix,
            map.offsets.len(),
            map.pair_ids.as_deref(),
        )
    }

    fn setup_collection(
        systems: &[&ConstraintSystem],
        batches: Batches,
        shards: &[Shard],
        port_count: usize,
        hidden_words: usize,
        pair_ids: Option<&[u32]>,
    ) -> Result<Self> {
        let mut prefix = batches.prefix_words();
        if batches.projected {
            let ids = pair_ids.context("missing projected gather")?;
            let start = batches.prefix_words() / 2;
            ensure!(
                !shards.is_empty()
                    && ids.len() > start
                    && ids[..start].iter().copied().eq(0..start as u32)
                    && ids[start..].iter().all(|&id| id as usize >= start),
                "non-singleton auxiliary projection source"
            );
        }
        ensure!(
            systems.len() == 1 + batches.groups().count(),
            "wrong operation systems"
        );
        for (which, (g, cs)) in batches.groups().zip(&systems[1..]).enumerate() {
            ensure!(
                g.columns * batches.lanes(which) == cs.n_inout && g.columns > 0 && g.count > 0,
                "wrong port count"
            );
            prefix += g.columns * g.count.next_multiple_of(2);
        }
        let logical = pair_ids.map_or(port_count, |ids| 2 * ids.len());
        ensure!(logical == prefix, "unbound control ports");
        let binding = Layout::Collection(batches);
        let (mut parts, routes) = if shards.is_empty() {
            (vec![systems[0]], vec![])
        } else {
            let routes = shard_links::route(shards, hidden_words, port_count, pair_ids)?;
            (shards.iter().map(|s| &s.cs).collect(), routes)
        };
        // Compile the operation only once, then reuse its constraint system.
        // Each prove_chip call drops its local IntMul scratch before the next.
        parts.extend(std::iter::repeat_n(systems[1], batches.hashes()));
        parts.extend(std::iter::repeat_n(systems[2], batches.products()));
        if let Some(&sums) = systems.get(3) {
            parts.extend(std::iter::repeat_n(sums, batches.additions()));
        }
        if let Some(&dots) = systems.get(4) {
            parts.extend(std::iter::repeat_n(dots, batches.dot_batches()));
        }
        Self::setup_many(&parts, binding, routes)
    }

    fn chip_slots(
        systems: &[&ConstraintSystem],
        binding: Layout,
        shard_count: usize,
    ) -> Result<Vec<VerifierSlot>> {
        // All source systems are borrowed for this call. Addresses are
        // local identity keys only and never enter the proof or transcript.
        let mut sources = HashMap::new();
        let mut templates = HashMap::new();
        let mut chips = Vec::with_capacity(systems.len());
        for (index, &cs) in systems.iter().enumerate() {
            let first_for_system = *sources.entry(ptr::from_ref(cs)).or_insert(index);
            if index == first_for_system {
                cs.validate()?;
                ensure!(
                    cs.log_segment_words(InoutSegment::Hidden)
                        + binius_verifier::reduction::log_constraint_point(cs)
                        <= 41,
                    "wiring address exceeds 63 bits"
                );
            }
            // A short final batch needs its own verifier layout if its
            // padded size differs. The constraint system stays identical.
            let log_instances = binding.instances(logical_index(index, shard_count));
            let chip = templates
                .entry((first_for_system, log_instances))
                .or_insert_with(|| {
                    let layout = BatchCommitLayout::for_constraint_system(cs, log_instances);
                    Arc::new(ChipVerifier::new(cs.clone(), layout))
                });
            let layout = chip.layout();
            if systems.len() == 1 {
                eprintln!("step_and={}", cs.n_and_constraints());
                eprintln!("step_linear={}", cs.n_zero_constraints());
                eprintln!("trace_elements={}", layout.n_witness_elems);
            } else {
                eprintln!(
                    "chip={index} log_instances={} step_and={} step_linear={} step_imul={} trace_elements={}",
                    log_instances,
                    cs.n_and_constraints(),
                    cs.n_zero_constraints(),
                    cs.n_imul_constraints(),
                    layout.n_witness_elems
                );
            }
            chips.push(VerifierSlot {
                chip: Arc::clone(chip),
                first_for_system,
            });
        }
        Ok(chips)
    }

    fn setup_many(
        systems: &[&ConstraintSystem],
        binding: Layout,
        routes: Vec<Arc<Route>>,
    ) -> Result<Self> {
        let chips = Self::chip_slots(systems, binding, routes.len())?;
        let mut builder = IronSpartanBuilderChannel::<F>::new();
        // The wiring evaluation is entirely public and discharged in verify.
        let _ = reduce(
            &chips,
            binding,
            &routes,
            &mut builder,
            F::ZERO,
            |_, _, _| Ok((F::ZERO, [F::ZERO; 3])),
        )?;
        let (outer_cs, layout) = compile(builder.finish());
        let outer_cs = ConstraintSystemPadded::new(outer_cs, BlindingInfo::default());
        let layout = Arc::new(layout.with_blinding(*outer_cs.blinding_info()));
        let outer = OuterVerifier::new(outer_cs);
        eprintln!(
            "outer_mul={}",
            outer.constraint_system().mul_constraints().len()
        );

        // M4's standalone oracle schedule is non-hiding. Generate the joint
        // schedule in ZK mode, as in Binius64's zk_config at the pinned commit.
        let mut channel = OracleSetupChannel::new(true);
        IOPVerifierChannel::<F>::recv_oracle(
            &mut channel,
            outer.constraint_system().precommit_len(),
            true,
        )?;
        let _ = reduce(
            &chips,
            binding,
            &routes,
            &mut channel,
            F::ZERO,
            |_, _, _| Ok((F::ZERO, [F::ZERO; 3])),
        )?;
        let public = vec![DummyElem::<F>::default(); 1 << outer.constraint_system().log_public()];
        outer.verify((), &public, &mut channel)?;
        let schedule = channel.into_oracle_schedule();
        let mut cursor = 1;
        for VerifierSlot { chip, .. } in &chips {
            ensure!(
                schedule
                    .specs()
                    .get(cursor)
                    .is_some_and(|s| s.len == chip.layout().n_witness_elems),
                "missing M4 trace oracle"
            );
            cursor += 1 + usize::from(chip.constraint_system().n_imul_constraints() != 0);
        }
        ensure!(
            schedule.specs().len() == cursor + 2 && schedule.specs().iter().all(|s| s.is_zk),
            "expected masked precommit, M4 traces and lookups, private and mask oracles"
        );
        let pcs = additive_fri::compile(schedule)?;
        Ok(Self {
            chips,
            binding,
            routes,
            outer,
            layout,
            pcs,
        })
    }

    pub(crate) fn verify(&self, paths: &[PublicPath], proof: Vec<u8>) -> Result<()> {
        self.verify_bound(Statement::Paths(paths), proof)
    }

    pub fn verify_openings(&self, rows: &[Vec<Word>], proof: Vec<u8>) -> Result<()> {
        self.verify_bound(Statement::Openings(rows), proof)
    }

    pub(crate) fn verify_collection(&self, words: &[Word; 8], proof: Vec<u8>) -> Result<()> {
        self.verify_bound(Statement::Collection(words), proof)
    }

    fn statement_words(&self, statement: Statement<'_>) -> Result<Vec<Word>> {
        let mut words = statement.words(self.binding)?;
        if !self.routes.is_empty() {
            words.push(Word(u64::from_le_bytes(*b"QASHRD01")));
            words.push(Word(self.routes.len() as u64));
        }
        Ok(words)
    }

    fn verify_bound(&self, statement: Statement<'_>, mut proof: Vec<u8>) -> Result<()> {
        let words = self.statement_words(statement)?;
        // The public projection is physically first for streaming. It is
        // absorbed only after deriving z from the committed traces.
        let y = if self.binding.projected().is_some() {
            ensure!(proof.len() > 16, "truncated projection");
            let y = F::new(u128::from_le_bytes(proof[..16].try_into()?));
            proof.drain(..16);
            y
        } else {
            F::ZERO
        };
        let mut transcript = VerifierTranscript::new(OuterChallenger::default(), proof);
        let channel = self
            .pcs
            .create_channel_from_transcript::<OuterHashSuite, OuterChallenger, _>(&mut transcript);
        let mut wrapped =
            ZKWrappedVerifierChannel::new(channel, &self.outer, Arc::clone(&self.layout))?;
        wrapped.observe_words(&words);
        let claims = reduce(
            &self.chips,
            self.binding,
            &self.routes,
            &mut wrapped,
            y,
            |channel, coords, alpha| {
                let point = coords.each_ref().map(|coord| channel.public_value(coord));
                let [Some(c0), Some(c1), Some(c2)] = point else {
                    anyhow::bail!("nonpublic projection challenge")
                };
                let raw = [c0, c1, c2];
                if let Some(a) = alpha {
                    let z = projection_challenge(raw)?;
                    let a = channel
                        .public_value(a)
                        .context("nonpublic projection batching challenge")?;
                    let coords = [z, a, F::ZERO];
                    Ok((projection_target(statement.target(coords), y, a), coords))
                } else {
                    Ok((statement.target(raw), raw))
                }
            },
        )?;
        // A public claim is always checked, including when the gate
        // computation has successfully verified in the symbolic wrapper.
        let read = |elem| {
            wrapped
                .public_value(elem)
                .context("nonpublic wiring evaluation")
        };
        for claim in &claims {
            WiringEvalClaim {
                eval_fn: claim.eval_fn,
                inputs: claim.inputs.iter().map(read).collect::<Result<Vec<_>>>()?,
                claimed: read(&claim.claimed)?,
            }
            .check_native()?;
        }
        wrapped.finish()?;
        transcript.finalize()?;
        Ok(())
    }
}

impl Prover {
    fn chip_slots(slots: &[VerifierSlot]) -> Vec<Arc<ChipProver>> {
        // Binius M4's prover stores just the single-instance constraints
        // and shift keys. It reads the instance count from each fresh table.
        let mut chips: Vec<Arc<ChipProver>> = Vec::with_capacity(slots.len());
        for slot in slots {
            let chip = if chips.len() == slot.first_for_system {
                let keys =
                    KeyCollection::build(slot.chip.constraint_system(), InoutSegment::Hidden);
                Arc::new(ChipProver::new((*slot.chip).clone(), keys))
            } else {
                Arc::clone(&chips[slot.first_for_system])
            };
            chips.push(chip);
        }
        chips
    }

    pub fn new(verifier: &Verifier) -> Self {
        let chips = Self::chip_slots(&verifier.chips);
        let outer = OuterProver::new(verifier.outer.constraint_system().clone());
        let pcs = additive_fri::prover(&verifier.pcs);
        Self {
            chips,
            outer,
            pcs,
            recompute_merkle: false,
        }
    }

    /// Recomputing the Merkle trees changes only the prover's storage policy.
    /// The masked BaseFold rounds themselves must still coexist before finish.
    pub(crate) fn for_outer(verifier: &Verifier) -> Result<Self> {
        let layouts = verifier.pcs.layouts();
        ensure!(
            layouts.iter().all(|round| round.is_zk),
            "unmasked outer round"
        );
        let elements: u128 = layouts.iter().map(|round| 1u128 << round.log_len).sum();
        // One field element per message and mask entry, plus an interleaved
        // codeword of 2 * 2^LOG_RATE elements per entry. Excludes trees,
        // transparent weights, the compiled circuit, and temporary buffers.
        let bytes = elements * (2 + (2 << LOG_RATE)) * size_of::<F>() as u128;
        eprintln!(
            "outer_merkle=bounded-or-recompute rounds={} retained_basefold_bytes={bytes}",
            layouts.len()
        );
        if let Some(limit) = std::env::var_os("PARCOMM_OUTER_MEMORY_BYTES") {
            let limit = limit
                .to_str()
                .context("invalid outer memory limit")?
                .parse::<u128>()?;
            ensure!(
                bytes <= limit,
                "retained BaseFold data alone exceeds the requested limit of {limit} bytes"
            );
        }
        let mut prover = Self::new(verifier);
        prover.recompute_merkle = true;
        Ok(prover)
    }

    pub(crate) fn prove(
        &self,
        verifier: &Verifier,
        paths: &[PublicPath],
        table: ValueTable<Vec<Word>>,
    ) -> Result<Vec<u8>> {
        self.prove_bound(
            verifier,
            Statement::Paths(paths),
            &mut std::iter::once(Ok(table)),
            None,
        )
    }

    pub fn prove_openings(
        &self,
        verifier: &Verifier,
        rows: &[Vec<Word>],
        table: ValueTable<Vec<Word>>,
    ) -> Result<Vec<u8>> {
        self.prove_bound(
            verifier,
            Statement::Openings(rows),
            &mut std::iter::once(Ok(table)),
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn prove_collection(
        &self,
        verifier: &Verifier,
        words: &[Word; 8],
        tables: &mut dyn Iterator<Item = Result<ValueTable<Vec<Word>>>>,
    ) -> Result<Vec<u8>> {
        self.prove_bound(verifier, Statement::Collection(words), tables, None)
    }

    pub(crate) fn prove_bound(
        &self,
        verifier: &Verifier,
        statement: Statement<'_>,
        tables: &mut dyn Iterator<Item = Result<ValueTable<Vec<Word>>>>,
        projection: Option<PackedProjection>,
    ) -> Result<Vec<u8>> {
        let projected = verifier.binding.projected();
        ensure!(
            projected == projection.as_ref().map(|p| p.ids.len()),
            "wrong projection layout"
        );
        let words = verifier.statement_words(statement)?;
        ensure!(
            self.chips.len() == verifier.chips.len(),
            "incompatible M4 schedule"
        );
        let start = Instant::now();
        let mut transcript = ProverTranscript::new(OuterChallenger::default());
        let mut rng = rand::rng();
        let alloc = GlobalAllocator;
        let merkle = crate::outer_merkle::OuterMerkle::new(&mut transcript, self.recompute_merkle);
        let channel = self.pcs.create_channel(merkle, &mut rng, alloc);
        let mut wrapped = ZKWrappedProverChannel::new(
            channel,
            &self.outer,
            Arc::clone(&verifier.layout),
            &alloc,
            &mut rng,
            |replay: &mut ReplayChannel<F>| {
                let _ = reduce(
                    &verifier.chips,
                    verifier.binding,
                    &verifier.routes,
                    replay,
                    F::ZERO,
                    |_, _, _| Ok((F::ZERO, [F::ZERO; 3])),
                )
                .expect("fixed M4 replay");
            },
        );
        wrapped.observe_words(&words);
        let mut traces = Vec::new();
        let profile = std::env::var("PARCOMM_OUTER_CHIP_PROFILE").as_deref() == Ok("1");
        for (index, (chip, expected)) in self.chips.iter().zip(&verifier.chips).enumerate() {
            let begin = profile.then(Instant::now);
            let table = tables.next().context("missing M4 table")??;
            if let Some(t) = begin {
                eprintln!("m4_populate_ns={}", t.elapsed().as_nanos());
            }
            ensure!(
                binius_m4_prover::commit_layout(&table) == *expected.chip.layout(),
                "incompatible M4 table"
            );
            let mut tap = Capture {
                inner: &mut wrapped,
                first: None,
            };
            chip.prove_chip::<Packed, _, _, _>(&table, &mut tap, &alloc);
            traces.push(tap.first.context("missing M4 trace handle")?);
            if let Some(begin) = begin {
                eprintln!(
                    "m4_chip={index} populate_and_prove_s={:.9}",
                    begin.elapsed().as_secs_f64()
                );
            }
        }
        ensure!(tables.next().is_none(), "unexpected extra M4 table");
        let links_start = profile.then(Instant::now);
        let raw = wrapped.sample_array::<3>();
        let (challenges, target, y) = if let Some(inputs) = projection {
            let z = projection_challenge(raw)?;
            let y = inputs.evaluate(z)?;
            wrapped.observe_one(y);
            let [alpha] = wrapped.sample_array::<1>();
            let coords = [z, alpha, F::ZERO];
            (
                coords,
                projection_target(statement.target(coords), y, alpha),
                Some(y),
            )
        } else {
            (raw, statement.target(raw), None)
        };
        wrapped.observe_one(target);
        let operands = traces.into_iter().enumerate().map(|(index, trace)| {
            let log_len = verifier.chips[index].chip.layout().log_witness_elems;
            let weights = if let Some(route) = verifier.routes.get(index) {
                match projected {
                    Some(pairs) => {
                        route.projected_weights(log_len, challenges[0], challenges[1], pairs)
                    }
                    None => route.weights(log_len, challenges[0]),
                }
            } else {
                verifier.binding.weights(
                    logical_index(index, verifier.routes.len()),
                    log_len,
                    challenges,
                )
            };
            (trace, weights)
        });
        wrapped.prove_multi_oracle_relation(operands, target);
        if let Some(begin) = links_start {
            eprintln!("m4_links_s={:.9}", begin.elapsed().as_secs_f64());
        }
        eprintln!("masked_m4_and_links_s={:.9}", start.elapsed().as_secs_f64());
        let start = Instant::now();
        wrapped.finish(rng)?;
        let mut proof = transcript.finalize();
        if let Some(y) = y {
            proof.splice(..0, u128::from(y).to_le_bytes());
        }
        eprintln!(
            "spartan_and_joint_pcs_s={:.9}",
            start.elapsed().as_secs_f64()
        );
        Ok(proof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_uses_first_full_degree_challenge() {
        let z = F::new(2);
        let mut small = z;
        for _ in 0..64 {
            small *= small;
        }
        let small = small + z;
        assert!(projection_challenge([F::ZERO, small, F::ONE]).is_err());
        assert_eq!(projection_challenge([small, z, z + F::ONE]).unwrap(), z);
    }

    #[test]
    fn templates_keep_tail_layouts_and_distinct_systems_separate() -> Result<()> {
        let step = Step::new();
        let cs = step.circuit.constraint_system();
        let distinct = cs.clone();
        // Slots 1..=3 are 4, 4 and 2 instances of the same system. The
        // fourth operation slot is a different system with 4 instances.
        let group = |count| Group {
            count,
            columns: cs.n_inout,
        };
        let batches = Batches::full([group(10), group(4)]).with_hash_log(2)?;
        let slots = Verifier::chip_slots(
            &[&distinct, cs, cs, cs, &distinct],
            Layout::Collection(batches),
            0,
        )?;
        assert_eq!(slots.len(), 5);
        assert!(Arc::ptr_eq(&slots[1].chip, &slots[2].chip));
        assert!(!Arc::ptr_eq(&slots[1].chip, &slots[3].chip));
        assert!(!Arc::ptr_eq(&slots[1].chip, &slots[4].chip));
        assert_eq!(slots[1].chip.layout().log_instances, 2);
        assert_eq!(slots[3].chip.layout().log_instances, 1);
        let provers = Prover::chip_slots(&slots);
        assert_eq!(provers.len(), slots.len());
        assert!(Arc::ptr_eq(&provers[1], &provers[2]));
        assert!(Arc::ptr_eq(&provers[1], &provers[3]));
        assert!(!Arc::ptr_eq(&provers[1], &provers[4]));
        assert!(Arc::ptr_eq(&provers[0], &provers[4]));
        Ok(())
    }
}
