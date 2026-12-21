//! Authenticate repeated shift templates without expanding all their instances.
//!
//! Split a sparse address between template T (operand, shifts, low word and
//! row bits) and placement H (segment and remaining bits). For each group g
//! the original terms are exactly T_g x H_g, with multiplicities. Thus the
//! shift MLE is the flat remainder plus sum_g T_g(x_low) H_g(x_high).
//! A degree-two sumcheck leaves two sparse openings at the SAME group point.
//! Cross-template ports need their own split: their entire word address is
//! supplied by the placement, since ports need not follow a fixed stride.
use super::*;
use binius_core::{
    ValueIndex,
    constraint_system::{
        ValueSegment,
        implicit::{Family, Implicit, RowCounts},
    },
};
use std::collections::HashMap;
#[path = "control_tiles.rs"]
mod control_tiles;
#[path = "port_tiles.rs"]
mod port_tiles;

// Separate repeated calls from the single control circuit and short runs.
fn repeated(family: &Family) -> bool {
    family.instances >= 256
}

#[derive(Clone, Copy)]
struct Term {
    row: usize,
    op: u128,
    value: ValueIndex,
}

fn visit_template(family: &Family, mut emit: impl FnMut(usize, Term) -> Result<()>) -> Result<()> {
    let t = &family.template;
    let mut visit = |kind: usize, row: usize, operands: &[Operand]| -> Result<()> {
        let first: usize = OPERATION_ARITIES[..kind].iter().sum();
        for (offset, terms) in operands.iter().enumerate() {
            for term in terms {
                emit(
                    kind,
                    Term {
                        row,
                        op: (first + offset) as u128
                            | (term.inner().index() as u128) << LOG_OPERANDS
                            | (term.outer().index() as u128) << (LOG_OPERANDS + LOG_SHIFT_COUNT),
                        value: term.value_index,
                    },
                )?;
            }
        }
        Ok(())
    };
    for (i, row) in t.zero_constraints.iter().enumerate() {
        visit(0, i, &row.0)?;
    }
    for (i, row) in t.and_constraints.iter().enumerate() {
        visit(1, i, &row.0)?;
    }
    for (i, row) in t.imul_constraints.iter().enumerate() {
        visit(2, i, &row.0)?;
    }
    for (i, row) in t.bmul_constraints.iter().enumerate() {
        visit(3, i, &row.0)?;
    }
    Ok(())
}

fn resolve(cs: &Implicit, family: &Family, i: usize, value: ValueIndex) -> (bool, usize) {
    let absolute = cs.header.word_offset(family.resolve(i, value));
    match absolute.checked_sub(cs.header.n_public_values()) {
        Some(word) => (true, word),
        None => (false, absolute),
    }
}

struct Flat<'a> {
    cs: &'a Implicit,
    word_bits: usize,
    count: usize,
}

impl AddressStream for Flat<'_> {
    fn visit(&self, emit: &mut dyn FnMut(u128) -> Result<()>) -> Result<()> {
        if self.count == 0 {
            return Ok(());
        }
        let mut start = [0; 4];
        for family in &self.cs.families {
            let stride = family.template.row_counts();
            if !repeated(family) {
                for i in 0..family.instances {
                    visit_template(family, |kind, term| {
                        let (hidden, word) = resolve(self.cs, family, i, term.value);
                        let row = start[kind] + stride[kind] * i + term.row;
                        emit(
                            u128::from(hidden)
                                | term.op << 1
                                | (word as u128) << (1 + TERM_BITS)
                                | (row as u128) << (1 + TERM_BITS + self.word_bits),
                        )
                    })?;
                }
            }
            for k in 0..4 {
                start[k] += stride[k] * family.instances;
            }
        }
        ensure!(start == self.cs.counts, "wrong sparse layout");
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Split {
    term_bits: usize,
    word_bits: usize,
    row_bits: usize,
    w: usize,
    r: usize,
    ports: bool,
}

impl Split {
    fn low(self) -> usize {
        self.term_bits + self.w + self.r
    }
    fn high(self) -> usize {
        1 + self.word_bits - self.w + self.row_bits - self.r
    }

    fn project(self, inputs: &[F]) -> Result<[Vec<F>; 2]> {
        ensure!(
            inputs.len() == self.low() + self.high(),
            "invalid shift query width"
        );
        let (prefix, rows) = inputs.split_at(1 + self.term_bits + self.word_bits);
        let low = [&prefix[1..1 + self.term_bits + self.w], &rows[..self.r]].concat();
        let high = [
            &prefix[..1],
            &prefix[1 + self.term_bits + self.w..],
            &rows[self.r..],
        ]
        .concat();
        Ok([low, high])
    }
}

// Store one representative per group. Stream all placements in canonical
// group order; even on large models no per-instance address array is needed.
struct Group {
    id: usize,
    run: usize,
    family: usize,
    phase: usize,
    step: usize,
    first_row: usize,
    rows: usize,
    value: ValueIndex,
}

struct Placements {
    split: Split,
    groups: Vec<Group>,
    span: usize,
    tiles: Vec<u128>,
    tile_groups: usize,
    count: usize,
}

// Group IDs refer to families in the matching public circuit. Keeping
// indices instead of references lets setup hand the plan to the prover.
struct PlacementView<'a> {
    cs: &'a Implicit,
    data: &'a Placements,
}

impl AddressStream for PlacementView<'_> {
    fn visit(&self, emit: &mut dyn FnMut(u128) -> Result<()>) -> Result<()> {
        let s = self.data.split;
        for g in &self.data.groups {
            let family = &self.cs.families[g.family];
            let prefix = (g.id as u128) << s.high();
            for i in (g.phase..family.instances).step_by(g.step) {
                let row = g.first_row + i * g.rows;
                let (segment, addr) = resolve(self.cs, family, i, g.value);
                emit(
                    u128::from(segment)
                        | ((addr >> s.w) as u128) << 1
                        | ((row >> s.r) as u128) << (1 + s.word_bits - s.w)
                        | prefix,
                )?;
            }
        }
        self.data.tiles.visit(emit)
    }
}

impl Placements {
    fn group_count(&self) -> usize {
        self.groups.len().max(self.span) + self.tile_groups
    }
}

struct Factors {
    template: Vec<u128>,
    placement: Placements,
    routes: Option<Box<Factors>>,
}

fn period(stride: usize, bits: usize) -> usize {
    1 << bits.saturating_sub(stride.trailing_zeros() as usize)
}

impl Factors {
    fn new(word_bits: usize, row_bits: usize, ports: bool) -> Self {
        let split = Split {
            term_bits: TERM_BITS,
            word_bits,
            row_bits,
            ports,
            w: if ports { 0 } else { word_bits.min(7) },
            r: row_bits.min(if ports { 8 } else { 7 }),
        };
        Self {
            template: vec![],
            routes: None,
            placement: Placements {
                split,
                groups: vec![],
                span: 0,
                tile_groups: 0,
                tiles: vec![],
                count: 0,
            },
        }
    }

    fn authenticated_terms(&self) -> usize {
        self.template.len()
            + self
                .routes
                .as_deref()
                .map_or(self.placement.count, Self::authenticated_terms)
    }

    fn log_groups(&self) -> usize {
        self.placement
            .group_count()
            .max(4)
            .next_power_of_two()
            .ilog2() as usize
    }

    fn extend(
        &mut self,
        cs: &Implicit,
        family_index: usize,
        start: usize,
        rows: usize,
        terms: &[Term],
    ) {
        let family = &cs.families[family_index];
        if terms.is_empty() {
            return;
        }
        let s = self.placement.split;
        // Along a residue class both low parts are fixed. The carry from
        // each *absolute* start has already gone into the group identifier.
        let step = period(rows, s.r).max(period(family.template.n_private, s.w));
        let run = self.placement.groups.len();
        let mut ids = HashMap::new();
        for phase in 0..step.min(family.instances) {
            ids.clear();
            for term in terms {
                let y = start + phase * rows + term.row;
                let (hidden, word) = resolve(cs, family, phase, term.value);
                // Constants must not move with the private stride. For a port
                // the local slot, not its first resolved word, determines reuse.
                let slot = match term.value.segment() {
                    ValueSegment::InOut => (2, term.value.index() as usize),
                    ValueSegment::Constant => (0, word >> s.w),
                    ValueSegment::Private => (1, word >> s.w),
                    ValueSegment::Scratch => unreachable!("validated template"),
                };
                let id = *ids.entry((y >> s.r, slot, hidden)).or_insert_with(|| {
                    // IDs and placement order follow first occurrence, never
                    // the randomized iteration order of the hash map.
                    let id = self.placement.groups.len() as u128;
                    self.placement.count += (family.instances - phase).div_ceil(step);
                    self.placement.groups.push(Group {
                        id: id as usize,
                        run,
                        family: family_index,
                        phase,
                        step,
                        first_row: start + term.row,
                        rows,
                        value: term.value,
                    });
                    id
                });
                let x_low = word & ((1 << s.w) - 1);
                let y_low = y & ((1 << s.r) - 1);
                self.template.push(
                    term.op
                        | (x_low as u128) << TERM_BITS
                        | (y_low as u128) << (TERM_BITS + s.w)
                        | id << s.low(),
                );
            }
        }
    }
}

struct Plan {
    bits: usize,
    word_bits: usize,
    flat_count: usize,
    factors: Vec<Factors>,
}

impl Plan {
    fn flat<'a>(&self, cs: &'a Implicit) -> Flat<'a> {
        Flat {
            cs,
            word_bits: self.word_bits,
            count: self.flat_count,
        }
    }

    fn new(inner: &IOPVerifier) -> Result<Self> {
        let cs = inner
            .implicit()
            .context("expected implicit Section 6 wiring")?;
        let word_bits = inner.wiring().log_segment_words();
        let row_bits = inner.wiring().log_constraint_point();
        let bits = 1 + TERM_BITS + word_bits + row_bits;
        ensure!(bits < 128, "sparse address exceeds 127 bits");
        let mut flat = Flat {
            cs,
            word_bits,
            count: 0,
        };
        let mut factors = vec![
            Factors::new(word_bits, row_bits, false),
            Factors::new(word_bits, row_bits, true),
        ];
        let mut expanded = 0usize;
        let mut start = [0usize; 4];
        for (family_index, family) in cs.families.iter().enumerate() {
            let stride = family.template.row_counts();
            let mut terms: [[Vec<Term>; 4]; 2] = Default::default();
            let repeat = repeated(family);
            visit_template(family, |kind, term| {
                expanded += family.instances;
                if repeat {
                    let port = term.value.segment() == ValueSegment::InOut;
                    terms[usize::from(port)][kind].push(term);
                } else {
                    flat.count += family.instances;
                }
                Ok(())
            })?;
            for k in 0..4 {
                for (factor, by_kind) in factors.iter_mut().zip(&terms) {
                    factor.extend(cs, family_index, start[k], stride[k], &by_kind[k]);
                }
                start[k] += stride[k] * family.instances;
            }
        }
        ensure!(start == cs.counts, "incorrect template row counts");
        control_tiles::factor(&mut flat, &mut factors[0])?;
        port_tiles::factor(cs, &mut factors[1])?;
        factors.retain(|f| f.placement.group_count() != 0);
        let addresses = flat.count
            + factors
                .iter()
                .map(Factors::authenticated_terms)
                .sum::<usize>();
        eprintln!(
            "shift_expanded_terms={expanded} shift_flat_terms={} shift_authenticated_terms={addresses}",
            flat.count
        );
        Ok(Self {
            bits,
            word_bits,
            flat_count: flat.count,
            factors,
        })
    }
}

// Group is the high part of each address. The short equality tables are
// prover-side scratch only. No ratios, so Boolean query coordinates work too.
fn group_evals(
    addresses: &dyn AddressStream,
    point: &[F],
    log_groups: usize,
) -> Result<FieldBuffer<Packed>> {
    const WINDOW: usize = 12;
    let tables: Vec<_> = point
        .chunks(WINDOW)
        .map(eq_ind_partial_eval_scalars)
        .collect();
    let (first, rest) = tables.split_first().context("empty factor query")?;
    let mut sums = vec![F::ZERO; 1 << log_groups];
    addresses.visit(&mut |addr| {
        let mut x = addr;
        let mut weight = first[x as usize & (first.len() - 1)];
        for table in rest {
            x >>= WINDOW;
            weight *= table[x as usize & (table.len() - 1)];
        }
        sums[(addr >> point.len()) as usize] += weight;
        Ok(())
    })?;
    Ok(sums.into_iter().collect())
}

// With factored ports, the child already stores every parent placement as
// (slot, low word) x (segment, high word, row, block), joined on pattern.
// Contract that product directly instead of resolving all instances again.
// Keep slot and block free: together they index the parent group vector.
fn port_group_evals(routes: &Factors, point: &[F], log_groups: usize) -> FieldBuffer<Packed> {
    let split = routes.placement.split;
    let slot_bits = split.term_bits;
    let slots = 1usize << slot_bits;
    let block_mask = (1usize << (log_groups - slot_bits)) - 1;
    let low = eq_ind_partial_eval_scalars(&point[1..1 + split.w]);
    let high = [&point[..1], &point[1 + split.w..]].concat();
    debug_assert_eq!(high.len() + log_groups - slot_bits, split.high());
    const WINDOW: usize = 12;
    let tables = high
        .chunks(WINDOW)
        .map(eq_ind_partial_eval_scalars)
        .collect::<Vec<_>>();

    // Tiles::flush appends patterns in increasing ID order, each exactly
    // once. The placement stream is ordered by block, even for empty slots.
    let mut offsets = Vec::with_capacity(routes.placement.tile_groups + 1);
    for (i, &entry) in routes.template.iter().enumerate() {
        if entry >> split.low() == offsets.len() as u128 {
            offsets.push(i);
        }
    }
    assert_eq!(offsets.len(), routes.placement.tile_groups);
    offsets.push(routes.template.len());
    let tiles = &routes.placement.tiles;
    let block_of = |entry: u128| ((entry >> high.len()) as usize) & block_mask;
    let mut sums = vec![F::ZERO; 1 << log_groups];
    sums.par_chunks_mut(slots)
        .enumerate()
        .for_each(|(block, out)| {
            let start = tiles.partition_point(|&entry| block_of(entry) < block);
            let end = tiles.partition_point(|&entry| block_of(entry) <= block);
            for &entry in &tiles[start..end] {
                let pattern = (entry >> split.high()) as usize;
                let mut x = entry;
                let mut weight = tables[0][x as usize & (tables[0].len() - 1)];
                for table in &tables[1..] {
                    x >>= WINDOW;
                    weight *= table[x as usize & (table.len() - 1)];
                }
                for &term in &routes.template[offsets[pattern]..offsets[pattern + 1]] {
                    let slot = term as usize & (slots - 1);
                    let word = (term as usize >> slot_bits) & (low.len() - 1);
                    out[slot] += weight * low[word];
                }
            }
        });
    sums.into_iter().collect()
}

enum PlacementKey {
    Direct(SparseKey),
    Routes(Box<TensorKey>),
}

struct TensorKey {
    split: Split,
    log_groups: usize,
    template: SparseKey,
    placement: PlacementKey,
}

impl TensorKey {
    fn release_cache(&mut self) {
        self.template.release_cache();
        match &mut self.placement {
            PlacementKey::Direct(key) => key.release_cache(),
            PlacementKey::Routes(child) => child.release_cache(),
        }
    }

    fn setup(cs: &Implicit, f: &Factors, target: usize, budget: &mut IndexBudget) -> Result<Self> {
        let split = f.placement.split;
        let log_groups = f.log_groups();
        if split.term_bits == TERM_BITS {
            eprintln!(
                "shift_ports={} shift_groups={} template_terms={} placement_terms={}",
                split.ports,
                f.placement.group_count(),
                f.template.len(),
                f.placement.count
            );
        }
        Ok(Self {
            split,
            log_groups,
            template: SparseKey::setup(
                &f.template,
                split.low() + log_groups,
                f.template.len(),
                target,
                budget,
            )?,
            placement: match &f.routes {
                Some(child) => {
                    PlacementKey::Routes(Box::new(Self::setup(cs, child, target, budget)?))
                }
                None => PlacementKey::Direct(SparseKey::setup(
                    &PlacementView {
                        cs,
                        data: &f.placement,
                    },
                    split.high() + log_groups,
                    f.placement.count,
                    target,
                    budget,
                )?),
            },
        })
    }

    fn binding(&self, words: &[Word; 8], claim: &Claim, subtotal: F) -> Vec<F> {
        let mut binding = vec![F::new(u64::from_le_bytes(*b"S6KRON05") as u128)];
        self.bind_key(&mut binding);
        binding.extend(words.iter().map(|w| F::new(w.0 as u128)));
        binding.extend_from_slice(&claim.inputs);
        binding.extend([claim.claimed, subtotal]);
        binding
    }

    // Bind the complete setup-selected factorization before drawing the
    // first challenge. The proof supplies neither the topology nor the split.
    fn bind_key(&self, binding: &mut Vec<F>) {
        fn bind_sparse(key: &SparseKey, binding: &mut Vec<F>) {
            binding.push(F::new(key.blocks.len() as u128));
            for block in &key.blocks {
                binding.extend(
                    block
                        .root
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .map(|chunk| F::new(u128::from_le_bytes(*chunk))),
                );
            }
        }
        let s = self.split;
        binding.extend(
            [
                s.term_bits,
                s.word_bits,
                s.row_bits,
                s.w,
                s.r,
                usize::from(s.ports),
                self.log_groups,
                usize::from(matches!(self.placement, PlacementKey::Routes(_))),
            ]
            .map(|x| F::new(x as u128)),
        );
        bind_sparse(&self.template, binding);
        match &self.placement {
            PlacementKey::Direct(key) => bind_sparse(key, binding),
            PlacementKey::Routes(key) => key.bind_key(binding),
        }
    }

    fn placement_claim(&self, mut inputs: Vec<F>, claimed: F) -> Claim {
        if let PlacementKey::Routes(child) = &self.placement {
            // [segment, word, row_hi, slot_lo, block] becomes
            // [segment, slot_lo, word, row_hi, block] for the child product.
            let slots = child.split.term_bits;
            inputs[1..self.split.high() + slots].rotate_right(slots);
        }
        Claim { inputs, claimed }
    }

    fn prove(
        &self,
        cs: &Implicit,
        f: &Factors,
        words: &[Word; 8],
        claim: &Claim,
    ) -> Result<(F, Vec<u8>)> {
        ensure!(
            self.split == f.placement.split && self.log_groups == f.log_groups(),
            "shift factor layout changed"
        );
        let [mut low, mut high] = self.split.project(&claim.inputs)?;
        let t = group_evals(&f.template, &low, self.log_groups)?;
        let placement = PlacementView {
            cs,
            data: &f.placement,
        };
        // Bound the extra offset table to 32 MiB on a 64-bit platform.
        let h = match &f.routes {
            Some(routes) if routes.placement.tile_groups < (1 << 22) => {
                let result = port_group_evals(routes, &high, self.log_groups);
                // The small port-tile fixture includes segment changes,
                // aliased ports and a partial final block.
                #[cfg(test)]
                if placement.data.count <= (1 << 18) {
                    let reference = group_evals(&placement, &high, self.log_groups)?;
                    assert_eq!(result.as_ref(), reference.as_ref());
                }
                result
            }
            _ => group_evals(&placement, &high, self.log_groups)?,
        };
        let subtotal = inner_product_par(&t, &h);
        let mut tr = ProverTranscript::new(OuterChallenger::default());
        tr.send_one(subtotal);
        IPProverChannel::<F>::observe_many(&mut tr, &self.binding(words, claim, subtotal));
        let out = prove_single(
            bivariate_product_prover(&GlobalAllocator, [t, h], subtotal),
            &mut tr,
        );
        tr.send_many(&out.multilinear_evals);
        low.extend(out.challenges.iter().rev().copied());
        high.extend(out.challenges.iter().rev().copied());
        let t_proof = self.template.prove(
            &f.template,
            words,
            &Claim {
                inputs: low,
                claimed: out.multilinear_evals[0],
            },
        )?;
        let h = self.placement_claim(high, out.multilinear_evals[1]);
        let h_proof = match (&self.placement, &f.routes) {
            (PlacementKey::Direct(key), None) => key.prove(&placement, words, &h)?,
            (PlacementKey::Routes(key), Some(child)) => {
                let (value, proof) = key.prove(cs, child, words, &h)?;
                ensure!(value == h.claimed, "port placement mismatch");
                proof
            }
            _ => anyhow::bail!("shift placement layout changed"),
        };
        Ok((subtotal, join(tr.finalize(), join(t_proof, h_proof)?)?))
    }

    fn verify(&self, words: &[Word; 8], claim: &Claim, frame: Vec<u8>) -> Result<F> {
        let [mut low, mut high] = self.split.project(&claim.inputs)?;
        let (sc, proofs) = split(frame)?;
        let (t_proof, h_proof) = split(proofs)?;
        let mut tr = VerifierTranscript::new(OuterChallenger::default(), sc);
        let subtotal = IPVerifierChannel::<F>::recv_one(&mut tr)?;
        IPVerifierChannel::<F>::observe_many(&mut tr, &self.binding(words, claim, subtotal));
        let sum = sumcheck::verify(self.log_groups, 2, subtotal, &mut tr)?;
        let [t, h] = IPVerifierChannel::<F>::recv_array::<2>(&mut tr)?;
        ensure!(t * h == sum.eval, "incorrect template product");
        tr.finalize()?;
        low.extend(sum.challenges.iter().rev().copied());
        high.extend(sum.challenges.iter().rev().copied());
        self.template.verify(
            words,
            &Claim {
                inputs: low,
                claimed: t,
            },
            t_proof,
        )?;
        let h = self.placement_claim(high, h);
        match &self.placement {
            PlacementKey::Direct(key) => key.verify(words, &h, h_proof)?,
            PlacementKey::Routes(key) => {
                let value = key.verify(words, &h, h_proof)?;
                ensure!(value == h.claimed, "port placement mismatch");
            }
        }
        Ok(subtotal)
    }
}

/// Only the prover retains the public, compressed address plan. The online
/// verifier keeps the sparse commitment keys and their layout metadata.
pub(crate) struct WiringKey {
    plan: Option<Plan>,
    flat: SparseKey,
    factors: Vec<TensorKey>,
}

impl WiringKey {
    #[cfg(test)]
    pub(crate) fn setup(inner: &IOPVerifier) -> Result<Self> {
        Self::setup_with_target(inner, TARGET_BLOCK_LOG)
    }

    #[cfg(test)]
    pub(crate) fn setup_with_target(inner: &IOPVerifier, target: usize) -> Result<Self> {
        Self::setup_with_budget(inner, target, &mut IndexBudget::default())
    }

    pub(crate) fn setup_with_budget(
        inner: &IOPVerifier,
        target: usize,
        budget: &mut IndexBudget,
    ) -> Result<Self> {
        let plan = Plan::new(inner)?;
        let cs = inner.implicit().context("missing template circuit")?;
        let flat = SparseKey::setup(&plan.flat(cs), plan.bits, plan.flat_count, target, budget)?;
        let factors = plan
            .factors
            .iter()
            .map(|f| TensorKey::setup(cs, f, target, budget))
            .collect::<Result<_>>()?;
        Ok(Self {
            plan: Some(plan),
            flat,
            factors,
        })
    }

    pub(crate) fn release_plan(&mut self) {
        self.plan = None;
        self.flat.release_cache();
        for factor in &mut self.factors {
            factor.release_cache();
        }
    }

    pub(crate) fn prove(
        &self,
        inner: &IOPVerifier,
        words: &[Word; 8],
        claim: &Claim,
    ) -> Result<Vec<u8>> {
        let cs = inner.implicit().context("missing template circuit")?;
        let plan = self
            .plan
            .as_ref()
            .context("proof requires the public shift plan")?;
        ensure!(
            plan.factors.len() == self.factors.len(),
            "wrong shift factor count"
        );
        let mut remainder = claim.clone();
        let mut proofs = Vec::new();
        for (key, f) in self.factors.iter().zip(&plan.factors) {
            let (value, proof) = key.prove(cs, f, words, claim)?;
            remainder.claimed -= value;
            proofs.push(proof);
        }
        let flat = self.flat.prove(&plan.flat(cs), words, &remainder)?;
        proofs.into_iter().try_fold(flat, join)
    }

    pub(crate) fn verify(
        &self,
        words: &[Word; 8],
        claim: &Claim,
        mut proof: Vec<u8>,
    ) -> Result<()> {
        let mut remainder = claim.clone();
        for key in self.factors.iter().rev() {
            let (rest, part) = split(proof)?;
            remainder.claimed -= key.verify(words, claim, part)?;
            proof = rest;
        }
        self.flat.verify(words, &remainder, proof)
    }
}
