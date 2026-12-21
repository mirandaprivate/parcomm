//! Compile one collection verifier into a control trace and repeated
//! chips. Hints only fill witnesses. Every port, including every hint output,
//! is bound by the joint oracle relation. The sparse layout aliases first
//! uses in the prefix instead of allocating a mirror wire for each port.
use crate::raw_field::{F65521, KOALA_BEAR};
use anyhow::{Result, ensure};
use binius_core::{Word, constraint_system::ValueIndex};
use binius_frontend::{Circuit, CircuitBuilder, Hint, Wire, WitnessFiller};
use rand08::RngCore;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
};

/// Number of extension products in one row of the optional dot-product table.
pub const DOT_TERMS: usize = 16;
/// Zero-payload sources occupying the first 128 powers in the projected layout.
pub const AUX_PAIRS: usize = 128;

/// Witness locations only. Neither the schedule nor the verifier holds the
/// randomness. Each bit of a private word supplies one distinct source.
#[derive(Default)]
pub struct ProjectionMasks(Vec<Wire>);

impl ProjectionMasks {
    /// Call inside fill_with, before the control witness is evaluated.
    pub fn fill(&self, filler: &mut WitnessFiller<'_>) {
        if self.0.is_empty() {
            return;
        }
        let mut rng = rand08::thread_rng();
        for &wire in &self.0 {
            filler[wire] = Word(rng.next_u64());
        }
    }
}

#[derive(Default)]
struct Recorder {
    sparse: bool,
    batch_sums: bool,
    batch_dots: bool,
    projected: bool,
    masks: ProjectionMasks,
    auxiliary: Vec<Wire>,
    additions: usize,
    sums: [Vec<Wire>; 3],
    sum_modulus: Option<u64>,
    // One vector per template port, in invocation order. The schedule
    // takes these buffers over directly, including the final paired lane.
    columns: [Vec<Vec<Wire>>; 3],
    counts: [usize; 3],
    digest: Option<[Wire; 4]>,
    rounds: Vec<(usize, usize)>,
    field: Option<(u64, usize, u64)>,
}
thread_local! { static CURRENT: RefCell<Option<Recorder>> = const { RefCell::new(None) }; }
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        CURRENT.with(|slot| {
            slot.take();
        });
    }
}

pub(crate) fn active() -> bool {
    CURRENT.with(|slot| slot.borrow().is_some())
}

pub(crate) fn dots_enabled() -> bool {
    CURRENT.with(|slot| slot.borrow().as_ref().is_some_and(|rec| rec.batch_dots))
}

/// Construction must stay synchronous. An uncaptured operation uses its
/// original in-circuit gadget. Only the collection compiler enables hints.
pub struct Schedule {
    sparse: bool,
    pub projected: bool,
    pub masks: ProjectionMasks,
    pub additions: usize,
    /// Complete dot-product blocks before pairing or power-of-two padding.
    pub dots: usize,
    pub rounds: Vec<(usize, usize)>,
    pub counts: [usize; 2],
    pub field: (u64, usize, u64),
    links: Vec<Vec<Wire>>,
}
impl Schedule {
    /// Split each hash column into two equal halves, both with complete M4
    /// pairs. Reuse the last already-masked pair if the row count is odd.
    /// The flattened gather retains its original column-major ordering.
    pub fn pad_paired_hash_columns(&mut self) -> Result<()> {
        let rows = self.counts[0].next_multiple_of(2);
        ensure!(
            self.projected
                && rows > 0
                && self.links.len() >= 2 + 35
                && self.links[1].len() == 2 * AUX_PAIRS,
            "missing projected hash columns"
        );
        for column in &mut self.links[2..2 + 35] {
            ensure!(column.len() == rows, "bad projected hash length");
            if !rows.is_multiple_of(4) {
                column.extend_from_within(rows - 2..);
            }
        }
        Ok(())
    }

    /// Resolve the fixed call graph after lowering. Offsets never come from a witness.
    pub fn source_indices<'a>(
        &'a self,
        circuit: &'a Circuit,
    ) -> impl Iterator<Item = ValueIndex> + 'a {
        // Retain the exact size hint for the downstream sparse gather.
        let count = self.links.iter().map(Vec::len).sum::<usize>();
        let mut ports = self.links.iter().flatten();
        (0..count).map(move |_| circuit.witness_index(*ports.next().unwrap()))
    }

    pub fn is_sparse(&self) -> bool {
        self.sparse
    }

    pub fn check(&self, circuit: &Circuit) -> Result<()> {
        if self.sparse {
            ensure!(
                self.links.first().is_some_and(|v| v.len() == 4),
                "missing digest"
            );
            for (i, index) in self.source_indices(circuit).take(4).enumerate() {
                ensure!(index == ValueIndex::inout(i as u32), "reordered digest");
            }
            return Ok(());
        }
        ensure!(
            circuit.constraint_system().n_inout == self.links.iter().map(Vec::len).sum::<usize>(),
            "unexpected public prefix"
        );
        for (i, &wire) in self.links.iter().flatten().enumerate() {
            ensure!(
                circuit.witness_index(wire) == ValueIndex::inout(i as u32),
                "reordered control port {i}"
            );
        }
        Ok(())
    }
}

pub fn collect<T>(build: impl FnOnce() -> Result<T>) -> Result<(T, Schedule)> {
    capture(false, false, false, false, build)
}

pub fn collect_sparse<T>(
    batch_sums: bool,
    build: impl FnOnce() -> Result<T>,
) -> Result<(T, Schedule)> {
    capture(true, batch_sums, false, false, build)
}

pub fn collect_with_dots<T>(build: impl FnOnce() -> Result<T>) -> Result<(T, Schedule)> {
    capture(true, true, true, false, build)
}

/// Four digest words, then AUX_PAIRS zero-payload pairs, then the existing
/// operation groups. The auxiliary pairs have no effect on operation counts.
pub fn collect_projected<T>(build: impl FnOnce() -> Result<T>) -> Result<(T, Schedule)> {
    capture(true, true, true, true, build)
}

fn capture<T>(
    sparse: bool,
    batch_sums: bool,
    batch_dots: bool,
    projected: bool,
    build: impl FnOnce() -> Result<T>,
) -> Result<(T, Schedule)> {
    ensure!(!active(), "nested collection capture");
    CURRENT.with(|slot| {
        slot.replace(Some(Recorder {
            sparse,
            batch_sums,
            batch_dots,
            projected,
            ..Recorder::default()
        }))
    });
    let _reset = Reset;
    let value = build()?;
    let recorder = CURRENT.with(|slot| slot.take().unwrap());
    let [hashes, products, dots] = recorder.counts;
    let counts = [hashes, products];
    if let Some(p) = recorder.sum_modulus {
        ensure!(
            recorder.field.map(|field| field.0) == Some(p),
            "mixed arithmetic moduli"
        );
    }
    ensure!(
        counts.iter().all(|&n| n > 0),
        "missing mandatory operation batch"
    );
    let field = recorder
        .field
        .ok_or_else(|| anyhow::anyhow!("missing field"))?;
    let digest = recorder
        .digest
        .ok_or_else(|| anyhow::anyhow!("control compiler did not seal ports"))?;
    let mut links = vec![digest.to_vec()];
    if projected {
        ensure!(
            recorder.auxiliary.len() == 2 * AUX_PAIRS && recorder.masks.0.len() >= 2,
            "missing projected auxiliary pairs"
        );
        links.push(recorder.auxiliary);
    }
    let [hash_columns, product_columns, dot_columns] = recorder.columns;
    for ((columns, count), width) in [hash_columns, product_columns]
        .into_iter()
        .zip(counts)
        .zip([35, 3 * field.1])
    {
        ensure!(
            columns.len() == width && columns.iter().all(|c| c.len() == count.next_multiple_of(2)),
            "invalid paired operation layout"
        );
        links.extend(columns);
    }
    let additions = recorder.additions;
    if additions > 0 {
        for mut column in recorder.sums {
            pair_last(&mut column);
            ensure!(
                column.len() == additions.next_multiple_of(2),
                "invalid sum layout"
            );
            links.push(column);
        }
    }
    // Keep the original hash, product and sum column order. Dots are last.
    if dots > 0 {
        ensure!(
            batch_dots
                && dot_columns.len() == (2 * DOT_TERMS + 1) * field.1
                && dot_columns
                    .iter()
                    .all(|c| c.len() == dots.next_multiple_of(2)),
            "invalid paired dot-product layout"
        );
        links.extend(dot_columns);
    }
    Ok((
        value,
        Schedule {
            sparse,
            projected,
            masks: recorder.masks,
            additions,
            dots,
            counts,
            rounds: recorder.rounds,
            field,
            links,
        },
    ))
}
fn record(builder: &CircuitBuilder, index: usize, input: &[Wire], output: &[Wire]) {
    CURRENT.with(|slot| {
        let mut rec = slot.borrow_mut();
        let rec = rec.as_mut().unwrap();
        assert!(rec.digest.is_none());
        if rec.sparse {
            // A hint has no defining gate constraint. Keep its fresh outputs
            // in the hidden segment even if only another chip consumes them.
            for &wire in output {
                builder.mark_inout(wire);
            }
        }
        let columns = &mut rec.columns[index];
        let width = input.len() + output.len();
        if columns.is_empty() {
            columns.resize_with(width, Vec::new);
        }
        assert_eq!(columns.len(), width);
        for (column, &wire) in columns.iter_mut().zip(input.iter().chain(output)) {
            column.push(wire);
        }
        rec.counts[index] += 1;
    });
}
struct Compress;
impl Hint for Compress {
    const NAME: &'static str = "parcomm/collection-v3/blake3/v1";
    fn shape(&self, _: &[usize]) -> (usize, usize) {
        (27, 8)
    }
    fn execute(&self, _: &[usize], input: &[Word], out: &mut [Word]) {
        let word = |i: usize| input[i].0 as u32;
        let h = crate::upstream::blake3::ref_compress(
            &std::array::from_fn(word),
            &std::array::from_fn(|i| word(8 + i)),
            word(24).into(),
            word(25),
            word(26),
        );
        out.copy_from_slice(&h.map(|x| Word(x.into())));
    }
}
pub(crate) fn compress(
    b: &CircuitBuilder,
    state: &[Wire; 8],
    block: &[Wire; 16],
    counter: Wire,
    len: Wire,
    flags: Wire,
) -> [Wire; 8] {
    let mut input = [counter; 27];
    input[..8].copy_from_slice(state);
    input[8..24].copy_from_slice(block);
    input[25] = len;
    input[26] = flags;
    let output = b.call_hint(Compress, &[], &input);
    record(b, 0, &input, &output);
    output.try_into().unwrap()
}
struct Multiply;
impl Hint for Multiply {
    const NAME: &'static str = "parcomm/collection-v3/ext-multiply/v1";
    fn shape(&self, d: &[usize]) -> (usize, usize) {
        (2 * d[1], d[1])
    }
    fn execute(&self, d: &[usize], input: &[Word], out: &mut [Word]) {
        product_sum::<1>(d, input, out);
    }
}

struct Dot;
impl Hint for Dot {
    const NAME: &'static str = "parcomm/collection-v4/ext-dot-16/v1";
    fn shape(&self, d: &[usize]) -> (usize, usize) {
        (2 * DOT_TERMS * d[1], d[1])
    }
    fn execute(&self, d: &[usize], input: &[Word], out: &mut [Word]) {
        product_sum::<DOT_TERMS>(d, input, out);
    }
}

fn product_sum<const TERMS: usize>(d: &[usize], input: &[Word], out: &mut [Word]) {
    let p = d[0] as u128;
    let degree = d[1];
    assert_eq!(input.len(), 2 * TERMS * degree);
    assert_eq!(out.len(), degree);
    // At most 16 * 8 products per coefficient, each below 17 * 2^62.
    let mut sums = [0u128; 8];
    for pair in input.chunks_exact(2 * degree) {
        let (left, right) = pair.split_at(degree);
        for (i, x) in left.iter().enumerate() {
            for (j, y) in right.iter().enumerate() {
                let weight = if i + j >= degree { d[2] as u128 } else { 1 };
                sums[(i + j) % degree] += (u128::from(x.0) % p) * (u128::from(y.0) % p) * weight;
            }
        }
    }
    for (dst, sum) in out.iter_mut().zip(sums) {
        *dst = Word((sum % p) as u64);
    }
}

fn check_field(modulus: u64, degree: usize, nonresidue: u64) {
    let field = (modulus, degree, nonresidue);
    assert!(matches!(field, (F65521, 8, 17) | (KOALA_BEAR, 4, 3)));
    CURRENT.with(|slot| {
        let mut rec = slot.borrow_mut();
        assert_eq!(*rec.as_mut().unwrap().field.get_or_insert(field), field);
    });
}

pub(crate) fn ext_mul(
    b: &CircuitBuilder,
    x: &[Wire],
    y: &[Wire],
    modulus: u64,
    nonresidue: u64,
) -> Vec<Wire> {
    check_field(modulus, x.len(), nonresidue);
    assert_eq!(x.len(), y.len());
    let mut buffer = [x[0]; 16];
    let input = &mut buffer[..2 * x.len()];
    input[..x.len()].copy_from_slice(x);
    input[x.len()..].copy_from_slice(y);
    let output = b.call_hint(
        Multiply,
        &[modulus as usize, x.len(), nonresidue as usize],
        input,
    );
    record(b, 1, input, &output);
    output
}

pub(crate) fn ext_dot_block(
    b: &CircuitBuilder,
    left: &[Vec<Wire>],
    right: &[Vec<Wire>],
    modulus: u64,
    degree: usize,
    nonresidue: u64,
) -> Vec<Wire> {
    assert!(dots_enabled());
    check_field(modulus, degree, nonresidue);
    assert_eq!(left.len(), DOT_TERMS);
    assert_eq!(right.len(), DOT_TERMS);
    let mut buffer = [left[0][0]; 2 * DOT_TERMS * 8];
    let input = &mut buffer[..2 * DOT_TERMS * degree];
    // Interleave complete operands per term, then append the single output.
    for (pair, (x, y)) in input
        .chunks_exact_mut(2 * degree)
        .zip(left.iter().zip(right))
    {
        pair[..degree].copy_from_slice(x);
        pair[degree..].copy_from_slice(y);
    }
    let output = b.call_hint(Dot, &[modulus as usize, degree, nonresidue as usize], input);
    record(b, 2, input, &output);
    output
}

struct Sum;
impl Hint for Sum {
    const NAME: &'static str = "parcomm/collection-v4/modular-sum/v1";
    fn shape(&self, _: &[usize]) -> (usize, usize) {
        (2, 1)
    }
    fn execute(&self, d: &[usize], input: &[Word], out: &mut [Word]) {
        let p = d[0] as u64;
        let (x, y) = (input[0].0 % p, input[1].0 % p);
        let value = if d[1] == 0 { x + y } else { x + p - y };
        out[0] = Word(value % p);
    }
}

/// All calls use one canonical addition relation. A subtraction z = x - y
/// occupies the row (z, y, x). No witness-supplied operation selector.
pub(crate) fn try_sum(
    b: &CircuitBuilder,
    x: Wire,
    y: Wire,
    p: u64,
    subtract: bool,
) -> Option<Wire> {
    CURRENT.with(|slot| {
        let mut rec = slot.borrow_mut();
        let rec = rec.as_mut().filter(|r| r.batch_sums)?;
        assert!(rec.sparse && rec.digest.is_none());
        assert_eq!(*rec.sum_modulus.get_or_insert(p), p);
        let z = b.call_hint(Sum, &[p as usize, subtract as usize], &[x, y])[0];
        b.mark_inout(z);
        let row = if subtract { [z, y, x] } else { [x, y, z] };
        for (col, wire) in rec.sums.iter_mut().zip(row) {
            col.push(wire);
        }
        rec.additions += 1;
        Some(z)
    })
}

struct Mirror;
impl Hint for Mirror {
    const NAME: &'static str = "parcomm/collection-v3/port-copy/v1";
    fn shape(&self, d: &[usize]) -> (usize, usize) {
        (d[0], d[0])
    }
    fn execute(&self, _: &[usize], input: &[Word], output: &mut [Word]) {
        output.copy_from_slice(input);
    }
}
// Keep paired GHASH words inside their own column, even on odd calls.
fn pair_last(column: &mut Vec<Wire>) {
    if column.len() % 2 == 1 {
        column.push(*column.last().unwrap());
    }
}

fn project_ports(builder: &CircuitBuilder, rec: &mut Recorder) {
    let zero = builder.add_constant_64(0);
    let mut masks = ProjectionMasks::default();
    let mut used = 0usize;
    let mut mask_high = |hi: Wire| {
        let bit = (used % 64) as u32;
        if bit == 0 {
            masks.0.push(builder.add_witness());
        }
        let key = masks.0[used / 64];
        used += 1;
        // The fixed shifts isolate one key bit and place it at bit 127.
        // No nonlinear select is needed. The payload MSB is checked below.
        let pad = builder.shl(builder.shr(key, bit), 63);
        let masked = builder.bxor(hi, pad);
        builder.force_commit(masked);
        masked
    };
    // Never intern these pairs, even when a real operation reads (0, 0).
    // Each auxiliary bit must occur exactly once in the projection.
    rec.auxiliary.reserve(2 * AUX_PAIRS);
    for _ in 0..AUX_PAIRS {
        rec.auxiliary.extend([zero, mask_high(zero)]);
    }

    // Intern ordered wire identities, never payloads. Assignment order is
    // the public port order and is independent of hash map iteration order.
    let mut masked_highs = HashMap::new();
    let mut checked = HashSet::new();
    let [hashes, products, dots] = &mut rec.columns;
    for column in hashes
        .iter_mut()
        .chain(products)
        .chain(&mut rec.sums)
        .chain(dots)
    {
        pair_last(column);
        for pair in column.chunks_exact_mut(2) {
            let raw = [pair[0], pair[1]];
            pair[1] = *masked_highs.entry(raw).or_insert_with(|| {
                // The operation templates clear bit 63 on both lanes.
                // Disallow an unbound discarded payload bit on either lane.
                for word in raw {
                    if checked.insert(word) {
                        builder.assert_false("operation payload MSB", word);
                        builder.force_commit(word);
                    }
                }
                mask_high(raw[1])
            });
        }
    }
    rec.masks = masks;
}

pub(crate) fn finalize(
    builder: &CircuitBuilder,
    digest: &[Wire; 4],
    rounds: &[crate::model_opening::RoundShape],
) {
    CURRENT.with(|slot| {
        let mut rec = slot.borrow_mut();
        let Some(rec) = rec.as_mut() else { return };
        assert!(rec.digest.is_none());
        rec.rounds = rounds.iter().map(|r| (r.queries, r.encoded_rows)).collect();
        if rec.projected {
            project_ports(builder, rec);
            rec.digest = Some(*digest);
            return;
        }
        for column in rec.columns.iter_mut().flatten() {
            pair_last(column);
            if rec.sparse {
                for &wire in column.iter() {
                    builder.force_commit(wire);
                }
                continue;
            }
            // Replace each source in place only after its mirror is bound.
            for chunk in column.chunks_mut(4096) {
                let dst = builder.call_hint(Mirror, &[chunk.len()], chunk);
                for (&from, &to) in chunk.iter().zip(&dst) {
                    builder.mark_inout(to);
                    builder.assert_eq("bound operation port", from, to);
                }
                chunk.copy_from_slice(&dst);
            }
        }
        for column in &rec.sums {
            assert_eq!(column.len(), rec.sums[0].len());
            for &wire in column {
                builder.force_commit(wire);
            }
        }
        rec.digest = Some(*digest);
    });
}
