//! Fuse the hidden verifier and the four operation families before proving.
//! Each operation port denotes an existing control word. There is no copy
//! transcript, projected y, M4 oracle, or standalone proof for any template.
use super::{Operation, Run};
#[cfg(feature = "outer-range-table")]
#[path = "range_table.rs"]
mod range_table;
use crate::{
    merge,
    native::{Prover, Verifier},
};
use anyhow::{Result, ensure};
use binius_core::{
    ValueIndex, ValueVec, Word,
    constraint_system::implicit::{Implicit, RowCounts},
};
use binius_utils::rayon::prelude::*;
use mikros_qafold::ShortBaseField;
use opening_gadgets::{
    dispatch,
    hidden::{self, Expected, Metadata, Prior, Private},
    model_collection::CollectionCircuit,
    model_wire::{ModelField, OpeningWitness},
    raw_field::{F65521, KOALA_BEAR},
};
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct Collection {
    cs: Implicit,
    layout: merge::Layout,
    control: CollectionCircuit,
    metadata: Metadata,
    root_digest: [u8; 32],
    words: [Word; 8],
    operations: Vec<Operation>,
    ports: Vec<Arc<[ValueIndex]>>,
    calls: [usize; 4],
    logical_ports: usize,
    pub(crate) rounds: Vec<(usize, usize)>,
}

// Convert the public, column-major invocation schedule to template order.
// A partially filled word repeats the last complete operation. Such lanes
// reference the same original wires and cannot carry free witness values.
fn route(
    sources: &mut &[ValueIndex],
    count: usize,
    width: usize,
    lanes: usize,
) -> Result<Vec<ValueIndex>> {
    ensure!(
        count > 0 && lanes > 0 && width > 0,
        "empty operation family"
    );
    let stride = count
        .checked_next_multiple_of(2)
        .ok_or_else(|| anyhow::anyhow!("stride overflow"))?;
    let n = width
        .checked_mul(stride)
        .ok_or_else(|| anyhow::anyhow!("port count overflow"))?;
    ensure!(sources.len() >= n, "short operation schedule");
    let (columns, tail) = sources.split_at(n);
    *sources = tail;
    let mut out = Vec::with_capacity(count.next_multiple_of(lanes) * width);
    for start in (0..count).step_by(lanes) {
        for col in columns.chunks_exact(stride) {
            let end = count.min(start + lanes);
            out.extend_from_slice(&col[start..end]);
            out.resize(out.len() + lanes - (end - start), col[end - 1]);
        }
    }
    Ok(out)
}

fn populate(
    op: &Operation,
    ports: &[ValueIndex],
    control: &ValueVec,
    dst: &mut [Word],
) -> Result<()> {
    let cs = op.circuit.constraint_system();
    ensure!(
        cs.n_inout == op.ports.len() && cs.n_inout != 0 && cs.n_private > 0,
        "invalid operation template"
    );
    ensure!(
        ports.len().is_multiple_of(cs.n_inout)
            && dst.len() == ports.len() / cs.n_inout * cs.n_private,
        "incorrect operation witness shape"
    );
    // Reuse the same evaluation scratch for consecutive instances on one worker.
    dst.par_chunks_mut(cs.n_private)
        .zip_eq(ports.par_chunks(cs.n_inout))
        .try_for_each_init(
            || op.circuit.new_witness_filler(),
            |filler, (row, input)| -> Result<()> {
                for (&port, &source) in op.ports.iter().zip(input) {
                    filler[port] = control[source];
                }
                op.circuit.populate_wire_witness(filler)?;
                row.copy_from_slice(filler.value_vec().non_public());
                Ok(())
            },
        )
}

impl Collection {
    pub(crate) fn prepare_outer<F: ShortBaseField<Extension = F>>(
        prior: &Prior,
        expected: &Expected,
        digest: [u8; 32],
    ) -> Result<Self> {
        let ((control, metadata), schedule) =
            dispatch::collect_with_dots(|| hidden::prepare_shared::<F>(prior, expected))?;
        schedule.check(&control.circuit)?;
        let params = match prior.field {
            ModelField::F65521Ext8 => (F65521, 8, 17),
            ModelField::KoalaBearExt4 => (KOALA_BEAR, 4, 3),
        };
        let [hashes, products] = schedule.counts;
        let (sums, dots) = (schedule.additions, schedule.dots);
        ensure!(
            schedule.is_sparse()
                && !schedule.projected
                && !schedule.rounds.is_empty()
                && schedule.field == params
                && hashes > 0
                && products > 0
                && sums > 0,
            "invalid direct operation schedule"
        );
        let degree = params.1;
        let mut operations = vec![
            Operation::hash_pair_template(2, false)?,
            Operation::direct_product(params, 1)?,
            Operation::sum_template(1, params.0, false)?,
        ];
        if dots != 0 {
            operations.push(Operation::direct_product(params, dispatch::DOT_TERMS)?);
        }
        let sources: Vec<_> = schedule.source_indices(&control.circuit).collect();
        ensure!(sources.len() >= 4, "missing public digest");
        let (visible, mut remaining) = sources.split_at(4);
        let calls = [hashes, products, sums, dots];
        let widths = [35, 3 * degree, 3, (2 * dispatch::DOT_TERMS + 1) * degree];
        let lanes = [2, 1, 64, 1];
        let mut blocks = Vec::new();
        let mut logical_ports = 4;
        for (i, op) in operations.iter().enumerate() {
            let cs = op.circuit.constraint_system();
            ensure!(
                cs.n_inout == widths[i] * lanes[i],
                "incorrect template port layout"
            );
            let ports = route(&mut remaining, calls[i], widths[i], lanes[i])?;
            logical_ports += calls[i] * widths[i];
            blocks.push((
                op.circuit.shared_constraints(),
                Arc::<[ValueIndex]>::from(ports),
            ));
        }
        ensure!(remaining.is_empty(), "unbound operation family");
        #[cfg(feature = "outer-range-table")]
        range_table::attach(
            control.circuit.constraint_system(),
            params,
            dots,
            &mut blocks,
            &mut operations,
        )?;
        let (cs, layout) = merge::compile(control.circuit.shared_constraints(), visible, &blocks)?;
        eprintln!(
            "single_template_rows={} single_instances={}",
            cs.families
                .iter()
                .flat_map(|f| f.template.row_counts())
                .sum::<usize>(),
            cs.families.iter().map(|f| f.instances).sum::<usize>()
        );
        eprintln!(
            "single_private_words={} single_and={} single_zero={} single_imul={} single_bmul={}",
            cs.header.n_private,
            cs.n_and_constraints(),
            cs.n_zero_constraints(),
            cs.n_imul_constraints(),
            cs.n_bmul_constraints()
        );
        let words = std::array::from_fn(|i| {
            let src = if i < 4 { &prior.digest } else { &digest };
            let start = 8 * (i % 4);
            Word(u64::from_le_bytes(
                src[start..start + 8].try_into().unwrap(),
            ))
        });
        let ports = blocks.into_iter().map(|b| b.1).collect();
        Ok(Self {
            cs,
            layout,
            control,
            metadata,
            root_digest: prior.digest,
            words,
            operations,
            ports,
            calls,
            logical_ports,
            rounds: schedule.rounds,
        })
    }

    pub(crate) fn counts(&self) -> [usize; 2] {
        [self.calls[0], self.calls[1]]
    }
    pub(crate) fn batch_counts(&self) -> [usize; 2] {
        [1, 1]
    }
    pub(crate) fn sum_counts(&self) -> [usize; 2] {
        [self.calls[2], 1]
    }
    pub(crate) fn dot_counts(&self) -> [usize; 2] {
        [self.calls[3], usize::from(self.calls[3] != 0)]
    }
    pub(crate) fn port_counts(&self) -> [usize; 2] {
        [self.logical_ports, 0]
    }
    pub(crate) fn control_count(&self) -> usize {
        1
    }

    pub(crate) fn prove_hidden<F: ShortBaseField<Extension = F>>(
        self,
        data: &Private,
        root: &[u8; 32],
        salt: &[u8; 32],
        proof: &OpeningWitness<F>,
    ) -> Result<Run> {
        let start = Instant::now();
        let verifier = Verifier::from_templates(self.cs)?;
        let prover = Prover::new(&verifier)?;
        let setup = start.elapsed();
        let start = Instant::now();
        let values = self
            .control
            .fill_with(&self.root_digest, root, salt, proof, |filler| {
                self.metadata.fill(filler, data)
            })?
            .into_value_vec();
        // Only omit the redundant control preflight. Proving, public
        // binding, self-verification and standalone verification still run.
        if cfg!(any(
            test,
            debug_assertions,
            not(feature = "outer-karatsuba")
        )) || std::env::var_os("PARCOMM_CHECK_CONTROL").is_some()
        {
            self.control.circuit.constraint_system().verify(&values)?;
        }
        ensure!(
            values.inout().get(..4) == Some(&self.words[..4]),
            "unexpected public digest"
        );
        let binding = self.words[4..].try_into().unwrap();
        let full = self.layout.assemble(&values, binding, |i, dst| {
            populate(&self.operations[i], &self.ports[i], &values, dst)
        })?;
        ensure!(full.inout() == self.words, "unexpected public statement");
        drop((
            self.control,
            self.metadata,
            self.layout,
            self.ports,
            self.operations,
            values,
        ));
        let witness = start.elapsed();
        let start = Instant::now();
        let proof = prover.prove(&verifier, &full)?;
        let prove = start.elapsed();
        drop((prover, full));
        let start = Instant::now();
        verifier.verify_collection(&self.words, proof.clone())?;
        Ok(Run {
            setup,
            witness,
            prove,
            verify: start.elapsed(),
            proof,
        })
    }

    pub(crate) fn into_verifier(self) -> Result<(Verifier, [Word; 8])> {
        let Self { cs, words, .. } = self;
        Ok((Verifier::from_templates(cs)?, words))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merge::Block;

    #[test]
    fn every_lane_references_the_original_wire() {
        for lanes in [1, 2, 64] {
            for count in [1usize, 2, 3, 63, 64, 65, 127, 128, 129] {
                let stride = count.next_multiple_of(2usize);
                let input = (0..3 * stride + 1)
                    .map(|i| ValueIndex::private(i as u32))
                    .collect::<Vec<_>>();
                let mut sources = input.as_slice();
                let result = route(&mut sources, count, 3, lanes).unwrap();
                assert_eq!(sources, &input[3 * stride..]);
                for (i, &wire) in result.iter().enumerate() {
                    let slot = (i / (3 * lanes) * lanes + i % lanes).min(count - 1);
                    assert_eq!(wire, input[(i / lanes % 3) * stride + slot]);
                }
            }
        }
    }

    #[test]
    fn one_proof_includes_real_dots_and_linked_hashes() -> Result<()> {
        use binius_circuits::blake3::ref_compress;
        use binius_core::ValueVecLayout;

        // All four real templates read the same word at different ports.
        // The small F65521 comparison has no full dot blocks.
        let params = (F65521, 8, 17);
        let ops = [
            Operation::hash_pair_template(2, false)?,
            Operation::direct_product(params, 1)?,
            Operation::sum_template(1, params.0, false)?,
            Operation::direct_product(params, dispatch::DOT_TERMS)?,
        ];
        let zero = ValueIndex::private(0);
        let one = ValueIndex::private(1);
        let mut input: Vec<_> = (0..4).map(|i| Word(i + 5)).collect();
        input.extend([
            Word::ZERO,
            Word(1),
            Word(2),
            Word(64),
            Word(dispatch::DOT_TERMS as u64),
        ]);
        // The second BLAKE3 compression consumes the first one's chaining value.
        let mut msg = [0; 16];
        msg[0] = 1;
        let left = ref_compress(&[0; 8], &msg, 0, 64, 0);
        let right = ref_compress(&left, &msg, 0, 64, 0);
        input.extend(left.into_iter().chain(right).map(|v| Word(v.into())));
        let layout = ValueVecLayout {
            n_const: 0,
            n_inout: 4,
            n_witness: input.len() - 4,
            n_internal: 0,
            n_scratch: 0,
        };
        let control = layout.constraint_system_shape(vec![]);
        let mut raw = ValueVec::new(&layout);
        for (i, word) in input.into_iter().enumerate() {
            *raw.word_mut(i as u32) = word;
        }
        let mut blocks = ops
            .iter()
            .map(|op| Block {
                cs: op.circuit.constraint_system(),
                ports: vec![zero; op.ports.len()],
            })
            .collect::<Vec<_>>();
        for col in 0..8 {
            let term = ValueIndex::private(5 + col as u32);
            blocks[0].ports[2 * col + 1] = term;
            blocks[0].ports[54 + 2 * col] = term;
            blocks[0].ports[55 + 2 * col] = ValueIndex::private(13 + col as u32);
        }
        blocks[0].ports[16..18].fill(one);
        blocks[0].ports[50..52].fill(ValueIndex::private(3));
        for slot in [0, 8, 16] {
            blocks[1].ports[slot] = one;
        }
        blocks[2].ports[..128].fill(one);
        blocks[2].ports[128..].fill(ValueIndex::private(2));
        for pair in blocks[3].ports[..16 * dispatch::DOT_TERMS].chunks_exact_mut(16) {
            pair[0] = one;
            pair[8] = one;
        }
        blocks[3].ports[16 * dispatch::DOT_TERMS] = ValueIndex::private(4);
        let (cs, merged) = merge::merge(&control, &[0, 1, 2, 3].map(ValueIndex::inout), &blocks)?;
        let trace = merged.assemble(&raw, &[Word(7); 4], |i, dst| {
            populate(&ops[i], &blocks[i].ports, &raw, dst)
        })?;
        cs.verify(&trace)?;
        let words: [Word; 8] = trace.inout().try_into().unwrap();
        let direct = Verifier::new(cs)?;
        let packed = blocks
            .iter()
            .map(|b| {
                (
                    Arc::new(b.cs.clone()),
                    Arc::<[ValueIndex]>::from(b.ports.clone()),
                )
            })
            .collect::<Vec<_>>();
        let (implicit, _) = merge::compile(
            Arc::new(control),
            &[0, 1, 2, 3].map(ValueIndex::inout),
            &packed,
        )?;
        let verifier = Verifier::from_templates(implicit)?;
        let prover = Prover::new(&verifier)?;
        let proof = prover.prove(&verifier, &trace)?;
        direct.verify_collection(&words, proof.clone())?;
        verifier.verify_collection(&words, proof)
    }

    #[test]
    fn direct_dots_and_template_sizes() -> Result<()> {
        for params in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
            let (modulus, degree, nr) = params;
            let hash = Operation::hash_pair_template(2, false)?;
            let sum = Operation::sum_template(1, modulus, false)?;
            let product = Operation::direct_product(params, 1)?;
            let dot = Operation::direct_product(params, dispatch::DOT_TERMS)?;
            let private = |op: &Operation| op.circuit.constraint_system().n_private;
            eprintln!(
                "TEMPLATE_WORDS {} {} {} {} {}",
                modulus,
                private(&hash),
                private(&product),
                private(&sum),
                private(&dot)
            );
            for (op, n) in [(&product, 1), (&dot, dispatch::DOT_TERMS)] {
                // Each term multiplies X^(degree-1) by X, reducing X^degree to nr.
                let mut raw = vec![Word::ZERO; op.ports.len()];
                let output = 2 * degree * n;
                for pair in raw[..output].chunks_exact_mut(2 * degree) {
                    pair[degree - 1] = Word(1);
                    pair[degree + 1] = Word(1);
                }
                raw[output] = Word(n as u64 * nr);
                let accepted = |values: &[Word]| {
                    let mut fill = op.circuit.new_witness_filler();
                    for (&wire, &value) in op.ports.iter().zip(values) {
                        fill[wire] = value;
                    }
                    op.circuit.populate_wire_witness(&mut fill).is_ok()
                        && op
                            .circuit
                            .constraint_system()
                            .verify(fill.value_vec())
                            .is_ok()
                };
                assert!(accepted(&raw));
                for index in [degree - 1, output - 1, output, output + degree - 1] {
                    let orig = raw[index];
                    raw[index] = Word(orig.0 ^ 1);
                    assert!(!accepted(&raw));
                    raw[index] = Word(orig.0 + modulus);
                    assert!(!accepted(&raw));
                    raw[index] = orig;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn direct_sums_do_not_have_a_projection_bit() -> Result<()> {
        for modulus in [F65521, KOALA_BEAR] {
            let op = Operation::sum_template(1, modulus, false)?;
            for lane in [0, 1, 63, 64, 127, 128, 191] {
                let mut filler = op.circuit.new_witness_filler();
                for &wire in &op.ports {
                    filler[wire] = Word::ZERO;
                }
                filler[op.ports[lane]] = Word(1u64 << 63);
                if op.circuit.populate_wire_witness(&mut filler).is_ok() {
                    assert!(
                        op.circuit
                            .constraint_system()
                            .verify(filler.value_vec())
                            .is_err()
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "template_capacity.rs"]
mod template_capacity;

#[cfg(all(test, feature = "outer-karatsuba"))]
#[path = "karatsuba_tests.rs"]
mod karatsuba_tests;
