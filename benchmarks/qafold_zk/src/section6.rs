//! Fuse the hidden verifier and the four operation families before proving.
//! Each operation port denotes an existing control word. There is no copy
//! transcript, projected y, M4 oracle, or standalone proof for any template.
use super::{Operation, Run};
#[cfg(feature = "outer-range-table")]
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
    model_wire::ModelField,
    raw_field::{F65521, KOALA_BEAR},
    section6::{self, Control, Statement},
};
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct Collection {
    cs: Implicit,
    layout: merge::Layout,
    control: Control,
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
        statement: &Statement,
        digest: [u8; 32],
    ) -> Result<Self> {
        let (control, schedule) =
            dispatch::collect_with_dots(|| section6::prepare::<F>(statement))?;
        schedule.check(&control.circuit)?;
        let params = match statement.field {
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
        let (cs, layout) =
            merge::compile_section6(control.circuit.shared_constraints(), visible, &blocks)?;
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
        let words = pack_public_words(&statement.commitments_digest(), &digest);
        let ports = blocks.into_iter().map(|b| b.1).collect();
        Ok(Self {
            cs,
            layout,
            control,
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
        private_dir: &std::path::Path,
    ) -> Result<Run> {
        let start = Instant::now();
        let verifier = Verifier::from_section6(self.cs)?;
        let prover = Prover::new(&verifier)?;
        let setup = start.elapsed();
        let start = Instant::now();
        let values = self.control.fill::<F>(private_dir)?.into_value_vec();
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
        verifier.verify_section6(&self.words, proof.clone())?;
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
        Ok((Verifier::from_section6_online(cs)?, words))
    }
}

include!("section6_extra.rs");
#[path = "section6_api.rs"]
mod api;
pub use api::{
    ExpectedClaims, RegisteredVerifier, TrustedPrior, prove, prove_batch, register, verify,
    verify_batch, verify_registered, verify_registration,
};
