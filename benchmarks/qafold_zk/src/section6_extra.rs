// Reusable opening setup and commit-time ZK shape-validity collection.

use opening_gadgets::section6_shape::{self, RegistrationControl, RegistrationStatement};
use std::path::Path;
use std::time::Duration;

pub(crate) fn pack_public_words(first: &[u8; 32], second: &[u8; 32]) -> [Word; 8] {
    std::array::from_fn(|i| {
        let src = if i < 4 { first } else { second };
        let start = 8 * (i % 4);
        Word(u64::from_le_bytes(
            src[start..start + 8].try_into().unwrap(),
        ))
    })
}

pub(crate) struct ReusableOpening {
    control: Control,
    layout: merge::Layout,
    operations: Vec<Operation>,
    ports: Vec<Arc<[ValueIndex]>>,
    verifier: Verifier,
    prover: Prover,
}

impl Collection {
    /// Run ZK setup once so the returned handle can prove arbitrary openings
    /// sharing the same capacity and profile parameters without recompiling.
    pub(crate) fn into_reusable(self) -> Result<(ReusableOpening, Duration)> {
        let start = Instant::now();
        let verifier = Verifier::from_section6(self.cs)?;
        let prover = Prover::new(&verifier)?;
        let setup = start.elapsed();
        Ok((
            ReusableOpening {
                control: self.control,
                layout: self.layout,
                operations: self.operations,
                ports: self.ports,
                verifier,
                prover,
            },
            setup,
        ))
    }
}

impl ReusableOpening {
    pub(crate) fn prove_one<F: ShortBaseField<Extension = F>>(
        &self,
        statement: &Statement,
        digest: [u8; 32],
        private_dir: &Path,
    ) -> Result<Run> {
        let words = pack_public_words(&statement.commitments_digest(), &digest);
        let start = Instant::now();
        let values = self
            .control
            .fill_for_statement::<F>(statement, private_dir)?
            .into_value_vec();
        if cfg!(any(
            test,
            debug_assertions,
            not(feature = "outer-karatsuba")
        )) || std::env::var_os("PARCOMM_CHECK_CONTROL").is_some()
        {
            self.control.circuit.constraint_system().verify(&values)?;
        }
        ensure!(
            values.inout().get(..4) == Some(&words[..4]),
            "unexpected public commitments digest"
        );
        let binding = words[4..].try_into().unwrap();
        let full = self.layout.assemble(&values, binding, |i, dst| {
            populate(&self.operations[i], &self.ports[i], &values, dst)
        })?;
        ensure!(full.inout() == words, "unexpected public statement");
        drop(values);
        let witness = start.elapsed();
        let start = Instant::now();
        let proof = self.prover.prove(&self.verifier, &full)?;
        let prove = start.elapsed();
        drop(full);
        let start = Instant::now();
        self.verifier.verify_section6(&words, proof.clone())?;
        Ok(Run {
            setup: Duration::ZERO,
            witness,
            prove,
            verify: start.elapsed(),
            proof,
        })
    }
}

pub(crate) struct RegistrationCollection {
    cs: Implicit,
    layout: merge::Layout,
    control: RegistrationControl,
    words: [Word; 8],
    operations: Vec<Operation>,
    ports: Vec<Arc<[ValueIndex]>>,
    calls: [usize; 4],
    logical_ports: usize,
    pub(crate) rounds: Vec<(usize, usize)>,
}

impl RegistrationCollection {
    pub(crate) fn prepare_outer<F: ShortBaseField<Extension = F>>(
        statement: &RegistrationStatement,
        digest: [u8; 32],
    ) -> Result<Self> {
        let (control, schedule) =
            dispatch::collect_with_dots(|| section6_shape::prepare::<F>(statement))?;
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
            "invalid Section 6 registration operation schedule"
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
        ensure!(sources.len() >= 4, "missing public shape commitment");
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
                "incorrect registration template port layout"
            );
            let ports = route(&mut remaining, calls[i], widths[i], lanes[i])?;
            logical_ports += calls[i] * widths[i];
            blocks.push((
                op.circuit.shared_constraints(),
                Arc::<[ValueIndex]>::from(ports),
            ));
        }
        ensure!(
            remaining.is_empty(),
            "unbound registration operation family"
        );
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
            "reg_template_rows={} reg_instances={}",
            cs.families
                .iter()
                .flat_map(|f| f.template.row_counts())
                .sum::<usize>(),
            cs.families.iter().map(|f| f.instances).sum::<usize>()
        );
        eprintln!(
            "reg_private_words={} reg_and={} reg_zero={} reg_imul={} reg_bmul={}",
            cs.header.n_private,
            cs.n_and_constraints(),
            cs.n_zero_constraints(),
            cs.n_imul_constraints(),
            cs.n_bmul_constraints()
        );
        let words = pack_public_words(&statement.shape_root, &digest);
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

    pub(crate) fn prove_registration<F: ShortBaseField<Extension = F>>(
        self,
        private_dir: &Path,
    ) -> Result<Run> {
        let start = Instant::now();
        let verifier = Verifier::from_section6(self.cs)?;
        let prover = Prover::new(&verifier)?;
        let setup = start.elapsed();
        let start = Instant::now();
        let values = self.control.fill::<F>(private_dir)?.into_value_vec();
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
            "unexpected public shape commitment"
        );
        let binding = self.words[4..].try_into().unwrap();
        let full = self.layout.assemble(&values, binding, |i, dst| {
            populate(&self.operations[i], &self.ports[i], &values, dst)
        })?;
        ensure!(
            full.inout() == self.words,
            "unexpected public registration statement"
        );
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
