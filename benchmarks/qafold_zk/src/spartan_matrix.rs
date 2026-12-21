//! The three Spartan segment evaluations are batched after their values and
//! both BaseFold points are fixed. For every nonzero of A, B or C the first
//! index addresses (operand, row), the second addresses (segment, wire).
//! The two lookup tables have a succinct formula except for public inputs.
use super::*;
use binius_iop::channel::TransparentEvalFn;
use binius_math::multilinear::eq::eq_ind_zero;
use binius_spartan_frontend::constraint_system::WitnessSegment;
use binius_spartan_verifier::{
    constraint_system::ConstraintSystemPadded, wrapper::zk_wrapped_channel::MatrixClaim,
};

type System = ConstraintSystemPadded<F>;
const MATRIX_DOMAIN: Word = Word(u64::from_le_bytes(*b"S6MAT003"));

pub(crate) struct MatrixKey(IndexKey, usize);

fn indices(cs: &System, layout: Layout) -> [Vec<usize>; 2] {
    let span = 1 << (layout.width - 2);
    let mut rows = Vec::with_capacity(layout.len());
    let mut columns = Vec::with_capacity(layout.len());
    for (row, mul) in cs.mul_constraints().iter().enumerate() {
        for (operand, terms) in [&mul.a, &mul.b, &mul.c].into_iter().enumerate() {
            for wire in terms.wires() {
                let segment = match wire.segment {
                    WitnessSegment::Public => 0,
                    WitnessSegment::Precommit => 1,
                    WitnessSegment::Private => 2,
                };
                rows.push(operand * span + row);
                columns.push(segment * span + wire.index as usize);
            }
        }
    }
    // The unused fourth operand and segment both have identically zero weight.
    rows.resize(layout.len(), 3 * span);
    columns.resize(layout.len(), 3 * span);
    [rows, columns]
}

fn tables(claim: &MatrixClaim<F>, span: usize, rho: F) -> [FieldBuffer<Packed>; 2] {
    // Fill the packed buffers directly. Short segments leave a zero tail,
    // including the entire fourth segment used by padding addresses.
    let log_len = span.ilog2() as usize + 2;
    let mut rows = FieldBuffer::<Packed>::zeros(log_len);
    let mut columns = FieldBuffer::<Packed>::zeros(log_len);
    for (i, w) in eq_ind_partial_eval_scalars(&claim.row)
        .into_iter()
        .enumerate()
    {
        let weighted = w * claim.lambda;
        rows.set(i, w);
        rows.set(span + i, weighted);
        rows.set(2 * span + i, weighted * claim.lambda);
    }
    for (i, &v) in claim.public.iter().enumerate() {
        columns.set(i, v);
    }
    for (segment, point, scale) in [(1, &claim.precommit, rho), (2, &claim.private, rho * rho)] {
        let scaled =
            binius_math::multilinear::eq::scaled_eq_ind_partial_eval::<Packed>(point, scale);
        for (i, w) in scaled.iter_scalars().enumerate() {
            columns.set(segment * span + i, w);
        }
    }
    [rows, columns]
}

fn padded_eq(point: &[F], coords: &[F]) -> F {
    let (low, high) = coords.split_at(point.len());
    eq_ind(point, low) * eq_ind_zero(high)
}

/// Evaluate the exact public prefix followed by implicit zeroes. Coordinates
/// are little-endian. A missing upper half contributes just (1 - x) on the
/// lower half. The recursion visits O(prefix length + point length) nodes,
/// uses logarithmic stack space and never allocates a padded tensor.
fn public_mle(prefix: &[F], point: &[F]) -> F {
    if prefix.is_empty() {
        return F::ZERO;
    }
    let Some((&x, low)) = point.split_last() else {
        debug_assert_eq!(prefix.len(), 1);
        return prefix[0];
    };
    let mid = 1usize << low.len();
    if prefix.len() <= mid {
        return (F::ONE - x) * public_mle(prefix, low);
    }
    let (left, right) = prefix.split_at(mid);
    let a = public_mle(left, low);
    a + x * (public_mle(right, low) - a)
}

fn evaluators(claim: MatrixClaim<F>, rho: F) -> [TransparentEvalFn<F>; 2] {
    let MatrixClaim {
        public,
        row,
        lambda,
        precommit,
        private,
        ..
    } = claim;
    [
        Box::new(move |coords| {
            let (index, tag) = coords.split_at(coords.len() - 2);
            let weights = eq_ind_partial_eval_scalars(tag);
            padded_eq(&row, index) * (weights[0] + lambda * (weights[1] + lambda * weights[2]))
        }),
        Box::new(move |coords| {
            let (index, tag) = coords.split_at(coords.len() - 2);
            let weights = eq_ind_partial_eval_scalars(tag);
            let start = std::time::Instant::now();
            let x = public_mle(&public, index);
            if std::env::var_os("PARCOMM_VERIFY_PROFILE").is_some() {
                eprintln!("public_mle_s={:.9}", start.elapsed().as_secs_f64());
            }
            weights[0] * x
                + rho
                    * (weights[1] * padded_eq(&precommit, index)
                        + rho * weights[2] * padded_eq(&private, index))
        }),
    ]
}

fn combined(values: [F; 3], rho: F) -> F {
    values[0] + rho * (values[1] + rho * values[2])
}

/// The matrix layout fixes the full column domain. Bind the exact number
/// of live public slots and every value in order, including live zeros.
/// The remaining columns in this segment are zero by construction.
fn observe_statement(
    mut writer: binius_transcript::TranscriptWriter<'_, impl binius_transcript::BufMut>,
    layout: Layout,
    words: &[Word; 8],
    claim: &MatrixClaim<F>,
) {
    writer.write_slice(&[MATRIX_DOMAIN]);
    writer.write_slice(&layout.binding(words));
    writer.write_scalar(claim.lambda);
    for part in [&claim.row, &claim.precommit, &claim.private] {
        writer.write_scalar(F::new(part.len() as u128));
        writer.write_scalar_slice(part);
    }
    writer.write_scalar(F::new(claim.public.len() as u128));
    writer.write_scalar_slice(&claim.public);
    writer.write_scalar_slice(&claim.values);
}

impl MatrixKey {
    pub(crate) fn release_cache(&mut self) {
        self.0.cached = None;
    }

    pub(crate) fn setup(cs: &System, public_len: usize, budget: &mut IndexBudget) -> Result<Self> {
        ensure!(
            public_len > 0 && public_len.next_power_of_two() == (1usize << cs.log_public()),
            "wrong Spartan public domain"
        );
        let count = cs
            .mul_constraints()
            .iter()
            .map(|row| row.a.wires().len() + row.b.wires().len() + row.c.wires().len())
            .sum::<usize>();
        let log_len = count.max(256).next_power_of_two().ilog2() as usize;
        let width = 2 + [
            cs.mul_constraints().len().ilog2(),
            cs.log_public(),
            cs.log_precommit(),
            cs.log_private(),
        ]
        .into_iter()
        .max()
        .unwrap() as usize;
        let layout = Layout {
            bits: 0,
            width,
            log_len,
            digits: 2,
        };
        eprintln!(
            "spartan_matrix_terms={count} spartan_index_log={log_len} spartan_table_log={width}"
        );
        layout.check_memory("spartan")?;
        Ok(Self(
            IndexKey::for_indices(layout, &indices(cs, layout), budget)?,
            public_len,
        ))
    }

    pub(crate) fn prove(
        &self,
        cs: &System,
        words: &[Word; 8],
        claim: &MatrixClaim<F>,
    ) -> Result<Vec<u8>> {
        ensure!(claim.public.len() == self.1, "wrong Spartan public prefix");
        let layout = self.0.layout;
        let indices = indices(cs, layout);
        let compiler = additive_fri::prover(&self.0.pcs);
        let mut transcript = ProverTranscript::new(OuterChallenger::default());
        observe_statement(transcript.observe(), layout, words, claim);
        let mut channel = compiler
            .create_channel_without_zk(OuterMerkle::new(&mut transcript, true), GlobalAllocator);
        let frozen = self.0.commit_or_replay(&mut channel, &indices);
        let rho = channel.sample();
        let tables = tables(claim, 1 << (layout.width - 2), rho);
        let factors = std::array::from_fn(|digit| {
            gather_factors(
                std::slice::from_ref(&indices[digit]),
                std::slice::from_ref(&tables[digit]),
            )
        });
        let output = prove_single(
            bivariate_product_prover::<_, F, Packed>(
                &GlobalAllocator,
                factors,
                combined(claim.values, rho),
            ),
            &mut channel,
        );
        let point = output.challenges.into_iter().rev().collect::<Vec<_>>();
        channel.send_many(&output.multilinear_evals);
        let query = prove_lookups(
            &mut channel,
            frozen,
            &indices,
            tables.into(),
            &point,
            output.multilinear_evals.into(),
        )?;
        drop(indices);
        channel.finish_public_columns(&query.columns, &query.point);
        let mut proof = transcript.finalize();
        ensure!(
            proof.starts_with(&self.0.root),
            "wrong prover matrix commitment"
        );
        for value in claim.values {
            proof.extend(u128::from(value).to_le_bytes());
        }
        Ok(proof)
    }

    pub(crate) fn read_values(proof: &mut Vec<u8>) -> Result<[F; 3]> {
        let (data, values) = proof
            .split_last_chunk::<48>()
            .context("missing matrix values")?;
        let results = std::array::from_fn(|i| {
            F::new(u128::from_le_bytes(
                values[i * 16..][..16].try_into().unwrap(),
            ))
        });
        proof.truncate(data.len());
        Ok(results)
    }

    pub(crate) fn verify(
        &self,
        words: &[Word; 8],
        claim: MatrixClaim<F>,
        proof: Vec<u8>,
    ) -> Result<()> {
        ensure!(claim.public.len() == self.1, "wrong Spartan public prefix");
        let layout = self.0.layout;
        ensure!(
            proof.starts_with(&self.0.root),
            "wrong Spartan matrix commitment"
        );
        let mut transcript = VerifierTranscript::new(OuterChallenger::default(), proof);
        let start = std::time::Instant::now();
        observe_statement(transcript.observe(), layout, words, &claim);
        if std::env::var_os("PARCOMM_VERIFY_PROFILE").is_some() {
            eprintln!("matrix_observe_s={:.9}", start.elapsed().as_secs_f64());
        }
        let mut channel = self
            .0
            .pcs
            .create_channel_from_transcript::<OuterHashSuite, OuterChallenger, _>(&mut transcript);
        let frozen = (0..2)
            .map(|_| channel.recv_oracle(layout.len(), false))
            .collect::<Result<Vec<_>, _>>()?;
        let rho = channel.sample();
        let sum = sumcheck::verify(layout.log_len, 2, combined(claim.values, rho), &mut channel)?;
        let point = sum.challenges.into_iter().rev().collect::<Vec<_>>();
        let factors: [F; 2] = channel.recv_array()?;
        ensure!(
            factors[0] * factors[1] == sum.eval,
            "incorrect matrix product"
        );
        let tables =
            evaluators(claim, rho)
                .into_iter()
                .zip(factors)
                .map(|(table_eval, eval_claim)| TransparentTableLookup {
                    lookup: TableLookup {
                        n_vars: layout.width,
                        lookers: vec![LookerClaim {
                            eval_point: &point,
                            eval_claim,
                        }],
                    },
                    table_eval,
                });
        self.0.verify_lookups(&mut channel, frozen, tables)?;
        channel.finish()?;
        transcript.finalize()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use binius_math::multilinear::evaluate::evaluate_inplace_scalars;

    #[test]
    fn public_prefix_matches_explicit_zero_extension() {
        for bits in [0, 1, 2, 3, 4, 7, 10, 15] {
            let n = 1usize << bits;
            let values: Vec<_> = (0..n)
                .map(|i| F::new(0xd741_8735_u128.wrapping_pow(i as u32 + 1)))
                .collect();
            for point in [
                vec![F::ZERO; bits],
                vec![F::ONE; bits],
                (0..bits)
                    .map(|i| F::new(0x298e_3721_u128.wrapping_pow(i as u32 + 2)))
                    .collect(),
            ] {
                for len in [0, 1, n / 2, n / 2 + 1, n * 2 / 3, n - 1, n] {
                    let mut dense = values.clone();
                    dense[len..].fill(F::ZERO);
                    assert_eq!(
                        public_mle(&values[..len], &point),
                        evaluate_inplace_scalars(dense, &point)
                    );
                }
            }
        }
        // A full table for this point would take 16 TiB.
        let x = vec![F::new(31); 40];
        assert_eq!(public_mle(&[F::ONE], &x), eq_ind_zero(&x));
    }

    #[test]
    fn transcript_binds_prefix_length_and_live_zeros() {
        let layout = Layout {
            bits: 0,
            width: 22,
            log_len: 21,
            digits: 2,
        };
        let challenge = |public| {
            let claim = MatrixClaim {
                row: vec![F::new(13); 11],
                lambda: F::new(17),
                public,
                precommit: vec![F::new(29); 7],
                private: vec![F::new(31); 15],
                values: [F::ZERO, F::ONE, F::new(37)],
            };
            let mut transcript = VerifierTranscript::new(OuterChallenger::default(), vec![]);
            observe_statement(transcript.observe(), layout, &[Word(17); 8], &claim);
            IPVerifierChannel::<F>::sample(&mut transcript)
        };
        let baseline = challenge(vec![F::ONE, F::ZERO, F::ONE]);
        assert_ne!(baseline, challenge(vec![F::ONE, F::ZERO, F::ONE, F::ZERO]));
        assert_ne!(baseline, challenge(vec![F::ONE, F::ONE, F::ZERO]));
        assert_ne!(baseline, challenge(vec![F::ONE, F::ZERO, F::ZERO]));
    }
}
