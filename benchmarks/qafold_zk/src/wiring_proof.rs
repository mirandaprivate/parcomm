//! Sparse evaluation argument for the public shift matrix. The matrix is
//! fixed by the local circuit, never supplied by the peer. Each operand term
//! contributes one address, including the selector for the public segment.
//! Repeated terms cancel in characteristic two.
//!
//! Split each address into digits. At a query x the matrix MLE is
//!   sum_i product_j eq(x_j, digit_j(i)).
//! A quadratic sumcheck and a product tree reduce this to lookups in short
//! equality tables. LogUp* authenticates their indices against the setup
//! commitment. Only public data ever enters this second BaseFold channel.
use crate::{
    additive_fri::{self, LOG_RATE, OuterChallenger, OuterHashSuite, QUERIES},
    outer_merkle::{Handle, OuterMerkle},
};
use anyhow::{Context, Result, ensure};
use binius_alloc::GlobalAllocator;
use binius_core::{Word, constraint_system::Operand};
use binius_field::{Field, Ghash128b as F, PackedField, arch::OptimalPackedB128 as Packed};
use binius_iop::{
    basefold::compiler::BaseFoldVerifierCompiler,
    channel::{IOPVerifierChannel, OracleSchedule, OracleSpec},
    logup_star::{self, TransparentTableLookup},
    merkle_tree::BinaryMerkleTreeScheme,
};
use binius_iop_prover::{
    basefold::channel::{BaseFoldOracle, BaseFoldProverChannel, PublicFirstRound},
    channel::IOPProverChannel,
};
use binius_ip::{
    MultilinearEvalClaim,
    channel::{IPVerifierChannel, WordIPVerifierChannel},
    logup_star::{LookerClaim, TableLookup},
    prodcheck, sumcheck,
};
use binius_ip_prover::{
    channel::{IPProverChannel, WordIPProverChannel},
    logup_star::{Looker, TableLookup as ProverLookup, witness::looker_denominator},
    prodcheck::ProdcheckProver,
    sumcheck::{
        bivariate_product_evaluator::BivariateProductEvaluator, bivariate_product_prover,
        mle_store::MleStore, prove_single, round_evaluator::SharedSumcheckProver,
    },
};
use binius_math::{
    FieldBuffer,
    inner_product::inner_product_par,
    line::extrapolate_line,
    multilinear::{
        eq::{eq_ind, eq_ind_partial_eval, eq_ind_partial_eval_scalars},
        fold::fold_highest_var_inplace,
    },
};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_utils::rayon::prelude::*;
use binius_verifier::{
    IOPVerifier,
    protocols::shift::{DeferredWiringClaim, LOG_SHIFT_COUNT},
    reduction::{LOG_OPERANDS, OPERATION_ARITIES},
};

type Claim = DeferredWiringClaim<F>;
#[path = "kronecker.rs"]
mod kronecker;
pub(crate) use kronecker::WiringKey;

/// Both the flat remainder and the two sparse tensor factors use the
/// same index commitment. Only setup and proving can request addresses.
trait AddressStream {
    fn visit(&self, emit: &mut dyn FnMut(u128) -> Result<()>) -> Result<()>;
}

impl AddressStream for Vec<u128> {
    fn visit(&self, emit: &mut dyn FnMut(u128) -> Result<()>) -> Result<()> {
        self.iter().copied().try_for_each(emit)
    }
}

#[path = "spartan_matrix.rs"]
mod spartan_matrix;
pub(crate) use spartan_matrix::MatrixKey;
const DOMAIN: Word = Word(u64::from_le_bytes(*b"S6WIR005"));
pub(crate) const TARGET_BLOCK_LOG: usize = 22;

// Limit peak scratch space without introducing a linear number of checks.
// A shift matrix with M entries uses at most 4 * ceil_pow2(log2 M) blocks.
// Larger matrices grow the block size once the logarithmic limit is reached.
fn block_log(full_log: usize, target: usize) -> usize {
    let budget = 2 + full_log.next_power_of_two().ilog2() as usize;
    full_log.min(target.max(8).max(full_log.saturating_sub(budget)))
}
const TERM_BITS: usize = LOG_OPERANDS + 2 * LOG_SHIFT_COUNT;

#[derive(Clone, Copy)]
struct Layout {
    bits: usize,
    log_len: usize,
    digits: usize,
    width: usize,
}

impl Layout {
    fn new(bits: usize, count: usize, target: usize) -> Result<(Self, usize)> {
        ensure!(bits < 128, "sparse address exceeds 127 bits");
        let full_log = count.max(256).next_power_of_two().ilog2() as usize;
        let log_len = block_log(full_log, target);
        let blocks = count.div_ceil(1 << log_len);
        // Leave space for the lookup tables relative to the index columns.
        let width_limit = log_len.saturating_sub(2).clamp(8, 20);
        let digits = (bits + 1).div_ceil(width_limit).next_power_of_two();
        let width = (bits + 1).div_ceil(digits);
        let layout = Self {
            bits,
            log_len,
            digits,
            width,
        };
        eprintln!(
            "wiring_terms={count} wiring_digits={digits} wiring_blocks={blocks} wiring_block_log={log_len}"
        );
        layout.check_memory("shift")?;
        Ok((layout, blocks))
    }

    // The two public arguments run sequentially. Check each independently,
    // before materializing the columns. This is a lower bound, excluding
    // sumcheck scratch, Merkle nodes, indices and the original circuit.
    fn check_memory(self, name: &str) -> Result<()> {
        let cells = self.digits as u128 * ((self.len() as u128) + (1u128 << self.width));
        let retained = cells * size_of::<F>() as u128 * (1 + (1 << LOG_RATE));
        eprintln!("{name}_wiring_retained_bytes={retained}");
        if let Some(limit) = std::env::var_os("PARCOMM_OUTER_MEMORY_BYTES") {
            let limit = limit
                .to_str()
                .context("invalid outer memory limit")?
                .parse::<u128>()?;
            ensure!(
                retained <= limit,
                "{name} wiring BaseFold buffers exceed {limit} bytes"
            );
        }
        Ok(())
    }

    fn len(self) -> usize {
        1 << self.log_len
    }

    fn binding(self, words: &[Word; 8]) -> Vec<Word> {
        let mut binding = vec![
            DOMAIN,
            Word(self.bits as u64),
            Word(self.log_len as u64),
            Word(self.digits as u64),
            Word(self.width as u64),
        ];
        binding.extend_from_slice(words);
        binding
    }

    fn query(self, claim: &Claim) -> Result<Vec<F>> {
        ensure!(claim.inputs.len() == self.bits, "invalid shift query width");
        let mut point = claim.inputs.clone();
        // All real addresses have bit self.bits = 0. Padding has that bit
        // set to one, so the extra zero coordinate kills every padded row.
        point.resize(self.width * self.digits, F::ZERO);
        Ok(point)
    }

    fn visit_blocks(
        source: &dyn AddressStream,
        layouts: impl IntoIterator<Item = Self>,
        mut consume: impl FnMut(usize, Self, &[Vec<usize>]) -> Result<()>,
    ) -> Result<()> {
        let mut layouts = layouts.into_iter();
        let Some(mut layout) = layouts.next() else {
            return source.visit(&mut |_| anyhow::bail!("unexpected shift address"));
        };
        let columns = |l: Self| {
            (0..l.digits)
                .map(|_| Vec::with_capacity(l.len()))
                .collect::<Vec<Vec<usize>>>()
        };
        let mut indices = columns(layout);
        let mut mask = (1usize << layout.width) - 1;
        let mut block = 0;
        source.visit(&mut |address| {
            if indices[0].len() == layout.len() {
                consume(block, layout, &indices)?;
                block += 1;
                let next = layouts.next().context("unexpected extra shift block")?;
                if next.log_len != layout.log_len || next.digits != layout.digits {
                    // The short final block can have a different digit width.
                    indices = columns(next);
                } else {
                    indices.iter_mut().for_each(Vec::clear);
                }
                layout = next;
                mask = (1usize << layout.width) - 1;
            }
            ensure!(address >> layout.bits == 0, "out-of-range wiring address");
            for (digit, column) in indices.iter_mut().enumerate() {
                column.push((address >> (digit * layout.width)) as usize & mask);
            }
            Ok(())
        })?;
        ensure!(
            layouts.next().is_none() && !indices[0].is_empty(),
            "missing shift block"
        );
        for (digit, column) in indices.iter_mut().enumerate() {
            let marker = ((1u128 << layout.bits) >> (digit * layout.width)) as usize & mask;
            column.resize(layout.len(), marker);
        }
        consume(block, layout, &indices)
    }
}

// All digits have a common, power-of-two row count. Split the packed
// output directly so that digit order stays identical to the scalar gather.
fn gather_factors(indices: &[Vec<usize>], tables: &[FieldBuffer<Packed>]) -> FieldBuffer<Packed> {
    let rows = indices[0].len();
    let digits = indices.len();
    assert!(rows.is_power_of_two() && digits.is_power_of_two());
    assert_eq!(digits, tables.len());
    assert!(indices.iter().all(|column| column.len() == rows));
    let log_rows = rows.ilog2() as usize;
    let log_len = log_rows + digits.ilog2() as usize;
    if log_rows < Packed::LOG_WIDTH {
        return indices
            .iter()
            .zip(tables)
            .flat_map(|(index, table)| index.iter().map(|&pos| table.get(pos)))
            .collect();
    }
    let words = (0..1usize << (log_len - Packed::LOG_WIDTH))
        .into_par_iter()
        .map(|word| {
            let first = word << Packed::LOG_WIDTH;
            let digit = first >> log_rows;
            let start = first & (rows - 1);
            let lanes = &indices[digit][start..start + Packed::WIDTH];
            Packed::from_scalars(lanes.iter().map(|&pos| tables[digit].get(pos)))
        })
        .collect::<Vec<_>>();
    FieldBuffer::new(log_len, words)
}

// A single public round commits the fixed index columns. The second round
// commits the query-dependent pushforwards only after the lookup claims.
fn commit_indices<C: IOPProverChannel<Packed, GlobalAllocator>>(
    channel: &mut C,
    indices: &[Vec<usize>],
) -> Vec<C::Oracle> {
    indices
        .iter()
        .map(|index| {
            let column = looker_denominator::<_, F, Packed>(&GlobalAllocator, F::ZERO, index);
            channel.send_oracle(column.as_view())
        })
        .collect()
}

// The online verifier retains only shape metadata, PCS verifier keys and roots.
struct SparseKey {
    blocks: Vec<IndexKey>,
}

impl SparseKey {
    fn release_cache(&mut self) {
        for key in &mut self.blocks {
            key.cached = None;
        }
    }

    fn setup(
        source: &dyn AddressStream,
        bits: usize,
        count: usize,
        target: usize,
        budget: &mut IndexBudget,
    ) -> Result<Self> {
        let (layout, expected) = Layout::new(bits, count, target)?;
        // Size the last commitment from the known address count. Recompute
        // its digit split too, so short tails have short lookup tables.
        let mut layouts = vec![layout; expected];
        let tail = count % layout.len();
        if tail != 0 && tail <= layout.len() / 2 && expected > 1 {
            layouts[expected - 1] = Layout::new(bits, tail, layout.log_len)?.0;
        }
        let mut blocks = Vec::with_capacity(expected);
        Layout::visit_blocks(source, layouts, |_, shape, indices| {
            blocks.push(IndexKey::for_indices(shape, indices, budget)?);
            Ok(())
        })?;
        Ok(Self { blocks })
    }

    pub(crate) fn prove(
        &self,
        source: &dyn AddressStream,
        words: &[Word; 8],
        claim: &Claim,
    ) -> Result<Vec<u8>> {
        // A canonical sentinel keeps the nested frames unambiguous when
        // every family is factored. No padded all-zero proof is necessary.
        if self.blocks.is_empty() {
            ensure!(claim.claimed == F::ZERO, "nonzero empty shift");
            return Ok(vec![0]);
        }
        let mut frame = Vec::new();
        let mut total = F::ZERO;
        let count = self.blocks.len();
        let layouts = self.blocks.iter().map(|key| key.layout);
        Layout::visit_blocks(source, layouts, |i, _, indices| {
            let key = self.blocks.get(i).context("missing shift commitment")?;
            let (partial, proof) = key.prove_block(indices, words, claim, i, count)?;
            total += partial;
            frame.extend(u128::from(partial).to_le_bytes());
            frame.extend(u64::try_from(proof.len())?.to_le_bytes());
            frame.extend(proof);
            Ok(())
        })?;
        ensure!(total == claim.claimed, "incorrect shift block sum");
        Ok(frame)
    }

    pub(crate) fn verify(&self, words: &[Word; 8], claim: &Claim, proof: Vec<u8>) -> Result<()> {
        // The setup, never the frame, controls the number and order of blocks.
        if self.blocks.is_empty() {
            ensure!(
                proof == [0] && claim.claimed == F::ZERO,
                "invalid empty shift"
            );
            return Ok(());
        }
        let mut rest = proof.as_slice();
        let mut total = F::ZERO;
        for (i, key) in self.blocks.iter().enumerate() {
            let (value, tail) = rest
                .split_first_chunk::<16>()
                .context("missing shift sum")?;
            let (size, tail) = tail
                .split_first_chunk::<8>()
                .context("missing shift length")?;
            let len = usize::try_from(u64::from_le_bytes(*size))?;
            let (block, tail) = tail
                .split_at_checked(len)
                .context("truncated shift proof")?;
            let partial = F::new(u128::from_le_bytes(*value));
            key.verify_block(words, claim, i, self.blocks.len(), partial, block.to_vec())?;
            total += partial;
            rest = tail;
        }
        ensure!(rest.is_empty(), "trailing shift blocks");
        ensure!(total == claim.claimed, "incorrect shift block sum");
        Ok(())
    }
}

type PublicIndex = PublicFirstRound<Packed, Handle>;

/// One budget for the entire computation key, including all Kronecker factors.
/// Disabling this optimization still commits every index in setup.
#[derive(Default)]
pub(crate) struct IndexBudget {
    remaining: usize,
    bytes: usize,
    cached: usize,
    total: usize,
}

impl IndexBudget {
    pub(crate) fn prover() -> Result<Self> {
        let remaining = match std::env::var("PARCOMM_PUBLIC_INDEX_CACHE_BYTES") {
            Ok(value) => value
                .parse()
                .context("invalid PARCOMM_PUBLIC_INDEX_CACHE_BYTES")?,
            Err(_) if std::env::var_os("PARCOMM_OUTER_MEMORY_BYTES").is_some() => 0,
            Err(_) => usize::try_from(6u64 << 30).unwrap_or(0),
        };
        Ok(Self {
            remaining,
            ..Self::default()
        })
    }

    fn retain(&mut self, mut round: PublicIndex) -> Option<Box<PublicIndex>> {
        self.total += 1;
        let bytes = round
            .buffer_bytes()
            .checked_add(round.commitment().retained_bytes())?;
        self.remaining = self.remaining.checked_sub(bytes)?;
        self.bytes += bytes;
        self.cached += 1;
        round.prepare_fold_order();
        Some(Box::new(round))
    }

    pub(crate) fn report(&self) {
        eprintln!(
            "public_index_cache_bytes={} cached_index_rounds={} total_index_rounds={}",
            self.bytes, self.cached, self.total
        );
    }
}

struct IndexKey {
    layout: Layout,
    pcs: BaseFoldVerifierCompiler<F>,
    root: [u8; 32],
    cached: Option<Box<PublicIndex>>,
}

impl IndexKey {
    fn for_indices(
        layout: Layout,
        indices: &[Vec<usize>],
        budget: &mut IndexBudget,
    ) -> Result<Self> {
        let schedule = OracleSchedule::from_rounds([
            vec![OracleSpec::new(layout.len()); layout.digits],
            vec![OracleSpec::new(1 << layout.width); layout.digits],
        ]);
        let pcs = BaseFoldVerifierCompiler::new(
            &BinaryMerkleTreeScheme::<F, OuterHashSuite>::new(),
            schedule,
            LOG_RATE,
            QUERIES,
        );
        let compiler = additive_fri::prover(&pcs);
        let mut transcript = ProverTranscript::new(OuterChallenger::default());
        let mut channel = compiler
            .create_channel_without_zk(OuterMerkle::new(&mut transcript, true), GlobalAllocator);
        // The frozen BaseFold channel sends exactly one digest on the last
        // send_oracle in the round. No verifier-supplied challenges are needed.
        commit_indices(&mut channel, indices);
        let cached = budget.retain(channel.into_public_first_round());
        let root = transcript
            .finalize()
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected one public index commitment"))?;
        Ok(Self {
            layout,
            pcs,
            root,
            cached,
        })
    }

    fn commit_or_replay<NTT: binius_math::ntt::AdditiveNTT<Field = F> + Sync>(
        &self,
        channel: &mut BaseFoldProverChannel<'_, F, Packed, NTT, OuterMerkle<'_>, GlobalAllocator>,
        indices: &[Vec<usize>],
    ) -> Vec<BaseFoldOracle> {
        match &self.cached {
            Some(round) => channel.replay_public_first_round(round, |merkle, handle| {
                merkle.replay_index_root(&self.root, handle);
            }),
            None => commit_indices(channel, indices),
        }
    }

    fn prove_block(
        &self,
        indices: &[Vec<usize>],
        words: &[Word; 8],
        claim: &Claim,
        block: usize,
        count: usize,
    ) -> Result<(F, Vec<u8>)> {
        let layout = self.layout;
        let point = layout.query(claim)?;
        let compiler = additive_fri::prover(&self.pcs);
        let mut transcript = ProverTranscript::new(OuterChallenger::default());
        let mut channel = compiler
            .create_channel_without_zk(OuterMerkle::new(&mut transcript, true), GlobalAllocator);
        channel.observe_words(&layout.binding(words));
        channel.observe_many(&claim.inputs);
        channel.observe_one(claim.claimed);
        channel.observe_words(&[Word(block as u64), Word(count as u64)]);
        let profile = std::env::var_os("PARCOMM_VERIFY_PROFILE").is_some();
        let start = std::time::Instant::now();
        let frozen = self.commit_or_replay(&mut channel, indices);
        let commit = start.elapsed();

        let tables = point
            .chunks_exact(layout.width)
            .map(eq_ind_partial_eval::<Packed>)
            .collect::<Vec<_>>();
        // Low bits index the term, high bits index the digit. Prodcheck
        // multiplies high halves first. Only the sum of products is public.
        let factors = gather_factors(indices, &tables);
        let gather = start.elapsed();
        let (partial, term_point, values) = layout.prove_products(factors, &mut channel)?;
        let products = start.elapsed();
        let query = prove_lookups(&mut channel, frozen, indices, tables, &term_point, values)?;
        let lookups = start.elapsed();
        channel.finish_public_columns(&query.columns, &query.point);
        if profile {
            eprintln!(
                "shift_block={block} log_len={} digits={} commit_s={:.6} gather_s={:.6} product_s={:.6} lookup_s={:.6} finish_s={:.6}",
                layout.log_len,
                layout.digits,
                commit.as_secs_f64(),
                (gather - commit).as_secs_f64(),
                (products - gather).as_secs_f64(),
                (lookups - products).as_secs_f64(),
                (start.elapsed() - lookups).as_secs_f64(),
            );
        }
        let proof = transcript.finalize();
        ensure!(
            proof.starts_with(&self.root),
            "prover's wiring differs from setup"
        );
        Ok((partial, proof))
    }

    fn verify_block(
        &self,
        words: &[Word; 8],
        claim: &Claim,
        block: usize,
        count: usize,
        partial: F,
        proof: Vec<u8>,
    ) -> Result<()> {
        let layout = self.layout;
        let point = layout.query(claim)?;
        ensure!(
            proof.starts_with(&self.root),
            "wrong public wiring commitment"
        );
        let mut transcript = VerifierTranscript::new(OuterChallenger::default(), proof);
        let mut channel = self
            .pcs
            .create_channel_from_transcript::<OuterHashSuite, OuterChallenger, _>(&mut transcript);
        channel.observe_words(&layout.binding(words));
        channel.observe_many(&claim.inputs);
        channel.observe_one(claim.claimed);
        channel.observe_words(&[Word(block as u64), Word(count as u64)]);
        let frozen = (0..layout.digits)
            .map(|_| channel.recv_oracle(layout.len(), false))
            .collect::<Result<Vec<_>, _>>()?;
        channel.observe_one(partial);
        let (term_point, values) = layout.verify_products(partial, &mut channel)?;
        let tables = point
            .chunks_exact(layout.width)
            .zip(&values)
            .map(|(coords, &eval_claim)| {
                let coords = coords.to_vec();
                TransparentTableLookup {
                    lookup: TableLookup {
                        n_vars: layout.width,
                        lookers: vec![LookerClaim {
                            eval_point: &term_point,
                            eval_claim,
                        }],
                    },
                    table_eval: Box::new(move |z: &[F]| eq_ind(&coords, z)),
                }
            });
        self.verify_lookups(&mut channel, frozen, tables)?;
        channel.finish()?;
        transcript.finalize()?;
        Ok(())
    }

    fn verify_lookups<'a, C: IOPVerifierChannel<F, Elem = F>>(
        &self,
        channel: &mut C,
        frozen: Vec<C::Oracle>,
        tables: impl IntoIterator<Item = TransparentTableLookup<'a, F>>,
    ) -> Result<()> {
        let layout = self.layout;
        let output = logup_star::verify_transparent(tables, channel)?;
        ensure!(
            output.index_eval_point.len() == layout.log_len
                && output.index_eval_claims.len() == frozen.len(),
            "unexpected wiring index reduction"
        );
        for (oracle, evals) in frozen.into_iter().zip(output.index_eval_claims) {
            let [eval] = evals.as_slice() else {
                anyhow::bail!("expected one index claim")
            };
            let coords = output.index_eval_point.clone();
            channel.verify_oracle_relation(
                oracle,
                Box::new(move |z: &[F]| eq_ind(&coords, z)),
                *eval,
            )?;
        }
        Ok(())
    }
}

impl Layout {
    // Fuse the top product with the sum over terms. Two digits then reduce
    // directly to the two lookup claims, with no product tree left to prove.
    fn prove_products(
        self,
        mut factors: FieldBuffer<Packed>,
        channel: &mut impl IPProverChannel<F>,
    ) -> Result<(F, Vec<F>, LookupClaim)> {
        if self.digits == 1 {
            // A linear round needs only the constant coefficient. The
            // verifier recovers the slope from the current sum.
            let partial = factors.iter_scalars().sum();
            channel.observe_one(partial);
            let mut point = Vec::with_capacity(self.log_len);
            for _ in 0..self.log_len {
                channel.send_many(&[factors.split_half().0.iter_scalars().sum()]);
                let x = channel.sample();
                fold_highest_var_inplace(&mut factors, x);
                point.push(x);
            }
            point.reverse();
            return Ok((partial, point, vec![factors.get(0)].into()));
        }

        let layers = self.digits.ilog2() as usize - 1;
        let (tree, products) = ProdcheckProver::new(layers, &GlobalAllocator, factors);
        let (left, right) = products.split_half();
        let partial = inner_product_par(&left, &right);
        channel.observe_one(partial);
        let mut store = MleStore::new(self.log_len, &GlobalAllocator);
        let pair = BivariateProductEvaluator::new(store.push_split_half(products));
        let sum = prove_single(SharedSumcheckProver::new(store, [(partial, pair)]), channel);
        let mut point = sum.challenges;
        point.reverse();
        let pair = sum.multilinear_evals;
        channel.send_many(&pair);
        if layers == 0 {
            return Ok((partial, point, pair.into()));
        }

        // Fold the two evaluations only after both have been sent.
        let x = channel.sample();
        point.push(x);
        let claim = MultilinearEvalClaim {
            point,
            eval: extrapolate_line(pair[0], pair[1], x),
        };
        let leaf = tree.prove(claim, channel);
        let mut term_point = leaf.point;
        let point = term_point.split_off(self.log_len);
        let folded = MultilinearEvalClaim {
            point,
            eval: leaf.eval,
        };
        Ok((partial, term_point, LookupClaim::Folded(folded)))
    }

    fn verify_products(
        self,
        partial: F,
        channel: &mut impl IPVerifierChannel<F, Elem = F>,
    ) -> Result<(Vec<F>, Vec<F>)> {
        let sum = sumcheck::verify(self.log_len, self.digits.min(2), partial, channel)?;
        let mut point = sum.challenges;
        point.reverse();
        if self.digits == 1 {
            return Ok((point, vec![sum.eval]));
        }

        let [left, right] = channel.recv_array()?;
        ensure!(left * right == sum.eval, "incorrect top wiring product");
        if self.digits == 2 {
            return Ok((point, vec![left, right]));
        }

        let x = channel.sample();
        point.push(x);
        let claim = MultilinearEvalClaim {
            point,
            eval: extrapolate_line(left, right, x),
        };
        let leaf = prodcheck::verify(self.digits.ilog2() as usize - 1, claim, channel)?;
        let (term_point, digit_point) = leaf.point.split_at(self.log_len);
        let values = channel.recv_many(self.digits)?;
        ensure!(
            combine(digit_point, &values) == leaf.eval,
            "incorrect wiring product"
        );
        Ok((term_point.to_vec(), values))
    }
}

// Linear and two-factor sumchecks already supply the individual evaluations.
// A deeper product tree supplies their evaluation at a common digit point.
enum LookupClaim {
    Individual(Vec<F>),
    Folded(MultilinearEvalClaim<F>),
}

impl From<Vec<F>> for LookupClaim {
    fn from(values: Vec<F>) -> Self {
        Self::Individual(values)
    }
}

// All public index columns are opened at the same LogUp leaf point.
struct IndexQuery<O> {
    columns: Vec<(O, F)>,
    point: Vec<F>,
}

fn prove_lookups<C: IOPProverChannel<Packed, GlobalAllocator>>(
    channel: &mut C,
    frozen: Vec<C::Oracle>,
    indices: &[Vec<usize>],
    tables: Vec<FieldBuffer<Packed>>,
    term_point: &[F],
    claim: LookupClaim,
) -> Result<IndexQuery<C::Oracle>> {
    use binius_ip_prover::logup_star::{prove_reduction_transparent_owned, witness::pushforward};

    // Every table has one looker at the same point, with weight gamma^0.
    // Y_t[j] = sum_{i: I_t[i] = j} eq_r[i] is thus independent of gamma.
    // Reuse it for both the product-tree leaves and the LogUp* commitments.
    let weights = eq_ind_partial_eval::<Packed>(term_point);
    let pushforwards = indices
        .par_iter()
        .zip_eq(tables.par_iter())
        .map(|(index, table)| {
            assert_eq!(index.len(), weights.len());
            pushforward::<F, Packed>(&weights, index, table.log_len())
        })
        .collect::<Vec<_>>();
    let values = match claim {
        LookupClaim::Individual(values) => values,
        LookupClaim::Folded(leaf) => {
            let values = tables
                .iter()
                .zip(&pushforwards)
                .map(|(table, y)| inner_product_par(table, y))
                .collect::<Vec<_>>();
            ensure!(
                combine(&leaf.point, &values) == leaf.eval,
                "incorrect wiring product"
            );
            channel.send_many(&values);
            values
        }
    };
    assert_eq!(values.len(), tables.len());
    assert_eq!(frozen.len(), tables.len());
    let lookers = indices
        .iter()
        .zip(&tables)
        .zip(values)
        .map(|((index, table), eval_claim)| ProverLookup {
            table: table.as_view(),
            lookers: vec![Looker {
                index,
                eval_point: term_point,
                eval_claim,
            }],
        })
        .collect::<Vec<_>>();

    // Match prove_transparent exactly: bind the leaf values before sampling
    // gamma, then commit every Y before drawing any denominator challenge.
    let gamma = channel.sample();
    let oracles = pushforwards
        .iter()
        .map(|y| channel.send_oracle(y.as_view()))
        .collect::<Vec<_>>();
    // Each GKR circuit folds its numerator in place and needs its own copy.
    let mut numerators = (1..tables.len())
        .into_par_iter()
        .map(|_| vec![weights.clone()])
        .collect::<Vec<_>>();
    numerators.push(vec![weights]);
    let output = prove_reduction_transparent_owned(
        &GlobalAllocator,
        gamma,
        &lookers,
        numerators,
        pushforwards,
        channel,
    );

    // Queue the two pushforward openings in verifier order. The channel
    // takes ownership of the tables, so no copy of either Spartan table is needed.
    for ((oracle, table), open) in oracles.into_iter().zip(tables).zip(&output.tables) {
        let leaf_eq = eq_ind_partial_eval::<Packed>(&open.pushforward_eval_point);
        channel.prove_oracle_relation(oracle.clone(), leaf_eq, open.pushforward_eval_claim);
        channel.prove_oracle_relation(oracle, table, open.product_claim);
    }
    let columns = frozen
        .into_iter()
        .zip(output.tables)
        .map(|(oracle, table)| (oracle, table.index_eval_claims[0]))
        .collect();
    Ok(IndexQuery {
        columns,
        point: output.index_eval_point,
    })
}

fn combine(point: &[F], values: &[F]) -> F {
    eq_ind_partial_eval_scalars(point)
        .into_iter()
        .zip(values)
        .map(|(w, &v)| w * v)
        .sum()
}

pub(crate) fn join(mut joint: Vec<u8>, sparse: Vec<u8>) -> Result<Vec<u8>> {
    let boundary = u64::try_from(joint.len())?.to_le_bytes();
    joint.extend(sparse);
    joint.extend(boundary);
    Ok(joint)
}

pub(crate) fn split(mut frame: Vec<u8>) -> Result<(Vec<u8>, Vec<u8>)> {
    let (payload, size) = frame
        .split_last_chunk::<8>()
        .context("missing wiring boundary")?;
    let boundary = usize::try_from(u64::from_le_bytes(*size))?;
    ensure!(
        boundary > 0 && boundary < payload.len(),
        "bad wiring boundary"
    );
    frame.truncate(payload.len());
    let sparse = frame.split_off(boundary);
    Ok((frame, sparse))
}

#[cfg(test)]
#[test]
#[should_panic(expected = "!layout.is_zk")]
fn public_index_cache_refuses_masked_rounds() {
    let pcs =
        additive_fri::compile(OracleSchedule::from_rounds([[OracleSpec::new_zk(4096)]])).unwrap();
    let prover = additive_fri::prover(&pcs);
    let mut transcript = ProverTranscript::new(OuterChallenger::default());
    let mut channel = prover.create_channel(
        OuterMerkle::new(&mut transcript, true),
        rand::rng(),
        GlobalAllocator,
    );
    channel.send_oracle(FieldBuffer::<Packed>::zeros(12).as_view());
    let _ = channel.into_public_first_round();
}

#[cfg(test)]
#[test]
fn public_index_cache_accounts_for_complete_rounds() -> Result<()> {
    let layout = Layout {
        bits: 12,
        log_len: 9,
        digits: 2,
        width: 8,
    };
    let indices = vec![vec![7; 512], vec![3; 512]];
    let mut max = IndexBudget {
        remaining: usize::MAX,
        ..IndexBudget::default()
    };
    let key = IndexKey::for_indices(layout, &indices, &mut max)?;
    assert!(key.cached.is_some());
    let bytes = max.bytes;
    let mut budget = IndexBudget {
        remaining: bytes,
        ..IndexBudget::default()
    };
    let retained = IndexKey::for_indices(layout, &indices, &mut budget)?;
    let fallback = IndexKey::for_indices(layout, &indices, &mut budget)?;
    assert!(retained.cached.is_some() && fallback.cached.is_none());
    assert_eq!(
        (budget.cached, budget.total, budget.bytes, budget.remaining),
        (1, 2, bytes, 0)
    );
    assert_eq!(retained.root, fallback.root);
    let mut short = IndexBudget {
        remaining: bytes - 1,
        ..IndexBudget::default()
    };
    assert!(
        IndexKey::for_indices(layout, &indices, &mut short)?
            .cached
            .is_none()
    );
    assert_eq!(short.remaining, bytes - 1);
    Ok(())
}

#[cfg(test)]
#[test]
fn single_looker_matches_generic_logup_transcript() -> Result<()> {
    // Duplicate indices, some unused slots, and a non-Boolean digit challenge.
    let indices = (0..4)
        .map(|d| {
            (0..512)
                .map(|i| (i * (d + 1) + 17) % 133)
                .collect::<Vec<usize>>()
        })
        .collect::<Vec<_>>();
    let point = (1..=9).map(|i| F::new(0x41 * i)).collect::<Vec<_>>();
    let tables = (0..4)
        .map(|d| {
            (0..256)
                .map(|i| F::new(5 * i + d))
                .collect::<FieldBuffer<Packed>>()
        })
        .collect::<Vec<_>>();
    let weights = eq_ind_partial_eval_scalars(&point);
    let values = indices
        .iter()
        .zip(&tables)
        .map(|(index, table)| {
            index
                .iter()
                .zip(&weights)
                .map(|(&i, &w)| w * table.get(i))
                .sum::<F>()
        })
        .collect::<Vec<_>>();
    let schedule =
        OracleSchedule::from_rounds([vec![OracleSpec::new(512); 4], vec![OracleSpec::new(256); 4]]);
    let pcs = BaseFoldVerifierCompiler::new(
        &BinaryMerkleTreeScheme::<F, OuterHashSuite>::new(),
        schedule,
        LOG_RATE,
        QUERIES,
    );
    let compiler = additive_fri::prover(&pcs);
    let mut reference = None;
    for shared in [false, true] {
        let mut tr = ProverTranscript::new(OuterChallenger::default());
        let mut channel =
            compiler.create_channel_without_zk(OuterMerkle::new(&mut tr, true), GlobalAllocator);
        let frozen = indices
            .iter()
            .map(|index| {
                let column = looker_denominator::<_, F, Packed>(&GlobalAllocator, F::ZERO, index);
                channel.send_oracle(column.as_view())
            })
            .collect::<Vec<_>>();
        if shared {
            let digit = vec![F::new(13), F::new(99)];
            let folded = MultilinearEvalClaim {
                eval: combine(&digit, &values),
                point: digit,
            };
            let query = prove_lookups(
                &mut channel,
                frozen,
                &indices,
                tables.clone(),
                &point,
                LookupClaim::Folded(folded),
            )?;
            channel.finish_public_columns(&query.columns, &query.point);
        } else {
            channel.send_many(&values);
            let lookers =
                indices
                    .iter()
                    .zip(&tables)
                    .zip(&values)
                    .map(|((index, table), &eval_claim)| ProverLookup {
                        table: table.as_view(),
                        lookers: vec![Looker {
                            index,
                            eval_point: &point,
                            eval_claim,
                        }],
                    });
            let out = binius_iop_prover::logup_star::prove_transparent::<F, Packed, _, _>(
                lookers,
                &mut channel,
                &GlobalAllocator,
            );
            let selector = eq_ind_partial_eval::<Packed>(&out.index_eval_point);
            for (oracle, evals) in frozen.into_iter().zip(out.index_eval_claims) {
                channel.prove_oracle_relation(oracle, selector.clone(), evals[0]);
            }
            channel.finish();
        }
        let bytes = tr.finalize();
        if shared {
            ensure!(Some(bytes) == reference, "lookup transcript changed");
        } else {
            reference = Some(bytes);
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn preprocessed_wiring_digit_counts_and_short_tail() -> Result<()> {
    let words = [Word(5); 8];
    // The 2049th term occupies a 256-row block with four digits, while
    // the first 2048 terms share a two-digit block.
    for (bits, count, digits) in [(7, 93, 1), (17, 2049, 2), (29, 333, 4), (54, 333, 8)] {
        let addresses = (0..count)
            .map(|i| (i as u128 * 0x1234_5678_9877) & ((1u128 << bits) - 1))
            .collect::<Vec<_>>();
        let inputs = (0..bits)
            .map(|i| F::new(0xdef + i as u128))
            .collect::<Vec<_>>();
        let claimed = addresses
            .iter()
            .map(|addr| {
                inputs.iter().enumerate().fold(F::ONE, |weight, (i, &x)| {
                    weight * if addr >> i & 1 == 0 { F::ONE - x } else { x }
                })
            })
            .sum();
        let claim = Claim { inputs, claimed };
        let mut budget = IndexBudget {
            remaining: 16 << 20,
            ..Default::default()
        };
        let mut key = SparseKey::setup(&addresses, bits, count, 11, &mut budget)?;
        assert_eq!(budget.cached, key.blocks.len());
        assert_eq!(budget.remaining + budget.bytes, 16 << 20);
        assert_eq!(key.blocks[0].layout.digits, digits);
        if count == 2049 {
            assert_eq!(key.blocks.len(), 2);
            assert_eq!(key.blocks[1].layout.len(), 256);
            assert_eq!(key.blocks[1].layout.digits, 4);
        }
        let proof = key.prove(&addresses, &words, &claim)?;
        key.verify(&words, &claim, proof.clone())?;
        let other_words = [Word(6); 8];
        let other = key.prove(&addresses, &other_words, &claim)?;
        key.release_cache();
        assert!(key.blocks.iter().all(|block| block.cached.is_none()));
        assert_eq!(key.prove(&addresses, &words, &claim)?, proof);
        assert_eq!(key.prove(&addresses, &other_words, &claim)?, other);
        // Alter a top factor (or the first linear coefficient with one digit).
        let mut bad = proof;
        let offset = if digits == 1 {
            0
        } else {
            32 * key.blocks[0].layout.log_len
        };
        bad[24 + 32 + offset] ^= 1;
        assert!(key.verify(&words, &claim, bad).is_err());
    }
    Ok(())
}
