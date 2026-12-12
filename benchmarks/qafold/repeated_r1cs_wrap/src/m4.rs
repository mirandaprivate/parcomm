//! Fixed relations batched with M4 and verified inside a binary-field ZK proof.
use std::{fs, fs::OpenOptions, io::Write, path::Path, time::Instant};

use anyhow::{Result as BenchResult, anyhow, ensure};
use binius_alloc::GlobalAllocator;
use binius_core::{
    Word,
    constraint_system::{
        ConstraintSystem, InoutSegment, ValueIndex, ValueSegment, ValueVec, ZeroConstraint,
    },
};
use binius_field::{Field, Ghash128b, arch::OptimalPackedB128};
use binius_frontend::{Circuit, CircuitBuilder, Wire};
use binius_hash::StdHashSuite;
use binius_m4_prover::Prover as M4Prover;
use binius_m4_verifier::Verifier as M4Verifier;
use binius_prover::zk_config::ZKProver;
use binius_recursion::{
    Binius64BuilderChannel, Recorded, WitnessFillerChannel,
    merkle::{DIGEST_WORDS, digest_words},
};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
    config::StdChallenger,
    protocols::shift::LOG_SHIFT_COUNT,
    reduction::{LOG_OPERANDS, log_constraint_point},
    zk_config::ZKVerifier,
};
use blake2::{Blake2s256, Digest};

use crate::blake2s_word::digest_block;

type ChildVerifier = M4Verifier<StdHashSuite>;
type TerminalVerifier = ZKVerifier<StdHashSuite>;

const INVERSE_RATE_LOG: usize = 1;

#[derive(Clone, Copy)]
enum RelationKind {
    Arithmetic,
    Blake2s,
}

impl RelationKind {
    fn name(self) -> &'static str {
        match self {
            Self::Arithmetic => "binary-r1cs",
            Self::Blake2s => "blake2s-256-64-byte",
        }
    }

    fn append_random_row(self, rows: &mut Vec<Word>) {
        match self {
            Self::Arithmetic => {
                let x = Ghash128b::new(rand::random());
                let y = Ghash128b::new(rand::random());
                let p = x * y;
                let q = (p + x) * (y + Ghash128b::ONE);
                rows.extend([x, y, p, q].into_iter().flat_map(field_words));
            }
            Self::Blake2s => {
                let message: [u8; 64] = rand::random();
                let digest = Blake2s256::digest(message);
                rows.extend(
                    message
                        .chunks_exact(4)
                        .chain(digest.chunks_exact(4))
                        .map(|bytes| {
                            Word::from_u64(u64::from(u32::from_le_bytes(bytes.try_into().unwrap())))
                        }),
                );
            }
        }
    }
}

struct Relation {
    circuit: Circuit,
    row_wires: Vec<Wire>,
}

impl Relation {
    fn new(kind: RelationKind) -> Self {
        match kind {
            RelationKind::Arithmetic => Self::arithmetic(),
            RelationKind::Blake2s => Self::blake2s(),
        }
    }

    fn arithmetic() -> Self {
        // R1CS over GF(2^128), columns [1, x, y, p, q].
        // The two rank-one rows are x * y = p and (p + x) * (y + 1) = q.
        let builder = CircuitBuilder::new();
        let [x, y] = std::array::from_fn(|_| std::array::from_fn(|_| builder.add_witness()));
        let [p, q] = std::array::from_fn(|_| std::array::from_fn(|_| builder.add_inout()));
        let (lo, hi) = builder.bmul(x[0], x[1], y[0], y[1]);
        builder.assert_eq_v("x * y = p", [lo, hi], p);
        let one = field_words(Ghash128b::ONE);
        let y_plus_one = [
            builder.bxor(y[0], builder.add_constant(one[0])),
            builder.bxor(y[1], builder.add_constant(one[1])),
        ];
        let (lo, hi) = builder.bmul(
            builder.bxor(p[0], x[0]),
            builder.bxor(p[1], x[1]),
            y_plus_one[0],
            y_plus_one[1],
        );
        builder.assert_eq_v("(p + x) * (y + 1) = q", [lo, hi], q);
        Self {
            circuit: builder.build(),
            row_wires: [x, y, p, q].into_iter().flatten().collect(),
        }
    }

    fn blake2s() -> Self {
        let builder = CircuitBuilder::new();
        let input = std::array::from_fn(|_| builder.add_witness());
        let expected = std::array::from_fn(|_| builder.add_inout());
        let digest = digest_block(&builder, &input);
        builder.assert_eq_v("BLAKE2s-256 digest", digest, expected);
        Self {
            circuit: builder.build(),
            row_wires: input.into_iter().chain(expected).collect(),
        }
    }

    fn verifier(&self, log_instances: usize, log_inv_rate: usize) -> ChildVerifier {
        ChildVerifier::setup(
            self.circuit.constraint_system(),
            log_instances,
            log_inv_rate,
        )
    }
}

fn field_words(value: Ghash128b) -> [Word; 2] {
    let bits = u128::from(value);
    [
        Word::from_u64(bits as u64),
        Word::from_u64((bits >> 64) as u64),
    ]
}

struct Recursion {
    recorded: Recorded,
    terminal_constraints: ConstraintSystem,
}

impl Recursion {
    fn build(verifier: &ChildVerifier) -> BenchResult<Self> {
        ensure!(
            verifier.iop_verifier().oracle_schedule().specs().len() == 1,
            "expected a single M4 trace oracle"
        );
        let mut channel = verifier
            .iop_compiler()
            .create_channel(Binius64BuilderChannel::new());
        let claim = verifier.iop_verifier().verify_chip(&mut channel)?;
        claim.check_symbolic(&mut channel)?;
        let recorded = channel.finish()?.build();

        // At this pinned revision verify_chip receives the trace oracle as its
        // first action. BaseFold reads its Merkle digest on the same channel
        // later used to verify the opening. Bind those exact four witnesses.
        let trace_root = recorded
            .inputs
            .get(..DIGEST_WORDS)
            .ok_or_else(|| anyhow!("M4 replay did not record a trace root"))?;
        let mut constraints = recorded.circuit.constraint_system().clone();
        if constraints.n_inout != 0 || trace_root.iter().any(|word| word.kind != "merkle_root") {
            anyhow::bail!("unsupported M4 replay statement or commitment order");
        }
        constraints.n_inout = DIGEST_WORDS;
        for (index, input) in trace_root.iter().enumerate() {
            let root_word = recorded.circuit.witness_index(input.wire);
            if root_word.segment() != ValueSegment::Private {
                anyhow::bail!("the M4 trace root does not occupy a committed witness word");
            }
            constraints.zero_constraints.push(ZeroConstraint::plain([
                ValueIndex::inout(index as u32),
                root_word,
            ]));
        }
        constraints.validate()?;
        let address_bits = LOG_OPERANDS
            + 2 * LOG_SHIFT_COUNT
            + log_constraint_point(&constraints)
            + constraints.log_segment_words(InoutSegment::Public);
        ensure!(
            address_bits < u64::BITS as usize,
            "recursive verifier wiring needs {address_bits} bits, Binius64 supports at most 63"
        );
        Ok(Self {
            recorded,
            terminal_constraints: constraints,
        })
    }

    fn witness(
        &self,
        verifier: &ChildVerifier,
        child_proof: Vec<u8>,
        expected_root: [u8; 32],
    ) -> BenchResult<ValueVec> {
        let mut witness = self.recorded.circuit.new_witness_filler();
        let mut transcript = VerifierTranscript::new(StdChallenger::default(), child_proof);
        let filler = WitnessFillerChannel::<_, StdChallenger, StdHashSuite>::new(
            &mut transcript,
            &mut witness,
            self.recorded.inputs.clone(),
        );
        let mut channel = verifier.iop_compiler().create_channel(filler);
        let claim = verifier.iop_verifier().verify_chip(&mut channel)?;
        claim.check_symbolic(&mut channel)?;
        channel.finish()?.finish();
        transcript.finalize()?;
        self.recorded.circuit.populate_wire_witness(&mut witness)?;
        let witness = witness.into_value_vec();
        let mut public = witness.public().to_vec();
        public.extend(root_words(expected_root));
        let witness = ValueVec::new_from_data(
            self.terminal_constraints.n_const(),
            &public,
            witness.non_public(),
        );
        self.terminal_constraints.verify(&witness)?;
        Ok(witness)
    }

    fn verifier(&self) -> BenchResult<TerminalVerifier> {
        Ok(TerminalVerifier::setup(
            self.terminal_constraints.clone(),
            INVERSE_RATE_LOG,
        )?)
    }
}

fn root_words(root: [u8; 32]) -> [Word; DIGEST_WORDS] {
    digest_words(&root).map(Word::from_u64)
}

fn verify_terminal(
    verifier: &TerminalVerifier,
    expected_root: [u8; 32],
    proof: Vec<u8>,
) -> BenchResult<()> {
    let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
    verifier.verify(&root_words(expected_root), &mut transcript)?;
    transcript.finalize()?;
    Ok(())
}

fn instance_count(log_instances: usize) -> BenchResult<usize> {
    let exponent = u32::try_from(log_instances)?;
    1usize
        .checked_shl(exponent)
        .ok_or_else(|| anyhow!("M4 batch size does not fit usize"))
}

pub(crate) fn prove(log_instances: usize, proof_path: &Path) -> BenchResult<()> {
    prove_relation(
        RelationKind::Arithmetic,
        log_instances,
        proof_path,
        INVERSE_RATE_LOG,
    )
}

pub(crate) fn prove_hash(log_instances: usize, proof_path: &Path) -> BenchResult<()> {
    prove_hash_with_rate(log_instances, proof_path, INVERSE_RATE_LOG)
}

pub(crate) fn prove_hash_with_rate(
    log_instances: usize,
    proof_path: &Path,
    log_inv_rate: usize,
) -> BenchResult<()> {
    prove_relation(
        RelationKind::Blake2s,
        log_instances,
        proof_path,
        log_inv_rate,
    )
}

fn prove_relation(
    kind: RelationKind,
    log_instances: usize,
    proof_path: &Path,
    log_inv_rate: usize,
) -> BenchResult<()> {
    let n_instances = instance_count(log_instances)?;
    ensure!(log_inv_rate > 0, "M4 inverse rate must be at least two");
    println!("m4_relation={}", kind.name());
    println!("m4_log_inv_rate={log_inv_rate}");
    let start = Instant::now();
    let relation = Relation::new(kind);
    let child_verifier = relation.verifier(log_instances, log_inv_rate);
    let child_prover = M4Prover::<OptimalPackedB128, StdHashSuite>::setup(&child_verifier);
    println!("m4_setup_s={:.9}", start.elapsed().as_secs_f64());

    let start = Instant::now();
    let row_width = relation.row_wires.len();
    let row_words = n_instances
        .checked_mul(row_width)
        .ok_or_else(|| anyhow!("M4 input table does not fit usize"))?;
    let mut rows = Vec::with_capacity(row_words);
    for _ in 0..n_instances {
        kind.append_random_row(&mut rows);
    }
    let table = relation.circuit.populate_batch_parallel(
        &GlobalAllocator,
        log_instances,
        |row, filler| {
            let start = row * row_width;
            for (&wire, &value) in relation
                .row_wires
                .iter()
                .zip(&rows[start..start + row_width])
            {
                filler[wire] = value;
            }
        },
    )?;
    println!("instances={}", table.n_instances());
    println!("m4_witness_s={:.9}", start.elapsed().as_secs_f64());

    let start = Instant::now();
    let mut transcript = ProverTranscript::new(StdChallenger::default());
    child_prover.prove_chip(&table, &mut transcript);
    let child_proof = transcript.finalize();
    println!("m4_prover_s={:.9}", start.elapsed().as_secs_f64());
    println!("m4_proof_bytes={}", child_proof.len());
    drop(child_prover);
    drop(table);
    drop(rows);

    // The first message in this pinned transcript is the trace digest,
    // serialized as exactly 32 bytes by the SHA-256 Merkle channel.
    let expected_root = child_proof
        .first_chunk::<32>()
        .copied()
        .ok_or_else(|| anyhow!("missing M4 trace Merkle commitment"))?;
    let mut transcript = VerifierTranscript::new(StdChallenger::default(), child_proof.clone());
    child_verifier.verify_chip(&mut transcript)?;
    transcript.finalize()?;

    let start = Instant::now();
    let recursion = Recursion::build(&child_verifier)?;
    println!("recursive_compile_s={:.9}", start.elapsed().as_secs_f64());
    let start = Instant::now();
    let witness = recursion.witness(&child_verifier, child_proof, expected_root)?;
    println!("private_replay_s={:.9}", start.elapsed().as_secs_f64());

    let start = Instant::now();
    let verifier = recursion.verifier()?;
    drop(recursion);
    let prover = ZKProver::<OptimalPackedB128, StdHashSuite>::setup(&verifier)?;
    println!("terminal_setup_s={:.9}", start.elapsed().as_secs_f64());
    let start = Instant::now();
    let mut transcript = ProverTranscript::new(StdChallenger::default());
    prover.prove(&witness, rand::rng(), &mut transcript)?;
    let proof = transcript.finalize();
    println!("terminal_prover_s={:.9}", start.elapsed().as_secs_f64());
    println!("terminal_proof_bytes={}", proof.len());
    verify_terminal(&verifier, expected_root, proof.clone())?;
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(proof_path)?
        .write_all(&proof)?;
    println!("public_trace_root={}", hex::encode(expected_root));
    Ok(())
}

pub(crate) fn verify(
    log_instances: usize,
    proof_path: &Path,
    expected_root_hex: &str,
) -> BenchResult<()> {
    verify_relation(
        RelationKind::Arithmetic,
        log_instances,
        proof_path,
        expected_root_hex,
        INVERSE_RATE_LOG,
    )
}

pub(crate) fn verify_hash(
    log_instances: usize,
    proof_path: &Path,
    expected_root_hex: &str,
) -> BenchResult<()> {
    verify_hash_with_rate(
        log_instances,
        proof_path,
        expected_root_hex,
        INVERSE_RATE_LOG,
    )
}

pub(crate) fn verify_hash_with_rate(
    log_instances: usize,
    proof_path: &Path,
    expected_root_hex: &str,
    log_inv_rate: usize,
) -> BenchResult<()> {
    verify_relation(
        RelationKind::Blake2s,
        log_instances,
        proof_path,
        expected_root_hex,
        log_inv_rate,
    )
}

fn verify_relation(
    kind: RelationKind,
    log_instances: usize,
    proof_path: &Path,
    expected_root_hex: &str,
    log_inv_rate: usize,
) -> BenchResult<()> {
    instance_count(log_instances)?;
    ensure!(log_inv_rate > 0, "M4 inverse rate must be at least two");
    let root: [u8; 32] = hex::decode(expected_root_hex)?
        .try_into()
        .map_err(|_| anyhow!("expected trace root must be exactly 32 bytes"))?;
    let start = Instant::now();
    let child_verifier = Relation::new(kind).verifier(log_instances, log_inv_rate);
    let verifier = Recursion::build(&child_verifier)?.verifier()?;
    println!(
        "independent_verifier_setup_s={:.9}",
        start.elapsed().as_secs_f64()
    );
    let start = Instant::now();
    verify_terminal(&verifier, root, fs::read(proof_path)?)?;
    println!(
        "independent_verifier_s={:.9}",
        start.elapsed().as_secs_f64()
    );
    println!("verified=true");
    Ok(())
}
