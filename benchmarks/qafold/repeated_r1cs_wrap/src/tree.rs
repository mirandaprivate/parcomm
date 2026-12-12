use anyhow::{Context, Result, ensure};
use binius_core::{
    Word,
    constraint_system::{ConstraintSystem, InoutSegment, ValueVec},
};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::Wire;
use binius_hash::StdHashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{Prover, zk_config::ZKProver};
use binius_recursion::{Binius64BuilderChannel, Recorded, SymbolicWord, WitnessFillerChannel};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
    Verifier,
    config::StdChallenger,
    protocols::shift::LOG_SHIFT_COUNT,
    reduction::{LOG_OPERANDS, log_constraint_point},
    zk_config::ZKVerifier,
};

use crate::batch::{Batch, Digest32, Leaf, digest_words};

type PlainVerifier = Verifier<StdHashSuite>;
type PlainProver = Prover<OptimalPackedB128, StdHashSuite>;
type Tape = ProverTranscript<StdChallenger>;
const RATE: usize = 1;

fn check_wiring_size(cs: &ConstraintSystem) -> Result<()> {
    let address_bits = LOG_OPERANDS
        + 2 * LOG_SHIFT_COUNT
        + log_constraint_point(cs)
        + cs.log_segment_words(InoutSegment::Public);
    ensure!(
        address_bits < u64::BITS as usize,
        "recursive circuit needs {address_bits} wiring-address bits, maximum is 63"
    );
    Ok(())
}

pub fn statement(start: &Digest32, end: &Digest32) -> [Word; 16] {
    [digest_words(start), digest_words(end)]
        .concat()
        .try_into()
        .unwrap()
}

struct Pair {
    recorded: Recorded,
    output: Vec<Wire>,
}

impl Pair {
    fn compile(child: &PlainVerifier) -> Result<Self> {
        let compiler = child.iop_compiler();
        let mut remaining = Binius64BuilderChannel::new();
        let mut inputs = Vec::new();
        for _ in 0..2 {
            let mut channel = compiler.create_channel(remaining);
            let words = channel.observe_words(&[Word::ZERO; 16]);
            child
                .iop_verifier()
                .verify(&words, &mut channel)?
                .check_symbolic(&mut channel)?;
            remaining = channel.finish()?;
            inputs.push(words);
        }
        // All symbolic words originate from this one recorder. The equality is checked by
        // the parent proof even if the prover supplies unrelated child statements.
        let SymbolicWord::Wire { shared, .. } = &inputs[0][8] else {
            anyhow::bail!("expected recorded input wire")
        };
        let graph = shared.upgrade().context("expected live recorder")?;
        let builder = graph.builder();
        for (left, right) in inputs[0][8..].iter().zip(&inputs[1][..8]) {
            builder.assert_eq(
                "adjacent child states",
                left.to_wire(builder),
                right.to_wire(builder),
            );
        }
        drop(graph);
        let output = remaining.bind_public(
            inputs[0][..8]
                .iter()
                .chain(&inputs[1][8..])
                .cloned()
                .collect(),
        );
        drop(inputs);
        Ok(Self {
            recorded: remaining.build(),
            output,
        })
    }

    fn witness(
        &self,
        child: &PlainVerifier,
        inputs: [[Word; 16]; 2],
        proof: Vec<u8>,
    ) -> Result<ValueVec> {
        let mut witness = self.recorded.circuit.new_witness_filler();
        for (&wire, word) in self
            .output
            .iter()
            .zip(inputs[0][..8].iter().chain(&inputs[1][8..]).copied())
        {
            witness[wire] = word;
        }
        let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
        let mut remaining = WitnessFillerChannel::<_, _, StdHashSuite>::new(
            &mut transcript,
            &mut witness,
            self.recorded.inputs.clone(),
        );
        let compiler = child.iop_compiler();
        for words in inputs {
            let mut channel = compiler.create_channel(remaining);
            let input = channel.observe_words(&words);
            child
                .iop_verifier()
                .verify(&input, &mut channel)?
                .check_symbolic(&mut channel)?;
            remaining = channel.finish()?;
        }
        remaining.finish();
        transcript.finalize()?;
        self.recorded.circuit.populate_wire_witness(&mut witness)?;
        Ok(witness.into_value_vec())
    }
}

pub struct Tree {
    leaf: Leaf,
    /// The first verifier is for the leaf. Each following verifier is for the previous pair.
    children: Vec<PlainVerifier>,
    levels: Vec<Pair>,
}

impl Tree {
    pub fn prepare(depth: usize) -> Result<Self> {
        ensure!(
            depth > 0 && depth < usize::BITS as usize,
            "invalid tree depth"
        );
        let leaf = Leaf::new();
        let mut children = vec![PlainVerifier::setup(
            leaf.circuit.constraint_system().clone(),
            RATE,
        )?];
        let mut levels = Vec::new();
        for index in 0..depth {
            let pair = Pair::compile(&children[index])?;
            let cs = pair.recorded.circuit.constraint_system();
            check_wiring_size(cs)?;
            if index + 1 < depth {
                children.push(PlainVerifier::setup(cs.clone(), RATE)?);
            }
            levels.push(pair);
        }
        Ok(Self {
            leaf,
            levels,
            children,
        })
    }

    pub fn terminal_verifier(&self) -> Result<ZKVerifier<StdHashSuite>> {
        let root = self.levels.last().context("empty recursive tree")?;
        Ok(ZKVerifier::setup(
            root.recorded.circuit.constraint_system().clone(),
            RATE,
        )?)
    }

    pub fn proving_setup(&self) -> Result<Vec<PlainProver>> {
        self.children
            .iter()
            .cloned()
            .map(|child| Ok(PlainProver::setup(child)?))
            .collect()
    }

    fn emit(
        &self,
        provers: &[PlainProver],
        height: usize,
        batch_index: usize,
        seed: &Digest32,
        start: &Digest32,
        transcript: &mut Tape,
    ) -> Result<Digest32> {
        let (end, witness) = if height == 0 {
            let batch = Batch::fixture(seed, batch_index);
            let end = batch.end_state(start);
            (end, self.leaf.witness(&batch, start, &end)?)
        } else {
            self.pair_witness(provers, height, batch_index, seed, start)?
        };
        provers[height].prove(&witness, transcript)?;
        Ok(end)
    }

    fn pair_witness(
        &self,
        provers: &[PlainProver],
        height: usize,
        batch_index: usize,
        seed: &Digest32,
        start: &Digest32,
    ) -> Result<(Digest32, ValueVec)> {
        let mut tape = Tape::new(StdChallenger::default());
        let middle = self.emit(provers, height - 1, batch_index, seed, start, &mut tape)?;
        let end = self.emit(
            provers,
            height - 1,
            batch_index + (1 << (height - 1)),
            seed,
            &middle,
            &mut tape,
        )?;
        let witness = self.levels[height - 1].witness(
            &self.children[height - 1],
            [statement(start, &middle), statement(&middle, &end)],
            tape.finalize(),
        )?;
        Ok((end, witness))
    }

    pub fn prove(
        &self,
        provers: &[PlainProver],
        prover: &ZKProver<OptimalPackedB128, StdHashSuite>,
        seed: &Digest32,
        start: &Digest32,
    ) -> Result<(Digest32, Vec<u8>)> {
        let (end, witness) = self.pair_witness(provers, self.levels.len(), 0, seed, start)?;
        let mut transcript = Tape::new(StdChallenger::default());
        prover.prove(&witness, rand::rng(), &mut transcript)?;
        Ok((end, transcript.finalize()))
    }
}

#[cfg(test)]
mod tests {
    use binius_frontend::CircuitBuilder;

    use super::*;

    #[test]
    fn two_valid_children_with_different_boundary_states_are_rejected() -> Result<()> {
        let builder = CircuitBuilder::new();
        let words: [Wire; 16] = std::array::from_fn(|_| builder.add_inout());
        for (&start, &end) in words[..8].iter().zip(&words[8..]) {
            builder.assert_eq("identity transition", start, end);
        }
        let private = builder.add_witness();
        builder.assert_eq(
            "fixed private word",
            builder.band(private, words[0]),
            words[8],
        );
        let circuit = builder.build();
        let verifier = PlainVerifier::setup(circuit.constraint_system().clone(), RATE)?;
        let prover = PlainProver::setup(verifier.clone())?;
        let pair = Pair::compile(&verifier)?;
        let statement_a = statement(&[3; 32], &[3; 32]);
        let statement_b = statement(&[7; 32], &[7; 32]);
        let two_proofs = |statements: [[Word; 16]; 2]| -> Result<Vec<u8>> {
            let mut tape = Tape::new(StdChallenger::default());
            for input in statements {
                let mut witness = circuit.new_witness_filler();
                witness[private] = Word::from_u64(u64::MAX);
                for (wire, value) in words.into_iter().zip(input) {
                    witness[wire] = value;
                }
                circuit.populate_wire_witness(&mut witness)?;
                prover.prove(&witness.into_value_vec(), &mut tape)?;
            }
            Ok(tape.finalize())
        };
        let valid = [statement_a, statement_a];
        pair.witness(&verifier, valid, two_proofs(valid)?)?;
        let disconnected = [statement_a, statement_b];
        assert!(
            pair.witness(&verifier, disconnected, two_proofs(disconnected)?)
                .is_err()
        );
        Ok(())
    }
}
