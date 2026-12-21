// Copyright 2026 The Binius Developers

//! ZK-wrapped verifier channel that delegates to a BaseFold ZK channel and an outer IOP verifier.
//!
//! [`ZKWrappedVerifierChannel`] wraps a [`BaseFoldVerifierChannel`] and an [`IOPVerifier`].
//! Inner-channel values flow through the wrapper as `CircuitElem`s backed by an
//! [`InstanceGenerator`], which reconstructs the outer constraint system's public-input vector
//! `[constants | inout | derived]` exactly as the prover's witness generator does — public-derived
//! intermediate values are recomputed natively rather than tracked by the wrapper. [`finish()`]
//! hands that public vector to the outer verifier and runs it against the inner channel.
//!
//! [`finish()`]: ZKWrappedVerifierChannel::finish

use std::{cell::RefCell, iter, rc::Rc, sync::Arc};

use binius_core::word::Word;
use binius_field::BinaryField;
use binius_iop::{
	basefold::channel::{BaseFoldOracle, BaseFoldVerifierChannel},
	channel::{IOPVerifierChannel, OracleSpec, TransparentEvalFn},
	merkle_channel::MerkleIPVerifierChannel,
};
use binius_ip::channel::{
	IPVerifierChannel, WordIPVerifierChannel, pack_words_concrete, select_word, subset_sum_word,
};
use binius_math::multilinear::eval_one_hot;
use binius_spartan_frontend::{
	circuit_builder::{InstanceGenerator, WireAllocator},
	constraint_system::{WireKind, WitnessLayout},
};

use crate::{Error, IOPVerifier, wrapper::circuit_elem::CircuitElem};

/// Public matrix evaluations left by the deferred variant of the joint opening.
/// The points are recovered locally from the transcript, never supplied by a peer.
#[must_use = "the three operand matrix evaluations still require authentication"]
pub struct MatrixClaim<F> {
	/// Verifier-reconstructed prefix. In compact mode the logical suffix is zero.
	pub public: Vec<F>,
	pub row: Vec<F>,
	pub lambda: F,
	pub precommit: Vec<F>,
	pub private: Vec<F>,
	/// Public contribution, precommit transparent and private transparent, in that order.
	pub values: [F; 3],
}

/// A verifier channel that wraps a [`BaseFoldVerifierChannel`] and an [`IOPVerifier`].
///
/// `Self::Elem = CircuitElem<F, InstanceGenerator>`. F values received or sampled from the inner
/// channel are written into the [`InstanceGenerator`]'s public segment as inout wires (in the same
/// order the symbolic
/// [`IronSpartanBuilderChannel`](super::builder_channel::IronSpartanBuilderChannel) allocates
/// them); arithmetic over public values produces derived public values, and mixing with a precommit
/// key (as `recv_one` arranges via `inout - key`) yields a value-less private result.
///
/// `transparent` closures supplied to [`IOPVerifierChannel::verify_oracle_relation`] must depend
/// only on public inputs (constants and sampled challenges), never on private ones — that method
/// panics otherwise.
pub struct ZKWrappedVerifierChannel<'a, F, Channel>
where
	F: BinaryField,
	Channel: MerkleIPVerifierChannel<F, Elem = F>,
{
	inner_channel: BaseFoldVerifierChannel<'a, F, Channel>,
	outer_verifier: &'a IOPVerifier<F>,
	precommit_oracle: BaseFoldOracle,
	/// Reconstructs the outer public-input vector as the channel replays the inner verifier;
	/// `build()` yields the `[constants | inout | derived]` segment for the outer verify.
	instance_gen: Rc<RefCell<InstanceGenerator<F>>>,
	/// Allocators for the InOut and Precommit segments. They live here, not on the
	/// [`InstanceGenerator`], because allocating wires in interaction order is the channel's job;
	/// the generator just writes a value to a given wire. Allocation order must match the symbolic
	/// [`IronSpartanBuilderChannel`](super::builder_channel::IronSpartanBuilderChannel) so the
	/// wire ids align with the outer layout.
	inout_alloc: WireAllocator,
	precommit_alloc: WireAllocator,
	/// Number of outer oracles still to be received on `inner_channel` after inner verification
	/// completes (i.e. the outer verifier's non-precommit oracles — private and mask).
	n_outer_suffix_oracles: usize,
}

impl<'a, F, Channel> ZKWrappedVerifierChannel<'a, F, Channel>
where
	F: BinaryField,
	Channel: MerkleIPVerifierChannel<F, Elem = F>,
{
	/// Creates a new ZK-wrapped verifier channel.
	///
	/// The outer verifier's oracle specs are expected to straddle the inner channel specs:
	/// the outer precommit spec is at position 0 (committed before any inner interaction), and
	/// the remaining outer specs (private, mask) form a suffix that will be received after the
	/// inner verification completes. `new` receives the outer precommit oracle from the inner
	/// channel and stores the handle for use in [`Self::finish`].
	///
	/// `outer_layout` is the witness layout of the outer constraint system (the same layout the
	/// prover used); it backs the [`InstanceGenerator`] that reconstructs the public-input vector.
	/// It is a shared `Arc`, not a borrow, so the generator is `'static`.
	/// Its `CircuitElem`s live in the transparent closures queued onto `inner_channel`.
	/// The `Arc` shares the layout the config owns rather than cloning it.
	///
	/// # Panics
	///
	/// Panics if the channel's oracle specs do not match the expected layout
	/// `[outer_precommit, inner..., outer_private, outer_mask]`.
	pub fn new(
		mut inner_channel: BaseFoldVerifierChannel<'a, F, Channel>,
		outer_verifier: &'a IOPVerifier<F>,
		outer_layout: Arc<WitnessLayout<F>>,
	) -> Result<Self, Error> {
		let outer_schedule = outer_verifier.oracle_schedule();
		let outer_oracle_specs = outer_schedule.specs();
		let channel_oracle_specs = inner_channel.remaining_oracle_specs();

		let n_outer = outer_oracle_specs.len();
		let n_total = channel_oracle_specs.len();
		assert!(
			n_outer >= 1 && n_outer <= n_total,
			"outer oracle specs ({n_outer}) exceed channel oracle specs ({n_total}) or are empty"
		);
		assert_eq!(
			channel_oracle_specs[0], outer_oracle_specs[0],
			"outer precommit oracle spec must be the first spec on the channel"
		);
		let suffix_len = n_outer - 1;
		assert_eq!(
			&channel_oracle_specs[n_total - suffix_len..],
			&outer_oracle_specs[1..],
			"outer private/mask oracle specs must be the final suffix of channel specs"
		);

		let precommit_oracle = inner_channel.recv_oracle(outer_oracle_specs[0].len, true)?;

		Ok(Self {
			inner_channel,
			outer_verifier,
			precommit_oracle,
			instance_gen: Rc::new(RefCell::new(InstanceGenerator::for_wrapper(outer_layout))),
			inout_alloc: WireAllocator::new(WireKind::InOut),
			precommit_alloc: WireAllocator::new(WireKind::Precommit),
			n_outer_suffix_oracles: suffix_len,
		})
	}

	/// Allocates the next inout wire, writing `value` into the public segment, and wraps it as an
	/// element. Allocation order must match the symbolic
	/// [`IronSpartanBuilderChannel`](super::builder_channel::IronSpartanBuilderChannel).
	fn alloc_inout_elem(&mut self, value: F) -> CircuitElem<F, InstanceGenerator<F>> {
		let wire = self.inout_alloc.alloc();
		let public_wire = self.instance_gen.borrow_mut().write_inout(wire, value);
		CircuitElem::wire(&self.instance_gen, public_wire)
	}

	/// The value of an element, when the verifier holds it.
	///
	/// A constant, an inout wire, or anything derived from those alone has a value here; an element
	/// that reads a precommit wire has none. This is what lets a check over public values run
	/// outside the wrapper circuit — the verifier evaluates it directly instead of constraining it.
	pub const fn public_value(&self, elem: &CircuitElem<F, InstanceGenerator<F>>) -> Option<F> {
		match elem {
			CircuitElem::Constant(val) => Some(*val),
			CircuitElem::Wire { wire, .. } => wire.value(),
		}
	}

	/// Allocates the next precommit wire (value-less to the verifier) as an element, with its index
	/// in the precommit segment.
	fn alloc_precommit_elem(&mut self) -> (CircuitElem<F, InstanceGenerator<F>>, usize) {
		let wire = self.precommit_alloc.alloc();
		let public_wire = self.instance_gen.borrow_mut().placeholder_precommit(wire);
		(CircuitElem::wire(&self.instance_gen, public_wire), wire.id() as usize)
	}

	/// Use the three claimed evaluations without consulting the constraint matrices.
	/// The caller must authenticate the returned claim against the setup commitment.
	pub fn finish_deferred(self, values: [F; 3]) -> Result<MatrixClaim<F>, Error> {
		let [public, precommit, private] = values;
		self.finish_claim(move |_, _, _| {
			(
				public,
				Box::new(move |_| precommit),
				Box::new(move |_| private),
			)
		})
	}

	/// Replay a joint proof on the prover to obtain the evaluations to prove.
	pub fn finish_for_prover(self) -> Result<MatrixClaim<F>, Error> {
		let wiring = Arc::clone(
			self.outer_verifier.constraint_system().wiring.as_ref().ok_or(Error::MissingWiring)?,
		);
		self.finish_claim(move |public, row, lambda| wiring.evaluations(row, public, lambda))
	}

	/// Capture each segment's query point as BaseFold consumes its transparent oracle.
	fn finish_claim(
		self,
		evaluations: impl FnOnce(&[F], &[F], F) -> (F, TransparentEvalFn<F>, TransparentEvalFn<F>),
	) -> Result<MatrixClaim<F>, Error> {
		let instance = self.instance_gen.borrow();
		let public = instance.public();
		let mut inner = self.inner_channel;
		let mut query = None;
		let slots = Rc::new(RefCell::new([None, None]));
		self.outer_verifier.verify_with_wiring(
			self.precommit_oracle,
			instance.logical_public_size(),
			&mut inner,
			|row, lambda| {
				let (public_eval, precommit, private) = evaluations(public, row, lambda);
				query = Some((row.to_vec(), lambda, public_eval));
				let capture =
					|index: usize, evaluate: TransparentEvalFn<F>| -> TransparentEvalFn<F> {
						let slots = Rc::clone(&slots);
						Box::new(move |point| {
							let value = evaluate(point);
							let mut slots = slots.borrow_mut();
							assert!(
								slots[index].is_none(),
								"expected one evaluation per segment"
							);
							slots[index] = Some((point.to_vec(), value));
							value
						})
					};
				(public_eval, capture(0, precommit), capture(1, private))
			},
		)?;
		// Opening the queued transparent oracles still needs the generator
		// (via Weak pointers). Release the borrow first. Only dead derived
		// wires are allocated during this step, as in finish() below.
		drop(instance);
		inner.finish()?;
		let public = match Rc::try_unwrap(self.instance_gen) {
			Ok(generator) => generator.into_inner().into_public(),
			Err(shared) => shared.borrow().public().to_vec(),
		};
		let (row, lambda, public_eval) = query.ok_or(Error::IncorrectMulCheckEvaluation)?;
		let [precommit, private] = slots.take();
		let (precommit, pre) = precommit.ok_or(Error::IncorrectMulCheckEvaluation)?;
		let (private, priv_eval) = private.ok_or(Error::IncorrectMulCheckEvaluation)?;
		Ok(MatrixClaim {
			public,
			row,
			lambda,
			precommit,
			private,
			values: [public_eval, pre, priv_eval],
		})
	}

	/// Consumes the channel and runs the outer verifier.
	///
	/// Reads the outer public-input vector `[constants | inout | derived]` from the
	/// [`InstanceGenerator`] and runs [`IOPVerifier::verify`] against the inner channel.
	pub fn finish(self) -> Result<(), Error> {
		// The instance generator produced every public value (inout + alive-derived) as the inner
		// verifier ran, so the public segment is already final here — read it by borrow. We must
		// NOT consume the generator: the oracle relations queued onto `inner_channel` carry
		// transparent closures that still hold (`Weak`) references to it, and opening them in
		// `inner_channel.finish()` evaluates those closures. They only allocate dead derived wires
		// (ids past the layout's count, so `layout.get` returns `None` and nothing is written), so
		// the public vector read here stays correct.
		let mut public = self.instance_gen.borrow().public().to_vec();
		// The ordinary non-deferred API expects the full dense segment.
		public.resize(self.instance_gen.borrow().logical_public_size(), F::ZERO);

		let mut inner_channel = self.inner_channel;
		self.outer_verifier
			.verify(self.precommit_oracle, &public, &mut inner_channel)?;
		// Both the inner and outer proofs queued their oracle relations onto `inner_channel`; run
		// the single combined opening over all committed oracles now. `instance_gen` stays alive in
		// `self` for the duration, so the transparent closures' `Weak` upgrades succeed.
		inner_channel.finish()?;
		Ok(())
	}
}

impl<'a, F, Channel> IPVerifierChannel<F> for ZKWrappedVerifierChannel<'a, F, Channel>
where
	F: BinaryField,
	Channel: MerkleIPVerifierChannel<F, Elem = F>,
{
	type Elem = CircuitElem<F, InstanceGenerator<F>>;

	fn recv_one(&mut self) -> Result<Self::Elem, binius_ip::channel::Error> {
		// Mirror `IronSpartanBuilderChannel::recv_one`'s shape: `inout - key`. The inout carries
		// the encrypted F received from the inner channel (written into the public segment); the
		// key is a precommit wire whose value the verifier does not know (`PublicWire(None)`).
		// The subtraction yields a private result, matching the symbolic phase's private result
		// wire.
		let val = self.inner_channel.recv_one()?;
		let inout = self.alloc_inout_elem(val);
		let (key, _) = self.alloc_precommit_elem();
		Ok(inout - key)
	}

	fn recv_public_claim(&mut self) -> Result<Self::Elem, binius_ip::channel::Error> {
		// Mirror `IronSpartanBuilderChannel::recv_public_claim`: the value arrives unencrypted, so
		// it enters as one inout wire carrying it, with no precommit key to subtract.
		let val = self.inner_channel.recv_one()?;
		Ok(self.alloc_inout_elem(val))
	}

	fn sample(&mut self) -> Self::Elem {
		let val = self.inner_channel.sample();
		self.alloc_inout_elem(val)
	}

	fn observe_one(&mut self, val: F) -> Self::Elem {
		let elem = self.inner_channel.observe_one(val);
		self.alloc_inout_elem(elem)
	}

	fn assert_zero(&mut self, val: Self::Elem) -> Result<(), binius_ip::channel::Error> {
		match val {
			// A compile-time constant is checked here; a non-zero one is an unsatisfiable
			// assertion.
			CircuitElem::Constant(c) => {
				if c == F::ZERO {
					Ok(())
				} else {
					Err(binius_ip::channel::Error::InvalidAssert)
				}
			}
			// No-op for wires: the corresponding constraint was recorded symbolically and is
			// checked by the outer verifier over the reconstructed public segment.
			CircuitElem::Wire { .. } => Ok(()),
		}
	}
}

impl<F, Channel> WordIPVerifierChannel<F> for ZKWrappedVerifierChannel<'_, F, Channel>
where
	F: BinaryField,
	Channel: MerkleIPVerifierChannel<F, Elem = F, Word = Word>,
{
	type Word = Word;

	fn observe_words(&mut self, words: &[Word]) -> Vec<Word> {
		// The inner channel holds the Fiat-Shamir state the inner prover mirrors, so the words go
		// there. The outer verifier recomputes what depends on them from the public segment.
		self.inner_channel.observe_words(words)
	}

	fn subset_sum(&mut self, elems: &[Self::Elem], word: &Word) -> Self::Elem {
		subset_sum_word(elems, *word)
	}

	fn select(&mut self, elems: &[Self::Elem], word: &Word) -> Self::Elem {
		select_word(elems, *word)
	}

	fn sample_bits(&mut self, bits: usize) -> Word {
		self.inner_channel.sample_bits(bits)
	}

	fn pack_words(&mut self, words: &[Word]) -> Vec<Self::Elem> {
		// The symbolic phase allocated an inout wire per packed element, since the statement is not
		// the circuit's to fix. Fill them here: the words are concrete, so the verifier packs them
		// itself and writes the result into the public segment.
		pack_words_concrete::<F, F>(words)
			.into_iter()
			.map(|value| self.alloc_inout_elem(value))
			.collect()
	}
}

impl<'a, F, Channel> IOPVerifierChannel<F> for ZKWrappedVerifierChannel<'a, F, Channel>
where
	F: BinaryField,
	Channel: MerkleIPVerifierChannel<F, Elem = F>,
{
	type Oracle = BaseFoldOracle;

	fn transparent_input(&self, value: Self::Elem) -> Self::Elem {
		// Only applies to captures of deferred transparent evaluations. The
		// symbolic builder does not run these closures. The encrypted claim
		// and all arithmetic used to produce it still follow the wire path.
		match self.public_value(&value) {
			Some(scalar) => CircuitElem::Constant(scalar),
			None => value,
		}
	}

	fn remaining_oracle_specs(&self) -> &[OracleSpec] {
		let all = self.inner_channel.remaining_oracle_specs();
		let n_remaining_inner = all.len() - self.n_outer_suffix_oracles;
		&all[..n_remaining_inner]
	}

	fn recv_oracle(
		&mut self,
		len: usize,
		is_witness_dependent: bool,
	) -> Result<Self::Oracle, binius_iop::channel::Error> {
		assert!(
			!self.remaining_oracle_specs().is_empty(),
			"recv_oracle called but no remaining inner oracle specs"
		);
		self.inner_channel.recv_oracle(len, is_witness_dependent)
	}

	fn verify_multi_oracle_relation(
		&mut self,
		operands: impl IntoIterator<Item = (Self::Oracle, TransparentEvalFn<Self::Elem>)>,
		claim: Self::Elem,
	) -> Result<(), binius_iop::channel::Error> {
		// The prover sends the target as the ciphertext `c = s + k` under a fresh key, exactly as
		// `recv_one` reads any value, and the symbolic `IronSpartanBuilderChannel` attests
		// `claim == c - k`. The assertion is a no-op on values here, but evaluating it keeps the
		// instance generator's wire allocation aligned with the symbolic constraint system. The
		// relation is passed on to the inner channel against `c`, with the key's operand
		// `<z_pre, e_k>` added, so that it holds iff the decrypted target does.
		let ciphertext = self.inner_channel.recv_one()?;
		let ciphertext_elem = self.alloc_inout_elem(ciphertext);
		let (key, key_index) = self.alloc_precommit_elem();
		self.assert_zero(claim - (ciphertext_elem - key))?;
		// `e_k`: the one-hot vector at the key's index, over the precommit oracle's variables.
		let key_indicator =
			Box::new(move |point: &[F]| eval_one_hot(key_index, point)) as TransparentEvalFn<F>;

		// Wrap the sumcheck challenge coordinates for the transparent closure (which expects
		// `CircuitElem`s). The closure can do further arithmetic; results are required to be
		// value-known (public), never private.
		//
		// HACK: the coordinates are sampled challenges, so they are wrapped as `Constant`s
		// rather than builder-backed wires. This frees the closure from holding a reference to
		// the instance generator, and is sound only because the symbolic outer circuit
		// (`IronSpartanBuilderChannel`) never invokes the transparent closure — it attests only
		// `claim == decrypted_claim`, with the transparent evaluation performed out of circuit.
		// This F->CircuitElem->F bridge should eventually be replaced by an F-level transparent
		// evaluator.
		let operands = operands.into_iter().map(|(oracle, transparent)| {
			let eval_fn = move |vals: &[F]| {
				let wrapped_vals = vals
					.iter()
					.map(|val| CircuitElem::Constant(*val))
					.collect::<Vec<_>>();

				match transparent(&wrapped_vals) {
					CircuitElem::Constant(val) => val,
					CircuitElem::Wire { wire, .. } => wire.value().expect(
						"precondition: the transparent polynomial evaluation must depend only on known values (constants or sampled challenges)",
					),
				}
			};
			(oracle, Box::new(eval_fn) as TransparentEvalFn<F>)
		});
		self.inner_channel.verify_multi_oracle_relation(
			operands.chain(iter::once((self.precommit_oracle, key_indicator))),
			ciphertext,
		)
	}
}
