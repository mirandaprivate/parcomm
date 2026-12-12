//! Retain the handle of the M4 trace to queue additional claims on that same
//! commitment. The underlying channel owns the transcript and any ZK masking.

use binius_alloc::GlobalAllocator;
use binius_core::Word;
use binius_field::{Ghash128b as B128, arch::OptimalPackedB128 as Packed};
use binius_iop::channel::{Error as IopError, IOPVerifierChannel, OracleSpec, TransparentEvalFn};
use binius_iop_prover::channel::IOPProverChannel;
use binius_ip::channel::{Error as IpError, IPVerifierChannel, WordIPVerifierChannel};
use binius_ip_prover::channel::IPProverChannel;
use binius_math::{FieldSlice, FieldVec};

pub struct Capture<'a, C, O> {
    pub inner: &'a mut C,
    pub first: Option<O>,
}

impl<C: IPVerifierChannel<B128>, O> IPVerifierChannel<B128> for Capture<'_, C, O> {
    type Elem = C::Elem;

    fn recv_one(&mut self) -> Result<Self::Elem, IpError> {
        self.inner.recv_one()
    }

    fn recv_many(&mut self, n: usize) -> Result<Vec<Self::Elem>, IpError> {
        self.inner.recv_many(n)
    }

    fn recv_array<const N: usize>(&mut self) -> Result<[Self::Elem; N], IpError> {
        self.inner.recv_array()
    }

    fn recv_public_claim(&mut self) -> Result<Self::Elem, IpError> {
        self.inner.recv_public_claim()
    }

    fn sample(&mut self) -> Self::Elem {
        self.inner.sample()
    }

    fn sample_many(&mut self, n: usize) -> Vec<Self::Elem> {
        self.inner.sample_many(n)
    }

    fn sample_array<const N: usize>(&mut self) -> [Self::Elem; N] {
        self.inner.sample_array()
    }

    fn observe_one(&mut self, val: B128) -> Self::Elem {
        self.inner.observe_one(val)
    }

    fn observe_many(&mut self, vals: &[B128]) -> Vec<Self::Elem> {
        self.inner.observe_many(vals)
    }

    fn assert_zero(&mut self, val: Self::Elem) -> Result<(), IpError> {
        self.inner.assert_zero(val)
    }
}

impl<C: WordIPVerifierChannel<B128>, O> WordIPVerifierChannel<B128> for Capture<'_, C, O> {
    type Word = C::Word;

    fn observe_words(&mut self, words: &[Word]) -> Vec<Self::Word> {
        self.inner.observe_words(words)
    }

    fn subset_sum(&mut self, elems: &[Self::Elem], word: &Self::Word) -> Self::Elem {
        self.inner.subset_sum(elems, word)
    }

    fn select(&mut self, elems: &[Self::Elem], word: &Self::Word) -> Self::Elem {
        self.inner.select(elems, word)
    }

    fn sample_bits(&mut self, bits: usize) -> Self::Word {
        self.inner.sample_bits(bits)
    }

    fn pack_words(&mut self, words: &[Self::Word]) -> Vec<Self::Elem> {
        self.inner.pack_words(words)
    }
}

impl<C, O> IOPVerifierChannel<B128> for Capture<'_, C, O>
where
    C: IOPVerifierChannel<B128, Oracle = O>,
    O: Clone,
{
    type Oracle = O;

    fn remaining_oracle_specs(&self) -> &[OracleSpec] {
        self.inner.remaining_oracle_specs()
    }

    fn recv_oracle(&mut self, len: usize, is_witness_dependent: bool) -> Result<O, IopError> {
        let oracle = self.inner.recv_oracle(len, is_witness_dependent)?;
        self.first.get_or_insert_with(|| oracle.clone());
        Ok(oracle)
    }

    fn verify_multi_oracle_relation(
        &mut self,
        operands: impl IntoIterator<Item = (O, TransparentEvalFn<Self::Elem>)>,
        claim: Self::Elem,
    ) -> Result<(), IopError> {
        self.inner.verify_multi_oracle_relation(operands, claim)
    }

    fn verify_oracle_relation(
        &mut self,
        oracle: O,
        transparent: TransparentEvalFn<Self::Elem>,
        claim: Self::Elem,
    ) -> Result<(), IopError> {
        self.inner
            .verify_oracle_relation(oracle, transparent, claim)
    }
}

impl<C: IPProverChannel<B128>, O> IPProverChannel<B128> for Capture<'_, C, O> {
    fn send_one(&mut self, elem: B128) {
        self.inner.send_one(elem)
    }

    fn send_many(&mut self, elems: &[B128]) {
        self.inner.send_many(elems)
    }

    fn send_public_claim(&mut self, elem: B128) {
        self.inner.send_public_claim(elem)
    }

    fn observe_one(&mut self, val: B128) {
        self.inner.observe_one(val)
    }

    fn observe_many(&mut self, vals: &[B128]) {
        self.inner.observe_many(vals)
    }

    fn sample(&mut self) -> B128 {
        self.inner.sample()
    }

    fn sample_many(&mut self, n: usize) -> Vec<B128> {
        self.inner.sample_many(n)
    }

    fn sample_array<const N: usize>(&mut self) -> [B128; N] {
        self.inner.sample_array()
    }
}

impl<C, O> IOPProverChannel<Packed, GlobalAllocator> for Capture<'_, C, O>
where
    C: IOPProverChannel<Packed, GlobalAllocator, Oracle = O>,
    O: Clone,
{
    type Oracle = O;

    fn remaining_oracle_specs(&self) -> &[OracleSpec] {
        self.inner.remaining_oracle_specs()
    }

    fn send_oracle(&mut self, oracle: FieldSlice<'_, Packed>) -> O {
        let handle = self.inner.send_oracle(oracle);
        self.first.get_or_insert_with(|| handle.clone());
        handle
    }

    fn prove_multi_oracle_relation(
        &mut self,
        operands: impl IntoIterator<Item = (O, FieldVec<Packed, GlobalAllocator>)>,
        claim: B128,
    ) {
        self.inner.prove_multi_oracle_relation(operands, claim)
    }

    fn prove_oracle_relation(
        &mut self,
        oracle: O,
        transparent: FieldVec<Packed, GlobalAllocator>,
        claim: B128,
    ) {
        self.inner.prove_oracle_relation(oracle, transparent, claim)
    }
}
