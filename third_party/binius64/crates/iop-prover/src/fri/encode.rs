// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::{iter, ops::Deref};

use binius_alloc::{Allocator, CollectIntoAllocVec, VecLike};
use binius_field::{BinaryField, PackedField};
use binius_iop::fri::FRIParams;
use binius_math::{FieldBuffer, FieldSlice, ntt::AdditiveNTT, reed_solomon::ReedSolomonCode};
use binius_utils::{rand::par_rand, rayon::prelude::*};
use rand::{CryptoRng, rngs::StdRng};

/// Reed-Solomon encodes one input oracle's interleaved message.
///
/// `params` are the (possibly batched) FRI parameters and `oracle_index` selects which oracle of
/// [`FRIParams::input_oracles`] is encoded. The oracle is Reed–Solomon encoded at its own
/// dimension — which may be smaller than the batched code's reduced dimension — over the same
/// subspace and rate; the lift to the reduced dimension is applied later during the combined fold.
///
/// The returned codeword is committed by sending it over a Merkle channel (via
/// `MerkleIPProverChannel::send_merkle_commitment`) with one interleaved coset of
/// `2^log_batch_size` scalars per leaf.
///
/// ## Arguments
///
/// * `params` - the (possibly batched) FRI protocol parameters.
/// * `oracle_index` - the index into [`FRIParams::input_oracles`] of the oracle being encoded.
/// * `ntt` - the additive NTT for Reed-Solomon encoding.
/// * `message` - the interleaved message to encode.
/// * `alloc` - the allocator the codeword is drawn from.
///
/// ## Preconditions
///
/// * `message.log_len()` must equal the oracle's committed message length,
///   `params.rs_code().log_dim() - log_lift + log_batch_size`.
pub fn encode_interleaved<F, P, NTT, A>(
	params: &FRIParams<F>,
	oracle_index: usize,
	ntt: &NTT,
	message: FieldSlice<'_, P>,
	alloc: &A,
) -> FieldBuffer<P, A::Vec<P>>
where
	F: BinaryField,
	P: PackedField<Scalar = F>,
	NTT: AdditiveNTT<Field = F> + Sync,
	A: Allocator,
{
	let oracle_spec = &params.input_oracles()[oracle_index];
	let log_batch_size = oracle_spec.log_batch_size();
	// The oracle's own codeword dimension is the reduced dimension minus its lift; its committed
	// (interleaved) message length is that plus the batch size.
	let oracle_log_dim = params.rs_code().log_dim() - oracle_spec.log_lift;

	assert_eq!(
		message.log_len(),
		oracle_log_dim + log_batch_size,
		"precondition: interleaved message length must match the oracle's spec"
	);

	// Encode this oracle at its own dimension (≤ the batched code's reduced dimension), at the
	// same rate as the batched code. Both codes evaluate over the Gao-Mateer basis, the shorter
	// one over a prefix of the longer's, which is how the per-oracle codeword stays consistent
	// with the combined fold's lift. `encode_batch` checks the NTT agrees with that domain.
	let rs_code = ReedSolomonCode::new(oracle_log_dim, params.rs_code().log_inv_rate());

	let _scope = tracing::debug_span!(
		"Reed–Solomon Encode",
		log_batch_size,
		log_dim = rs_code.log_dim(),
		log_inv_rate = rs_code.log_inv_rate(),
		field_bits = F::N_BITS,
	)
	.entered();

	rs_code.encode_batch(ntt, message.as_view(), log_batch_size, alloc)
}

/// Output of [`encode_masked`]: the codeword of the interleaved (message, mask) pairs and the
/// generated mask.
///
/// Both buffers come from the allocator the encode was given, so a pooled prover holds neither on
/// the global heap.
#[derive(Debug)]
pub struct MaskedCodeword<P: PackedField, Data: Deref<Target = [P]> = Vec<P>> {
	/// The Reed-Solomon encoding of the interleaved (message ‖ mask) buffer.
	pub codeword: FieldBuffer<P, Data>,
	/// The generated random mask, of equal length to the message.
	pub mask: FieldBuffer<P, Data>,
}

/// Zips two packed elements: returns `[z_0, z_1]` where `z_0 || z_1` is `a_0, b_0, a_1, b_1, ...`.
fn zip_packed<P: PackedField>([a, b]: [P; 2]) -> [P; 2] {
	let (z_0, z_1) =
		(0..P::LOG_WIDTH).fold((a, b), |(a, b), log_block_len| a.interleave(b, log_block_len));
	[z_0, z_1]
}

/// Generates a random mask, interleaves it with the message, and Reed-Solomon encodes.
///
/// This is used for zero-knowledge FRI commitments. The function generates a random mask of
/// equal length to the input message, interleaves `(message_i, mask_i)` as the interleaved message
/// (with `log_batch_size = 1`), and performs Reed-Solomon encoding. The returned codeword is
/// committed by sending it over a Merkle channel, like [`encode_interleaved`]'s.
///
/// ## Arguments
///
/// * `params` - the (possibly batched) FRI parameters.
/// * `oracle_index` - the index into [`FRIParams::input_oracles`] of the oracle being encoded; its
///   spec must have `log_batch_size == 1` and `log_msg_len - 1 == message.log_len()`.
/// * `ntt` - the additive NTT for Reed-Solomon encoding
/// * `message` - the raw message to encode (not doubled)
/// * `rng` - cryptographic RNG for mask generation
/// * `alloc` - the allocator the mask, the codeword, and the interleaving temporary are drawn from
pub fn encode_masked<F, P, NTT, A>(
	params: &FRIParams<F>,
	oracle_index: usize,
	ntt: &NTT,
	message: FieldSlice<'_, P>,
	mut rng: impl CryptoRng,
	alloc: &A,
) -> MaskedCodeword<P, A::Vec<P>>
where
	F: BinaryField,
	P: PackedField<Scalar = F>,
	NTT: AdditiveNTT<Field = F> + Sync,
	A: Allocator,
{
	let oracle_spec = &params.input_oracles()[oracle_index];
	assert_eq!(oracle_spec.log_batch_size(), 1, "encode_masked requires log_batch_size == 1");
	// With batch size 1, the oracle's own codeword dimension (reduced dimension minus its lift) is
	// exactly the bare message length; the mask is interleaved internally.
	let oracle_log_dim = params.rs_code().log_dim() - oracle_spec.log_lift;
	assert_eq!(
		oracle_log_dim,
		message.log_len(),
		"encode_masked requires the oracle's message dimension to match the message length"
	);

	// Generate random mask of equal length to message.
	let log_len = message.log_len();
	let packed_len = 1usize << log_len.saturating_sub(P::LOG_WIDTH);

	static DIRECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let direct = params.rs_code().log_inv_rate() == 1 && log_len >= P::LOG_WIDTH
        && *DIRECT.get_or_init(|| std::env::var("PARCOMM_DIRECT_FRI").as_deref().unwrap_or("1") == "1");
    if direct && log_len >= P::LOG_WIDTH + 2
        && *STREAM.get_or_init(|| std::env::var("PARCOMM_STREAM_MASK").as_deref().unwrap_or("1") == "1")
    {
        return stream_mask(ntt, message, &mut rng, alloc);
    }

    let gen_mask_scope = tracing::debug_span!("Generate random mask").entered();
	let mask_values =
		par_rand::<StdRng, _, _>(packed_len, &mut rng, P::random).collect_into_alloc_vec(alloc);
	let mask = FieldBuffer::new(log_len, mask_values);
	drop(gen_mask_scope);

    // Rate 1/2, batch log 1: the first skipped butterfly layer is just
    // duplication. Write both cosets directly while the pair is in registers.
    // The independent mask and the separate query pads are unchanged.
    if direct {
        let rs = ReedSolomonCode::<F>::new(oracle_log_dim,1);
        assert_eq!(ntt.subspace(rs.log_len()),rs.subspace());
        let total = 4*packed_len;
        let mut values = alloc.alloc::<P>(total);
        let (lo,hi) = values.spare_capacity_mut()[..total].split_at_mut(2*packed_len);
        let message_words = message.as_ref();
        let mask_words = mask.as_ref();
        lo.par_chunks_exact_mut(2).zip(hi.par_chunks_exact_mut(2)).enumerate()
           .for_each(|(i,(left,right))|{
              let [x,y]=zip_packed([message_words[i],mask_words[i]]);
              left[0].write(x); left[1].write(y);
              right[0].write(x); right[1].write(y);
           });
        // SAFETY: both equally sized halves have exactly packed_len complete
        // pairs, and every slot in each pair was initialized above.
        unsafe { values.set_len(total); }
        let mut codeword=FieldBuffer::new(log_len+2,values);
        ntt.forward_transform(codeword.as_mut_view(),1,1);
        static NOTE: std::sync::Once=std::sync::Once::new();
        NOTE.call_once(|| if std::env::var("PARCOMM_OUTER_CHIP_PROFILE").as_deref()==Ok("1") {
            eprintln!("direct_masked_fri=1");
        });
        return MaskedCodeword{codeword,mask};
    }
	// Interleave `(m_i, ω_i)`, so entry `2i` is the message and `2i + 1` its mask, and the batch
	// index is the low bit.
	let combined_values = if log_len < P::LOG_WIDTH {
		let combined_value = P::from_scalars(
			iter::zip(message.iter_scalars(), mask.iter_scalars())
				.flat_map(|(message_i, mask_i)| [message_i, mask_i]),
		);
		let mut values = alloc.alloc::<P>(1);
		values.push(combined_value);
		values
	} else {
		let _scope = tracing::debug_span!("Interleave message and mask").entered();
		// TODO: Ideally, encoding should not allocate and copy the memory into a temp buffer.
		// Until then the temporary at least comes from the pool rather than the global heap.
		//
		// Input words `k` of message and mask zip into output words `2k` and `2k + 1`.
		let message_words = message.as_ref();
		let mask_words = mask.as_ref();
		let len = 2 * packed_len;
		let mut values = alloc.alloc::<P>(len);
		// The allocator may hand back more capacity than requested, so bound the spare slice.
		values.spare_capacity_mut()[..len]
			.par_chunks_exact_mut(2)
			.enumerate()
			.for_each(|(k, out)| {
				let [even, odd] = zip_packed([message_words[k], mask_words[k]]);
				out[0].write(even);
				out[1].write(odd);
			});
		// SAFETY: the chunks cover all `len` slots, and each was written exactly once.
		unsafe { values.set_len(len) };
		values
	};
	let combined = FieldBuffer::new(log_len + 1, combined_values);

	let codeword = encode_interleaved(params, oracle_index, ntt, combined.as_view(), alloc);

	MaskedCodeword { codeword, mask }
}

#[cfg(test)]
mod tests {
	use binius_alloc::GlobalAllocator;
	use binius_field::PackedGhash1x128b;
	use binius_iop::fri::FRIParams;
	use binius_math::{
		ntt::{NeighborsLastSingleThread, domain_context::GaoMateerOnTheFly},
		test_utils::random_field_buffer,
	};
	use rand::{SeedableRng, rngs::StdRng};

	use super::*;

	#[test]
	fn test_encode_masked() {
		type P = PackedGhash1x128b;

		let mut rng = StdRng::seed_from_u64(42);

		let log_dim = 6;
		let log_inv_rate = 1;
		let log_batch_size = 1;
		let n_test_queries = 3;

		let domain_context = GaoMateerOnTheFly::generate(log_dim + log_inv_rate);
		let ntt = NeighborsLastSingleThread::new(domain_context);

		let params = FRIParams::new(
			ReedSolomonCode::new(log_dim, log_inv_rate),
			log_batch_size,
			vec![2, 2, 2],
			n_test_queries,
		);

		assert_eq!(params.log_batch_size(), 1);
		assert_eq!(params.rs_code().log_dim(), log_dim);

		let message = random_field_buffer::<P>(&mut rng, log_dim);

		let output: MaskedCodeword<P> =
			encode_masked(&params, 0, &ntt, message.as_view(), &mut rng, &GlobalAllocator);

		// Verify mask has correct dimensions.
		assert_eq!(output.mask.log_len(), log_dim);

		// Verify the codeword has expected length (log_dim + log_batch_size + log_inv_rate).
		assert_eq!(output.codeword.log_len(), log_dim + log_batch_size + log_inv_rate);
	}
}

/// Rate 1/2 and one masked lane. Produce the first two active layers
/// directly in the output, so the duplicated cosets are never materialized.
fn stream_mask<P, NTT, A>(
    ntt: &NTT,
    message: FieldSlice<'_, P>,
    rng: &mut impl CryptoRng,
    alloc: &A,
) -> MaskedCodeword<P, A::Vec<P>>
where
    P: PackedField,
    P::Scalar: BinaryField,
    NTT: AdditiveNTT<Field = P::Scalar> + Sync,
    A: Allocator,
{
    use rand::SeedableRng;

    let log_len = message.log_len();
    assert!(log_len >= P::LOG_WIDTH + 2);
    let rs = ReedSolomonCode::<P::Scalar>::new(log_len, 1);
    assert_eq!(ntt.subspace(rs.log_len()), rs.subspace());
    let packed = 1usize << (log_len - P::LOG_WIDTH);
    let quarter = packed / 4;
    let total = packed.checked_mul(4).expect("masked codeword too large");
    let msg = message.as_ref();
    assert_eq!(msg.len(), packed);
    let tile = quarter.min(512);
    let n_tiles = quarter / tile;

    // Draw a fresh full-width secret seed per tile, in order, before Rayon
    // starts. Do not clone RNG states or seed from public indices. Each
    // child draws four independent packed masks per iteration. The channel
    // continues to draw its separate query pads from its private parent RNG.
    let mut seeds = vec![<StdRng as SeedableRng>::Seed::default(); n_tiles];
    for seed in &mut seeds {
        rng.fill_bytes(seed.as_mut());
    }

    let mut masks = alloc.alloc::<P>(packed);
    let mut values = alloc.alloc::<P>(total);
    let mut src = masks.spare_capacity_mut()[..packed].chunks_exact_mut(quarter);
    let [m0, m1, m2, m3] = std::array::from_fn(|_| src.next().unwrap());
    let mut dst = values.spare_capacity_mut()[..total].chunks_exact_mut(2 * quarter);
    let [o0, o1, o2, o3, o4, o5, o6, o7] = std::array::from_fn(|_| dst.next().unwrap());
    let t11 = P::broadcast(ntt.twiddle(1, 1));
    let t21 = P::broadcast(ntt.twiddle(2, 1));
    let t22 = P::broadcast(ntt.twiddle(2, 2));
    let t23 = P::broadcast(ntt.twiddle(2, 3));
    let mask_chunks = (
        m0.par_chunks_exact_mut(tile),
        m1.par_chunks_exact_mut(tile),
        m2.par_chunks_exact_mut(tile),
        m3.par_chunks_exact_mut(tile),
    );
    let out_chunks = (
        o0.par_chunks_exact_mut(2 * tile),
        o1.par_chunks_exact_mut(2 * tile),
        o2.par_chunks_exact_mut(2 * tile),
        o3.par_chunks_exact_mut(2 * tile),
        o4.par_chunks_exact_mut(2 * tile),
        o5.par_chunks_exact_mut(2 * tile),
        o6.par_chunks_exact_mut(2 * tile),
        o7.par_chunks_exact_mut(2 * tile),
    );
    seeds.into_par_iter().zip_eq(mask_chunks).zip_eq(out_chunks).enumerate().for_each(
        |(index, ((seed, (m0, m1, m2, m3)), (o0, o1, o2, o3, o4, o5, o6, o7)))| {
            let mut child = StdRng::from_seed(seed);
            for i in 0..tile {
                let k = index * tile + i;
                let a = zip_packed([msg[k], *m0[i].write(P::random(&mut child))]);
                let b = zip_packed([msg[k + quarter], *m1[i].write(P::random(&mut child))]);
                let c = zip_packed([msg[k + 2 * quarter], *m2[i].write(P::random(&mut child))]);
                let d = zip_packed([msg[k + 3 * quarter], *m3[i].write(P::random(&mut child))]);
                for j in 0..2 {
                    let (a, b, c, d) = (a[j], b[j], c[j], d[j]);
                    // After layer 1 the two cosets are (a,b,a+c,b+d)
                    // and (e,f,e+c,f+d), using twiddle(layer, 0) = 0.
                    let e = a + c * t11;
                    let f = b + d * t11;
                    let u = (a + c) + (b + d) * t21;
                    let v = e + f * t22;
                    let w = (e + c) + (f + d) * t23;
                    let pos = 2 * i + j;
                    o0[pos].write(a);
                    o1[pos].write(a + b);
                    o2[pos].write(u);
                    o3[pos].write(u + (b + d));
                    o4[pos].write(v);
                    o5[pos].write(v + f);
                    o6[pos].write(w);
                    o7[pos].write(w + (f + d));
                }
            }
        },
    );
    // SAFETY: packed = 4 * quarter, total = 8 * (2 * quarter), and tile
    // divides quarter exactly. All twelve disjoint planes have n_tiles
    // complete chunks. The inner loops initialize every slot exactly once.
    unsafe {
        masks.set_len(packed);
        values.set_len(total);
    }
    let mask = FieldBuffer::new(log_len, masks);
    let mut codeword = FieldBuffer::new(log_len + 2, values);
    ntt.forward_transform(codeword.as_mut_view(), 3, 1);
    static NOTE: std::sync::Once = std::sync::Once::new();
    NOTE.call_once(|| {
        if std::env::var("PARCOMM_OUTER_CHIP_PROFILE").as_deref() == Ok("1") {
            eprintln!("direct_masked_fri=1 stream_mask=1");
        }
    });
    MaskedCodeword { codeword, mask }
}
