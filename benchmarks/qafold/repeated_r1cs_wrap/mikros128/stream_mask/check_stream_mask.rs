//! Integration test for the generated v14 tree. Only synthetic, fixed seeds here.
use binius_alloc::GlobalAllocator;
use binius_field::{
    Ghash128b as F, PackedField, PackedGhash1x128b, PackedGhash2x128b, PackedGhash4x128b,
};
use binius_iop::fri::{CodewordSpec, FRIParams};
use binius_iop_prover::fri::{encode_interleaved, encode_masked};
use binius_math::{
    FieldBuffer,
    ntt::{NeighborsLastMultiThread, domain_context::GaoMateerOnTheFly},
    reed_solomon::ReedSolomonCode,
};
use rand::{Rng, SeedableRng, rngs::StdRng};

// Independent sequential reconstruction. Check every lane and exactly how much
// randomness the parent consumed, even when two masks are drawn successively.
fn mask_reference<P: PackedField<Scalar = F>>(
    rng: &mut StdRng,
    log: usize,
    stream: bool,
) -> FieldBuffer<P> {
    let n = 1 << log.saturating_sub(P::LOG_WIDTH);
    let mut words = vec![P::default(); n];
    if stream {
        let quarter = n / 4;
        let tile = quarter.min(512);
        for start in (0..quarter).step_by(tile) {
            let mut child = StdRng::from_rng(rng);
            for i in start..start + tile {
                for plane in 0..4 {
                    words[i + plane * quarter] = P::random(&mut child);
                }
            }
        }
    } else {
        let mut base = [0u8; 32];
        rng.fill_bytes(&mut base);
        for (i, value) in words.iter_mut().enumerate() {
            let mut seed = base;
            for (byte, part) in seed.iter_mut().zip(i.to_le_bytes()) {
                *byte ^= part;
            }
            *value = P::random(StdRng::from_seed(seed));
        }
    }
    FieldBuffer::new(log, words)
}

fn check<P: PackedField<Scalar = F>>() {
    let enabled = |name| std::env::var(name).as_deref().unwrap_or("1") == "1";
    let mut parent = StdRng::seed_from_u64(0x72d2ac22);
    let mut reference = StdRng::seed_from_u64(0x72d2ac22);
    for (log, rate, lift) in [
        (1usize, 1, 0),
        (P::LOG_WIDTH + 1, 1, 2),
        (P::LOG_WIDTH + 2, 1, 0),
        (P::LOG_WIDTH + 3, 1, 1),
        (9, 2, 1),
        (P::LOG_WIDTH + 11, 1, 0),
        (P::LOG_WIDTH + 12, 1, 2),
        (15, 1, 0),
    ] {
        let stream = enabled("PARCOMM_STREAM_MASK") && enabled("PARCOMM_DIRECT_FRI")
            && rate == 1 && log >= P::LOG_WIDTH + 2;
        let ntt = NeighborsLastMultiThread::new(
            GaoMateerOnTheFly::<F>::generate(log + rate + lift),
            2,
        );
        let specs = [0, lift].map(|log_lift| CodewordSpec {
            log_lift,
            log_early_batch_size: 1,
            log_later_batch_size: 0,
        });
        let params = FRIParams::new_batch(
            ReedSolomonCode::new(log + lift, rate),
            specs.to_vec(),
            vec![],
            232,
        );
        let mut message = FieldBuffer::<P>::zeros(log);
        for i in 0..1usize << log {
            message.set(i, F::new((i as u128).wrapping_mul(0xeaa2111ca6e05ec3235bafda21782335)));
        }
        let mut prior = None;
        for _ in 0..2 {
            let actual = encode_masked(
                &params, 1, &ntt, message.as_view(), &mut parent, &GlobalAllocator,
            );
            let mask = mask_reference::<P>(&mut reference, log, stream);
            assert_eq!(actual.mask, mask);
            assert_ne!(prior.as_ref(), Some(&mask));
            assert_eq!(parent.next_u64(), reference.next_u64());
            // Repack scalar by scalar. The reference uses neither zip_packed
            // nor the direct two-layer initialization.
            let mut pairs = FieldBuffer::<P>::zeros(log + 1);
            for i in 0..1usize << log {
                pairs.set(2 * i, message.get(i));
                pairs.set(2 * i + 1, mask.get(i));
            }
            let expected = encode_interleaved(&params, 1, &ntt, pairs.as_view(), &GlobalAllocator);
            assert_eq!(actual.codeword, expected);
            prior = Some(mask);
        }
    }
}

#[test]
fn stream_mask_preserves_all_encoded_symbols() {
    check::<PackedGhash1x128b>();
    check::<PackedGhash2x128b>();
    check::<PackedGhash4x128b>();
}
