use binius_alloc::GlobalAllocator;
use binius_core::Word;
use binius_field::{Field, Ghash128b as G, PackedGhash4x128b as P};
use binius_iop::fri::FRIParams;
use binius_iop_prover::fri::encode_masked;
use binius_math::{
    FieldBuffer,
    multilinear::eq::eq_ind_partial_eval_scalars,
    ntt::{NeighborsLastBreadthFirst, NeighborsLastMultiThread, domain_context::GaoMateerOnTheFly},
    reed_solomon::ReedSolomonCode,
};
use binius_prover::fold_word::WordAxisFolder;
use rand::{RngExt, SeedableRng, rngs::StdRng};

#[test]
fn fold_matches_definition_including_short_axes_and_tail() {
    let mut rng = StdRng::seed_from_u64(991);
    for log in [0, 4, 5, 6, 7, 10, 13] {
        let point: Vec<_> = (0..log).map(|_| G::new(rng.random())).collect();
        let weights = eq_ind_partial_eval_scalars(&point);
        let words: Vec<_> = (0..1 << log).map(|_| Word(rng.random())).collect();
        let folder = WordAxisFolder::new(&point);
        for n in [0, 1, words.len() - 1, words.len()] {
            let mut reference = [G::ZERO; 64];
            for (word, weight) in words[..n].iter().zip(&weights) {
                for (i, x) in reference.iter_mut().enumerate() {
                    if word.0 >> i & 1 != 0 {
                        *x += *weight;
                    }
                }
            }
            assert_eq!(folder.fold(&words[..n]), reference);
            assert_eq!(folder.fold_par(&words[..n]), reference);
        }
    }
}

#[test]
fn masked_codeword_equals_explicit_interleave_and_reference_ntt() {
    let mut rng = StdRng::seed_from_u64(1992);
    for log in [6, 12, 17] {
        let rs = ReedSolomonCode::<G>::new(log, 1);
        let params = FRIParams::new(rs.clone(), 1, vec![2, 2, 2], 3);
        let msg: Vec<_> = (0..1 << log).map(|_| G::new(rng.random())).collect();
        let source = FieldBuffer::<P, _>::from_values(&msg);
        let ctx = GaoMateerOnTheFly::generate(log + 1);
        let fast = NeighborsLastMultiThread::new(ctx, 2);
        let actual = encode_masked(
            &params,
            0,
            &fast,
            source.as_view(),
            &mut rng,
            &GlobalAllocator,
        );
        let full: Vec<_> = msg
            .into_iter()
            .zip(actual.mask.iter_scalars())
            .flat_map(|(x, m)| [x, m])
            .collect();
        let input = FieldBuffer::<P, _>::from_values(&full);
        let normal = NeighborsLastBreadthFirst {
            domain_context: GaoMateerOnTheFly::generate(log + 1),
        };
        let want = rs.encode_batch(&normal, input.as_view(), 1, &GlobalAllocator);
        assert_eq!(actual.codeword.as_ref(), want.as_ref());
    }
}
