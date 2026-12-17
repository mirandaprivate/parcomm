//! Exercise promotion of borrowed columns independently of the IntMul transcript.
use binius_alloc::GlobalAllocator;
use binius_field::{Field, Ghash128b as F, PackedField,
                   PackedGhash1x128b, PackedGhash2x128b, PackedGhash4x128b};
use binius_ip_prover::sumcheck::mle_store::{EvaluationChunk, MleStore};
use binius_math::FieldBuffer;

fn check<P: PackedField<Scalar = F>>() {
    let alloc = GlobalAllocator;
    for n in [2, 3, 5, 9, 13] {
        let table = |seed: usize, vars: usize| {
            let values: Vec<_> = (0..1usize << vars)
                .map(|i| F::new((1_u128 << ((seed + 13 * i + i / 31) % 128))
                                ^ (1_u128 << ((i / 7) % 128))))
                .collect();
            FieldBuffer::<P>::from_values(&values)
        };
        let left = table(7, n);
        let right = table(24, n);
        let owned = table(75, n);
        let split = table(32, n + 1);
        let point: Vec<_> = (0..n).map(|i| F::new(1_u128 << (i + 11))).collect();
        let new_store = || {
            let mut store = MleStore::new(n, &alloc);
            let mut ids = vec![store.push(left.as_view()), store.push_owned(owned.clone())];
            ids.extend(store.push_split_half(split.clone()));
            ids.push(store.push(right.as_view()));
            let eq = store.register_eq_tracker(&point);
            (store, ids, eq)
        };
        for chunk in 0..=n {
            let (mut plain, ids, eq) = new_store();
            let (mut fused, _, _) = new_store();
            let read = |block: EvaluationChunk<'_, P>| {
                let mut sum = F::ZERO;
                for &id in &ids {
                    let col = block.col(id);
                    for i in 0..col.lo.len() {
                        sum += block.eq(eq).get(i) * col.lo.get(i) * col.hi.get(i);
                    }
                }
                sum
            };
            let add = |u: F, v: F, _: usize| u + v;
            for &challenge in point.iter().take(n - 1) {
                plain.fold(challenge);
                let expected = plain.map_reduce(chunk, read, add);
                let actual = fused.map_reduce_with_fold(chunk, challenge, read, add);
                assert_eq!(actual, expected);
                for &id in &ids {
                    let a = plain.column(id);
                    let b = fused.column(id);
                    assert_eq!(a.len(), b.len());
                    assert!(a.iter_scalars().eq(b.iter_scalars()));
                }
                assert!(plain.eq_expansions()[0].iter_scalars()
                    .eq(fused.eq_expansions()[0].iter_scalars()));
            }
        }
    }
    println!("checked mixed columns and all folding rounds for width {}", P::WIDTH);
}

fn main() {
    check::<PackedGhash1x128b>();
    check::<PackedGhash2x128b>();
    check::<PackedGhash4x128b>();
}
