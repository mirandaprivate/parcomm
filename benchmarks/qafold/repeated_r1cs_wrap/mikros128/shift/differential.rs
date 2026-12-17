// Included by check_shift.py in a standalone executable over the exact shift sources.
// Compare unmasked internal arrays on synthetic data only. Nothing is serialized.
use binius_alloc::GlobalAllocator;
use binius_core::{
    constraint_system::{
        AndConstraint, BmulConstraint, ConstraintSystem, ImulConstraint, Shift,
        ShiftedValueIndex as Term, ValueIndex, ZeroConstraint,
        implicit::{Family, Implicit},
    },
    word::Word,
};
use binius_field::{Field, Ghash128b as F, PackedField, PackedGhash4x128b};
use binius_utils::serialization::SerializeBytes;
use protocols::shift::{
    KeyCollection, PreparedOperandClaims, SegmentWords, ShiftChallenge, phase_1::SparseShiftRows,
};
use std::{collections::BTreeMap, sync::Arc};

fn system(n: usize, alias_tail: bool) -> Implicit {
    let private = ValueIndex::private;
    let port = ValueIndex::inout(0);
    let constant = ValueIndex::constant(0);
    let header = ConstraintSystem {
        constants: vec![Word(17)],
        n_inout: 1,
        n_private: 3 + 3 * n + 2,
        zero_constraints: vec![],
        and_constraints: vec![],
        imul_constraints: vec![],
        bmul_constraints: vec![],
    };
    let mut t = ConstraintSystem {
        n_private: 3,
        ..header.clone()
    };
    let x = vec![
        Term::new(private(0), [Shift::sll(3), Shift::srl(5)]),
        Term::plain(port),
    ];
    let y = vec![Term::rotr32(private(1), 7), Term::plain(constant)];
    let z = vec![Term::plain(private(0)), Term::plain(private(1))];
    // Local word 2 has no keys. Duplicate terms on a shared wire cancel.
    t.zero_constraints.push(ZeroConstraint([x.clone()]));
    t.zero_constraints
        .push(ZeroConstraint([vec![Term::plain(port), Term::plain(port)]]));
    t.and_constraints
        .push(AndConstraint([y.clone(), x.clone(), z.clone()]));
    t.imul_constraints
        .push(ImulConstraint([x.clone(), y.clone(), z.clone(), vec![]]));
    t.bmul_constraints
        .push(BmulConstraint([x.clone(), y.clone(), z.clone(), y, x, z]));
    let mut tail = t.clone();
    tail.n_private = 2;
    tail.imul_constraints.clear();
    let t = Arc::new(t);
    let ports = (0..n)
        .map(|i| if i % 2 == 0 { port } else { private(0) })
        .collect();
    let last = if alias_tail { private(3) } else { private(1) };
    let cs = Implicit::new(
        header,
        vec![
            Family::new(t.clone(), 1, vec![constant], vec![port].into(), 0),
            Family::new(t, n, vec![constant], ports, 3),
            Family::new(
                Arc::new(tail),
                1,
                vec![constant],
                vec![last].into(),
                3 + 3 * n,
            ),
        ],
    );
    cs.validate().unwrap();
    cs
}

fn normalized<P: PackedField<Scalar = F>>(g: SparseShiftRows<P>) -> BTreeMap<usize, Vec<F>> {
    let mut sums = BTreeMap::new();
    for (idx, row) in g.rows() {
        let sum = sums.entry(idx).or_insert_with(|| vec![F::ZERO; 64]);
        for j in 0..64 {
            sum[j] += row[j / P::WIDTH].get(j % P::WIDTH);
        }
    }
    sums
}

fn check<P: PackedField<Scalar = F>>(n: usize, all_zero: bool) {
    let cs = system(n, false);
    let reference = KeyCollection::build_implicit(&cs);
    let fast = KeyCollection::build_shared(&cs);
    assert!(fast.shared());
    assert_eq!(reference.shift_stats().1, fast.shift_stats().1);
    assert_eq!(reference.log_witness_words(), fast.log_witness_words());
    assert!(fast.serialize(&mut Vec::new()).is_err());
    let f = |i: usize| F::new((i as u128 + 1).wrapping_mul(0x9372be42fe18394b4bce078d113ebc87));
    let private: Vec<_> = (0..cs.header.n_private)
        .map(|i| {
            Word(if all_zero || i % 5 == 0 {
                0
            } else {
                (i as u64).wrapping_mul(0x9e3779b97f4a7c15)
            })
        })
        .collect();
    let public = [Word(17), Word(!0)];
    let words = SegmentWords {
        public: &public,
        hidden: &private,
    };
    let p = PreparedOperandClaims {
        batched_eval: F::ZERO,
        r_zhat_prime: f(0),
        r_x_tensor: (0..(2 * n + 6).next_power_of_two()).map(f).collect(),
        operand_weights: (40..56).map(f).collect(),
    };
    let g0 = reference.public.build_g::<F, P>(&public, &p);
    let g1 = reference.hidden.build_g::<F, P>(&private, &p);
    let g = SparseShiftRows::from_segments([
        (&g0[..], &reference.public.dense_shift_enc),
        (&g1[..], &reference.hidden.dense_shift_enc),
    ]);
    let (new_g, bound) = fast.bind::<F, P>(words, &p);
    assert_eq!(normalized(g), normalized(new_g));
    let shift = |i| ShiftChallenge {
        amount: (i..i + 6).map(f).collect(),
        variant: (i + 6..i + 9).map(f).collect(),
    };
    let (lo, hi) = (shift(101), shift(202));
    let (a, b) = reference.build_monster_segments::<F, P, _>(&GlobalAllocator, &p, f(77), &lo, &hi);
    let (c, d) = bound.finish::<P, _>(&GlobalAllocator, &p, f(77), &lo, &hi);
    assert_eq!(a.as_ref(), c.as_ref());
    assert_eq!(b.as_ref(), d.as_ref());
}

fn main() {
    // A reference across the private boundary forces the generic layout.
    let aliased = system(10, true);
    let fallback = KeyCollection::build_shared(&aliased);
    assert!(!fallback.shared());
    let mut old = Vec::new();
    let mut new = Vec::new();
    KeyCollection::build_implicit(&aliased)
        .serialize(&mut old)
        .unwrap();
    fallback.serialize(&mut new).unwrap();
    assert_eq!(old, new);
    for n in [1, 2, 7, 8193] {
        for zeros in [false, true] {
            check::<F>(n, zeros);
            check::<PackedGhash4x128b>(n, zeros);
        }
    }
    println!("Matched G and both shift-weight vectors in 16 configurations, plus alias fallback.");
}
