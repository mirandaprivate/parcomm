use binius_alloc::GlobalAllocator;
use binius_field::{Ghash128b as F, PackedField, PackedGhash4x128b};
use binius_iop_prover::basefold::index_rounds::{IndexNode, bind_oracle_index_variables};
use binius_math::FieldBuffer;

#[path = "support/reference_index.rs"]
mod reference;
include!("pair.rs");

fn value(i: usize) -> F {
    F::new((i as u128 + 73).wrapping_mul(0x6bf147ab92743ff831c27f104aa3738b))
}

fn compare<P: PackedField<Scalar = F>>(shapes: &[(usize, usize)], seed: usize) {
    let mut before = Vec::new();
    let mut after = Vec::new();
    let mut sum = F::default();
    for (i, &(log_len, log_w)) in shapes.iter().enumerate() {
        let g: Vec<_> = (0..1 << log_len).map(|j| value(71*i + j)).collect();
        let t: Vec<_> = (0..1 << log_len).map(|j| value(53*i + j + 33)).collect();
        sum += g.iter().zip(&t).map(|(&x,&y)| x*y).sum::<F>();
        before.push(Some(reference::IndexNode::<P, GlobalAllocator> {
            message: FieldBuffer::from_values(&g),
            transparent: FieldBuffer::from_values(&t), log_w
        }));
        after.push(Some(IndexNode::<P, GlobalAllocator> {
            message: FieldBuffer::from_values(&g),
            transparent: FieldBuffer::from_values(&t), log_w
        }));
    }
    before.resize_with(before.len().next_power_of_two(), || None);
    after.resize_with(after.len().next_power_of_two(), || None);
    let mut polys = Vec::new();
    let (a, x) = reference::bind_oracle_index_variables(before, sum, |p| {
        polys.push(p.clone());
        if seed == 0 { F::default() } else { value(seed + polys.len()) }
    });
    let mut n = 0;
    let (b, y) = bind_oracle_index_variables(after, sum, |p| {
        assert_eq!(&polys[n], p);
        n += 1;
        if seed == 0 { F::default() } else { value(seed + n) }
    });
    assert_eq!(n, polys.len());
    assert_eq!((x,a.log_w), (y,b.log_w));
    assert_eq!(a.message.iter_scalars().collect::<Vec<_>>(), b.message.iter_scalars().collect::<Vec<_>>());
    assert_eq!(a.transparent.iter_scalars().collect::<Vec<_>>(), b.transparent.iter_scalars().collect::<Vec<_>>());
}
#[test]
fn all_rounds_match_the_old_prover() {
    for shape in [
        &[(0,0),(1,1),(4,4)][..],
        &[(0,4),(7,7),(2,5),(2,5),(1,4)],
        &[(17,17),(15,16),(8,12)],
        &[(10,13),(17,17),(7,10)],
        &[(17,17),(17,17),(15,16),(9,11)],
        &[(3,4),(4,4),(0,2),(5,6),(7,7),(7,7),(1,2)],
    ] {
        for seed in [0, 83] {
            compare::<PackedGhash4x128b>(shape, seed);
            compare::<F>(shape, seed);
        }
    }
}
fn check_mask<P: PackedField<Scalar = F>>() {
    for log in P::LOG_WIDTH+1..=16 {
        let n = 1 << log;
        let m: Vec<_> = (0..n).map(value).collect();
        let w: Vec<_> = (0..n).map(|i| value(i+205)).collect();
        let t: Vec<_> = (0..n).map(|i| value(i+12)).collect();
        let ordinary: F = (0..n).map(|i| m[i] * t[n-1-i]).sum();
        let masked: F = (0..n).map(|i| w[i] * t[n-1-i]).sum();
        let mut dst = FieldBuffer::<P>::from_values(&t);
        let pair = reverse_and_pair(FieldBuffer::<P>::from_values(&m).as_ref(),
            FieldBuffer::<P>::from_values(&w).as_ref(),dst.as_mut());
        assert_eq!(pair, (ordinary, masked));
        assert!(dst.iter_scalars().eq(t.iter().rev().copied()));
    }
}

#[test]
fn fused_transparent_matches_scalar_claims() {
    check_mask::<F>();
    check_mask::<PackedGhash4x128b>();
}
