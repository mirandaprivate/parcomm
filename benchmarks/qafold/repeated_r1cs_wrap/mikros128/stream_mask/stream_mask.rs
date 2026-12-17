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
