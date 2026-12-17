
// Append to a copy of src/outer_merkle.rs under tests/ in a disposable tree.
#[test]
fn cap_budget_profile() {
    use binius_field::PackedGhash2x128b as P;
    use binius_math::FieldBuffer;
    const COUNT: usize = 256;
    const DEPTH: usize = 15;
    let scalars: Vec<_> = (0..(2 << DEPTH)).map(F::new).collect();
    let mut data = FieldBuffer::<P>::from_values(&scalars);
    let mut expected = None;
    for mib in [32, 256] {
        let mut transcript = Transcript::new(StdChallenger::default());
        {
            let mut chan = OuterMerkle::with_cache(&mut transcript, true, mib << 20, true);
            chan.cut_log = Some(12);
            let handles: Vec<_> = (0..COUNT).map(|id| {
                data.set(0, F::new(id as u128));
                chan.send_merkle_commitment(data.as_view(), 2)
            }).collect();
            let caps = handles.iter().filter(|h| matches!(h, Handle::Recompute {cap: Some(_), ..})).count();
            assert_eq!(caps, if mib == 32 {128} else {COUNT});
            let start = Instant::now();
            for (id, handle) in handles.iter().enumerate() {
                data.set(0, F::new(id as u128));
                let indices: Vec<_> = (0..232).map(|_| chan.sample_bits(DEPTH)).collect();
                chan.send_openings(handle, data.as_view(), &indices);
            }
            let total = start.elapsed().as_secs_f64();
            let stats = chan.profile.as_ref().unwrap();
            assert!(stats.cached_bytes <= mib << 20);
            println!("budget_mib={mib} caps={caps} retained={} rebuilt={} rebuild_s={:.6} open_s={:.6}",
                stats.cached_bytes, stats.rebuilt_bytes, stats.rebuild.as_secs_f64(), total);
        }
        let bytes = transcript.finalize();
        if let Some(reference) = &expected {
            assert!(&bytes == reference, "changing the cap budget changed the transcript");
        } else {
            expected = Some(bytes);
        }
    }
}
