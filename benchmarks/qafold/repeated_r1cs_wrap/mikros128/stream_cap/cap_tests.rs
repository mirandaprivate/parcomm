#[test]
fn stream_cap_matches_full_tree_transcript() {
    // Cover both split == cut and a retained subtree with multiple layers.
    let values: Vec<_> = (0..1u128 << 17)
        .map(|i| F::new(i.wrapping_mul(0x72ff12ddead91234)))
        .collect();
    let data = FieldBuffer::<P, _>::from_values(&values);
    for (leaf_log, cut) in [(0, 5), (1, 11), (2, 8), (5, 9)] {
        let depth = data.log_len() - leaf_log;
        let (_, full) = Tree::new().commit_field_buffer(data.as_view(), leaf_log);
        let cap = build_cap(data.as_view(), leaf_log, cut);
        for level in 0..=cut {
            assert_eq!(full.layer(level).unwrap(), cap.layer(level));
        }
        let mut reference = Transcript::new(OuterChallenger::default());
        let mut candidate = Transcript::new(OuterChallenger::default());
        let n = 1u64 << depth;
        let queries = [Word(n - 1), Word(0), Word(n / 2), Word(1), Word(n - 1)];
        let mut standard = Standard::new(&mut reference);
        let left = standard.send_merkle_commitment(data.as_view(), 1 << leaf_log);
        let mut alternate = OuterMerkle::with_cache(&mut candidate, true, 1 << 20, true);
        alternate.cut_log = Some(cut);
        alternate.stream_from = depth;
        let right = alternate.send_merkle_commitment(data.as_view(), 1 << leaf_log);
        assert_eq!(alternate.profile.as_ref().unwrap().stream_trees, 1);
        assert_eq!(alternate.cache_remaining, (1 << 20) - (2usize.pow(cut as u32 + 1) - 1) * 32);
        assert_eq!(standard.sample_bits(depth), alternate.sample_bits(depth));
        standard.send_openings(&left, data.as_view(), &queries);
        alternate.send_openings(&right, data.as_view(), &queries);
        assert_eq!(reference.finalize(), candidate.finalize());
    }
}

#[test]
#[should_panic(expected = "changed masked subtree")]
fn stream_cap_rejects_changed_subtree() {
    let data = FieldBuffer::<P, _>::from_values(&[F::new(31); 4096]);
    let other = FieldBuffer::<P, _>::from_values(&[F::new(32); 4096]);
    let mut transcript = Transcript::new(OuterChallenger::default());
    let mut c = OuterMerkle::with_cache(&mut transcript, true, 1 << 20, false);
    c.cut_log = Some(7);
    c.stream_from = 10;
    let h = c.send_merkle_commitment(data.as_view(), 2);
    c.send_openings(&h, other.as_view(), &[Word(0)]);
}
