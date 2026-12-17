// This file is appended after the two implementations by make_test.py.
fn elem(i: usize) -> G {
    let z = (i as u128 + 1).wrapping_mul(0x8924ed145c764dd8ae0a3b24b27665e3);
    G::new(z ^ z.rotate_left(41))
}

fn word(log: usize, id: usize) -> FieldBuffer<P> {
    let values: Vec<G> = (0..(1 << log)).map(|i| elem((id << 21) + i)).collect();
    FieldBuffer::<P>::from_values(&values)
}

fn compare(log: usize, sizes: &[(usize, usize, usize)], profile: bool) {
    use std::time::Instant;
    let words: Vec<_> = sizes.iter().enumerate()
        .map(|(i, &(early, later, lift))| word(log + early + later - lift, i)).collect();
    let count = sizes.iter().map(|s| s.0).max().unwrap()
        + sizes.iter().map(|s| s.1).max().unwrap()
        + sizes.len().next_power_of_two().ilog2() as usize;
    let challenges: Vec<G> = (0..count).map(|i| elem(359 + i)).collect();
    let start = Instant::now();
    let original = old_fri::probe(&words, sizes, log, &challenges);
    let old = start.elapsed();
    let start = Instant::now();
    let optimized = new_fri::probe(&words, sizes, log, &challenges);
    let new = start.elapsed();
    assert_eq!(original.as_ref(), optimized.as_ref());
    if profile {
        println!("log={log} oracles={} old_ms={:.4} new_ms={:.4}", sizes.len(),
            old.as_secs_f64()*1000., new.as_secs_f64()*1000.);
    }
}

#[test]
fn lifted_words_and_query_order() {
    compare(0, &[(0, 0, 0)], false);
    compare(10, &[(1, 0, 2)], false);
    compare(15, &[(2, 0, 0), (2, 0, 0), (1, 3, 0)], false);
    compare(16, &[(0, 2, 7), (2, 0, 1), (0, 0, 16), (0, 4, 1), (2, 3, 9)], false);
    for log in 1..=16 {
        let sizes: Vec<_> = (0..log+3)
            .map(|i| (i % 3, (7*i+log) % 4, (11*i+2) % (log+1))).collect();
        compare(log, &sizes, false);
    }
}

#[test]
fn index_polynomials_and_final_witness() {
    for logs in [
        &[0, 0][..], &[1, 1, 1], &[2, 2], &[4, 9, 2, 13, 4],
        &[7, 0, 2, 4, 1, 0, 3], &[14, 14, 14, 14], &[1, 12, 0, 3, 8, 9, 14, 11, 2]
    ] {
        for gap in [0, 1, 5] {
            for seed in [1, 101] {
                assert_eq!(old_index::probe(logs, gap, seed), new_index::probe(logs, gap, seed));
            }
        }
    }
}

#[test]
#[ignore = "run separately without competing tests"]
fn mixed_length_profile() {
    let sizes: Vec<_> = (0..128).map(|i| {
        let lift = match i { 0 => 0, 1..=8 => 3, 9..=48 => 5, _ => 8 };
        (i % 2, (i+1) % 2, lift)
    }).collect();
    compare(19, &sizes, true);
}

