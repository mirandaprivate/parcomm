use blake2s_simd::{many::update_many, Params};

#[test]
fn buffered_many_matches_scalar_and_one_shot_for_every_prefix() {
    for count in [1, 3, 4, 7, 8, 9, 16, 19, 64] {
        for stride in [1, 16, 32, 63, 64, 65, 128, 257] {
            for keyed in [false, true] {
                let mut params = Params::new();
                if keyed { params.key(b"qafold-test-key").hash_length(19).last_node(true); }
                let messages: Vec<Vec<u8>> = (0..count).map(|lane| {
                    (0..1031 + lane * 13).map(|index| (index * 131 + lane * 29) as u8).collect()
                }).collect();
                let mut actual = vec![params.to_state(); count];
                let mut scalar = actual.clone();
                let mut offsets = vec![0; count];
                // A different initial offset for each lane exercises mixed full,
                // partial, empty and keyed buffers within the same SIMD group.
                for lane in 0..count {
                    let prefix = lane * 17 % 129;
                    actual[lane].update(&messages[lane][..prefix]);
                    scalar[lane].update(&messages[lane][..prefix]);
                    offsets[lane] = prefix;
                }
                while offsets.iter().zip(&messages).any(|(&offset, m)| offset < m.len()) {
                    let pieces: Vec<_> = offsets.iter_mut().zip(&messages).enumerate()
                        .map(|(lane, (offset, m))| {
                            let end = (*offset + stride + lane % 3).min(m.len());
                            let piece = &m[*offset..end];
                            *offset = end;
                            piece
                        }).collect();
                    update_many(actual.iter_mut().zip(&pieces));
                    for (state, piece) in scalar.iter_mut().zip(&pieces) { state.update(piece); }
                    update_many(actual.iter_mut().map(|s| (s, &b""[..])));
                    for lane in 0..count {
                        assert_eq!(actual[lane].finalize(), scalar[lane].finalize());
                        assert_eq!(actual[lane].finalize(), params.hash(&messages[lane][..offsets[lane]]));
                    }
                }
            }
        }
    }
    let mut empty: Vec<blake2s_simd::State> = Vec::new();
    update_many(empty.iter_mut().map(|state| (state, &b""[..])));
}
