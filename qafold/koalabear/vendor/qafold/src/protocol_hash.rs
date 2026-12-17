//! One hash suite for setup, Fiat–Shamir, commitment and opening.
pub use digest::Digest;
pub const SWITCH_DOMAIN: &[u8] = b"parcomm/qafold/one-switch/blake3/v1";

// Keep the existing digest 0.10 framing API for the native prover and its verifier.
#[derive(Clone, Default)]
pub struct ProtocolHash(blake3::Hasher);
impl digest::HashMarker for ProtocolHash {}
impl digest::OutputSizeUser for ProtocolHash {
    type OutputSize = digest::consts::U32;
}
impl digest::Update for ProtocolHash {
    fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
}
impl digest::FixedOutput for ProtocolHash {
    fn finalize_into(self, output: &mut digest::Output<Self>) {
        output.copy_from_slice(self.0.finalize().as_bytes());
    }
}

#[allow(deprecated)] // ChunkState is the only compact streaming state in blake3 1.8.9.
pub mod rows {
    use blake3::{CHUNK_LEN, Hash, guts::{ChunkState, parent_cv}};

    // Equal-length rows share a chunk counter and stack shape. A 2,123-byte
    // extension row needs one saved CV per lane, not a Hasher stack per row.
    pub const HASH_ROWS: usize = 8;
    type Level = [Hash; HASH_ROWS];

    pub struct RowBatch {
        lanes: [ChunkState; HASH_ROWS],
        count: usize,
        complete: u64,
        stack: Vec<Level>,
    }

    impl RowBatch {
        pub fn prefix(bytes: &[u8]) -> ChunkState {
            assert!(bytes.len() <= CHUNK_LEN);
            let mut prefix = ChunkState::new(0);
            prefix.update(bytes);
            prefix
        }

        pub fn new(prefix: &ChunkState, count: usize) -> Self {
            assert!((1..=HASH_ROWS).contains(&count));
            Self {
                lanes: std::array::from_fn(|_| prefix.clone()),
                count, complete: 0, stack: Vec::new(),
            }
        }

        // A complete chunk is non-final only when more bytes follow it.
        fn advance(&mut self) {
            self.complete += 1;
            let mut next = [Hash::from_bytes([0; 32]); HASH_ROWS];
            for (state, cv) in self.lanes[..self.count].iter_mut().zip(&mut next) {
                *cv = state.finalize(false);
                *state = ChunkState::new(self.complete);
            }
            for _ in 0..self.complete.trailing_zeros() {
                let left = self.stack.pop().unwrap();
                for i in 0..self.count {
                    next[i] = parent_cv(&left[i], &next[i], false);
                }
            }
            self.stack.reserve_exact(1);
            self.stack.push(next);
        }

        fn append(&mut self, bytes: &[u8], width: usize, stride: usize) {
            let mut offset = 0;
            while offset < width {
                if self.lanes[0].len() == CHUNK_LEN {
                    self.advance();
                }
                let take = (CHUNK_LEN - self.lanes[0].len()).min(width - offset);
                for (i, state) in self.lanes[..self.count].iter_mut().enumerate() {
                    let start = i * stride + offset;
                    state.update(&bytes[start..start + take]);
                }
                offset += take;
            }
        }

        pub fn update_shared(&mut self, bytes: &[u8]) {
            self.append(bytes, bytes.len(), 0);
        }

        pub fn update_rows(&mut self, bytes: &[u8], row_bytes: usize) {
            assert_eq!(bytes.len(), row_bytes * self.count);
            self.append(bytes, row_bytes, row_bytes);
        }

        pub fn finalize(&self, output: &mut [[u8; 32]]) {
            assert_eq!(output.len(), self.count);
            for (i, digest) in output.iter_mut().enumerate() {
                let mut cv = self.lanes[i].finalize(self.stack.is_empty());
                for (depth, left) in self.stack.iter().enumerate().rev() {
                    cv = parent_cv(&left[i], &cv, depth == 0);
                }
                *digest = *cv.as_bytes();
            }
        }
    }

    #[test]
    fn framed_rows_match_one_shot_across_chunk_boundary() {
        for len in [0, 1, 63, 64, 65, 256, 512, 1023, 1024, 1025, 2048, 2123, 4101, 7168] {
            let bytes: Vec<_> = (0..len).map(|i| (i * 73 + 19) as u8).collect();
            let (prefix, data) = bytes.split_at(len.min(71));
            let mut batch = RowBatch::new(&RowBatch::prefix(prefix), 3);
            let split = data.len().min(3000);
            batch.update_shared(&data[..split]);
            for part in data[split..].chunks(17) {
                let rows: Vec<_> = (0..3).flat_map(|i| part.iter().map(move |v| v ^ i)).collect();
                batch.update_rows(&rows, part.len());
            }
            let mut out = [[0; 32]; 3];
            batch.finalize(&mut out);
            for (i, digest) in out.iter().enumerate() {
                let mut expected = bytes.clone();
                for v in &mut expected[prefix.len() + split..] {
                    *v ^= i as u8;
                }
                assert_eq!(digest, blake3::hash(&expected).as_bytes());
            }
        }
    }
}
