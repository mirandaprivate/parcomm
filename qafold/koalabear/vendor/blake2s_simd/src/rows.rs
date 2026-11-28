//! Equal-length row hashing with shared metadata and striped pending bytes.
//! This is ordinary BLAKE2s: rows are independent messages, not tree-hash nodes.
use crate::guts::{Finalize, Implementation, Job, LastNode, Stride};
use crate::{many::compress_many, state_words_to_bytes, Count, State, Word, BLOCKBYTES, OUTBYTES};

/// Rows per compact batch. Callers may use fewer rows in the last batch.
pub const ROWS: usize = 64;
const STRIPE: usize = 16;

/// A batch whose rows have identical parameters and input lengths. Pending
/// bytes are stored in 16-byte planes so a short column update does not touch
/// each row's chaining words and complete buffer. No complete codeword is kept.
pub struct RowBatch {
    words: [[Word; 8]; ROWS],
    pending: [[[u8; STRIPE]; ROWS]; BLOCKBYTES / STRIPE],
    count: Count,
    buffered: usize,
    rows: usize,
    last_node: LastNode,
    implementation: Implementation,
}

impl RowBatch {
    /// Clone a common prefix. Only the full 32-byte digest is supported.
    pub fn new(prefix: &State, rows: usize) -> Self {
        assert!(rows > 0 && rows <= ROWS);
        assert_eq!(prefix.hash_length as usize, OUTBYTES);
        let mut pending = [[[0; STRIPE]; ROWS]; BLOCKBYTES / STRIPE];
        for (plane, bytes) in pending.iter_mut().zip(prefix.buf.chunks_exact(STRIPE)) {
            for row in &mut plane[..rows] { row.copy_from_slice(bytes); }
        }
        Self {
            words: [prefix.words; ROWS], pending, count: prefix.count,
            buffered: prefix.buflen as usize, rows, last_node: prefix.last_node,
            implementation: prefix.implementation,
        }
    }

    /// Append `row_bytes` bytes to every row, from a row-major byte matrix.
    pub fn update_rows(&mut self, input: &[u8], row_bytes: usize) {
        assert_eq!(Some(input.len()), self.rows.checked_mul(row_bytes));
        self.update_inner(row_bytes, |row| &input[row * row_bytes..(row + 1) * row_bytes]);
    }

    /// Append the same bytes to every row, e.g. a canonical zero-column run.
    pub fn update_shared(&mut self, input: &[u8]) {
        self.update_inner(input.len(), |_| input);
    }

    fn update_inner<'a>(&mut self, length: usize, input: impl Fn(usize) -> &'a [u8]) {
        let mut offset = 0;
        if self.buffered > 0 {
            offset = length.min(BLOCKBYTES - self.buffered);
            self.buffer_from(&input, 0, offset);
            // Keep the last block pending even when it is exactly full.
            if offset == length { return; }
            self.compress_pending();
        }
        let blocks = (length - offset).saturating_sub(1) / BLOCKBYTES * BLOCKBYTES;
        if blocks > 0 {
            let count = self.count;
            let last_node = self.last_node;
            compress_many(self.words[..self.rows].iter_mut().enumerate().map(|(row, words)| Job {
                input: &input(row)[offset..offset + blocks], words, count, last_node,
            }), self.implementation, Finalize::No, Stride::Serial);
            self.count = self.count.wrapping_add(blocks as Count);
            offset += blocks;
        }
        self.buffer_from(&input, offset, length - offset);
    }

    fn buffer_from<'a>(&mut self, input: &impl Fn(usize) -> &'a [u8], mut offset: usize, mut length: usize) {
        while length > 0 {
            let plane = self.buffered / STRIPE;
            let within = self.buffered % STRIPE;
            let take = length.min(STRIPE - within);
            for (row, bytes) in self.pending[plane][..self.rows].iter_mut().enumerate() {
                bytes[within..within + take].copy_from_slice(&input(row)[offset..offset + take]);
            }
            self.buffered += take;
            offset += take;
            length -= take;
        }
    }

    fn pending_rows(&self) -> [[u8; BLOCKBYTES]; ROWS] {
        let mut blocks = [[0; BLOCKBYTES]; ROWS];
        for (plane, source) in self.pending.iter().enumerate() {
            for (block, bytes) in blocks[..self.rows].iter_mut().zip(source) {
                block[plane * STRIPE..(plane + 1) * STRIPE].copy_from_slice(bytes);
            }
        }
        blocks
    }

    fn compress_pending(&mut self) {
        debug_assert_eq!(self.buffered, BLOCKBYTES);
        let blocks = self.pending_rows();
        let count = self.count;
        let last_node = self.last_node;
        compress_many(self.words[..self.rows].iter_mut().zip(&blocks).map(|(words, block)| Job {
            input: block, words, count, last_node,
        }), self.implementation, Finalize::No, Stride::Serial);
        self.count = self.count.wrapping_add(BLOCKBYTES as Count);
        self.buffered = 0;
    }

    /// SIMD-finalize without consuming the batch; further updates remain valid.
    pub fn finalize(&self, output: &mut [[u8; OUTBYTES]]) {
        assert_eq!(output.len(), self.rows);
        let blocks = self.pending_rows();
        let mut words = self.words;
        compress_many(words[..self.rows].iter_mut().zip(&blocks).map(|(words, block)| Job {
            input: &block[..self.buffered], words, count: self.count, last_node: self.last_node,
        }), self.implementation, Finalize::Yes, Stride::Serial);
        for (digest, words) in output.iter_mut().zip(&words) {
            *digest = state_words_to_bytes(words);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Params;

    #[test]
    fn striped_rows_match_scalar_and_one_shot_at_every_prefix() {
        // Prefix alignment, partial SIMD batches, block boundaries, keyed
        // state, empty updates and finalization followed by more input.
        for rows in [1, 3, 7, 8, 9, 63, 64] {
            for prefix_len in [0, 1, 15, 16, 31, 63, 64, 65, 73, 128] {
                for keyed in [false, true] {
                    let mut params = Params::new();
                    if keyed { params.key(b"compact-row-key").last_node(true); }
                    let prefix = vec![0x59; prefix_len];
                    let mut state = params.to_state();
                    state.update(&prefix);
                    let mut batch = RowBatch::new(&state, rows);
                    let mut scalar = vec![state; rows];
                    let mut messages = vec![prefix; rows];
                    let mut output = vec![[0; OUTBYTES]; rows];
                    for (step, length) in [0, 1, 15, 16, 17, 32, 63, 64, 65, 128, 257, 0].iter().enumerate() {
                        let length = *length;
                        let data: Vec<u8> = (0..rows * length).map(|i| (i * 79 + step * 13) as u8).collect();
                        if step % 3 == 0 {
                            batch.update_shared(&data[..length]);
                        } else {
                            batch.update_rows(&data, length);
                        }
                        batch.finalize(&mut output);
                        for row in 0..rows {
                            let bytes = if step % 3 == 0 { &data[..length] }
                                else { &data[row * length..(row + 1) * length] };
                            scalar[row].update(bytes);
                            messages[row].extend_from_slice(bytes);
                            assert_eq!(&output[row], scalar[row].finalize().as_array());
                            assert_eq!(&output[row], params.hash(&messages[row]).as_array());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn striped_rows_portable_and_long_zero_run() {
        let mut params = Params::new();
        crate::benchmarks::force_portable(&mut params);
        let mut prefix = params.to_state();
        prefix.update(&[97; 73]);
        let mut batch = RowBatch::new(&prefix, 9);
        let mut scalar = [0; 32];
        for _ in 0..66 { batch.update_shared(&[3; 16]); prefix.update(&[3; 16]); }
        batch.update_shared(&[0; 62 * 16]);
        prefix.update(&[0; 62 * 16]);
        scalar.copy_from_slice(prefix.finalize().as_bytes());
        let mut output = [[0; 32]; 9];
        batch.finalize(&mut output);
        assert!(output.iter().all(|row| *row == scalar));
    }

    #[test]
    fn row_batch_rejects_invalid_shapes() {
        let state = State::new();
        assert!(std::panic::catch_unwind(|| RowBatch::new(&state, 0)).is_err());
        assert!(std::panic::catch_unwind(|| RowBatch::new(&state, ROWS + 1)).is_err());
        assert!(std::panic::catch_unwind(|| {
            RowBatch::new(&state, 3).update_rows(&[0; 5], 2);
        }).is_err());
    }
}
