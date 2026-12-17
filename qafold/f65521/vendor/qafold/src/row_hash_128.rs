//! Streaming BLAKE3 for 128 extension columns. The ordinary framed message
//! is 75 + 16 * 128 bytes, i.e. two full chunks and a 75-byte right child.
//! Each update supplies 8 fields and consumes exactly two compression blocks.
//! Keep the 11-byte carry and both CVs inline. No heap stacks per group.
//! BLAKE3 hash_many cannot resume a different chaining value in each lane.
use core::arch::x86_64::*;

pub(super) const LANES: usize = 16;
const BATCHES: usize = 16;
const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const START: u32 = 1;
const END: u32 = 2;
const PARENT: u32 = 4;
const ROOT: u32 = 8;

type Cv = [[u32; LANES]; 8];
type Block = [[u32; LANES]; 16];
type Kernel = unsafe fn(&mut Cv, &Block, u32, u32, u32);

pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx512f") || is_x86_feature_detected!("avx2")
}

// One vector holds the same word from 16 rows (8 rows on AVX2).
// All shifts, additions and XORs are independent in each 32-bit lane.
macro_rules! rotate {
    (16, $word:expr, $n:literal) => {
        _mm512_ror_epi32::<$n>($word)
    };
    (8, $word:expr, $n:literal) => {{
        let word = $word;
        _mm256_or_si256(
            _mm256_srli_epi32::<$n>(word),
            _mm256_slli_epi32::<{ 32 - $n }>(word),
        )
    }};
}
macro_rules! define_kernel {
    ($name:ident, $feature:literal, $width:tt, $v:ty, $set:ident, $add:ident, $xor:ident) => {
        #[target_feature(enable = $feature)]
        unsafe fn $name(cv: &mut Cv, block: &Block, counter: u32, len: u32, flags: u32) {
            const PARTS: usize = LANES / $width;
            // SAFETY: both register types contain exactly $width u32 lanes,
            // with all bit patterns valid. Transmute by value, no alignment cast.
            let load = |row: [u32; LANES], part| unsafe {
                core::mem::transmute::<[u32; LANES], [$v; PARTS]>(row)[part]
            };
            for part in 0..PARTS {
                let m = block.map(|row| load(row, part));
                let mut v = [$set(0); 16];
                for i in 0..8 {
                    v[i] = load(cv[i], part);
                }
                for i in 0..4 {
                    v[i + 8] = $set(IV[i] as i32);
                }
                v[12] = $set(counter as i32);
                v[14] = $set(len as i32);
                v[15] = $set(flags as i32);
                macro_rules! g {
                    ($a:literal, $b:literal, $c:literal, $d:literal, $x:expr, $y:expr) => {{
                        v[$a] = $add($add(v[$a], v[$b]), $x);
                        v[$d] = rotate!($width, $xor(v[$d], v[$a]), 16);
                        v[$c] = $add(v[$c], v[$d]);
                        v[$b] = rotate!($width, $xor(v[$b], v[$c]), 12);
                        v[$a] = $add($add(v[$a], v[$b]), $y);
                        v[$d] = rotate!($width, $xor(v[$d], v[$a]), 8);
                        v[$c] = $add(v[$c], v[$d]);
                        v[$b] = rotate!($width, $xor(v[$b], v[$c]), 7);
                    }};
                }
                macro_rules! round {
                    ($s:expr) => {{
                        let s = $s;
                        g!(0, 4, 8, 12, m[s[0]], m[s[1]]);
                        g!(1, 5, 9, 13, m[s[2]], m[s[3]]);
                        g!(2, 6, 10, 14, m[s[4]], m[s[5]]);
                        g!(3, 7, 11, 15, m[s[6]], m[s[7]]);
                        g!(0, 5, 10, 15, m[s[8]], m[s[9]]);
                        g!(1, 6, 11, 12, m[s[10]], m[s[11]]);
                        g!(2, 7, 8, 13, m[s[12]], m[s[13]]);
                        g!(3, 4, 9, 14, m[s[14]], m[s[15]]);
                    }};
                }
                round!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
                round!([2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]);
                round!([3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1]);
                round!([10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6]);
                round!([12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4]);
                round!([9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7]);
                round!([11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13]);
                for i in 0..8 {
                    // SAFETY: bitwise inverse of the register load above.
                    let words =
                        unsafe { core::mem::transmute::<$v, [u32; $width]>($xor(v[i], v[i + 8])) };
                    cv[i][part * $width..(part + 1) * $width].copy_from_slice(&words);
                }
            }
        }
    };
}
define_kernel!(
    compress16,
    "avx512f",
    16,
    __m512i,
    _mm512_set1_epi32,
    _mm512_add_epi32,
    _mm512_xor_si512
);
define_kernel!(
    compress8,
    "avx2",
    8,
    __m256i,
    _mm256_set1_epi32,
    _mm256_add_epi32,
    _mm256_xor_si256
);

const INITIAL: Cv = {
    let mut cv = [[0; LANES]; 8];
    let mut i = 0;
    while i < 8 {
        cv[i] = [IV[i]; LANES];
        i += 1;
    }
    cv
};
const ZERO: Block = [[0; LANES]; 16];

#[derive(Clone)]
#[repr(align(64))]
pub(super) struct Batch {
    cv: Cv,
    left: Cv,
    tail: [[u8; 11]; LANES],
    kernel: Kernel,
}

impl Batch {
    pub(super) fn new(prefix: &[u8]) -> Self {
        assert_eq!(prefix.len(), 75);
        let kernel: Kernel = if is_x86_feature_detected!("avx512f") {
            compress16
        } else {
            assert!(is_x86_feature_detected!("avx2"));
            compress8
        };
        let mut state = Self {
            cv: INITIAL,
            left: INITIAL,
            tail: [prefix[64..].try_into().unwrap(); LANES],
            kernel,
        };
        let block = std::array::from_fn(|i| [word(&prefix[4 * i..]); LANES]);
        state.compress(&block, 0, 64, START);
        state
    }

    #[inline]
    fn compress(&mut self, block: &Block, counter: u32, len: u32, flags: u32) {
        // SAFETY: the sole constructor verifies the kernel's target features.
        unsafe { (self.kernel)(&mut self.cv, block, counter, len, flags) }
    }

    fn parent(&mut self, root: bool) {
        let mut pair = ZERO;
        pair[..8].copy_from_slice(&self.left);
        pair[8..].copy_from_slice(&self.cv);
        self.cv = INITIAL;
        self.compress(&pair, 0, 64, PARENT | if root { ROOT } else { 0 });
    }

    fn push_blocks(&mut self, batch: usize, first: &Block, second: &Block) {
        let counter = (batch / 8) as u32;
        if batch % 8 == 7 {
            self.compress(first, counter, 64, END);
            if batch == 15 {
                self.parent(false);
            }
            self.left = self.cv;
            self.cv = INITIAL;
            self.compress(second, counter + 1, 64, START);
        } else {
            self.compress(first, counter, 64, 0);
            self.compress(second, counter, 64, 0);
        }
    }

    // Eight consecutive little-endian extension elements per row. A partial
    // batch can have 1/2/4 physical columns with a canonical zero suffix.
    pub(super) fn update(&mut self, batch: usize, data: &[u8]) {
        let width = data.len() / LANES;
        assert!(matches!(width, 16 | 32 | 64 | 128) && data.len() == width * LANES);
        let (mut a, mut b) = (ZERO, ZERO);
        for (lane, bytes) in data.chunks_exact(width).enumerate() {
            let mut padded = [0u8; 128];
            let row = if width == 128 {
                bytes
            } else {
                padded[..width].copy_from_slice(bytes);
                &padded
            };
            let tail = &mut self.tail[lane];
            a[0][lane] = word(tail);
            a[1][lane] = word(&tail[4..]);
            a[2][lane] = u32::from_le_bytes([tail[8], tail[9], tail[10], row[0]]);
            for i in 3..16 {
                a[i][lane] = word(&row[i * 4 - 11..]);
            }
            for i in 0..16 {
                b[i][lane] = word(&row[53 + i * 4..]);
            }
            tail.copy_from_slice(&row[117..]);
        }
        self.push_blocks(batch, &a, &b);
    }

    fn tail_block(&self) -> Block {
        let mut block = ZERO;
        for (lane, tail) in self.tail.iter().enumerate() {
            block[0][lane] = word(tail);
            block[1][lane] = word(&tail[4..]);
            block[2][lane] = u32::from_le_bytes([tail[8], tail[9], tail[10], 0]);
        }
        block
    }

    pub(super) fn zeros(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        self.push_blocks(start, &self.tail_block(), &ZERO);
        self.tail.fill([0; 11]);
        for i in start + 1..end {
            self.push_blocks(i, &ZERO, &ZERO);
        }
    }

    pub(super) fn finish(&mut self, start: usize, output: &mut [[u8; 32]]) {
        assert_eq!(output.len(), LANES);
        if start < BATCHES {
            // The last 128-byte payload is all zero. Finish chunk one with
            // its own CV (the partial zero suffix cannot be skipped), then
            // reuse the independent 75-byte chunk at offset 2048 across rows.
            self.zeros(start, BATCHES - 1);
            self.compress(&self.tail_block(), 1, 64, END);
            self.parent(false);
            self.left = self.cv;
            static LAST: std::sync::OnceLock<Cv> = std::sync::OnceLock::new();
            self.cv = *LAST.get_or_init(|| {
                use blake3::hazmat::HasherExt;
                let cv = blake3::Hasher::new()
                    .set_input_offset(2048)
                    .update(&[0; 75])
                    .finalize_non_root();
                std::array::from_fn(|i| [word(&cv[i * 4..]); LANES])
            });
        } else {
            self.compress(&self.tail_block(), 2, 11, END);
        }
        self.parent(true);
        for (lane, digest) in output.iter_mut().enumerate() {
            for (bytes, row) in digest.chunks_exact_mut(4).zip(&self.cv) {
                bytes.copy_from_slice(&row[lane].to_le_bytes());
            }
        }
    }
}

#[inline]
fn word(slice: &[u8]) -> u32 {
    u32::from_le_bytes(slice[..4].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framed_128_rows_match_blake3_for_all_zero_suffixes_and_gaps() {
        if !available() {
            return;
        }
        let prefix: [u8; 75] = std::array::from_fn(|i| (83 * i + 37) as u8);
        let initial = Batch::new(&prefix);
        for width in [1, 2, 4, 8] {
            for stop in 0..=BATCHES {
                let mut state = initial.clone();
                let mut ref_rows = vec![prefix.to_vec(); LANES];
                let mut cursor = 0;
                for batch in 0..stop {
                    if batch % 5 == 1 {
                        continue;
                    }
                    let stride = 16 * if batch + 1 == stop { width } else { 8 };
                    let data = (0..LANES * stride)
                        .map(|i| (i * 61 + (i >> 5) + 13 * batch) as u8)
                        .collect::<Vec<_>>();
                    state.zeros(cursor, batch);
                    state.update(batch, &data);
                    for (lane, src) in data.chunks_exact(stride).enumerate() {
                        ref_rows[lane].resize(75 + 128 * batch, 0);
                        ref_rows[lane].extend_from_slice(src);
                    }
                    cursor = batch + 1;
                }
                let mut out = [[0; 32]; LANES];
                state.finish(cursor, &mut out);
                for (digest, mut input) in out.iter().zip(ref_rows) {
                    input.resize(2123, 0);
                    assert_eq!(digest, blake3::hash(&input).as_bytes());
                }
            }
        }
    }
}
