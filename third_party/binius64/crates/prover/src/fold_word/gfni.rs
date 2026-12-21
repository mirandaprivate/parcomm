//! Word-axis GF(2) contraction, adapted from the Flock RingSwitch layout.
//! All input is contiguous Word rows. Only the concrete GHASH representation
//! is eligible. The 128 output bits are XOR-linear, not GF(256) products.
use binius_core::Word;
use binius_field::{BinaryField, Ghash128b as G, PackedField, PackedGhash4x128b as P};
use std::{
	any::{Any, TypeId},
	arch::x86_64::*,
	sync::OnceLock,
};

#[derive(Debug)]
pub(super) struct Matrices([[u64; 16]; 8]);

impl Matrices {
	pub(super) fn prepare<F: BinaryField>(weights: &[F]) -> Option<Box<Self>> {
		static REQUESTED: OnceLock<bool> = OnceLock::new();
		if weights.len() < 32
			|| TypeId::of::<F>() != TypeId::of::<G>()
			|| !*REQUESTED.get_or_init(|| std::env::var("PARCOMM_GFNI").as_deref().unwrap_or("1") == "1")
			|| !(is_x86_feature_detected!("gfni")
				&& is_x86_feature_detected!("avx512f")
				&& is_x86_feature_detected!("avx512bw")
				&& is_x86_feature_detected!("avx512vbmi")
				&& is_x86_feature_detected!("vpclmulqdq"))
		{
			return None;
		}
		let mut matrices = [[0u64; 16]; 8];
		for (i, x) in weights.iter().enumerate() {
			let raw = u128::from(*(x as &dyn Any).downcast_ref::<G>().unwrap());
			for bit in 0..128 {
				let dst = 8 * (7 - bit % 8) + i % 8;
				matrices[i / 8][bit / 8] |= (((raw >> bit) & 1) as u64) << dst;
			}
		}
		static NOTE: std::sync::Once = std::sync::Once::new();
		NOTE.call_once(|| {
			if std::env::var("PARCOMM_OUTER_CHIP_PROFILE").as_deref() == Ok("1") {
				eprintln!("gfni_word_axis=1");
			}
		});
		Some(Box::new(Self(matrices)))
	}

	pub(super) fn add<F: BinaryField>(&self, words: &[Word; 64], weight: F, out: &mut [F; 64]) {
		let weight = *(&weight as &dyn Any).downcast_ref::<G>().unwrap();
		let out = (out as &mut dyn Any).downcast_mut::<[G; 64]>().unwrap();
		// SAFETY: Matrices is private and constructed only after feature detection.
		unsafe {
			self.kernel(words, weight, out);
		}
	}

	#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni,vpclmulqdq")]
	unsafe fn kernel(&self, words: &[Word; 64], weight: G, out: &mut [G; 64]) {
		// Reorder the eight words into eight 8x8 matrices (GFNI rows are reversed).
		let index: [u8; 64] = std::array::from_fn(|i| ((7 - i % 8) * 8 + i / 8) as u8);
		// SAFETY: index and each input group contain exactly 64 bytes.
		let perm = unsafe { _mm512_loadu_si512(index.as_ptr().cast()) };
		let basis = _mm512_set1_epi64(0x8040201008040201u64 as i64);
		let mut bytes = [_mm512_setzero_si512(); 16];
		for (group, mats) in words.as_chunks::<8>().0.iter().zip(&self.0) {
			let data = unsafe { _mm512_loadu_si512(group.as_ptr().cast()) };
			let rows = _mm512_permutexvar_epi8(perm, data);
			let cols = _mm512_gf2p8affine_epi64_epi8::<0>(basis, rows);
			for (plane, &matrix) in bytes.iter_mut().zip(mats) {
				let v = _mm512_gf2p8affine_epi64_epi8::<0>(cols, _mm512_set1_epi64(matrix as i64));
				*plane = _mm512_xor_si512(*plane, v);
			}
		}
		// Transpose the sixteen byte planes independently in each 128-bit lane.
		macro_rules! merge {
			($step:literal,$lo:ident,$hi:ident) => {{
				let src = bytes;
				for i in (0..16).step_by(2 * $step) {
					for j in 0..$step {
						bytes[i + 2 * j] = $lo(src[i + j], src[i + $step + j]);
						bytes[i + 2 * j + 1] = $hi(src[i + j], src[i + $step + j]);
					}
				}
			}};
		}
		merge!(1, _mm512_unpacklo_epi8, _mm512_unpackhi_epi8);
		merge!(2, _mm512_unpacklo_epi16, _mm512_unpackhi_epi16);
		merge!(4, _mm512_unpacklo_epi32, _mm512_unpackhi_epi32);
		merge!(8, _mm512_unpacklo_epi64, _mm512_unpackhi_epi64);
		let w = P::broadcast(weight);
		for (i, z) in bytes.into_iter().enumerate() {
			// SAFETY: every bit pattern is a valid raw GHASH field word.
			let raw: [u128; 4] = unsafe { std::mem::transmute(z) };
			let scaled = P::from_fn(|j| G::new(raw[j])) * w;
			for (lane, x) in scaled.iter().enumerate() {
				out[i + 16 * lane] += x;
			}
		}
	}
}
