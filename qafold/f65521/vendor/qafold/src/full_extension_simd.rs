//! Contiguous coefficient butterflies for F_65521[X]/(X^8-17).
//!
//! Every input/output coefficient is canonical. A 16-bit wrapping sum needs a
//! subtraction of p when the exact sum >= p, including overflow past 2^16.
//! Saturating addition preserves that comparison. A wrapping difference needs
//! addition of p iff a < b. Neither operation uses a lazy field representation.

use super::FullPrime65521Ext8 as F;

// The cast below relies only on the three repr(transparent) wrappers around
// [u16; 8]; their size/alignment are checked independently at compile time.
const _: () = assert!(core::mem::size_of::<F>() == 16);
const _: () = assert!(core::mem::align_of::<F>() == core::mem::align_of::<u16>());

pub(super) fn subtract(output: &mut [F], input: &[F]) {
    assert_eq!(output.len(), input.len());
    #[cfg(target_arch = "x86_64")]
    // SAFETY: disjoint equal-length slices of transparent canonical u16 limbs;
    // all vector loads/stores stay inside the slices, with scalar/SSE tails.
    unsafe {
        if output.len() >= 4 && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw") {
            return subtract512(output, input);
        }
        if output.len() >= 2 && std::is_x86_feature_detected!("avx2") {
            return subtract256(output, input);
        }
        return subtract128(output, input);
    }
    #[cfg(not(target_arch = "x86_64"))]
    for (output, &input) in output.iter_mut().zip(input) { *output -= input; }
}

#[cfg(target_arch = "x86_64")]
unsafe fn subtract128(output: &mut [F], input: &[F]) {
    unsafe {
        let p = _mm_set1_epi16(65521u16 as i16);
        let zero = _mm_setzero_si128();
        for (output, input) in output.iter_mut().zip(input) {
            let lhs = _mm_loadu_si128((output as *const F).cast());
            let rhs = _mm_loadu_si128((input as *const F).cast());
            let no_borrow = _mm_cmpeq_epi16(_mm_subs_epu16(rhs, lhs), zero);
            let result = _mm_add_epi16(_mm_sub_epi16(lhs, rhs), _mm_andnot_si128(no_borrow, p));
            _mm_storeu_si128((output as *mut F).cast(), result);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn subtract256(output: &mut [F], input: &[F]) {
    unsafe {
        let p = _mm256_set1_epi16(65521u16 as i16);
        let zero = _mm256_setzero_si256();
        let mut index = 0;
        while index + 2 <= output.len() {
            let lhs = _mm256_loadu_si256(output.as_ptr().add(index).cast());
            let rhs = _mm256_loadu_si256(input.as_ptr().add(index).cast());
            let no_borrow = _mm256_cmpeq_epi16(_mm256_subs_epu16(rhs, lhs), zero);
            let result = _mm256_add_epi16(_mm256_sub_epi16(lhs, rhs), _mm256_andnot_si256(no_borrow, p));
            _mm256_storeu_si256(output.as_mut_ptr().add(index).cast(), result);
            index += 2;
        }
        subtract128(&mut output[index..], &input[index..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn subtract512(output: &mut [F], input: &[F]) {
    unsafe {
        let p = _mm512_set1_epi16(65521u16 as i16);
        let mut index = 0;
        while index + 4 <= output.len() {
            let lhs = _mm512_loadu_si512(output.as_ptr().add(index).cast());
            let rhs = _mm512_loadu_si512(input.as_ptr().add(index).cast());
            let borrow = _mm512_cmp_epu16_mask::<_MM_CMPINT_LT>(lhs, rhs);
            let difference = _mm512_sub_epi16(lhs, rhs);
            let result = _mm512_mask_add_epi16(difference, borrow, difference, p);
            _mm512_storeu_si512(output.as_mut_ptr().add(index).cast(), result);
            index += 4;
        }
        subtract128(&mut output[index..], &input[index..]);
    }
}

#[inline]
pub(super) fn butterfly(left: &mut [F], right: &mut [F]) {
    assert_eq!(left.len(), right.len());
    #[cfg(target_arch = "x86_64")]
    {
        // Safe slices are disjoint, equally sized, and contain only canonical
        // limbs. Every kernel loads/stores whole elements within these bounds.
        unsafe {
            if left.len() >= 8
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
            {
                return avx512(left.as_mut_ptr(), right.as_mut_ptr(), left.len());
            }
            if left.len() >= 4 && std::is_x86_feature_detected!("avx2") {
                return avx2(left.as_mut_ptr(), right.as_mut_ptr(), left.len());
            }
            sse2(left.as_mut_ptr(), right.as_mut_ptr(), left.len());
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for (left, right) in left.iter_mut().zip(right) {
        let a = *left;
        let b = *right;
        *left = a + b;
        *right = a - b;
    }
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// SSE2 is available on every x86-64 target, including the one-element case.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn sse2(left: *mut F, right: *mut F, len: usize) {
    unsafe {
        let p = _mm_set1_epi16(65_521u16 as i16);
        let zero = _mm_setzero_si128();
        for i in 0..len {
            let a = _mm_loadu_si128(left.add(i).cast());
            let b = _mm_loadu_si128(right.add(i).cast());
            let sum = _mm_add_epi16(a, b);
            // p - saturating(a+b) saturates to zero exactly when a+b >= p.
            let reduce = _mm_cmpeq_epi16(_mm_subs_epu16(p, _mm_adds_epu16(a, b)), zero);
            let sum = _mm_sub_epi16(sum, _mm_and_si128(reduce, p));
            let no_borrow = _mm_cmpeq_epi16(_mm_subs_epu16(b, a), zero);
            let difference = _mm_add_epi16(_mm_sub_epi16(a, b), _mm_andnot_si128(no_borrow, p));
            _mm_storeu_si128(left.add(i).cast(), sum);
            _mm_storeu_si128(right.add(i).cast(), difference);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(left: *mut F, right: *mut F, len: usize) {
    unsafe {
        let p = _mm256_set1_epi16(65_521u16 as i16);
        let zero = _mm256_setzero_si256();
        let mut i = 0;
        while i + 2 <= len {
            let a = _mm256_loadu_si256(left.add(i).cast());
            let b = _mm256_loadu_si256(right.add(i).cast());
            let sum = _mm256_add_epi16(a, b);
            let reduce = _mm256_cmpeq_epi16(_mm256_subs_epu16(p, _mm256_adds_epu16(a, b)), zero);
            let sum = _mm256_sub_epi16(sum, _mm256_and_si256(reduce, p));
            let no_borrow = _mm256_cmpeq_epi16(_mm256_subs_epu16(b, a), zero);
            let difference =
                _mm256_add_epi16(_mm256_sub_epi16(a, b), _mm256_andnot_si256(no_borrow, p));
            _mm256_storeu_si256(left.add(i).cast(), sum);
            _mm256_storeu_si256(right.add(i).cast(), difference);
            i += 2;
        }
        sse2(left.add(i), right.add(i), len - i);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512(left: *mut F, right: *mut F, len: usize) {
    unsafe {
        let p = _mm512_set1_epi16(65_521u16 as i16);
        let mut i = 0;
        while i + 4 <= len {
            let a = _mm512_loadu_si512(left.add(i).cast());
            let b = _mm512_loadu_si512(right.add(i).cast());
            let sum = _mm512_add_epi16(a, b);
            let reduce = _mm512_cmp_epu16_mask::<_MM_CMPINT_NLT>(_mm512_adds_epu16(a, b), p);
            let sum = _mm512_mask_sub_epi16(sum, reduce, sum, p);
            let borrow = _mm512_cmp_epu16_mask::<_MM_CMPINT_LT>(a, b);
            let difference = _mm512_sub_epi16(a, b);
            let difference = _mm512_mask_add_epi16(difference, borrow, difference, p);
            _mm512_storeu_si512(left.add(i).cast(), sum);
            _mm512_storeu_si512(right.add(i).cast(), difference);
            i += 4;
        }
        sse2(left.add(i), right.add(i), len - i);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::Prime65521 as P;

    fn check(kernel: unsafe fn(*mut F, *mut F, usize)) {
        for len in [0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 64, 1025] {
            // Offset by one element to test 16-byte misalignment for YMM/ZMM.
            let mut a = vec![F::new([P::new(0); 8]); len + 2];
            let mut b = a.clone();
            let edge = [0u32, 1, 14, 15, 32_760, 32_761, 65_519, 65_520];
            for (i, (a, b)) in a[1..len + 1].iter_mut().zip(&mut b[1..len + 1]).enumerate() {
                *a = F::new(core::array::from_fn(|j| P::new(edge[(i + j) % 8])));
                *b = F::new(core::array::from_fn(|j| P::new(edge[(i / 8 + j * 3) % 8])));
            }
            let expected: Vec<_> = a.iter().zip(&b).map(|(a, b)| (*a + *b, *a - *b)).collect();
            // Only the requested interior is accessible to the kernel.
            unsafe {
                kernel(a.as_mut_ptr().add(1), b.as_mut_ptr().add(1), len);
            }
            for i in 1..len + 1 {
                assert_eq!((a[i], b[i]), expected[i]);
                assert!(
                    a[i].coefficients()
                        .iter()
                        .chain(b[i].coefficients())
                        .all(|x| x.as_u16() < 65_521)
                );
            }
            assert_eq!(a[0], F::new([P::new(0); 8]));
            assert_eq!(a[len + 1], F::new([P::new(0); 8]));
            assert_eq!(b[0], F::new([P::new(0); 8]));
            assert_eq!(b[len + 1], F::new([P::new(0); 8]));
        }
    }

    #[test]
    fn subtraction_simd_preserves_canonical_limbs_and_bounds() {
        let mut kernels: Vec<unsafe fn(&mut [F], &[F])> = vec![subtract128];
        if std::is_x86_feature_detected!("avx2") { kernels.push(subtract256); }
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            kernels.push(subtract512);
        }
        let edge = [0, 1, 14, 15, 32760, 32761, 65519, 65520];
        for len in [0, 1, 2, 3, 4, 7, 8, 15, 64, 1025] {
            let original: Vec<_> = (0..len+2).map(|index| F::new(std::array::from_fn(|lane|
                P::new(edge[(index + lane) % 8])))).collect();
            let input: Vec<_> = (0..len+2).map(|index| F::new(std::array::from_fn(|lane|
                P::new(edge[(index / 8 + lane * 3) % 8])))).collect();
            for kernel in &kernels {
                let mut actual = original.clone();
                unsafe { kernel(&mut actual[1..len+1], &input[1..len+1]); }
                assert_eq!(actual[0], original[0]);
                assert_eq!(actual[len+1], original[len+1]);
                for index in 1..len+1 { assert_eq!(actual[index], original[index] - input[index]); }
            }
        }
    }

    #[test]
    fn butterfly_simd_matches_scalar_at_carry_and_borrow_boundaries() {
        check(sse2);
        eprintln!("validated canonical butterfly kernel: SSE2");
        if std::is_x86_feature_detected!("avx2") {
            check(avx2);
            eprintln!("validated canonical butterfly kernel: AVX2");
        }
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            check(avx512);
            eprintln!("validated canonical butterfly kernel: AVX512BW");
        }
    }
}

/// Canonical radix-4 transform: fewer loads/stores, no delayed reduction.
#[inline]
pub(super) fn transform4<const MOBIUS: bool>(parts: [&mut [F]; 4]) {
    let length = parts[0].len();
    assert!(parts.iter().all(|part| part.len() == length));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: four disjoint mutable slices of canonical coefficients, equal
    // lengths, feature dispatch and bounded unaligned vector loads/stores.
    unsafe {
        if length >= 4 && std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            return transform4_512::<MOBIUS>(parts);
        }
        if length >= 2 && std::is_x86_feature_detected!("avx2") {
            return transform4_256::<MOBIUS>(parts);
        }
    }
    transform4_fallback::<MOBIUS>(parts);
}

fn transform4_fallback<const MOBIUS: bool>(parts: [&mut [F]; 4]) {
    let [lower0, lower1, upper0, upper1] = parts;
    if MOBIUS {
        subtract(lower1, lower0); subtract(upper1, upper0);
        subtract(upper0, lower0); subtract(upper1, lower1);
    } else {
        butterfly(lower0, lower1); butterfly(upper0, upper1);
        butterfly(lower0, upper0); butterfly(lower1, upper1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add256(left: __m256i, right: __m256i) -> __m256i {
    let prime = _mm256_set1_epi16(65521u16 as i16);
    let zero = _mm256_setzero_si256();
    let sum = _mm256_add_epi16(left, right);
    let reduce = _mm256_cmpeq_epi16(_mm256_subs_epu16(prime, _mm256_adds_epu16(left, right)), zero);
    _mm256_sub_epi16(sum, _mm256_and_si256(reduce, prime))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sub256(left: __m256i, right: __m256i) -> __m256i {
    let prime = _mm256_set1_epi16(65521u16 as i16);
    let no_borrow = _mm256_cmpeq_epi16(_mm256_subs_epu16(right, left), _mm256_setzero_si256());
    _mm256_add_epi16(_mm256_sub_epi16(left, right), _mm256_andnot_si256(no_borrow, prime))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transform4_256<const MOBIUS: bool>(mut parts: [&mut [F]; 4]) {
    unsafe {
        let length = parts[0].len();
        let mut index = 0;
        while index + 2 <= length {
            let load = |part: usize| _mm256_loadu_si256(parts[part].as_ptr().add(index).cast());
            let lower0 = load(0); let lower1 = load(1);
            let upper0 = load(2); let upper1 = load(3);
            let output = if MOBIUS {
                let low_diff = sub256(lower1, lower0);
                let high_diff = sub256(upper1, upper0);
                [lower0, low_diff, sub256(upper0, lower0), sub256(high_diff, low_diff)]
            } else {
                let low_sum = add256(lower0, lower1);
                let low_diff = sub256(lower0, lower1);
                let high_sum = add256(upper0, upper1);
                let high_diff = sub256(upper0, upper1);
                [add256(low_sum, high_sum), add256(low_diff, high_diff),
                 sub256(low_sum, high_sum), sub256(low_diff, high_diff)]
            };
            for (part_index, (part, value)) in parts.iter_mut().zip(output).enumerate() {
                if !MOBIUS || part_index != 0 {
                    _mm256_storeu_si256(part.as_mut_ptr().add(index).cast(), value);
                }
            }
            index += 2;
        }
        if index < length { transform4_fallback::<MOBIUS>(parts.map(|part| &mut part[index..])); }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn add512(left: __m512i, right: __m512i) -> __m512i {
    let prime = _mm512_set1_epi16(65521u16 as i16);
    let sum = _mm512_add_epi16(left, right);
    let reduce = _mm512_cmp_epu16_mask::<_MM_CMPINT_NLT>(_mm512_adds_epu16(left, right), prime);
    _mm512_mask_sub_epi16(sum, reduce, sum, prime)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn sub512(left: __m512i, right: __m512i) -> __m512i {
    let prime = _mm512_set1_epi16(65521u16 as i16);
    let diff = _mm512_sub_epi16(left, right);
    let borrow = _mm512_cmp_epu16_mask::<_MM_CMPINT_LT>(left, right);
    _mm512_mask_add_epi16(diff, borrow, diff, prime)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn transform4_512<const MOBIUS: bool>(mut parts: [&mut [F]; 4]) {
    unsafe {
        let length = parts[0].len();
        let mut index = 0;
        while index + 4 <= length {
            let load = |part: usize| _mm512_loadu_si512(parts[part].as_ptr().add(index).cast());
            let lower0 = load(0); let lower1 = load(1);
            let upper0 = load(2); let upper1 = load(3);
            let output = if MOBIUS {
                let low_diff = sub512(lower1, lower0);
                let high_diff = sub512(upper1, upper0);
                [lower0, low_diff, sub512(upper0, lower0), sub512(high_diff, low_diff)]
            } else {
                let low_sum = add512(lower0, lower1);
                let low_diff = sub512(lower0, lower1);
                let high_sum = add512(upper0, upper1);
                let high_diff = sub512(upper0, upper1);
                [add512(low_sum, high_sum), add512(low_diff, high_diff),
                 sub512(low_sum, high_sum), sub512(low_diff, high_diff)]
            };
            for (part_index, (part, value)) in parts.iter_mut().zip(output).enumerate() {
                if !MOBIUS || part_index != 0 {
                    _mm512_storeu_si512(part.as_mut_ptr().add(index).cast(), value);
                }
            }
            index += 4;
        }
        if index < length { transform4_fallback::<MOBIUS>(parts.map(|part| &mut part[index..])); }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod fused_tests {
    use super::*;
    use crate::ShortBaseField;
    type B = crate::Prime65521;

    fn check<const MOBIUS: bool>() {
        let prime = B::MODULUS as u64;
        let edges = [0, 1, prime / 2, prime - 2, prime - 1];
        let mut kernels: Vec<unsafe fn([&mut [F]; 4])> = vec![transform4_fallback::<MOBIUS>, transform4::<MOBIUS>];
        if std::is_x86_feature_detected!("avx2") { kernels.push(transform4_256::<MOBIUS>); }
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") { kernels.push(transform4_512::<MOBIUS>); }
        for length in [0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 64, 1025] {
            let original: [Vec<F>; 4] = std::array::from_fn(|part| (0usize..length + 2).map(|index|
                F::from_coefficients(std::array::from_fn(|lane| {
                    // Every combination of the five boundary values in lane 0,
                    // plus random full-range coefficients beyond index 624.
                    let value = if index <= 625 { edges[((index.saturating_sub(1) + lane) / 5usize.pow(part as u32)) % 5] }
                    else {
                        let mut word = ((index * 32 + lane * 4 + part) as u64).wrapping_add(0x9e3779b97f4a7c15);
                        word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                        word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
                        word ^ (word >> 31)
                    };
                    B::from_u64(value)
                }))
            ).collect());
            let mut expected = original.clone();
            for index in 1..length + 1 {
                let [lower0, lower1, upper0, upper1] = original.each_ref().map(|part| part[index]);
                let result = if MOBIUS {
                    [lower0, lower1 - lower0, upper0 - lower0, (upper1 - upper0) - (lower1 - lower0)]
                } else {
                    let low_sum = lower0 + lower1; let low_diff = lower0 - lower1;
                    let high_sum = upper0 + upper1; let high_diff = upper0 - upper1;
                    [low_sum + high_sum, low_diff + high_diff, low_sum - high_sum, low_diff - high_diff]
                };
                for (part, value) in expected.iter_mut().zip(result) { part[index] = value; }
            }
            for &kernel in &kernels {
                let mut actual = original.clone();
                let slices = actual.each_mut().map(|part| &mut part[1..length + 1]);
                unsafe { kernel(slices); }
                assert_eq!(actual, expected, "length={length} mobius={MOBIUS}");
                assert!(actual.iter().flatten().all(|value|
                    value.coefficients().iter().all(|coefficient| coefficient.to_canonical_u64() < prime)));
            }
        }
    }

    #[test]
    fn fused_wht_two_rounds_preserve_canonical_bounds_and_guards() { check::<false>(); }
    #[test]
    fn fused_mobius_two_rounds_preserve_canonical_bounds_and_guards() { check::<true>(); }
}
