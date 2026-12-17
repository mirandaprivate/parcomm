//! Direct Reed–Solomon evaluations for the Section 6 interleaved opening.
//! The coefficients are extension elements, but all twiddles are in the
//! prime subfield. Parallelism is across messages, outside this module.

use super::ligero_profile;
use crate::field::{B, F, ShortBaseField, ShortFieldElement};
use std::sync::OnceLock;

pub(super) fn generator(n: usize) -> u64 {
    ligero_profile::generator(F::MODULUS as u64, n)
}

// The public roots are shared by all columns, including in the verifier.
fn roots(n: usize) -> &'static [B] {
    const LOGS: usize = 17;
    static POWERS: [OnceLock<Vec<B>>; LOGS] = [const { OnceLock::new() }; LOGS];
    POWERS[n.trailing_zeros() as usize].get_or_init(|| {
        let order = ligero_profile::order(F::MODULUS as u64, n);
        let step = B::from_u64(generator(n));
        let mut powers = Vec::with_capacity(order);
        let mut x = B::one();
        for _ in 0..order {
            powers.push(x);
            x *= step;
        }
        debug_assert_eq!(x, B::one());
        powers
    })
}

/// Evaluate ascending coefficients at 1, g, ..., g^(n-1). For F65521
/// the subgroup may be larger than n. Puncture its natural-order output.
pub(super) fn encode(message: &[F], n: usize) -> Vec<F> {
    assert!(
        n.is_power_of_two() && n <= 65536 && (n as u128) < F::MODULUS && message.len() <= n / 2
    );
    if message.len() <= 1 {
        return vec![message.first().copied().unwrap_or_else(F::zero); n];
    }
    let powers = roots(n);
    let mut out = vec![F::zero(); powers.len()];
    fft(message, 1, powers, &mut out);
    out.truncate(n);
    out
}

// Each call evaluates the coefficients message[0], message[stride], ...
// at powers of g^stride. Split by degree modulo radix, then combine
// f(x) = sum_j x^j f_j(x^radix) in place without permuting the output.
fn fft(message: &[F], stride: usize, powers: &[B], out: &mut [F]) {
    if message.len() <= stride {
        out.fill(message[0]);
        return;
    }
    let len = out.len();
    // 65520 = 2^4 * 3^2 * 5 * 7 * 13. KoalaBear uses only radix two.
    let radix = [2, 3, 5, 7, 13]
        .into_iter()
        .find(|&r| len % r == 0)
        .expect("unsupported RS subgroup order");
    let width = len / radix;
    let active = radix.min(message.len().div_ceil(stride));
    for (digit, block) in out.chunks_exact_mut(width).take(active).enumerate() {
        fft(&message[digit * stride..], stride * radix, powers, block);
    }
    if radix == 2 {
        let (even, odd) = out.split_at_mut(width);
        for (index, (lo, hi)) in even.iter_mut().zip(odd).enumerate() {
            let odd_term = hi.mul_prime(powers[index * stride]);
            *hi = *lo - odd_term;
            *lo += odd_term;
        }
        return;
    }
    // Small odd radices only. A single butterfly fits in a stack array.
    let mut terms = [F::zero(); 13];
    for index in 0..width {
        for digit in 0..active {
            terms[digit] = out[index + digit * width];
        }
        for row in (index..len).step_by(width) {
            let x = powers[row * stride];
            let mut value = terms[active - 1];
            for &term in terms[..active - 1].iter().rev() {
                value = value.mul_prime(x) + term;
            }
            out[row] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluation_points_are_distinct() {
        for log in 0..=16 {
            if (1u128 << log) >= F::MODULUS {
                break;
            }
            let n = 1 << log;
            let p = F::MODULUS as usize;
            let order = (n..p).find(|&d| (p - 1) % d == 0).unwrap();
            let g = B::from_u64(generator(n));
            let mut x = B::one();
            for _ in 1..order {
                x *= g;
                assert_ne!(x, B::one());
            }
            assert_eq!(x * g, B::one());
        }
    }

    #[test]
    fn rs_matches_horner_on_extension_coefficients() {
        for n in [2, 4, 8, 16, 32, 64, 128, 256, 512, 2048, 32768, 65536] {
            if n as u128 >= F::MODULUS {
                break;
            }
            let message: Vec<_> = (0..n / 2)
                .map(|i| {
                    F::from_coefficients(std::array::from_fn(|j| {
                        B::from_u64(((i + 3) * (i + j + 1) + j * j) as u64)
                    }))
                })
                .collect();
            let g = F::from_u64(generator(n));
            for m in [0, 1, n / 3, n / 2] {
                let code = encode(&message[..m], n);
                assert_eq!(code.len(), n);
                let mut x = F::one();
                for (i, actual) in code.into_iter().enumerate() {
                    if n <= 256 || i % (n / 8) == 0 || i == n - 1 {
                        let expected = message[..m]
                            .iter()
                            .rev()
                            .fold(F::zero(), |value, &term| value * x + term);
                        assert_eq!(actual, expected, "n={n} m={m} index={i}");
                    }
                    x *= g;
                }
            }
        }
    }
}
