//! One extra linear query on the *same* masked M4 trace authenticates all
//! step boundaries, the prescribed path schedule and both public endpoints.
//! At step j the input has coefficient x^j and the output x^(j+1).
//! Consequently the links cancel in characteristic two iff they match
//! (up to the random polynomial identity check). Distinct powers of y and z
//! separate the columns and pairs of paths. Both lanes pack injectively.
use crate::path_step::INITIAL;
use crate::paths::PublicPath;
use binius_field::{Field, FieldOps, Ghash128b as F, arch::OptimalPackedB128 as Packed};
use binius_math::FieldBuffer;

// 17 leaf steps, up to 29 parent steps and two for the salted commitment.
// Pack three 16-step blocks per pair before power-of-two padding.
const LOG_BLOCK: usize = 4;
const BLOCK: usize = 1 << LOG_BLOCK;
pub const STEPS: usize = 3 * BLOCK;
pub const COLUMNS: usize = 19;

pub fn log_instances(paths: usize) -> usize {
    (paths * STEPS).next_power_of_two().ilog2() as usize
}

fn pack(low: u64, high: u64) -> F {
    F::new(u128::from(low) | (u128::from(high) << 64))
}

fn powers<E: FieldOps>(base: &E, n: usize) -> Vec<E> {
    std::iter::successors(Some(E::one()), |v| Some(v.clone() * base))
        .take(n)
        .collect()
}

pub fn target(paths: &[PublicPath], [x, y, z]: [F; 3]) -> F {
    let y_powers = powers(&y, 11);
    let x_powers = powers(&x, STEPS + 1);
    let mut result = F::ZERO;
    for pair in paths.chunks_exact(2).rev() {
        result *= z;
        for word in 0..8 {
            let iv = u64::from(INITIAL[word]);
            let end = pack(pair[0].endpoint_word(word), pair[1].endpoint_word(word));
            result += y_powers[word] * (pack(iv, iv) + x_powers[STEPS] * end);
        }
        for (j, weight) in x_powers.iter().take(STEPS).enumerate() {
            let left = pair[0].schedule(j);
            let right = pair[1].schedule(j);
            for col in 0..3 {
                result += *weight * y_powers[8 + col] * pack(left[col], right[col]);
            }
        }
    }
    result
}

fn weights<E: FieldOps>(x: &E, y: &E) -> Vec<E> {
    let cols = powers(y, 11);
    cols[..8]
        .iter()
        .cloned()
        .chain(cols[..8].iter().map(|v| v.clone() * x))
        .chain(cols[8..].iter().cloned())
        .collect()
}

/// For each wire, one packed entry at pair*48 + step. The unused trailing
/// instances and all wires after the inout prefix have zero coefficient.
pub fn transparent(log_len: usize, pairs: usize, [x, y, z]: [F; 3]) -> FieldBuffer<Packed> {
    let mut out = FieldBuffer::zeros(log_len);
    let stride = 1 << (log_instances(2 * pairs) - 1);
    let pairs = powers(&z, pairs);
    let steps = powers(&x, STEPS);
    for (wire, factor) in weights(&x, &y).into_iter().enumerate() {
        for (j, step) in steps.iter().enumerate() {
            let coef = factor * *step;
            let offset = wire * stride + j;
            for (lane, weight) in pairs.iter().enumerate() {
                out.set(offset + lane * STEPS, coef * *weight);
            }
        }
    }
    out
}

pub(crate) fn geometric<E: FieldOps>(base: &E, point: &[E]) -> E {
    let mut power = base.clone();
    let mut product = E::one();
    for coordinate in point {
        product *= E::one() + coordinate.clone() * (power.clone() - E::one());
        power = power.clone() * power;
    }
    product
}

pub fn evaluate<E: FieldOps>(pairs: usize, [x, y, z]: &[E; 3], point: &[E]) -> E {
    let (instance, wires) = point.split_at(log_instances(2 * pairs) - 1);
    let (steps, groups) = instance.split_at(LOG_BLOCK);
    // The low four coordinates are geometric. On the remaining coordinates
    // fold only three scalars per pair, extended by zeros to the next power of two.
    let block_power = (0..LOG_BLOCK).fold(x.clone(), |p, _| p.clone() * p);
    let mut blocks = vec![E::zero(); 1 << groups.len()];
    for (k, v) in powers(z, pairs).into_iter().enumerate() {
        blocks[3 * k] = v.clone();
        blocks[3 * k + 1] = v * &block_power;
        blocks[3 * k + 2] = blocks[3 * k + 1].clone() * &block_power;
    }
    let mut len = blocks.len();
    for coordinate in groups {
        len /= 2;
        for k in 0..len {
            let lo = blocks[2 * k].clone();
            blocks[k] = lo.clone() + (blocks[2 * k + 1].clone() - lo) * coordinate;
        }
    }
    let mut wire_eval = E::zero();
    for (wire, mut coef) in weights(x, y).into_iter().enumerate() {
        for (bit, value) in wires.iter().enumerate() {
            coef *= if (wire >> bit) & 1 == 1 {
                value.clone()
            } else {
                E::one() - value
            };
        }
        wire_eval += coef;
    }
    blocks[0].clone() * geometric(x, steps) * wire_eval
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn factored_weights_equal_dense_multilinear() {
        assert_eq!(log_instances(514), 15);
        for pairs in [1, 2, 3, 4, 5, 8, 17] {
            let log_len = log_instances(2 * pairs) - 1 + 6;
            let challenges = [F::new(137), F::new(197), F::new(213)];
            let point: Vec<_> = (0..log_len).map(|i| F::new(19 + 147 * i as u128)).collect();
            let mut values: Vec<_> = transparent(log_len, pairs, challenges)
                .iter_scalars()
                .collect();
            for coordinate in &point {
                values = values
                    .chunks_exact(2)
                    .map(|two| two[0] + *coordinate * (two[1] - two[0]))
                    .collect();
            }
            assert_eq!(values, [evaluate(pairs, &challenges, &point)]);
        }
    }
}
