//! One M4 instance checks 64 independent modular sums. In wire-major order
//! two adjacent instances form a single 128-bit column for each bit plane.
//! The raw inouts remain on the same committed trace as the arithmetic.
use super::*;
use crate::binding::SUM_LANES;

// Transpose 64 words into bit planes. Every exchange is constrained.
fn planes(
    b: &CircuitBuilder,
    raw: &[Wire],
    width: usize,
    shift: usize,
    projected: bool,
) -> Vec<Wire> {
    assert_eq!(raw.len(), SUM_LANES);
    let bits = width.next_power_of_two();
    // SAR(x,s) XOR SHR(x,s) is the sign bit repeated in the top s
    // positions. Cancel exactly those positions above the shifted payload,
    // including the projection mask itself. Bits width..62 must be zero.
    let k = width as u32;
    for &word in raw {
        let overflow = if projected {
            b.bxor_multi(&[b.sar(word, k), b.sar(word, k + 1), b.shr(word, k + 1)])
        } else {
            b.shr(word, k)
        };
        b.assert_zero("sum payload width", overflow);
    }
    // Only the first word needs an explicit mask. Every nonzero shift
    // discards bit 63, and the width checks prevent payload overlap.
    let mut v = Vec::with_capacity(bits);
    for i in 0..bits {
        let mut word = if projected {
            b.bxor_multi(&[raw[i], b.sar(raw[i], 1), b.shr(raw[i], 1)])
        } else {
            raw[i]
        };
        for j in (bits..SUM_LANES).step_by(bits) {
            word = b.bxor(word, b.shl(raw[i + j], j as u32));
        }
        v.push(word);
    }
    for level in (0..bits.ilog2()).rev() {
        let step = 1usize << level;
        let s = step as u32;
        let mask = b.add_constant_64(u64::MAX / ((1u64 << s) + 1));
        for block in v.chunks_exact_mut(2 * step) {
            let (left, right) = block.split_at_mut(step);
            for (x, y) in left.iter_mut().zip(right) {
                let delta = b.band(b.bxor(b.shr(*x, s), *y), mask);
                *x = b.bxor(*x, b.shl(delta, s));
                *y = b.bxor(*y, delta);
            }
        }
    }
    v.truncate(width);
    // Materialize every plane on the same hidden trace as its raw ports.
    for &plane in &v {
        b.force_commit(plane);
    }
    // Both primes have p = 2^width - 2^shift + 1. An integer of this
    // width is >= p iff its high bits are all set and its low part is nonzero.
    let low = v[..shift]
        .iter()
        .copied()
        .reduce(|x, y| b.bor(x, y))
        .unwrap();
    let high = v[shift..]
        .iter()
        .copied()
        .reduce(|x, y| b.band(x, y))
        .unwrap();
    b.assert_zero("canonical packed sum residue", b.band(low, high));
    v
}

fn carry(b: &CircuitBuilder, x: Wire, y: Wire, c: Wire) -> Wire {
    b.bxor(c, b.band(b.bxor(x, c), b.bxor(y, c)))
}

impl Operation {
    pub(super) fn packed_sums(count: usize, modulus: u64) -> Result<Self> {
        Self::sum_template(count, modulus, true)
    }

    pub(super) fn sum_template(count: usize, modulus: u64, projected: bool) -> Result<Self> {
        let (width, shift) = match modulus {
            F65521 => (16, 4),
            KOALA_BEAR => (31, 24),
            _ => anyhow::bail!("unsupported packed sum modulus"),
        };
        let b = CircuitBuilder::new();
        let raw: Vec<_> = (0..3 * SUM_LANES).map(|_| b.add_inout()).collect();
        let [x, y, z] = std::array::from_fn(|i| {
            planes(
                &b,
                &raw[i * SUM_LANES..(i + 1) * SUM_LANES],
                width,
                shift,
                projected,
            )
        });

        // For canonical inputs x+y=z+q*p with q a bit. Since p is odd,
        // parity determines q. Check every remaining bit and the overflow.
        let q = b.bxor_multi(&[x[0], y[0], z[0]]);
        let zero = b.add_constant_64(0);
        let (mut left, mut right) = (zero, zero);
        for i in 0..width {
            let term = if (modulus >> i) & 1 != 0 { q } else { zero };
            if i != 0 {
                b.assert_zero(
                    "packed modular sum",
                    b.bxor_multi(&[x[i], y[i], left, z[i], term, right]),
                );
            }
            left = carry(&b, x[i], y[i], left);
            right = carry(&b, z[i], term, right);
        }
        b.assert_eq("packed modular sum overflow", left, right);
        let mut op = Self::new(b, raw, count)?;
        // The gather and the projection describe three logical columns.
        op.group.columns = 3;
        Ok(op)
    }
}

#[cfg(all(test, feature = "outer-packed-sums"))]
mod tests {
    use super::*;
    use crate::binding::{Layout, Statement};
    use binius_field::{Field, Ghash128b as F};

    fn fixture(n: usize, p: u64) -> Vec<Word> {
        let mut v = vec![Word(0); 3 * n];
        for i in 0..n {
            let (x, y) = match i {
                0 => (0, 0),
                1 => (p - 1, 1),
                2 => (p - 1, p - 1),
                3 => (0, p - 1),
                _ => ((i as u64 * 845_291_407) % p, (i as u64 * 392_817_345) % p),
            };
            for (col, value) in [x, y, (x + y) % p].into_iter().enumerate() {
                let pad = ((i & 1) & ((i >> 1) ^ col)) as u64;
                v[col * n + i] = Word(value | (pad << 63));
            }
        }
        v
    }

    #[test]
    fn checks_all_128_lanes_and_overflow() -> Result<()> {
        for (p, width) in [(F65521, 16), (KOALA_BEAR, 31)] {
            let op = Operation::sums_mode(128, p, true)?;
            let cs = op.circuit.constraint_system();
            assert_eq!(cs.n_inout, 192);
            assert_eq!(cs.n_imul_constraints(), 0);
            let check = |ports: &[Word]| -> Result<()> {
                let table = op.populate(ports)?;
                assert_eq!(table.n_instances(), 2);
                for instance in 0..2 {
                    cs.verify(&table.instance_value_vec(instance, &cs.constants))?;
                }
                Ok(())
            };
            let valid = fixture(128, p);
            check(&valid)?;
            for lane in 0..128 {
                let mut bad = valid.clone();
                bad[256 + lane].0 ^= 1 << (lane % width);
                assert!(check(&bad).is_err(), "accepted corrupt lane {lane}");
            }
            for special in [
                [p, 0, 0],
                [0, p, 0],
                [p - 1, 1, p],
                [1 << (width - 1), 1 << (width - 1), 0],
                [1 << width, 0, 0],
                [0, 1 << 62, 0],
                [0, 0, 1 << 62],
            ] {
                let mut bad = valid.clone();
                for (col, value) in special.into_iter().enumerate() {
                    bad[128 * col] = Word(value);
                }
                assert!(check(&bad).is_err(), "accepted {special:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn committed_bit_planes_equal_the_raw_transpose() -> Result<()> {
        for (p, width, shift) in [(F65521, 16, 4), (KOALA_BEAR, 31, 24)] {
            let b = CircuitBuilder::new();
            let raw: Vec<_> = (0..64).map(|_| b.add_inout()).collect();
            let wires = planes(&b, &raw, width, shift, true);
            let op = Operation::new(b, raw, 2)?;
            let ports = fixture(128, p);
            let table = op.populate(&ports[..128])?;
            let cs = op.circuit.constraint_system();
            for instance in 0..2 {
                let mut values = table.instance_value_vec(instance, &cs.constants);
                cs.verify(&values)?;
                for (bit, &wire) in wires.iter().enumerate() {
                    let index = op.circuit.witness_index(wire);
                    let expected = (0..64).fold(0u64, |acc, i| {
                        acc | (((ports[2 * i + instance].0 >> bit) & 1) << i)
                    });
                    assert_eq!(values[index], Word(expected));
                    values[index].0 ^= 1 << 63;
                    assert!(cs.verify(&values).is_err());
                    values[index].0 ^= 1 << 63;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn preserves_original_projection_and_zero_weights_on_tails() -> Result<()> {
        let x = F::new(173);
        let challenges = [x, F::ZERO, F::ZERO];
        let groups = [Group {
            count: 2,
            columns: 1,
        }; 2];
        for n in [1usize, 3, 127, 128, 129, 255, 257, 385, 514] {
            let op = Operation::sums_mode(n, F65521, true)?;
            let stride = n.next_multiple_of(2);
            let ports = fixture(stride, F65521);
            let mut batches = Batches::full(groups).with_sum_log(8)?;
            batches.sums = Some(op.group);
            batches.projected = true;
            let statement = Statement::Collection(&[Word(0); 8]);
            let original = statement.words(Layout::Collection(batches))?;
            batches.packed_sums = true;
            let layout = Layout::Collection(batches);
            assert_ne!(original, statement.words(layout)?);
            for slot in 3..=batches.tables() {
                let (_, start, rows) = batches.range(slot);
                let table = op.populate_range(start, rows, |i| ports[i])?;
                let instances = table.n_instances();
                assert_eq!(instances, 1 << layout.instances(slot));
                let cs = op.circuit.constraint_system();
                let log_len = layout.instances(slot) + 7;
                let weights = layout.weights(slot, log_len, challenges);
                for instance in 0..instances {
                    let values = table.instance_value_vec(instance, &cs.constants);
                    cs.verify(&values)?;
                    for (port, &word) in values.inout().iter().enumerate() {
                        let col = port / 64;
                        let row = (port % 64) * instances + instance;
                        let weight = weights.get((port * instances + instance) / 2);
                        if row < rows {
                            let index = col * stride + start + row;
                            assert_eq!(word, ports[index]);
                            assert_eq!(
                                weight,
                                x.pow([(dispatch::AUX_PAIRS + 2 + index / 2) as u64])
                            );
                        } else {
                            assert_eq!(weight, F::ZERO);
                        }
                    }
                }
                let point: Vec<_> = (0..log_len).map(|i| F::new(71 + 31 * i as u128)).collect();
                let mut dense: Vec<_> = weights.iter_scalars().collect();
                for &coord in &point {
                    dense = dense
                        .chunks_exact(2)
                        .map(|v| v[0] + coord * (v[1] - v[0]))
                        .collect();
                }
                assert_eq!(dense, [layout.evaluate(slot, &challenges, &point)]);
            }
        }
        Ok(())
    }
}
