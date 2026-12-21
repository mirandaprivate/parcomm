//! Lane-wise prime-field arithmetic over a fixed Boolean circuit.
//!
//! The bit arrays are little-endian by significance. Each word holds one bit
//! from each of 64 separate instances, so AND and XOR act lane by lane.

use binius_frontend::{CircuitBuilder, Wire};

/// Enforce `lhs * rhs + addend = quotient * 65521 + result` in every lane.
/// All five operands are canonical residues. The equality uses exact integers.
pub fn constrain_mul_add(
    builder: &CircuitBuilder,
    lhs: &[Wire; 16],
    rhs: &[Wire; 16],
    addend: &[Wire; 16],
    result: &[Wire; 16],
    quotient: &[Wire; 16],
) {
    constrain(builder, 4, lhs, rhs, addend, result, quotient);
}

/// Enforce the corresponding relation for KoalaBear with 31-bit canonical residues.
pub fn constrain_koalabear_mul_add(
    builder: &CircuitBuilder,
    lhs: &[Wire; 31],
    rhs: &[Wire; 31],
    addend: &[Wire; 31],
    result: &[Wire; 31],
    quotient: &[Wire; 31],
) {
    constrain(builder, 24, lhs, rhs, addend, result, quotient);
}

fn constrain<const WIDTH: usize>(
    builder: &CircuitBuilder,
    gap: usize,
    lhs: &[Wire; WIDTH],
    rhs: &[Wire; WIDTH],
    addend: &[Wire; WIDTH],
    result: &[Wire; WIDTH],
    quotient: &[Wire; WIDTH],
) {
    let zero = builder.add_constant_64(0);
    let one = builder.add_constant_64(u64::MAX);
    for (name, bits) in [
        ("lhs", lhs),
        ("rhs", rhs),
        ("addend", addend),
        ("result", result),
        ("quotient", quotient),
    ] {
        // For p = 2^WIDTH - 2^gap + 1, the all-ones high prefix is
        // canonical only when the low part is zero.
        let high = bits[gap..]
            .iter()
            .fold(one, |all, &bit| builder.band(all, bit));
        let low = bits[..gap]
            .iter()
            .fold(zero, |any, &bit| builder.bor(any, bit));
        builder.assert_zero(format!("canonical {name} residue"), builder.band(high, low));
    }

    // Since p = 2^WIDTH - 2^gap + 1, the integer equation is
    // lhs*rhs + addend + (quotient << gap) = (quotient << WIDTH) + quotient + result.
    // The five canonical bounds keep both sides below 2^(2*WIDTH).
    let mut left_columns = vec![Vec::new(); 2 * WIDTH + 1];
    let mut right_columns = vec![Vec::new(); 2 * WIDTH + 1];
    for (offset, &lhs_bit) in lhs.iter().enumerate() {
        for (index, &rhs_bit) in rhs.iter().enumerate() {
            left_columns[offset + index].push(builder.band(lhs_bit, rhs_bit));
        }
    }
    for index in 0..WIDTH {
        left_columns[index].push(addend[index]);
        left_columns[gap + index].push(quotient[index]);
        right_columns[index].push(quotient[index]);
        right_columns[index].push(result[index]);
        right_columns[WIDTH + index].push(quotient[index]);
    }

    let left = sum_columns(builder, left_columns, zero);
    let right = sum_columns(builder, right_columns, zero);
    for (index, (&left_bit, &right_bit)) in left.iter().zip(&right).enumerate() {
        builder.assert_eq(
            format!("modular multiply-add equality bit {index}"),
            left_bit,
            right_bit,
        );
    }
}

fn sum_columns(builder: &CircuitBuilder, mut columns: Vec<Vec<Wire>>, zero: Wire) -> Vec<Wire> {
    let width = columns.len() - 1;
    let mut bits = Vec::with_capacity(width);
    for index in 0..width {
        while columns[index].len() >= 3 {
            let column = &mut columns[index];
            let lhs = column.pop().unwrap();
            let rhs = column.pop().unwrap();
            let addend = column.pop().unwrap();
            let pair = builder.bxor(lhs, rhs);
            let sum = builder.bxor(pair, addend);
            let carry = builder.bxor(builder.band(lhs, rhs), builder.band(pair, addend));
            column.push(sum);
            columns[index + 1].push(carry);
        }
        let bit = match columns[index].as_slice() {
            [] => zero,
            [bit] => *bit,
            [lhs, rhs] => {
                let sum = builder.bxor(*lhs, *rhs);
                let carry = builder.band(*lhs, *rhs);
                columns[index + 1].push(carry);
                sum
            }
            _ => unreachable!(),
        };
        bits.push(bit);
    }
    for &overflow in &columns[width] {
        builder.assert_zero("modular multiply-add overflow", overflow);
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::Word;

    fn test_circuit<const WIDTH: usize>(
        modulus: u64,
        constrain: impl Fn(
            &CircuitBuilder,
            &[Wire; WIDTH],
            &[Wire; WIDTH],
            &[Wire; WIDTH],
            &[Wire; WIDTH],
            &[Wire; WIDTH],
        ),
    ) {
        let builder = CircuitBuilder::new();
        let [lhs, rhs, addend, result, quotient] =
            std::array::from_fn(|_| std::array::from_fn(|_| builder.add_witness()));
        constrain(&builder, &lhs, &rhs, &addend, &result, &quotient);
        let circuit = builder.build();
        assert!(circuit.constraint_system().imul_constraints.is_empty());
        let check = |tuples: &[[u64; 5]; 64]| {
            let mut filler = circuit.new_witness_filler();
            for (column, wires) in [lhs, rhs, addend, result, quotient].iter().enumerate() {
                for (index, &wire) in wires.iter().enumerate() {
                    let packed = tuples.iter().enumerate().fold(0, |word, (lane, tuple)| {
                        word | (((tuple[column] >> index) & 1) << lane)
                    });
                    filler[wire] = Word::from_u64(packed);
                }
            }
            circuit.populate_wire_witness(&mut filler).is_ok()
        };
        let mut lanes = std::array::from_fn(|lane| {
            let index = lane as u64;
            let operands = [
                (3 + index * 4783) % modulus,
                (11 + index * 337) % modulus,
                (23 + index * 147) % modulus,
            ];
            let raw = operands[0] * operands[1] + operands[2];
            [
                operands[0],
                operands[1],
                operands[2],
                raw % modulus,
                raw / modulus,
            ]
        });
        lanes[63] = [modulus - 1, modulus - 1, modulus - 1, 0, modulus - 1];
        lanes[0] = [0; 5];
        assert!(check(&lanes));
        let mut tampered = lanes;
        tampered[63][3] = 1;
        assert!(!check(&tampered));
        tampered = lanes;
        tampered[3][4] += 1;
        assert!(!check(&tampered));
        tampered = lanes;
        tampered[27] = [modulus, 1, 0, 0, 1];
        assert!(!check(&tampered));
    }

    #[test]
    fn batches_f65521_modular_multiply_add() {
        test_circuit(65_521, constrain_mul_add);
    }

    #[test]
    fn batches_koalabear_modular_multiply_add() {
        test_circuit(2_130_706_433, constrain_koalabear_mul_add);
    }
}
