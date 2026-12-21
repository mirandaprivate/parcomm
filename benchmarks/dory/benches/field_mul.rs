//! Single-run BN254 Fr multiplication microbenchmark, matching the EO field.
//! Operand conversion and setup finish before timing starts.
use ark_bn254::Fr;
use ark_ff::{Field, PrimeField};
use std::{hint::black_box, time::Instant};

#[inline(never)]
fn dependent(mut value: Fr, factor: Fr, groups: u64) -> Fr {
    let factor = black_box(factor);
    for _ in 0..groups {
        value *= factor;
        value *= factor;
        value *= factor;
        value *= factor;
        value *= factor;
        value *= factor;
        value *= factor;
        value *= factor;
        value = black_box(value);
    }
    value
}

#[inline(never)]
fn independent(mut values: [Fr; 8], factors: [Fr; 8], groups: u64) -> [Fr; 8] {
    let factors = black_box(factors);
    for _ in 0..groups {
        values[0] *= factors[0];
        values[1] *= factors[1];
        values[2] *= factors[2];
        values[3] *= factors[3];
        values[4] *= factors[4];
        values[5] *= factors[5];
        values[6] *= factors[6];
        values[7] *= factors[7];
        values = black_box(values);
    }
    values
}

fn main() {
    let operations: u64 = std::env::args()
        .skip(1)
        .find(|arg| arg != "--bench")
        .map(|x| x.parse().unwrap())
        .unwrap_or(64_000_000);
    assert!(operations >= 8 && operations % 8 == 0);
    // Construct nontrivial operands at runtime to prevent constant folding.
    let factors: [Fr; 8] = std::array::from_fn(|i| {
        Fr::from_le_bytes_mod_order(&black_box([
            199u8.wrapping_add(i as u8),
            87,
            31,
            193,
            76,
            58,
            250,
            211,
            73,
            234,
            163,
            112,
            55,
            184,
            79,
            162,
            131,
            42,
            219,
            68,
            175,
            91,
            224,
            37,
            186,
            103,
            16,
            241,
            128,
            71,
            204,
            43,
        ]))
    });
    let initial: [Fr; 8] = std::array::from_fn(|i| factors[(i + 1) % 8] + Fr::from(17u64));
    black_box(dependent(initial[0], factors[0], 125_000));
    black_box(independent(initial, factors, 125_000));
    println!(
        "field=BN254_Fr modulus_bits={} field_storage_bytes={} threads=1 repetitions=1 \
         operations_per_case={operations}",
        Fr::MODULUS_BIT_SIZE,
        std::mem::size_of::<Fr>(),
    );
    println!(
        "operation=full_field_montgomery_multiplication conversions_included=false \
         loop_and_black_box_overhead_included=true"
    );
    let start = Instant::now();
    let result = dependent(black_box(initial[0]), black_box(factors[0]), operations / 8);
    let elapsed = start.elapsed().as_secs_f64();
    assert_eq!(result, initial[0] * factors[0].pow([operations]));
    println!(
        "mode=dependent_chain operations={operations} seconds={elapsed:.9} ns_per_mul={:.6} \
         million_mul_per_second={:.6} verified=true",
        elapsed * 1e9 / operations as f64,
        operations as f64 / elapsed / 1e6,
    );
    let start = Instant::now();
    let result = independent(black_box(initial), black_box(factors), operations / 8);
    let elapsed = start.elapsed().as_secs_f64();
    for i in 0..8 {
        assert_eq!(result[i], initial[i] * factors[i].pow([operations / 8]));
    }
    println!(
        "mode=eight_independent_chains operations={operations} seconds={elapsed:.9} \
         ns_per_mul={:.6} million_mul_per_second={:.6} verified=true",
        elapsed * 1e9 / operations as f64,
        operations as f64 / elapsed / 1e6,
    );
}
