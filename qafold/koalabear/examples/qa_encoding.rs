//! One encoding-only measurement; setup, input generation and hashing are separate.
use mikros_qafold::{ShortBaseField, ShortFieldElement};
use mikros_qafold::qafold_short::ShortQaCode;
use parcomm_qafold_koalabear_8b::field::F;
use mikros_qafold::{ProtocolHash, Digest};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let log_n: usize = args.get(1).map_or("20", String::as_str).parse()?;
    let threads: usize = args.get(2).map_or("6", String::as_str).parse()?;
    let columns: usize = args.get(3).map_or("8", String::as_str).parse()?;
    assert!((12..=27).contains(&log_n) && columns.is_power_of_two() && columns <= 128);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let n = 1usize << log_n;
    let start = Instant::now();
    let code = ShortQaCode::<F>::sample_systematic(n, 2, [73; 32])?;
    let setup = start.elapsed().as_secs_f64();
    let mut output = vec![F::zero(); n * 2 * columns];
    for row in 0..n {
        for column in 0..columns {
            let index = column * n + row;
            let value = F::from_coefficients(std::array::from_fn(|lane| {
                let mut word = ((index as u64) << 3) + lane as u64 + 0x9e3779b97f4a7c15;
                word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
                mikros_qafold::ShortBaseField::from_u64(word ^ (word >> 31))
            }));
            output[row * columns + column] = value;
        }
    }
    let start = Instant::now();
    let profile = code.encode_base_rows_profiled(&mut output, columns)?;
    let copy = profile.copy_wht.as_secs_f64();
    let multiply = profile.multiplication_wht.as_secs_f64();
    let elapsed = start.elapsed().as_secs_f64();
    let mut hash = ProtocolHash::new();
    let mut bytes = [0u8; 16];
    for row in 0..2*n {
        for column in 0..columns {
            <F as ShortBaseField>::write_canonical_bytes(output[row * columns + column], &mut bytes)?;
            hash.update(bytes);
        }
    }
    println!("{}", serde_json::json!({"scope":"encoding only; one run; not PCS or model prover time", "layout":"row-major-butterfly-tasks", "log_column_elements":log_n,"columns":columns,"field":F::NAME,"threads":threads,
        "setup_seconds":setup,"encoding_seconds":elapsed,
        "copy_wht_seconds":copy,"multiply_wht_seconds":multiply,"stage_time_kind":"sequential elapsed stages",
        "codeword_blake3":format!("{:x}", hash.finalize())}));
    Ok(())
}
