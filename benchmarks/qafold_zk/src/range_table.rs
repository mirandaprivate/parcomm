//! v13: one canonicality check per distinct arithmetic source.
//! The table is determined by the public constraint graph, never by the witness.
use super::*;
use binius_core::ConstraintSystem;
use binius_frontend::{CircuitBuilder, Wire};
use opening_gadgets::raw_field::PrimeField;

const LANES: usize = 64;

fn lane_width(p: u64) -> usize {
    match p {
        F65521 => 16,
        KOALA_BEAR => 32,
        _ => panic!("unsupported prime"),
    }
}

fn pack(b: &CircuitBuilder, words: &[Wire], width: usize) -> Wire {
    assert_eq!(words.len() * width, 64);
    let mut out = words[0];
    for (i, &x) in words.iter().enumerate().skip(1) {
        out = b.bxor(out, b.shl(x, (i * width) as u32));
    }
    out
}

// Every lane must be an integer in [0,p). Prove width before packing
// to rule out collisions across boundaries. A carry at a boundary in
// x+(B-p) detects x>=p. Requiring every such carry zero also ensures
// that the next lane starts with zero carry.
fn ranges(p: u64) -> Result<Operation> {
    let b = CircuitBuilder::new();
    let ports: Vec<_> = (0..LANES).map(|_| b.add_inout()).collect();
    if p == KOALA_BEAR {
        let f = PrimeField::new(&b, p);
        for &x in &ports {
            f.constrain(x);
        }
    } else {
        let width = lane_width(p);
        let zero = b.add_constant_64(0);
        let bias = b.add_constant_64(0x000f_000f_000f_000f);
        let msb = b.add_constant_64(0x8000_8000_8000_8000);
        for group in ports.chunks_exact(64 / width) {
            for &x in group {
                b.assert_zero("limb width", b.shr(x, width as u32));
            }
            let (_, carry) = b.iadd_cin_cout(pack(&b, group, width), bias, zero);
            b.assert_zero("canonical limbs", b.band(carry, msb));
        }
    }
    Operation::new(b, ports, 1)
}

// x+y=z+q*p, where q is fixed by parity because p is odd. Let B be
// 2^16 or 2^32. The correction occupies disjoint digits. Compare all 65 bits.
// Every lane error is even and strictly between -2B and 2B. If the
// lowest nonzero error were +/-B, dividing by B would give an odd
// number plus even errors. Therefore whole-word equality implies every
// lane equality. This argument REQUIRES all three canonicality checks.
fn sums(p: u64) -> Result<Operation> {
    let b = CircuitBuilder::new();
    let width = lane_width(p);
    let n = 64 / width;
    let ports: Vec<_> = (0..3 * LANES).map(|_| b.add_inout()).collect();
    let zero = b.add_constant_64(0);
    let flag = b.add_constant_64(u64::MAX / ((1u64 << width) - 1));
    let (hi, lo) = if p == F65521 { (16, 4) } else { (31, 24) };
    for pos in (0..LANES).step_by(n) {
        let [x, y, z] = [0, LANES, 2 * LANES]
            .map(|start| pack(&b, &ports[start + pos..start + pos + n], width));
        let q = b.band(flag, b.bxor_multi(&[x, y, z]));
        // p = 2^hi - 2^lo + 1. A wrapping subtraction gives q*(p-1)
        // exactly: the nonnegative result fits in 64 bits, even when
        // q<<hi loses the top flag. Its ones are disjoint from q.
        let spread = b.isub_bin_bout(b.shl(q, hi), b.shl(q, lo), zero).0;
        let correction = b.bxor(spread, q);
        let (lhs, cx) = b.iadd_cin_cout(x, y, zero);
        let (rhs, cz) = b.iadd_cin_cout(z, correction, zero);
        b.assert_eq("packed modular sums", lhs, rhs);
        if p == F65521 {
            b.assert_zero("packed high carry", b.shr(b.bxor(cx, cz), 63));
        }
        // For KoalaBear, 2*p < B so both high carries are zero.
    }
    Operation::new(b, ports, 1)
}

fn product((p, d, nr): (u64, usize, u64), terms: usize) -> Result<Operation> {
    let b = CircuitBuilder::new();
    let f = PrimeField::new(&b, p);
    let ports: Vec<_> = (0..(2 * terms + 1) * d).map(|_| b.add_inout()).collect();
    let (inputs, output) = ports.split_at(2 * terms * d);
    let (left, right): (Vec<_>, Vec<_>) = inputs
        .chunks_exact(2 * d)
        .map(|pair| (pair[..d].to_vec(), pair[d..].to_vec()))
        .unzip();
    f.constrain_with_range_table(&left, &right, nr, output);
    Operation::new(b, ports, 1)
}

type Block = (Arc<ConstraintSystem>, Arc<[ValueIndex]>);

// Keep first-use order, with no hashing and no dependency on witness data.
// Offsets form a one-to-one map on the checked segments of the control CS.
fn unique(control: &ConstraintSystem, arithmetic: &[Block]) -> Result<Vec<ValueIndex>> {
    let mut seen = vec![0u64; control.value_vec_len().div_ceil(64)];
    let mut sources = Vec::new();
    for (_, ports) in arithmetic {
        for &source in ports.iter() {
            ensure!(
                (source.index() as usize) < control.segment_len(source.segment()),
                "bad arithmetic source"
            );
            let i = control.word_offset(source);
            ensure!(i < control.value_vec_len(), "invalid wire offset");
            let mask = 1u64 << (i % 64);
            if seen[i / 64] & mask == 0 {
                seen[i / 64] |= mask;
                sources.push(source);
            }
        }
    }
    ensure!(!sources.is_empty(), "no arithmetic ports");
    Ok(sources)
}

// Install arithmetic templates and their range guard together. Take the
// union AFTER routing, so repeats and padded lanes refer to the exact same
// control values used in the arithmetic. Only the hash family is excluded.
pub(super) fn attach(
    control: &ConstraintSystem,
    params: (u64, usize, u64),
    dots: usize,
    blocks: &mut Vec<Block>,
    ops: &mut Vec<Operation>,
) -> Result<()> {
    ensure!(
        ops.len() == 3 + usize::from(dots != 0) && blocks.len() == ops.len(),
        "arithmetic families"
    );
    let mut wires = unique(control, &blocks[1..])?;
    let count = wires.len();
    wires.resize(count.next_multiple_of(LANES), wires[count - 1]);
    let mut new = vec![product(params, 1)?, sums(params.0)?];
    if dots != 0 {
        new.push(product(params, dispatch::DOT_TERMS)?);
    }
    for (i, op) in new.into_iter().enumerate() {
        ensure!(
            op.ports.len() == ops[i + 1].ports.len(),
            "incompatible direct arithmetic ports"
        );
        blocks[i + 1].0 = op.circuit.shared_constraints();
        ops[i + 1] = op;
    }
    eprintln!(
        "single_range_sources={} single_range_references={}",
        count,
        blocks[1..].iter().map(|b| b.1.len()).sum::<usize>()
    );
    let guard = ranges(params.0)?;
    blocks.push((guard.circuit.shared_constraints(), wires.into()));
    ops.push(guard);
    Ok(())
}

#[cfg(test)]
#[path = "range_tests.rs"]
mod tests;
