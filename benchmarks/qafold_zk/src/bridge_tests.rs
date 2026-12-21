//! Test-only circuit probe for a proposed cross-field fingerprint.
//! It has no access to the production transcript. Public challenges and
//! exposed reference sums here are synthetic. A real bridge must keep the
//! sums private and bind both transcripts before deriving the challenge.
use anyhow::Result;
use binius_core::{Word, implicit::RowCounts};
use binius_frontend::{CircuitBuilder, Wire};
use opening_gadgets::raw_field::{F65521, KOALA_BEAR, PrimeField};

// 128 independent integer additions, bit sliced across two u64 halves.
// Each 3:2 compressor needs only one nonlinear gate per half:
// majority(x,y,z) = z XOR ((x XOR z) AND (y XOR z)).
struct Counter<'a> {
    b: &'a CircuitBuilder,
    planes: Vec<Vec<Wire>>,
}

impl<'a> Counter<'a> {
    fn new(b: &'a CircuitBuilder, bits: usize) -> Self {
        Self {
            b,
            planes: vec![vec![]; bits],
        }
    }

    fn push(&mut self, mut bit: usize, mut x: Wire) {
        let b = self.b;
        while self.planes[bit].len() == 2 {
            let y = self.planes[bit].pop().unwrap();
            let z = self.planes[bit].pop().unwrap();
            let yz = b.bxor(y, z);
            self.planes[bit].push(b.bxor(x, yz));
            x = b.bxor(z, b.band(b.bxor(x, z), yz));
            bit += 1;
        }
        self.planes[bit].push(x);
    }

    fn finish(mut self) -> Vec<Wire> {
        let b = self.b;
        let mut result = Vec::new();
        for i in 0..self.planes.len() {
            let mut row = std::mem::take(&mut self.planes[i]);
            result.push(match row.len() {
                0 => b.add_constant_64(0),
                1 => row[0],
                2 => {
                    let x = row.pop().unwrap();
                    let y = row.pop().unwrap();
                    let carry = b.band(x, y);
                    if i + 1 < self.planes.len() {
                        self.push(i + 1, carry);
                    } else {
                        b.assert_zero("no high bit", carry);
                    }
                    b.bxor(x, y)
                }
                _ => unreachable!(),
            });
        }
        result
    }
}

// Each diagonal is public. Wire shifts implement the sliding challenge
// window instead of carrying 128*L independent challenge bits into the circuit.
// R[k,i] = diag[L-1-i+k], k in 0..128.
fn window(b: &CircuitBuilder, diag: &[Wire], start: usize) -> Wire {
    let pos = start / 64;
    let shift = (start % 64) as u32;
    if shift == 0 {
        return diag[pos];
    }
    b.bxor(b.shr(diag[pos], shift), b.shl(diag[pos + 1], 64 - shift))
}

// Signed mode complements all w bits on a one instead of gating them.
// Each row is sum_i ((1-2R_i)*x_i + R_i*(2^w-1)) mod p. The public
// translation cancels in an equality check. No signed carry is needed.
fn probe(p: u64, n: usize, signed: bool) -> Result<()> {
    assert!(n > 0 && n <= 1 << 22);
    let b = CircuitBuilder::new();
    let field = PrimeField::new(&b, p);
    let width = (64 - p.leading_zeros()) as usize;
    // One guard plane for the carry-save representation. Even if every
    // bit is one, n*(2^width-1)<2^53 for the model capacities here.
    let bits = width + n.next_power_of_two().ilog2() as usize + 1;
    let diag: Vec<_> = (0..(n + 127).div_ceil(64)).map(|_| b.add_inout()).collect();
    let inputs: Vec<_> = (0..n).map(|_| b.add_witness()).collect();
    let outputs: Vec<_> = (0..128).map(|_| b.add_inout()).collect();
    let mut counters = [Counter::new(&b, bits), Counter::new(&b, bits)];
    for (i, &x) in inputs.iter().enumerate() {
        field.constrain(x);
        let start = n - 1 - i;
        let masks = [window(&b, &diag, start), window(&b, &diag, start + 64)];
        for bit in 0..width {
            let splat = b.sar(b.shl(x, 63 - bit as u32), 63);
            for (c, mask) in counters.iter_mut().zip(masks) {
                c.push(
                    bit,
                    if signed {
                        b.bxor(splat, mask)
                    } else {
                        b.band(splat, mask)
                    },
                );
            }
        }
    }
    let one = b.add_constant_64(1);
    for (half, counter) in counters.into_iter().enumerate() {
        let planes = counter.finish();
        for lane in 0..64 {
            let limbs = planes
                .iter()
                .enumerate()
                .map(|(j, &x)| b.shl(b.band(b.shr(x, lane), one), j as u32))
                .collect::<Vec<_>>();
            let sum = b.bxor_multi(&limbs);
            b.assert_eq(
                "subset sum",
                field.reduce_word(sum),
                outputs[64 * half + lane as usize],
            );
        }
    }
    let circuit = b.build();
    let cs = circuit.constraint_system();
    let [zero, and, imul, bmul] = cs.row_counts();
    assert_eq!(imul, 0);
    eprintln!(
        "BRIDGE_COST,{p},{n},{},{},{zero},{and},{imul},{bmul}",
        u8::from(signed),
        cs.n_private
    );
    let mut seed = 0x44231843bceeaa12u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Test all lanes against straightforward scalar sums. Also cover the
    // largest possible aggregate, crossing word boundaries and invalid limbs.
    for dense in [false, true] {
        let r: Vec<u64> = diag
            .iter()
            .map(|_| if dense { u64::MAX } else { random() })
            .collect();
        let xs: Vec<_> = inputs
            .iter()
            .map(|_| {
                if !dense {
                    random() % p
                } else if signed {
                    0
                } else {
                    p - 1
                }
            })
            .collect();
        let mut f = circuit.new_witness_filler();
        for (&wire, &x) in diag.iter().zip(&r) {
            f[wire] = Word(x);
        }
        for (&wire, &x) in inputs.iter().zip(&xs) {
            f[wire] = Word(x);
        }
        for (k, &wire) in outputs.iter().enumerate() {
            let exact = xs
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let t = n - 1 - i + k;
                    let bit = r[t / 64] >> (t % 64) & 1;
                    if signed {
                        if bit == 0 { x } else { (1 << width) - 1 - x }
                    } else {
                        bit * x
                    }
                })
                .sum::<u64>();
            f[wire] = Word(exact % p);
        }
        circuit.populate_wire_witness(&mut f)?;
        cs.verify(f.value_vec())?;
        let last = outputs[127];
        f[last] = Word(f[last].0 ^ 1);
        assert!(cs.verify(f.value_vec()).is_err());
        if dense {
            f[last] = Word(f[last].0 ^ 1);
            // Recompute every output to match the noncanonical input mod p.
            // The range check must still reject its alternative encoding.
            f[inputs[0]] = Word(p);
            if !signed {
                for &y in &outputs {
                    f[y] = Word((f[y].0 + 1) % p);
                }
            }
            assert!(
                circuit.populate_wire_witness(&mut f).is_err() || cs.verify(f.value_vec()).is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn bridge_projection_matches_integer_sums() -> Result<()> {
    for p in [F65521, KOALA_BEAR] {
        for n in [1, 65, 257, 1024, 2048, 4096] {
            probe(p, n, false)?;
            probe(p, n, true)?;
        }
    }
    Ok(())
}
