//! Same little-endian GF(2) wires in both layouts. All inputs here are
//! synthetic; operands and answers are public. No model or private file I/O.
mod hash;

use mikros128_adapter::{Gate, benchmark, benchmark_inlined};
use std::array::from_fn;
use std::time::Instant;

type Word = Vec<usize>;
type Lanes = [u32; 128];
const ZERO: usize = 0;
const ONE: usize = 1;

struct Circuit {
    gates: Vec<Gate>,
    values: Vec<u128>,
    pins: Vec<(usize, u128)>,
}

impl Circuit {
    fn new() -> Self {
        Self {
            gates: vec![Gate::Const(false), Gate::Const(true)],
            values: vec![0, !0],
            pins: Vec::new(),
        }
    }

    fn append(&mut self, gate: Gate, value: u128) -> usize {
        self.gates.push(gate);
        self.values.push(value);
        self.values.len() - 1
    }

    fn xor(&mut self, x: usize, y: usize) -> usize {
        if x == y {
            return ZERO;
        }
        if x == ZERO {
            return y;
        }
        if y == ZERO {
            return x;
        }
        self.append(Gate::Xor(x, y), self.values[x] ^ self.values[y])
    }

    fn and(&mut self, x: usize, y: usize) -> usize {
        if x == ZERO || y == ZERO {
            return ZERO;
        }
        if x == y || y == ONE {
            return x;
        }
        if x == ONE {
            return y;
        }
        self.append(Gate::And(x, y), self.values[x] & self.values[y])
    }

    fn xor_word(&mut self, x: &Word, y: &Word) -> Word {
        assert_eq!(x.len(), y.len());
        x.iter().zip(y).map(|(&a, &b)| self.xor(a, b)).collect()
    }

    fn constant(&self, x: u32, n: usize) -> Word {
        (0..n).map(|i| ((x >> i) & 1) as usize).collect()
    }

    fn plane(x: &Lanes, i: usize) -> u128 {
        x.iter()
            .enumerate()
            .fold(0, |bits, (j, t)| bits | (((t >> i) & 1) as u128) << j)
    }

    fn input(&mut self, x: &Lanes, n: usize) -> Word {
        assert!(x.iter().all(|&t| (t as u64) < (1u64 << n)));
        (0..n)
            .map(|i| {
                let v = Self::plane(x, i);
                let index = self.append(Gate::Input, v);
                self.pins.push((index, v));
                index
            })
            .collect()
    }

    fn output(&mut self, word: &Word, expected: &Lanes) {
        for (i, &wire) in word.iter().enumerate() {
            let v = Self::plane(expected, i);
            assert_eq!(self.values[wire], v);
            self.pins.push((wire, v));
        }
    }

    // One nonlinear row per carry, with XORs eligible for A/B substitution.
    fn full(&mut self, x: usize, y: usize, carry: usize) -> (usize, usize) {
        let t = self.xor(x, carry);
        let u = self.xor(y, carry);
        let d = self.and(t, u);
        (self.xor(t, y), self.xor(d, carry))
    }

    fn add32(&mut self, x: &Word, y: &Word) -> Word {
        assert_eq!((x.len(), y.len()), (32, 32));
        let mut carry = ZERO;
        (0..32)
            .map(|i| {
                if i == 31 {
                    let t = self.xor(x[i], y[i]);
                    return self.xor(t, carry);
                }
                let (s, h) = self.full(x[i], y[i], carry);
                carry = h;
                s
            })
            .collect()
    }

    fn require_zero(&mut self, wire: usize) {
        assert_eq!(self.values[wire], 0);
        self.pins.push((wire, 0));
    }

    // Encode x < 2^k - 2^d + 1. Only a prefix of all ones and
    // a nonzero d-bit suffix is out of range.
    fn residue(&mut self, x: &Lanes, k: usize, d: usize) -> Word {
        let w = self.input(x, k);
        let high = w[d..].iter().fold(ONE, |t, &u| self.and(t, u));
        let low_zero = w[..d].iter().fold(ONE, |t, &u| {
            let neg = self.xor(u, ONE);
            self.and(t, neg)
        });
        let low_nonzero = self.xor(low_zero, ONE);
        let invalid = self.and(high, low_nonzero);
        self.require_zero(invalid);
        w
    }

    // Exact nonnegative integer sum. Carries create new positions, never truncate.
    fn reduce_columns(&mut self, mut columns: Vec<Word>) -> Word {
        let mut out = Vec::new();
        let mut i = 0;
        while i < columns.len() {
            let mut wires = std::mem::take(&mut columns[i]);
            while wires.len() >= 2 {
                let (x, y, z) = (
                    wires.pop().unwrap(),
                    wires.pop().unwrap(),
                    wires.pop().unwrap_or(ZERO),
                );
                let (s, h) = self.full(x, y, z);
                wires.push(s);
                if h != ZERO {
                    if columns.len() == i + 1 {
                        columns.push(Vec::new());
                    }
                    columns[i + 1].push(h);
                }
            }
            out.push(wires.pop().unwrap_or(ZERO));
            i += 1;
        }
        out
    }

    fn equal(&mut self, mut x: Word, mut y: Word) {
        x.resize(x.len().max(y.len()), ZERO);
        y.resize(x.len(), ZERO);
        for (s, t) in x.into_iter().zip(y) {
            let diff = self.xor(s, t);
            self.require_zero(diff);
        }
    }
}

fn operands(seed: usize, p: u32) -> Lanes {
    from_fn(|lane| match lane {
        0 => 0,
        1 => p - 1,
        2 => {
            if seed.is_multiple_of(2) {
                p - 1
            } else {
                1
            }
        }
        _ => {
            let h = blake3::hash(&((seed * 128 + lane) as u64).to_le_bytes());
            u32::from_le_bytes(h.as_bytes()[..4].try_into().unwrap()) % p
        }
    })
}

fn modular_sum(c: &mut Circuit, k: usize, d: usize) {
    let p = (1u32 << k) - (1u32 << d) + 1;
    let (a, b) = (operands(0, p), operands(1, p));
    let x = c.residue(&a, k, d);
    let y = c.residue(&b, k, d);
    let z = c.residue(&from_fn(|i| (a[i] + b[i]) % p), k, d);
    let xy = c.xor(x[0], y[0]);
    let q = c.xor(xy, z[0]); // p odd and a+b < 2p
    let mut left = vec![Word::new(); k];
    let mut right = left.clone();
    for i in 0..k {
        left[i].extend([x[i], y[i]]);
        right[i].push(z[i]);
        if (p >> i) & 1 == 1 {
            right[i].push(q);
        }
    }
    let lhs = c.reduce_columns(left);
    let rhs = c.reduce_columns(right);
    c.equal(lhs, rhs);
}

// One extension multiplication (terms=1), or an inner product of extension
// elements. Comba columns collect partial products without early truncation.
// The relation X^degree = nr is the same one as QAFold. The quotient is an
// auxiliary *private* vector. Check T + 2^d Q = z + Q + 2^k Q over integers.
fn extension(c: &mut Circuit, k: usize, d: usize, degree: usize, nr: u32, terms: usize) {
    let p = (1u32 << k) - (1u32 << d) + 1;
    let mut totals = vec![[0u128; 128]; degree];
    let mut cols = vec![vec![Word::new(); 2 * k + nr.ilog2() as usize]; degree];
    for term in 0..terms {
        let mut side = |which: usize| {
            (0..degree)
                .map(|i| {
                    let data = operands(2 * (term * degree + i) + which, p);
                    (data, c.residue(&data, k, d))
                })
                .collect::<Vec<_>>()
        };
        let (x, y) = (side(0), side(1));
        for (i, (a, u)) in x.iter().enumerate() {
            for (j, (b, v)) in y.iter().enumerate() {
                let scale = if i + j >= degree { nr } else { 1 };
                let index = (i + j) % degree;
                for (lane, total) in totals[index].iter_mut().enumerate() {
                    *total += scale as u128 * a[lane] as u128 * b[lane] as u128;
                }
                for (l, &s) in u.iter().enumerate() {
                    for (h, &t) in v.iter().enumerate() {
                        let w = c.and(s, t);
                        // Small binomials 17 and 3 are 1 plus a power of two.
                        cols[index][l + h].push(w);
                        if scale != 1 {
                            assert!((scale - 1).is_power_of_two());
                            cols[index][l + h + scale.ilog2() as usize].push(w);
                        }
                    }
                }
            }
        }
    }
    let bits = k + (degree * terms * nr as usize).next_power_of_two().ilog2() as usize;
    for (mut lhs, values) in cols.into_iter().zip(totals) {
        let rem = from_fn(|lane| (values[lane] % p as u128) as u32);
        let z = c.residue(&rem, k, d);
        let q = values.map(|v| v / p as u128);
        assert!(q.iter().all(|v| *v < (1u128 << bits)));
        lhs.resize(lhs.len().max(bits + d), Word::new());
        let mut rhs = vec![Word::new(); bits + k];
        for (i, w) in z.into_iter().enumerate() {
            rhs[i].push(w);
        }
        for i in 0..bits {
            let packed = q
                .iter()
                .enumerate()
                .fold(0u128, |r, (lane, t)| r | ((t >> i) & 1) << lane);
            let w = c.append(Gate::Input, packed);
            lhs[i + d].push(w);
            rhs[i].push(w);
            rhs[i + k].push(w);
        }
        let x = c.reduce_columns(lhs);
        let y = c.reduce_columns(rhs);
        c.equal(x, y);
    }
}

fn main() -> Result<(), String> {
    let operation = std::env::args().nth(1).expect("expected operation name");
    let start = Instant::now();
    let mut c = Circuit::new();
    match operation.as_str() {
        "sum16" => modular_sum(&mut c, 16, 4),
        "sum31" => modular_sum(&mut c, 31, 24),
        "ext8" => extension(&mut c, 16, 4, 8, 17, 1),
        "ext4" => extension(&mut c, 31, 24, 4, 3, 1),
        "dot8" => extension(&mut c, 16, 4, 8, 17, 16),
        "dot4" => extension(&mut c, 31, 24, 4, 3, 16),
        "blake3" => hash::compression(&mut c),
        _ => return Err("unknown operation".into()),
    }
    let build_ms = start.elapsed().as_secs_f64() * 1e3;
    // Every configuration is proved once. Both receive identical wires.
    for (mode, run) in [
        (
            "explicit",
            benchmark
                as fn(&[Gate], &[u128], &[(usize, u128)]) -> Result<serde_json::Value, String>,
        ),
        ("inlined", benchmark_inlined),
    ] {
        let mut stats = run(&c.gates, &c.values, &c.pins)?;
        stats["operation"] = operation.clone().into();
        stats["mode"] = mode.into();
        stats["circuit_and_wires_ms"] = build_ms.into();
        println!("{stats}");
    }
    Ok(())
}
