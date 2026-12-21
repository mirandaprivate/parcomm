//! Direct v11 multiplication and dot templates for the single packed relation.
//! This file is installed as a child of raw_field by prepare.py.
use super::{DotQuotient, F65521, KOALA_BEAR, PrimeField, Wire};

// Wide operations propagate bit 63 of the carry or borrow mask to the high word.
// A narrow partial sum is used only for bounded KoalaBear groups.
type Bin = (Wire, Wire); // (hi, lo)
const RADIX: u32 = 43;

impl PrimeField<'_> {
    fn k_add<const WIDE: bool>(&self, x: Bin, y: Bin) -> Bin {
        let b = self.builder;
        let (lo, carry) = b.iadd_cin_cout(x.1, y.1, self.zero);
        let hi = if WIDE {
            b.iadd_cin_cout(x.0, y.0, carry).0
        } else {
            self.zero
        };
        (hi, lo)
    }

    fn k_sub(&self, x: Bin, y: Bin) -> Bin {
        let b = self.builder;
        let (lo, borrow) = b.isub_bin_bout(x.1, y.1, self.zero);
        let hi = b.isub_bin_bout(x.0, y.0, borrow).0;
        (hi, lo)
    }

    fn k_operands(&self, limbs: &[Wire]) -> [Wire; 9] {
        let b = self.builder;
        let x: [Wire; 4] = if self.modulus == F65521 {
            std::array::from_fn(|i| b.bxor(limbs[2 * i], b.shl(limbs[2 * i + 1], RADIX)))
        } else {
            limbs.try_into().unwrap()
        };
        let s = self.add_word(x[0], x[1]);
        let t = self.add_word(x[2], x[3]);
        [
            x[0],
            x[1],
            s,
            x[2],
            x[3],
            t,
            self.add_word(x[0], x[2]),
            self.add_word(x[1], x[3]),
            self.add_word(s, t),
        ]
    }

    // Write X = A + z^2 B, with A and B linear. Compute the three
    // convolutions AC, BD and (A+B)(C+D) by evaluating the linear
    // factors at 0, infinity and 1. Interpolate only once per dot block.
    fn k_bins(&self, lhs: &[Vec<Wire>], rhs: &[Vec<Wire>]) -> [Bin; 7] {
        let products = |(x, y): (&Vec<Wire>, &Vec<Wire>)| -> [Bin; 9] {
            let x = self.k_operands(x);
            let y = self.k_operands(y);
            std::array::from_fn(|i| self.builder.imul(x[i], y[i]))
        };
        // In a KoalaBear dot, four ordinary products fit in 64 bits.
        // Only the five sum channels require two-word arithmetic throughout.
        let v: [Bin; 9] = if self.modulus == KOALA_BEAR {
            assert_eq!(lhs.len(), 16);
            let groups = lhs.chunks_exact(4).zip(rhs.chunks_exact(4));
            groups
                .map(|(x, y)| {
                    let group: [[Bin; 9]; 4] = std::array::from_fn(|j| products((&x[j], &y[j])));
                    std::array::from_fn(|i| {
                        group
                            .iter()
                            .map(|row| row[i])
                            .reduce(|a, b| {
                                if matches!(i, 0 | 1 | 3 | 4) {
                                    self.k_add::<false>(a, b)
                                } else {
                                    self.k_add::<true>(a, b)
                                }
                            })
                            .unwrap()
                    })
                })
                .reduce(|a, b| std::array::from_fn(|i| self.k_add::<true>(a[i], b[i])))
                .unwrap()
        } else {
            lhs.iter()
                .zip(rhs)
                .map(products)
                .reduce(|a, b| std::array::from_fn(|i| self.k_add::<true>(a[i], b[i])))
                .unwrap()
        };
        let cross = |sum, a, b| self.k_sub(self.k_sub(sum, a), b);
        let ac = cross(v[2], v[0], v[1]);
        let bd = cross(v[5], v[3], v[4]);
        let middle = cross(v[8], v[6], v[7]);
        [
            v[0],
            ac,
            self.k_add::<true>(v[1], cross(v[6], v[0], v[3])),
            cross(middle, ac, bd),
            self.k_add::<true>(v[3], cross(v[7], v[1], v[4])),
            bd,
            v[4],
        ]
    }

    fn k_f65521(&self, lhs: &[Vec<Wire>], rhs: &[Vec<Wire>]) -> [Wire; 8] {
        // For R=2^43 each evaluation operand is <=4*65520*(1+R) < 2^61.
        // No intermediate in the 16-term convolution reaches 2^128.
        // Before unpacking, fold z^4=17 where z=X^2. At most 16*(1+3*17)
        // products contribute to one folded bin. The outer digits fit in 42
        // bits and the middle in 43, so the folded integer fits in 128 bits.
        let b = self.builder;
        let bins = self.k_bins(lhs, rhs);
        let mut coeff = [self.zero; 8];
        for i in 0..4 {
            let (hi, lo) = if let Some(&(h, l)) = bins.get(i + 4) {
                let shifted = (b.bxor(b.shl(h, 4), b.shr(l, 60)), b.shl(l, 4));
                self.k_add::<true>(bins[i], self.k_add::<true>((h, l), shifted))
            } else {
                bins[i]
            };
            let high = b.shr(hi, 2 * RADIX - 64);
            // Reuse the digit boundaries as linear masks instead of
            // adding two bitwise ANDs for every packed coefficient.
            let middle = b.shr(lo, RADIX);
            let low = b.bxor(lo, b.shl(middle, RADIX));
            let tail = b.bxor(hi, b.shl(high, 2 * RADIX - 64));
            coeff[2 * i] = self.accumulate_word::<true>(coeff[2 * i], low);
            coeff[2 * i + 1] = b.bxor(middle, b.shl(tail, 64 - RADIX));
            if i == 3 {
                coeff[0] = self.add_word(coeff[0], self.add_word(high, b.shl(high, 4)));
            } else {
                coeff[2 * i + 2] = high;
            }
        }
        coeff
    }

    // A single KoalaBear product uses two direct length-two crosses
    // (4 more multiplies in place of two sum products). This saves six
    // word additions/borrows relative to the 9-product identity. The
    // two extra IMULs stay within the same rounded table on both models.
    fn koala_single(&self, x: &[Wire], y: &[Wire]) -> [Bin; 7] {
        let b = self.builder;
        let mul = |x, y| b.imul(x, y).1;
        let add = |x, y| self.add_word(x, y);
        let cross = |s, x, y| {
            b.isub_bin_bout(b.isub_bin_bout(s, x, self.zero).0, y, self.zero)
                .0
        };
        let u = add(x[0], x[2]);
        let v = add(x[1], x[3]);
        let w = add(y[0], y[2]);
        let t = add(y[1], y[3]);
        let a = mul(x[0], y[0]);
        let c = mul(x[1], y[1]);
        let d = mul(x[2], y[2]);
        let f = mul(x[3], y[3]);
        let ac = add(mul(x[0], y[1]), mul(x[1], y[0]));
        let bd = add(mul(x[2], y[3]), mul(x[3], y[2]));
        let even = mul(u, w);
        let odd = mul(v, t);
        let mid = cross(mul(add(u, v), add(w, t)), even, odd);
        // Interpolation modulo 2^64 is exact since each final coefficient
        // is <= 4*(p-1)^2 < 2^64, even if the sum channel wraps.
        [
            a,
            ac,
            add(c, cross(even, a, d)),
            cross(mid, ac, bd),
            add(d, cross(odd, c, f)),
            bd,
            f,
        ]
        .map(|lo| (self.zero, lo))
    }

    fn k_koala(&self, lhs: &[Vec<Wire>], rhs: &[Vec<Wire>]) -> [Wire; 7] {
        let bins = if lhs.len() == 1 {
            self.koala_single(&lhs[0], &rhs[0])
        } else {
            self.k_bins(lhs, rhs)
        };
        let b = self.builder;
        bins.map(|(hi, lo)| {
            // Split the final coefficient once. The quotient identity
            // uses 2^31 = 2^24 - 1 mod p. hi < 16, so the shift is exact.
            let top = b.bxor(b.shl(hi, 33), b.shr(lo, 31));
            let weighted = b.isub_bin_bout(b.shl(top, 24), top, self.zero).0;
            // Keep the low 31 bits with a linear projection.
            let low = b.bxor(lo, b.shl(b.shr(lo, 31), 31));
            self.add_word(low, weighted)
        })
    }

    // Constrain all four 16-bit limbs before packing. A carry at any lane
    // boundary in x + (2^16 - p) witnesses an out-of-range coefficient.
    // If all four carries are zero each addition starts with a zero carry.
    fn canonical_inputs(&self, inputs: &[Wire]) {
        if self.modulus != F65521 {
            for &x in inputs {
                self.constrain(x);
            }
            return;
        }
        let b = self.builder;
        let add = b.add_constant_64(0x000f_000f_000f_000f);
        let mask = b.add_constant_64(0x8000_8000_8000_8000);
        assert_eq!(inputs.len(), 8);
        for group in inputs.as_chunks::<4>().0 {
            for &x in group {
                b.assert_zero("16-bit input", b.shr(x, 16));
            }
            let v = b.bxor_multi(&[
                group[0],
                b.shl(group[1], 16),
                b.shl(group[2], 32),
                b.shl(group[3], 48),
            ]);
            let (_, carry) = b.iadd_cin_cout(v, add, self.zero);
            b.assert_zero("four canonical residues", b.band(carry, mask));
        }
    }

    /// Direct operation ports are private, unprojected and unconstrained.
    /// The template binds both inputs and every canonical output limb.
    pub fn constrain_karatsuba(
        &self,
        left: &[Vec<Wire>],
        right: &[Vec<Wire>],
        nr: u64,
        output: &[Wire],
    ) {
        self.k_relation::<false>(left, right, nr, output);
    }

    /// Used only by the fused relation. All limbs, including outputs, must
    /// also be constrained by the shared range table on the same wires.
    #[cfg(feature = "range-table")]
    pub fn constrain_with_range_table(
        &self, left: &[Vec<Wire>], right: &[Vec<Wire>], nr: u64, output: &[Wire],
    ) {
        self.k_relation::<true>(left, right, nr, output);
    }

    fn k_relation<const SHARED: bool>(
        &self, left: &[Vec<Wire>], right: &[Vec<Wire>], nr: u64, output: &[Wire],
    ) {
        let d = output.len();
        assert!(matches!(
            (self.modulus, d, nr),
            (F65521, 8, 17) | (KOALA_BEAR, 4, 3)
        ));
        assert!(matches!(left.len(), 1 | 16) && left.len() == right.len());
        for input in left.iter().chain(right) {
            assert_eq!(input.len(), d);
            if !SHARED { self.canonical_inputs(input); }
        }
        if !SHARED { self.canonical_inputs(output); }
        let reduce = |coeff: &[Wire], shift| {
            for (i, &residue) in output.iter().enumerate() {
                let mut x = coeff[i];
                if let Some(&upper) = coeff.get(i + d) {
                    x = self.add_word(x, self.add_word(upper, self.builder.shl(upper, shift)));
                }
                // Sum of weights per term <=120 (F65521), <=10 (KoalaBear).
                // For the latter, (p-1)^2 is divisible by 2^31, so even
                // splitting a whole bin leaves the pre-subtraction bound
                // 16*10*((2^31-1)+(((p-1)^2 >> 31)<<24)) < 2^63.
                // Both quotients fit in 32 bits. Check the hint in-circuit.
                let q = self
                    .builder
                    .call_hint(DotQuotient, &[self.modulus as usize], &[x])[0];
                self.checked_quotient::<true>(x, q, residue);
            }
        };
        if self.modulus == F65521 {
            reduce(&self.k_f65521(left, right), 4)
        } else {
            reduce(&self.k_koala(left, right), 1)
        }
    }
}
