//! Integer residue arithmetic for QAFold verifiers in Binius64 word circuits.

#[path = "karatsuba.rs"]
mod karatsuba;

use binius_core::Word;
use binius_frontend::{CircuitBuilder, Hint, Wire};

pub const F65521: u64 = 65_521;
pub const KOALA_BEAR: u64 = 2_130_706_433;

// This hint saves repeated prime-specific folds. The circuit checks both
// bounds and the exact integer identity independently of the hint.
struct DotQuotient;

impl Hint for DotQuotient {
    const NAME: &'static str = "parcomm-qafold/folded-dot-quotient/v1";

    fn shape(&self, _: &[usize]) -> (usize, usize) {
        (1, 1)
    }

    fn execute(&self, params: &[usize], input: &[Word], output: &mut [Word]) {
        output[0] = Word::from_u64(input[0].as_u64() / params[0] as u64);
    }
}

/// Every public or witness input must be constrained once with `constrain`.
/// Arithmetic outputs are already canonical and can feed subsequent operations.
pub struct PrimeField<'a> {
    builder: &'a CircuitBuilder,
    modulus: u64,
    modulus_wire: Wire,
    zero: Wire,
    width: u32,
    weight_shift: u32,
}

impl<'a> PrimeField<'a> {
    pub fn new(builder: &'a CircuitBuilder, modulus: u64) -> Self {
        let (width, weight_shift) = match modulus {
            F65521 => (16, 4),
            KOALA_BEAR => (31, 24),
            _ => panic!("unsupported QAFold field modulus: {modulus}"),
        };
        Self {
            builder,
            modulus,
            modulus_wire: builder.add_constant_64(modulus),
            zero: builder.add_constant_64(0),
            width,
            weight_shift,
        }
    }

    pub fn constant(&self, x: u64) -> Wire {
        assert!(x < self.modulus, "noncanonical field constant");
        self.builder.add_constant_64(x)
    }

    /// MSB-boolean suited to `CircuitBuilder::assert_true` and `select`.
    pub fn lt(&self, x: Wire, upper: u64) -> Wire {
        self.builder
            .icmp_ult(x, self.builder.add_constant_64(upper))
    }

    pub fn constrain(&self, x: Wire) {
        let canonical = self.builder.icmp_ult(x, self.modulus_wire);
        self.builder
            .assert_true("canonical prime-field residue", canonical);
    }

    pub fn add(&self, x: Wire, y: Wire) -> Wire {
        let (sum, _) = self.builder.iadd_cin_cout(x, y, self.zero);
        self.subtract_modulus_if_needed(sum)
    }

    pub fn sub(&self, x: Wire, y: Wire) -> Wire {
        let (difference, borrow) = self.builder.isub_bin_bout(x, y, self.zero);
        let (corrected, _) = self
            .builder
            .iadd_cin_cout(difference, self.modulus_wire, self.zero);
        self.builder.select(borrow, corrected, difference)
    }

    pub fn mul(&self, x: Wire, y: Wire) -> Wire {
        let (high, low) = self.builder.imul(x, y);
        self.builder
            .assert_zero("prime-field product fits in a word", high);
        self.reduce_bounded(low, (self.modulus - 1).pow(2))
    }

    /// Reduce an unrestricted 64-bit integer. Used after transcript rejection sampling.
    pub fn reduce_word(&self, x: Wire) -> Wire {
        self.reduce_bounded(x, u64::MAX)
    }

    fn subtract_modulus_if_needed(&self, x: Wire) -> Wire {
        let (difference, borrow) = self.builder.isub_bin_bout(x, self.modulus_wire, self.zero);
        self.builder.select(borrow, x, difference)
    }

    fn reduce_bounded(&self, mut x: Wire, mut bound: u64) -> Wire {
        let low_mask = (1u64 << self.width) - 1;
        let weight = (1u64 << self.weight_shift) - 1;
        let mask = self.builder.add_constant_64(low_mask);
        // Both primes have p = 2^width - (2^weight_shift - 1). A fold
        // replaces x by low + weight * high. The bound covers all wires
        // from the arithmetic operation and proves the additions fit u64.
        while bound >= 2 * self.modulus {
            let high = self.builder.shr(x, self.width);
            let low = self.builder.band(x, mask);
            let shifted = self.builder.shl(high, self.weight_shift);
            let (weighted_high, _) = self.builder.isub_bin_bout(shifted, high, self.zero);
            (x, _) = self.builder.iadd_cin_cout(low, weighted_high, self.zero);
            bound = low_mask + (bound >> self.width) * weight;
        }
        self.subtract_modulus_if_needed(x)
    }

    pub fn ext_zero(&self, degree: usize) -> Vec<Wire> {
        vec![self.zero; degree]
    }

    pub fn ext_one(&self, degree: usize) -> Vec<Wire> {
        let mut one = self.ext_zero(degree);
        one[0] = self.constant(1);
        one
    }

    pub fn ext_add(&self, x: &[Wire], y: &[Wire]) -> Vec<Wire> {
        assert_eq!(x.len(), y.len());
        x.iter()
            .zip(y)
            .map(|(&lhs, &rhs)| self.add(lhs, rhs))
            .collect()
    }

    pub fn ext_sub(&self, x: &[Wire], y: &[Wire]) -> Vec<Wire> {
        assert_eq!(x.len(), y.len());
        x.iter()
            .zip(y)
            .map(|(&lhs, &rhs)| self.sub(lhs, rhs))
            .collect()
    }

    /// Multiply in the polynomial basis with `X^degree = nonresidue`.
    /// The low-degree coefficient is at index 0.
    pub fn ext_mul(&self, x: &[Wire], y: &[Wire], nonresidue: u64) -> Vec<Wire> {
        let degree = x.len();
        assert_eq!(degree, y.len());
        assert!(degree != 0);
        let nonresidue = self.constant(nonresidue);
        let mut convolution = self.ext_zero(2 * degree - 1);
        for (i, &lhs) in x.iter().enumerate() {
            for (j, &rhs) in y.iter().enumerate() {
                let k = i + j;
                convolution[k] = self.add(convolution[k], self.mul(lhs, rhs));
            }
        }
        for k in degree..convolution.len() {
            convolution[k - degree] = self.add(
                convolution[k - degree],
                self.mul(convolution[k], nonresidue),
            );
        }
        convolution.truncate(degree);
        convolution
    }

    /// Sum extension-field products with one reduction per convolution
    /// coefficient per bounded batch. Input limbs must be canonical.
    pub fn ext_dot(
        &self,
        left: &[Vec<Wire>],
        right: &[Vec<Wire>],
        degree: usize,
        nonresidue: u64,
    ) -> Vec<Wire> {
        assert_eq!(left.len(), right.len());
        assert!(degree > 0);
        let nonresidue = self.constant(nonresidue);
        let split = self.modulus == KOALA_BEAR;
        let product_bound = (self.modulus - 1).pow(2);
        let per_product_bound = if split {
            // Budget space for the shifted high sum before subtracting the
            // unshifted high sum. This also bounds the final addition.
            ((1 << self.width) - 1) + ((product_bound >> self.width) << self.weight_shift)
        } else {
            product_bound
        };
        let batch_size =
            usize::try_from(u64::MAX / per_product_bound / degree as u64).unwrap_or(usize::MAX);
        assert!(batch_size > 0);
        let mut total = self.ext_zero(degree);
        for (left, right) in left.chunks(batch_size).zip(right.chunks(batch_size)) {
            let mut low = self.ext_zero(2 * degree - 1);
            let mut high = if split {
                self.ext_zero(low.len())
            } else {
                Vec::new()
            };
            for (left, right) in left.iter().zip(right) {
                assert_eq!(left.len(), degree);
                assert_eq!(right.len(), degree);
                if !split && degree.is_multiple_of(2) {
                    self.accumulate_paired_products::<false>(left, right, &mut low);
                } else {
                    self.accumulate_products::<false>(left, right, &mut low, &mut high);
                }
            }
            // Each coefficient involves at most degree products per pair of
            // elements. batch_size was chosen so all intermediate sums fit.
            let bound = left.len() as u64 * degree as u64 * per_product_bound;
            for (index, coefficient) in low.iter_mut().enumerate() {
                if split {
                    let shift = self.builder.shl(high[index], self.weight_shift);
                    let (weighted_high, _) =
                        self.builder.isub_bin_bout(shift, high[index], self.zero);
                    *coefficient = self.add_word(*coefficient, weighted_high);
                }
                *coefficient = self.reduce_bounded(*coefficient, bound);
            }
            for k in degree..low.len() {
                low[k - degree] = self.add(low[k - degree], self.mul(low[k], nonresidue));
            }
            for (sum, coefficient) in total.iter_mut().zip(low) {
                *sum = self.add(*sum, coefficient);
            }
        }
        total
    }

    /// Dot product in the two QAFold extension fields. As in `ext_dot`,
    /// the caller must constrain all input limbs to canonical residues.
    /// Fold X^d = 2^shift + 1 before reducing the d output coefficients.
    pub fn ext_dot_folded(
        &self,
        left: &[Vec<Wire>],
        right: &[Vec<Wire>],
        degree: usize,
        nonresidue: u64,
    ) -> Vec<Wire> {
        self.folded_with_reduction::<false, false>(
            left,
            right,
            degree,
            nonresidue,
            |_, value, bound| self.reduce_bounded(value, bound),
        )
    }

    /// Check the output of a product or a 16-term dot block. As for
    /// ext_dot_folded, the caller must constrain all input limbs once.
    /// The bounds below hold for one accumulation block of either field.
    pub fn constrain_ext_dot_quotient(
        &self,
        left: &[Vec<Wire>],
        right: &[Vec<Wire>],
        nonresidue: u64,
        output: &[Wire],
    ) {
        self.constrain_quotient_block::<false>(left, right, nonresidue, output);
    }

    /// As for constrain_ext_dot_quotient, with grouped convolution sums.
    /// All input limbs must have been constrained to canonical residues.
    pub fn constrain_ext_dot_grouped(
        &self,
        left: &[Vec<Wire>],
        right: &[Vec<Wire>],
        nonresidue: u64,
        output: &[Wire],
    ) {
        self.constrain_quotient_block::<true>(left, right, nonresidue, output);
    }

    fn constrain_quotient_block<const GROUPED: bool>(
        &self,
        left: &[Vec<Wire>],
        right: &[Vec<Wire>],
        nonresidue: u64,
        output: &[Wire],
    ) {
        assert!(matches!(left.len(), 1 | 16));
        self.folded_with_reduction::<true, GROUPED>(
            left,
            right,
            output.len(),
            nonresidue,
            |k, value, bound| {
                // The bound includes the shift before the KoalaBear subtraction.
                // At 16 terms it is below 2^43 for F65521 and 2^63 for KoalaBear.
                assert!(bound / self.modulus <= u32::MAX as u64);
                let q = self
                    .builder
                    .call_hint(DotQuotient, &[self.modulus as usize], &[value])[0];
                self.check_dot_quotient(value, q, output[k]);
                output[k]
            },
        );
    }

    fn check_dot_quotient(&self, value: Wire, q: Wire, residue: Wire) {
        self.checked_quotient::<false>(value, q, residue)
    }

    fn checked_quotient<const ALREADY_CANONICAL: bool>(&self, value: Wire, q: Wire, residue: Wire) {
        let b = self.builder;
        b.assert_zero("bounded dot quotient", b.shr(q, 32));
        if !ALREADY_CANONICAL { self.constrain(residue); }
        // p = 2^width - 2^weight_shift + 1. Since q < 2^32, width <= 31,
        // and residue < p, every intermediate is in [0, 2^63). This makes
        // the word equality an integer equality, even for a dishonest hint.
        // The canonical residue and shifted quotient occupy disjoint bits.
        let packed = b.bxor(b.shl(q, self.width), residue);
        let (diff, _) = b.isub_bin_bout(packed, b.shl(q, self.weight_shift), self.zero);
        let reconstructed = self.add_word(diff, q);
        b.assert_eq("folded dot quotient and residue", reconstructed, value);
    }

    fn folded_with_reduction<const SKIP_ZERO: bool, const GROUPED: bool>(
        &self,
        left: &[Vec<Wire>],
        right: &[Vec<Wire>],
        degree: usize,
        nonresidue: u64,
        mut reduce: impl FnMut(usize, Wire, u64) -> Wire,
    ) -> Vec<Wire> {
        assert_eq!(left.len(), right.len());
        let shift = match (self.modulus, degree, nonresidue) {
            (F65521, 8, 17) => 4,
            (KOALA_BEAR, 4, 3) => 1,
            _ => panic!("unsupported folded extension field"),
        };
        let split = self.modulus == KOALA_BEAR;
        let max_residue = self.modulus - 1;
        let max_product = max_residue.pow(2);
        let product_bound = if split {
            // For KoalaBear, replace each product by lo + (2^24 - 1) hi
            // modulo p. Bound even the shifted high part before subtraction.
            ((1 << self.width) - 1) + ((max_product >> self.width) << self.weight_shift)
        } else {
            max_product
        };
        // Output k has k+1 unweighted products and d-1-k weighted products
        // per term. The maximum at k=0 bounds every partial sum and shift.
        // Reserve one canonical residue to accumulate the preceding block.
        let weight = |k: usize| (k + 1) as u64 + (degree - 1 - k) as u64 * nonresidue;
        let limit = (u64::MAX - max_residue) / weight(0) / product_bound;
        let batch_size = usize::try_from(limit).unwrap_or(usize::MAX);
        assert!(batch_size > 0);
        if SKIP_ZERO {
            assert!(
                left.len() <= batch_size,
                "quotient check needs a single block"
            );
        }
        let mut total = self.ext_zero(degree);
        for (block, (lhs, rhs)) in left
            .chunks(batch_size)
            .zip(right.chunks(batch_size))
            .enumerate()
        {
            let mut coefficients = self.ext_zero(2 * degree - 1);
            let mut high = if split {
                self.ext_zero(coefficients.len())
            } else {
                Vec::new()
            };
            assert!(lhs.iter().chain(rhs).all(|v| v.len() == degree));
            if GROUPED {
                if split {
                    self.grouped_koala(lhs, rhs, &mut coefficients, &mut high);
                } else {
                    self.grouped_f65521(lhs, rhs, &mut coefficients);
                }
            } else {
                for (x, y) in lhs.iter().zip(rhs) {
                    if split {
                        self.accumulate_products::<SKIP_ZERO>(x, y, &mut coefficients, &mut high);
                    } else {
                        self.accumulate_paired_products::<SKIP_ZERO>(x, y, &mut coefficients);
                    }
                }
            }
            for (lo, hi) in coefficients.iter_mut().zip(high) {
                let shifted = self.builder.shl(hi, self.weight_shift);
                let (weighted, _) = self.builder.isub_bin_bout(shifted, hi, self.zero);
                *lo = self.add_word(*lo, weighted);
            }
            for (k, sum) in total.iter_mut().enumerate() {
                let mut value = coefficients[k];
                if let Some(&upper) = coefficients.get(k + degree) {
                    let folded = self.add_word(upper, self.builder.shl(upper, shift));
                    value = self.add_word(value, folded);
                }
                let mut bound = lhs.len() as u64 * weight(k) * product_bound;
                if block != 0 {
                    value = self.add_word(value, *sum);
                    bound += max_residue;
                }
                *sum = reduce(k, value, bound);
            }
        }
        total
    }

    fn add_word(&self, x: Wire, y: Wire) -> Wire {
        self.builder.iadd_cin_cout(x, y, self.zero).0
    }

    fn accumulate_word<const SKIP_ZERO: bool>(&self, sum: Wire, term: Wire) -> Wire {
        // A wire identity is fixed at circuit construction. Never branch on
        // a witness value. Keep the original layout for prior transcripts.
        if SKIP_ZERO && sum == self.zero {
            term
        } else {
            self.add_word(sum, term)
        }
    }

    fn grouped_koala(
        &self,
        left: &[Vec<Wire>],
        right: &[Vec<Wire>],
        low: &mut [Wire],
        high: &mut [Wire],
    ) {
        // Four canonical products fit in a word since 4*(p-1)^2 < 2^64.
        // Moreover p-1 = 127*2^24, so (p-1)^2 is divisible by 2^31.
        // Splitting t <= 4 products together has high part <= t*((p-1)^2 >> 31)
        // and low part < 2^31. Thus the same per-product bound still covers
        // the shift, subtraction and extension fold in folded_with_reduction.
        let b = self.builder;
        let mask = b.add_constant_64((1 << self.width) - 1);
        let mut bins = vec![Vec::new(); low.len()];
        for (x, y) in left.iter().zip(right) {
            for (i, &xi) in x.iter().enumerate() {
                for (j, &yj) in y.iter().enumerate() {
                    bins[i + j].push(b.imul(xi, yj).1);
                }
            }
        }
        for (k, products) in bins.iter().enumerate() {
            for group in products.chunks(4) {
                let sum = group[1..]
                    .iter()
                    .fold(group[0], |sum, &term| self.add_word(sum, term));
                low[k] = self.accumulate_word::<true>(low[k], b.band(sum, mask));
                high[k] = self.accumulate_word::<true>(high[k], b.shr(sum, self.width));
            }
        }
    }

    fn grouped_f65521(&self, left: &[Vec<Wire>], right: &[Vec<Wire>], coefficients: &mut [Wire]) {
        // At most 4 pairs per term and 16 terms feed one packed coefficient.
        // With radix 2^39 the middle digit is <= 128*65520^2 < 2^39,
        // and the two outer digits are < 2^38. Each packed operand is
        // < 2^55, so every partial 128-bit sum is < 64*2^110 = 2^116.
        // Unpacking once per bin therefore gives the exact convolution.
        assert!(left.len() <= 16);
        let b = self.builder;
        let pack = |x: &[Wire]| -> [Wire; 4] {
            std::array::from_fn(|i| b.bxor(x[2 * i], b.shl(x[2 * i + 1], 39)))
        };
        let mut bins = [None; 7];
        for (x, y) in left.iter().zip(right) {
            let x = pack(x);
            let y = pack(y);
            for (i, &xi) in x.iter().enumerate() {
                for (j, &yj) in y.iter().enumerate() {
                    let (hi, lo) = b.imul(xi, yj);
                    let bin = &mut bins[i + j];
                    *bin = Some(match *bin {
                        None => (hi, lo),
                        Some((prev_hi, prev_lo)) => {
                            let (lo, carries) = b.iadd_cin_cout(prev_lo, lo, self.zero);
                            // The builder consumes bit 63 of the carry word.
                            let (hi, _) = b.iadd_cin_cout(prev_hi, hi, carries);
                            (hi, lo)
                        }
                    });
                }
            }
        }
        let mask = b.add_constant_64((1 << 39) - 1);
        // Middle digit spans lo[39..64] and hi[0..14].
        let high_mask = b.add_constant_64((1 << 14) - 1);
        for (k, bin) in bins.into_iter().enumerate() {
            let (hi, lo) = bin.expect("nonempty folded dot");
            let digits = [
                b.band(lo, mask),
                b.bxor(b.shr(lo, 39), b.shl(b.band(hi, high_mask), 25)),
                b.shr(hi, 14),
            ];
            for (sum, digit) in coefficients[2 * k..].iter_mut().zip(digits) {
                *sum = self.accumulate_word::<true>(*sum, digit);
            }
        }
    }

    fn accumulate_products<const SKIP_ZERO: bool>(
        &self,
        left: &[Wire],
        right: &[Wire],
        low: &mut [Wire],
        high: &mut [Wire],
    ) {
        let mask = self.builder.add_constant_64((1 << self.width) - 1);
        for (i, &left) in left.iter().enumerate() {
            for (j, &right) in right.iter().enumerate() {
                // The largest canonical product fits in a word in both
                // supported fields.
                let (_, product) = self.builder.imul(left, right);
                let k = i + j;
                if high.is_empty() {
                    low[k] = self.accumulate_word::<SKIP_ZERO>(low[k], product);
                } else {
                    low[k] =
                        self.accumulate_word::<SKIP_ZERO>(low[k], self.builder.band(product, mask));
                    high[k] = self.accumulate_word::<SKIP_ZERO>(
                        high[k],
                        self.builder.shr(product, self.width),
                    );
                }
            }
        }
    }

    /// Multiply adjacent F65521 coefficients in pairs with radix 2^33.
    /// The two middle products sum to less than 2^33, so no digit carries
    /// affect the exact integer convolution.
    fn accumulate_paired_products<const SKIP_ZERO: bool>(
        &self,
        left: &[Wire],
        right: &[Wire],
        sum: &mut [Wire],
    ) {
        let pack = |limbs: &[Wire]| {
            limbs
                .chunks_exact(2)
                .map(|pair| self.builder.bxor(pair[0], self.builder.shl(pair[1], 33)))
                .collect::<Vec<_>>()
        };
        let mask = self.builder.add_constant_64((1 << 33) - 1);
        let two_bits = self.builder.add_constant_64(3);
        let left = pack(left);
        let right = pack(right);
        for (i, &left) in left.iter().enumerate() {
            for (j, &right) in right.iter().enumerate() {
                let (high, low) = self.builder.imul(left, right);
                let middle = self.builder.bxor(
                    self.builder.shr(low, 33),
                    self.builder.shl(self.builder.band(high, two_bits), 31),
                );
                let bins = [
                    self.builder.band(low, mask),
                    middle,
                    self.builder.shr(high, 2),
                ];
                let k = 2 * (i + j);
                for (sum, product) in sum[k..k + 3].iter_mut().zip(bins) {
                    *sum = self.accumulate_word::<SKIP_ZERO>(*sum, product);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folded_dot_quotient_rejects_wrapping_and_noncanonical_advice() {
        for p in [F65521, KOALA_BEAR] {
            let builder = CircuitBuilder::new();
            let field = PrimeField::new(&builder, p);
            let value = builder.add_inout();
            let quotient = builder.add_witness();
            let output = builder.add_inout();
            field.check_dot_quotient(value, quotient, output);
            let circuit = builder.build();
            let accepts = |x, q, r| {
                let mut witness = circuit.new_witness_filler();
                witness[value] = Word::from_u64(x);
                witness[quotient] = Word::from_u64(q);
                witness[output] = Word::from_u64(r);
                circuit.populate_wire_witness(&mut witness).is_ok()
            };
            assert!(accepts(p + 1, 1, 1));
            assert!(accepts((p << 32) - 1, u32::MAX as u64, p - 1));
            assert!(!accepts(p + 1, 0, p + 1));
            assert!(!accepts(p + 1, 2, 1));
            // Newton lifting gives the inverse of the odd modulus modulo
            // 2^64. This forged q satisfies the word equation for x=1, r=0
            // and must be rejected solely by the quotient bound.
            let mut fake = 1u64;
            for _ in 0..6 {
                fake = fake.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(fake)));
            }
            assert_eq!(p.wrapping_mul(fake), 1);
            assert!(!accepts(1, fake, 0));
        }
    }

    #[test]
    fn folded_extension_dot_matches_legacy_and_integer_reference() {
        use rand08::{Rng, SeedableRng, rngs::StdRng};

        let mut rng = StdRng::seed_from_u64(0x51_f01d);
        for (modulus, degree, nonresidue) in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
            // Include both sides of KoalaBear's 52-term block boundary.
            for count in [1, 8, 16, 52, 53, 128] {
                let builder = CircuitBuilder::new();
                let field = PrimeField::new(&builder, modulus);
                let inputs = || {
                    (0..count)
                        .map(|_| {
                            (0..degree)
                                .map(|_| {
                                    let word = builder.add_witness();
                                    field.constrain(word);
                                    word
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                };
                let left = inputs();
                let right = inputs();
                let legacy = field.ext_dot(&left, &right, degree, nonresidue);
                let folded = field.ext_dot_folded(&left, &right, degree, nonresidue);
                let output: Vec<_> = (0..degree).map(|_| builder.add_inout()).collect();
                if matches!(count, 1 | 16) {
                    field.constrain_ext_dot_quotient(&left, &right, nonresidue, &output);
                    field.constrain_ext_dot_grouped(&left, &right, nonresidue, &output);
                }
                for k in 0..degree {
                    builder.assert_eq("folded dot vs legacy", folded[k], legacy[k]);
                    builder.assert_eq("folded dot vs reference", folded[k], output[k]);
                }
                let circuit = builder.build();
                for sample in [Some(0), Some(modulus - 1), None] {
                    let mut witness = circuit.new_witness_filler();
                    let mut reference = vec![0u128; degree];
                    for (x, y) in left.iter().zip(&right) {
                        for &wire in x.iter().chain(y) {
                            let value = sample.unwrap_or_else(|| rng.gen_range(0..modulus));
                            witness[wire] = Word::from_u64(value);
                        }
                        for (i, &a) in x.iter().enumerate() {
                            for (j, &b) in y.iter().enumerate() {
                                let factor = if i + j < degree { 1 } else { nonresidue };
                                reference[(i + j) % degree] += u128::from(witness[a].0)
                                    * u128::from(witness[b].0)
                                    * u128::from(factor);
                            }
                        }
                    }
                    for (&wire, value) in output.iter().zip(reference) {
                        witness[wire] = Word::from_u64((value % u128::from(modulus)) as u64);
                    }
                    circuit.populate_wire_witness(&mut witness).unwrap();
                    witness[output[0]].0 ^= 1;
                    assert!(circuit.populate_wire_witness(&mut witness).is_err());
                }
            }
        }
    }

    #[test]
    fn batched_extension_dot_matches_full_width_reference() {
        // At degree four this exceeds the KoalaBear split-sum batch limit.
        let count = 144;
        for (modulus, degree, nonresidue) in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
            let mut counts = Vec::new();
            for batched in [false, true] {
                let builder = CircuitBuilder::new();
                let field = PrimeField::new(&builder, modulus);
                let words = || {
                    (0..count)
                        .map(|_| {
                            (0..degree)
                                .map(|_| {
                                    let word = builder.add_witness();
                                    field.constrain(word);
                                    word
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                };
                let left = words();
                let right = words();
                let actual = if batched {
                    field.ext_dot(&left, &right, degree, nonresidue)
                } else {
                    left.iter()
                        .zip(&right)
                        .fold(field.ext_zero(degree), |sum, (left, right)| {
                            field.ext_add(&sum, &field.ext_mul(left, right, nonresidue))
                        })
                };
                let expected = actual
                    .iter()
                    .map(|&word| {
                        let result = builder.add_inout();
                        builder.assert_eq("extension dot reference", word, result);
                        result
                    })
                    .collect::<Vec<_>>();
                let circuit = builder.build();
                let constraints = circuit.constraint_system();
                counts.push((
                    constraints.n_and_constraints(),
                    constraints.n_imul_constraints(),
                ));
                for max_residues in [true, false] {
                    let mut reference = vec![0u128; degree];
                    let mut witness = circuit.new_witness_filler();
                    for (row, (left, right)) in left.iter().zip(&right).enumerate() {
                        let left_values = (0..degree)
                            .map(|i| {
                                if max_residues {
                                    modulus - 1
                                } else {
                                    (modulus - 1 - (row * 97 + i * 29) as u64) % modulus
                                }
                            })
                            .collect::<Vec<_>>();
                        let right_values = (0..degree)
                            .map(|j| {
                                if max_residues {
                                    modulus - 1
                                } else {
                                    (row * 131 + j * 17) as u64 % modulus
                                }
                            })
                            .collect::<Vec<_>>();
                        for (&wire, &value) in left
                            .iter()
                            .zip(&left_values)
                            .chain(right.iter().zip(&right_values))
                        {
                            witness[wire] = Word::from_u64(value);
                        }
                        for (i, &left) in left_values.iter().enumerate() {
                            for (j, &right) in right_values.iter().enumerate() {
                                let fold = if i + j < degree { 1 } else { nonresidue };
                                reference[(i + j) % degree] +=
                                    u128::from(left) * u128::from(right) * u128::from(fold);
                            }
                        }
                    }
                    for (&wire, coefficient) in expected.iter().zip(reference) {
                        witness[wire] = Word::from_u64((coefficient % u128::from(modulus)) as u64);
                    }
                    circuit.populate_wire_witness(&mut witness).unwrap();
                    if batched {
                        witness[expected[0]].0 ^= 1;
                        assert!(circuit.populate_wire_witness(&mut witness).is_err());
                        witness[expected[0]].0 ^= 1;
                        witness[left[0][0]] = Word::from_u64(modulus);
                        assert!(circuit.populate_wire_witness(&mut witness).is_err());
                    }
                }
            }
            println!(
                "p={modulus}: (AND, IMUL) legacy {:?}, batched {:?}",
                counts[0], counts[1]
            );
            assert!(counts[1].0 < counts[0].0);
            if modulus == F65521 {
                assert!(counts[1].1 < counts[0].1 / 2);
            }
        }
    }

    #[test]
    fn residue_circuits_cover_carries_and_canonicality() {
        for modulus in [F65521, KOALA_BEAR] {
            let builder = CircuitBuilder::new();
            let field = PrimeField::new(&builder, modulus);
            let x = builder.add_witness();
            let y = builder.add_witness();
            let integer = builder.add_witness();
            let out = std::array::from_fn::<_, 4, _>(|_| builder.add_inout());
            field.constrain(x);
            field.constrain(y);
            builder.assert_eq("modular add", field.add(x, y), out[0]);
            builder.assert_eq("modular subtract", field.sub(x, y), out[1]);
            builder.assert_eq("modular multiply", field.mul(x, y), out[2]);
            builder.assert_eq("word reduction", field.reduce_word(integer), out[3]);
            let circuit = builder.build();

            for (lhs, rhs, word) in [
                (modulus - 2, modulus - 1, u64::MAX),
                (0, modulus - 1, 2 * modulus + 1),
                (modulus - 1, modulus - 1, modulus - 1),
                (42, 19, modulus),
            ] {
                let mut witness = circuit.new_witness_filler();
                witness[x] = Word::from_u64(lhs);
                witness[y] = Word::from_u64(rhs);
                witness[integer] = Word::from_u64(word);
                for (wire, value) in out.into_iter().zip([
                    (lhs + rhs) % modulus,
                    (lhs + modulus - rhs) % modulus,
                    (lhs * rhs) % modulus,
                    word % modulus,
                ]) {
                    witness[wire] = Word::from_u64(value);
                }
                circuit.populate_wire_witness(&mut witness).unwrap();
                witness[x] = Word::from_u64(modulus);
                assert!(circuit.populate_wire_witness(&mut witness).is_err());
            }
        }
    }

    #[test]
    fn extension_products_wrap_in_the_native_polynomial_basis() {
        for (modulus, degree, nonresidue) in [(F65521, 8, 17), (KOALA_BEAR, 4, 3)] {
            let builder = CircuitBuilder::new();
            let field = PrimeField::new(&builder, modulus);
            let x: Vec<_> = (0..degree).map(|_| builder.add_witness()).collect();
            let y: Vec<_> = (0..degree).map(|_| builder.add_witness()).collect();
            for &wire in x.iter().chain(&y) {
                field.constrain(wire);
            }
            let expected: Vec<_> = (0..degree).map(|_| builder.add_inout()).collect();
            for (computed, &public) in field.ext_mul(&x, &y, nonresidue).into_iter().zip(&expected)
            {
                builder.assert_eq("native extension product coefficient", computed, public);
            }
            let circuit = builder.build();

            let lhs: Vec<_> = (0..degree).map(|i| modulus - 1 - i as u64).collect();
            let rhs: Vec<_> = (0..degree).map(|i| modulus - 1 - 2 * i as u64).collect();
            let mut product = vec![0u128; degree];
            for (i, &a) in lhs.iter().enumerate() {
                for (j, &b) in rhs.iter().enumerate() {
                    let d = i + j;
                    let factor = if d < degree { 1 } else { nonresidue };
                    product[d % degree] += u128::from(a) * u128::from(b) * u128::from(factor);
                }
            }

            let mut witness = circuit.new_witness_filler();
            for (&wire, value) in x.iter().zip(lhs).chain(y.iter().zip(rhs)) {
                witness[wire] = Word::from_u64(value);
            }
            for (&wire, coefficient) in expected.iter().zip(product) {
                witness[wire] = Word::from_u64((coefficient % u128::from(modulus)) as u64);
            }
            circuit.populate_wire_witness(&mut witness).unwrap();
            witness[expected[0]].0 ^= 1;
            assert!(circuit.populate_wire_witness(&mut witness).is_err());
        }
    }
}
