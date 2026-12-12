//! Route extension products and optional component sums to repeated tables.
use binius_frontend::{CircuitBuilder, Wire};

use crate::{dispatch, raw_field};
pub use raw_field::{F65521, KOALA_BEAR};

pub struct PrimeField<'a> {
    raw: raw_field::PrimeField<'a>,
    builder: &'a CircuitBuilder,
    modulus: u64,
}

impl<'a> std::ops::Deref for PrimeField<'a> {
    type Target = raw_field::PrimeField<'a>;

    fn deref(&self) -> &Self::Target {
        &self.raw
    }
}

impl<'a> PrimeField<'a> {
    pub fn new(builder: &'a CircuitBuilder, modulus: u64) -> Self {
        Self {
            raw: raw_field::PrimeField::new(builder, modulus),
            builder,
            modulus,
        }
    }

    pub fn add(&self, x: Wire, y: Wire) -> Wire {
        dispatch::try_sum(self.builder, x, y, self.modulus, false)
            .unwrap_or_else(|| self.raw.add(x, y))
    }

    pub fn sub(&self, x: Wire, y: Wire) -> Wire {
        dispatch::try_sum(self.builder, x, y, self.modulus, true)
            .unwrap_or_else(|| self.raw.sub(x, y))
    }

    pub fn ext_add(&self, x: &[Wire], y: &[Wire]) -> Vec<Wire> {
        assert_eq!(x.len(), y.len());
        x.iter().zip(y).map(|(&u, &v)| self.add(u, v)).collect()
    }

    pub fn ext_sub(&self, x: &[Wire], y: &[Wire]) -> Vec<Wire> {
        assert_eq!(x.len(), y.len());
        x.iter().zip(y).map(|(&u, &v)| self.sub(u, v)).collect()
    }

    pub fn ext_mul(&self, x: &[Wire], y: &[Wire], nonresidue: u64) -> Vec<Wire> {
        if !dispatch::active() {
            return self.raw.ext_mul(x, y, nonresidue);
        }
        assert!(!x.is_empty() && x.len() == y.len() && nonresidue < self.modulus);
        dispatch::ext_mul(self.builder, x, y, self.modulus, nonresidue)
    }

    pub fn ext_dot(
        &self,
        left: &[Vec<Wire>],
        right: &[Vec<Wire>],
        degree: usize,
        nonresidue: u64,
    ) -> Vec<Wire> {
        if !dispatch::active() {
            return self.raw.ext_dot(left, right, degree, nonresidue);
        }
        assert_eq!(left.len(), right.len());
        assert!(degree > 0 && nonresidue < self.modulus);
        if matches!(left.len(), 128 | 256) && dispatch::dots_enabled() {
            let terms = dispatch::DOT_TERMS;
            assert!(left.len().is_multiple_of(terms));
            return left
                .chunks_exact(terms)
                .zip(right.chunks_exact(terms))
                .map(|(x, y)| {
                    dispatch::ext_dot_block(self.builder, x, y, self.modulus, degree, nonresidue)
                })
                .reduce(|sum, next| self.ext_add(&sum, &next))
                .expect("a 128- or 256-term projection has at least one dot block");
        }
        let mut sum = self.ext_zero(degree);
        for (x, y) in left.iter().zip(right) {
            assert_eq!(x.len(), degree);
            assert_eq!(y.len(), degree);
            let product = dispatch::ext_mul(self.builder, x, y, self.modulus, nonresidue);
            sum = self.ext_add(&sum, &product);
        }
        sum
    }
}
