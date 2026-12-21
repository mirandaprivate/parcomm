//! The four equal-height oracles. All indices are low bit first.
//! Inactive slots, buckets and unused columns have canonical zero extensions.
use super::*;
pub(super) type Table = Vec<Vec<F>>;

#[derive(Clone, Copy)]
pub(super) struct Schema {
    pub m: usize,
    pub ell: usize,
    pub slots: usize,
}
impl From<HiddenCapacity> for Schema {
    fn from(c: HiddenCapacity) -> Self {
        Self {
            m: c.dimension_log,
            ell: c.logical_log,
            slots: c.slots,
        }
    }
}
impl Schema {
    pub fn rows(self) -> usize {
        16 * self.slots
    }
    pub fn log(self) -> usize {
        self.rows().ilog2() as usize
    }
    pub fn factors(self) -> usize {
        2 * self.m + self.ell
    }
    // S.active, multiplicities, D.tag, D.offset, D.prefix, D'.offset;
    // exact dimensions and covered-minus-one limbs. Next X, V, and xi with gathered X, compacted Z and products.
    pub fn widths(self) -> [usize; 4] {
        [
            self.dims() + 2 + 2 * self.m.div_ceil(15),
            2 * self.m,
            1,
            1 + self.factors() + self.factors().div_ceil(2),
        ]
    }
    pub fn width(self) -> usize {
        self.widths().into_iter().max().unwrap()
    }
    pub fn num_evals(self) -> usize {
        self.widths().iter().sum()
    }
    pub fn commit(self, pc: &AuxPcs, table: &Table) -> Result<AuxData> {
        // Padding is not included in the sumcheck witness. The final PCS
        // column evaluation also checks its claimed zero contribution.
        pc.commit_padded(table)
    }
    fn empty(self, which: usize) -> Table {
        vec![vec![F::zero(); self.rows()]; self.widths()[which]]
    }

    /// Injective base-p digits in the extension basis. A single prime
    /// residue would identify lengths that differ by p (e.g. 1 and 65522).
    pub(super) fn dimension(length: usize) -> F {
        let mut digits = [0u8; 16];
        let mut rest = length as u64;
        let p = B::MODULUS as u64;
        for limb in digits.chunks_exact_mut(16 / B::EXTENSION_DEGREE) {
            limb.copy_from_slice(&(rest % p).to_le_bytes()[..limb.len()]);
            rest /= p;
        }
        assert_eq!(rest, 0);
        F::from_canonical_bytes(&digits).expect("base-p digits fit in one extension element")
    }

    pub(super) fn dims(self) -> usize {
        3 + 4 * self.m + self.ell
    }

    pub(super) fn covered_len(length: usize) -> usize {
        crate::layout::intervals(length, 4)
            .into_iter()
            .map(|(_, size)| size)
            .sum()
    }

    /// Commit both the exact dimensions and the coverage target before
    /// sampling the grid challenges. Each limb fits even in F65521.
    pub fn shape(self, layout: &Layout) -> Table {
        let mut t = self.empty(0);
        t[0][..layout.shapes.len()].fill(F::one());
        let dims = self.dims();
        for (i, shape) in layout.shapes.iter().enumerate() {
            t[dims][i] = Self::dimension(shape.rows);
            t[dims + 1][i] = Self::dimension(shape.cols);
            let limbs = self.m.div_ceil(15);
            for (axis, length) in [shape.rows, shape.cols].into_iter().enumerate() {
                let covered_m1 = Self::covered_len(length) - 1;
                for k in 0..limbs {
                    t[dims + 2 + axis * limbs + k][i] =
                        F::from_u64(((covered_m1 >> (15 * k)) & 0x7fff) as u64);
                }
            }
        }
        let bits = |v: usize, k: usize| F::from_u64(((v >> k) & 1) as u64);
        for (j, b) in layout.buckets.iter().enumerate() {
            t[1][b.matrix] += F::one();
            // Reserve tag 0 for absent buckets. No dimension or BVA
            // address is interpreted as a single element of the base field.
            t[2][j] = F::from_u64((b.matrix + 1) as u64);
            for h in 0..self.m {
                t[3 + h][j] = bits(b.col_offset, h);
                t[3 + self.m + h][j] = bits(b.row_offset, h);
                t[3 + 2 * self.m + h][j] = bits(b.cols - 1, h);
                t[3 + 3 * self.m + h][j] = bits(b.rows - 1, h);
            }
            for h in 0..self.ell {
                t[3 + 4 * self.m + h][j] = bits(b.offset, h);
            }
        }
        // Exactly one distinguished inactive source for all dummy reads.
        t[1][self.slots] = F::from_u64((self.rows() - layout.buckets.len()) as u64);
        t
    }
    pub fn inputs(self, layout: &Layout, claims: &[Claim]) -> Result<(Table, Table)> {
        tbv::validate_claims(layout, claims)?;
        let mut x = self.empty(1);
        let mut v = self.empty(2);
        for (i, claim) in claims.iter().enumerate() {
            for (axis, point) in [&claim.col, &claim.row].into_iter().enumerate() {
                for (h, value) in point.iter().enumerate() {
                    x[axis * self.m + h][i] = value.field()?;
                }
            }
            v[0][i] = claim.value.field()?;
        }
        Ok((x, v))
    }

    pub fn trace(self, layout: &Layout, x: &Table, xi: &[F], y: &[F]) -> Table {
        let mut t = self.empty(3);
        let z = 1 + 2 * self.m;
        for (j, b) in layout.buckets.iter().enumerate() {
            let i = b.matrix;
            t[0][j] = xi[i];
            for h in 0..2 * self.m {
                t[1 + h][j] = x[h][i];
            }
            let cols = b.cols.ilog2() as usize;
            let rows = b.rows.ilog2() as usize;
            for h in 0..cols {
                t[z + h][j] = x[h][i];
            }
            for h in 0..rows {
                t[z + cols + h][j] = x[self.m + h][i];
            }
            let mut running = xi[i];
            for h in 0..self.factors() {
                if h < 2 * self.m {
                    let offset = if h < self.m {
                        b.col_offset
                    } else {
                        b.row_offset
                    };
                    if offset >> (h % self.m) & 1 != 0 {
                        running *= x[h][i];
                    }
                } else {
                    let k = h - 2 * self.m;
                    if k < cols + rows {
                        running *= F::one() + t[z + k][j] * y[k];
                    } else if b.offset >> k & 1 != 0 {
                        running *= y[k];
                    }
                }
                if h % 2 == 1 || h + 1 == self.factors() {
                    t[z + self.ell + h / 2][j] = running;
                }
            }
        }
        t
    }
}

#[test]
fn length_encoding_does_not_reduce_mod_p() {
    assert_ne!(
        Schema::dimension(1),
        Schema::dimension(1 + B::MODULUS as usize)
    );
    assert_eq!(Schema::dimension(0), F::zero());
}
