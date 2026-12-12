//! Terminal TBV of a fixed-capacity private layout. The circuit never
//! iterates over a private rectangle or indexes an array by a secret.
use crate::{
    collection_eo::{Claim, Query, Term},
    field::PrimeField,
    hidden_layout::Bucket,
    model_opening::FieldShape,
    pcs_algebra::{Extension, PcsAlgebra},
};
use binius_frontend::{CircuitBuilder, Wire};

struct Tensor<'a> {
    builder: &'a CircuitBuilder,
    f: PrimeField<'a>,
    ext: PcsAlgebra<'a>,
}

impl Tensor<'_> {
    fn select(&self, condition: Wire, yes: &Extension, no: &Extension) -> Extension {
        yes.iter()
            .zip(no)
            .map(|(&x, &y)| self.builder.select(condition, x, y))
            .collect()
    }

    fn bit(&self, word: Wire, pos: usize) -> Wire {
        self.builder.shl(word, 63 - pos as u32)
    }

    /// Product of the selected low-first coordinates.
    fn monomial(&self, index: Wire, point: &[Extension]) -> Extension {
        let one = self.ext.one();
        point
            .iter()
            .enumerate()
            .fold(one.clone(), |weight, (i, x)| {
                self.ext
                    .mul(&weight, &self.select(self.bit(index, i), x, &one))
            })
    }

    /// Select the row coordinates after a secret power-of-two column width.
    /// A missing column returns zero. Coordinates outside the logical
    /// capacity can only be read on inactive factors.
    fn shifted(&self, point: &[Extension], width: Wire, len: usize) -> Vec<Extension> {
        let zero = self.ext.zero();
        (0..len)
            .map(|i| {
                (0..=len)
                    .filter_map(|j| point.get(i + j).map(|x| (j, x)))
                    .fold(zero.clone(), |acc, (j, x)| {
                        self.select(self.bit(width, j), x, &acc)
                    })
            })
            .collect()
    }

    /// Sum of monomial weights on [0,n). At bit i, the new high half
    /// contributes x_i times the previous partial sum if bit i is set.
    fn prefix(&self, point: &[Extension], n: Wire) -> Extension {
        let one = self.ext.one();
        let mut all = one.clone();
        let mut sum = self.ext.zero();
        for (i, x) in point.iter().enumerate() {
            let extended = self.f.ext_add(&all, &self.ext.mul(x, &sum));
            sum = self.select(self.bit(n, i), &extended, &sum);
            all = self.ext.mul(&all, &self.f.ext_add(&one, x));
        }
        self.select(self.bit(n, point.len()), &all, &sum)
    }

    /// Offset times the full dyadic projection. The input width is zero
    /// for a missing interval, or a single power of two otherwise.
    fn axis(&self, point: &[Extension], fold: &[Extension], start: Wire, width: Wire) -> Extension {
        let one = self.ext.one();
        let mut prod = self.monomial(start, point);
        let mut out = self.select(self.bit(width, 0), &prod, &self.ext.zero());
        for (i, (x, y)) in point.iter().zip(fold).enumerate() {
            prod = self
                .ext
                .mul(&prod, &self.f.ext_add(&one, &self.ext.mul(x, y)));
            out = self.select(self.bit(width, i + 1), &prod, &out);
        }
        out
    }
}

pub fn terminal(
    builder: &CircuitBuilder,
    field: FieldShape,
    claims: &[Claim],
    buckets: &[Bucket],
    batch: &[Extension],
    padding: &[Extension],
    mix: &Extension,
    packed: &Extension,
    binary: &[Extension],
) -> Query {
    terminal_impl::<false>(
        builder, field, claims, buckets, batch, padding, mix, packed, binary,
    )
}

/// Requires the canonical row-major tile list from hidden_layout::constrain.
/// Offsets within a matrix and the first three physical widths are uniquely
/// determined by those dyadic splits, not supplied as independent witnesses.
pub fn terminal_shared(
    builder: &CircuitBuilder,
    field: FieldShape,
    claims: &[Claim],
    buckets: &[Bucket],
    batch: &[Extension],
    padding: &[Extension],
    mix: &Extension,
    packed: &Extension,
    binary: &[Extension],
) -> Query {
    terminal_impl::<true>(
        builder, field, claims, buckets, batch, padding, mix, packed, binary,
    )
}

fn terminal_impl<const SHARE: bool>(
    builder: &CircuitBuilder,
    field: FieldShape,
    claims: &[Claim],
    buckets: &[Bucket],
    batch: &[Extension],
    padding: &[Extension],
    mix: &Extension,
    packed: &Extension,
    binary: &[Extension],
) -> Query {
    let tensor = Tensor {
        builder,
        f: PrimeField::new(builder, field.modulus),
        ext: PcsAlgebra::new(builder, field.modulus, field.degree, field.nonresidue),
    };
    let f = &tensor.f;
    let ext = &tensor.ext;
    let one = ext.one();
    let mut fold = vec![packed.clone()];
    while fold.len() < padding.len() - binary.len() {
        let last = fold.last().unwrap();
        fold.push(ext.mul(last, last));
    }
    fold.extend_from_slice(binary);
    assert_eq!(fold.len(), padding.len());
    let z: Vec<_> = fold
        .iter()
        .zip(padding)
        .map(|(x, y)| ext.mul(x, y))
        .collect();
    let mut pad = z
        .iter()
        .fold(one.clone(), |acc, x| ext.mul(&acc, &f.ext_add(&one, x)));
    let mut weights = vec![one];
    for x in batch {
        weights = weights
            .iter()
            .flat_map(|w| {
                let high = ext.mul(w, x);
                [f.ext_sub(w, &high), high]
            })
            .collect();
    }
    assert_eq!(weights.len(), claims.len());
    assert_eq!(buckets.len(), 16 * claims.len());
    let windows = SHARE.then(|| (tensor.windows(&fold), tensor.windows(&z)));
    let mut claim = ext.zero();
    let mut total = ext.zero();
    for ((item, weight), tiles) in claims.iter().zip(&weights).zip(buckets.chunks_exact(16)) {
        claim = f.ext_add(&claim, &ext.mul(weight, &item.value));
        let dim = item.col.len();
        // Dimension and logical capacity are public. The actual dimensions
        // need not fill either bound, including for inactive slots.
        let col_fold: Vec<_> = fold
            .iter()
            .cloned()
            .chain(std::iter::repeat_with(|| ext.zero()))
            .take(dim)
            .collect();
        let col_z: Vec<_> = z
            .iter()
            .cloned()
            .chain(std::iter::repeat_with(|| ext.zero()))
            .take(dim)
            .collect();
        if let Some((fold_windows, pad_windows)) = &windows {
            // Tiles are still in matrix, row, column order. Only their
            // global offsets refer to the sorted BVA. All four rows share
            // their starts across the four possible column widths.
            let rows = std::array::from_fn(|i| tiles[4 * i].rows);
            let cols = std::array::from_fn(|j| tiles[j].cols);
            let row_starts = tensor.starts(&item.row, rows);
            let col_starts = tensor.starts(&item.col, cols);
            let col_eval = tensor.projections(&item.col, &col_fold, cols, &col_starts);
            let col_valid = tensor.valid_lengths(&col_z, cols, tiles[3].physical_cols);
            for j in 0..4 {
                let row_fold = tensor.shifted(&fold, cols[j], dim);
                let row_z = tensor.shifted(&z, cols[j], dim);
                let weighted_col = ext.mul(weight, &col_eval[j]);
                let row_eval = tensor.projections(&item.row, &row_fold, rows, &row_starts);
                let row_valid = tensor.valid_lengths(&row_z, rows, tiles[12].physical_rows);
                for i in 0..4 {
                    let offset = tiles[4 * i + j].offset;
                    let projection = ext.mul(&weighted_col, &row_eval[i]);
                    let valid = ext.mul(&col_valid[j], &row_valid[i]);
                    let start = tensor.window_monomial(offset, fold_windows);
                    let pad_start = tensor.window_monomial(offset, pad_windows);
                    total = f.ext_add(&total, &ext.mul(&projection, &start));
                    pad = f.ext_sub(&pad, &ext.mul(&valid, &pad_start));
                }
            }
            continue;
        }
        for j in 0..4 {
            let col = &tiles[j];
            let row_fold = tensor.shifted(&fold, col.cols, dim);
            let row_z = tensor.shifted(&z, col.cols, dim);
            let col_eval = tensor.axis(&item.col, &col_fold, col.col_offset, col.cols);
            let weighted_col = ext.mul(weight, &col_eval);
            let col_valid = tensor.prefix(&col_z, col.physical_cols);
            for tile in tiles.iter().skip(j).step_by(4) {
                let row_eval = tensor.axis(&item.row, &row_fold, tile.row_offset, tile.rows);
                let projection = ext.mul(&weighted_col, &row_eval);
                total = f.ext_add(
                    &total,
                    &ext.mul(&projection, &tensor.monomial(tile.offset, &fold)),
                );
                // The complement of all physical rectangles is precisely
                // intra-bucket padding plus the unoccupied BVA suffix.
                let row_valid = tensor.prefix(&row_z, tile.physical_rows);
                let valid = ext.mul(&col_valid, &row_valid);
                pad = f.ext_sub(&pad, &ext.mul(&valid, &tensor.monomial(tile.offset, &z)));
            }
        }
    }
    let scale = f.ext_add(&total, &ext.mul(mix, &pad));
    // Already evaluated at the very same EO fold challenges. A constant
    // term lets the shared EO verifier enforce the terminal equality.
    Query {
        claim,
        terms: vec![Term {
            offset: 0,
            scale,
            factors: vec![],
        }],
    }
}

// Exactly four intervals per axis, as constrained in hidden_layout. All
// table indices and loop bounds used by the host are public constants.
const WINDOW: usize = 4;
impl Tensor<'_> {
    /// Width is either zero (absent) or 2^k. In the latter case return
    /// values[k], with zero for coordinates beyond the capacity.
    fn by_width(&self, values: &[Extension], width: Wire) -> Extension {
        values
            .iter()
            .enumerate()
            .fold(self.ext.zero(), |acc, (i, v)| {
                self.select(self.bit(width, i), v, &acc)
            })
    }

    /// The first three intervals peel distinct highest set bits. Before
    /// each present interval, its start is their carry-free sum. If an
    /// interval is absent its projection is zero, regardless of the start.
    fn starts(&self, point: &[Extension], widths: [Wire; 4]) -> [Extension; 4] {
        let first = self.by_width(point, widths[0]);
        let second = self.ext.mul(&first, &self.by_width(point, widths[1]));
        let third = self.ext.mul(&second, &self.by_width(point, widths[2]));
        [self.ext.one(), first, second, third]
    }

    fn products(&self, values: &[Extension]) -> Vec<Extension> {
        let one = self.ext.one();
        let mut out = vec![one.clone()];
        for x in values {
            let factor = self.f.ext_add(&one, x);
            out.push(if out.len() == 1 {
                factor
            } else {
                self.ext.mul(out.last().unwrap(), &factor)
            });
        }
        out
    }

    fn projections(
        &self,
        point: &[Extension],
        fold: &[Extension],
        widths: [Wire; 4],
        starts: &[Extension; 4],
    ) -> [Extension; 4] {
        assert_eq!(point.len(), fold.len());
        let factors: Vec<_> = point
            .iter()
            .zip(fold)
            .map(|(x, y)| self.ext.mul(x, y))
            .collect();
        let products = self.products(&factors);
        std::array::from_fn(|i| {
            let value = self.by_width(&products, widths[i]);
            if i == 0 {
                value
            } else {
                self.ext.mul(&starts[i], &value)
            }
        })
    }

    fn valid_lengths(
        &self,
        z: &[Extension],
        widths: [Wire; 4],
        last_physical: Wire,
    ) -> [Extension; 4] {
        let products = self.products(z);
        // Only the fourth interval may have been rounded up. Evaluate
        // that exact prefix, including the full-length upper bit.
        let mut sum = self.ext.zero();
        for (i, x) in z.iter().enumerate() {
            let next = if i == 0 {
                products[0].clone()
            } else {
                self.f.ext_add(&products[i], &self.ext.mul(x, &sum))
            };
            sum = self.select(self.bit(last_physical, i), &next, &sum);
        }
        [
            self.by_width(&products, widths[0]),
            self.by_width(&products, widths[1]),
            self.by_width(&products, widths[2]),
            self.select(self.bit(last_physical, z.len()), &products[z.len()], &sum),
        ]
    }

    /// Share low-bit-first tensor factors across every secret bucket
    /// offset. The final window may have fewer than WINDOW coordinates.
    fn windows(&self, point: &[Extension]) -> Vec<Vec<Extension>> {
        point
            .chunks(WINDOW)
            .map(|chunk| {
                let mut factors = vec![self.ext.one()];
                for x in chunk {
                    let n = factors.len();
                    factors.push(x.clone());
                    for i in 1..n {
                        factors.push(self.ext.mul(&factors[i], x));
                    }
                }
                factors
            })
            .collect()
    }

    fn window_monomial(&self, offset: Wire, tables: &[Vec<Extension>]) -> Extension {
        tables
            .iter()
            .enumerate()
            .map(|(window, table)| {
                let mut choices = table.clone();
                let mut pos = window * WINDOW;
                while choices.len() > 1 {
                    let bit = self.bit(offset, pos);
                    choices = choices
                        .chunks_exact(2)
                        .map(|pair| self.select(bit, &pair[1], &pair[0]))
                        .collect();
                    pos += 1;
                }
                choices.pop().unwrap()
            })
            .reduce(|x, y| self.ext.mul(&x, &y))
            .unwrap_or_else(|| self.ext.one())
    }
}
