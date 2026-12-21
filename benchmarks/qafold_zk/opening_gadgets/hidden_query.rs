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

#[cfg(feature = "packed-control-v8")]
type Control = [Wire; 2];
#[cfg(not(feature = "packed-control-v8"))]
type Control = Extension;

struct Tensor<'a> {
    builder: &'a CircuitBuilder,
    f: PrimeField<'a>,
    ext: PcsAlgebra<'a>,
    #[cfg(feature = "packed-control-v8")]
    degree: usize,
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
    fn shifted_scalar(&self, point: &[Extension], width: Wire, len: usize) -> Vec<Extension> {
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
        #[cfg(feature = "packed-control-v8")]
        degree: field.degree,
    };
    #[cfg(feature = "packed-control-v8")]
    if SHARE {
        assert!(matches!(
            (field.modulus, field.degree),
            (crate::field::F65521, 8) | (crate::field::KOALA_BEAR, 4)
        ));
    }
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
    let windows = SHARE.then(|| {
        #[cfg(feature = "packed-control-v8")]
        let points = [tensor.pack_point(&fold), tensor.pack_point(&z)];
        #[cfg(not(feature = "packed-control-v8"))]
        let points = [&fold, &z];
        (tensor.windows(&fold), tensor.windows(&z), points)
    });
    #[cfg(feature = "shared-query")]
    let table = SHARE.then(|| tensor.table(&z, claims[0].col.len()));
    #[cfg(feature = "offset-suffix")]
    let offsets = if SHARE {
        tensor.offset_plan(claims.len(), buckets[0].end, &fold, &z)
    } else {
        None
    };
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
        if let Some((fold_windows, pad_windows, points)) = &windows {
            // Tiles are still in matrix, row, column order. Only their
            // global offsets refer to the sorted BVA. All four rows share
            // their starts across the four possible column widths.
            let rows = std::array::from_fn(|i| tiles[4 * i].rows);
            let cols = std::array::from_fn(|j| tiles[j].cols);
            let row_starts = tensor.starts(&item.row, rows);
            let col_starts = tensor.starts(&item.col, cols);
            let col_eval = tensor.projections(&item.col, &col_fold, cols, &col_starts);
            #[cfg(not(feature = "shared-query"))]
            let col_valid = tensor.valid_lengths(&col_z, cols, tiles[3].physical_cols);
            #[cfg(feature = "shared-query")]
            let (table, col_valid, mut main, mut mask) = {
                let t = table.as_ref().unwrap();
                assert_eq!(dim + 1, t.unshifted.len());
                let valid =
                    tensor.valid_with_products(&col_z, cols, tiles[3].physical_cols, &t.unshifted);
                (t, valid, Vec::with_capacity(16), Vec::with_capacity(16))
            };
            for j in 0..4 {
                let row_fold = tensor.shifted(&points[0], cols[j], dim);
                let row_z = tensor.shifted(&points[1], cols[j], dim);
                let weighted_col = ext.mul(weight, &col_eval[j]);
                let row_eval = tensor.projections(&item.row, &row_fold, rows, &row_starts);
                #[cfg(not(feature = "shared-query"))]
                let row_valid = tensor.valid_lengths(&row_z, rows, tiles[12].physical_rows);
                #[cfg(feature = "shared-query")]
                let row_valid = tensor.valid_with_products(
                    &row_z,
                    rows,
                    tiles[12].physical_rows,
                    &tensor.select_prefixes(table, cols[j]),
                );
                for i in 0..4 {
                    let offset = tiles[4 * i + j].offset;
                    let projection = ext.mul(&weighted_col, &row_eval[i]);
                    let valid = ext.mul(&col_valid[j], &row_valid[i]);
                    let unfused = || {
                        [
                            tensor.window_monomial(offset, fold_windows),
                            tensor.window_monomial(offset, pad_windows),
                        ]
                    };
                    #[cfg(not(feature = "offset-suffix"))]
                    let [start, pad_start] = unfused();
                    #[cfg(feature = "offset-suffix")]
                    let [start, pad_start] = match &offsets {
                        Some(plan) => {
                            tensor.offset_pair(plan, &tiles[4 * i + j], [fold_windows, pad_windows])
                        }
                        None => unfused(),
                    };
                    #[cfg(not(feature = "shared-query"))]
                    {
                        total = f.ext_add(&total, &ext.mul(&projection, &start));
                        pad = f.ext_sub(&pad, &ext.mul(&valid, &pad_start));
                    }
                    #[cfg(feature = "shared-query")]
                    {
                        main.push((projection, start));
                        mask.push((valid, pad_start));
                    }
                }
            }
            #[cfg(feature = "shared-query")]
            {
                let dot = |terms: Vec<_>| {
                    let (x, y): (Vec<_>, Vec<_>) = terms.into_iter().unzip();
                    assert_eq!(x.len(), crate::dispatch::DOT_TERMS);
                    if crate::dispatch::dots_enabled() {
                        crate::dispatch::ext_dot_block(
                            builder,
                            &x,
                            &y,
                            field.modulus,
                            field.degree,
                            field.nonresidue,
                        )
                    } else {
                        f.ext_dot(&x, &y, field.degree, field.nonresidue)
                    }
                };
                total = f.ext_add(&total, &dot(main));
                pad = f.ext_sub(&pad, &dot(mask));
            }
            continue;
        }
        for j in 0..4 {
            let col = &tiles[j];
            let row_fold = tensor.shifted_scalar(&fold, col.cols, dim);
            let row_z = tensor.shifted_scalar(&z, col.cols, dim);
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
#[cfg(feature = "offset-suffix")]
#[path = "offset_suffix.rs"]
mod offset_suffix;
#[cfg(feature = "shared-query")]
#[path = "shared_prefix.rs"]
mod shared_prefix;
impl Tensor<'_> {
    #[cfg(not(feature = "packed-control-v8"))]
    fn shifted(&self, point: &[Control], width: Wire, len: usize) -> Vec<Extension> {
        self.shifted_scalar(point, width, len)
    }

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
            // In the polynomial basis only the constant coefficient changes.
            #[cfg(feature = "packed-control-v8")]
            let factor = {
                let mut factor = x.clone();
                factor[0] = self.f.add(one[0], x[0]);
                factor
            };
            #[cfg(not(feature = "packed-control-v8"))]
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

    #[cfg(not(feature = "shared-query"))]
    fn valid_lengths(
        &self,
        z: &[Extension],
        widths: [Wire; 4],
        last_physical: Wire,
    ) -> [Extension; 4] {
        self.valid_with_products(z, widths, last_physical, &self.products(z))
    }

    fn valid_with_products(
        &self,
        z: &[Extension],
        widths: [Wire; 4],
        last_physical: Wire,
        products: &[Extension],
    ) -> [Extension; 4] {
        assert_eq!(products.len(), z.len() + 1);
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
    fn windows(&self, point: &[Extension]) -> Vec<Vec<Control>> {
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
                #[cfg(feature = "packed-control-v8")]
                let factors = self.pack_point(&factors);
                factors
            })
            .collect()
    }

    fn window_choice(&self, offset: Wire, window: usize, table: &[Control]) -> Control {
        let mut choices = table.to_vec();
        let mut pos = window * WINDOW;
        while choices.len() > 1 {
            let bit = self.bit(offset, pos);
            choices = choices
                .chunks_exact(2)
                .map(|pair| {
                    #[cfg(feature = "packed-control-v8")]
                    let selected = self.select_packed(bit, pair[1], pair[0]);
                    #[cfg(not(feature = "packed-control-v8"))]
                    let selected = self.select(bit, &pair[1], &pair[0]);
                    selected
                })
                .collect();
            pos += 1;
        }
        choices.pop().unwrap()
    }

    fn window_monomial(&self, offset: Wire, tables: &[Vec<Control>]) -> Extension {
        tables
            .iter()
            .enumerate()
            .map(|(window, table)| {
                let chosen = self.window_choice(offset, window, table);
                #[cfg(feature = "packed-control-v8")]
                let chosen = self.unpack(chosen);
                chosen
            })
            .reduce(|x, y| self.ext.mul(&x, &y))
            .unwrap_or_else(|| self.ext.one())
    }
}

#[cfg(feature = "packed-control-v8")]
impl Tensor<'_> {
    /// Pack only unmasked, canonical field wires. Transcript::sample checks
    /// every accepted challenge against p. All other entries are constants
    /// or reduced products (the repeated product chip checks each residue).
    /// This keeps the 16- or 32-bit lanes disjoint before XOR.
    fn pack_point(&self, point: &[Extension]) -> Vec<Control> {
        let b = self.builder;
        let lanes = self.degree / 2;
        let bits = 64 / lanes;
        point
            .iter()
            .map(|x| {
                assert_eq!(x.len(), self.degree);
                std::array::from_fn(|i| {
                    let half = &x[i * lanes..(i + 1) * lanes];
                    let shifted: Vec<_> = half
                        .iter()
                        .enumerate()
                        .map(|(j, &word)| {
                            if j == 0 {
                                word
                            } else {
                                b.shl(word, (bits * j) as u32)
                            }
                        })
                        .collect();
                    b.bxor_multi(&shifted)
                })
            })
            .collect()
    }

    fn unpack(&self, x: Control) -> Extension {
        let b = self.builder;
        let lanes = self.degree / 2;
        let bits = 64 / lanes;
        let mask = b.add_constant_64((1u64 << bits) - 1);
        (0..self.degree)
            .map(|i| {
                let j = i % lanes;
                let half = x[i / lanes];
                let word = if j == 0 {
                    half
                } else {
                    b.shr(half, (bits * j) as u32)
                };
                if j + 1 == lanes {
                    word
                } else {
                    b.band(word, mask)
                }
            })
            .collect()
    }

    /// The condition's MSB becomes the binary field scalar 0 or 1.
    /// A single multiplication selects both halves, including bit 127.
    fn select_packed(&self, condition: Wire, yes: Control, no: Control) -> Control {
        let b = self.builder;
        let (lo, hi) = b.bmul(
            b.shr(condition, 63),
            b.add_constant_64(0),
            b.bxor(yes[0], no[0]),
            b.bxor(yes[1], no[1]),
        );
        [b.bxor(lo, no[0]), b.bxor(hi, no[1])]
    }

    /// hidden_layout::intervals guarantees zero or 2^k for k in 0..=len.
    /// The MSBs of the width bits thus encode k by parity. At each stage
    /// retain only the prefix reachable by all smaller strides combined.
    fn shifted(&self, point: &[Control], width: Wire, len: usize) -> Vec<Extension> {
        assert!((1..=30).contains(&len));
        let zero = [self.builder.add_constant_64(0); 2];
        let flags: Vec<_> = (0..=len).map(|i| self.bit(width, i)).collect();
        let mut values = point.to_vec();
        for stage in (0..=len.ilog2()).rev() {
            let stride = 1usize << stage;
            let bits: Vec<_> = (0..=len)
                .filter(|i| i & stride != 0)
                .map(|i| flags[i])
                .collect();
            let shift = self.builder.bxor_multi(&bits);
            values = (0..len + stride - 1)
                .map(|i| {
                    let at = |j| values.get(j).copied().unwrap_or(zero);
                    self.select_packed(shift, at(i + stride), at(i))
                })
                .collect();
        }
        // A missing interval and a singleton both encode shift zero.
        let present = self.builder.bxor_multi(&flags);
        values
            .into_iter()
            .map(|x| self.unpack(self.select_packed(present, x, zero)))
            .collect()
    }
}

#[cfg(all(test, feature = "packed-control-v8"))]
mod tests {
    use super::*;
    use crate::field::{F65521, KOALA_BEAR};
    use binius_core::Word;

    fn check_controls(field: FieldShape, dim: usize, logical: usize) {
        let builder = CircuitBuilder::new();
        let tensor = Tensor {
            builder: &builder,
            f: PrimeField::new(&builder, field.modulus),
            ext: PcsAlgebra::new(&builder, field.modulus, field.degree, field.nonresidue),
            degree: field.degree,
        };
        let input: Vec<_> = (0..logical.max(16))
            .map(|_| field.alloc_private(&builder))
            .collect();
        let width = builder.add_inout();
        let address = builder.add_inout();
        let point = tensor.pack_point(&input);
        let mut rows = tensor.shifted(&point[..logical], width, dim);
        // Test every address of a dense window and each possible short tail.
        for bits in 1..=WINDOW {
            rows.push(tensor.window_monomial(address, &[point[..1 << bits].to_vec()]));
        }
        let products = tensor.products(&input[..1]);
        assert_eq!(&products[1][1..], &input[0][1..]);
        rows.push(products[1].clone());
        let expected: Vec<Vec<_>> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&word| {
                        let target = builder.add_inout();
                        builder.assert_eq("selected coefficient", word, target);
                        target
                    })
                    .collect()
            })
            .collect();
        let circuit = builder.build();
        let cs = circuit.constraint_system();
        for trial in 0..(dim + 2).max(16) {
            let mut w = circuit.new_witness_filler();
            let value = |i: usize, j: usize| match (i + j + trial) % 5 {
                0 => field.modulus - 1,
                1 => 0,
                _ => (i as u64 * 0xace11236 + j as u64 * 0xef12345 + trial as u64) % field.modulus,
            };
            for (i, row) in input.iter().enumerate() {
                for (j, &word) in row.iter().enumerate() {
                    w[word] = Word(value(i, j));
                }
            }
            w[width] = Word(if trial > dim { 0 } else { 1 << trial });
            w[address] = Word(0xfedcba9876543210 | trial as u64);
            for (i, row) in expected.iter().enumerate() {
                for (j, &word) in row.iter().enumerate() {
                    let limb = if i < dim {
                        if trial > dim || i + trial >= logical {
                            0
                        } else {
                            value(i + trial, j)
                        }
                    } else if i < dim + WINDOW {
                        value(trial & ((1 << (i - dim + 1)) - 1), j)
                    } else {
                        (value(0, j) + u64::from(j == 0)) % field.modulus
                    };
                    w[word] = Word(limb);
                }
            }
            circuit.populate_wire_witness(&mut w).unwrap();
            cs.verify(w.value_vec()).unwrap();
            for row in [0, dim + WINDOW - 1] {
                let word = expected[row][field.degree - 1];
                w[word].0 ^= 1;
                assert!(cs.verify(w.value_vec()).is_err());
                w[word].0 ^= 1;
            }
            // Row 1 is consumed only through packing. Rebuild all internal
            // wires after flipping two bits that cancel in the packed word.
            w[input[1][0]].0 ^= 1 << (8 * field.limb_bytes);
            w[input[1][1]].0 ^= 1;
            assert!(
                circuit.populate_wire_witness(&mut w).is_err() || cs.verify(w.value_vec()).is_err()
            );
        }
    }

    #[test]
    fn packed_controls_cover_all_widths_and_both_fields() {
        for modulus in [F65521, KOALA_BEAR] {
            let field = FieldShape::for_modulus(modulus).unwrap();
            for dim in 1..=30 {
                check_controls(field, dim, 10);
            }
            for logical in [34, 37] {
                check_controls(field, 18, logical);
            }
        }
    }
}
