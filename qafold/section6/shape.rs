//! Private, reusable Section 6 shape tables for the native prover.
//!
//! This cache contains the full shape witness. Its BLAKE3 digests identify
//! the exact tables to bind to the small PCS. They are neither hiding
//! commitments nor a substitute for proving validity in the outer protocol.
//! Validate a deserialized cache against the expected statement before use.

use crate::{
    Commitment, HiddenCapacity, Result, check,
    field::{B, F, ShortBaseField, ShortFieldElement},
    layout::{Layout, intervals},
    transcript::Transcript,
};
use mikros_qafold::{Digest, ProtocolHash};
use serde::{Deserialize, Serialize};

/// One bit per row, eight rows per byte. The row count is always 16 * slots.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Bits(Vec<Vec<u8>>);

impl Bits {
    fn new(rows: usize, columns: usize) -> Self {
        Self(vec![vec![0; rows / 8]; columns])
    }

    fn bit(&self, row: usize, column: usize) -> bool {
        self.0[column][row / 8] >> (row % 8) & 1 == 1
    }

    /// Each range is written once into a zero-initialized table.
    fn write(&mut self, row: usize, start: usize, width: usize, value: usize) {
        debug_assert!(value >> width == 0);
        for bit in 0..width {
            self.0[start + bit][row / 8] |= (((value >> bit) & 1) as u8) << (row % 8);
        }
    }

    /// The selected factors encode x^n without mapping n into the base field.
    fn power(&self, row: usize, start: usize, squares: &[F]) -> F {
        let mut result = F::one();
        for (bit, &factor) in squares.iter().enumerate() {
            if self.bit(row, start + bit) {
                result = result * factor;
            }
        }
        result
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeCertificate {
    context: [u8; 32],
    s: Bits,
    d: Bits,
    derived: Bits,
}

fn row_cover(slots: usize) -> Result<usize> {
    let rows = slots.checked_mul(16).ok_or("shape row cover overflow")?;
    check(
        (rows as u128) < B::MODULUS,
        "shape multiplicity can wrap in the base field",
    )?;
    Ok(rows)
}

/// Column h of the result is the carry *out* of bit h. Include the high
/// bit so that a final endpoint of 2^ell is distinct from zero.
fn offset_carries(offset: usize, len: usize, next: usize, ell: usize) -> Result<usize> {
    let bound = 1usize << ell;
    check(
        offset < bound
            && len.is_power_of_two()
            && len <= bound
            && offset.is_multiple_of(len)
            && next <= bound,
        "unaligned or out-of-range BVA offset",
    )?;
    let mut carries = 0;
    let mut carry = 0;
    for bit in 0..=ell {
        let sum = ((offset >> bit) & 1) + ((len >> bit) & 1) + carry;
        carry = sum >> 1;
        check(
            sum == ((next >> bit) & 1) + 2 * carry,
            "invalid BVA carry chain",
        )?;
        carries |= carry << bit;
    }
    check(carry == 0, "BVA offset overflow")?;
    Ok(carries)
}

/// A four-interval axis can end before the next power of two. Its actual
/// covered length controls the grid identity. Keep exact dimensions too.
fn covered(length: usize) -> usize {
    intervals(length, 4).into_iter().map(|(_, size)| size).sum()
}

impl ShapeCertificate {
    pub fn issue(
        layout: &Layout,
        capacity: HiddenCapacity,
        statement: &Commitment,
    ) -> Result<Self> {
        let rows = row_cover(capacity.slots)?;
        check(
            statement.version == 3
                && statement.roots.len() == 1
                && statement.shapes == layout.shapes
                && layout.shapes.len() <= capacity.slots,
            "inconsistent Section 6 commitment",
        )?;
        // Reconstruct from dimensions, never trust cached descriptors, even
        // if they cover the same total area or occur in a different order.
        let mut canonical = Layout::new(&statement.shapes)?;
        capacity.constrain(&mut canonical, &statement.config)?;
        check(
            &canonical == layout && layout.buckets.len() <= rows,
            "noncanonical shape layout",
        )?;

        let m = capacity.dimension_log;
        let ell = capacity.logical_log;
        let index_bits = capacity.slots.ilog2() as usize;
        let mut binding = Transcript::new();
        binding.object(
            b"parcomm/section6/shape/context/v1",
            &(
                B::MODULUS as u64,
                B::EXTENSION_DEGREE,
                capacity.slots,
                m,
                ell,
                capacity.max_entries,
                statement.version,
                &statement.config,
                statement.parameter_digest,
                statement.roots[0],
            ),
        )?;
        let mut s = Bits::new(rows, 2 + 4 * (m + 1));
        let mut d = Bits::new(rows, 2 + 4 * m + index_bits);
        let mut derived = Bits::new(rows, ell + 2 * m + 2 * (ell + 1));

        // S = active, last, exact rows/cols, covered rows/cols. The extra
        // high bit represents a dimension equal to 2^m without truncation.
        for (row, shape) in layout.shapes.iter().enumerate() {
            s.write(row, 0, 1, 1);
            s.write(row, 1, 1, usize::from(row + 1 == layout.shapes.len()));
            for (axis, length) in [
                shape.rows,
                shape.cols,
                covered(shape.rows),
                covered(shape.cols),
            ]
            .into_iter()
            .enumerate()
            {
                s.write(row, 2 + axis * (m + 1), m + 1, length);
            }
        }
        for (row, tile) in layout.buckets.iter().enumerate() {
            check(
                tile.row_offset.is_multiple_of(tile.rows)
                    && tile.col_offset.is_multiple_of(tile.cols),
                "unaligned source tile",
            )?;
            let next = layout
                .buckets
                .get(row + 1)
                .map_or(layout.active, |tile| tile.offset);
            let carries = offset_carries(tile.offset, tile.len(), next, ell)?;
            // D = active, last, eta (column, row, source), Z (column, row).
            // Low-coordinate-first order agrees with the native TBV.
            d.write(row, 0, 1, 1);
            d.write(row, 1, 1, usize::from(row + 1 == layout.buckets.len()));
            d.write(row, 2, m, tile.col_offset);
            d.write(row, 2 + m, m, tile.row_offset);
            d.write(row, 2 + 2 * m, index_bits, tile.matrix);
            d.write(row, 2 + 2 * m + index_bits, m, tile.cols - 1);
            d.write(row, 2 + 3 * m + index_bits, m, tile.rows - 1);
            // D' = eta', Z', one-hot length, carry out. For a power of two
            // the bit pattern of length - 1 is precisely the prefix mask.
            derived.write(row, 0, ell, tile.offset);
            derived.write(row, ell, 2 * m, tile.len() - 1);
            derived.write(row, ell + 2 * m, ell + 1, tile.len());
            derived.write(row, ell + 2 * m + ell + 1, ell + 1, carries);
        }
        let cert = Self {
            context: binding.state(),
            s,
            d,
            derived,
        };
        cert.check_coverage(layout, m)?;
        Ok(cert)
    }

    /// Native import check. Use the expected commitment from the caller,
    /// independently of the serialized cache.
    pub fn verify(
        &self,
        layout: &Layout,
        capacity: HiddenCapacity,
        statement: &Commitment,
    ) -> Result<()> {
        check(
            self == &Self::issue(layout, capacity, statement)?,
            "shape certificate mismatch",
        )
    }

    pub fn table_widths(&self) -> [usize; 3] {
        [self.s.0.len(), self.d.0.len(), self.derived.0.len()]
    }

    /// Field columns in S, D, D' order. Every inactive row is zero.
    pub fn columns(&self) -> Vec<Vec<F>> {
        [&self.s, &self.d, &self.derived]
            .into_iter()
            .flat_map(|table| &table.0)
            .map(|column| {
                column
                    .iter()
                    .flat_map(|&byte| {
                        (0..8).map(move |bit| {
                            if byte >> bit & 1 == 1 {
                                F::one()
                            } else {
                                F::zero()
                            }
                        })
                    })
                    .collect()
            })
            .collect()
    }

    pub fn table_digests(&self) -> [[u8; 32]; 3] {
        let mut result = [[0; 32]; 3];
        for (idx, table) in [&self.s, &self.d, &self.derived].into_iter().enumerate() {
            let mut h = ProtocolHash::new();
            h.update(b"parcomm/section6/shape/table/v1");
            h.update(self.context);
            h.update([idx as u8]);
            h.update((table.0.len() as u64).to_le_bytes());
            for column in &table.0 {
                h.update((column.len() as u64).to_le_bytes());
                h.update(column);
            }
            result[idx] = h.finalize().into();
        }
        result
    }

    /// Internal, deterministic context. Do not expose this unsalted digest.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = ProtocolHash::new();
        h.update(b"parcomm/section6/shape/binding/v1");
        for table in self.table_digests() {
            h.update(table);
        }
        h.finalize().into()
    }

    fn check_coverage(&self, layout: &Layout, m: usize) -> Result<()> {
        let mut transcript = Transcript::new();
        transcript.bytes(b"parcomm/section6/shape/grid/v1", &self.digest());
        let mut squares = |label: &[u8]| {
            let mut x = transcript.nonzero(label);
            while x == F::one() {
                x = transcript.nonzero(label);
            }
            (0..=m)
                .map(|_| {
                    let old = x;
                    x = x * x;
                    old
                })
                .collect::<Vec<_>>()
        };
        let theta = squares(b"rows");
        let phi = squares(b"cols");
        // Evaluate each matrix separately, with the geometric-series
        // denominators cleared. Canonical layout equality is also enforced.
        let mut areas = vec![F::zero(); layout.shapes.len()];
        for (row, tile) in layout.buckets.iter().enumerate() {
            let left = self.d.power(row, 2 + m, &theta[..m])
                * (F::one() - theta[tile.rows.ilog2() as usize]);
            let right =
                self.d.power(row, 2, &phi[..m]) * (F::one() - phi[tile.cols.ilog2() as usize]);
            areas[tile.matrix] += left * right;
        }
        for (row, actual) in areas.into_iter().enumerate() {
            let rows = self.s.power(row, 2 + 2 * (m + 1), &theta);
            let cols = self.s.power(row, 2 + 3 * (m + 1), &phi);
            check(
                actual == (F::one() - rows) * (F::one() - cols),
                "shape grid coverage mismatch",
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, layout::Shape};

    fn fixture() -> (Layout, HiddenCapacity, Commitment) {
        let shapes = vec![Shape { rows: 47, cols: 3 }, Shape { rows: 64, cols: 4 }];
        let layout = Layout::new(&shapes).unwrap();
        let capacity = HiddenCapacity {
            slots: 2,
            dimension_log: 6,
            logical_log: 10,
            max_entries: 900,
        };
        let statement = Commitment {
            version: 3,
            config: Config::default(),
            shapes,
            parameter_digest: [1; 32],
            roots: vec![[2; 32]],
        };
        (layout, capacity, statement)
    }

    #[test]
    fn private_cache_round_trip_and_column_order() -> Result<()> {
        let (layout, capacity, statement) = fixture();
        let cert = ShapeCertificate::issue(&layout, capacity, &statement)?;
        let cache = serde_json::to_vec(&cert)?;
        let restored = serde_json::from_slice::<ShapeCertificate>(&cache)?;
        restored.verify(&layout, capacity, &statement)?;
        assert_eq!(cert.digest(), restored.digest());
        let columns = restored.columns();
        let [s, d, derived] = restored.table_widths();
        assert_eq!([s, d, derived], [30, 27, 44]);
        assert_eq!(columns.len(), s + d + derived);
        assert!(columns.iter().all(|col| col.len() == 32));
        assert!(
            columns
                .iter()
                .flatten()
                .all(|&x| x == F::zero() || x == F::one())
        );
        let read = |row: usize, start: usize, width: usize| {
            (0..width)
                .map(|bit| usize::from(columns[start + bit][row] == F::one()) << bit)
                .sum::<usize>()
        };
        assert_eq!(read(0, 2, 7), 47);
        assert_eq!(read(0, 2 + 14, 7), 48);
        assert_eq!(read(1, 2, 7), 64);
        for (row, tile) in layout.buckets.iter().enumerate() {
            assert_eq!(read(row, s + 2, 6), tile.col_offset);
            assert_eq!(read(row, s + 8, 6), tile.row_offset);
            assert_eq!(read(row, s + 14, 1), tile.matrix);
            assert_eq!(read(row, s + 15, 6), tile.cols - 1);
            assert_eq!(read(row, s + 21, 6), tile.rows - 1);
            assert_eq!(read(row, s + d, 10), tile.offset);
            assert_eq!(read(row, s + d + 10, 12), tile.len() - 1);
            assert_eq!(read(row, s + d + 22, 11), tile.len());
        }
        for (col, values) in columns.iter().enumerate() {
            let used = if col < s {
                layout.shapes.len()
            } else {
                layout.buckets.len()
            };
            assert!(values[used..].iter().all(|&x| x == F::zero()));
        }
        Ok(())
    }

    #[test]
    fn rejects_modified_tables_stale_context_and_noncanonical_layouts() -> Result<()> {
        let (layout, capacity, statement) = fixture();
        let cert = ShapeCertificate::issue(&layout, capacity, &statement)?;
        for idx in 0..4 {
            let mut bad = cert.clone();
            match idx {
                0 => bad.s.0[2][0] ^= 1,
                1 => bad.d.0[0][3] ^= 128, // inactive row
                2 => bad.derived.0.last_mut().unwrap()[0] ^= 1, // carry overflow
                _ => bad.context[0] ^= 1,
            }
            assert_ne!(cert.digest(), bad.digest());
            assert!(bad.verify(&layout, capacity, &statement).is_err());
        }
        for idx in 0..3 {
            let mut other = statement.clone();
            match idx {
                0 => other.roots[0][0] ^= 1,
                1 => other.parameter_digest[3] ^= 1,
                _ => other.config.query_rf_bits += 1,
            }
            assert!(cert.verify(&layout, capacity, &other).is_err());
        }
        let changed = HiddenCapacity {
            max_entries: 899,
            ..capacity
        };
        assert!(cert.verify(&layout, changed, &statement).is_err());
        for idx in 0..4 {
            let mut bad = layout.clone();
            match idx {
                0 => bad.buckets.swap(0, 1),
                1 => bad.buckets[0].offset += 1,
                2 => bad.buckets[0].physical_rows -= 1,
                _ => bad.buckets[1] = bad.buckets[0].clone(),
            }
            assert!(ShapeCertificate::issue(&bad, capacity, &statement).is_err());
        }
        Ok(())
    }

    #[test]
    fn exact_37_bit_endpoint_and_characteristic_bound() -> Result<()> {
        let bound = 1usize << 37;
        assert_eq!(offset_carries(0, bound, bound, 37)?, 0);
        assert_eq!(offset_carries(bound - 1, 1, bound, 37)?, bound - 1);
        assert!(offset_carries(bound - 1, 1, 0, 37).is_err());
        assert!(offset_carries(1, 2, 3, 37).is_err());
        assert!(offset_carries(0, 1, 1 + B::MODULUS as usize, 37).is_err());
        assert_eq!(row_cover(1024)?, 16_384);
        assert_eq!(row_cover(4096).is_ok(), B::MODULUS > 65_536);
        assert!(row_cover(usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn large_dimensions_and_offsets_are_not_base_field_residues() -> Result<()> {
        let capacity = HiddenCapacity {
            slots: 1024,
            dimension_log: 18,
            logical_log: 37,
            max_entries: 85_899_345_920,
        };
        let mut statement = fixture().2;
        statement.shapes = vec![
            Shape {
                rows: 128_256,
                cols: 8_192
            };
            10
        ];
        let mut layout = Layout::new(&statement.shapes)?;
        capacity.constrain(&mut layout, &statement.config)?;
        let cert = ShapeCertificate::issue(&layout, capacity, &statement)?;
        let read = |bits: &Bits, row, start: usize, width: usize| {
            (0..width)
                .map(|bit| usize::from(bits.bit(row, start + bit)) << bit)
                .sum::<usize>()
        };
        assert_eq!(read(&cert.s, 0, 2, 19), 128_256);
        let last = layout.buckets.len() - 1;
        let offset = layout.buckets[last].offset;
        assert!(offset as u128 > B::MODULUS);
        assert_eq!(read(&cert.derived, last, 0, 37), offset);
        let mut modified = layout;
        modified.buckets[last].offset -= B::MODULUS as usize;
        assert!(ShapeCertificate::issue(&modified, capacity, &statement).is_err());
        Ok(())
    }
}
