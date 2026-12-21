//! Fixed-capacity circuit version of the v3 four-interval BVA layout.
//! Only the input dimensions are witness wires. Bucket sizes, positions and
//! the stable permutation into the packed vector all follow from those wires.

use binius_frontend::{CircuitBuilder, Wire};

const INTERVALS: usize = 4;
pub const BINARY_AREAS: bool = cfg!(feature = "one-hot-areas");

#[derive(Clone, Copy)]
pub struct Bucket {
    pub row_offset: Wire,
    pub col_offset: Wire,
    pub rows: Wire,
    pub cols: Wire,
    pub physical_rows: Wire,
    pub physical_cols: Wire,
    pub offset: Wire,
    #[cfg(feature = "offset-suffix")]
    pub area: Wire,
    #[cfg(feature = "offset-suffix")]
    pub end: Wire,
}

#[derive(Clone, Copy)]
struct Interval {
    start: Wire,
    size: Wire,
    physical: Wire,
}

fn intervals(
    builder: &CircuitBuilder,
    length: Wire,
    dimension_log: usize,
) -> [Interval; INTERVALS] {
    let zero = builder.add_constant_64(0);
    let mut remaining = length;
    std::array::from_fn(|slot| {
        // Spread the leading one downwards, then isolate it. Zero maps
        // to zero, so no witness-dependent branch or shift is needed.
        let mut spread = remaining;
        let mut shift = 1;
        while shift <= dimension_log {
            spread = builder.bor(spread, builder.shr(spread, shift as u32));
            shift *= 2;
        }
        let leading = builder.bxor(spread, builder.shr(spread, 1));
        let used = builder.isub_bin_bout(length, remaining, zero).0;
        let start = builder.select(builder.icmp_eq(remaining, zero), zero, used);
        let (size, physical) = if slot + 1 == INTERVALS {
            // The final slot absorbs the rest, rounded up to a power of
            // two. Keep the exact remainder for the native padding check.
            let rounded = builder.select(
                builder.icmp_eq(remaining, leading),
                leading,
                builder.shl(leading, 1),
            );
            (rounded, remaining)
        } else {
            remaining = builder.isub_bin_bout(remaining, leading, zero).0;
            (leading, leading)
        };
        Interval {
            start,
            size,
            physical,
        }
    })
}

/// Return 16 slots per matrix in original matrix, row, column order.
/// The global offsets reproduce the native stable sort by descending area.
/// An absent axis interval has zero start, size and physical extent. A
/// bucket with either axis absent has zero area and zero global offset.
pub fn constrain(
    builder: &CircuitBuilder,
    shapes: &[[Wire; 2]],
    dimension_log: usize,
    logical_log: usize,
    max_entries: u64,
) -> Vec<Bucket> {
    assert!((1..=65536).contains(&shapes.len()));
    assert!((1..=30).contains(&dimension_log));
    assert!((10..=37).contains(&logical_log));
    let zero = builder.add_constant_64(0);
    let dimension = builder.add_constant_64(1 << dimension_log);
    let logical = builder.add_constant_64(1 << logical_log);
    let mut entries = zero;
    let mut previous = None;
    let mut buckets = Vec::with_capacity(shapes.len() * INTERVALS * INTERVALS);
    let mut areas = Vec::with_capacity(buckets.capacity());
    for &[rows, cols] in shapes {
        let active = builder.icmp_ne(rows, zero);
        let has_cols = builder.icmp_ne(cols, zero);
        builder.assert_false("paired dimensions", builder.bxor(active, has_cols));
        if let Some(prev) = previous {
            builder.assert_false(
                "active shape prefix",
                builder.band(active, builder.bnot(prev)),
            );
        } else {
            builder.assert_true("nonempty collection", active);
        }
        previous = Some(active);
        for axis in [rows, cols] {
            builder.assert_true("axis capacity", builder.icmp_ule(axis, dimension));
        }
        // Both factors are at most 2^30. The accumulated area needs a
        // separate overflow check even though each product fits in u64.
        let area = builder.imul(rows, cols).1;
        let (next, carry) = builder.iadd_cin_cout(entries, area, zero);
        builder.assert_false("entry count overflow", carry);
        entries = next;

        let row_parts = intervals(builder, rows, dimension_log);
        let col_parts = intervals(builder, cols, dimension_log);
        for row in row_parts {
            for col in col_parts {
                // intervals() returns zero or a power of two. The
                // product of two such monomials has degree <=60, so
                // carryless multiplication is exact, without reduction.
                // The raw, unrounded dimensions above still require IMUL.
                #[cfg(feature = "one-hot-areas")]
                let area = builder.bmul(row.size, zero, col.size, zero).0;
                #[cfg(not(feature = "one-hot-areas"))]
                let area = builder.imul(row.size, col.size).1;
                // Each area is zero or a power of two, so this also
                // guarantees that the scan below sees every nonzero area.
                builder.assert_zero("bucket capacity", builder.shr(area, logical_log as u32 + 1));
                areas.push(area);
                buckets.push(Bucket {
                    row_offset: row.start,
                    col_offset: col.start,
                    rows: row.size,
                    cols: col.size,
                    physical_rows: row.physical,
                    physical_cols: col.physical,
                    offset: zero,
                    #[cfg(feature = "offset-suffix")]
                    area,
                    #[cfg(feature = "offset-suffix")]
                    end: zero,
                });
            }
        }
    }
    builder.assert_true(
        "exact entry capacity",
        builder.icmp_ule(entries, builder.add_constant_64(max_entries)),
    );

    // Fuse the histogram and prefix scans. At size 2^level every earlier
    // increment is a multiple of that size, giving exact alignment. The
    // area bit is moved to the MSB for select. At most 2^20 buckets of
    // area at most 2^37 contribute, so the cursor cannot wrap.
    let mut cursor = zero;
    for level in (0..=logical_log.min(2 * dimension_log)).rev() {
        let mask = builder.add_constant_64(1 << level);
        for (bucket, &area) in buckets.iter_mut().zip(&areas) {
            let matches = builder.shl(area, 63 - level as u32);
            bucket.offset = builder.select(matches, cursor, bucket.offset);
            cursor = builder
                .iadd_cin_cout(cursor, builder.band(area, mask), zero)
                .0;
        }
    }
    builder.assert_true("padded entry capacity", builder.icmp_ule(cursor, logical));
    #[cfg(feature = "offset-suffix")]
    for tile in &mut buckets {
        tile.end = cursor;
    }
    buckets
}
