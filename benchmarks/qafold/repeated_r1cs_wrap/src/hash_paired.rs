//! Two independent BLAKE3 compressions in each 64-bit circuit row.
use super::*;

impl Operation {
    /// Each of the 35 original columns is split into two consecutive columns
    /// of `count` rows, preserving both the flattened order and the M4 pairs.
    pub(super) fn hash_paired(count: usize) -> Result<Self> {
        ensure!(
            count >= 2 && count.is_multiple_of(2),
            "paired hash expects a positive even number of physical rows"
        );
        let builder = CircuitBuilder::new();
        let raw: Vec<_> = (0..70).map(|_| builder.add_inout()).collect();
        let ports = Self::payload(&builder, &raw, true);
        // Constrain both halves before packing. Otherwise a noncanonical
        // low word can cancel bits in the high word, or shifting the high
        // word can silently discard bits. Only the projection mask is free.
        for &word in &ports {
            builder.assert_zero("canonical u32", builder.shr(word, 32));
        }
        let packed: [Wire; 35] =
            std::array::from_fn(|i| builder.bxor(ports[2 * i], builder.shl(ports[2 * i + 1], 32)));
        let result = binius_circuits::blake3::blake3_compress_2x(
            &builder,
            packed[..8].try_into().unwrap(),
            packed[8..24].try_into().unwrap(),
            packed[24],
            builder.add_constant_64(0), // Both chunk counters fit u32.
            packed[25],
            packed[26],
        );
        for (value, &port) in result.into_iter().zip(&packed[27..]) {
            builder.assert_eq("paired compression result", value, port);
        }
        Self::new(builder, raw, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_circuits::blake3::{ref_compress, CHUNK_END};

    fn compression(index: u32) -> Vec<Word> {
        let state = std::array::from_fn(|i| 0xfedc_ba98 ^ (index << 12) ^ i as u32);
        let message = std::array::from_fn(|i| 0x8123_4567 ^ (index << 16) ^ i as u32);
        let counter = 0x8000_0000 | index;
        let flags = if index < 2 { 0 } else { CHUNK_END };
        let output = ref_compress(&state, &message, counter.into(), 64, flags);
        state
            .into_iter()
            .chain(message)
            .chain([counter, 64, flags])
            .chain(output)
            .map(|word| Word(u64::from(word)))
            .collect()
    }

    #[test]
    fn paired_hash_checks_both_lanes_and_canonical_words() -> Result<()> {
        let op = Operation::hash_paired(2)?;
        let cs = op.circuit.constraint_system();
        let check = |ports: &[Word]| -> Result<()> {
            let table = op.populate(ports)?;
            for instance in 0..table.n_instances() {
                cs.verify(&table.instance_value_vec(instance, &cs.constants))?;
            }
            Ok(())
        };
        // Flat column order maps calls 0 and 2 to one row, 1 and 3 to
        // the other. Apply independent masks to the odd rows.
        let calls = [0, 1, 2, 3].map(compression);
        let mut rows: Vec<_> = (0..35)
            .flat_map(|column| calls.each_ref().map(|call| call[column]))
            .collect();
        check(&rows)?;
        for column in 0..35 {
            rows[4 * column + 1 + 2 * (column % 2)].0 ^= 1 << 63;
        }
        check(&rows)?;
        for call in 0..4 {
            for column in [0, 8, 24, 25, 26, 27, 34] {
                let mut altered = rows.clone();
                altered[4 * column + call].0 ^= 1;
                assert!(check(&altered).is_err(), "call {call}, column {column}");
            }
        }
        for column in [8, 27] {
            let mut lost = rows.clone();
            lost[4 * column + 2].0 ^= 1 << 62;
            assert!(check(&lost).is_err());
            let mut cancelled = rows.clone();
            cancelled[4 * column].0 ^= 1 << 32;
            cancelled[4 * column + 2].0 ^= 1;
            assert!(check(&cancelled).is_err());
        }
        Ok(())
    }

    #[test]
    fn paired_hash_requires_complete_m4_pairs() {
        for count in [0, 1, 3] {
            assert!(Operation::hash_paired(count).is_err());
        }
    }
}
