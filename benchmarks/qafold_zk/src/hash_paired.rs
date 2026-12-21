//! Two independent BLAKE3 compressions in each 64-bit circuit row.
use super::*;

impl Operation {
    /// Each of the 35 original columns is split into two consecutive columns
    /// of `count` rows, preserving both the flattened order and the M4 pairs.
    pub(super) fn hash_paired(count: usize) -> Result<Self> {
        Self::hash_pair_template(count, true)
    }

    pub(super) fn hash_pair_template(count: usize, projected: bool) -> Result<Self> {
        Self::hash_guard_template(
            count,
            projected,
            !projected && cfg!(feature = "outer-packed-guard"),
        )
    }

    fn hash_guard_template(count: usize, projected: bool, paired: bool) -> Result<Self> {
        ensure!(
            !paired || !projected,
            "paired guard only supports direct hash ports"
        );
        ensure!(
            count >= 2 && count.is_multiple_of(2),
            "paired hash expects a positive even number of physical rows"
        );
        let builder = CircuitBuilder::new();
        let raw: Vec<_> = (0..70).map(|_| builder.add_inout()).collect();
        let ports = Self::payload(&builder, &raw, projected);
        if !paired {
            // Constrain both halves before packing. Otherwise a noncanonical
            // low word can cancel bits in the high word, or shifting the high
            // word can silently discard bits. Only the projection mask is free.
            for &word in &ports {
                builder.assert_zero("canonical u32", builder.shr(word, 32));
            }
        }
        let packed: [Wire; 35] =
            std::array::from_fn(|i| builder.bxor(ports[2 * i], builder.shl(ports[2 * i + 1], 32)));
        if paired {
            // For p = x XOR (y << 32), p >> 32 = x_hi XOR y_lo.
            // Full-word equality with y forces y_hi = 0 and x_hi = 0.
            // Include the eight outputs: compression alone sees only p.
            for (&p, pair) in packed.iter().zip(ports.chunks_exact(2)) {
                builder.assert_eq("canonical u32 pair", builder.shr(p, 32), pair[1]);
            }
        }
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
    use binius_circuits::blake3::{CHUNK_END, ref_compress};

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

    #[cfg(feature = "outer-packed-guard")]
    #[test]
    fn direct_hash_packed_guard_checks_all_columns() -> Result<()> {
        let old = Operation::hash_guard_template(2, false, false)?;
        let new = Operation::hash_pair_template(2, false)?;
        assert!(Operation::hash_guard_template(2, true, true).is_err());
        for (name, op) in [("separate", &old), ("paired", &new)] {
            let cs = op.circuit.constraint_system();
            let refs = cs
                .zero_constraints
                .iter()
                .flat_map(|r| &r.0)
                .chain(cs.and_constraints.iter().flat_map(|r| &r.0))
                .map(Vec::len)
                .sum::<usize>();
            eprintln!(
                "HASH_GUARD,{name},private={},zero={},and={},operand_refs={refs}",
                cs.n_private,
                cs.n_zero_constraints(),
                cs.n_and_constraints(),
            );
            let accepted = |ports: &[Word]| -> bool {
                let mut fill = op.circuit.new_witness_filler();
                for (&wire, &value) in op.ports.iter().zip(ports) {
                    fill[wire] = value;
                }
                op.circuit.populate_wire_witness(&mut fill).is_ok()
                    && cs.verify(fill.value_vec()).is_ok()
            };
            let calls = [1, 2].map(compression);
            let mut ports: Vec<_> = (0..35)
                .flat_map(|col| [calls[0][col], calls[1][col]])
                .collect();
            assert_eq!(op.ports.len(), ports.len());
            assert!(accepted(&ports));
            for col in 0..35 {
                let low = 2 * col;
                let high = low + 1;
                for bit in [0, 15, 31] {
                    // Dropped bits of y do not reach the compression function.
                    ports[high].0 ^= 1 << (32 + bit);
                    assert!(!accepted(&ports), "{name} lost high bit {bit} in {col}");
                    ports[high].0 ^= 1 << (32 + bit);
                    // Both flips leave the packed word completely unchanged.
                    ports[low].0 ^= 1 << (32 + bit);
                    ports[high].0 ^= 1 << bit;
                    assert!(!accepted(&ports), "{name} cancellation {bit} in {col}");
                    ports[low].0 ^= 1 << (32 + bit);
                    ports[high].0 ^= 1 << bit;
                }
            }
        }
        let lhs = old.circuit.constraint_system();
        let rhs = new.circuit.constraint_system();
        assert_eq!(lhs.n_and_constraints(), rhs.n_and_constraints());
        assert!(rhs.n_zero_constraints() < lhs.n_zero_constraints());
        Ok(())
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
