#[cfg(feature = "outer-packed-guard")]
#[test]
fn direct_hash_packed_guard_checks_all_columns() -> Result<()> {
    let old = Operation::hash_guard_template(2, false, false)?;
    let new = Operation::hash_pair_template(2, false)?;
    assert!(Operation::hash_guard_template(2, true, true).is_err());
    for (name, op) in [("separate", &old), ("paired", &new)] {
        let cs = op.circuit.constraint_system();
        let refs = cs.zero_constraints.iter().flat_map(|r| &r.0)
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
