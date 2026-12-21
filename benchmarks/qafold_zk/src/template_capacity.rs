//! Operation-only sizing on the archived v7 BLAKE3 two-switch schedules.
//! Zero-valued routing indices are placeholders. This test does not construct
//! the model verifier, populate a witness, allocate keys or produce a proof.
use super::*;
use binius_core::{ConstraintSystem, ValueVecLayout};

#[test]
fn model_template_capacity() -> Result<()> {
    let control = Arc::new(
        ValueVecLayout {
            n_const: 0,
            n_inout: 4,
            n_witness: 0,
            n_internal: 0,
            n_scratch: 0,
        }
        .constraint_system_shape(vec![]),
    );
    let visible = [0, 1, 2, 3].map(ValueIndex::inout);
    for line in include_str!("../tests/fixtures/model_schedules.csv")
        .lines()
        .skip(1)
    {
        let mut fields = line.split(',');
        let name = fields.next().unwrap();
        let mut count = || fields.next().unwrap().parse::<usize>().unwrap();
        let (hashes, products, sums, dots, removed) = (count(), count(), count(), count(), count());
        let params = if name.ends_with("b8") {
            (F65521, 8, 17)
        } else {
            (KOALA_BEAR, 4, 3)
        };
        let instances = [
            hashes.div_ceil(2),
            products,
            (sums - removed).div_ceil(64),
            dots,
        ];
        let ops = [
            Operation::hash_pair_template(2, false)?,
            Operation::direct_product(params, 1)?,
            Operation::sum_template(1, params.0, false)?,
            Operation::direct_product(params, dispatch::DOT_TERMS)?,
        ];
        let mut blocks = Vec::new();
        let mut refs = 0;
        let mut rows = 0;
        for (op, count) in ops.iter().zip(instances) {
            let cs = op.circuit.shared_constraints();
            let terms = cs
                .zero_constraints
                .iter()
                .flat_map(|r| &r.0)
                .chain(cs.and_constraints.iter().flat_map(|r| &r.0))
                .chain(cs.imul_constraints.iter().flat_map(|r| &r.0))
                .chain(cs.bmul_constraints.iter().flat_map(|r| &r.0))
                .map(Vec::len)
                .sum::<usize>();
            refs += terms * count;
            rows += cs.row_counts().into_iter().sum::<usize>();
            let ports: Arc<[ValueIndex]> = vec![visible[0]; cs.n_inout * count].into();
            blocks.push((cs, ports));
        }
        let (system, _) = merge::compile(control.clone(), &visible, &blocks)?;
        system.validate().map_err(anyhow::Error::msg)?;
        assert!(system.header.n_private > ConstraintSystem::MAX_VALUES_PER_SEGMENT);
        assert!(system.header.validate().is_err());
        assert_eq!(system.families.len(), 5);
        let logical_rows = system.counts.iter().sum::<usize>();
        let words = system.header.n_private;
        eprintln!("SIZING,{name},{words},{logical_rows},{rows},{refs}");
    }
    Ok(())
}
