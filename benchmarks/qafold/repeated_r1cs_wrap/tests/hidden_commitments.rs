//! Exercise the actual constraint system with private openings constructed
//! by a second prover, bypassing the CLI's host-side equality precheck.
use anyhow::Result;
use binius_frontend::CircuitBuilder;
use opening_gadgets::{
    hidden::{Capacity, Metadata, Prior, Private},
    model_opening::FieldShape,
    model_wire::{Claim, Commitment, Config, MatrixShape, ModelField},
    raw_field::{F65521, KOALA_BEAR},
};

#[test]
fn private_arrays_are_bound_inside_the_relation() -> Result<()> {
    for (kind, modulus) in [
        (ModelField::F65521Ext8, F65521),
        (ModelField::KoalaBearExt4, KOALA_BEAR),
    ] {
        let cap = Capacity {
            slots: 2,
            dimension_log: 5,
            logical_log: 10,
            max_entries: 900,
        };
        let mut native = Commitment {
            version: 3,
            config: Config {
                chunk_log: 10,
                interleave_log: 1,
                packed_log: 4,
                query_rf_bits: 100,
                terminal_log: 7,
                merged_switches: 0,
            },
            shapes: vec![MatrixShape { rows: 3, cols: 5 }],
            parameter_digest: [3; 32],
            roots: vec![[7; 32]],
        };
        let mut claims = [Claim {
            row: vec![[1; 16]; 2],
            col: vec![[2; 16]; 3],
            value: [4; 16],
        }];
        let root_salt = [8; 32];
        let salts = [[9; 32], [10; 32], [11; 32]];
        let prior = Prior::commit(kind, cap, &native, &root_salt, &salts[0])?;
        let (private, expected) = Private::bind(&prior, &native, &claims, &root_salt, salts)?;
        let mut builder = CircuitBuilder::new();
        let (wires, _) = Metadata::constrain(
            &mut builder,
            &prior,
            &expected,
            FieldShape::for_modulus(modulus)?,
        )?;
        let circuit = builder.build();
        let accepts = |data: &Private| -> Result<bool> {
            let mut w = circuit.new_witness_filler();
            wires.fill(&mut w, data)?;
            let ok = circuit.populate_wire_witness(&mut w).is_ok();
            let valid = circuit.constraint_system().verify(w.value_vec()).is_ok();
            Ok(ok && valid)
        };
        assert!(accepts(&private)?);
        // Same point lengths, same data root, same salts. Only the exact dimensions change.
        native.shapes[0].rows = 4;
        let different = Prior::commit(kind, cap, &native, &root_salt, &salts[0])?;
        let (changed, eq) = Private::bind(&different, &native, &claims, &root_salt, salts)?;
        assert_eq!(expected, eq);
        assert_ne!(prior.shape_digest, different.shape_digest);
        assert!(!accepts(&changed)?);
        native.shapes[0].rows = 3;
        claims[0].col[1][3] ^= 1;
        let (changed, point) = Private::bind(&prior, &native, &claims, &root_salt, salts)?;
        assert_eq!(point.value_digest, expected.value_digest);
        assert_ne!(point.point_digest, expected.point_digest);
        assert!(!accepts(&changed)?);
        claims[0].col[1][3] ^= 1;
        claims[0].value[1] ^= 1;
        let (changed, value) = Private::bind(&prior, &native, &claims, &root_salt, salts)?;
        assert_eq!(value.point_digest, expected.point_digest);
        assert_ne!(value.value_digest, expected.value_digest);
        assert!(!accepts(&changed)?);
        claims[0].value[1] ^= 1;
        for i in 0..3 {
            let mut fresh = salts;
            fresh[i][5] ^= 1;
            let next = Prior::commit(kind, cap, &native, &root_salt, &fresh[0])?;
            let (changed, _) = Private::bind(&next, &native, &claims, &root_salt, fresh)?;
            assert!(!accepts(&changed)?);
        }
        claims[0].value = [255; 16];
        assert!(Private::bind(&prior, &native, &claims, &root_salt, salts).is_err());
        claims[0].value = [0; 16];
        claims[0].row.push([0; 16]);
        assert!(Private::bind(&prior, &native, &claims, &root_salt, salts).is_err());
    }
    Ok(())
}
