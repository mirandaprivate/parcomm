use binius_core::Word;
use binius_frontend::CircuitBuilder;
use opening_gadgets::hidden_layout::constrain;
use opening_gadgets::model_wire::{MatrixShape, make_buckets};

#[test]
fn fixed_slots_match_native_buckets_and_offsets() {
    let builder = CircuitBuilder::new();
    let shapes = [(); 4].map(|_| [(); 2].map(|_| builder.add_witness()));
    let slots = constrain(&builder, &shapes, 30, 37, 1 << 37);
    assert_eq!(slots.len(), 64);
    // Expose the derived words only in the test circuit so the same
    // compiled circuit can be checked against different native layouts.
    let outputs: Vec<_> = slots
        .iter()
        .map(|slot| {
            [
                slot.row_offset,
                slot.col_offset,
                slot.rows,
                slot.cols,
                slot.physical_rows,
                slot.physical_cols,
                slot.offset,
            ]
            .map(|word| {
                let output = builder.add_inout();
                builder.assert_eq("native bucket word", word, output);
                output
            })
        })
        .collect();
    let circuit = builder.build();
    let system = circuit.constraint_system();
    for input in [
        [[127, 49], [3, 5], [0, 0], [0, 0]],
        [[31, 15], [33, 63], [2, 2], [1, 1]],
        [[1 << 30, 128], [0, 0], [0, 0], [0, 0]],
    ] {
        let native: Vec<_> = input
            .iter()
            .take_while(|pair| pair[0] != 0)
            .map(|&[rows, cols]| MatrixShape { rows, cols })
            .collect();
        let (_, sorted) = make_buckets(&native).unwrap();
        let mut witness = circuit.new_witness_filler();
        let mut checked = 0;
        for (matrix, pair) in shapes.iter().enumerate() {
            for (&wire, value) in pair.iter().zip(input[matrix]) {
                witness[wire] = Word(value as u64);
            }
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            for part in sorted.iter().filter(|part| part.matrix == matrix) {
                rows.push((part.row_offset, part.rows, part.physical_rows));
                cols.push((part.col_offset, part.cols, part.physical_cols));
            }
            for axis in [&mut rows, &mut cols] {
                axis.sort_unstable();
                axis.dedup();
                axis.resize(4, (0, 0, 0));
            }
            for (row, &(start_row, height, physical_rows)) in rows.iter().enumerate() {
                for (col, &(start_col, width, physical_cols)) in cols.iter().enumerate() {
                    let offset = if height == 0 || width == 0 {
                        0
                    } else {
                        checked += 1;
                        sorted
                            .iter()
                            .find(|p| {
                                p.matrix == matrix
                                    && p.row_offset == start_row
                                    && p.col_offset == start_col
                            })
                            .unwrap()
                            .offset
                    };
                    let expected = [
                        start_row,
                        start_col,
                        height,
                        width,
                        physical_rows,
                        physical_cols,
                        offset,
                    ];
                    for (wire, value) in outputs[matrix * 16 + row * 4 + col]
                        .into_iter()
                        .zip(expected)
                    {
                        witness[wire] = Word(value as u64);
                    }
                }
            }
        }
        assert_eq!(checked, sorted.len());
        circuit.populate_wire_witness(&mut witness).unwrap();
        system.verify(witness.value_vec()).unwrap();
        witness[outputs[0][6]].0 ^= 1;
        assert!(system.verify(witness.value_vec()).is_err());
    }
}

#[test]
fn rejects_nonprefix_shapes_and_capacity_violations() {
    let builder = CircuitBuilder::new();
    let shapes = [(); 3].map(|_| [(); 2].map(|_| builder.add_witness()));
    constrain(&builder, &shapes, 6, 10, 1000);
    let circuit = builder.build();
    let check = |input: [[u64; 2]; 3]| {
        let mut witness = circuit.new_witness_filler();
        for (wire, value) in shapes
            .into_iter()
            .flatten()
            .zip(input.into_iter().flatten())
        {
            witness[wire] = Word(value);
        }
        let populated = circuit.populate_wire_witness(&mut witness).is_ok();
        assert_eq!(
            circuit
                .constraint_system()
                .verify(witness.value_vec())
                .is_ok(),
            populated
        );
        populated
    };
    assert!(check([[31, 32], [0, 0], [0, 0]])); // 992 entries, padded to 1024.
    assert!(!check([[0, 0]; 3]));
    assert!(!check([[1, 1], [0, 0], [1, 1]]));
    assert!(!check([[1, 0], [0, 0], [0, 0]]));
    assert!(!check([[1, 1], [0, 1], [0, 0]]));
    assert!(!check([[65, 1], [0, 0], [0, 0]]));
    assert!(!check([[1, u64::MAX], [0, 0], [0, 0]]));
    assert!(!check([[32, 32], [0, 0], [0, 0]])); // Exact entry bound.
    assert!(!check([[31, 32], [1, 1], [0, 0]])); // Padded area bound.
    assert!(!check([[64, 64], [0, 0], [0, 0]]));
}
