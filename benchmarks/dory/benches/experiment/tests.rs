// The benchmark is also built with harness = false, which removes the test functions.
#![allow(unused_imports)]

use super::{
    cli::parse_arguments,
    input::{claims_for_constant_matrices, matrix_value},
    proof::{decode_proof, encode_proof, ProofSizes},
    support::{checked_layout, prover_rng, Bounds},
    Workload,
};
use anyhow::Result;
use batch::{
    jolt_dory::setup_dory_parameters_profiled,
    matrix_collection::{DenseBvaDescriptor, DenseMatrixBva},
    validity_protocol::{
        commit_opening_collection_with_capacity_profiled, prove_opening_with_shape_validity,
        validity_required_dory_log, verify_validity_opening_profiled,
    },
};

#[test]
fn benchmark_uses_one_public_capacity_for_distinct_collections() -> Result<()> {
    let capacity = Bounds::SMOKE.capacity(8)?;
    let (prover, verifier, _) =
        setup_dory_parameters_profiled(validity_required_dory_log(&capacity)?);
    let mut previous = None;
    for (count, cols) in [("1", "8"), ("2", "4")] {
        let args = parse_arguments(
            [
                "homogeneous",
                "--matrix-count",
                count,
                "--rows",
                "4",
                "--cols",
                cols,
                "--seed",
                "17",
            ]
            .into_iter()
            .map(String::from),
        )?
        .unwrap();
        assert!(!args.show_private_input);
        assert_eq!(args.bounds.capacity(8)?, capacity);
        let shapes = vec![(4, cols.parse()?); count.parse()?];
        let mut source = DenseMatrixBva::from_fn(&shapes, |index, _, _| matrix_value(index))?;
        let layout = checked_layout(source.descriptor(), &capacity)?;
        let claims = claims_for_constant_matrices(&shapes, layout.point_log())?;
        let (committed, _) =
            commit_opening_collection_with_capacity_profiled(&prover, &source, capacity.clone())?;
        let (proof, _) = prove_opening_with_shape_validity(
            &prover,
            &committed,
            &mut source,
            &claims,
            &mut prover_rng()?,
        )?;
        let (bytes, sizes) = encode_proof(committed.statement(), &proof)?;
        let components = ProofSizes::measure(&proof)?;
        components.validate(sizes[1])?;
        components.tbv_size(sizes[1])?;
        let (statement, decoded) = decode_proof(&bytes)?;
        assert_eq!(statement.capacity, capacity);
        assert_eq!(&statement, committed.statement());
        verify_validity_opening_profiled(
            &verifier,
            &statement,
            &proof.opening_statement(),
            &decoded,
        )?;
        if let Some((matrices, buckets, prior_sizes)) = previous {
            assert_ne!(matrices, layout.matrix_count);
            assert_ne!(buckets, layout.bucket_count);
            assert_eq!(prior_sizes, sizes);
        }
        previous = Some((layout.matrix_count, layout.bucket_count, sizes));
    }
    Ok(())
}

#[test]
fn explicit_bounds_are_enforced_before_proving() -> Result<()> {
    let args = parse_arguments(
        [
            "llama70b-i16",
            "--max-matrices",
            "3",
            "--max-buckets",
            "4",
            "--capacity-log",
            "6",
            "--point-width",
            "3",
        ]
        .into_iter()
        .map(String::from),
    )?
    .unwrap();
    let capacity = args.bounds.capacity(16)?;
    assert_eq!(args.bounds, Bounds::new(3, 4, 6, 3));
    assert_eq!(capacity.tau_width, 2);
    checked_layout(&DenseBvaDescriptor::from_shapes(&[(4, 8)])?, &capacity)?;
    for (shapes, flag) in [
        (vec![(2, 2); 4], "--max-matrices"),
        (vec![(3, 3); 2], "--max-buckets"),
        (vec![(8, 8); 2], "--capacity-log"),
        (vec![(1, 16)], "--point-width"),
    ] {
        let descriptor = DenseBvaDescriptor::from_shapes(&shapes)?;
        let error = checked_layout(&descriptor, &capacity).unwrap_err();
        assert!(error.to_string().contains(flag), "{error}");
    }
    for invalid in [
        Bounds::new(8, 7, 12, 6),
        Bounds::new(usize::MAX, usize::MAX, 12, 6),
        Bounds::new(8, usize::MAX, 12, 6),
        Bounds::new(8, 128, usize::MAX, 6),
        Bounds::new(8, 128, 12, usize::MAX),
    ] {
        assert!(invalid.capacity(8).is_err());
    }
    Ok(())
}

#[test]
fn prover_randomness_is_independent_of_the_legacy_seed() -> Result<()> {
    use ark_std::rand::RngCore;
    let sample = || -> Result<[u8; 32]> {
        parse_arguments(["llama8b-i8", "--seed", "42"].into_iter().map(String::from))?;
        let mut bytes = [0; 32];
        prover_rng()?.fill_bytes(&mut bytes);
        Ok(bytes)
    };
    assert_ne!(sample()?, sample()?);
    Ok(())
}

#[test]
fn parses_rectangular_homogeneous_workload() {
    let arguments = parse_arguments(
        [
            "homogeneous",
            "--matrix-count",
            "7",
            "--rows",
            "13",
            "--cols",
            "9",
            "--allow-non-64-threads",
            "--summary-only",
        ]
        .into_iter()
        .map(String::from),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        arguments.workload,
        Workload::Homogeneous {
            matrix_count: 7,
            rows: 13,
            cols: 9
        }
    );
    assert!(arguments.shape_validity_proof);
    assert!(arguments.summary_only);
}

#[test]
fn parses_each_model_preset_with_shape_validity_by_default() {
    for preset in ["llama8b-i8", "llama8b-i16", "llama70b-i8", "llama70b-i16"] {
        let arguments = parse_arguments([preset].into_iter().map(String::from))
            .unwrap()
            .unwrap();
        assert!(matches!(arguments.workload, Workload::Model(_)));
        let expected = if preset.starts_with("llama8b-") {
            Bounds::new(512, 8192, 34, 18)
        } else {
            Bounds::new(1024, 16384, 37, 18)
        };
        assert_eq!(arguments.bounds, expected);
        let bits = if preset.ends_with("i8") { 8 } else { 16 };
        let capacity = arguments.bounds.capacity(bits).unwrap();
        assert_eq!(
            validity_required_dory_log(&capacity).unwrap(),
            expected.capacity_log
        );
        assert!(!arguments.show_private_input);
        assert!(arguments.shape_validity_proof);
        assert!(!arguments.summary_only);
        assert!(arguments.verify_input_hash);
    }
}

#[test]
fn explicit_skip_disables_shape_validity() {
    let arguments = parse_arguments(
        [
            "homogeneous",
            "--matrix-count",
            "1",
            "--rows",
            "3",
            "--cols",
            "3",
            "--skip-shape-validity-proof",
        ]
        .into_iter()
        .map(String::from),
    )
    .unwrap()
    .unwrap();
    assert!(!arguments.shape_validity_proof);
}
