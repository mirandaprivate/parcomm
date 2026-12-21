use super::*;

fn profile() -> (HiddenCapacity, Config) {
    let capacity = HiddenCapacity {
        slots: 4,
        dimension_log: 6,
        logical_log: 11,
        max_entries: 1600,
    };
    let config = Config {
        merged_switches: 2,
        interleave_log: 1,
        terminal_log: capacity.logical_log - B::EXTENSION_DEGREE.ilog2() as usize - 3,
        ..Config::default()
    };
    (capacity, config)
}

#[test]
fn reuse_and_reject_substitution() -> Result<()> {
    let (cap, cfg) = profile();
    let shapes = [
        Shape { rows: 31, cols: 31 },
        Shape { rows: 1, cols: 7 },
        Shape { rows: 17, cols: 1 },
    ];
    let params = || Parameters::new_hidden(&shapes, cfg.clone(), cap);
    let pp = params()?;
    let vals = pp
        .layout
        .encode(&[vec![2; 961], vec![-3; 7], vec![5; 17]])?;
    let committed = pp.commit_recomputed(vals.clone())?;
    let statement = committed.statement.clone();
    let (model, cert) = Model::issue(pp, cap, statement.clone(), Salts::random())?;
    let copy = serde_json::from_slice(&serde_json::to_vec(&cert)?)?;
    let verifier = Model::restore(params()?, cap, statement.clone(), copy)?;
    let mut wrong_profile = cert.clone();
    wrong_profile.aux_interleave_log += 1;
    assert!(Model::restore(params()?, cap, statement.clone(), wrong_profile).is_err());
    let mut different = statement.clone();
    different.roots[0][0] ^= 1;
    assert!(Model::restore(params()?, cap, different, cert.clone()).is_err());
    let mut bad = cert.clone();
    bad.prior.shape_root[1] ^= 1;
    assert!(Model::restore(params()?, cap, statement.clone(), bad).is_err());
    let claims = |seed: u64| {
        tbv::evaluate_claims(
            &model.pp.layout,
            &vals,
            &[
                (
                    (0..5).map(|j| F::from_u64(seed + j)).collect(),
                    (0..5).map(|j| F::from_u64(seed + 5 + j)).collect(),
                ),
                (vec![], vec![F::from_u64(seed + 7); 3]),
                (vec![F::from_u64(seed); 5], vec![]),
            ],
        )
    };
    let input = claims(3)?;
    let salts = Salts::random();
    let expected = verifier.bind_claims(&input, &salts)?;
    let (proof, profile) = model.prove(committed, &input, salts)?;
    assert_eq!(profile.native_openings, 2);
    let (public, _) = model.circuit_records(&proof);
    assert_eq!(public, verifier.public_statement(&expected));
    let mut wire = proof.to_bytes()?;
    let proof = Opening::from_bytes(&wire)?;
    let mut legacy = wire.clone();
    legacy[MAGIC.len() - 1] = 2;
    assert!(Opening::from_bytes(&legacy).is_err());
    assert!(Proof::from_bytes(&wire).is_err());
    assert!(Opening::from_bytes(&proof.large.to_bytes()?).is_err());
    wire.push(0);
    assert!(Opening::from_bytes(&wire).is_err());
    let check_opening = |proof: &Opening| verifier.verify_bound(&expected, proof);
    let verified = check_opening(&proof)?;
    assert_eq!(
        (verified.authenticated_roots, verified.native_openings),
        (5, 2)
    );
    for index in model.schema.dims()..model.schema.widths()[0] {
        let mut wrong_dimension = proof.clone();
        wrong_dimension.reduction.evaluations[index].0[0] ^= 1;
        assert!(check_opening(&wrong_dimension).is_err());
    }
    let other = claims(5)?;
    assert!(verifier.verify(&other, &proof).is_err());
    let mut bad = input.clone();
    bad[0].value = F::one().into();
    assert!(verifier.verify(&bad, &proof).is_err());
    let mut wrong = expected;
    wrong.points[0] ^= 1;
    assert!(verifier.verify_bound(&wrong, &proof).is_err());
    for mutate in [
        (|p: &mut Opening| p.roots[2][0] ^= 1) as fn(&mut Opening),
        |p| p.combined.0[0] ^= 1,
        |p| p.reduction.evaluations[0].0[0] ^= 1,
        |p| p.reduction.evaluations.last_mut().unwrap().0[0] ^= 1,
        |p| p.salts.0[0][0] ^= 1,
        |p| p.large.eo.query.0[0] ^= 1,
        |p| p.large.openings[0].proof[0] ^= 1,
        |p| p.large.openings.clear(),
        |p| p.small[0] ^= 1,
    ] {
        let mut fake = proof.clone();
        mutate(&mut fake);
        assert!(check_opening(&fake).is_err());
    }
    // Reuse both model handles for a second query. Only the large native
    // opening cache is single-use. The persistent shape oracle is unchanged.
    let next = model.pp.commit_recomputed(vals.clone())?;
    let (second, _) = model.prove(next, &other, Salts::random())?;
    verifier.verify(&other, &second)?;
    assert!(check_opening(&second).is_err());
    Ok(())
}

#[test]
fn padded_projection_matches_dense_with_nonzero_border() -> Result<()> {
    let (cap, cfg) = profile();
    let pp = Parameters::new_hidden(&[Shape { rows: 31, cols: 31 }], cfg, cap)?;
    let layout = &pp.layout;
    let values = vec![1; layout.active];
    assert!(layout.validate_values(&values).is_err());
    let row = vec![F::from_u64(3); 5];
    let col = vec![F::from_u64(5); 5];
    let claims = tbv::evaluate_claims(layout, &values, &[(row.clone(), col.clone())])?;
    let dense = (0..32).fold(F::zero(), |sum, i| sum + monomial_weight(i, &row))
        * (0..32).fold(F::zero(), |sum, i| sum + monomial_weight(i, &col));
    assert_eq!(dense, claims[0].value.field()?);
    // Only this explicit padded test bypasses the honest encoder.
    let committed = pp.commit_unchecked(values)?;
    let (model, _) = Model::issue(pp, cap, committed.statement.clone(), Salts::random())?;
    let (proof, _) = model.prove(committed, &claims, Salts::random())?;
    model.verify(&claims, &proof)?;
    Ok(())
}

#[test]
fn shape_root_binds_exact_dimensions_before_padding() -> Result<()> {
    let (cap, _) = profile();
    let schema = Schema::from(cap);
    let aux = AuxPcs::profile(schema.rows(), schema.widths(), None)?;
    let table = schema.shape(&Layout::new(&[Shape { rows: 31, cols: 31 }])?);
    let k = schema.dims();
    assert_eq!(table[k][0], F::from_u64(31));
    assert!(
        table[k..]
            .iter()
            .all(|c| c[1..].iter().all(|x| *x == F::zero()))
    );
    let root = schema.commit(&aux, &table)?.root();
    for axis in k..table.len() {
        let mut other = table.clone();
        other[axis][0] += F::one();
        assert_ne!(root, schema.commit(&aux, &other)?.root());
    }
    Ok(())
}

/// Exercise production auxiliary geometry without loading model weights.
/// The first column of each table is one, all other coefficients are zero.
#[test]
fn direct_ligero_model_capacities() -> Result<()> {
    for (slots, ell) in [(512, 34), (1024, 37)] {
        let schema = Schema { slots, m: 18, ell };
        let widths = schema.widths();
        let pcs = AuxPcs::profile(schema.rows(), widths, None)?;
        let mut tx = Transcript::new();
        let row: Vec<_> = (0..pcs.row_log()).map(|_| tx.challenge(b"row")).collect();
        let col: Vec<_> = (0..pcs.column_log())
            .map(|_| tx.challenge(b"column"))
            .collect();
        let weights: [F; 4] = std::array::from_fn(|_| tx.nonzero(b"weight"));
        let mut tables = Vec::new();
        for w in widths {
            let mut table = vec![vec![F::zero(); schema.rows()]; w];
            table[0].fill(F::one());
            tables.push(pcs.commit(&table)?);
        }
        let refs = std::array::from_fn(|i| &tables[i]);
        let value = weights.iter().fold(F::zero(), |s, &w| s + w)
            * col.iter().fold(F::one(), |p, &x| p * (F::one() - x));
        let proof = pcs.open_four(refs, &row, &col, weights, value, b"capacity")?;
        pcs.verify_four(
            refs.map(AuxData::root),
            &row,
            &col,
            weights,
            value,
            b"capacity",
            &proof,
        )?;
        let expected = match (slots, B::MODULUS) {
            (512, _) => (7, 1811096),
            (1024, 65521) => (8, 2933400),
            _ => (7, 2138824),
        };
        assert_eq!((pcs.interleave_log(), proof.len()), expected);
    }
    Ok(())
}

#[test]
fn accepts_zero_and_minus_one_query_coordinates() -> Result<()> {
    let (cap, cfg) = profile();
    let shapes = [Shape { rows: 17, cols: 9 }, Shape { rows: 4, cols: 4 }];
    let pp = Parameters::new_hidden(&shapes, cfg, cap)?;
    let vals = pp.layout.encode(&[vec![3; 153], vec![-2; 16]])?;
    let committed = pp.commit_recomputed(vals.clone())?;
    let (model, _) = Model::issue(pp, cap, committed.statement.clone(), Salts::random())?;
    let claims = tbv::evaluate_claims(
        &model.pp.layout,
        &vals,
        &[
            (
                vec![F::zero(), -F::one(), F::zero(), F::one(), -F::one()],
                vec![-F::one(), F::zero(), F::zero(), F::one()],
            ),
            (vec![F::zero(), -F::one()], vec![-F::one(), F::zero()]),
        ],
    )?;
    let (proof, _) = model.prove(committed, &claims, Salts::random())?;
    model.verify(&claims, &proof)?;
    Ok(())
}

#[test]
fn rejects_nonzero_inactive_claim_values_and_points() -> Result<()> {
    let (cap, cfg) = profile();
    let shapes = [Shape { rows: 17, cols: 9 }, Shape { rows: 4, cols: 4 }];
    let pp = Parameters::new_hidden(&shapes, cfg, cap)?;
    let vals = pp.layout.encode(&[vec![3; 153], vec![-2; 16]])?;
    let committed = pp.commit_recomputed(vals.clone())?;
    let (model, _) = Model::issue(pp, cap, committed.statement.clone(), Salts::random())?;
    let claims = tbv::evaluate_claims(
        &model.pp.layout,
        &vals,
        &[
            (vec![F::from_u64(3); 5], vec![F::from_u64(5); 4]),
            (vec![F::from_u64(7); 2], vec![F::from_u64(11); 2]),
        ],
    )?;
    let s = model.schema;
    let (x_honest, v_honest) = s.inputs(&model.pp.layout, &claims)?;
    let salts = Salts::random();

    // Attack 1: shift v[0] by -delta and inject +delta into inactive row j = slots
    // (where xi[slots] == xi[0] == 1 for every batch challenge).
    let mut v_forged = v_honest.clone();
    let delta = F::from_u64(42);
    v_forged[0][0] = v_forged[0][0] - delta;
    v_forged[0][s.slots] = delta;
    let cx = s.commit(&model.aux, &x_honest)?;
    let cv = s.commit(&model.aux, &v_forged)?;
    let (mut t, batch) = model.start(model.expected([cx.root(), cv.root()], &salts));
    let xi: Vec<_> = (0..claims.len())
        .map(|i| monomial_weight(i, &batch))
        .collect();
    let query = tbv::projection(&model.pp.layout, &claims, &xi)?;
    let initial = query.claim;
    t.scalar(b"s6/combined", initial);
    let (large, _) = model.pp.prove_query(
        model.pp.commit_recomputed(vals.clone())?,
        query,
        t.clone(),
        ProverProfile::default(),
    )?;
    let (_, y) = eo::replay(
        &large.eo,
        model.pp.layout.logical,
        1 << model.pp.config.packed_log,
        initial,
        &mut t,
    )?;
    let trace = s.trace(&model.pp.layout, &x_honest, &xi, &y);
    let cg = s.commit(&model.aux, &trace)?;
    t.bytes(b"s6/trace", &cg.root());
    let totals = [large.eo.query.field()?, initial];
    let shape = s.shape(&model.pp.layout);
    assert!(
        reduction::prove(
            &mut t.clone(),
            s,
            [shape.clone(), x_honest.clone(), v_forged, trace.clone()],
            &batch,
            &y,
            totals,
        )
        .is_err(),
        "forged nonzero inactive C_V row must be rejected"
    );

    // Attack 2: inject a nonzero entry into an inactive row of C_X (row = slots - 1).
    let mut x_forged = x_honest;
    x_forged[0][s.slots - 1] = F::from_u64(13);
    assert!(
        reduction::prove(
            &mut t,
            s,
            [shape, x_forged, v_honest, trace],
            &batch,
            &y,
            totals,
        )
        .is_err(),
        "forged nonzero inactive C_X row must be rejected"
    );
    Ok(())
}
