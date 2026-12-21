//! Linear combinations and polynomial relations over Pedersen-committed scalars.

use super::*;

/// Collapse an affine expression into one hidden Pedersen witness.
pub fn combine_hidden_linear_witness(
    parameters: &DoryProverParameters,
    witnesses: &[HiddenScalarWitness],
    expression: &RelationExpression,
) -> Result<HiddenScalarWitness, HiddenRelationError> {
    if witnesses.is_empty() {
        return Err(HiddenRelationError::EmptyTables);
    }
    let (constant, coefficients) = expression.affine_form(witnesses.len())?;
    let values = witnesses
        .iter()
        .map(|witness| Fr::from(witness.value))
        .collect::<Vec<_>>();
    if witnesses.iter().any(|witness| {
        !Pedersen::<Bn254G1>::verify(
            &parameters.blindfold,
            &witness.commitment,
            &[Fr::from(witness.value)],
            &witness.blind,
        )
    }) {
        return Err(HiddenRelationError::NonZeroRelation);
    }
    let value = constant + combine_scalars(&values, &coefficients);
    let blind = witnesses
        .iter()
        .zip(&coefficients)
        .map(|(witness, &coefficient)| witness.blind * coefficient)
        .sum::<Fr>();
    Ok(HiddenScalarWitness {
        value: ArkFr::from(value),
        commitment: Pedersen::<Bn254G1>::commit(&parameters.blindfold, &[value], &blind),
        blind,
    })
}

/// Collapse an affine expression into one verifier-side Pedersen commitment.
pub fn combine_hidden_linear_commitments(
    parameters: &DoryVerifierParameters,
    commitments: &[Bn254G1],
    expression: &RelationExpression,
) -> Result<Bn254G1, HiddenRelationError> {
    if commitments.is_empty() {
        return Err(HiddenRelationError::EmptyTables);
    }
    let (constant, coefficients) = expression.affine_form(commitments.len())?;
    Ok(Bn254G1::msm(commitments, &coefficients)
        + Pedersen::<Bn254G1>::commit(&parameters.blindfold, &[constant], &Fr::zero()))
}

/// Prove an affine relation by opening only its aggregate zero commitment.
pub fn prove_hidden_linear_relation(
    parameters: &DoryProverParameters,
    witnesses: &[HiddenScalarWitness],
    expression: &RelationExpression,
) -> Result<HiddenLinearRelationProof, HiddenRelationError> {
    let combined = combine_hidden_linear_witness(parameters, witnesses, expression)?;
    if !combined.value.is_zero() {
        return Err(HiddenRelationError::NonZeroRelation);
    }
    Ok(HiddenLinearRelationProof {
        blind_delta: combined.blind,
    })
}

/// Verify an affine relation by opening only its aggregate zero commitment.
pub fn verify_hidden_linear_relation(
    parameters: &DoryVerifierParameters,
    commitments: &[Bn254G1],
    expression: &RelationExpression,
    proof: &HiddenLinearRelationProof,
) -> Result<(), HiddenRelationError> {
    let aggregate = combine_hidden_linear_commitments(parameters, commitments, expression)?;
    let expected =
        Pedersen::<Bn254G1>::commit(&parameters.blindfold, &[Fr::zero()], &proof.blind_delta);
    if aggregate != expected {
        return Err(HiddenRelationError::NonZeroRelation);
    }
    Ok(())
}

/// Prove a polynomial identity among independently Pedersen-committed scalars.
///
/// Each scalar is viewed as the constant multilinear table `[value, value]`.
/// A one-round committed sumcheck and BlindFold then enforce the identity while
/// the final-opening bindings tie every scalar to its existing G1 commitment.
pub fn prove_hidden_scalar_relation(
    label: &[u8],
    parameters: &DoryProverParameters,
    witnesses: &[HiddenScalarWitness],
    expression: &RelationExpression,
    rng: &mut impl RngCore,
) -> Result<HiddenScalarRelationProof, HiddenRelationError> {
    if witnesses.is_empty() {
        return Err(HiddenRelationError::EmptyTables);
    }
    expression.validate(witnesses.len())?;
    let degree = expression.degree() + 1;
    validate_capacity(
        parameters.blindfold.message_generators.len(),
        degree,
        witnesses.len(),
    )?;
    if witnesses.iter().any(|witness| {
        !Pedersen::<Bn254G1>::verify(
            &parameters.blindfold,
            &witness.commitment,
            &[Fr::from(witness.value)],
            &witness.blind,
        )
    }) {
        return Err(HiddenRelationError::ProofShape);
    }

    let commitments = witnesses
        .iter()
        .map(|witness| witness.commitment)
        .collect::<Vec<_>>();
    let mut transcript = scalar_relation_transcript(label, &commitments, expression)?;
    let zero_test_point = transcript.challenge_vector(1);
    let mut current_tables = witnesses
        .iter()
        .map(|witness| {
            let value = Fr::from(witness.value);
            vec![value, value]
        })
        .collect::<Vec<_>>();
    let mut current_eq = EqPolynomial::<Fr>::evals(&zero_test_point, None);
    let mut sumcheck_builder =
        CommittedSumcheckBuilder::<Fr, Pedersen<Bn254G1>, _>::new(&parameters.blindfold, &mut *rng)
            .map_err(|error| HiddenRelationError::Sumcheck(error.to_string()))?;
    let round = relation_round_polynomial(&current_tables, &current_eq, expression, degree)?;
    if round.evaluate(Fr::zero()) + round.evaluate(Fr::one()) != Fr::zero() {
        return Err(HiddenRelationError::NonZeroRelation);
    }
    let challenge = sumcheck_builder
        .commit_round(&round, &mut transcript)
        .map_err(|error| HiddenRelationError::Sumcheck(error.to_string()))?;
    bind_all(&mut current_tables, challenge)?;
    bind_one(&mut current_eq, challenge)?;
    let evaluations = current_tables
        .iter()
        .map(|table| {
            table
                .first()
                .copied()
                .ok_or(HiddenRelationError::ProofShape)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (sumcheck, sumcheck_witness) = sumcheck_builder
        .finish(&evaluations, &mut transcript)
        .map_err(|error| HiddenRelationError::Sumcheck(error.to_string()))?;
    let SumcheckProof::Committed(sumcheck) = sumcheck else {
        return Err(HiddenRelationError::ProofShape);
    };
    let opening_coefficients = bind_evaluation_commitments(&mut transcript, &commitments);
    let final_evaluation = combine_scalars(&evaluations, &opening_coefficients);
    let blinds = witnesses
        .iter()
        .map(|witness| witness.blind)
        .collect::<Vec<_>>();
    let final_evaluation_blind = combine_scalars(&blinds, &opening_coefficients);
    let protocol = build_protocol(
        expression,
        degree,
        1,
        parameters.blindfold.message_generators.len(),
        &zero_test_point,
        &[challenge],
        &sumcheck,
        &commitments,
        &opening_coefficients,
        RelationCheck::Identity,
        false,
        &mut scalar_relation_transcript(label, &commitments, expression)?,
    )?;
    let assigned = protocol
        .assign_witness(
            &[SumcheckDomainSpec::BooleanHypercube],
            &[&sumcheck_witness],
            &[final_evaluation],
            &[final_evaluation_blind],
            &mut *rng,
        )
        .map_err(|error| HiddenRelationError::BlindFold(error.to_string()))?;
    let blindfold_transcript_state = transcript.state();
    let blindfold = prove_blindfold::<Fr, Pedersen<Bn254G1>, _, _>(
        &parameters.blindfold,
        &protocol,
        &mut transcript,
        BlindFoldWitness {
            rows: &assigned.rows,
            blindings: &assigned.blindings,
            eval_outputs: &[final_evaluation],
            eval_blindings: &[final_evaluation_blind],
        },
        &mut *rng,
    )
    .map_err(|error| HiddenRelationError::BlindFold(error.to_string()))?;
    Ok(HiddenScalarRelationProof {
        sumcheck,
        blindfold_transcript_state,
        blindfold,
    })
}

/// Verify a hidden scalar relation from its ordered G1 commitments only.
pub fn verify_hidden_scalar_relation(
    label: &[u8],
    parameters: &DoryVerifierParameters,
    commitments: &[Bn254G1],
    expression: &RelationExpression,
    proof: &HiddenScalarRelationProof,
) -> Result<(), HiddenRelationError> {
    if commitments.is_empty() {
        return Err(HiddenRelationError::EmptyTables);
    }
    expression.validate(commitments.len())?;
    let degree = expression.degree() + 1;
    validate_capacity(
        parameters.blindfold.message_generators.len(),
        degree,
        commitments.len(),
    )?;
    let mut transcript = scalar_relation_transcript(label, commitments, expression)?;
    let zero_test_point = transcript.challenge_vector(1);
    let consistency = SumcheckProof::<Fr, Bn254G1>::Committed(proof.sumcheck.clone())
        .verify_committed_consistency(SumcheckStatement::new(1, degree), &mut transcript)
        .map_err(|error| HiddenRelationError::Sumcheck(error.to_string()))?;
    let sumcheck_point = consistency.challenges();
    let opening_coefficients = bind_evaluation_commitments(&mut transcript, commitments);
    let protocol = build_protocol_from_consistency(
        expression,
        degree,
        1,
        parameters.blindfold.message_generators.len(),
        &zero_test_point,
        &sumcheck_point,
        consistency,
        &proof.sumcheck,
        commitments,
        &opening_coefficients,
        RelationCheck::Identity,
        false,
    )?;
    if transcript.state() != proof.blindfold_transcript_state {
        return Err(HiddenRelationError::Encoding(
            "BlindFold transcript prefix mismatch".to_owned(),
        ));
    }
    protocol
        .verify::<Pedersen<Bn254G1>, _>(&proof.blindfold, &parameters.blindfold, &mut transcript)
        .map_err(|error| HiddenRelationError::BlindFold(format!("{error:?}")))
}

fn scalar_relation_transcript(
    label: &[u8],
    commitments: &[Bn254G1],
    expression: &RelationExpression,
) -> Result<Blake2bTranscript<Fr>, HiddenRelationError> {
    let mut transcript = Blake2bTranscript::<Fr>::new(b"pc-hidden-scalar-rel-v1");
    transcript.append(&Label(b"hidden_scalar_relation"));
    transcript.append(&LabelWithCount(b"relation_label", label.len() as u64));
    transcript.append_bytes(label);
    transcript.append(&LabelWithCount(
        b"scalar_commitments",
        commitments.len() as u64,
    ));
    for commitment in commitments {
        transcript.append_labeled(b"scalar_commitment", commitment);
    }
    let expression_bytes = bincode::serialize(expression)
        .map_err(|error| HiddenRelationError::Encoding(error.to_string()))?;
    transcript.append(&LabelWithCount(
        b"relation_expression",
        expression_bytes.len() as u64,
    ));
    transcript.append_bytes(&expression_bytes);
    Ok(transcript)
}
