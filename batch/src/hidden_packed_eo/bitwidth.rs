//! The same transcript and scalar relation as the integer path, with
//! the wider stride policy and the implicit-eq reduction supplied by the bench.
use super::*;
use crate::bucketed_ip::bitwidth::packing_stride_for_bit_width;

#[allow(clippy::too_many_arguments)]
pub fn prove_hidden_bitwidth_reduction<E>(
    parameters: &DoryProverParameters,
    logical_len: usize,
    claimed: Fr,
    bit_width: usize,
    matrix_commitment: &DoryCommitment,
    outer_binding: &[u8],
    rng: &mut impl RngCore,
    reduction: impl FnOnce(
        &mut dyn PackedEoChallengeTranscript<Fr>,
    ) -> Result<
        (
            PackedEoLiteBulletProof<Fr>,
            PaddingWorkCounters,
            StreamingEoProfile,
        ),
        StreamingEoError<E>,
    >,
) -> Result<
    (
        HiddenPackedEoProof,
        HiddenPackedEoProverState,
        PaddingWorkCounters,
        StreamingEoProfile,
    ),
    HiddenPackedEoProverError<E>,
> {
    let stride = packing_stride_for_bit_width::<Fr>(logical_len, bit_width)
        .map_err(|_| HiddenPackedEoProverError::Protocol(HiddenPackedEoError::Shape))?;
    prove_with_reduction(
        parameters,
        logical_len,
        claimed,
        bit_width,
        stride,
        matrix_commitment,
        outer_binding,
        rng,
        reduction,
    )
}

pub fn verify_hidden_bitwidth_reduction(
    parameters: &DoryVerifierParameters,
    matrix_commitment: &DoryCommitment,
    logical_len: usize,
    claimed: Fr,
    bit_width: usize,
    outer_binding: &[u8],
    proof: &HiddenPackedEoProof,
) -> Result<HiddenPackedEoVerification, HiddenPackedEoError> {
    let stride = packing_stride_for_bit_width::<Fr>(logical_len, bit_width)
        .map_err(|_| HiddenPackedEoError::Shape)?;
    verify_with_stride(
        parameters,
        matrix_commitment,
        logical_len,
        claimed,
        bit_width,
        outer_binding,
        proof,
        stride,
    )
}

/// Checks endpoint linkage outside the measured component, without PCS proofs.
pub fn audit_bitwidth_endpoints(
    state: &HiddenPackedEoProverState,
    values: &[Fr],
    dense_basis: &[Fr],
    stride: usize,
) -> bool {
    let mut witness = values.to_vec();
    let mut basis = dense_basis.to_vec();
    let challenge = state.challenges[0];
    let inverse = challenge.inverse().unwrap();
    let mut powers = vec![Fr::one(); stride];
    let mut inverses = powers.clone();
    for i in 1..stride {
        powers[i] = powers[i - 1] * challenge;
        inverses[i] = inverses[i - 1] * inverse;
    }
    witness = witness
        .chunks(stride)
        .map(|row| row.iter().zip(&inverses).map(|(v, p)| *v * p).sum())
        .collect();
    basis = basis
        .chunks(stride)
        .map(|row| row.iter().zip(&powers).map(|(v, p)| *v * p).sum())
        .collect();
    for challenge in &state.challenges[stride.ilog2() as usize..] {
        let inverse = challenge.inverse().unwrap();
        witness = witness
            .chunks_exact(2)
            .map(|v| v[0] + inverse * v[1])
            .collect();
        basis = basis
            .chunks_exact(2)
            .map(|v| v[0] + *challenge * v[1])
            .collect();
    }
    witness == [state.a_reduced.value] && basis == [state.b_reduced.value]
}
