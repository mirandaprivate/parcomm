//! Packed Laurent reduction followed by ordinary even/odd folds, over KoalaBear^4.
use crate::{
    Result, check,
    field::*,
    tbv::{FoldedQuery, Query},
    transcript::Transcript,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EoTimings {
    pub tbv_cross_terms_seconds: f64,
    pub packed_witness_seconds: f64,
    pub folded_tbv_seconds: f64,
    pub consistency_check_seconds: f64,
    pub binary_eo_seconds: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EoProof {
    pub positive: Vec<Scalar>,
    pub negative: Vec<Scalar>,
    pub rounds: Vec<[Scalar; 2]>,
    pub value: Scalar,
    pub query: Scalar,
}
pub struct Terminal {
    pub value: F,
    pub point_msb: Vec<F>,
    pub scale: F,
}
fn absorb_packed(
    transcript: &mut Transcript,
    positive: &[Scalar],
    negative: &[Scalar],
) -> Result<()> {
    transcript.object(b"packed-positive", &positive)?;
    transcript.object(b"packed-negative", &negative)
}
fn update_claim(claim: F, positive: &[Scalar], negative: &[Scalar], challenge: F) -> Result<F> {
    let inverse = inverse(challenge)?;
    let mut forward = challenge;
    let mut backward = inverse;
    let mut value = claim;
    for (&pos, &neg) in positive.iter().zip(negative) {
        value += pos.field()? * forward + neg.field()? * backward;
        forward *= challenge;
        backward *= inverse;
    }
    Ok(value)
}
fn normalized(challenges: &[F], value: F) -> Result<Terminal> {
    let mut point = Vec::new();
    let mut scale = F::one();
    for &challenge in challenges {
        let monomial = inverse(challenge)?;
        let factor = F::one() + monomial;
        point.push(monomial * inverse(factor)?);
        scale *= factor;
    }
    point.reverse();
    Ok(Terminal {
        point_msb: point,
        value,
        scale,
    })
}
// The missing odd member of the last pair is implicitly zero.
fn fold_tile(tile: &mut [F], challenge: F) {
    let even_len = tile.len() & !1;
    // Gather adjacent pairs into contiguous slices for the prepared SIMD
    // scalar multiply-add. Complete the reads in a block before moving on.
    let mut odd = [F::zero(); 512];
    for start in (0..even_len).step_by(2 * odd.len()) {
        let count = odd.len().min((even_len - start) / 2);
        for (index, value) in odd[..count].iter_mut().enumerate() {
            *value = tile[start + 2 * index + 1];
            tile[start / 2 + index] = tile[start + 2 * index];
        }
        <F as mikros_qafold::ShortExtensionField<F>>::mul_add_base_slice(
            &mut tile[start / 2..start / 2 + count],
            &odd[..count],
            challenge,
        );
    }
    if tile.len() != even_len {
        tile[even_len / 2] = tile[even_len];
    }
}

// A wave reads [start, end) and writes [start/2, ceil(end/2)). These are
// disjoint, so each worker can copy its tile while the folded data are hot.
fn fold_in_place(values: &mut Vec<F>, challenge: F) {
    const TILE: usize = 4096;
    let len = values.len();
    fold_tile(&mut values[..len.min(TILE)], challenge);
    let fold = |(dst, src): (&mut [F], &mut [F])| {
        fold_tile(src, challenge);
        dst.copy_from_slice(&src[..dst.len()]);
    };
    let mut start = TILE;
    while start < len {
        let end = (start * 2).min(len);
        let (lower, upper) = values.split_at_mut(start);
        let output = &mut lower[start / 2..end.div_ceil(2)];
        let input = &mut upper[..end - start];
        if input.len() >= 65536 {
            output
                .par_chunks_mut(TILE / 2)
                .zip(input.par_chunks_mut(TILE))
                .for_each(fold);
        } else {
            output
                .chunks_mut(TILE / 2)
                .zip(input.chunks_mut(TILE))
                .for_each(fold);
        }
        start = end;
    }
    values.truncate(len.div_ceil(2));
}

pub fn prove(
    values: &[i16],
    logical: usize,
    stride: usize,
    query: &Query,
    transcript: &mut Transcript,
) -> Result<(EoProof, Terminal, EoTimings)> {
    let mut timings = EoTimings::default();
    let stage = Instant::now();
    check(
        logical.is_power_of_two()
            && stride.is_power_of_two()
            && stride <= logical
            && stride <= 64
            && !values.is_empty()
            && values.len() <= logical,
        "invalid EO dimensions",
    )?;
    let (positive, negative) = query.cross_terms(values, stride);
    timings.tbv_cross_terms_seconds = stage.elapsed().as_secs_f64();
    eprintln!(
        "stage=tbv_cross_terms seconds={}",
        timings.tbv_cross_terms_seconds
    );
    let stage = Instant::now();
    let positive = positive.into_iter().map(Into::into).collect::<Vec<_>>();
    let negative = negative.into_iter().map(Into::into).collect::<Vec<_>>();
    absorb_packed(transcript, &positive, &negative)?;
    let challenge = transcript.fold_challenge(stride.ilog2() as usize);
    let mut challenges = Vec::new();
    let mut power = challenge;
    for _ in 0..stride.ilog2() {
        challenges.push(power);
        power = power * power;
    }
    let inverse = inverse(challenge)?;
    let powers = std::iter::successors(Some(F::one()), |p| Some(*p * inverse))
        .take(stride)
        .map(|power| power.coefficients().map(|c| c.to_canonical_u64() as i64))
        .collect::<Vec<_>>();
    // At most 64 products per coefficient (64 * 32768 * (p - 1) < 2^52).
    let mut witness = values
        .par_chunks(stride)
        .map(|row| {
            let mut acc = [0i64; 4];
            for (&value, power) in row.iter().zip(&powers) {
                for (sum, &coefficient) in acc.iter_mut().zip(power) {
                    *sum += value as i64 * coefficient;
                }
            }
            F::from_coefficients(acc.map(|v| B::from_u64(v.rem_euclid(2130706433) as u64)))
        })
        .collect::<Vec<_>>();
    timings.packed_witness_seconds = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let mut folded = FoldedQuery::new(query, &challenges);
    timings.folded_tbv_seconds = stage.elapsed().as_secs_f64();
    eprintln!("stage=folded_tbv seconds={}", timings.folded_tbv_seconds);
    let stage = Instant::now();
    let mut claim = update_claim(query.claim, &positive, &negative, challenge)?;
    timings.consistency_check_seconds = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    // The suffix remains implicitly zero, but every public round must still
    // enter the transcript, even after the active prefix reaches length one.
    let round_count = (logical / stride).ilog2() as usize;
    let mut rounds = Vec::with_capacity(round_count);
    for _ in 0..round_count {
        let cross = folded.cross(&witness);
        let round = [cross[0].into(), cross[1].into()];
        transcript.object(b"binary-cross", &round)?;
        let challenge = transcript.fold_challenge(1);
        let inv = crate::field::inverse(challenge)?;
        claim += cross[0] * challenge + cross[1] * inv;
        challenges.push(challenge);
        fold_in_place(&mut witness, inv);
        folded.advance(challenge);
        rounds.push(round);
    }
    let query_value = folded.terminal();
    check(
        witness.len() == 1
            && claim == witness[0] * query_value
            && query.evaluation(&challenges) == query_value,
        "EO terminal mismatch",
    )?;
    transcript.scalar(b"terminal-value", witness[0]);
    transcript.scalar(b"terminal-query", query_value);
    let terminal = normalized(&challenges, witness[0])?;
    timings.binary_eo_seconds = stage.elapsed().as_secs_f64();
    Ok((
        EoProof {
            positive,
            negative,
            rounds,
            value: witness[0].into(),
            query: query_value.into(),
        },
        terminal,
        timings,
    ))
}
pub fn verify(
    proof: &EoProof,
    logical: usize,
    stride: usize,
    query: &Query,
    transcript: &mut Transcript,
) -> Result<Terminal> {
    let (terminal, challenges) = replay(proof, logical, stride, query.claim, transcript)?;
    check(
        query.evaluation(&challenges) == proof.query.field()?,
        "TBV terminal evaluation rejected",
    )?;
    Ok(terminal)
}

/// Replays only the scalar folding. Callers must separately bind proof.query
/// to the TBV evaluation at the returned low-bit-first challenges.
pub(crate) fn replay(
    proof: &EoProof, logical: usize, stride: usize, initial: F, transcript: &mut Transcript,
) -> Result<(Terminal, Vec<F>)> {
    check(
        proof.positive.len() == stride - 1
            && proof.negative.len() == stride - 1
            && proof.rounds.len() == (logical / stride).ilog2() as usize,
        "EO proof dimensions",
    )?;
    absorb_packed(transcript, &proof.positive, &proof.negative)?;
    let challenge = transcript.fold_challenge(stride.ilog2() as usize);
    let mut claim = update_claim(initial, &proof.positive, &proof.negative, challenge)?;
    let mut challenges = Vec::new();
    let mut power = challenge;
    for _ in 0..stride.ilog2() {
        challenges.push(power);
        power = power * power;
    }
    for round in &proof.rounds {
        transcript.object(b"binary-cross", round)?;
        let challenge = transcript.fold_challenge(1);
        claim += round[0].field()? * challenge + round[1].field()? * inverse(challenge)?;
        challenges.push(challenge);
    }
    let value = proof.value.field()?;
    let query_value = proof.query.field()?;
    check(claim == value * query_value, "EO scalar relation rejected")?;
    transcript.scalar(b"terminal-value", value);
    transcript.scalar(b"terminal-query", query_value);
    Ok((normalized(&challenges, value)?, challenges))
}

#[cfg(test)]
mod implicit_tests {
    use super::*;
    use crate::{
        layout::{Layout, Shape},
        tbv,
    };

    #[test]
    fn implicit_eo_matches_dense_proof_and_transcript() -> Result<()> {
        // A large tensor exercises parallel tiles. Small, irregular buckets
        // cross packed row boundaries, and padding terms overlap some buckets.
        for (rows, stride) in [(1, 64), (8, 16), (4096, 2)] {
            let shapes = [
                Shape { rows, cols: 32 },
                Shape { rows: 31, cols: 31 },
                Shape { rows: 1, cols: 1 },
            ];
            let mut layout = Layout::new(&shapes)?;
            layout.logical *= 2;
            let matrices = shapes
                .iter()
                .map(|shape| {
                    (0..shape.rows * shape.cols)
                        .map(|i| if i % 3 == 0 { i16::MIN } else { i16::MAX })
                        .collect()
                })
                .collect::<Vec<Vec<i16>>>();
            let values = layout.encode(&matrices)?;
            let mut rng = Transcript::new();
            let mut point = |width: usize| {
                (0..width.next_power_of_two().ilog2())
                    .map(|_| rng.challenge(b"point"))
                    .collect::<Vec<_>>()
            };
            let points = shapes
                .iter()
                .map(|s| (point(s.rows), point(s.cols)))
                .collect::<Vec<_>>();
            let claims = tbv::evaluate_claims(&layout, &values, &points)?;
            let query = tbv::compile(&layout, &claims, &mut rng)?;
            let mut transcript = Transcript::new();
            let actual = prove(&values, layout.logical, stride, &query, &mut transcript)?.0;

            // Replay every round with a dense logical witness and dense TBV.
            let mut dense = Transcript::new();
            absorb_packed(&mut dense, &actual.positive, &actual.negative)?;
            let challenge = dense.fold_challenge(stride.ilog2() as usize);
            let mut query_values = query.fold(layout.logical, stride, challenge);
            let mut witness = values.iter().copied().map(lift).collect::<Vec<_>>();
            witness.resize(layout.logical, F::zero());
            let mut power = inverse(challenge)?;
            for _ in 0..stride.ilog2() {
                witness = witness
                    .chunks_exact(2)
                    .map(|v| v[0] + power * v[1])
                    .collect();
                power *= power;
            }
            assert_eq!(actual.rounds.len(), witness.len().ilog2() as usize);
            for round in &actual.rounds {
                let mut expected = [F::zero(); 2];
                for (v, w) in witness.chunks_exact(2).zip(query_values.chunks_exact(2)) {
                    expected[0] += v[0] * w[1];
                    expected[1] += v[1] * w[0];
                }
                assert_eq!(*round, expected.map(Scalar::from));
                dense.object(b"binary-cross", round)?;
                let r = dense.fold_challenge(1);
                let inv = inverse(r)?;
                witness = witness.chunks_exact(2).map(|v| v[0] + inv * v[1]).collect();
                query_values = query_values
                    .chunks_exact(2)
                    .map(|v| v[0] + r * v[1])
                    .collect();
            }
            assert_eq!(actual.value.field()?, witness[0]);
            assert_eq!(actual.query.field()?, query_values[0]);
            dense.scalar(b"terminal-value", witness[0]);
            dense.scalar(b"terminal-query", query_values[0]);
            assert_eq!(transcript.state(), dense.state());
        }
        Ok(())
    }
}
