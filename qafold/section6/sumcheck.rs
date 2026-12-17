//! Low-bit-first multilinear sumcheck. Messages give g(0),...,g(d).
//! The terminal check is part of the caller's relation, not this transcript.
use crate::{Result, check, field::*, transcript::Transcript};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rounds(pub Vec<Vec<Scalar>>);

pub fn eq_table(point: &[F]) -> Vec<F> {
    let mut w = vec![F::one()];
    for &x in point {
        let n = w.len();
        w.resize(n * 2, F::zero());
        for i in 0..n {
            let hi = w[i] * x;
            w[n + i] = hi;
            w[i] = w[i] - hi;
        }
    }
    w
}

pub fn eq_at(r: &[F], s: &[F]) -> F {
    debug_assert_eq!(r.len(), s.len());
    r.iter().zip(s).fold(F::one(), |z, (&x, &y)| {
        z * (x * y + (F::one() - x) * (F::one() - y))
    })
}

fn advance(t: &mut Transcript, evals: &[F], claim: F) -> Result<(F, F)> {
    check(evals[0] + evals[1] == claim, "sumcheck round rejected")?;
    let bytes: Vec<_> = evals.iter().flat_map(|&v| Scalar::from(v).0).collect();
    t.bytes(b"s6/sumcheck/g", &bytes);
    let r = t.challenge(b"s6/sumcheck/r");
    let mut next = F::zero();
    // Small fixed degree, distinct nodes in either prime field. Works
    // even when r itself happens to be one of the interpolation nodes.
    for (i, &v) in evals.iter().enumerate() {
        let mut num = v;
        let mut den = F::one();
        for j in 0..evals.len() {
            if i != j {
                num = num * (r - F::from_u64(j as u64));
                den = den * (F::from_u64(i as u64) - F::from_u64(j as u64));
            }
        }
        next += num * inverse(den)?;
    }
    Ok((r, next))
}

pub fn prove(
    t: &mut Transcript,
    mut columns: Vec<Vec<F>>,
    degree: usize,
    mut claim: F,
    eval: impl Fn(&[F]) -> F + Sync,
) -> Result<(Rounds, Vec<F>, Vec<F>)> {
    let n = columns.first().ok_or("empty sumcheck")?.len();
    check(
        (1..=8).contains(&degree) && n.is_power_of_two() && columns.iter().all(|c| c.len() == n),
        "sumcheck shape",
    )?;
    let mut rounds = vec![];
    let mut point = vec![];
    for bit in 0..n.ilog2() {
        let pairs = n >> (bit + 1);
        let values = (0..pairs.div_ceil(128))
            .into_par_iter()
            .map(|tile| {
                let mut acc = vec![F::zero(); degree + 1];
                let mut row = vec![F::zero(); columns.len()];
                let mut diff = row.clone();
                for pair in tile * 128..pairs.min((tile + 1) * 128) {
                    for (i, c) in columns.iter().enumerate() {
                        row[i] = c[pair * 2];
                        diff[i] = c[pair * 2 + 1] - row[i];
                    }
                    for x in &mut acc {
                        *x += eval(&row);
                        for (v, &d) in row.iter_mut().zip(&diff) {
                            *v += d;
                        }
                    }
                }
                acc
            })
            .reduce(
                || vec![F::zero(); degree + 1],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        let (r, next) = advance(t, &values, claim)?;
        claim = next;
        point.push(r);
        rounds.push(values.into_iter().map(Scalar::from).collect());
        columns.par_iter_mut().for_each(|col| {
            for i in 0..pairs {
                let lo = col[2 * i];
                col[i] = lo + r * (col[2 * i + 1] - lo);
            }
            col.truncate(pairs);
        });
    }
    let last: Vec<_> = columns.iter().map(|c| c[0]).collect();
    check(eval(&last) == claim, "sumcheck terminal mismatch")?;
    Ok((Rounds(rounds), point, last))
}

pub fn verify(
    t: &mut Transcript,
    log: usize,
    degree: usize,
    mut claim: F,
    rounds: &Rounds,
) -> Result<(Vec<F>, F)> {
    check(
        (1..=8).contains(&degree) && rounds.0.len() == log,
        "sumcheck length",
    )?;
    let mut point = vec![];
    for row in &rounds.0 {
        check(row.len() == degree + 1, "sumcheck degree")?;
        let values = row.iter().map(|x| x.field()).collect::<Result<Vec<_>>>()?;
        let (r, next) = advance(t, &values, claim)?;
        point.push(r);
        claim = next;
    }
    Ok((point, claim))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn folding_is_low_bit_first() -> Result<()> {
        let a: Vec<_> = (0..32).map(F::from_u64).collect();
        let total = a.iter().fold(F::zero(), |acc, &v| acc + v * v);
        let (mut proof, point, last) =
            prove(&mut Transcript::new(), vec![a.clone()], 2, total, |row| {
                row[0] * row[0]
            })?;
        let (s, claim) = verify(&mut Transcript::new(), 5, 2, total, &proof)?;
        assert_eq!(point, s);
        assert_eq!(last[0], dot(&a, &eq_table(&point)));
        assert_eq!(claim, last[0] * last[0]);
        proof.0[2].pop();
        assert!(verify(&mut Transcript::new(), 5, 2, total, &proof).is_err());
        Ok(())
    }
}
