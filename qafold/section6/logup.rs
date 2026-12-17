//! Fractional GKR for one lookup. The caller commits to the lookup data
//! before sampling the denominators and authenticates all four returned
//! leaf evaluations at the returned point in the main relation.
use super::sumcheck::{self, Rounds, eq_at, eq_table};
use crate::{Result, check, field::*, transcript::Transcript};
use serde::{Deserialize, Serialize};

// Each row holds (target numerator, target denominator, source numerator,
// source denominator). The source numerator is the lookup multiplicity.
type Row = [F; 4];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LookupProof {
    root: [Scalar; 4],
    layers: Vec<Layer>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    rounds: Rounds,
    left: [Scalar; 4],
    right: [Scalar; 4],
}

fn decode(row: &[Scalar; 4]) -> Result<Row> {
    Ok([
        row[0].field()?,
        row[1].field()?,
        row[2].field()?,
        row[3].field()?,
    ])
}

#[inline]
fn merge(left: &Row, right: &Row) -> Row {
    [
        left[0] * right[1] + right[0] * left[1],
        left[1] * right[1],
        left[2] * right[3] + right[2] * left[3],
        left[3] * right[3],
    ]
}

fn bind_root(t: &mut Transcript, log_rows: usize, root: Row) -> Result<()> {
    check(
        root[1] != F::zero() && root[3] != F::zero(),
        "zero LogUp denominator",
    )?;
    check(root[0] * root[3] == root[2] * root[1], "LogUp sums differ")?;
    let mut message = [0; 72];
    message[..8].copy_from_slice(&(log_rows as u64).to_le_bytes());
    message[8..].copy_from_slice(root.map(|v| Scalar::from(v).0).as_flattened());
    t.bytes(b"s6/logup/root/v1", &message);
    Ok(())
}

#[inline]
fn combine(values: Row, mix: F) -> F {
    values[0] + mix * (values[1] + mix * (values[2] + mix * values[3]))
}

// Branch selection is sampled after both children are fixed. Adjacent rows
// differ in bit zero, so prepend this coordinate to the sumcheck point.
fn descend(t: &mut Transcript, mut point: Vec<F>, left: Row, right: Row) -> (Vec<F>, Row) {
    let message = [left, right].map(|row| row.map(|v| Scalar::from(v).0));
    t.bytes(b"s6/logup/children", message.as_flattened().as_flattened());
    let bit = t.challenge(b"s6/logup/branch");
    point.insert(0, bit);
    let row = std::array::from_fn(|i| left[i] + bit * (right[i] - left[i]));
    (point, row)
}

pub fn prove(
    transcript: &mut Transcript,
    leaves: Vec<[F; 4]>,
) -> Result<(LookupProof, Vec<F>, [F; 4])> {
    check(leaves.len().is_power_of_two(), "invalid LogUp row count")?;
    let log_rows = leaves.len().ilog2() as usize;
    let mut levels = Vec::with_capacity(log_rows);
    let mut current = leaves;
    while current.len() > 1 {
        let next = current
            .chunks_exact(2)
            .map(|pair| merge(&pair[0], &pair[1]))
            .collect::<Vec<_>>();
        levels.push(current);
        current = next;
    }
    let mut row = current[0];
    bind_root(transcript, log_rows, row)?;
    let mut proof = LookupProof {
        root: row.map(Scalar::from),
        layers: Vec::with_capacity(log_rows),
    };
    let mut point = Vec::new();
    for children in levels.into_iter().rev() {
        let mix = transcript.challenge(b"s6/logup/mix");
        // The equality weight is multilinear and each merge is quadratic.
        // Columns 1..5 and 5..9 hold the even and odd child rows.
        let mut columns = Vec::with_capacity(9);
        columns.push(eq_table(&point));
        columns.extend((0..8).map(|_| Vec::with_capacity(children.len() / 2)));
        for pair in children.chunks_exact(2) {
            for (column, &value) in columns[1..].iter_mut().zip(pair.as_flattened()) {
                column.push(value);
            }
        }
        drop(children);
        let (rounds, reduced, evaluations) =
            sumcheck::prove(transcript, columns, 3, combine(row, mix), |v| {
                let left = [v[1], v[2], v[3], v[4]];
                let right = [v[5], v[6], v[7], v[8]];
                v[0] * combine(merge(&left, &right), mix)
            })?;
        check(evaluations.len() == 9, "invalid LogUp evaluation count")?;
        let left: Row = evaluations[1..5].try_into()?;
        let right: Row = evaluations[5..9].try_into()?;
        proof.layers.push(Layer {
            rounds,
            left: left.map(Scalar::from),
            right: right.map(Scalar::from),
        });
        (point, row) = descend(transcript, reduced, left, right);
    }
    Ok((proof, point, row))
}

/// Returns the four claims still owed by the caller. Verifying just this
/// reduction does not establish membership in a committed lookup table.
pub fn verify(
    transcript: &mut Transcript,
    log_rows: usize,
    proof: &LookupProof,
) -> Result<(Vec<F>, [F; 4])> {
    check(
        log_rows < usize::BITS as usize && proof.layers.len() == log_rows,
        "invalid LogUp depth",
    )?;
    let mut row = decode(&proof.root)?;
    bind_root(transcript, log_rows, row)?;
    let mut point = Vec::new();
    for (depth, layer) in proof.layers.iter().enumerate() {
        let mix = transcript.challenge(b"s6/logup/mix");
        let (reduced, claim) =
            sumcheck::verify(transcript, depth, 3, combine(row, mix), &layer.rounds)?;
        let left = decode(&layer.left)?;
        let right = decode(&layer.right)?;
        check(
            claim == eq_at(&point, &reduced) * combine(merge(&left, &right), mix),
            "LogUp layer terminal mismatch",
        )?;
        (point, row) = descend(transcript, reduced, left, right);
    }
    Ok((point, row))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Entries 3, 5 and 7 occur 2, 1 and 1 times. The unused entry still
    // has a nonzero denominator. Each successive group uses distinct tags.
    fn fixture(groups: usize) -> Vec<Row> {
        let mut rows = Vec::new();
        for group in 0..groups {
            let shift = F::from_u64(group as u64 * 13);
            for (target, count, source) in [(7, 2, 3), (3, 1, 5), (5, 1, 7), (3, 0, 11)] {
                rows.push([
                    F::one(),
                    F::from_u64(target) + shift,
                    F::from_u64(count),
                    F::from_u64(source) + shift,
                ]);
            }
        }
        rows
    }

    #[test]
    fn lookup_reduces_to_low_first_leaf_openings() -> Result<()> {
        for table in [vec![[F::one(); 4]], fixture(1), fixture(16)] {
            let log = table.len().ilog2() as usize;
            let mut prover = Transcript::new();
            let (proof, point, values) = prove(&mut prover, table.clone())?;
            let mut verifier = Transcript::new();
            let wire = serde_json::to_vec(&proof)?;
            let replay = verify(&mut verifier, log, &serde_json::from_slice(&wire)?)?;
            assert_eq!(replay, (point.clone(), values));
            assert_eq!(prover.state(), verifier.state());
            assert_eq!(point.len(), log);
            let mut dense = table;
            for coordinate in point {
                dense = dense
                    .chunks_exact(2)
                    .map(|pair| {
                        std::array::from_fn(|i| pair[0][i] + coordinate * (pair[1][i] - pair[0][i]))
                    })
                    .collect();
            }
            assert_eq!(dense, [values]);
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_fraction_trees_and_malformed_messages() -> Result<()> {
        assert!(prove(&mut Transcript::new(), vec![]).is_err());
        assert!(prove(&mut Transcript::new(), fixture(3)).is_err());
        let mut invalid = fixture(1);
        invalid[0][2] += F::one();
        assert!(prove(&mut Transcript::new(), invalid).is_err());
        let mut pole = fixture(1);
        pole[3][3] = F::zero();
        assert!(prove(&mut Transcript::new(), pole).is_err());
        let (proof, _, _) = prove(&mut Transcript::new(), fixture(2))?;
        let reject = |p: &LookupProof| assert!(verify(&mut Transcript::new(), 3, p).is_err());
        let mut bad = proof.clone();
        bad.root[1] = F::zero().into();
        reject(&bad);
        let mut bad = proof.clone();
        bad.layers[0].right[1] = Scalar([255; 16]);
        reject(&bad);
        let mut bad = proof.clone();
        bad.layers[2].left[0] = (bad.layers[2].left[0].field()? + F::one()).into();
        reject(&bad);
        let mut bad = proof.clone();
        bad.layers[0].rounds = proof.layers[1].rounds.clone();
        reject(&bad);
        let mut bad = proof.clone();
        bad.layers.push(proof.layers[0].clone());
        reject(&bad);
        let mut bad = proof.clone();
        bad.layers.pop();
        reject(&bad);
        let mut other = Transcript::new();
        other.bytes(b"other", b"commitments");
        assert!(verify(&mut other, 3, &proof).is_err());
        Ok(())
    }
}

impl LookupProof {
    pub(super) fn scalars(&self) -> Vec<Scalar> {
        let mut words = self.root.to_vec();
        for layer in &self.layers {
            words.extend(layer.rounds.0.iter().flatten().copied());
            words.extend(layer.left);
            words.extend(layer.right);
        }
        words
    }
}
