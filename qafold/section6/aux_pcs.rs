//! Direct, unblinded interleaved RS opening for the four Section 6 tables.
//! All responses and paths are private witnesses for the outer proof.
//! No folded oracle, switch, recursive index, or Decide proof is constructed.
use crate::{
    Result, check,
    field::{B, F, Scalar, ShortBaseField, ShortFieldElement, dot},
    protocol::section6::sumcheck::{self, eq_table},
    transcript::Transcript,
};
use rayon::prelude::*;
#[path = "ligero_merkle.rs"]
mod ligero_merkle;
#[path = "ligero_profile.rs"]
mod ligero_profile;
#[path = "ligero_rs.rs"]
mod ligero_rs;
use ligero_merkle::{Tree, sample};
use ligero_profile::{DOMAIN, MAGIC, Profile};

pub struct AuxPcs {
    p: Profile,
}
pub struct AuxData {
    rows: usize,
    k: usize,
    n: usize,
    g: u64,
    messages: Vec<Vec<F>>,
    code: Vec<Vec<F>>,
    tree: Tree,
}
impl AuxData {
    pub fn root(&self) -> [u8; 32] {
        self.tree.root()
    }
}

fn unpack(input: &mut &[u8], n: usize) -> Result<Vec<F>> {
    let (data, rest) = input
        .split_at_checked(16 * n)
        .ok_or("truncated Ligero vector")?;
    *input = rest;
    data.chunks_exact(16)
        .map(|v| Scalar(v.try_into().unwrap()).field())
        .collect()
}
fn pack(buf: &mut Vec<u8>, values: &[F]) {
    for &x in values {
        buf.extend(Scalar::from(x).0);
    }
}

struct Projection {
    tx: Transcript,
    low: Vec<F>,
    eval: Vec<F>,
    random: Vec<F>,
}
impl Projection {
    fn bind(&mut self, a: &[F], b: &[F], value: F) -> Result<([u8; 32], F, F)> {
        check(dot(a, &self.low) == value, "Ligero MLE mismatch")?;
        for (tag, vec) in [(b"ligero/eval".as_slice(), a), (b"ligero/proximity", b)] {
            let mut bytes = Vec::with_capacity(vec.len() * 16);
            pack(&mut bytes, vec);
            self.tx.bytes(tag, &bytes);
        }
        let seed = self.tx.state();
        let mix = self.tx.nonzero(b"ligero/mix");
        let rho = self.tx.nonzero(b"ligero/rows");
        Ok((seed, mix, rho))
    }
}

fn combine(a: &[F], b: &[F], mix: F) -> Vec<F> {
    a.iter().zip(b).map(|(&x, &y)| x + mix * y).collect()
}

// One quadratic sumcheck batches the sampled RS equations. Its terminal
// kernel is a sum of geometric sequences, evaluated without any oracle.
fn evaluation_points(p: Profile, indices: &[usize], rho: F) -> Vec<(B, F)> {
    let mut pow = vec![B::from_u64(p.g)];
    for i in 1..p.n.ilog2() as usize {
        pow.push(pow[i - 1] * pow[i - 1]);
    }
    let mut w = F::one();
    indices
        .iter()
        .map(|&j| {
            let x = pow
                .iter()
                .enumerate()
                .filter(|(i, _)| j >> i & 1 == 1)
                .fold(B::one(), |a, (_, x)| a * *x);
            let pair = (x, w);
            w = w * rho;
            pair
        })
        .collect()
}
impl AuxPcs {
    pub fn new(rows: usize, columns: usize) -> Result<Self> {
        Self::profile(rows, [columns; 4], None)
    }
    pub fn profile(rows: usize, widths: [usize; 4], requested: Option<usize>) -> Result<Self> {
        Ok(Self {
            p: Profile::new(rows, widths, B::MODULUS as u64, requested)
                .ok_or("invalid direct Ligero geometry or interleave")?,
        })
    }
    pub fn interleave_log(&self) -> usize {
        self.p.log_interleave
    }
    pub fn k(&self) -> usize {
        self.p.k
    }
    pub fn row_log(&self) -> usize {
        self.p.rows.next_power_of_two().ilog2() as usize
    }
    pub fn column_log(&self) -> usize {
        self.p
            .widths
            .iter()
            .max()
            .unwrap()
            .next_power_of_two()
            .ilog2() as usize
    }
    pub fn parameter_digest(&self) -> [u8; 32] {
        self.p.digest()
    }
    pub fn commit(&self, table: &[Vec<F>]) -> Result<AuxData> {
        check(
            self.p.widths.contains(&table.len()),
            "incorrect auxiliary width",
        )?;
        self.commit_padded(table)
    }
    pub fn commit_padded(&self, table: &[Vec<F>]) -> Result<AuxData> {
        let p = self.p;
        let width = if p.widths.contains(&table.len()) {
            table.len()
        } else {
            *p.widths.iter().max().unwrap()
        };
        check(
            !table.is_empty() && table.len() <= width && table.iter().all(|c| c.len() == p.rows),
            "auxiliary matrix shape mismatch",
        )?;
        let splits = p.rows.next_power_of_two() / p.k;
        let messages: Vec<_> = (0..width * splits)
            .into_par_iter()
            .map(|j| {
                let mut lane = vec![F::zero(); p.k];
                if let Some(col) = table.get(j / splits) {
                    let start = (j % splits) * p.k;
                    if start < col.len() {
                        let src = &col[start..col.len().min(start + p.k)];
                        lane[..src.len()].copy_from_slice(src);
                    }
                }
                lane
            })
            .collect();
        let code: Vec<_> = messages
            .par_iter()
            .map(|m| ligero_rs::encode(m, p.n))
            .collect();
        let tree = Tree::new(&code)?;
        Ok(AuxData {
            rows: p.rows,
            k: p.k,
            n: p.n,
            g: p.g,
            messages,
            code,
            tree,
        })
    }
    fn projection(
        &self,
        roots: [[u8; 32]; 4],
        row: &[F],
        col: &[F],
        weights: [F; 4],
        value: F,
        context: &[u8],
    ) -> Result<Projection> {
        check(
            row.len() == self.row_log() && col.len() == self.column_log(),
            "wrong Ligero point",
        )?;
        check(weights != [F::zero(); 4], "empty auxiliary combination")?;
        let mut tx = Transcript::new();
        tx.bytes(b"mode", DOMAIN);
        tx.bytes(b"parameters", &self.parameter_digest());
        tx.bytes(b"context", context);
        for (root, weight) in roots.into_iter().zip(weights) {
            tx.bytes(b"root", &root);
            tx.scalar(b"weight", weight);
        }
        let point = [row, col].concat();
        for &x in &point {
            tx.scalar(b"coordinate", x);
        }
        tx.scalar(b"value", value);
        let (lo, hi) = point.split_at(self.p.k.ilog2() as usize);
        let basis = eq_table(hi);
        let mut eval = vec![];
        for (w, n) in weights.into_iter().zip(self.p.lanes()) {
            eval.extend(basis[..n].iter().map(|&x| x * w));
        }
        let random = (0..eval.len())
            .map(|_| tx.challenge(b"ligero/random"))
            .collect();
        Ok(Projection {
            tx,
            low: eq_table(lo),
            eval,
            random,
        })
    }
    pub fn open_four(
        &self,
        data: [&AuxData; 4],
        row: &[F],
        col: &[F],
        weights: [F; 4],
        value: F,
        context: &[u8],
    ) -> Result<Vec<u8>> {
        let p = self.p;
        check(
            data.iter().zip(p.lanes()).all(|(d, lanes)| {
                d.rows == p.rows && d.k == p.k && d.n == p.n && d.g == p.g && d.code.len() == lanes
            }),
            "Ligero parameter mismatch",
        )?;
        let mut pr = self.projection(data.map(AuxData::root), row, col, weights, value, context)?;
        let lanes: Vec<_> = data.iter().flat_map(|d| &d.messages).collect();
        let (a, b): (Vec<F>, Vec<F>) = (0..p.k)
            .into_par_iter()
            .map(|i| {
                lanes
                    .iter()
                    .enumerate()
                    .fold((F::zero(), F::zero()), |(a, b), (j, l)| {
                        (a + l[i] * pr.eval[j], b + l[i] * pr.random[j])
                    })
            })
            .unzip();
        let (seed, mix, rho) = pr.bind(&a, &b, value)?;
        let indices = sample(seed, p.queries, p.n);
        let mut proof = Vec::with_capacity(p.bytes());
        proof.extend(MAGIC);
        proof.extend(seed);
        pack(&mut proof, &a);
        pack(&mut proof, &b);
        for d in data {
            for &j in &indices {
                for c in &d.code {
                    proof.extend(Scalar::from(c[j]).0);
                }
                if p.depth() != 0 {
                    for sibling in d.tree.path(j) {
                        proof.extend(sibling);
                    }
                }
            }
        }
        let points = evaluation_points(p, &indices, rho);
        let kernel = points
            .par_iter()
            .fold(
                || vec![F::zero(); p.k],
                |mut z, &(x, mut w)| {
                    for zi in &mut z {
                        *zi += w;
                        w = w.mul_prime(x);
                    }
                    z
                },
            )
            .reduce(
                || vec![F::zero(); p.k],
                |mut z, t| {
                    for (a, b) in z.iter_mut().zip(t) {
                        *a += b;
                    }
                    z
                },
            );
        let msg = combine(&a, &b, mix);
        let claim = dot(&msg, &kernel);
        let (rounds, _, _) =
            sumcheck::prove(&mut pr.tx, vec![msg, kernel], 2, claim, |r| r[0] * r[1])?;
        for v in rounds.0.into_iter().flatten() {
            proof.extend(v.0);
        }
        check(
            proof.len() == p.bytes(),
            "wrong Ligero serialization length",
        )?;
        Ok(proof)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn verify_four(
        &self,
        roots: [[u8; 32]; 4],
        row: &[F],
        col: &[F],
        weights: [F; 4],
        value: F,
        context: &[u8],
        proof: &[u8],
    ) -> Result<()> {
        let p = self.p;
        check(
            proof.len() == p.bytes() && proof.starts_with(MAGIC),
            "wrong Ligero proof envelope",
        )?;
        let mut pr = self.projection(roots, row, col, weights, value, context)?;
        let mut input = &proof[40..];
        let a = unpack(&mut input, p.k)?;
        let b = unpack(&mut input, p.k)?;
        let (seed, mix, rho) = pr.bind(&a, &b, value)?;
        check(seed == proof[8..40], "wrong Ligero seed")?;
        let indices = sample(seed, p.queries, p.n);
        let weights = combine(&pr.eval, &pr.random, mix);
        let mut offset = 0;
        let mut results = vec![F::zero(); p.queries];
        for (root, n) in roots.into_iter().zip(p.lanes()) {
            let mut all = if p.depth() == 0 {
                vec![Vec::with_capacity(p.n); n]
            } else {
                vec![]
            };
            for (i, &index) in indices.iter().enumerate() {
                let entries = unpack(&mut input, n)?;
                if p.depth() == 0 {
                    for (c, &v) in all.iter_mut().zip(&entries) {
                        c.push(v);
                    }
                } else {
                    let (bytes, rest) = input.split_at(32 * p.depth());
                    input = rest;
                    let path: Vec<[u8; 32]> = bytes
                        .chunks_exact(32)
                        .map(|c| c.try_into().unwrap())
                        .collect();
                    check(
                        ligero_merkle::verify(root, index, &entries, &path),
                        "Ligero row authentication",
                    )?;
                }
                for (&v, &w) in entries.iter().zip(&weights[offset..offset + n]) {
                    results[i] += v * w;
                }
            }
            if p.depth() == 0 {
                check(Tree::new(&all)?.root() == root, "Ligero complete root")?;
            }
            offset += n;
        }
        let log = p.k.ilog2() as usize;
        let points = evaluation_points(p, &indices, rho);
        let total = points
            .iter()
            .zip(results)
            .fold(F::zero(), |s, ((_, w), y)| s + *w * y);
        let mut messages = vec![];
        for _ in 0..log {
            messages.push(
                unpack(&mut input, 3)?
                    .into_iter()
                    .map(Scalar::from)
                    .collect(),
            );
        }
        check(input.is_empty(), "trailing Ligero data")?;
        let (r, last) = sumcheck::verify(&mut pr.tx, log, 2, total, &sumcheck::Rounds(messages))?;
        let kernel = points.into_iter().fold(F::zero(), |s, (mut x, mut w)| {
            for &t in &r {
                w = w * (F::one() + t.mul_prime(x - B::one()));
                x = x * x;
            }
            s + w
        });
        check(
            last == dot(&combine(&a, &b, mix), &eq_table(&r)) * kernel,
            "Ligero RS evaluation",
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{ShortBaseField, equality_weight};

    #[test]
    fn four_roots_open_at_one_extension_point() -> Result<()> {
        let pcs = AuxPcs::new(5, 3)?;
        assert_eq!((pcs.row_log(), pcs.column_log()), (3, 2));
        let mut tx = Transcript::new();
        let mut sample = || tx.challenge(b"aux-test");
        let tables: [Vec<Vec<F>>; 4] =
            std::array::from_fn(|_| (0..3).map(|_| (0..5).map(|_| sample()).collect()).collect());
        let data = tables.each_ref().map(|cols| pcs.commit(cols).unwrap());
        let narrow = &tables[0][..1];
        let mut padded = narrow.to_vec();
        padded.resize(3, vec![F::zero(); 5]);
        assert!(pcs.commit(narrow).is_err());
        assert_eq!(
            pcs.commit_padded(narrow)?.root(),
            pcs.commit(&padded)?.root()
        );
        let roots = data.each_ref().map(AuxData::root);
        let row = [sample(), sample(), sample()];
        let col = [sample(), sample()];
        let weights = std::array::from_fn(|_| sample());
        let mut value = F::zero();
        for (table, weight) in tables.iter().zip(weights) {
            for (j, column) in table.iter().enumerate() {
                for (i, &entry) in column.iter().enumerate() {
                    value += weight
                        * entry
                        * equality_weight(i, &[row[2], row[1], row[0]])
                        * equality_weight(j, &[col[1], col[0]]);
                }
            }
        }
        let context = b"test context";
        let proof = pcs.open_four(data.each_ref(), &row, &col, weights, value, context)?;
        let verifier = AuxPcs::new(5, 3)?;
        let verify = |p: &[u8]| verifier.verify_four(roots, &row, &col, weights, value, context, p);
        verify(&proof)?;
        let mut other = weights;
        other[1] += F::one();
        assert!(
            verifier
                .verify_four(roots, &row, &col, other, value, context, &proof)
                .is_err()
        );
        assert!(
            verifier
                .verify_four(roots, &row, &col, weights, value, b"other", &proof)
                .is_err()
        );
        assert!(
            verifier
                .verify_four(
                    roots,
                    &row,
                    &col,
                    weights,
                    value + F::one(),
                    context,
                    &proof
                )
                .is_err()
        );
        assert!(
            verifier
                .verify_four(roots, &row[..2], &col, weights, value, context, &proof)
                .is_err()
        );
        assert!(
            verifier
                .verify_four(
                    roots,
                    &row,
                    &[col[1], col[0]],
                    weights,
                    value,
                    context,
                    &proof
                )
                .is_err()
        );
        let mut bad_roots = roots;
        bad_roots.swap(1, 2);
        assert!(
            verifier
                .verify_four(bad_roots, &row, &col, weights, value, context, &proof)
                .is_err()
        );
        for index in [
            0,
            8,
            40,
            40 + 16 * pcs.p.k,
            40 + 32 * pcs.p.k,
            proof.len() - 1,
        ] {
            let mut tampered = proof.clone();
            tampered[index] ^= 1;
            assert!(verify(&tampered).is_err(), "accepted corruption at {index}");
        }
        assert!(verify(&proof[..30]).is_err());
        assert!(verify(&proof[..proof.len() - 1]).is_err());
        let mut extended = proof;
        extended.push(0);
        assert!(verify(&extended).is_err());
        // Same padded shape, distinct logical height and width.
        let other = AuxPcs::new(6, 4)?;
        assert_ne!(pcs.parameter_digest(), other.parameter_digest());
        assert!(
            other
                .open_four(data.each_ref(), &row, &col, weights, value, context)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn singleton_and_duplicate_roots() -> Result<()> {
        assert!(AuxPcs::new(0, 1).is_err());
        assert!(AuxPcs::new(usize::MAX, 2).is_err());
        let pcs = AuxPcs::new(1, 1)?;
        assert!(pcs.commit(&[]).is_err());
        assert!(pcs.commit(&[vec![]]).is_err());
        let data = pcs.commit(&[vec![F::one()]])?;
        let value = F::from_u64(4);
        let proof = pcs.open_four([&data; 4], &[], &[], [F::one(); 4], value, b"")?;
        pcs.verify_four(
            [data.root(); 4],
            &[],
            &[],
            [F::one(); 4],
            value,
            b"",
            &proof,
        )?;
        Ok(())
    }

    #[test]
    fn direct_opening_checks_samples_and_projection() -> Result<()> {
        let rows = 1 << 14;
        let pcs = AuxPcs::new(rows, 4)?;
        let lanes = if B::MODULUS == 65521 { 8 } else { 4 };
        assert_eq!(pcs.p.lanes(), [lanes; 4]);
        assert_eq!(pcs.p.queries, 256);
        assert!(AuxPcs::profile(rows, [4; 4], Some(pcs.interleave_log() - 1)).is_err());
        let other = AuxPcs::profile(rows, [4; 4], Some(4))?;
        assert_ne!(pcs.parameter_digest(), other.parameter_digest());
        let data = pcs.commit(
            &(0..4)
                .map(|j| (0..rows).map(|i| F::from_u64((i + j) as u64)).collect())
                .collect::<Vec<_>>(),
        )?;
        let mut tx = Transcript::new();
        let row: Vec<_> = (0..pcs.row_log()).map(|_| tx.challenge(b"row")).collect();
        let column = std::array::from_fn::<_, 2, _>(|_| tx.challenge(b"column"));
        let weights = std::array::from_fn(|_| tx.nonzero(b"weight"));
        // The Boolean table i + j has one linear term per coordinate.
        let address = |point: &[F]| point.iter().rev().fold(F::zero(), |v, &x| v + v + x);
        let value = (address(&row) + address(&column))
            * weights.iter().fold(F::zero(), |acc, &weight| acc + weight);
        let mut proof = pcs.open_four([&data; 4], &row, &column, weights, value, b"direct")?;
        let verify = |p: &[u8]| {
            pcs.verify_four(
                [data.root(); 4],
                &row,
                &column,
                weights,
                value,
                b"direct",
                p,
            )
        };
        verify(&proof)?;
        assert_eq!(proof.len(), pcs.p.bytes());
        assert!(
            other
                .verify_four(
                    [data.root(); 4],
                    &row,
                    &column,
                    weights,
                    value,
                    b"direct",
                    &proof
                )
                .is_err()
        );
        for i in [40 + 32 * pcs.p.k, 40 + 32 * pcs.p.k + lanes * 16] {
            proof[i] ^= 1;
            assert!(verify(&proof).is_err());
            proof[i] ^= 1;
        }
        *proof.last_mut().unwrap() ^= 1;
        assert!(verify(&proof).is_err());
        Ok(())
    }
}
