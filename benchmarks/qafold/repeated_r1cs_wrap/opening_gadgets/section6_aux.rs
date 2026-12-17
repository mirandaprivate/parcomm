//! Section 6 direct Ligero verification over the four private table roots.
//! The row sumcheck supplies the point, weights, value and transcript state.
//! This verifier never constructs a fifth auxiliary root or calls QAFold.
use crate::{
    collection_transcript::Transcript,
    dispatch,
    field::PrimeField,
    hashes::{self, Digest},
    model_opening::FieldShape,
    model_pcs::allocate_root,
    pcs_algebra::{Extension, PcsAlgebra},
    sampler::sample_without_replacement,
    section6_gkr,
};
use anyhow::{Context, Result, ensure};
use binius_core::Word;
use binius_frontend::{CircuitBuilder, Wire, WitnessFiller};
use mikros_qafold::ShortBaseField;

// prepare.py copies this shared module from qafold/section6.
#[path = "../../../../qafold/section6/ligero_profile.rs"]
mod ligero_profile;
pub(crate) use ligero_profile::Profile;
use ligero_profile::{DOMAIN, MAGIC};

struct Samples {
    entries: Vec<Vec<Extension>>,
    paths: Vec<Vec<[Wire; 4]>>,
}
pub struct AuxWires {
    field: FieldShape,
    profile: Profile,
    seed: Digest,
    messages: [Vec<Extension>; 2],
    rows: [Samples; 4],
    rounds: Vec<Extension>,
}

fn algebra(b: &CircuitBuilder, f: FieldShape) -> PcsAlgebra<'_> {
    PcsAlgebra::new(b, f.modulus, f.degree, f.nonresidue)
}
fn basis(b: &CircuitBuilder, f: FieldShape, point: &[Extension]) -> Vec<Extension> {
    let prime = PrimeField::new(b, f.modulus);
    let alg = algebra(b, f);
    let mut w = vec![alg.one()];
    for x in point {
        let mut hi = Vec::with_capacity(w.len());
        for y in &mut w {
            let z = alg.mul(y, x);
            *y = prime.ext_sub(y, &z);
            hi.push(z);
        }
        w.extend(hi);
    }
    w
}
// Arbitrary physical row widths use the same 16-term repeated dot relation
// as the large PCS. The final partial block has public zero operands.
fn dot(b: &CircuitBuilder, f: FieldShape, a: &[Extension], v: &[Extension]) -> Extension {
    assert_eq!(a.len(), v.len());
    let alg = algebra(b, f);
    if !dispatch::dots_enabled() || a.len() < dispatch::DOT_TERMS {
        return alg.inner_product(a, v);
    }
    let prime = PrimeField::new(b, f.modulus);
    let terms = dispatch::DOT_TERMS;
    let block = |x: &[Extension], y: &[Extension]| {
        dispatch::ext_dot_block(b, x, y, f.modulus, f.degree, f.nonresidue)
    };
    a.chunks(terms)
        .zip(v.chunks(terms))
        .map(|(x, y)| {
            if x.len() == terms {
                return block(x, y);
            }
            let (mut x, mut y) = (x.to_vec(), y.to_vec());
            x.resize(terms, alg.zero());
            y.resize(terms, alg.zero());
            block(&x, &y)
        })
        .reduce(|x, y| prime.ext_add(&x, &y))
        .unwrap()
}
// Factor equality weights to avoid K full extension multiplications per MLE.
fn mle(b: &CircuitBuilder, f: FieldShape, v: &[Extension], point: &[Extension]) -> Extension {
    let (lo, hi) = point.split_at(point.len().div_ceil(2));
    let x = basis(b, f, lo);
    let y = basis(b, f, hi);
    let rows: Vec<_> = v.chunks_exact(x.len()).map(|r| dot(b, f, r, &x)).collect();
    dot(b, f, &rows, &y)
}

fn sample_rows(
    b: &mut CircuitBuilder,
    f: FieldShape,
    p: Profile,
    root: &Digest,
    indices: &[Wire],
    lanes: usize,
) -> Samples {
    let entries: Vec<Vec<_>> = (0..p.queries)
        .map(|_| (0..lanes).map(|_| f.alloc_private(b)).collect())
        .collect();
    let paths = if p.depth() == 0 {
        let actual = hashes::packed_tree(b, &entries, f.limb_bytes, false);
        for (word, &expected) in actual.into_iter().zip(root) {
            b.assert_eq("Ligero complete tree", word, expected);
        }
        vec![]
    } else {
        let paths: Vec<Vec<[Wire; 4]>> = (0..p.queries)
            .map(|_| {
                (0..p.depth())
                    .map(|_| std::array::from_fn(|_| b.add_witness()))
                    .collect()
            })
            .collect();
        hashes::authenticate_packed_rows(b, &entries, f.limb_bytes, false, indices, &paths, root);
        paths
    };
    Samples { entries, paths }
}

// x_j = g^index. The indices and hence these evaluation points are private.
// Evaluate the MLE of (sum_j rho^j x_j^i)_i without expanding a K-by-q matrix.
fn kernel(
    b: &CircuitBuilder,
    f: FieldShape,
    p: Profile,
    indices: &[Wire],
    powers: &[Extension],
    r: &[Extension],
) -> Extension {
    let prime = PrimeField::new(b, f.modulus);
    let alg = algebra(b, f);
    let one = prime.constant(1);
    let mut g = p.g;
    let steps: Vec<_> = (0..p.n.ilog2())
        .map(|_| {
            let v = prime.constant(g);
            g = g * g % f.modulus;
            v
        })
        .collect();
    let mut known = 1;
    let values: Vec<_> = indices
        .iter()
        .map(|&index| {
            let mut x = if p.depth() == 0 {
                let current = prime.constant(known);
                known = known * p.g % f.modulus;
                current
            } else {
                steps.iter().enumerate().fold(one, |acc, (bit, &step)| {
                    let choose = b.shl(index, 63 - bit as u32);
                    prime.mul(acc, b.select(choose, step, one))
                })
            };
            let mut acc = alg.one();
            for t in r {
                let h = prime.sub(x, one);
                let mut term: Extension = t.iter().map(|&limb| prime.mul(limb, h)).collect();
                term[0] = prime.add(term[0], one);
                acc = alg.mul(&acc, &term);
                x = prime.mul(x, x);
            }
            acc
        })
        .collect();
    dot(b, f, &values, powers)
}
fn absorb_digest(b: &mut CircuitBuilder, tx: &mut Transcript, label: &[u8], digest: &Digest) {
    let bytes = hashes::word_bytes(b, digest, 4);
    tx.fixed(b, label, &bytes);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn constrain(
    b: &mut CircuitBuilder,
    p: Profile,
    f: FieldShape,
    roots: [Digest; 4],
    point: &[Extension],
    weights: &[Extension; 4],
    value: &Extension,
    context: Digest,
) -> Result<AuxWires> {
    let log = p.k.ilog2() as usize;
    ensure!(
        point.len() == log + p.log_interleave,
        "invalid Ligero coordinates"
    );
    let (low, high) = point.split_at(log);
    let mut tx = Transcript::new(b, f.modulus)?;
    tx.constant(b, b"mode", DOMAIN);
    tx.constant(b, b"parameters", &p.digest());
    absorb_digest(b, &mut tx, b"context", &context);
    for (root, w) in roots.iter().zip(weights) {
        absorb_digest(b, &mut tx, b"root", root);
        tx.scalar(b, b"weight", w);
    }
    for x in point {
        tx.scalar(b, b"coordinate", x);
    }
    tx.scalar(b, b"value", value);
    let basis = basis(b, f, high);
    let lanes = p.lanes();
    let mut eval = Vec::new();
    for (w, n) in weights.iter().zip(lanes) {
        eval.extend(basis[..n].iter().map(|x| algebra(b, f).mul(x, w)));
    }
    let random: Vec<_> = (0..eval.len())
        .map(|_| tx.challenge(b, b"ligero/random"))
        .collect();
    let messages: [Vec<Extension>; 2] =
        std::array::from_fn(|_| (0..p.k).map(|_| f.alloc_private(b)).collect());
    algebra(b, f).assert_eq("Ligero claimed MLE", &mle(b, f, &messages[0], low), value);
    for (tag, message) in [
        (b"ligero/eval".as_slice(), &messages[0]),
        (b"ligero/proximity", &messages[1]),
    ] {
        let limbs: Vec<_> = message.iter().flatten().copied().collect();
        let bytes = hashes::word_bytes(b, &limbs, f.limb_bytes);
        tx.fixed(b, tag, &bytes);
    }
    let seed = allocate_root(b);
    for (word, computed) in seed.into_iter().zip(tx.digest()) {
        b.assert_eq("Ligero sample seed", word, computed);
    }
    let mix = tx.nonzero(b, b"ligero/mix");
    let rho = tx.nonzero(b, b"ligero/rows");
    let indices = sample_without_replacement(b, &seed, p.queries, p.n);
    let rows = std::array::from_fn(|i| sample_rows(b, f, p, &roots[i], &indices, lanes[i]));
    let alg = algebra(b, f);
    let prime = PrimeField::new(b, f.modulus);
    let mixed: Vec<_> = eval
        .iter()
        .zip(random)
        .map(|(x, y)| prime.ext_add(x, &alg.mul(&mix, &y)))
        .collect();
    let mut powers = vec![alg.one()];
    for j in 1..p.queries {
        powers.push(alg.mul(&powers[j - 1], &rho));
    }
    let claimed: Vec<_> = (0..p.queries)
        .map(|j| {
            let row: Vec<_> = rows
                .iter()
                .flat_map(|r| r.entries[j].iter().cloned())
                .collect();
            dot(b, f, &row, &mixed)
        })
        .collect();
    let total = dot(b, f, &claimed, &powers);
    let rounds: Vec<_> = (0..3 * log).map(|_| f.alloc_private(b)).collect();
    let (r, last) =
        section6_gkr::sumcheck(b, &mut tx, f, log, 2, total, &mut rounds.iter().cloned())?;
    let prime = PrimeField::new(b, f.modulus);
    let alg = algebra(b, f);
    let [a, c] = messages.each_ref().map(|m| mle(b, f, m, &r));
    let left = prime.ext_add(&a, &alg.mul(&mix, &c));
    let right = kernel(b, f, p, &indices, &powers, &r);
    alg.assert_eq("direct Ligero RS batch", &alg.mul(&left, &right), &last);
    Ok(AuxWires {
        field: f,
        profile: p,
        seed,
        messages,
        rows,
        rounds,
    })
}

fn fill_elements<F: ShortBaseField>(
    out: &mut WitnessFiller<'_>,
    f: FieldShape,
    wires: &[Extension],
    input: &mut &[u8],
) -> Result<()> {
    for w in wires {
        let (bytes, tail) = input
            .split_at_checked(16)
            .context("truncated Ligero element")?;
        f.fill(
            out,
            w,
            F::from_canonical_bytes(bytes).context("invalid Ligero scalar")?,
        );
        *input = tail;
    }
    Ok(())
}
impl AuxWires {
    pub fn fill<F: ShortBaseField>(&self, out: &mut WitnessFiller<'_>, proof: &[u8]) -> Result<()> {
        ensure!(
            proof.len() == self.profile.bytes() && proof.starts_with(MAGIC),
            "invalid Ligero envelope"
        );
        for (&w, bytes) in self.seed.iter().zip(proof[8..40].chunks_exact(4)) {
            out[w] = Word::from_u64(u32::from_le_bytes(bytes.try_into()?).into());
        }
        let mut input = &proof[40..];
        for v in &self.messages {
            fill_elements::<F>(out, self.field, v, &mut input)?;
        }
        for sample in &self.rows {
            for (i, row) in sample.entries.iter().enumerate() {
                fill_elements::<F>(out, self.field, row, &mut input)?;
                if let Some(path) = sample.paths.get(i) {
                    for w in path {
                        let (bytes, tail) = input
                            .split_at_checked(32)
                            .context("truncated Ligero path")?;
                        out.pack_bytes_le(w, bytes);
                        input = tail;
                    }
                }
            }
        }
        fill_elements::<F>(out, self.field, &self.rounds, &mut input)?;
        ensure!(input.is_empty(), "excess Ligero data");
        Ok(())
    }
}
