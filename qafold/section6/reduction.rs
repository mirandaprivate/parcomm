//! A fractional lookup for the point gather and a joint row sumcheck.
//! Each root is fixed before the lookup challenges, and every evaluation,
//! including the last four GKR leaf claims, is authenticated at one row.
use super::sumcheck::{eq_at, eq_table};
use super::tables::{Schema, Table};
use super::*;
use rayon::prelude::*;

const DEGREE: usize = 6;
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Reduction {
    lookup: logup::LookupProof,
    rounds: sumcheck::Rounds,
    pub(super) evaluations: Vec<Scalar>,
}

pub(super) struct Batch {
    pub point: Vec<F>,
    pub column: Vec<F>,
    pub weights: [F; 4],
    pub value: F,
}
struct Columns<'a> {
    d: &'a [F],
    x: &'a [F],
    v: F,
    g: &'a [F],
    // These two public multilinears are recomputed by the verifier.
    xi: F,
    address: F,
}
impl<'a> Columns<'a> {
    fn parse(schema: Schema, row: &'a [F]) -> Self {
        let [a, b, _, c] = schema.widths();
        let (d, rest) = row.split_at(a);
        let (x, rest) = rest.split_at(b);
        let (g, public) = rest[1..].split_at(c);
        Self {
            d,
            x,
            v: rest[0],
            g,
            xi: public[0],
            address: public[1],
        }
    }
}

fn powers(z: F, n: usize) -> Vec<F> {
    std::iter::successors(Some(F::one()), |x| Some(*x * z))
        .take(n)
        .collect()
}
struct Lookup {
    tuple: Vec<F>,
    beta: F,
}
impl Lookup {
    fn new(t: &mut Transcript, s: Schema) -> Self {
        let tuple = powers(t.nonzero(b"s6/tuple"), 2 + 2 * s.m);
        let beta = t.challenge(b"s6/pole");
        Self { tuple, beta }
    }
    fn leaves(&self, row: &Columns) -> [F; 4] {
        let target = row.g[0] * self.tuple[1] + row.d[2];
        let source = row.d[0] * (row.address + self.tuple[1] * row.xi);
        let mut td = self.beta - target;
        let mut sd = self.beta - source;
        for (i, &w) in self.tuple[2..].iter().enumerate() {
            td = td - w * row.g[1 + i];
            sd = sd - w * row.x[i];
        }
        [F::one(), td, row.d[1], sd]
    }
}

struct Relation<'a> {
    s: Schema,
    lookup: Lookup,
    y: &'a [F],
    lookup_mix: [F; 4],
    value_mix: F,
    constraints: Vec<F>,
    row_point: Vec<F>,
    u: Vec<F>,
}
impl<'a> Relation<'a> {
    fn new(t: &mut Transcript, s: Schema, lookup: Lookup, y: &'a [F]) -> Self {
        let lookup_mix = std::array::from_fn(|_| t.nonzero(b"s6/leaf-mix"));
        let value_mix = t.nonzero(b"s6/value-mix");
        let constraints = (0..=1 + s.factors().div_ceil(2))
            .map(|_| t.nonzero(b"s6/constraint"))
            .collect();
        let row_point = (0..s.log()).map(|_| t.challenge(b"s6/row")).collect();
        let u = powers(t.nonzero(b"s6/concat"), s.m.max(s.ell) + 1);
        Self {
            s,
            lookup,
            y,
            lookup_mix,
            value_mix,
            constraints,
            row_point,
            u,
        }
    }
    fn mix(&self, leaf: [F; 4]) -> F {
        leaf.into_iter()
            .zip(self.lookup_mix)
            .fold(F::zero(), |v, (l, c)| v + l * c)
    }
    fn target(&self, leaf: [F; 4], totals: [F; 2]) -> F {
        totals[0] + self.value_mix * totals[1] + self.mix(leaf)
    }
    fn evaluate(&self, row: &[F]) -> F {
        let s = self.s;
        let m = s.m;
        let c = Columns::parse(s, row);
        let d = c.d;
        let g = c.g;
        let x = &g[1..1 + 2 * m];
        let z = &g[1 + 2 * m..1 + s.factors()];
        let accum = &g[1 + s.factors()..];
        // On Boolean rows, shift is u^log2(cols). This one polynomial
        // identity checks both stable compaction and all unused Z entries.
        let mut shift = F::one();
        let mut col = F::zero();
        let mut line = F::zero();
        for h in 0..m {
            let keep = d[3 + 2 * m + h];
            shift += (self.u[h + 1] - self.u[h]) * keep;
            col += self.u[h] * keep * x[h];
            line += self.u[h] * d[3 + 3 * m + h] * x[m + h];
        }
        let packed = z
            .iter()
            .zip(&self.u)
            .fold(F::zero(), |v, (&a, &b)| v + a * b);
        let mut residual = (packed - col - shift * line) * self.constraints[0];
        // Two factors per checkpoint. At worst eq * P * (D*X) * (D*X)
        // has individual degree six, independent of the capacity.
        let mut running = g[0];
        for h in 0..s.factors() {
            if h < 2 * m {
                running *= F::one() + d[3 + h] * (x[h] - F::one());
            } else {
                let k = h - 2 * m;
                running *= F::one() + z[k] * self.y[k] + d[3 + 4 * m + k] * (self.y[k] - F::one());
            }
            if h % 2 == 1 || h + 1 == s.factors() {
                residual += (running - accum[h / 2]) * self.constraints[1 + h / 2];
                running = accum[h / 2];
            }
        }
        let mut inactive_inputs = c.v;
        for (&w, &coord) in self.lookup.tuple[2..].iter().zip(c.x) {
            inactive_inputs += w * coord;
        }
        residual += (F::one() - d[0]) * inactive_inputs * *self.constraints.last().unwrap();
        let tail = &row[row.len() - 2..];
        running
            + self.value_mix * d[0] * c.v * c.xi
            + tail[0] * self.mix(self.lookup.leaves(&c))
            + tail[1] * residual
    }
}

// Monomial batching is over matrix *slots*, while the sumcheck also
// ranges over the four higher bits of the padded bucket domain.
fn public_at(r: &[F], batch: &[F]) -> [F; 2] {
    let xi = r
        .iter()
        .zip(batch)
        .fold(F::one(), |p, (&w, &b)| p * (F::one() + w * (b - F::one())));
    let address = r
        .iter()
        .enumerate()
        .fold(F::one(), |p, (i, &w)| p + w * F::from_u64(1 << i));
    [xi, address]
}

fn batch_claim(t: &mut Transcript, s: Schema, point: Vec<F>, evaluations: &[F]) -> Batch {
    let wire: Vec<_> = evaluations
        .iter()
        .flat_map(|&x| Scalar::from(x).0)
        .collect();
    t.bytes(b"s6/row-openings", &wire);
    let column: Vec<_> = (0..s.width().next_power_of_two().ilog2())
        .map(|_| t.challenge(b"s6/column"))
        .collect();
    let coefficients = eq_table(&column);
    let weights = std::array::from_fn(|_| t.nonzero(b"s6/table-mix"));
    let mut input = evaluations;
    let mut value = F::zero();
    for (w, width) in weights.into_iter().zip(s.widths()) {
        let (row, rest) = input.split_at(width);
        input = rest;
        let eval = row
            .iter()
            .zip(&coefficients)
            .fold(F::zero(), |z, (&x, &y)| z + x * y);
        value += w * eval;
    }
    t.scalar(b"s6/joint-value", value);
    Batch {
        point,
        column,
        weights,
        value,
    }
}

pub(super) fn prove(
    t: &mut Transcript,
    s: Schema,
    tables: [Table; 4],
    batch: &[F],
    y: &[F],
    totals: [F; 2],
) -> Result<(Reduction, Batch)> {
    let mut cols: Table = tables.into_iter().flatten().collect();
    let lookup = Lookup::new(t, s);
    cols.push((0..s.rows()).map(|i| monomial_weight(i, batch)).collect());
    cols.push((1..=s.rows()).map(|i| F::from_u64(i as u64)).collect());
    let leaves = (0..s.rows())
        .into_par_iter()
        .map_init(
            || vec![F::zero(); cols.len()],
            |row, j| {
                for (v, col) in row.iter_mut().zip(&cols) {
                    *v = col[j];
                }
                lookup.leaves(&Columns::parse(s, row))
            },
        )
        .collect();
    let (proof, r, leaf) = logup::prove(t, leaves)?;
    let relation = Relation::new(t, s, lookup, y);
    cols.push(eq_table(&r));
    cols.push(eq_table(&relation.row_point));
    let (rounds, point, mut last) =
        sumcheck::prove(t, cols, DEGREE, relation.target(leaf, totals), |row| {
            relation.evaluate(row)
        })?;
    last.truncate(s.num_evals());
    let claim = batch_claim(t, s, point, &last);
    Ok((
        Reduction {
            lookup: proof,
            rounds,
            evaluations: last.into_iter().map(Into::into).collect(),
        },
        claim,
    ))
}

pub(super) fn verify(
    t: &mut Transcript,
    s: Schema,
    proof: &Reduction,
    batch: &[F],
    y: &[F],
    totals: [F; 2],
) -> Result<Batch> {
    check(
        proof.evaluations.len() == s.num_evals(),
        "wrong terminal column count",
    )?;
    let lookup = Lookup::new(t, s);
    let (r, leaf) = logup::verify(t, s.log(), &proof.lookup)?;
    let relation = Relation::new(t, s, lookup, y);
    let (point, claim) = sumcheck::verify(
        t,
        s.log(),
        DEGREE,
        relation.target(leaf, totals),
        &proof.rounds,
    )?;
    let mut row = proof
        .evaluations
        .iter()
        .map(|v| v.field())
        .collect::<Result<Vec<_>>>()?;
    row.extend(public_at(&point, batch));
    row.extend([eq_at(&point, &r), eq_at(&point, &relation.row_point)]);
    check(
        relation.evaluate(&row) == claim,
        "Section 6 terminal relation rejected",
    )?;
    Ok(batch_claim(t, s, point, &row[..s.num_evals()]))
}

impl Reduction {
    pub(super) fn scalars(&self) -> Vec<Scalar> {
        let mut words = self.lookup.scalars();
        words.extend(self.rounds.0.iter().flatten().copied());
        words.extend(&self.evaluations);
        words
    }
}
