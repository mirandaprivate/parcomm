//! Commit-time zero-knowledge shape-validity verifier circuit for Section 6.
//!
//! Proves in zero knowledge that the persistent salted shape commitment `C_shape`
//! binds a valid, canonical-capacity BVA shape table (Booleanity, active prefixes,
//! exact & covered dimension bounds, injective base-p encoding, power-of-two tile
//! alignment, contiguous BVA allocation within 2^ell, raw count <= max_entries,
//! 2-tuple LogUp multiplicities/tags, and power-grid disjoint tiling).
//!
//! `C_shape` enters via the four public inout words, so the compiled circuit and
//! ZK setup depend only on capacity and profile parameters and are reusable.

use crate::{
    collection_transcript::Transcript,
    dispatch,
    field::PrimeField,
    hashes::{self, Digest, word_bytes},
    hidden::Capacity,
    model_collection::CollectionCircuit,
    model_opening::{FieldShape, OpeningShape},
    model_pcs::allocate_root,
    model_wire::{Config, Geometry, ModelField},
    pcs_algebra::{Extension, PcsAlgebra},
    section6::DOMAIN as CONTEXT_DOMAIN,
    section6_aux, section6_gkr, section6_relation,
};
use anyhow::{Context, Result, ensure};
use binius_core::Word;
use binius_frontend::{Circuit, CircuitBuilder, Wire, WitnessFiller};
use mikros_qafold::ShortBaseField;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

// prepare.py copies this shared module from qafold/section6.
#[path = "../../../qafold/section6/reg_layout.rs"]
mod reg_layout;
use reg_layout::{REG_DOMAIN, RegLayout};

type Root = [u8; 32];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegistrationStatement {
    pub version: u32,
    pub field: ModelField,
    pub capacity: Capacity,
    pub config: Config,
    pub parameter_digest: Root,
    pub aux_parameters: Root,
    pub reg_parameters: Root,
    pub aux_interleave_log: usize,
    pub reg_interleave_log: usize,
    pub shape_root: Root,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Private {
    salt: Root,
    roots: [Root; 4],
    scalars: Vec<[u8; 16]>,
}

pub struct RegistrationControl {
    pub circuit: Circuit,
    field: FieldShape,
    public: Root,
    digest: [Wire; 4],
    roots: [Digest; 4],
    salt: Digest,
    scalars: Vec<Extension>,
    small: section6_aux::AuxWires,
}

fn absorb(builder: &mut CircuitBuilder, t: &mut Transcript, label: &[u8], digest: Digest) {
    let bytes = hashes::word_bytes(builder, &digest, 4);
    t.fixed(builder, label, &bytes);
}

fn seal_shape(
    builder: &mut CircuitBuilder,
    f: FieldShape,
    context: Digest,
    salt: Digest,
    root: Digest,
) -> Result<Digest> {
    let mut t = Transcript::new(builder, f.modulus)?;
    t.constant(builder, b"mode", CONTEXT_DOMAIN);
    absorb(builder, &mut t, b"context", context);
    absorb(builder, &mut t, b"salt", salt);
    absorb(builder, &mut t, b"C_shape", root);
    Ok(t.digest())
}

fn const_ext(builder: &CircuitBuilder, f: FieldShape, value: u64) -> Extension {
    let mut out = vec![builder.add_constant_64(0); f.degree];
    out[0] = builder.add_constant_64(value % f.modulus);
    out
}

fn alpha_ext(builder: &CircuitBuilder, f: FieldShape) -> Extension {
    let mut out = vec![builder.add_constant_64(0); f.degree];
    out[1] = builder.add_constant_64(1);
    out
}

fn squares(ext: &PcsAlgebra<'_>, base: &Extension, count: usize) -> Vec<Extension> {
    let mut out = Vec::with_capacity(count);
    let mut cur = base.clone();
    for _ in 0..count {
        out.push(cur.clone());
        cur = ext.mul(&cur, &cur);
    }
    out
}

fn shift_next_eq(
    builder: &CircuitBuilder,
    f: FieldShape,
    s: &[Extension],
    r: &[Extension],
) -> Extension {
    let prime = PrimeField::new(builder, f.modulus);
    let ext = PcsAlgebra::new(builder, f.modulus, f.degree, f.nonresidue);
    let one = ext.one();
    let n = s.len();
    assert_eq!(n, r.len());
    let mut suffix = vec![one.clone(); n + 1];
    for k in (0..n).rev() {
        let low = prime.ext_sub(&one, &s[k]);
        let eq_k = prime.ext_add(&low, &ext.mul(&r[k], &prime.ext_sub(&s[k], &low)));
        suffix[k] = ext.mul(&suffix[k + 1], &eq_k);
    }
    let mut prefix = one.clone();
    let mut total = ext.zero();
    for k in 0..n {
        let one_m_s = prime.ext_sub(&one, &s[k]);
        let one_m_r = prime.ext_sub(&one, &r[k]);
        let step = ext.mul(&ext.mul(&prefix, &one_m_s), &ext.mul(&r[k], &suffix[k + 1]));
        total = prime.ext_add(&total, &step);
        prefix = ext.mul(&ext.mul(&prefix, &s[k]), &one_m_r);
    }
    total
}

fn eq_zero_at(builder: &CircuitBuilder, f: FieldShape, r: &[Extension]) -> Extension {
    let prime = PrimeField::new(builder, f.modulus);
    let ext = PcsAlgebra::new(builder, f.modulus, f.degree, f.nonresidue);
    let one = ext.one();
    r.iter()
        .fold(one.clone(), |p, x| ext.mul(&p, &prime.ext_sub(&one, x)))
}

fn eq_slots_at(
    builder: &CircuitBuilder,
    f: FieldShape,
    r: &[Extension],
    slots: usize,
) -> Extension {
    let prime = PrimeField::new(builder, f.modulus);
    let ext = PcsAlgebra::new(builder, f.modulus, f.degree, f.nonresidue);
    let one = ext.one();
    let bit = slots.ilog2() as usize;
    r.iter().enumerate().fold(one.clone(), |p, (i, x)| {
        let factor = if i == bit {
            x.clone()
        } else {
            prime.ext_sub(&one, x)
        };
        ext.mul(&p, &factor)
    })
}

fn batch_claim(
    builder: &mut CircuitBuilder,
    t: &mut Transcript,
    f: FieldShape,
    widths: [usize; 4],
    point: Vec<Extension>,
    evaluations: &[Extension],
) -> (Vec<Extension>, Vec<Extension>, [Extension; 4], Extension) {
    let wire = evaluations
        .iter()
        .flat_map(|v| word_bytes(builder, v, f.limb_bytes))
        .collect::<Vec<_>>();
    t.fixed(builder, b"s6/reg/row-openings", &wire);
    let width = widths.into_iter().max().unwrap().next_power_of_two();
    let column = (0..width.ilog2())
        .map(|_| t.challenge(builder, b"s6/reg/column"))
        .collect::<Vec<_>>();
    let weights: [Extension; 4] = std::array::from_fn(|_| t.nonzero(builder, b"s6/reg/table-mix"));
    let prime = PrimeField::new(builder, f.modulus);
    let ext = PcsAlgebra::new(builder, f.modulus, f.degree, f.nonresidue);
    let zero = ext.zero();
    let mut value = zero.clone();
    let mut rest = evaluations;
    for (weight, len) in weights.iter().zip(widths) {
        let (row, tail) = rest.split_at(len);
        rest = tail;
        let mut active = row.to_vec();
        for coordinate in &column {
            active = active
                .chunks(2)
                .map(|pair| {
                    let delta = prime.ext_sub(pair.get(1).unwrap_or(&zero), &pair[0]);
                    prime.ext_add(&pair[0], &ext.mul(coordinate, &delta))
                })
                .collect();
        }
        value = prime.ext_add(&value, &ext.mul(weight, &active[0]));
    }
    t.scalar(builder, b"s6/reg/joint-value", &value);
    (point, column, weights, value)
}

impl RegistrationStatement {
    fn geometry(&self) -> Result<Geometry> {
        self.capacity.validate()?;
        let c = &self.config;
        let logical_log = self.capacity.logical_log;
        ensure!(
            self.version == 2
                && c.merged_switches == 2
                && c.query_rf_bits == 100
                && (1..=7).contains(&c.interleave_log)
                && (1..=16).contains(&c.terminal_log)
                && (1..=6).contains(&c.packed_log)
                && (10..=30).contains(&c.chunk_log)
                && logical_log - c.interleave_log <= Geometry::MAX_COLUMN_INPUT_LOG
                && logical_log
                    == self.field.lanes().ilog2() as usize + 3 * c.interleave_log + c.terminal_log,
            "unsupported Section 6 registration profile"
        );
        Ok(Geometry {
            logical_log,
            interleave_log: c.interleave_log,
            packed_log: c.packed_log,
            rf_bits: c.query_rf_bits,
            terminal_log: c.terminal_log,
            merged_switches: c.merged_switches,
        })
    }
}

/// Compile the reusable commit-time shape-validity verifier circuit.
pub fn prepare<F: ShortBaseField<Extension = F>>(
    s: &RegistrationStatement,
) -> Result<RegistrationControl> {
    let g = s.geometry()?;
    let cap = s.capacity;
    let (pp, _) = CollectionCircuit::parameters::<F>(s.field, &g)?;
    let shape = OpeningShape::from_parameters(&pp)?;
    let f = shape.field;
    ensure!(
        pp.parameter_digest == s.parameter_digest && f.degree == s.field.lanes(),
        "wrong large QAFold parameters for registration"
    );
    let reg = RegLayout::new(cap.slots, cap.dimension_log, cap.logical_log, f.modulus)
        .context("unsupported Section 6 registration capacity")?;
    ensure!(
        cap.max_entries > 0 && (cap.max_entries as u128) <= (1u128 << cap.logical_log),
        "invalid Section 6 max_entries bound"
    );
    let online_widths = section6_relation::widths(cap.dimension_log, cap.logical_log);
    let online_ap = section6_aux::Profile::new(
        reg.rows(),
        online_widths,
        f.modulus,
        Some(s.aux_interleave_log),
    )
    .context("invalid online Ligero profile")?;
    ensure!(
        online_ap.digest() == s.aux_parameters,
        "incorrect online auxiliary parameters"
    );
    let expected_reg_ilog = reg
        .interleave_log(online_widths, s.aux_interleave_log)
        .context("invalid registration Ligero interleave")?;
    ensure!(
        expected_reg_ilog == s.reg_interleave_log,
        "mismatched registration Ligero interleave"
    );
    let reg_ap = section6_aux::Profile::new(
        reg.rows(),
        reg.widths(),
        f.modulus,
        Some(s.reg_interleave_log),
    )
    .context("invalid registration Ligero profile")?;
    ensure!(
        reg_ap.digest() == s.reg_parameters && reg_ap.k == online_ap.k,
        "incorrect registration auxiliary parameters"
    );

    let mut b = CircuitBuilder::new();
    let digest = std::array::from_fn(|_| b.add_inout());
    let roots: [Digest; 4] = std::array::from_fn(|_| allocate_root(&b));
    let salt = allocate_root(&b);

    // Bind raw shape root -> context -> salted C_shape -> public inout words.
    let mut ctx = Transcript::new(&mut b, f.modulus)?;
    ctx.constant(&mut b, b"mode", CONTEXT_DOMAIN);
    ctx.constant(&mut b, b"large-parameters", &s.parameter_digest);
    ctx.constant(&mut b, b"aux-parameters", &s.aux_parameters);
    absorb(&mut b, &mut ctx, b"shape-oracle", roots[0]);
    let c_shape = seal_shape(&mut b, f, ctx.digest(), salt, roots[0])?;
    for (wire, &public_word) in hashes::quad_words(&b, &c_shape).into_iter().zip(&digest) {
        b.assert_eq("Section 6 public shape commitment", wire, public_word);
    }

    // Registration transcript matching qafold/section6/shape_validity.rs.
    let mut t = Transcript::new(&mut b, f.modulus)?;
    t.constant(&mut b, b"mode", REG_DOMAIN);
    absorb(&mut b, &mut t, b"prior/shape", c_shape);
    t.constant(&mut b, b"max-entries", &cap.max_entries.to_le_bytes());
    let omega_raw = t.fold_challenge(&mut b, 1);
    let theta_raw = t.fold_challenge(&mut b, 1);
    let phi_raw = t.fold_challenge(&mut b, 1);
    let (omega, theta, phi) = {
        let prime = PrimeField::new(&b, f.modulus);
        let zero = PcsAlgebra::new(&b, f.modulus, f.degree, f.nonresidue).zero();
        (
            prime.ext_sub(&zero, &omega_raw),
            prime.ext_sub(&zero, &theta_raw),
            prime.ext_sub(&zero, &phi_raw),
        )
    };
    absorb(&mut b, &mut t, b"s6/reg/r0", roots[1]);
    absorb(&mut b, &mut t, b"s6/reg/r1", roots[2]);
    absorb(&mut b, &mut t, b"s6/reg/r2", roots[3]);

    let log = reg.log();
    let num_scalars =
        4 + (0..log).map(|depth| 4 * depth + 8).sum::<usize>() + 5 * log + reg.num_evals();
    let scalars: Vec<_> = (0..num_scalars).map(|_| f.alloc_private(&b)).collect();
    let mut input = scalars.iter().cloned();

    let tuple_z = t.nonzero(&mut b, b"s6/reg/tuple");
    let pole = t.challenge(&mut b, b"s6/reg/pole");
    let (lookup_point, leaf) = section6_gkr::lookup(&mut b, &mut t, f, log, &mut input)?;
    let leaf_mix: [Extension; 4] = std::array::from_fn(|_| t.nonzero(&mut b, b"s6/reg/leaf-mix"));
    let row_point: Vec<_> = (0..log)
        .map(|_| t.challenge(&mut b, b"s6/reg/row"))
        .collect();
    let shift_point: Vec<_> = (0..log)
        .map(|_| t.challenge(&mut b, b"s6/reg/shift"))
        .collect();
    let row_gamma = t.nonzero(&mut b, b"s6/reg/row-gamma");
    let shift_gamma = t.nonzero(&mut b, b"s6/reg/shift-gamma");
    let zero_gamma = t.nonzero(&mut b, b"s6/reg/zero-gamma");
    let slots_alpha = t.nonzero(&mut b, b"s6/reg/slots-alpha");
    let grid_alpha = t.nonzero(&mut b, b"s6/reg/grid-alpha");

    let target = {
        let ext = PcsAlgebra::new(&b, f.modulus, f.degree, f.nonresidue);
        ext.inner_product(&leaf, &leaf_mix)
    };
    let (point, claim) = section6_gkr::sumcheck(&mut b, &mut t, f, log, 4, target, &mut input)?;
    let evaluations: Vec<_> = input.by_ref().take(reg.num_evals()).collect();
    ensure!(
        evaluations.len() == reg.num_evals() && input.next().is_none(),
        "mismatched registration scalar count"
    );

    // Terminal degree-4 identity check matching RegRelation::evaluate.
    check_terminal_relation(
        &b,
        f,
        reg,
        cap.max_entries,
        &omega,
        &theta,
        &phi,
        &tuple_z,
        &pole,
        &leaf_mix,
        &lookup_point,
        &row_point,
        &shift_point,
        &row_gamma,
        &shift_gamma,
        &zero_gamma,
        &slots_alpha,
        &grid_alpha,
        &point,
        &evaluations,
        &claim,
    );

    let (row_pt, col_pt, weights, value) =
        batch_claim(&mut b, &mut t, f, reg.widths(), point, &evaluations);
    let mut full_point = row_pt;
    full_point.extend(col_pt);
    let small = section6_aux::constrain(
        &mut b,
        reg_ap,
        f,
        roots,
        &full_point,
        &weights,
        &value,
        t.digest(),
    )?;
    dispatch::finalize(&b, &digest, &shape.rounds);

    Ok(RegistrationControl {
        circuit: b.build(),
        field: f,
        public: s.shape_root,
        digest,
        roots,
        salt,
        scalars,
        small,
    })
}

#[allow(clippy::too_many_arguments)]
fn check_terminal_relation(
    b: &CircuitBuilder,
    f: FieldShape,
    r: RegLayout,
    max_entries: u64,
    omega: &Extension,
    theta: &Extension,
    phi: &Extension,
    tuple_z: &Extension,
    pole: &Extension,
    leaf_mix: &[Extension; 4],
    lookup_point: &[Extension],
    row_point: &[Extension],
    shift_point: &[Extension],
    row_gamma: &Extension,
    shift_gamma: &Extension,
    zero_gamma: &Extension,
    slots_alpha: &Extension,
    grid_alpha: &Extension,
    point: &[Extension],
    evaluations: &[Extension],
    claim: &Extension,
) {
    let prime = PrimeField::new(b, f.modulus);
    let ext = PcsAlgebra::new(b, f.modulus, f.degree, f.nonresidue);
    let one = ext.one();
    let zero = ext.zero();
    let dbl = |x: &Extension| prime.ext_add(x, x);
    let pack_le = |bits: &[Extension]| {
        let (high, low) = bits.split_last().expect("nonempty digit");
        low.iter()
            .rev()
            .fold(high.clone(), |acc, bit| prime.ext_add(&dbl(&acc), bit))
    };

    let [ws, w0, w1, w2] = r.widths();
    let (shape, rest) = evaluations.split_at(ws);
    let (r0, rest) = rest.split_at(w0);
    let (r1, r2) = rest.split_at(w1);
    assert_eq!(r2.len(), w2);

    let m = r.m;
    let ell = r.ell;
    let s_active = &shape[0];
    let mult = &shape[1];
    let d_tag = &shape[2];
    let col_off = &shape[3..3 + m];
    let row_off = &shape[3 + m..3 + 2 * m];
    let col_pref = &shape[3 + 2 * m..3 + 3 * m];
    let row_pref = &shape[3 + 3 * m..3 + 4 * m];
    let bva_off = &shape[3 + 4 * m..3 + 4 * m + ell];
    let exact_rows_enc = &shape[3 + 4 * m + ell];
    let exact_cols_enc = &shape[4 + 4 * m + ell];

    let s_last = &r0[0];
    let r_m1 = &r0[r.r_m1()];
    let c_m1 = &r0[r.c_m1()];
    let cov_r_m1 = &r0[r.cov_r_m1()];
    let cov_c_m1 = &r0[r.cov_c_m1()];
    let pad_r = &r0[r.pad_r()];
    let pad_c = &r0[r.pad_c()];
    let pad_r_carry = &r0[r.pad_r_carry()];
    let pad_c_carry = &r0[r.pad_c_carry()];
    let hi_r = &r0[r.hi_r()];
    let hi_c = &r0[r.hi_c()];
    let cov_r_ck = &r0[r.cov_r_ck()];
    let cov_c_ck = &r0[r.cov_c_ck()];

    let d_active = &r1[0];
    let d_last = &r1[1];
    let w_bkt = &r1[2];
    let bva_pref = &r1[r.bva_pref()];
    let bva_carry = &r1[r.bva_carry()];
    let raw_prefix = &r1[r.raw_prefix()];
    let raw_slack = &r1[r.raw_slack()];
    let raw_carries = &r1[r.raw_carries()];
    let bkt_r_ck = &r1[r.bkt_r_ck()];
    let bkt_c_ck = &r1[r.bkt_c_ck()];
    let bkt_area_r = &r1[r.bkt_area_r()];
    let bkt_area_c = &r1[r.bkt_area_c()];

    // Public multilinears evaluated at sumcheck point.
    let index = pack_le(point);
    let address = prime.ext_add(&one, &index);
    let omega_pows = squares(&ext, omega, r.log());
    let w_mat = ext.mul(
        omega,
        &point
            .iter()
            .zip(&omega_pows)
            .fold(one.clone(), |p, (w, bp)| {
                let factor = prime.ext_add(&one, &ext.mul(w, &prime.ext_sub(bp, &one)));
                ext.mul(&p, &factor)
            }),
    );
    let leaf_eq = section6_gkr::eq_at(b, f, point, lookup_point);
    let row_eq = section6_gkr::eq_at(b, f, point, row_point);
    let shift_curr = section6_gkr::eq_at(b, f, point, shift_point);
    let shift_prev = shift_next_eq(b, f, shift_point, point);
    let eq_0 = eq_zero_at(b, f, point);
    let eq_slots = eq_slots_at(b, f, point, r.slots);

    let theta_pows = squares(&ext, theta, m + 1);
    let phi_pows = squares(&ext, phi, m + 1);
    let alpha = if r.max_q1 > 0 {
        alpha_ext(b, f)
    } else {
        zero.clone()
    };

    let mut res = zero.clone();
    let mut push = |c: &Extension| {
        res = prime.ext_add(&ext.mul(&res, row_gamma), c);
    };
    let bool_check = |x: &Extension| ext.mul(x, &prime.ext_sub(&one, x));

    // 1. Booleanity.
    push(&bool_check(s_active));
    for x in &shape[3..3 + 4 * m + ell] {
        push(&bool_check(x));
    }
    for x in &r0[..r.cov_r_ck().start] {
        push(&bool_check(x));
    }
    push(&bool_check(d_active));
    push(&bool_check(d_last));
    for x in &r1[r.bva_pref().start..r.bkt_r_ck().start] {
        push(&bool_check(x));
    }
    if r.max_q1 == 0 {
        push(&r2[0]);
    } else {
        for x in r2 {
            push(&bool_check(x));
        }
    }

    // 2. Inactive-row zeroing.
    let inv_s = prime.ext_sub(&one, s_active);
    push(&ext.mul(&inv_s, s_last));
    push(&ext.mul(&ext.mul(&inv_s, &prime.ext_sub(&one, &eq_slots)), mult));
    push(&ext.mul(&inv_s, exact_rows_enc));
    push(&ext.mul(&inv_s, exact_cols_enc));
    for x in &r0[1..r.cov_r_ck().start] {
        push(&ext.mul(&inv_s, x));
    }
    if r.max_q1 > 0 {
        for x in r2 {
            push(&ext.mul(&inv_s, x));
        }
    }

    let inv_d = prime.ext_sub(&one, d_active);
    let non_last = prime.ext_sub(d_active, d_last);
    let inv_non_last = prime.ext_sub(&one, &non_last);
    let inv_s_last = prime.ext_sub(&one, s_last);
    push(&ext.mul(&inv_d, d_last));
    push(&ext.mul(&inv_d, d_tag));
    push(&ext.mul(&inv_d, w_bkt));
    for x in &shape[3..3 + 4 * m + ell] {
        push(&ext.mul(&inv_d, x));
    }
    for x in bva_pref {
        push(&ext.mul(&inv_d, x));
    }
    for x in bva_carry {
        push(&ext.mul(&inv_non_last, x));
    }
    for x in raw_prefix {
        push(&ext.mul(&inv_s, x));
    }
    for x in raw_slack {
        push(&ext.mul(&inv_s_last, x));
    }
    for x in raw_carries {
        push(&ext.mul(&inv_s, x));
    }

    // 3. Matrix dimension bounds, exact base-p encoding, and covered-grid checkpoints.
    for (axis, m1, cov_m1, pad, pad_c, hi, exact_enc, base, pows, ck) in [
        (
            0usize,
            r_m1,
            cov_r_m1,
            pad_r,
            pad_r_carry,
            hi_r,
            exact_rows_enc,
            theta,
            &theta_pows,
            cov_r_ck,
        ),
        (
            1usize,
            c_m1,
            cov_c_m1,
            pad_c,
            pad_c_carry,
            hi_c,
            exact_cols_enc,
            phi,
            &phi_pows,
            cov_c_ck,
        ),
    ] {
        for k in 0..m {
            let mut sum = prime.ext_add(&m1[k], &pad[k]);
            if k > 0 {
                sum = prime.ext_add(&sum, &pad_c[k - 1]);
            }
            sum = prime.ext_sub(&sum, &cov_m1[k]);
            if k + 1 < m {
                sum = prime.ext_sub(&sum, &dbl(&pad_c[k]));
            }
            push(&sum);
        }
        push(&prime.ext_sub(&hi[m - 1], &m1[m - 1]));
        for k in 0..m - 1 {
            let or_k = prime.ext_sub(
                &prime.ext_add(&m1[k], &hi[k + 1]),
                &ext.mul(&m1[k], &hi[k + 1]),
            );
            push(&prime.ext_sub(&hi[k], &or_k));
        }
        for k in 0..m {
            push(&ext.mul(&cov_m1[k], &prime.ext_sub(&one, &hi[k])));
        }
        if r.max_q1 == 0 {
            let bits_val = pack_le(m1);
            let val = prime.ext_add(s_active, &bits_val);
            push(&prime.ext_sub(exact_enc, &val));
        } else {
            let sel = &r2[r.q_sel(axis)];
            let q0 = &r2[r.q_q0(axis)];
            let diff = &r2[r.q_diff(axis)];
            let dc = &r2[r.q_diff_carry(axis)];
            let ic = &r2[r.q_inc_carry(axis)];
            let ac = &r2[r.q_add_carry(axis)];
            let sum_sel = sel.iter().fold(zero.clone(), |a, x| prime.ext_add(&a, x));
            push(&bool_check(&sum_sel));
            let mut r_bits = Vec::with_capacity(m + 1);
            for k in 0..m {
                let prev_ic = if k == 0 { s_active } else { &ic[k - 1] };
                let rb = prime.ext_sub(&prime.ext_add(&m1[k], prev_ic), &dbl(&ic[k]));
                push(&bool_check(&rb));
                r_bits.push(rb);
            }
            r_bits.push(ic[m - 1].clone());
            let p_m1 = r.modulus - 1;
            for k in 0..r.p_bits {
                let mut term = prime.ext_add(&q0[k], &diff[k]);
                if k > 0 {
                    term = prime.ext_add(&term, &dc[k - 1]);
                }
                if (p_m1 >> k) & 1 == 1 {
                    term = prime.ext_sub(&term, s_active);
                }
                if k + 1 < r.p_bits {
                    term = prime.ext_sub(&term, &dbl(&dc[k]));
                }
                push(&term);
            }
            for k in 0..=m {
                let mut term = if k < r.p_bits {
                    q0[k].clone()
                } else {
                    zero.clone()
                };
                for u in 1..=r.max_q1 {
                    if ((u as u64 * r.modulus) >> k) & 1 == 1 {
                        term = prime.ext_add(&term, &sel[u - 1]);
                    }
                }
                if k > 0 {
                    term = prime.ext_add(&term, &ac[k - 1]);
                }
                term = prime.ext_sub(&term, &r_bits[k]);
                if k < m {
                    term = prime.ext_sub(&term, &dbl(&ac[k]));
                }
                push(&term);
            }
            let q0_val = pack_le(q0);
            let mut q1_val = zero.clone();
            for u in 1..=r.max_q1 {
                let scaled = ext.mul(&sel[u - 1], &const_ext(b, f, u as u64));
                q1_val = prime.ext_add(&q1_val, &scaled);
            }
            let enc = prime.ext_add(&q0_val, &ext.mul(&q1_val, &alpha));
            push(&prime.ext_sub(exact_enc, &enc));
        }
        // Bind each covered dimension before the grid challenges. A 15-bit
        // digit is injective in both supported base fields.
        let start = 5 + 4 * m + ell + axis * m.div_ceil(15);
        for (idx, bits) in cov_m1.chunks(15).enumerate() {
            push(&prime.ext_sub(&shape[start + idx], &pack_le(bits)));
        }
        let mut running = ext.mul(s_active, base);
        for k in 0..m {
            let factor = prime.ext_add(&one, &ext.mul(&cov_m1[k], &prime.ext_sub(&pows[k], &one)));
            running = ext.mul(&running, &factor);
            if k % 2 == 1 || k + 1 == m {
                push(&prime.ext_sub(&running, &ck[k / 2]));
                running = ck[k / 2].clone();
            }
        }
    }

    // 4. Bucket descriptor relations.
    for k in 0..m - 1 {
        push(&ext.mul(&col_pref[k + 1], &prime.ext_sub(&one, &col_pref[k])));
        push(&ext.mul(&row_pref[k + 1], &prime.ext_sub(&one, &row_pref[k])));
    }
    for k in 0..r.pref_w - 1 {
        push(&ext.mul(&bva_pref[k + 1], &prime.ext_sub(&one, &bva_pref[k])));
    }
    for k in 0..m {
        push(&ext.mul(&col_off[k], &col_pref[k]));
        push(&ext.mul(&row_off[k], &row_pref[k]));
    }
    for k in 0..r.pref_w {
        push(&ext.mul(&bva_off[k], &bva_pref[k]));
    }
    let col_w = col_pref
        .iter()
        .fold(zero.clone(), |a, x| prime.ext_add(&a, x));
    let row_w = row_pref
        .iter()
        .fold(zero.clone(), |a, x| prime.ext_add(&a, x));
    let bva_w = bva_pref
        .iter()
        .fold(zero.clone(), |a, x| prime.ext_add(&a, x));
    push(&prime.ext_sub(&prime.ext_add(&col_w, &row_w), &bva_w));

    let bva_len_onehot: Vec<Extension> = (0..=ell)
        .map(|k| {
            if k == 0 {
                ext.mul(d_active, &prime.ext_sub(&one, &bva_pref[0]))
            } else if k < r.pref_w {
                ext.mul(&bva_pref[k - 1], &prime.ext_sub(&one, &bva_pref[k]))
            } else if k == r.pref_w {
                bva_pref[r.pref_w - 1].clone()
            } else {
                zero.clone()
            }
        })
        .collect();
    push(&ext.mul(&non_last, &bva_len_onehot[ell]));

    for (off, pref, pows, ck, area) in [
        (row_off, row_pref, &theta_pows, bkt_r_ck, bkt_area_r),
        (col_off, col_pref, &phi_pows, bkt_c_ck, bkt_area_c),
    ] {
        let mut running = d_active.clone();
        for k in 0..m {
            let factor = prime.ext_add(&one, &ext.mul(&off[k], &prime.ext_sub(&pows[k], &one)));
            running = ext.mul(&running, &factor);
            if k % 2 == 1 || k + 1 == m {
                push(&prime.ext_sub(&running, &ck[k / 2]));
                running = ck[k / 2].clone();
            }
        }
        let mut one_minus_len = ext.mul(
            &ext.mul(d_active, &prime.ext_sub(&one, &pref[0])),
            &prime.ext_sub(&one, &pows[0]),
        );
        for k in 1..m {
            let oh = ext.mul(&pref[k - 1], &prime.ext_sub(&one, &pref[k]));
            let term = ext.mul(&oh, &prime.ext_sub(&one, &pows[k]));
            one_minus_len = prime.ext_add(&one_minus_len, &term);
        }
        one_minus_len = prime.ext_add(
            &one_minus_len,
            &ext.mul(&pref[m - 1], &prime.ext_sub(&one, &pows[m])),
        );
        push(&prime.ext_sub(area, &ext.mul(&running, &one_minus_len)));
    }

    // 5. Shift constraints.
    let mut shift_a = prime.ext_add(
        &ext.mul(&prime.ext_sub(s_active, s_last), shift_gamma),
        &non_last,
    );
    let mut shift_b = prime.ext_add(&ext.mul(s_active, shift_gamma), d_active);
    for k in 0..ell {
        let mut inner = prime.ext_add(&bva_off[k], &bva_len_onehot[k]);
        if k > 0 {
            inner = prime.ext_add(&inner, &bva_carry[k - 1]);
        }
        if k + 1 < ell {
            inner = prime.ext_sub(&inner, &dbl(&bva_carry[k]));
        }
        let a_k = ext.mul(&non_last, &inner);
        shift_a = prime.ext_add(&ext.mul(&shift_a, shift_gamma), &a_k);
        shift_b = prime.ext_add(&ext.mul(&shift_b, shift_gamma), &bva_off[k]);
    }

    // Count exact matrix entries separately from the padded BVA offsets.
    // Adding the active bit to digit zero allows 16 without another carry.
    let dimension = |bits: &[Extension]| {
        let mut digits: Vec<_> = bits.chunks(4).map(pack_le).collect();
        digits[0] = prime.ext_add(&digits[0], s_active);
        digits
    };
    let r_digits = dimension(r_m1);
    let c_digits = dimension(c_m1);
    let prefixes: Vec<_> = raw_prefix.chunks(4).map(pack_le).collect();
    let slack: Vec<_> = raw_slack.chunks(4).map(pack_le).collect();
    let carries: Vec<_> = raw_carries.chunks(8).map(pack_le).collect();
    for k in 0..r.raw_limbs() {
        let prefix = prefixes.get(k).unwrap_or(&zero);
        let mut a_k = prefix.clone();
        for (i, x) in r_digits.iter().enumerate().take(k + 1) {
            if let Some(y) = c_digits.get(k - i) {
                a_k = prime.ext_add(&a_k, &ext.mul(x, y));
            }
        }
        if let Some(digit) = slack.get(k) {
            a_k = prime.ext_add(&a_k, digit);
        }
        if k > 0 {
            a_k = prime.ext_add(&a_k, &carries[k - 1]);
        }
        if let Some(carry) = carries.get(k) {
            let times_16 = (0..4).fold(carry.clone(), |x, _| dbl(&x));
            a_k = prime.ext_sub(&a_k, &times_16);
        }
        let bound = (max_entries >> (4 * k)) & 15;
        if bound != 0 {
            a_k = prime.ext_sub(&a_k, &ext.mul(s_last, &const_ext(b, f, bound)));
        }
        shift_a = prime.ext_add(&ext.mul(&shift_a, shift_gamma), &a_k);
        shift_b = prime.ext_add(&ext.mul(&shift_b, shift_gamma), prefix);
    }

    // 6. Row-0 boundary constraints.
    let mut zero_res = prime.ext_add(
        &ext.mul(&prime.ext_sub(s_active, &one), zero_gamma),
        &prime.ext_sub(d_active, &one),
    );
    for off_k in bva_off {
        zero_res = prime.ext_add(&ext.mul(&zero_res, zero_gamma), off_k);
    }
    for bit in raw_prefix {
        zero_res = prime.ext_add(&ext.mul(&zero_res, zero_gamma), bit);
    }

    // 7-9. Combine power-grid sum, LogUp leaves, residuals, shifts, and boundaries.
    let tuple_z2 = ext.mul(tuple_z, tuple_z);
    let target_tuple = prime.ext_add(
        &prime.ext_add(d_active, &ext.mul(tuple_z, d_tag)),
        &ext.mul(&tuple_z2, w_bkt),
    );
    let source_inner = prime.ext_add(
        &prime.ext_add(&one, &ext.mul(tuple_z, &address)),
        &ext.mul(&tuple_z2, &w_mat),
    );
    let source_tuple = ext.mul(s_active, &source_inner);
    let leaves = [
        one.clone(),
        prime.ext_sub(pole, &target_tuple),
        mult.clone(),
        prime.ext_sub(pole, &source_tuple),
    ];
    let lookup_term = ext.mul(&leaf_eq, &ext.inner_product(&leaves, leaf_mix));

    let cov_r_last = cov_r_ck.last().unwrap();
    let cov_c_last = cov_c_ck.last().unwrap();
    let bkt_prod = ext.mul(w_bkt, &ext.mul(bkt_area_r, bkt_area_c));
    let mat_prod = ext.mul(
        &ext.mul(s_active, &w_mat),
        &ext.mul(
            &prime.ext_sub(&one, cov_r_last),
            &prime.ext_sub(&one, cov_c_last),
        ),
    );
    let grid_term = ext.mul(grid_alpha, &prime.ext_sub(&bkt_prod, &mat_prod));

    let total = prime.ext_add(&grid_term, &lookup_term);
    let total = prime.ext_add(&total, &ext.mul(&row_eq, &res));
    let total = prime.ext_add(&total, &ext.mul(&shift_curr, &shift_a));
    let total = prime.ext_sub(&total, &ext.mul(&shift_prev, &shift_b));
    let total = prime.ext_add(&total, &ext.mul(&eq_0, &zero_res));
    let total = prime.ext_add(&total, &ext.mul(&eq_slots, &ext.mul(slots_alpha, s_active)));
    ext.assert_eq("Section 6 shape-validity terminal relation", &total, claim);
}

impl RegistrationControl {
    pub fn fill<F: ShortBaseField<Extension = F>>(&self, dir: &Path) -> Result<WitnessFiller<'_>> {
        self.fill_with_digest::<F>(self.public, dir)
    }

    pub fn fill_for_statement<F: ShortBaseField<Extension = F>>(
        &self,
        statement: &RegistrationStatement,
        dir: &Path,
    ) -> Result<WitnessFiller<'_>> {
        self.fill_with_digest::<F>(statement.shape_root, dir)
    }

    fn fill_with_digest<F: ShortBaseField<Extension = F>>(
        &self,
        public: Root,
        dir: &Path,
    ) -> Result<WitnessFiller<'_>> {
        let field = self.field;
        ensure!(
            F::MODULUS == field.modulus as u128,
            "wrong native witness field"
        );
        let v: Private = serde_json::from_slice(&fs::read(dir.join("registration_private.json"))?)?;
        ensure!(
            v.scalars.len() == self.scalars.len(),
            "wrong Section 6 registration scalar count"
        );
        let mut out = self.circuit.new_witness_filler();
        out.pack_bytes_le(&self.digest, &public);
        for (dst, src) in self
            .roots
            .iter()
            .zip(v.roots)
            .chain(std::iter::once((&self.salt, v.salt)))
        {
            for (&wire, bytes) in dst.iter().zip(src.chunks_exact(4)) {
                out[wire] = Word(u32::from_le_bytes(bytes.try_into()?) as u64);
            }
        }
        for (wires, bytes) in self.scalars.iter().zip(v.scalars) {
            field.fill(
                &mut out,
                wires,
                F::from_canonical_bytes(&bytes).context("invalid registration scalar")?,
            );
        }
        self.small
            .fill::<F>(&mut out, &fs::read(dir.join("registration_small.bin"))?)?;
        self.circuit.populate_wire_witness(&mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{F65521, KOALA_BEAR};

    #[test]
    fn registration_and_opening_share_packed_shape_columns() {
        for modulus in [F65521, KOALA_BEAR] {
            for m in 4..=30 {
                for ell in [10, 37] {
                    let Some(r) = RegLayout::new(1, m, ell, modulus) else {
                        continue;
                    };
                    let shape = 5 + 4 * m + ell + 2 * m.div_ceil(15);
                    assert_eq!(r.widths()[0], shape);
                    assert_eq!(section6_relation::widths(m, ell)[0], shape);
                    assert_eq!(r.raw_carries().len(), 8 * (r.raw_limbs() - 1));
                    assert_eq!(r.raw_carries().end, r.bkt_r_ck().start);
                    assert_eq!(r.bkt_area_c() + 1, r.widths()[2]);
                }
            }
        }
    }

    #[test]
    fn terminal_binds_covered_dimensions_and_counts_unpadded_entries() -> Result<()> {
        // Synthetic terminal row with one 16 x 32 bucket for a 16 x 19 matrix.
        // The 304 raw entries fit the bound of 305, while the padded length
        // 512 exceeds it. The native greedy partition can use smaller tiles.
        let (m, ell) = (5, 10);
        for modulus in [F65521, KOALA_BEAR] {
            let r = RegLayout::new(1, m, ell, modulus).unwrap();
            let [ws, w0, w1, _] = r.widths();
            let mut row = vec![0u64; r.num_evals()];
            let (shape, rest) = row.split_at_mut(ws);
            let (r0, rest) = rest.split_at_mut(w0);
            let r1 = &mut rest[..w1];
            shape[..3].fill(1);
            shape[3 + 2 * m..3 + 3 * m + 4].fill(1);
            shape[ws - 4..].copy_from_slice(&[16, 19, 15, 31]);
            r0[0] = 1;
            for (range, value) in [
                (r.r_m1(), 15u64),
                (r.c_m1(), 18),
                (r.cov_r_m1(), 15),
                (r.cov_c_m1(), 31),
                (r.pad_c(), 13),
                (r.hi_r(), 15),
                (r.hi_c(), 31),
            ] {
                for (k, bit) in r0[range].iter_mut().enumerate() {
                    *bit = (value >> k) & 1;
                }
            }
            let rows = (1 << 16) % modulus;
            let cols = 3u64.pow(32) % modulus;
            r0[r.cov_r_ck()].copy_from_slice(&[16, rows, rows]);
            r0[r.cov_c_ck()].copy_from_slice(&[81, 3u64.pow(16) % modulus, cols]);
            r1[..3].copy_from_slice(&[1, 1, 5]);
            r1[r.bva_pref()][..9].fill(1);
            r1[r.bkt_r_ck()].fill(1);
            r1[r.bkt_c_ck()].fill(1);
            r1[r.bkt_area_r()] = (modulus + 1 - rows) % modulus;
            r1[r.bkt_area_c()] = (modulus + 1 - cols) % modulus;
            // Low digits 16 and 3 give carries 3 and 1 after adding slack 1.
            r1[r.raw_slack().start] = 1;
            r1[r.raw_carries()][..2].fill(1);
            r1[r.raw_carries().start + 8] = 1;

            let f = FieldShape::for_modulus(modulus)?;
            let builder = CircuitBuilder::new();
            let scalar = |n| const_ext(&builder, f, n);
            let point = vec![scalar(0); r.log()];
            let wires: Vec<_> = row.iter().map(|_| f.alloc_private(&builder)).collect();
            // At row zero both tuples are 1 + 7 + 7^2 * 5 = 253.
            // All residuals vanish, leaving 1 + 2 * 47 + 3 + 4 * 47.
            check_terminal_relation(
                &builder,
                f,
                r,
                305,
                &scalar(5),
                &scalar(2),
                &scalar(3),
                &scalar(7),
                &scalar(300),
                &[1, 2, 3, 4].map(scalar),
                &point,
                &point,
                &point,
                &scalar(11),
                &scalar(13),
                &scalar(17),
                &scalar(19),
                &scalar(23),
                &point,
                &wires,
                &scalar(286),
            );
            let circuit = builder.build();
            let prefix = ws + w0 + r.raw_prefix().start;
            let slack = ws + w0 + r.raw_slack().start;
            let carry = ws + w0 + r.raw_carries().start;
            for changed in [
                vec![],
                vec![ws - 2],
                vec![ws - 1],
                vec![slack],
                vec![carry],
                vec![carry + 8],
                // Preserve the sum while violating the row-zero boundary.
                vec![prefix, slack],
            ] {
                let mut witness = circuit.new_witness_filler();
                for (i, (&value, limbs)) in row.iter().zip(&wires).enumerate() {
                    for &wire in limbs {
                        witness[wire] = Word::from_u64(0);
                    }
                    witness[limbs[0]] = Word::from_u64(value ^ u64::from(changed.contains(&i)));
                }
                assert_eq!(
                    circuit.populate_wire_witness(&mut witness).is_ok(),
                    changed.is_empty(),
                    "modulus={modulus}, changed={changed:?}"
                );
            }
        }
        Ok(())
    }
}
