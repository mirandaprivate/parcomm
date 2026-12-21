//! Commit-time publicly verifiable shape-validity reduction for Section 6.
//!
//! Proves that the persistent `shape` oracle committed in `C_shape` satisfies
//! all fixed-capacity BVA invariants against an untrusted prover:
//! - Booleanity, monotonic active prefixes, and inactive-row zeroing;
//! - exact dimension bounds `1 <= exact <= covered <= 2^ceil(log2 exact) <= 2^m`
//!   and injective base-p extension-basis dimension encoding;
//! - power-of-two ones-prefixes, dyadic alignment, and `b.len == b.cols * b.rows`;
//! - contiguous, aligned BVA tiles within the logical capacity;
//! - an independent carry chain bounding the sum of unpadded matrix areas;
//! - 2-tuple fractional LogUp binding `mult`, `d_tag`, and geometric weights;
//! - degree-4 power-grid coverage proving exact disjoint tiling of every matrix.
//!
//! The persistent `shape` table is opened directly under its existing Merkle
//! root using a registration `AuxPcs` profile with identical `(rows, k, n, g)`.

use super::logup;
use super::sumcheck::{self, eq_at, eq_table};
use super::tables::{Schema, Table};
use super::*;
use crate::section6_aux::{AuxData, AuxPcs};
use rayon::prelude::*;

#[path = "reg_layout.rs"]
pub(crate) mod reg_layout;
pub(crate) use reg_layout::{REG_DOMAIN, REG_MAGIC, RegLayout};

const DEGREE: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegistrationOpening {
    pub(crate) roots: [Root; 3],
    pub(crate) lookup: logup::LookupProof,
    pub(crate) rounds: sumcheck::Rounds,
    pub(crate) evaluations: Vec<Scalar>,
    pub small: Vec<u8>,
}

impl RegistrationOpening {
    pub fn scalars(&self) -> Vec<Scalar> {
        let mut words = self.lookup.scalars();
        words.extend(self.rounds.0.iter().flatten().copied());
        words.extend(&self.evaluations);
        words
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = REG_MAGIC.to_vec();
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_PROOF_BYTES)
            .serialize_into(&mut bytes, self)?;
        check(
            bytes.len() as u64 <= MAX_PROOF_BYTES,
            "oversized Section 6 registration proof",
        )?;
        Ok(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        check(
            bytes.starts_with(REG_MAGIC) && bytes.len() as u64 <= MAX_PROOF_BYTES,
            "invalid Section 6 registration envelope",
        )?;
        Ok(bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_PROOF_BYTES)
            .reject_trailing_bytes()
            .deserialize(&bytes[REG_MAGIC.len()..])?)
    }
}

pub(crate) fn layout_for(cap: HiddenCapacity) -> Result<RegLayout> {
    let reg = RegLayout::new(
        cap.slots,
        cap.dimension_log,
        cap.logical_log,
        B::MODULUS as u64,
    )
    .ok_or("unsupported Section 6 registration capacity")?;
    check(
        cap.max_entries > 0 && (cap.max_entries as u128) <= (1u128 << cap.logical_log),
        "invalid Section 6 max_entries bound",
    )?;
    Ok(reg)
}

pub(crate) fn reg_aux(online: &AuxPcs, cap: HiddenCapacity) -> Result<AuxPcs> {
    let reg = layout_for(cap)?;
    let schema = Schema::from(cap);
    let ilog = reg
        .interleave_log(schema.widths(), online.interleave_log())
        .ok_or("registration Ligero interleave overflow")?;
    let pcs = AuxPcs::profile(reg.rows(), reg.widths(), Some(ilog))?;
    check(
        pcs.k() == online.k(),
        "registration Ligero codeword length differs from online profile",
    )?;
    Ok(pcs)
}

fn bit_f(v: usize, k: usize) -> F {
    if (v >> k) & 1 == 1 {
        F::one()
    } else {
        F::zero()
    }
}

fn bit_u64(v: u64, k: usize) -> F {
    if (v >> k) & 1 == 1 {
        F::one()
    } else {
        F::zero()
    }
}

fn squares(base: F, count: usize) -> Vec<F> {
    let mut out = Vec::with_capacity(count);
    let mut cur = base;
    for _ in 0..count {
        out.push(cur);
        cur = cur * cur;
    }
    out
}

fn pack_le(bits: &[F]) -> F {
    bits.iter()
        .rev()
        .fold(F::zero(), |acc, &bit| acc + acc + bit)
}

fn nibble(v: usize, k: usize) -> usize {
    (v >> (4 * k)) & 15
}

/// Evaluate `sum_{j=0}^{2^n - 2} eq(j, s) * eq(j + 1, r)` in O(n) field ops.
/// Coordinates are low-bit-first.
pub(crate) fn shift_next_eq(s: &[F], r: &[F]) -> F {
    let n = s.len();
    debug_assert_eq!(n, r.len());
    let mut suffix = vec![F::one(); n + 1];
    for k in (0..n).rev() {
        let eq_k = s[k] * r[k] + (F::one() - s[k]) * (F::one() - r[k]);
        suffix[k] = suffix[k + 1] * eq_k;
    }
    let mut prefix = F::one();
    let mut total = F::zero();
    for k in 0..n {
        total += prefix * (F::one() - s[k]) * r[k] * suffix[k + 1];
        prefix = prefix * s[k] * (F::one() - r[k]);
    }
    total
}

fn shift_prev_table(s: &[F]) -> Vec<F> {
    let eq = eq_table(s);
    let mut out = vec![F::zero(); eq.len()];
    out[1..].copy_from_slice(&eq[..eq.len() - 1]);
    out
}

fn eq_zero_at(r: &[F]) -> F {
    r.iter().fold(F::one(), |p, &x| p * (F::one() - x))
}

fn eq_slots_at(r: &[F], slots: usize) -> F {
    let bit = slots.ilog2() as usize;
    r.iter().enumerate().fold(F::one(), |p, (i, &x)| {
        p * if i == bit { x } else { F::one() - x }
    })
}

fn build_witness_tables(
    reg: RegLayout,
    layout: &Layout,
    max_entries: usize,
    omega: F,
    theta: F,
    phi: F,
) -> Result<[Table; 3]> {
    let rows = reg.rows();
    let [_, w0, w1, w2] = reg.widths();
    let mut t0 = vec![vec![F::zero(); rows]; w0];
    let mut t1 = vec![vec![F::zero(); rows]; w1];
    let mut t2 = vec![vec![F::zero(); rows]; w2];

    let theta_pows = squares(theta, reg.m + 1);
    let phi_pows = squares(phi, reg.m + 1);
    let omega_pows = squares(omega, reg.log());

    // Matrix witness rows (0..shapes.len()).
    let mut used = 0usize;
    for (i, shape) in layout.shapes.iter().enumerate() {
        check(
            shape.rows >= 1
                && shape.rows <= (1 << reg.m)
                && shape.cols >= 1
                && shape.cols <= (1 << reg.m),
            "matrix dimension exceeds capacity",
        )?;
        let cov_r = Schema::covered_len(shape.rows);
        let cov_c = Schema::covered_len(shape.cols);
        check(
            cov_r >= shape.rows
                && cov_r <= shape.rows.next_power_of_two()
                && cov_c >= shape.cols
                && cov_c <= shape.cols.next_power_of_two(),
            "invalid covered dimensions",
        )?;
        if i + 1 == layout.shapes.len() {
            t0[0][i] = F::one();
        }
        let r_m1 = shape.rows - 1;
        let c_m1 = shape.cols - 1;
        let cov_r_m1 = cov_r - 1;
        let cov_c_m1 = cov_c - 1;
        let pad_r = cov_r_m1 - r_m1;
        let pad_c = cov_c_m1 - c_m1;

        // Count actual entries, independently of the space occupied by tiles.
        let next = shape
            .rows
            .checked_mul(shape.cols)
            .and_then(|area| used.checked_add(area))
            .ok_or("raw entry count overflow")?;
        check(next <= max_entries, "raw entry count exceeds max_entries")?;
        let slack = if i + 1 == layout.shapes.len() {
            max_entries - next
        } else {
            0
        };
        for k in 0..=reg.ell {
            t1[reg.raw_prefix().start + k][i] = bit_f(used, k);
            t1[reg.raw_slack().start + k][i] = bit_f(slack, k);
        }
        let mut carry = 0;
        let digits = reg.m.div_ceil(4);
        for k in 0..reg.raw_limbs() {
            let mut sum = nibble(used, k) + nibble(slack, k) + carry;
            for u in 0..digits.min(k + 1) {
                let v = k - u;
                if v < digits {
                    sum += (nibble(r_m1, u) + usize::from(u == 0))
                        * (nibble(c_m1, v) + usize::from(v == 0));
                }
            }
            check(sum & 15 == nibble(next + slack, k), "raw sum mismatch")?;
            carry = sum >> 4;
            if k + 1 < reg.raw_limbs() {
                check(carry < 256, "raw carry overflow")?;
                for j in 0..8 {
                    t1[reg.raw_carries().start + 8 * k + j][i] = bit_f(carry, j);
                }
            } else {
                check(carry == 0, "raw entry sum overflow")?;
            }
        }
        used = next;
        for k in 0..reg.m {
            t0[reg.r_m1().start + k][i] = bit_f(r_m1, k);
            t0[reg.c_m1().start + k][i] = bit_f(c_m1, k);
            t0[reg.cov_r_m1().start + k][i] = bit_f(cov_r_m1, k);
            t0[reg.cov_c_m1().start + k][i] = bit_f(cov_c_m1, k);
            t0[reg.pad_r().start + k][i] = bit_f(pad_r, k);
            t0[reg.pad_c().start + k][i] = bit_f(pad_c, k);
        }
        // Padding carries and suffix-OR for rows and cols.
        for (a, b, c_start, hi_start) in [
            (r_m1, pad_r, reg.pad_r_carry().start, reg.hi_r().start),
            (c_m1, pad_c, reg.pad_c_carry().start, reg.hi_c().start),
        ] {
            let mut carry = 0usize;
            for k in 0..reg.m {
                let s = ((a >> k) & 1) + ((b >> k) & 1) + carry;
                carry = s >> 1;
                if k + 1 < reg.m {
                    t0[c_start + k][i] = F::from_u64(carry as u64);
                } else {
                    check(carry == 0, "padding carry overflow")?;
                }
            }
            let mut hi = 0usize;
            for k in (0..reg.m).rev() {
                hi |= (a >> k) & 1;
                t0[hi_start + k][i] = F::from_u64(hi as u64);
            }
        }
        // Power-grid checkpoints for theta^{cov_r} and phi^{cov_c}.
        for (cov_m1, base, pows, ck_start) in [
            (cov_r_m1, theta, &theta_pows, reg.cov_r_ck().start),
            (cov_c_m1, phi, &phi_pows, reg.cov_c_ck().start),
        ] {
            let mut running = base;
            for k in 0..reg.m {
                if (cov_m1 >> k) & 1 == 1 {
                    running = running * pows[k];
                }
                if k % 2 == 1 || k + 1 == reg.m {
                    t0[ck_start + k / 2][i] = running;
                }
            }
        }
        // Base-p exact dimension decomposition when 2^m >= p.
        if reg.max_q1 > 0 {
            let p = reg.modulus as usize;
            for (axis, exact) in [shape.rows, shape.cols].into_iter().enumerate() {
                let m1 = exact - 1;
                let q1 = exact / p;
                let q0 = exact % p;
                let diff = (p - 1) - q0;
                check(q1 <= reg.max_q1, "base-p quotient exceeds bound")?;
                if q1 > 0 {
                    t2[reg.q_sel(axis).start + q1 - 1][i] = F::one();
                }
                for k in 0..reg.p_bits {
                    t2[reg.q_q0(axis).start + k][i] = bit_f(q0, k);
                    t2[reg.q_diff(axis).start + k][i] = bit_f(diff, k);
                }
                let mut dc = 0usize;
                for k in 0..reg.p_bits {
                    let s = ((q0 >> k) & 1) + ((diff >> k) & 1) + dc;
                    dc = s >> 1;
                    if k + 1 < reg.p_bits {
                        t2[reg.q_diff_carry(axis).start + k][i] = F::from_u64(dc as u64);
                    } else {
                        check(dc == 0, "q0 diff carry overflow")?;
                    }
                }
                let mut ic = 1usize;
                for k in 0..reg.m {
                    let s = ((m1 >> k) & 1) + ic;
                    ic = s >> 1;
                    t2[reg.q_inc_carry(axis).start + k][i] = F::from_u64(ic as u64);
                }
                let q1p = q1 * p;
                let mut ac = 0usize;
                for k in 0..=reg.m {
                    let q0_k = if k < reg.p_bits { (q0 >> k) & 1 } else { 0 };
                    let s = q0_k + ((q1p >> k) & 1) + ac;
                    ac = s >> 1;
                    if k < reg.m {
                        t2[reg.q_add_carry(axis).start + k][i] = F::from_u64(ac as u64);
                    } else {
                        check(ac == 0, "base-p add carry overflow")?;
                    }
                }
            }
        }
    }

    // Bucket witness rows (0..buckets.len()).
    check(
        !layout.buckets.is_empty() && layout.buckets.len() <= rows,
        "invalid bucket count for registration",
    )?;
    for (j, b) in layout.buckets.iter().enumerate() {
        let last = j + 1 == layout.buckets.len();
        t1[0][j] = F::one();
        if last {
            t1[1][j] = F::one();
        }
        t1[2][j] = omega * monomial_weight(b.matrix, &omega_pows);
        let blen = b.len();
        let blen_log = blen.ilog2() as usize;
        check(
            blen.is_power_of_two() && blen_log <= reg.pref_w,
            "bucket length exceeds capacity",
        )?;
        for k in 0..reg.pref_w {
            t1[reg.bva_pref().start + k][j] = bit_f(blen - 1, k);
        }
        if !last {
            let mut carry = 0usize;
            for k in 0..reg.ell {
                let s = ((b.offset >> k) & 1) + usize::from(k == blen_log) + carry;
                carry = s >> 1;
                if k + 1 < reg.ell {
                    t1[reg.bva_carry().start + k][j] = F::from_u64(carry as u64);
                } else {
                    check(carry == 0, "BVA carry overflow")?;
                }
            }
        } else {
            let end = b
                .offset
                .checked_add(blen)
                .ok_or("BVA end offset overflow")?;
            check(end <= 1usize << reg.ell, "BVA exceeds logical capacity")?;
        }
        // Bucket row & col offset power checkpoints and tile area factors.
        for (off, dim_log, pows, ck_start, area_col) in [
            (
                b.row_offset,
                b.rows.ilog2() as usize,
                &theta_pows,
                reg.bkt_r_ck().start,
                reg.bkt_area_r(),
            ),
            (
                b.col_offset,
                b.cols.ilog2() as usize,
                &phi_pows,
                reg.bkt_c_ck().start,
                reg.bkt_area_c(),
            ),
        ] {
            let mut running = F::one();
            for k in 0..reg.m {
                if (off >> k) & 1 == 1 {
                    running = running * pows[k];
                }
                if k % 2 == 1 || k + 1 == reg.m {
                    t1[ck_start + k / 2][j] = running;
                }
            }
            t1[area_col][j] = running * (F::one() - pows[dim_log]);
        }
    }
    Ok([t0, t1, t2])
}

struct RegLookup {
    tuple: [F; 3],
    beta: F,
}

impl RegLookup {
    fn new(t: &mut Transcript) -> Self {
        let z = t.nonzero(b"s6/reg/tuple");
        let beta = t.challenge(b"s6/reg/pole");
        Self {
            tuple: [F::one(), z, z * z],
            beta,
        }
    }

    fn leaves(&self, shape: &[F], reg1: &[F], address: F, w_mat: F) -> [F; 4] {
        let d_active = reg1[0];
        let target = d_active + self.tuple[1] * shape[2] + self.tuple[2] * reg1[2];
        let source = shape[0] * (F::one() + self.tuple[1] * address + self.tuple[2] * w_mat);
        [F::one(), self.beta - target, shape[1], self.beta - source]
    }
}

struct RegRelation {
    reg: RegLayout,
    max_entries: usize,
    lookup: RegLookup,
    omega: F,
    omega_pows: Vec<F>,
    theta: F,
    theta_pows: Vec<F>,
    phi: F,
    phi_pows: Vec<F>,
    alpha: F,
    leaf_mix: [F; 4],
    row_point: Vec<F>,
    shift_point: Vec<F>,
    row_gamma: F,
    shift_gamma: F,
    zero_gamma: F,
    slots_alpha: F,
    grid_alpha: F,
}

impl RegRelation {
    fn new(
        t: &mut Transcript,
        reg: RegLayout,
        max_entries: usize,
        lookup: RegLookup,
        omega: F,
        theta: F,
        phi: F,
    ) -> Self {
        let leaf_mix = std::array::from_fn(|_| t.nonzero(b"s6/reg/leaf-mix"));
        let row_point = (0..reg.log()).map(|_| t.challenge(b"s6/reg/row")).collect();
        let shift_point = (0..reg.log())
            .map(|_| t.challenge(b"s6/reg/shift"))
            .collect();
        let row_gamma = t.nonzero(b"s6/reg/row-gamma");
        let shift_gamma = t.nonzero(b"s6/reg/shift-gamma");
        let zero_gamma = t.nonzero(b"s6/reg/zero-gamma");
        let slots_alpha = t.nonzero(b"s6/reg/slots-alpha");
        let grid_alpha = t.nonzero(b"s6/reg/grid-alpha");
        let alpha = if reg.max_q1 > 0 {
            Schema::dimension(reg.modulus as usize)
        } else {
            F::zero()
        };
        Self {
            reg,
            max_entries,
            lookup,
            omega,
            omega_pows: squares(omega, reg.log()),
            theta,
            theta_pows: squares(theta, reg.m + 1),
            phi,
            phi_pows: squares(phi, reg.m + 1),
            alpha,
            leaf_mix,
            row_point,
            shift_point,
            row_gamma,
            shift_gamma,
            zero_gamma,
            slots_alpha,
            grid_alpha,
        }
    }

    fn mix_leaf(&self, leaf: [F; 4]) -> F {
        leaf.into_iter()
            .zip(self.leaf_mix)
            .fold(F::zero(), |acc, (l, w)| acc + l * w)
    }

    fn evaluate(&self, row: &[F]) -> F {
        let r = self.reg;
        let [ws, w0, w1, w2] = r.widths();
        let (shape, rest) = row.split_at(ws);
        let (r0, rest) = rest.split_at(w0);
        let (r1, rest) = rest.split_at(w1);
        let (r2, pub_cols) = rest.split_at(w2);
        let address = pub_cols[0];
        let w_mat = pub_cols[1];
        let leaf_eq = pub_cols[2];
        let row_eq = pub_cols[3];
        let shift_curr = pub_cols[4];
        let shift_prev = pub_cols[5];
        let eq_0 = pub_cols[6];
        let eq_slots = pub_cols[7];

        let m = r.m;
        let ell = r.ell;
        let one = F::one();
        let two = F::from_u64(2);

        let s_active = shape[0];
        let mult = shape[1];
        let d_tag = shape[2];
        let col_off = &shape[3..3 + m];
        let row_off = &shape[3 + m..3 + 2 * m];
        let col_pref = &shape[3 + 2 * m..3 + 3 * m];
        let row_pref = &shape[3 + 3 * m..3 + 4 * m];
        let bva_off = &shape[3 + 4 * m..3 + 4 * m + ell];
        let exact_rows_enc = shape[3 + 4 * m + ell];
        let exact_cols_enc = shape[4 + 4 * m + ell];

        let s_last = r0[0];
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

        let d_active = r1[0];
        let d_last = r1[1];
        let w_bkt = r1[2];
        let bva_pref = &r1[r.bva_pref()];
        let bva_carry = &r1[r.bva_carry()];
        let raw_prefix = &r1[r.raw_prefix()];
        let raw_slack = &r1[r.raw_slack()];
        let raw_carries = &r1[r.raw_carries()];
        let bkt_r_ck = &r1[r.bkt_r_ck()];
        let bkt_c_ck = &r1[r.bkt_c_ck()];
        let bkt_area_r = r1[r.bkt_area_r()];
        let bkt_area_c = r1[r.bkt_area_c()];

        let mut res = F::zero();
        let rg = self.row_gamma;
        let mut push = |c: F| {
            res = res * rg + c;
        };

        // 1. Booleanity of all bit columns.
        push(s_active * (one - s_active));
        for &x in &shape[3..3 + 4 * m + ell] {
            push(x * (one - x));
        }
        for &x in &r0[..r.cov_r_ck().start] {
            push(x * (one - x));
        }
        push(d_active * (one - d_active));
        push(d_last * (one - d_last));
        for &x in &r1[r.bva_pref().start..r.bkt_r_ck().start] {
            push(x * (one - x));
        }
        if r.max_q1 == 0 {
            push(r2[0]);
        } else {
            for &x in r2 {
                push(x * (one - x));
            }
        }

        // 2. Inactive-row zeroing.
        let inv_s = one - s_active;
        push(inv_s * s_last);
        push(inv_s * (one - eq_slots) * mult);
        push(inv_s * exact_rows_enc);
        push(inv_s * exact_cols_enc);
        for &x in &r0[1..r.cov_r_ck().start] {
            push(inv_s * x);
        }
        if r.max_q1 > 0 {
            for &x in r2 {
                push(inv_s * x);
            }
        }

        let inv_d = one - d_active;
        let non_last = d_active - d_last;
        let inv_non_last = one - non_last;
        push(inv_d * d_last);
        push(inv_d * d_tag);
        push(inv_d * w_bkt);
        for &x in &shape[3..3 + 4 * m + ell] {
            push(inv_d * x);
        }
        for &x in bva_pref {
            push(inv_d * x);
        }
        for &x in bva_carry {
            push(inv_non_last * x);
        }
        for &x in raw_prefix {
            push(inv_s * x);
        }
        for &x in raw_slack {
            push((one - s_last) * x);
        }
        for &x in raw_carries {
            push(inv_s * x);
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
                self.theta,
                &self.theta_pows,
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
                self.phi,
                &self.phi_pows,
                cov_c_ck,
            ),
        ] {
            // m1 + pad == cov_m1 (bit-level carry chain, zero carry out).
            for k in 0..m {
                let prev = if k == 0 { F::zero() } else { pad_c[k - 1] };
                let next = if k + 1 < m { pad_c[k] } else { F::zero() };
                push(m1[k] + pad[k] + prev - cov_m1[k] - two * next);
            }
            // Suffix-OR of m1 enforces covered <= 2^ceil(log2 exact).
            push(hi[m - 1] - m1[m - 1]);
            for k in 0..m - 1 {
                push(hi[k] - (m1[k] + hi[k + 1] - m1[k] * hi[k + 1]));
            }
            for k in 0..m {
                push(cov_m1[k] * (one - hi[k]));
            }
            // Exact dimension encoding.
            if r.max_q1 == 0 {
                let mut val = s_active;
                let mut bit_weight = one;
                for &b in m1 {
                    val += b * bit_weight;
                    bit_weight = bit_weight + bit_weight;
                }
                push(exact_enc - val);
            } else {
                let sel = &r2[r.q_sel(axis)];
                let q0 = &r2[r.q_q0(axis)];
                let diff = &r2[r.q_diff(axis)];
                let dc = &r2[r.q_diff_carry(axis)];
                let ic = &r2[r.q_inc_carry(axis)];
                let ac = &r2[r.q_add_carry(axis)];
                let sum_sel = sel.iter().fold(F::zero(), |a, &b| a + b);
                push(sum_sel * (one - sum_sel));
                let mut r_bits = Vec::with_capacity(m + 1);
                for k in 0..m {
                    let prev_ic = if k == 0 { s_active } else { ic[k - 1] };
                    let rb = m1[k] + prev_ic - two * ic[k];
                    push(rb * (one - rb));
                    r_bits.push(rb);
                }
                r_bits.push(ic[m - 1]);
                let p_m1 = r.modulus - 1;
                for k in 0..r.p_bits {
                    let prev_dc = if k == 0 { F::zero() } else { dc[k - 1] };
                    let next_dc = if k + 1 < r.p_bits { dc[k] } else { F::zero() };
                    push(q0[k] + diff[k] + prev_dc - bit_u64(p_m1, k) * s_active - two * next_dc);
                }
                for k in 0..=m {
                    let q0_k = if k < r.p_bits { q0[k] } else { F::zero() };
                    let mut q1p_k = F::zero();
                    for u in 1..=r.max_q1 {
                        if ((u as u64 * r.modulus) >> k) & 1 == 1 {
                            q1p_k += sel[u - 1];
                        }
                    }
                    let prev_ac = if k == 0 { F::zero() } else { ac[k - 1] };
                    let next_ac = if k < m { ac[k] } else { F::zero() };
                    push(q0_k + q1p_k + prev_ac - r_bits[k] - two * next_ac);
                }
                let mut q0_val = F::zero();
                let mut w = one;
                for &b in q0 {
                    q0_val += b * w;
                    w = w + w;
                }
                let mut q1_val = F::zero();
                for u in 1..=r.max_q1 {
                    q1_val += sel[u - 1] * F::from_u64(u as u64);
                }
                push(exact_enc - (q0_val + q1_val * self.alpha));
            }
            // Neither the descriptors nor the target rectangle can adapt to
            // the grid challenges. The pre-challenge shape root binds both.
            let start = 5 + 4 * m + ell + axis * m.div_ceil(15);
            for (idx, bits) in cov_m1.chunks(15).enumerate() {
                push(shape[start + idx] - pack_le(bits));
            }
            // Power-grid checkpoints for base^{covered}.
            let mut running = s_active * base;
            for k in 0..m {
                running = running * (one + cov_m1[k] * (pows[k] - one));
                if k % 2 == 1 || k + 1 == m {
                    push(running - ck[k / 2]);
                    running = ck[k / 2];
                }
            }
        }

        // 4. Bucket descriptor relations.
        for k in 0..m - 1 {
            push(col_pref[k + 1] * (one - col_pref[k]));
            push(row_pref[k + 1] * (one - row_pref[k]));
        }
        for k in 0..r.pref_w - 1 {
            push(bva_pref[k + 1] * (one - bva_pref[k]));
        }
        for k in 0..m {
            push(col_off[k] * col_pref[k]);
            push(row_off[k] * row_pref[k]);
        }
        for k in 0..r.pref_w {
            push(bva_off[k] * bva_pref[k]);
        }
        let col_w = col_pref.iter().fold(F::zero(), |a, &b| a + b);
        let row_w = row_pref.iter().fold(F::zero(), |a, &b| a + b);
        let bva_w = bva_pref.iter().fold(F::zero(), |a, &b| a + b);
        push(col_w + row_w - bva_w);

        let bva_len_onehot = |k: usize| -> F {
            if k == 0 {
                d_active * (one - bva_pref[0])
            } else if k < r.pref_w {
                bva_pref[k - 1] * (one - bva_pref[k])
            } else if k == r.pref_w {
                bva_pref[r.pref_w - 1]
            } else {
                F::zero()
            }
        };
        // An ell-bit offset aligned to a length dividing 2^ell fits even
        // for the final tile. Earlier tiles must also leave a next offset.
        push(non_last * bva_len_onehot(ell));

        // Bucket power-grid checkpoints and tile area factors.
        for (off, pref, pows, ck, area) in [
            (row_off, row_pref, &self.theta_pows, bkt_r_ck, bkt_area_r),
            (col_off, col_pref, &self.phi_pows, bkt_c_ck, bkt_area_c),
        ] {
            let mut running = d_active;
            for k in 0..m {
                running = running * (one + off[k] * (pows[k] - one));
                if k % 2 == 1 || k + 1 == m {
                    push(running - ck[k / 2]);
                    running = ck[k / 2];
                }
            }
            let mut one_minus_len = d_active * (one - pref[0]) * (one - pows[0]);
            for k in 1..m {
                one_minus_len += pref[k - 1] * (one - pref[k]) * (one - pows[k]);
            }
            one_minus_len += pref[m - 1] * (one - pows[m]);
            push(area - running * one_minus_len);
        }

        // 5. Shift constraints (active prefixes and contiguous BVA offsets).
        let sg = self.shift_gamma;
        let mut shift_a = (s_active - s_last) * sg + (d_active - d_last);
        let mut shift_b = s_active * sg + d_active;
        for k in 0..ell {
            let prev_bc = if k == 0 { F::zero() } else { bva_carry[k - 1] };
            let next_bc = if k + 1 < ell { bva_carry[k] } else { F::zero() };
            let a_k = non_last * (bva_off[k] + bva_len_onehot(k) + prev_bc - two * next_bc);
            shift_a = shift_a * sg + a_k;
            shift_b = shift_b * sg + bva_off[k];
        }

        // In radix 16 the relation is prefix + rows*cols + slack =
        // next_prefix + s_last * max_entries. The first inactive row has
        // zero prefix. Each digit equation fits in either characteristic
        // (at most eight products of digits <= 16 and an 8-bit carry).
        let mut rd = [F::zero(); 8];
        let mut cd = [F::zero(); 8];
        for (out, bits) in [(&mut rd, r_m1), (&mut cd, c_m1)] {
            for (digit, chunk) in out.iter_mut().zip(bits.chunks(4)) {
                *digit = pack_le(chunk);
            }
            out[0] += s_active;
        }
        let digit = |bits: &[F], k: usize| {
            bits.get(4 * k..)
                .map_or(F::zero(), |tail| pack_le(&tail[..4.min(tail.len())]))
        };
        let mut carry = F::zero();
        for k in 0..r.raw_limbs() {
            let prefix = digit(raw_prefix, k);
            let mut lhs = prefix + digit(raw_slack, k) + carry;
            for (i, &row) in rd.iter().take(m.div_ceil(4).min(k + 1)).enumerate() {
                if k - i < m.div_ceil(4) {
                    lhs += row * cd[k - i];
                }
            }
            carry = if k + 1 < r.raw_limbs() {
                pack_le(&raw_carries[8 * k..8 * k + 8])
            } else {
                F::zero()
            };
            lhs = lhs
                - F::from_u64(16) * carry
                - s_last * F::from_u64(nibble(self.max_entries, k) as u64);
            shift_a = shift_a * sg + lhs;
            shift_b = shift_b * sg + prefix;
        }

        // 6. Row-0 boundary constraints.
        let zg = self.zero_gamma;
        let mut zero_res = (s_active - one) * zg + (d_active - one);
        for &off_k in bva_off {
            zero_res = zero_res * zg + off_k;
        }

        for &bit in raw_prefix {
            zero_res = zero_res * zg + bit;
        }

        // 7-9. Combine power-grid sum, LogUp leaves, residuals, shifts, and boundaries.
        let cov_r_last = *cov_r_ck.last().unwrap();
        let cov_c_last = *cov_c_ck.last().unwrap();
        let grid_term = self.grid_alpha
            * (w_bkt * bkt_area_r * bkt_area_c
                - s_active * w_mat * (one - cov_r_last) * (one - cov_c_last));
        let lookup_term = leaf_eq * self.mix_leaf(self.lookup.leaves(shape, r1, address, w_mat));
        grid_term + lookup_term + row_eq * res + shift_curr * shift_a - shift_prev * shift_b
            + eq_0 * zero_res
            + eq_slots * self.slots_alpha * s_active
    }
}

struct Batch {
    point: Vec<F>,
    column: Vec<F>,
    weights: [F; 4],
    value: F,
}

fn batch_claim(t: &mut Transcript, reg: RegLayout, point: Vec<F>, evaluations: &[F]) -> Batch {
    let wire: Vec<_> = evaluations
        .iter()
        .flat_map(|&x| Scalar::from(x).0)
        .collect();
    t.bytes(b"s6/reg/row-openings", &wire);
    let col_log = reg
        .widths()
        .into_iter()
        .max()
        .unwrap()
        .next_power_of_two()
        .ilog2() as usize;
    let column: Vec<_> = (0..col_log)
        .map(|_| t.challenge(b"s6/reg/column"))
        .collect();
    let coefficients = eq_table(&column);
    let weights = std::array::from_fn(|_| t.nonzero(b"s6/reg/table-mix"));
    let mut input = evaluations;
    let mut value = F::zero();
    for (w, width) in weights.into_iter().zip(reg.widths()) {
        let (row, rest) = input.split_at(width);
        input = rest;
        let eval = row
            .iter()
            .zip(&coefficients)
            .fold(F::zero(), |z, (&x, &y)| z + x * y);
        value += w * eval;
    }
    t.scalar(b"s6/reg/joint-value", value);
    Batch {
        point,
        column,
        weights,
        value,
    }
}

fn start_transcript(prior_shape_root: Root, max_entries: usize) -> (Transcript, F, F, F) {
    let mut t = Transcript::new();
    t.bytes(b"mode", REG_DOMAIN);
    t.bytes(b"prior/shape", &prior_shape_root);
    t.bytes(b"max-entries", &(max_entries as u64).to_le_bytes());
    // fold_challenge(1) guarantees z != 0 and z != -1, so -z != 0 and -z != 1.
    let omega = -t.fold_challenge(1);
    let theta = -t.fold_challenge(1);
    let phi = -t.fold_challenge(1);
    (t, omega, theta, phi)
}

pub(crate) fn prove(
    cap: HiddenCapacity,
    layout: &Layout,
    online_aux: &AuxPcs,
    shape_data: &AuxData,
    prior_shape_root: Root,
) -> Result<RegistrationOpening> {
    let reg = layout_for(cap)?;
    let pcs = reg_aux(online_aux, cap)?;
    let schema = Schema::from(cap);
    let shape_table = schema.shape(layout);
    let (mut t, omega, theta, phi) = start_transcript(prior_shape_root, cap.max_entries);
    let [t0, t1, t2] = build_witness_tables(reg, layout, cap.max_entries, omega, theta, phi)?;
    let c0 = pcs.commit(&t0)?;
    let c1 = pcs.commit(&t1)?;
    let c2 = pcs.commit(&t2)?;
    let roots = [c0.root(), c1.root(), c2.root()];
    t.bytes(b"s6/reg/r0", &roots[0]);
    t.bytes(b"s6/reg/r1", &roots[1]);
    t.bytes(b"s6/reg/r2", &roots[2]);
    let lookup = RegLookup::new(&mut t);
    let omega_pows = squares(omega, reg.log());
    let rows = reg.rows();
    let address_col: Vec<F> = (1..=rows).map(|i| F::from_u64(i as u64)).collect();
    let w_mat_col: Vec<F> = (0..rows)
        .map(|i| omega * monomial_weight(i, &omega_pows))
        .collect();
    let leaves: Vec<[F; 4]> = (0..rows)
        .into_par_iter()
        .map(|j| {
            let s_row = [shape_table[0][j], shape_table[1][j], shape_table[2][j]];
            let r1_row = [t1[0][j], t1[1][j], t1[2][j]];
            lookup.leaves(&s_row, &r1_row, address_col[j], w_mat_col[j])
        })
        .collect();
    let (lookup_proof, lookup_point, leaf) = logup::prove(&mut t, leaves)?;
    let relation = RegRelation::new(&mut t, reg, cap.max_entries, lookup, omega, theta, phi);
    let mut cols: Table = [shape_table, t0, t1, t2].into_iter().flatten().collect();
    cols.push(address_col);
    cols.push(w_mat_col);
    cols.push(eq_table(&lookup_point));
    cols.push(eq_table(&relation.row_point));
    cols.push(eq_table(&relation.shift_point));
    cols.push(shift_prev_table(&relation.shift_point));
    let mut eq0 = vec![F::zero(); rows];
    eq0[0] = F::one();
    cols.push(eq0);
    let mut eq_slots = vec![F::zero(); rows];
    eq_slots[reg.slots] = F::one();
    cols.push(eq_slots);
    let target = relation.mix_leaf(leaf);
    let (rounds, point, mut last) =
        sumcheck::prove(&mut t, cols, DEGREE, target, |row| relation.evaluate(row))?;
    last.truncate(reg.num_evals());
    let claim = batch_claim(&mut t, reg, point, &last);
    let small = pcs.open_four(
        [shape_data, &c0, &c1, &c2],
        &claim.point,
        &claim.column,
        claim.weights,
        claim.value,
        &t.state(),
    )?;
    Ok(RegistrationOpening {
        roots,
        lookup: lookup_proof,
        rounds,
        evaluations: last.into_iter().map(Into::into).collect(),
        small,
    })
}

pub(crate) fn verify(
    cap: HiddenCapacity,
    online_aux: &AuxPcs,
    prior_shape_root: Root,
    raw_shape_root: Root,
    proof: &RegistrationOpening,
) -> Result<()> {
    let reg = layout_for(cap)?;
    let pcs = reg_aux(online_aux, cap)?;
    check(
        proof.evaluations.len() == reg.num_evals(),
        "wrong registration terminal column count",
    )?;
    let (mut t, omega, theta, phi) = start_transcript(prior_shape_root, cap.max_entries);
    t.bytes(b"s6/reg/r0", &proof.roots[0]);
    t.bytes(b"s6/reg/r1", &proof.roots[1]);
    t.bytes(b"s6/reg/r2", &proof.roots[2]);
    let lookup = RegLookup::new(&mut t);
    let (lookup_point, leaf) = logup::verify(&mut t, reg.log(), &proof.lookup)?;
    let relation = RegRelation::new(&mut t, reg, cap.max_entries, lookup, omega, theta, phi);
    let target = relation.mix_leaf(leaf);
    let (point, claim) = sumcheck::verify(&mut t, reg.log(), DEGREE, target, &proof.rounds)?;
    let mut row = proof
        .evaluations
        .iter()
        .map(|v| v.field())
        .collect::<Result<Vec<_>>>()?;
    let address = point
        .iter()
        .enumerate()
        .fold(F::one(), |p, (i, &w)| p + w * F::from_u64(1 << i));
    let w_mat = relation.omega
        * point
            .iter()
            .zip(&relation.omega_pows)
            .fold(F::one(), |p, (&w, &b)| p * (F::one() + w * (b - F::one())));
    row.extend([
        address,
        w_mat,
        eq_at(&point, &lookup_point),
        eq_at(&point, &relation.row_point),
        eq_at(&point, &relation.shift_point),
        shift_next_eq(&relation.shift_point, &point),
        eq_zero_at(&point),
        eq_slots_at(&point, reg.slots),
    ]);
    check(
        relation.evaluate(&row) == claim,
        "Section 6 shape-validity relation rejected",
    )?;
    let batch = batch_claim(&mut t, reg, point, &row[..reg.num_evals()]);
    pcs.verify_four(
        [
            raw_shape_root,
            proof.roots[0],
            proof.roots[1],
            proof.roots[2],
        ],
        &batch.point,
        &batch.column,
        batch.weights,
        batch.value,
        &t.state(),
        &proof.small,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Shape;

    fn small_profile() -> (HiddenCapacity, Config) {
        let cap = HiddenCapacity {
            slots: 4,
            dimension_log: 6,
            logical_log: 11,
            max_entries: 1600,
        };
        let cfg = Config {
            merged_switches: 2,
            interleave_log: 1,
            terminal_log: cap.logical_log - B::EXTENSION_DEGREE.ilog2() as usize - 3,
            ..Config::default()
        };
        (cap, cfg)
    }

    #[test]
    fn shift_next_eq_matches_table() {
        let mut t = Transcript::new();
        let s: Vec<F> = (0..6).map(|_| t.challenge(b"s")).collect();
        let r: Vec<F> = (0..6).map(|_| t.challenge(b"r")).collect();
        let table = shift_prev_table(&s);
        let expected = dot(&table, &eq_table(&r));
        assert_eq!(shift_next_eq(&s, &r), expected);
    }

    #[test]
    fn registration_proves_verifies_and_rejects_mutations() -> Result<()> {
        let (cap, cfg) = small_profile();
        let shapes = [
            Shape { rows: 31, cols: 31 },
            Shape { rows: 1, cols: 7 },
            Shape { rows: 17, cols: 1 },
        ];
        let pp = Parameters::new_hidden(&shapes, cfg, cap)?;
        let vals = pp
            .layout
            .encode(&[vec![2; 961], vec![-3; 7], vec![5; 17]])?;
        let committed = pp.commit_recomputed(vals)?;
        let (model, _) = Model::issue(pp, cap, committed.statement.clone(), Salts::random())?;
        let proof = model.prove_registration()?;
        let wire = proof.to_bytes()?;
        let decoded = RegistrationOpening::from_bytes(&wire)?;
        model.verify_registration(&decoded)?;

        // Reject tampered evaluations, roots, Ligero bytes, or wrong prior.
        let mut bad = decoded.clone();
        bad.evaluations[0].0[0] ^= 1;
        assert!(model.verify_registration(&bad).is_err());

        let mut bad_root = decoded.clone();
        bad_root.roots[0][0] ^= 1;
        assert!(model.verify_registration(&bad_root).is_err());

        let mut bad_small = decoded.clone();
        bad_small.small[0] ^= 1;
        assert!(model.verify_registration(&bad_small).is_err());

        let mut wrong_prior = model.prior().shape_root;
        wrong_prior[0] ^= 1;
        assert!(verify(cap, &model.aux, wrong_prior, model.shape.root(), &decoded).is_err());
        Ok(())
    }

    #[test]
    fn registration_handles_large_dimensions_above_base_modulus() -> Result<()> {
        // Exercises multi-digit base-p decomposition on F65521 (2^18 > 65521)
        // and single-digit encoding on KoalaBear (2^18 < 2^31 - 2^24 + 1).
        let cap = HiddenCapacity {
            slots: 4,
            dimension_log: 18,
            logical_log: 37,
            max_entries: 85_899_345_920,
        };
        let shapes = vec![
            Shape {
                rows: 128_256,
                cols: 8_192,
            },
            Shape {
                rows: 65_521,
                cols: 65_522,
            },
            Shape {
                rows: 262_144,
                cols: 1,
            },
        ];
        let mut layout = Layout::new(&shapes)?;
        let packed = B::EXTENSION_DEGREE.ilog2() as usize;
        let cfg = Config {
            merged_switches: 2,
            interleave_log: 7,
            terminal_log: cap.logical_log - packed - 21,
            ..Config::default()
        };
        cap.constrain(&mut layout, &cfg)?;
        let schema = Schema::from(cap);
        let online_aux = AuxPcs::profile(schema.rows(), schema.widths(), None)?;
        let shape_table = schema.shape(&layout);
        let shape_data = schema.commit(&online_aux, &shape_table)?;
        // A fixed test salt and context isolate the binding of the high
        // and low coverage limbs to the three pre-witness challenges.
        let prior = |root| seal(b"C_shape", [7u8; 32], [9u8; 32], root);
        let prior_shape_root = prior(shape_data.root());
        let challenges = |root| {
            let (_, omega, theta, phi) = start_transcript(root, cap.max_entries);
            [omega, theta, phi]
        };
        let expected = challenges(prior_shape_root);
        let start = schema.dims() + 2;
        assert_eq!(shape_table[start][2], F::from_u64(32767));
        assert_eq!(shape_table[start + 1][2], F::from_u64(7));
        for index in start..shape_table.len() {
            let mut altered = shape_table.clone();
            altered[index][1] += F::one();
            let changed = challenges(prior(schema.commit(&online_aux, &altered)?.root()));
            for (before, after) in expected.iter().zip(changed) {
                assert_ne!(*before, after);
            }
        }
        let proof = prove(cap, &layout, &online_aux, &shape_data, prior_shape_root)?;
        verify(
            cap,
            &online_aux,
            prior_shape_root,
            shape_data.root(),
            &proof,
        )?;

        // A different committed exact dimension must also be rejected.
        let mut bad_shape = shape_table.clone();
        let dim_col = schema.dims();
        bad_shape[dim_col][1] = bad_shape[dim_col][1] + F::one();
        let bad_data = schema.commit(&online_aux, &bad_shape)?;
        assert!(verify(cap, &online_aux, prior_shape_root, bad_data.root(), &proof).is_err());
        Ok(())
    }

    #[test]
    fn registration_distinguishes_raw_and_padded_capacity() -> Result<()> {
        let (mut cap, _) = small_profile();
        cap.logical_log = 10;
        let schema = Schema::from(cap);
        let aux = AuxPcs::profile(schema.rows(), schema.widths(), None)?;
        let layout = Layout::new(&[Shape { rows: 47, cols: 19 }])?;
        assert_eq!(layout.active, 912);
        let table = schema.shape(&layout);
        let data = schema.commit(&aux, &table)?;
        let root = data.root();
        for bound in [893, 900] {
            cap.max_entries = bound;
            let proof = prove(cap, &layout, &aux, &data, root)?;
            verify(cap, &aux, root, root, &proof)?;
            let mut old = proof.to_bytes()?;
            old[REG_MAGIC.len() - 1] = 1;
            assert!(RegistrationOpening::from_bytes(&old).is_err());
            cap.max_entries = 892;
            assert!(verify(cap, &aux, root, root, &proof).is_err());
            assert!(prove(cap, &layout, &aux, &data, root).is_err());
        }
        Ok(())
    }

    #[test]
    fn registration_rejects_corrupted_shape_invariants() -> Result<()> {
        let (cap, cfg) = small_profile();
        let shapes = [Shape { rows: 31, cols: 31 }, Shape { rows: 17, cols: 1 }];
        let pp = Parameters::new_hidden(&shapes, cfg, cap)?;
        let schema = Schema::from(cap);
        let online_aux = AuxPcs::profile(schema.rows(), schema.widths(), None)?;
        let reg = layout_for(cap)?;
        let pcs = reg_aux(&online_aux, cap)?;
        let honest_shape = schema.shape(&pp.layout);
        let prior_shape_root = [3u8; 32];

        // Exercise the algebraic checks directly, bypassing the host checks on
        // shape, coverage, the initial BVA offset and raw entry arithmetic.
        let cases: Vec<Box<dyn Fn(&mut Table, &mut Table)>> = vec![
            Box::new(|s, _| s[0][0] = F::from_u64(2)),
            Box::new(|s, _| s[1][0] = s[1][0] + F::one()),
            Box::new(|s, _| s[1][reg.slots - 1] = F::one()),
            Box::new(|s, _| {
                let c = schema.dims();
                s[c][0] = s[c][0] + F::one();
            }),
            Box::new(|s, _| s[3 + 4 * reg.m][0] = F::one()),
            Box::new(|s, _| s[3 + 2 * reg.m + reg.m - 1][0] = F::one()), // non-prefix col_pref
            Box::new(|s, _| s[schema.dims() + 2][0] += F::one()),
            Box::new(|s, _| s[schema.dims() + 3][0] += F::one()),
            Box::new(|_, t| t[reg.raw_prefix().start][0] = F::one()),
            Box::new(|_, t| t[reg.raw_prefix().start][1] = F::zero()),
            Box::new(|_, t| t[reg.raw_slack().start][1] = F::one()),
            Box::new(|_, t| t[reg.raw_carries().start][0] = F::one()),
        ];
        for (idx, mutate) in cases.into_iter().enumerate() {
            let mut bad_shape = honest_shape.clone();
            let (mut t, omega, theta, phi) = start_transcript(prior_shape_root, cap.max_entries);
            let [t0, mut t1, t2] =
                build_witness_tables(reg, &pp.layout, cap.max_entries, omega, theta, phi)?;
            mutate(&mut bad_shape, &mut t1);
            let c0 = pcs.commit(&t0)?;
            let c1 = pcs.commit(&t1)?;
            let c2 = pcs.commit(&t2)?;
            t.bytes(b"s6/reg/r0", &c0.root());
            t.bytes(b"s6/reg/r1", &c1.root());
            t.bytes(b"s6/reg/r2", &c2.root());
            let lookup = RegLookup::new(&mut t);
            let omega_pows = squares(omega, reg.log());
            let rows = reg.rows();
            let address_col: Vec<F> = (1..=rows).map(|i| F::from_u64(i as u64)).collect();
            let w_mat_col: Vec<F> = (0..rows)
                .map(|i| omega * monomial_weight(i, &omega_pows))
                .collect();
            let leaves: Vec<[F; 4]> = (0..rows)
                .map(|j| {
                    lookup.leaves(
                        &[bad_shape[0][j], bad_shape[1][j], bad_shape[2][j]],
                        &[t1[0][j], t1[1][j], t1[2][j]],
                        address_col[j],
                        w_mat_col[j],
                    )
                })
                .collect();
            let res: Result<()> = (|| {
                let (_, lookup_point, leaf) = logup::prove(&mut t, leaves)?;
                let relation =
                    RegRelation::new(&mut t, reg, cap.max_entries, lookup, omega, theta, phi);
                let mut cols: Table = [bad_shape, t0, t1, t2].into_iter().flatten().collect();
                cols.push(address_col);
                cols.push(w_mat_col);
                cols.push(eq_table(&lookup_point));
                cols.push(eq_table(&relation.row_point));
                cols.push(eq_table(&relation.shift_point));
                cols.push(shift_prev_table(&relation.shift_point));
                let mut eq0 = vec![F::zero(); rows];
                eq0[0] = F::one();
                cols.push(eq0);
                let mut eq_slots = vec![F::zero(); rows];
                eq_slots[reg.slots] = F::one();
                cols.push(eq_slots);
                let target = relation.mix_leaf(leaf);
                sumcheck::prove(&mut t, cols, DEGREE, target, |row| relation.evaluate(row))?;
                Ok(())
            })();
            assert!(
                res.is_err(),
                "mutation case {idx} should have been rejected"
            );
        }
        Ok(())
    }
}
