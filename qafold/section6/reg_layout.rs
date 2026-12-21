//! Shared Section 6 shape-validity layout for the native and binary verifiers.
//! Every width, offset, and base-p decomposition parameter depends only on
//! public capacity bounds and the prime modulus.

pub(crate) const REG_DOMAIN: &[u8] = b"ParComm/shape-validity/section6/v2";
#[allow(dead_code)]
pub(crate) const REG_MAGIC: &[u8] = b"PCQA-S6R\x02";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RegLayout {
    pub m: usize,
    pub ell: usize,
    pub slots: usize,
    pub modulus: u64,
    pub ck: usize,
    pub pref_w: usize,
    pub max_q1: usize,
    pub p_bits: usize,
}

impl RegLayout {
    pub fn new(slots: usize, m: usize, ell: usize, modulus: u64) -> Option<Self> {
        let rows = slots.checked_mul(16)?;
        if !matches!(modulus, 65521 | 2130706433)
            || !slots.is_power_of_two()
            || !(4..=30).contains(&m)
            || !(10..=37).contains(&ell)
            || (rows as u128) >= modulus as u128
        {
            return None;
        }
        let max_dim = 1u128 << m;
        let p = modulus as u128;
        if max_dim >= p.checked_mul(p)? {
            return None;
        }
        let max_q1 = usize::try_from(max_dim / p).ok()?;
        if max_q1 >= 64 {
            return None;
        }
        let p_bits = if max_q1 == 0 {
            0
        } else {
            (64 - (modulus - 1).leading_zeros()) as usize
        };
        if max_q1 > 0 && p_bits > m {
            return None;
        }
        Some(Self {
            m,
            ell,
            slots,
            modulus,
            ck: m.div_ceil(2),
            pref_w: (2 * m).min(ell),
            max_q1,
            p_bits,
        })
    }

    pub fn rows(self) -> usize {
        16 * self.slots
    }

    pub fn log(self) -> usize {
        self.rows().ilog2() as usize
    }

    pub fn axis_q_width(self) -> usize {
        if self.max_q1 == 0 {
            0
        } else {
            self.max_q1 + 2 * self.p_bits + (self.p_bits - 1) + 2 * self.m
        }
    }

    pub fn widths(self) -> [usize; 4] {
        let w_shape = 5 + 4 * self.m + self.ell + 2 * self.m.div_ceil(15);
        let w_reg0 = 1 + 8 * self.m + 2 * (self.m - 1) + 2 * self.ck;
        let w_reg1 = self.bkt_area_c() + 1;
        let w_reg2 = if self.max_q1 == 0 {
            1
        } else {
            2 * self.axis_q_width()
        };
        [w_shape, w_reg0, w_reg1, w_reg2]
    }

    pub fn num_evals(self) -> usize {
        self.widths().iter().sum()
    }

    /// Derive the registration Ligero interleave log so `reg_aux` keeps the
    /// exact same codeword geometry `(k, n, g)` as the online `aux` profile,
    /// allowing the persistent `shape` Merkle root to be opened directly.
    pub fn interleave_log(
        self,
        online_widths: [usize; 4],
        online_interleave_log: usize,
    ) -> Option<usize> {
        let online_col_log = online_widths.into_iter().max()?.next_power_of_two().ilog2() as usize;
        let reg_col_log = self.widths().into_iter().max()?.next_power_of_two().ilog2() as usize;
        online_interleave_log
            .checked_add(reg_col_log)?
            .checked_sub(online_col_log)
    }

    // --- reg0 column ranges ---
    pub fn r_m1(self) -> std::ops::Range<usize> {
        1..1 + self.m
    }
    pub fn c_m1(self) -> std::ops::Range<usize> {
        1 + self.m..1 + 2 * self.m
    }
    pub fn cov_r_m1(self) -> std::ops::Range<usize> {
        1 + 2 * self.m..1 + 3 * self.m
    }
    pub fn cov_c_m1(self) -> std::ops::Range<usize> {
        1 + 3 * self.m..1 + 4 * self.m
    }
    pub fn pad_r(self) -> std::ops::Range<usize> {
        1 + 4 * self.m..1 + 5 * self.m
    }
    pub fn pad_c(self) -> std::ops::Range<usize> {
        1 + 5 * self.m..1 + 6 * self.m
    }
    pub fn pad_r_carry(self) -> std::ops::Range<usize> {
        let s = 1 + 6 * self.m;
        s..s + (self.m - 1)
    }
    pub fn pad_c_carry(self) -> std::ops::Range<usize> {
        let s = 1 + 7 * self.m - 1;
        s..s + (self.m - 1)
    }
    pub fn hi_r(self) -> std::ops::Range<usize> {
        let s = 1 + 8 * self.m - 2;
        s..s + self.m
    }
    pub fn hi_c(self) -> std::ops::Range<usize> {
        let s = 1 + 9 * self.m - 2;
        s..s + self.m
    }
    pub fn cov_r_ck(self) -> std::ops::Range<usize> {
        let s = 1 + 10 * self.m - 2;
        s..s + self.ck
    }
    pub fn cov_c_ck(self) -> std::ops::Range<usize> {
        let s = 1 + 10 * self.m - 2 + self.ck;
        s..s + self.ck
    }

    // --- reg1 column ranges ---
    pub fn bva_pref(self) -> std::ops::Range<usize> {
        3..3 + self.pref_w
    }
    pub fn bva_carry(self) -> std::ops::Range<usize> {
        let s = 3 + self.pref_w;
        s..s + (self.ell - 1)
    }
    // The raw entry prefix and final slack are integers in [0, 2^ell].
    pub fn raw_prefix(self) -> std::ops::Range<usize> {
        let s = self.bva_carry().end;
        s..s + self.ell + 1
    }
    pub fn raw_slack(self) -> std::ops::Range<usize> {
        let s = self.raw_prefix().end;
        s..s + self.ell + 1
    }
    pub fn raw_limbs(self) -> usize {
        (2 * self.m.div_ceil(4) - 1).max((self.ell + 1).div_ceil(4))
    }
    pub fn raw_carries(self) -> std::ops::Range<usize> {
        let s = self.raw_slack().end;
        s..s + 8 * (self.raw_limbs() - 1)
    }
    pub fn bkt_r_ck(self) -> std::ops::Range<usize> {
        let s = self.raw_carries().end;
        s..s + self.ck
    }
    pub fn bkt_c_ck(self) -> std::ops::Range<usize> {
        let s = self.bkt_r_ck().end;
        s..s + self.ck
    }
    pub fn bkt_area_r(self) -> usize {
        self.bkt_c_ck().end
    }
    pub fn bkt_area_c(self) -> usize {
        self.bkt_area_r() + 1
    }

    // --- reg2 per-axis offsets (axis in 0..2) ---
    pub fn q_sel(self, axis: usize) -> std::ops::Range<usize> {
        let base = axis * self.axis_q_width();
        base..base + self.max_q1
    }
    pub fn q_q0(self, axis: usize) -> std::ops::Range<usize> {
        let s = axis * self.axis_q_width() + self.max_q1;
        s..s + self.p_bits
    }
    pub fn q_diff(self, axis: usize) -> std::ops::Range<usize> {
        let s = axis * self.axis_q_width() + self.max_q1 + self.p_bits;
        s..s + self.p_bits
    }
    pub fn q_diff_carry(self, axis: usize) -> std::ops::Range<usize> {
        let s = axis * self.axis_q_width() + self.max_q1 + 2 * self.p_bits;
        s..s + (self.p_bits - 1)
    }
    pub fn q_inc_carry(self, axis: usize) -> std::ops::Range<usize> {
        let s = axis * self.axis_q_width() + self.max_q1 + 3 * self.p_bits - 1;
        s..s + self.m
    }
    pub fn q_add_carry(self, axis: usize) -> std::ops::Range<usize> {
        let s = axis * self.axis_q_width() + self.max_q1 + 3 * self.p_bits - 1 + self.m;
        s..s + self.m
    }
}
