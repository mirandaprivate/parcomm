//! Shared geometry and wire layout for the native and binary verifiers.
use mikros_qafold::{Digest as _, ProtocolHash};

pub(super) const DOMAIN: &[u8] = b"ParComm/section6/direct-ligero/v1";
pub(super) const MAGIC: &[u8; 8] = b"PCLIG001";

pub(super) fn order(modulus: u64, n: usize) -> usize {
    if modulus == 65521 {
        (n..=65520).find(|d| 65520 % d == 0).unwrap()
    } else {
        n
    }
}

pub(super) fn generator(modulus: u64, n: usize) -> u64 {
    let mut x = if modulus == 65521 { 17 } else { 3 };
    let mut e = (modulus - 1) / order(modulus, n) as u64;
    let mut y = 1;
    while e != 0 {
        if e & 1 != 0 {
            y = y * x % modulus;
        }
        x = x * x % modulus;
        e >>= 1;
    }
    y
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Profile {
    pub rows: usize,
    pub widths: [usize; 4],
    pub log_interleave: usize,
    pub k: usize,
    pub n: usize,
    pub queries: usize,
    pub g: u64,
    modulus: u64,
}

impl Profile {
    pub fn new(
        rows: usize,
        widths: [usize; 4],
        modulus: u64,
        requested: Option<usize>,
    ) -> Option<Self> {
        if !matches!(modulus, 65521 | 2130706433) || rows == 0 || widths.contains(&0) {
            return None;
        }
        let height = rows.checked_next_power_of_two()?;
        let width = widths.iter().max()?.checked_next_power_of_two()?;
        let cells = height.checked_mul(width)?;
        if cells > 1 << 30 {
            return None;
        }
        // Each physical lane is a consecutive run within one logical column.
        // The virtual matrix includes the all-zero suffix of columns.
        // Rate 1/4 needs 4*k distinct evaluation points. The two fields
        // allow different maximum lengths for power-of-two domains.
        let limit = if modulus == 65521 { 8192 } else { 16384 };
        let log = cells.ilog2() as usize;
        let log_interleave = requested.unwrap_or(log - height.min(limit).ilog2() as usize);
        let k = 1usize.checked_shl(log.checked_sub(log_interleave)? as u32)?;
        if k > height.min(limit) {
            return None;
        }
        let n = 4 * k;
        // Query every row on small domains. For a set of at least n/4
        // conflicting positions the probability of missing all is <= (3/4)^256.
        let queries = n.min(256);
        let p = Self {
            rows,
            widths,
            log_interleave,
            k,
            n,
            queries,
            g: generator(modulus, n),
            modulus,
        };
        if p.lanes().iter().sum::<usize>() > (1 << 24) / queries || p.bytes() > 256 << 20 {
            return None;
        }
        Some(p)
    }
    pub fn lanes(self) -> [usize; 4] {
        self.widths
            .map(|w| w * (self.rows.next_power_of_two() / self.k))
    }
    pub fn depth(self) -> usize {
        if self.queries == self.n {
            0
        } else {
            self.n.ilog2() as usize
        }
    }
    pub fn bytes(self) -> usize {
        MAGIC.len()
            + 32
            + 32 * self.k
            + 48 * self.k.ilog2() as usize
            + self.queries * (16 * self.lanes().iter().sum::<usize>() + 4 * 32 * self.depth())
    }
    pub fn digest(self) -> [u8; 32] {
        let mut h = ProtocolHash::new();
        h.update(DOMAIN);
        h.update(self.modulus.to_le_bytes());
        h.update(self.g.to_le_bytes());
        for v in [self.rows, self.log_interleave, self.k, self.n, self.queries]
            .into_iter()
            .chain(self.widths)
        {
            h.update((v as u64).to_le_bytes());
        }
        h.finalize().into()
    }
}
