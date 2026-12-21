//! One public check against one or more hidden M4 traces.
use crate::{
    collection_projection,
    paths::{PublicPath, statement_words},
    projection,
};
use anyhow::{Result, ensure};
use binius_core::Word;
use binius_field::{Field, FieldOps, Ghash128b as F, arch::OptimalPackedB128 as Packed};
use binius_math::FieldBuffer;

/// One bit plane occupies a word per M4 instance and spans a pair of instances.
pub(crate) const SUM_LANES: usize = u64::BITS as usize;

pub(crate) fn padded_rows(rows: usize, lanes: usize) -> usize {
    rows.next_power_of_two().max(2 * lanes)
}

/// Dimensions before padding. Each operation contributes one word per column.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub count: usize,
    pub columns: usize,
}

/// Keep the logical prefix in column order. Split physical operation
/// tables only after pairing the final (possibly odd) invocation.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Batches {
    pub projected: bool,
    groups: [Group; 2],
    pub sums: Option<Group>,
    pub packed_sums: bool,
    pub dots: Option<Group>,
    hash_rows: usize,
    product_rows: usize,
    sum_rows: usize,
    dot_rows: usize,
}

impl Batches {
    pub fn full(groups: [Group; 2]) -> Self {
        Self {
            projected: false,
            groups,
            sums: None,
            packed_sums: false,
            dots: None,
            hash_rows: groups[0].count.max(2).next_power_of_two(),
            product_rows: groups[1].count.max(2).next_power_of_two(),
            sum_rows: usize::MAX,
            dot_rows: usize::MAX,
        }
    }

    pub fn limited(groups: [Group; 2], log: usize) -> Result<Self> {
        ensure!((1..=30).contains(&log), "invalid product batch log");
        let mut result = Self::full(groups);
        result.product_rows = result.product_rows.min(1usize << log);
        Ok(result)
    }

    pub fn with_hash_log(mut self, log: usize) -> Result<Self> {
        ensure!((1..=30).contains(&log), "invalid hash batch log");
        self.hash_rows = self.hash_rows.min(1usize << log);
        Ok(self)
    }

    pub fn lanes(self, which: usize) -> usize {
        if which == 2 && self.packed_sums {
            SUM_LANES
        } else {
            1
        }
    }

    pub fn hashes(self) -> usize {
        self.groups[0].count.div_ceil(self.hash_rows)
    }

    pub fn with_sum_log(mut self, log: usize) -> Result<Self> {
        ensure!((1..=30).contains(&log), "invalid addition batch log");
        self.sum_rows = 1usize << log;
        Ok(self)
    }

    pub fn additions(self) -> usize {
        self.sums.map_or(0, |g| g.count.div_ceil(self.sum_rows))
    }

    pub fn with_dots(mut self, group: Group, log: usize) -> Result<Self> {
        ensure!(
            self.sums.is_some(),
            "dot products require an addition table"
        );
        ensure!(group.count > 0 && group.columns > 0, "empty dot table");
        ensure!((1..=30).contains(&log), "invalid dot batch log");
        self.dots = Some(group);
        self.dot_rows = 1usize << log;
        Ok(self)
    }

    pub fn dot_batches(self) -> usize {
        self.dots.map_or(0, |g| g.count.div_ceil(self.dot_rows))
    }

    pub fn products(self) -> usize {
        self.groups[1].count.div_ceil(self.product_rows)
    }

    pub fn groups(self) -> impl Iterator<Item = Group> {
        self.groups.into_iter().chain(self.sums).chain(self.dots)
    }

    pub fn tables(self) -> usize {
        self.hashes() + self.products() + self.additions() + self.dot_batches()
    }

    pub fn prefix_words(self) -> usize {
        4 + if self.projected {
            2 * opening_gadgets::dispatch::AUX_PAIRS
        } else {
            0
        }
    }

    pub fn logical_pairs(self) -> usize {
        self.prefix_words() / 2
            + self
                .groups()
                .map(|g| g.columns * g.count.div_ceil(2))
                .sum::<usize>()
    }

    /// Logical slots: control, hash, product, optional sum and dot tables.
    /// Return the operation group, first row and number of paired rows.
    pub fn range(self, slot: usize) -> (usize, usize, usize) {
        assert!((1..=self.tables()).contains(&slot));
        let (group, batch, limit) = if slot <= self.hashes() {
            (0, slot - 1, self.hash_rows)
        } else if slot <= self.hashes() + self.products() {
            (1, slot - 1 - self.hashes(), self.product_rows)
        } else if slot <= self.hashes() + self.products() + self.additions() {
            (2, slot - 1 - self.hashes() - self.products(), self.sum_rows)
        } else {
            (
                3,
                slot - 1 - self.hashes() - self.products() - self.additions(),
                self.dot_rows,
            )
        };
        let start = batch * limit;
        let rows = (self.groups().nth(group).unwrap().count - start).min(limit);
        (group, start, rows.next_multiple_of(2))
    }
}

#[derive(Copy, Clone)]
pub enum Layout {
    Paths(usize),
    Openings { count: usize, columns: usize },
    Collection(Batches),
}

#[derive(Copy, Clone)]
pub enum Statement<'a> {
    Paths(&'a [PublicPath]),
    Openings(&'a [Vec<Word>]),
    /// Salted digest followed by the hash of canonical public data and claims.
    Collection(&'a [Word; 8]),
}

impl Layout {
    pub fn projected(self) -> Option<usize> {
        match self {
            Self::Collection(batches) if batches.projected => Some(batches.logical_pairs()),
            _ => None,
        }
    }

    pub fn log_instances(self) -> usize {
        match self {
            Self::Paths(pairs) => projection::log_instances(2 * pairs),
            Self::Openings { count, .. } => count.ilog2() as usize,
            Self::Collection(_) => 0,
        }
    }

    /// Base-two log of the number of instances in the indexed trace.
    pub fn instances(self, index: usize) -> usize {
        match self {
            Self::Collection(batches) if index != 0 => {
                let (which, _, rows) = batches.range(index);
                let lanes = batches.lanes(which);
                (padded_rows(rows, lanes) / lanes).ilog2() as usize
            }
            _ => {
                assert_eq!(index, 0);
                self.log_instances()
            }
        }
    }

    pub fn evaluate<E: FieldOps>(self, index: usize, challenges: &[E; 3], point: &[E]) -> E {
        match self {
            Self::Collection(batches) => {
                collection_projection::evaluate(batches, index, &challenges[0], point)
            }
            Self::Paths(pairs) => projection::evaluate(pairs, challenges, point),
            Self::Openings { columns, .. } => {
                let (pairs, wires) = point.split_at(self.log_instances() - 1);
                let mut column_eval = E::zero();
                // Horner on the active inout prefix. The rest has weight zero.
                for col in (0..columns).rev() {
                    let mut basis = E::one();
                    for (k, coord) in wires.iter().enumerate() {
                        basis *= if col >> k & 1 == 0 {
                            E::one() - coord
                        } else {
                            coord.clone()
                        };
                    }
                    column_eval = column_eval * &challenges[1] + basis;
                }
                column_eval * projection::geometric(&challenges[0], pairs)
            }
        }
    }

    pub fn weights(self, index: usize, log_len: usize, challenges: [F; 3]) -> FieldBuffer<Packed> {
        match self {
            Self::Collection(batches) => {
                collection_projection::weights(batches, index, log_len, challenges[0])
            }
            Self::Paths(pairs) => projection::transparent(log_len, pairs, challenges),
            Self::Openings { count, columns } => {
                let mut out = FieldBuffer::zeros(log_len);
                let mut col_power = F::ONE;
                for col in 0..columns {
                    let mut power = col_power;
                    for pair in 0..count / 2 {
                        out.set(col * (count / 2) + pair, power);
                        power *= challenges[0];
                    }
                    col_power *= challenges[1];
                }
                out
            }
        }
    }
}

impl Statement<'_> {
    pub fn words(self, layout: Layout) -> Result<Vec<Word>> {
        match (self, layout) {
            (Self::Collection(digests), Layout::Collection(batches)) => {
                let mut words = vec![Word(u64::from_le_bytes(*b"QACOLL01"))];
                if batches.projected {
                    words.push(Word(u64::from_le_bytes(*b"QAMASK05")));
                    words.push(Word(opening_gadgets::dispatch::AUX_PAIRS as u64));
                    words.push(Word(u64::from_le_bytes(*b"AFRIZK01")));
                    words.push(Word(crate::additive_fri::LOG_RATE as u64));
                    words.push(Word(crate::additive_fri::QUERIES as u64));
                }
                for group in batches.groups {
                    ensure!(
                        group.count > 0 && group.columns > 0,
                        "empty collection group"
                    );
                    words.extend([Word(group.count as u64), Word(group.columns as u64)]);
                }
                if batches.hashes() > 1 {
                    words.push(Word(u64::from_le_bytes(*b"QAHASH01")));
                    words.push(Word(batches.hash_rows as u64));
                }
                if batches.products() > 1 {
                    words.push(Word(u64::from_le_bytes(*b"QAPROD01")));
                    words.push(Word(batches.product_rows as u64));
                }
                if batches.packed_sums {
                    ensure!(
                        cfg!(feature = "outer-packed-sums")
                            && batches.projected
                            && batches.sums.is_some(),
                        "invalid packed addition layout"
                    );
                    words.push(Word(u64::from_le_bytes(*b"QASUM128")));
                }
                if let Some(sums) = batches.sums {
                    ensure!(
                        sums.count > 0 && sums.columns == 3,
                        "invalid addition table"
                    );
                    words.push(Word(u64::from_le_bytes(*b"QASUM001")));
                    words.extend([Word(sums.count as u64), Word(sums.columns as u64)]);
                    if batches.additions() > 1 {
                        words.push(Word(u64::from_le_bytes(*b"QASPLT01")));
                        words.push(Word(batches.sum_rows as u64));
                    }
                }
                if let Some(dots) = batches.dots {
                    ensure!(
                        batches.sums.is_some()
                            && dots.count > 0
                            && dots.columns > 0
                            && batches.dot_rows.is_power_of_two()
                            && (2..=1usize << 30).contains(&batches.dot_rows),
                        "invalid dot table"
                    );
                    // Bind the configured log even when the last batch is the only one.
                    words.extend([
                        Word(u64::from_le_bytes(*b"QADOT001")),
                        Word(dots.count as u64),
                        Word(dots.columns as u64),
                        Word(u64::from(batches.dot_rows.ilog2())),
                    ]);
                }
                words.extend_from_slice(digests);
                Ok(words)
            }
            (Self::Paths(paths), Layout::Paths(pairs)) => {
                ensure!(paths.len() == 2 * pairs, "incorrect path count");
                Ok(statement_words(paths))
            }
            (Self::Openings(items), Layout::Openings { count, columns }) => {
                ensure!(
                    items.len() == count && items.iter().all(|item| item.len() == columns),
                    "incorrect opening shape"
                );
                let mut words = vec![
                    Word(u64::from_le_bytes(*b"QAOPEN01")),
                    Word(count as u64),
                    Word(columns as u64),
                ];
                words.extend(items.iter().flatten().copied());
                Ok(words)
            }
            _ => anyhow::bail!("statement does not match verifier"),
        }
    }

    pub fn target(self, challenges: [F; 3]) -> F {
        match self {
            Self::Collection(words) => {
                let pack = |lo: Word, hi: Word| F::new(u128::from(lo.0) | (u128::from(hi.0) << 64));
                pack(words[0], words[1]) + challenges[0] * pack(words[2], words[3])
            }
            Self::Paths(paths) => projection::target(paths, challenges),
            Self::Openings(items) => {
                let mut value = F::ZERO;
                for pair in items.chunks_exact(2).rev() {
                    let mut row = F::ZERO;
                    for (left, right) in pair[0].iter().zip(&pair[1]).rev() {
                        let packed = F::new(u128::from(left.0) | (u128::from(right.0) << 64));
                        row = row * challenges[1] + packed;
                    }
                    value = value * challenges[0] + row;
                }
                value
            }
        }
    }
}
