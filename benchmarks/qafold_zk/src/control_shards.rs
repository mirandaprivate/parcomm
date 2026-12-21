//! Split a control circuit without cutting any individual constraint.
//! Pair numbers address the logical hidden segment (ports, then private).
//! The caller must bind copies of a pair across all shards that contain it.
use anyhow::{Result, ensure};
use binius_core::constraint_system::{
    ConstraintSystem, InoutSegment, ShiftedValueIndex, ValueIndex, ValueSegment, ZeroConstraint,
};
use binius_verifier::reduction::log_constraint_point;

// WiringInfo reserves the other 22 address bits for the operand and shifts.
const MAX_WIRING_BITS: usize = 41;
const TARGET_ROWS: usize = 1 << 19;

pub(crate) struct Shard {
    pub cs: ConstraintSystem,
    /// Global pair number for each consecutive pair of local hidden words.
    pub pairs: Vec<usize>,
}

pub(crate) fn partition(cs: &ConstraintSystem) -> Result<Vec<Shard>> {
    partition_with_target(cs, TARGET_ROWS)
}

/// Fixed binary gather, independent of all private values. Preserve the
/// column-major port order, including the repeated last lane of odd batches.
/// The first occurrence of each nonconstant word IS its control variable.
/// Further occurrences must agree with it. Constants are pinned explicitly.
pub(crate) struct Gather {
    pub offsets: Vec<u32>,
    // Physical words before the non-port witness. The optional selector
    // addresses ordered source pairs, including the two public digest pairs.
    pub prefix: usize,
    pub pair_ids: Option<Vec<u32>>,
}

impl Gather {
    pub fn logical_prefix(&self) -> usize {
        self.pair_ids
            .as_ref()
            .map_or(self.prefix, |ids| 2 * ids.len())
    }
}

struct Wiring {
    gather: Gather,
    // Old hidden word -> new hidden word, before packing adjacent words.
    canonical: Vec<u32>,
    copies: Vec<(u32, ValueIndex)>,
}

impl Wiring {
    fn new(cs: &ConstraintSystem, ports: impl Iterator<Item = ValueIndex>) -> Result<Self> {
        let mut canonical = vec![u32::MAX; cs.n_hidden_words(InoutSegment::Hidden)];
        let mut offsets = Vec::with_capacity(ports.size_hint().0);
        let mut copies = Vec::new();
        for src in ports {
            ensure!(
                (src.index() as usize) < cs.segment_len(src.segment()),
                "invalid or scratch port"
            );
            let pos = u32::try_from(offsets.len())?;
            ensure!(pos < ValueIndex::SEGMENT_CAPACITY, "too many ports");
            let offset = cs.word_offset(src);
            offsets.push(u32::try_from(offset)?);
            if src.segment() == ValueSegment::Constant {
                copies.push((pos, src));
            } else {
                let first = &mut canonical[offset - cs.n_const()];
                if *first == u32::MAX {
                    *first = pos;
                } else {
                    copies.push((pos, ValueIndex::inout(*first)));
                }
            }
        }
        let prefix = offsets.len();
        ensure!(
            prefix >= 4 && prefix.is_multiple_of(2),
            "invalid packed prefix"
        );
        // Non-port words follow the prefix in their original order.
        for (old, new) in canonical.iter_mut().enumerate() {
            if *new == u32::MAX {
                *new = u32::try_from(offsets.len())?;
                offsets.push(u32::try_from(cs.n_const() + old)?);
            }
        }
        Ok(Self {
            gather: Gather {
                offsets,
                prefix,
                pair_ids: None,
            },
            canonical,
            copies,
        })
    }

    fn matrix(cs: &ConstraintSystem, mut ports: impl Iterator<Item = ValueIndex>) -> Result<Self> {
        use std::collections::HashMap;
        // IDs are assigned in first-use order. Never group by witness value,
        // unordered sets of wires, or the randomized iteration order of a map.
        let mut seen = HashMap::new();
        let mut ids = Vec::with_capacity(ports.size_hint().0 / 2);
        let mut odd = false;
        let distinct = std::iter::from_fn(|| {
            loop {
                let lo = ports.next()?;
                let Some(hi) = ports.next() else {
                    odd = true;
                    return None;
                };
                let pair = [lo, hi];
                let next = seen.len();
                let id = *seen.entry(pair).or_insert(next as u32);
                ids.push(id);
                if id as usize == next {
                    return Some(pair);
                }
            }
        });
        let mut plan = Self::new(cs, distinct.flatten())?;
        ensure!(
            !odd && ids.starts_with(&[0, 1]),
            "invalid digest or unpaired port"
        );
        ensure!(
            ids.len() <= u32::MAX as usize,
            "port degree exceeds 32 bits"
        );
        plan.gather.pair_ids = Some(ids);
        Ok(plan)
    }
}

pub(crate) fn partition_sparse(
    cs: &ConstraintSystem,
    sources: impl Iterator<Item = ValueIndex>,
    matrix: bool,
) -> Result<(Gather, Vec<Shard>)> {
    let plan = if matrix {
        Wiring::matrix(cs, sources)?
    } else {
        Wiring::new(cs, sources)?
    };
    let shards = partition_plan(cs, TARGET_ROWS, Some(&plan))?;
    eprintln!(
        "sparse_ports={} copy_checks={} control_zero={} logical_ports={}",
        plan.gather.prefix - 4,
        plan.copies.len(),
        cs.zero_constraints.len(),
        plan.gather.logical_prefix() - 4
    );
    Ok((plan.gather, shards))
}

fn partition_with_target(cs: &ConstraintSystem, target: usize) -> Result<Vec<Shard>> {
    partition_plan(cs, target, None)
}

fn partition_plan(
    cs: &ConstraintSystem,
    target: usize,
    wiring: Option<&Wiring>,
) -> Result<Vec<Shard>> {
    let widest = [
        cs.zero_constraints.len() + wiring.map_or(0, |plan| plan.copies.len()),
        cs.and_constraints.len(),
        cs.imul_constraints.len(),
        cs.bmul_constraints.len(),
    ]
    .into_iter()
    .max()
    .unwrap();
    ensure!(
        widest >= 2 && target >= 2,
        "empty or singleton control circuit"
    );
    let maximum = widest / 2;
    let mut count = widest.div_ceil(target).min(maximum);
    loop {
        // Keep a single multiplication lookup when it fits. Redistribute it
        // before increasing the shard count if that first shard is too wide.
        if count > 1 && (1..=target).contains(&cs.imul_constraints.len()) {
            if let Some(shards) = split(cs, count, true, wiring)? {
                return Ok(shards);
            }
        }
        if let Some(shards) = split(cs, count, false, wiring)? {
            return Ok(shards);
        }
        ensure!(
            count < maximum,
            "control constraints exceed Binius wiring capacity"
        );
        count = (2 * count).min(maximum);
    }
}

/// Keep rare operations together rather than creating singleton tails.
fn slice<T: Clone>(rows: &[T], index: usize, count: usize) -> Vec<T> {
    let parts = count.min((rows.len() / 2).max(1));
    if index >= parts {
        return Vec::new();
    }
    rows[index * rows.len() / parts..(index + 1) * rows.len() / parts].to_vec()
}

fn terms(cs: &mut ConstraintSystem) -> impl Iterator<Item = &mut ShiftedValueIndex> {
    cs.zero_constraints
        .iter_mut()
        .flat_map(|c| &mut c.0)
        .chain(cs.and_constraints.iter_mut().flat_map(|c| &mut c.0))
        .chain(cs.imul_constraints.iter_mut().flat_map(|c| &mut c.0))
        .chain(cs.bmul_constraints.iter_mut().flat_map(|c| &mut c.0))
        .flatten()
}

fn split(
    cs: &ConstraintSystem,
    count: usize,
    single_lookup: bool,
    wiring: Option<&Wiring>,
) -> Result<Option<Vec<Shard>>> {
    let hidden = InoutSegment::Hidden;
    let prefix = wiring.map_or(cs.n_inout, |p| p.gather.prefix);
    let total = wiring.map_or(cs.n_hidden_words(hidden), |p| p.gather.offsets.len());
    if wiring.is_some() {
        ensure!(
            total <= ValueIndex::SEGMENT_CAPACITY as usize,
            "sparse control word index overflow"
        );
    }
    let mut covered = vec![false; prefix.div_ceil(2)];
    let mut shards = Vec::with_capacity(count);
    for index in 0..count {
        let mut local = ConstraintSystem {
            constants: cs.constants.clone(),
            n_inout: 0,
            n_private: 0,
            zero_constraints: slice(&cs.zero_constraints, index, count),
            and_constraints: slice(&cs.and_constraints, index, count),
            imul_constraints: slice(
                &cs.imul_constraints,
                index,
                if single_lookup { 1 } else { count },
            ),
            bmul_constraints: slice(&cs.bmul_constraints, index, count),
        };
        // Global inout indices here are temporary, resolved locally before
        // validation. No dense permutation matrix or per-bit address tags.
        let mut pairs = Vec::new();
        for term in terms(&mut local) {
            let wire = term.value_index;
            // Validate original references before merging the two segments.
            // Otherwise an out-of-range inout could alias a private wire.
            ensure!(
                (wire.index() as usize) < cs.segment_len(wire.segment()),
                "invalid original control operand"
            );
            if wire.segment() != ValueSegment::Constant {
                let src = cs.word_offset(wire) - cs.n_const();
                if let Some(plan) = wiring {
                    let dst = plan.canonical[src];
                    term.value_index = ValueIndex::inout(dst);
                    pairs.push(dst as usize / 2);
                } else {
                    pairs.push(src / 2);
                }
            }
        }
        if let Some(plan) = wiring {
            let start = index * plan.copies.len() / count;
            let end = (index + 1) * plan.copies.len() / count;
            for &(dst, src) in &plan.copies[start..end] {
                pairs.push(dst as usize / 2);
                if src.segment() != ValueSegment::Constant {
                    pairs.push(src.index() as usize / 2);
                }
                local
                    .zero_constraints
                    .push(ZeroConstraint::plain([ValueIndex::inout(dst), src]));
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        // BatchCommitLayout requires the hidden padded segment to span at
        // least the constant segment. Reuse global pairs if a shard is sparse.
        let required = match cs.log_public_words(hidden) {
            0 | 1 => 1,
            bits => (1usize << (bits - 2)) + 1,
        };
        if pairs.len() < required {
            ensure!(
                required <= total.div_ceil(2),
                "control constants exceed available hidden words"
            );
            pairs.extend(0..required);
            pairs.sort_unstable();
            pairs.dedup();
        }
        local.n_inout = 2 * pairs.len();
        if local.n_inout > ConstraintSystem::MAX_VALUES_PER_SEGMENT
            || local.log_segment_words(hidden) + log_constraint_point(&local) > MAX_WIRING_BITS
        {
            return Ok(None);
        }
        for &global in &pairs {
            if let Some(flag) = covered.get_mut(global) {
                *flag = true;
            }
        }
        for term in terms(&mut local) {
            let wire = term.value_index;
            if wire.segment() != ValueSegment::Constant {
                let global = if wiring.is_some() {
                    wire.index() as usize
                } else {
                    cs.word_offset(wire) - cs.n_const()
                };
                let pair = pairs.binary_search(&(global / 2)).expect("collected pair");
                term.value_index = ValueIndex::inout((2 * pair + global % 2) as u32);
            }
        }
        local.validate()?;
        pairs.shrink_to_fit();
        shards.push(Shard { cs: local, pairs });
    }
    if wiring.is_some() {
        // A pair may only be needed by the joint projection, e.g. two
        // otherwise unused hint outputs. Their values still have to be
        // committed. Include them without inventing a local constraint.
        let mut next = 0;
        for (pair, seen) in covered.iter_mut().enumerate() {
            if !*seen {
                let shard = &mut shards[next % count];
                shard.pairs.push(pair);
                shard.cs.n_inout += 2;
                *seen = true;
                next += 1;
            }
        }
        for shard in &shards {
            if shard.cs.n_inout > ConstraintSystem::MAX_VALUES_PER_SEGMENT
                || shard.cs.log_segment_words(hidden) + log_constraint_point(&shard.cs)
                    > MAX_WIRING_BITS
            {
                return Ok(None);
            }
            shard.cs.validate()?;
        }
    }
    ensure!(
        covered.into_iter().all(|flag| flag),
        "unreferenced control inout pair"
    );
    Ok(Some(shards))
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_core::{
        Word,
        constraint_system::{AndConstraint, BmulConstraint, ImulConstraint, ZeroConstraint},
    };

    #[test]
    fn matrix_selectors_share_only_identical_ordered_wires() -> Result<()> {
        let cs = ConstraintSystem {
            constants: vec![Word(0)],
            n_inout: 4,
            n_private: 2,
            zero_constraints: vec![],
            and_constraints: vec![],
            imul_constraints: vec![],
            bmul_constraints: vec![],
        };
        let lo = ValueIndex::private(0);
        let hi = ValueIndex::private(1);
        let zero = ValueIndex::constant(0);
        let digest = (0..4).map(ValueIndex::inout);
        let ports = [lo, hi, lo, hi, hi, lo, zero, zero, zero, zero, lo, zero];
        let plan = Wiring::matrix(&cs, digest.clone().chain(ports))?;
        assert_eq!(plan.gather.logical_prefix(), 16);
        assert_eq!(plan.gather.prefix, 12);
        assert_eq!(plan.gather.pair_ids.unwrap(), [0, 1, 2, 2, 3, 4, 4, 5]);
        assert!(Wiring::matrix(&cs, digest.clone().chain([lo])).is_err());
        assert!(Wiring::matrix(&cs, digest.chain([lo, ValueIndex::private(2)])).is_err());
        Ok(())
    }

    #[test]
    fn sparse_wiring_reuses_words_but_binds_every_copy() -> Result<()> {
        let input = ValueIndex::inout;
        let private = ValueIndex::private;
        let constant = ValueIndex::constant;
        let plain = ShiftedValueIndex::plain;
        let cs = ConstraintSystem {
            constants: vec![Word(3), Word(0)],
            n_inout: 4,
            n_private: 5,
            zero_constraints: vec![
                ZeroConstraint::plain([input(0), constant(0)]),
                ZeroConstraint::plain([input(1), private(0)]),
                ZeroConstraint::new([ShiftedValueIndex::sll(input(2), 1), plain(private(1))]),
                ZeroConstraint::plain([private(2), input(3)]),
            ],
            and_constraints: vec![AndConstraint::plain_abc([input(0)], [input(1)], [input(2)]); 4],
            imul_constraints: vec![],
            bmul_constraints: vec![],
        };
        // Different lanes, a constant, two repeated reads (including the
        // duplicate last lane) and a pair only bound by the joint opening.
        let ports = [
            input(0),
            input(1),
            input(2),
            input(3),
            private(1),
            private(0),
            constant(0),
            private(1),
            private(2),
            private(2),
            private(3),
            private(4),
        ];
        let plan = Wiring::new(&cs, ports.into_iter())?;
        assert_eq!(plan.copies.len(), 3);
        assert_eq!(plan.gather.offsets.len(), ports.len());
        let shards = partition_plan(&cs, 2, Some(&plan))?;
        assert!(shards.len() >= 2);
        crate::shard_links::route(&shards, ports.len(), ports.len(), None)?;
        let values = cs.value_vec_from_data(&[3, 7, 3, 9].map(Word), &[7, 6, 9, 11, 13].map(Word));
        cs.verify(&values)?;
        let words: Vec<_> = plan
            .gather
            .offsets
            .iter()
            .map(|&i| values.combined_witness()[i as usize])
            .collect();
        assert_eq!(words, [3, 7, 3, 9, 6, 7, 3, 6, 9, 9, 11, 13].map(Word));
        let valid = |data: &[Word]| {
            shards.iter().all(|s| {
                let local: Vec<_> = s
                    .pairs
                    .iter()
                    .flat_map(|&i| [data[2 * i], data[2 * i + 1]])
                    .collect();
                s.cs.verify(&s.cs.value_vec_from_data(&local, &[])).is_ok()
            })
        };
        assert!(valid(&words));
        for i in 4..10 {
            let mut changed = words.clone();
            changed[i].0 ^= 1 << 46;
            assert!(!valid(&changed), "unbound word {i}");
        }
        let mut swapped = words;
        swapped.swap(4, 5);
        assert!(!valid(&swapped));
        assert!(Wiring::new(&cs, [input(0), input(1), input(2), private(5)].into_iter()).is_err());
        Ok(())
    }

    #[test]
    fn forced_split_preserves_shifted_terms_and_global_pairs() {
        let input = ValueIndex::inout;
        let private = ValueIndex::private;
        let constant = ValueIndex::constant;
        let plain = ShiftedValueIndex::plain;
        // Odd prefix: (inout[2], private[0]) straddles the boundary.
        // Odd total: private[3] shares a pair with a zero padding word.
        let cs = ConstraintSystem {
            constants: vec![Word(3), Word(0)],
            n_inout: 3,
            n_private: 4,
            zero_constraints: vec![
                ZeroConstraint::plain([input(0), constant(0)]),
                ZeroConstraint::plain([input(1), private(0)]),
                ZeroConstraint::new([ShiftedValueIndex::sll(input(2), 1), plain(private(3))]),
                ZeroConstraint::plain([input(2), constant(0)]),
            ],
            and_constraints: vec![AndConstraint::plain_abc([input(0)], [input(1)], [input(2)]); 4],
            imul_constraints: vec![
                ImulConstraint([
                    vec![plain(input(0))],
                    vec![plain(private(0))],
                    vec![plain(private(1))],
                    vec![plain(private(2))],
                ]);
                2
            ],
            bmul_constraints: vec![BmulConstraint::default(); 2],
        };
        let mut words = [3, 7, 3, 7, 21, 0, 6, 0].map(Word);
        cs.verify(&cs.value_vec_from_data(&words[..3], &words[3..7]))
            .unwrap();
        let shards = partition_with_target(&cs, 2).unwrap();
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].pairs, [0, 1, 2]);
        assert_eq!(shards[1].pairs, [0, 1, 3]);
        assert_eq!(shards[0].cs.imul_constraints.len(), 2);
        assert!(shards[1].cs.imul_constraints.is_empty());
        let check = |shard: &Shard, words: &[Word]| {
            let local: Vec<_> = shard
                .pairs
                .iter()
                .flat_map(|&i| [words[2 * i], words[2 * i + 1]])
                .collect();
            shard.cs.verify(&shard.cs.value_vec_from_data(&local, &[]))
        };
        for shard in &shards {
            assert_eq!(shard.cs.constants, cs.constants);
            assert_eq!(shard.cs.n_inout, 2 * shard.pairs.len());
            assert_eq!(shard.cs.n_private, 0);
            check(shard, &words).unwrap();
        }
        words[6] = Word(7);
        assert!(check(&shards[1], &words).is_err());
    }
}
