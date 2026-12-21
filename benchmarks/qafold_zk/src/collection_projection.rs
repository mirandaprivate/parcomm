//! One post-commitment fingerprint binds all calls to the control trace.
//! Two 64-bit words occupy one F element. In the control trace, the first
//! two elements are the salted digest. The remaining ports, in group and
//! column order, have the same weights as their copies on the operation chips.
//! In characteristic two matching copies cancel. Each unmatched packed pair
//! changes a separate coefficient of the polynomial in the challenge.

use crate::{binding::Batches, projection::geometric};
use binius_field::{FieldOps, Ghash128b as F, arch::OptimalPackedB128 as Packed};
use binius_math::FieldBuffer;

const DIGEST_PAIRS: usize = 2;

/// Columns occupy a power-of-two stride in each satellite trace, but only
/// their active pairs enter the fingerprint. For an odd count both traces
/// place a duplicate of the final call in the high half of its last pair.
struct Block {
    first_power: usize,
    columns: usize,
    pairs: usize,
    column_step: usize,
    log_stride: usize,
}

fn block(batches: Batches, index: usize, log_len: usize) -> Block {
    let offset = |count: usize| {
        (if batches.projected {
            // The projected digest has its own residual. The first 128 powers
            // serve the singleton masks on both sides of the projection.
            assert_ne!(
                index, 0,
                "projected control requires the sparse routing map"
            );
            opening_gadgets::dispatch::AUX_PAIRS
        } else {
            DIGEST_PAIRS
        }) + batches
            .groups()
            .take(count)
            .map(|group| group.columns * group.count.div_ceil(2))
            .sum::<usize>()
    };
    if index == 0 {
        // The control prefix is contiguous and has no per-column slack.
        return Block {
            first_power: 0,
            columns: 1,
            pairs: offset(batches.groups().count()),
            column_step: 0,
            log_stride: log_len,
        };
    }
    let (which, first, rows) = batches.range(index);
    let group = batches.groups().nth(which).unwrap();
    Block {
        first_power: offset(which) + first / 2,
        columns: group.columns,
        pairs: rows / 2,
        // Each column advances over the complete original operation group.
        column_step: group.count.div_ceil(2),
        // Each sum column still holds consecutive pairs. A short batch now
        // spans at least one full 128-lane block, with zero-weight slack.
        log_stride: crate::binding::padded_rows(rows, batches.lanes(which)).ilog2() as usize - 1,
    }
}

fn power<E: FieldOps>(base: &E, mut exponent: usize) -> E {
    let mut result = E::one();
    let mut factor = base.clone();
    while exponent != 0 {
        if exponent & 1 != 0 {
            result *= &factor;
        }
        exponent >>= 1;
        factor = factor.clone() * factor;
    }
    result
}

pub fn weights(batches: Batches, index: usize, log_len: usize, x: F) -> FieldBuffer<Packed> {
    let block = block(batches, index, log_len);
    let mut result = FieldBuffer::zeros(log_len);
    for col in 0..block.columns {
        let mut weight = power(&x, block.first_power + col * block.column_step);
        for pair in 0..block.pairs {
            result.set((col << block.log_stride) + pair, weight);
            weight *= x;
        }
    }
    result
}

/// Multilinear extension of [1, base, ..., base^(length-1), 0, ...].
/// Fold from low to high bits. At bit k, `full` covers the whole lower cube
/// and `prefix` covers indices below the low k bits of length. This takes
/// logarithmic work even for a non-power-of-two prefix.
fn geometric_prefix<E: FieldOps>(base: &E, length: usize, point: &[E]) -> E {
    assert!(length <= 1 << point.len());
    if length == 1 << point.len() {
        return geometric(base, point);
    }
    let mut prefix = E::zero();
    let mut full = E::one();
    let mut factor = base.clone();
    for (bit, coordinate) in point.iter().enumerate() {
        let low = E::one() - coordinate;
        let high = factor.clone() * coordinate;
        if (length >> bit) & 1 == 0 {
            prefix *= &low;
        } else {
            prefix = full.clone() * &low + prefix * &high;
        }
        full *= low + high;
        factor = factor.clone() * factor;
    }
    prefix
}

pub fn evaluate<E: FieldOps>(batches: Batches, index: usize, x: &E, point: &[E]) -> E {
    let block = block(batches, index, point.len());
    let (pairs, columns) = point.split_at(block.log_stride);
    let pair_eval = geometric_prefix(x, block.pairs, pairs);
    if index == 0 {
        return pair_eval;
    }
    let column_eval = geometric_prefix(&power(x, block.column_step), block.columns, columns);
    power(x, block.first_power) * pair_eval * column_eval
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binding::{Group, Layout, Statement};
    use binius_core::Word;
    use binius_field::Field;

    fn groups(count: usize) -> [Group; 2] {
        [
            Group { count, columns: 3 },
            Group {
                count: 6,
                columns: 5,
            },
        ]
    }

    #[test]
    fn factored_projection_matches_dense_mle_for_each_chip() {
        for count in [1, 2, 3, 4, 5, 8, 9, 15, 16, 19] {
            let layout = Layout::Collection(Batches::full(groups(count)));
            for index in 0..3 {
                let log_len = if index == 0 {
                    6
                } else {
                    layout.instances(index) + 2
                };
                let point: Vec<_> = (0..log_len).map(|i| F::new(13 + 127 * i as u128)).collect();
                for x in [F::ZERO, F::ONE, F::new(57)] {
                    let challenges = [x, F::new(91), F::new(72)];
                    let mut values: Vec<_> = layout
                        .weights(index, log_len, challenges)
                        .iter_scalars()
                        .collect();
                    for coordinate in &point {
                        values = values
                            .chunks_exact(2)
                            .map(|pair| pair[0] + *coordinate * (pair[1] - pair[0]))
                            .collect();
                    }
                    assert_eq!(values, [layout.evaluate(index, &challenges, &point)]);
                }
            }
        }
    }

    #[test]
    fn sums_follow_every_product_column_and_bind_the_last_lane() {
        let mut b = Batches::limited(groups(5), 2).unwrap();
        b.sums = Some(Group {
            count: 5,
            columns: 3,
        });
        let layout = Layout::Collection(b);
        assert_eq!(b.tables(), 4);
        assert_eq!(b.range(4), (2, 0, 6));
        let challenges = [F::new(173), F::ZERO, F::ZERO];
        let control = layout.weights(0, 6, challenges);
        let sums = layout.weights(4, 5, challenges);
        let offset = 2 + 3 * 3 + 5 * 3;
        for col in 0..3 {
            for pair in 0..3 {
                assert_eq!(
                    sums.get(4 * col + pair),
                    control.get(offset + 3 * col + pair)
                );
            }
            assert_eq!(sums.get(4 * col + 3), F::ZERO);
        }
        assert_ne!(sums.get(10), F::ZERO);
        assert_eq!(control.get(offset + 9), F::ZERO);
    }

    #[test]
    fn dot_geometry_is_domain_separated_and_requires_sums() -> anyhow::Result<()> {
        let digest = [Word(9); 8];
        let statement = Statement::Collection(&digest);
        let words = |b| statement.words(Layout::Collection(b));
        let mut base = Batches::full(groups(5));
        let dots = Group {
            count: 5,
            columns: 12,
        };
        assert_eq!(base.dot_batches(), 0);
        assert!(base.with_dots(dots, 3).is_err());
        base.sums = Some(Group {
            count: 3,
            columns: 3,
        });
        let mut expected = vec![Word(u64::from_le_bytes(*b"QACOLL01"))];
        expected.extend([5, 3, 6, 5].map(Word));
        expected.extend([Word(u64::from_le_bytes(*b"QASUM001")), Word(3), Word(3)]);
        expected.extend(digest);
        assert_eq!(words(base)?, expected);
        for log in [0, 31] {
            assert!(base.with_dots(dots, log).is_err());
        }
        assert!(base.with_dots(Group { count: 0, ..dots }, 3).is_err());
        assert!(base.with_dots(Group { columns: 0, ..dots }, 3).is_err());
        let mut batches = base.with_dots(dots, 3)?;
        let encoded = words(batches)?;
        expected.truncate(expected.len() - digest.len());
        expected.push(Word(u64::from_le_bytes(*b"QADOT001")));
        expected.extend([5, 12, 3].map(Word));
        expected.extend(digest);
        assert_eq!(encoded, expected);
        assert_ne!(encoded, words(base.with_dots(dots, 4)?)?);
        batches.sums = None;
        assert!(words(batches).is_err());
        Ok(())
    }

    #[test]
    fn dot_tail_matches_dense_projection_and_shared_control_pairs() -> anyhow::Result<()> {
        use crate::{control_shards::Shard, shard_links};
        use binius_frontend::CircuitBuilder;

        let mut base = Batches::limited(groups(5), 2)?
            .with_hash_log(2)?
            .with_sum_log(2)?;
        base.sums = Some(Group {
            count: 5,
            columns: 3,
        });
        let batches = base.with_dots(
            Group {
                count: 13,
                columns: 12,
            },
            3,
        )?;
        assert_eq!(batches.tables(), 8);
        assert_eq!(batches.dot_batches(), 2);
        assert_eq!(batches.range(7), (3, 0, 8));
        assert_eq!(batches.range(8), (3, 8, 6));
        let layout = Layout::Collection(batches);
        let point: Vec<_> = (0..7).map(|i| F::new(31 + i * 13)).collect();
        for x in [F::ZERO, F::ONE, F::new(53)] {
            let challenges = [x, F::ZERO, F::ZERO];
            for slot in 0..=batches.tables() {
                let weights = layout.weights(slot, point.len(), challenges);
                let mut dense: Vec<_> = weights.iter_scalars().collect();
                for &coord in &point {
                    dense = dense
                        .chunks_exact(2)
                        .map(|v| v[0] + coord * (v[1] - v[0]))
                        .collect();
                }
                assert_eq!(dense, [layout.evaluate(slot, &challenges, &point)]);
            }
        }

        // The fifth active row of the final batch is duplicated in its
        // last pair. The fourth pair in each column is power-of-two slack.
        let x = F::new(53);
        let offset = DIGEST_PAIRS + 3 * 3 + 5 * 3 + 3 * 3;
        let first = weights(batches, 7, 6, x);
        let last = weights(batches, 8, 6, x);
        for col in 0..12 {
            for pair in 0..7 {
                let weight = if pair < 4 {
                    first.get(4 * col + pair)
                } else {
                    last.get(4 * col + pair - 4)
                };
                assert_eq!(weight, x.pow([(offset + 7 * col + pair) as u64]));
            }
            assert_eq!(last.get(4 * col + 3), F::ZERO);
        }

        // Route the last logical dot pair from the same source as the
        // first hash pair. Its two control copies share an edge whose
        // exponent must come after every logical dot port.
        let logical = offset + 12 * 7;
        let physical = logical - 1;
        let ids: Vec<_> = (0..physical as u32).chain([2]).collect();
        let shard = |pairs: Vec<usize>| {
            let builder = CircuitBuilder::new();
            for _ in 0..2 * pairs.len() {
                let port = builder.add_inout();
                builder.assert_zero("fits u32", builder.shr(port, 32));
            }
            let cs = builder.build().constraint_system().clone();
            Shard { cs, pairs }
        };
        let shards = [shard(vec![0, 1, 2]), shard((2..physical).collect())];
        let routes = shard_links::route(&shards, physical * 2, physical * 2, Some(&ids))?;
        let edge = routes[0].weights(2, x).get(2);
        assert_eq!(edge, x.pow([logical as u64]));
        let linked = edge + routes[1].weights(7, x).get(0);
        let hash = weights(batches, 1, 4, x).get(0);
        let tail = last.get(11 * 4 + 2);
        assert_eq!(linked + hash + tail, F::ZERO);
        assert_ne!(tail * F::new(1 << 64), F::ZERO);
        Ok(())
    }

    #[test]
    fn bounded_hashes_and_products_use_global_column_powers() {
        for count in [1, 2, 3, 4, 5, 7, 8, 9, 11, 13, 15, 19] {
            let mut g = groups(count);
            g[1].count = count;
            let full = Layout::Collection(Batches::full(g));
            for log in 1..=3 {
                let batches = Batches::limited(g, log)
                    .unwrap()
                    .with_hash_log(log)
                    .unwrap();
                let layout = Layout::Collection(batches);
                for x in [F::ZERO, F::ONE, F::new(53)] {
                    let challenges = [x, F::new(7), F::new(13)];
                    for group in 0..=1 {
                        let expected = full.weights(1 + group, 7, challenges);
                        let mut covered = 0;
                        let first = if group == 0 { 1 } else { 1 + batches.hashes() };
                        let last = if group == 0 {
                            batches.hashes()
                        } else {
                            batches.tables()
                        };
                        for slot in first..=last {
                            let (which, start, rows) = batches.range(slot);
                            assert_eq!((which, start), (group, covered));
                            covered += rows;
                            let stride = 1 << (layout.instances(slot) - 1);
                            let point: Vec<_> = (0..7).map(|i| F::new(31 + i * 13)).collect();
                            let w = layout.weights(slot, point.len(), challenges);
                            for col in 0..g[group].columns {
                                for pair in 0..stride {
                                    let want = if pair < rows / 2 {
                                        expected.get(
                                            (col << (full.instances(1 + group) - 1))
                                                + start / 2
                                                + pair,
                                        )
                                    } else {
                                        F::ZERO
                                    };
                                    assert_eq!(w.get(col * stride + pair), want);
                                }
                            }
                            let mut dense: Vec<_> = w.iter_scalars().collect();
                            for &coord in &point {
                                dense = dense
                                    .chunks_exact(2)
                                    .map(|v| v[0] + coord * (v[1] - v[0]))
                                    .collect();
                            }
                            assert_eq!(dense, [layout.evaluate(slot, &challenges, &point)]);
                        }
                        assert_eq!(covered, count.next_multiple_of(2));
                    }
                }
            }
        }
        assert!(Batches::full(groups(2)).with_hash_log(0).is_err());
        assert!(Batches::full(groups(2)).with_hash_log(31).is_err());
        assert!(Batches::limited(groups(2), 0).is_err());
        assert!(Batches::limited(groups(2), 31).is_err());
    }

    #[test]
    fn hash_geometry_is_bound_only_when_the_layout_changes() {
        let statement = Statement::Collection(&[Word(0); 8]);
        let full = Batches::full(groups(9));
        let words = |b| statement.words(Layout::Collection(b)).unwrap();
        assert_eq!(words(full), words(full.with_hash_log(4).unwrap()));
        let split = words(full.with_hash_log(2).unwrap());
        assert_eq!(split[5], Word(u64::from_le_bytes(*b"QAHASH01")));
        assert_eq!(split[6], Word(4));
        assert_ne!(split, words(full.with_hash_log(3).unwrap()));
        assert_ne!(split, words(Batches::limited(groups(9), 2).unwrap()));
    }

    #[test]
    fn links_cancel_only_at_matching_positions_and_padding_is_ignored() {
        let layout = Layout::Collection(Batches::full(groups(5)));
        let words = [1, 2, 3, 4, 5, 6, 7, 8].map(Word);
        let statement = Statement::Collection(&words);
        let public = statement.words(layout).unwrap();
        assert_eq!(&public[1..5], &[5, 3, 6, 5].map(Word));
        assert_eq!(&public[5..], &words);
        assert_eq!([0, 1, 2].map(|index| layout.instances(index)), [0, 3, 3]);
        let challenges = [F::new(189), F::ZERO, F::ZERO];
        let control = layout.weights(0, 5, challenges);
        let mut fingerprint =
            F::new(1 | (2 << 64)) * control.get(0) + F::new(3 | (4 << 64)) * control.get(1);
        let mut next = 2;
        for (index, group) in groups(5).into_iter().enumerate() {
            let weights = layout.weights(index + 1, 5, challenges);
            for col in 0..group.columns {
                for pair in 0..3 {
                    let low = 2 * pair;
                    let high = (low + 1).min(group.count - 1);
                    let value = |row| (100 * (index + 1) + 10 * col + row) as u128;
                    let packed = F::new(value(low) | (value(high) << 64));
                    fingerprint += control.get(next) * packed;
                    fingerprint += weights.get(4 * col + pair) * packed;
                    assert_eq!(control.get(next), challenges[0].pow([next as u64]));
                    next += 1;
                }
                assert_eq!(weights.get(4 * col + 3), F::ZERO);
            }
            assert!(
                weights
                    .iter_scalars()
                    .skip(4 * group.columns)
                    .all(|v| v == F::ZERO)
            );
        }
        assert!(control.iter_scalars().skip(next).all(|v| v == F::ZERO));
        assert_eq!(fingerprint, statement.target(challenges));
        // Tamper with the high half of the final pair of the first column.
        let delta = layout.weights(1, 5, challenges).get(2) * F::new(1 << 64);
        assert_ne!(fingerprint + delta, statement.target(challenges));
    }
}
