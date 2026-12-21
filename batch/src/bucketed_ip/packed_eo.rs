//! Streaming Packed EO-LiteBullet proofs, verification, and in-place folding.

use super::*;
use std::{io::Cursor, time::Instant};

pub(super) fn packed_eo_litebullet_fiat_shamir<F: PrimeField + Absorb>(
    logical_len: usize,
    packing_stride: usize,
    claimed: F,
    binding: Option<F>,
) -> FiatShamir<F> {
    let mut fs = FiatShamir::<F>::new();
    fs.push(&0x5041_434b_4544_454f_u64);
    fs.push(&(logical_len as u64));
    fs.push(&(packing_stride as u64));
    fs.push(&claimed);
    if let Some(binding) = binding {
        fs.push(&0x424f_554e_44_u64);
        fs.push(&binding);
    }
    fs
}

fn tensor_project_prefix_strided_allocation_free<F: Field>(
    values: &[F],
    start: usize,
    stride: usize,
    physical_len: usize,
    factors: &[(F, F)],
) -> (F, u64) {
    if physical_len == 0 {
        return (F::zero(), 0);
    }
    if factors.is_empty() {
        debug_assert_eq!(physical_len, 1);
        return (values[start], 0);
    }

    let high_bit = factors.len() - 1;
    let half = 1_usize << high_bit;
    let left_len = physical_len.min(half);
    let right_len = physical_len.saturating_sub(half);
    let (left, left_operations) = tensor_project_prefix_strided_allocation_free(
        values,
        start,
        stride,
        left_len,
        &factors[..high_bit],
    );
    let (right, right_operations) = tensor_project_prefix_strided_allocation_free(
        values,
        start + half * stride,
        stride,
        right_len,
        &factors[..high_bit],
    );
    let (left_factor, right_factor) = factors[high_bit];
    if right_len == 0 {
        (left * left_factor, left_operations + 1)
    } else {
        (
            left * left_factor + right * right_factor,
            left_operations + right_operations + 3,
        )
    }
}

fn tensor_project_strided_allocation_free<F: Field>(
    values: &[F],
    start: usize,
    stride: usize,
    physical_len: usize,
    factors: &[(F, F)],
) -> (F, u64) {
    if physical_len == 0
        || factors
            .iter()
            .any(|(left, right)| left.is_zero() && right.is_zero())
    {
        return (F::zero(), 0);
    }

    let mut support_log = factors.len();
    let mut support_start = 0_usize;
    while support_log != 0 {
        let bit = support_log - 1;
        let (left, right) = factors[bit];
        match (left.is_zero(), right.is_zero()) {
            (true, false) => {
                support_start |= 1_usize << bit;
                support_log -= 1;
            }
            (false, true) => support_log -= 1,
            _ => break,
        }
    }
    if support_start >= physical_len {
        return (F::zero(), 0);
    }
    let support_len = 1_usize << support_log;
    let support_physical_len = support_len.min(physical_len - support_start);
    let (projected, mut operations) = tensor_project_prefix_strided_allocation_free(
        values,
        start + support_start * stride,
        stride,
        support_physical_len,
        &factors[..support_log],
    );
    if support_log == factors.len() {
        return (projected, operations);
    }
    let mut fixed_product = F::one();
    for (left, right) in &factors[support_log..] {
        fixed_product *= if left.is_zero() { *right } else { *left };
        operations += 1;
    }
    operations += 1;
    (projected * fixed_product, operations)
}

#[derive(Clone, Copy, Debug)]
struct PackedDestination {
    bucket_index: usize,
    lane_offset: usize,
}

#[derive(Clone, Debug)]
struct PackedReducedBucket<F> {
    cover_size: usize,
    values: Vec<F>,
    basis: TbvBucket<F>,
    /// Where the contributing witness entries start, so an accelerator can
    /// build this vector straight from its own copy of the witness.
    logical_offset: usize,
    /// Accelerator slot holding this bucket's values, if any.
    ///
    /// Singleton merges reorder and shorten the bucket list, so the link has to
    /// travel with the bucket rather than sit in a side table of indices.
    accelerator_slot: Option<usize>,
    /// Entries the reduced vector holds when it is built.
    ///
    /// A bucket handed to an accelerator leaves `values` empty, so its length
    /// has to be recorded separately for the build request.
    entries: usize,
}

/// Builds the reduced buckets, leaving any vector at least `unallocated_from`
/// entries long empty for an accelerator to fill.
///
/// Zeroing the largest vector costs about as much as folding it, so the buckets
/// an accelerator will own are never allocated here in the first place.
fn build_packed_reduced_buckets<F: PrimeField>(
    tbv: &TensorBasisVector<F>,
    geometries: &[BvaI8Geometry],
    packed_challenge: F,
    stride: usize,
    unallocated_from: usize,
) -> (Vec<PackedReducedBucket<F>>, Vec<PackedDestination>) {
    let layout = &tbv.layout;
    let stride_log = stride.ilog2() as usize;
    let offsets = layout.bucket_offsets();
    let mut challenge_powers = Vec::with_capacity(stride_log);
    let mut power = packed_challenge;
    for _ in 0..stride_log {
        challenge_powers.push(power);
        power.square_in_place();
    }
    let mut bucket_to_vector = vec![usize::MAX; layout.bucket_sizes.len()];
    for (vector_index, &bucket_index) in layout.vector_to_bucket.iter().enumerate() {
        bucket_to_vector[bucket_index] = vector_index;
    }

    let mut reduced = Vec::<PackedReducedBucket<F>>::new();
    let mut destinations = vec![
        PackedDestination {
            bucket_index: usize::MAX,
            lane_offset: 0,
        };
        layout.vector_lengths.len()
    ];
    let mut last_small_row = None::<(usize, usize)>;
    for bucket_index in 0..layout.bucket_sizes.len() {
        let bucket_size = layout.bucket_sizes[bucket_index];
        let logical_offset = offsets[bucket_index];
        let vector_index = bucket_to_vector[bucket_index];
        debug_assert_ne!(vector_index, usize::MAX);
        if bucket_size >= stride {
            debug_assert_eq!(logical_offset % stride, 0);
            let mut basis = tbv.buckets[bucket_index].clone();
            for &challenge in &challenge_powers {
                basis = basis.fold_interior_owned(challenge);
            }
            let reduced_index = reduced.len();
            let geometry = geometries[vector_index];
            let entries = geometry
                .logical_index(geometry.physical_len() - 1)
                .expect("validated geometry maps every physical entry")
                / stride
                + 1;
            reduced.push(PackedReducedBucket {
                cover_size: bucket_size / stride,
                values: if entries >= unallocated_from {
                    Vec::new()
                } else {
                    vec![F::zero(); entries]
                },
                basis,
                logical_offset,
                accelerator_slot: None,
                entries,
            });
            destinations[vector_index] = PackedDestination {
                bucket_index: reduced_index,
                lane_offset: 0,
            };
            continue;
        }

        let packed_row = logical_offset / stride;
        let reduced_index = match last_small_row {
            Some((previous_row, reduced_index)) if previous_row == packed_row => reduced_index,
            _ => {
                let reduced_index = reduced.len();
                reduced.push(PackedReducedBucket {
                    cover_size: 1,
                    values: vec![F::zero()],
                    basis: TbvBucket { terms: Vec::new() },
                    logical_offset,
                    accelerator_slot: None,
                    entries: 1,
                });
                last_small_row = Some((packed_row, reduced_index));
                reduced_index
            }
        };
        let lane_offset = logical_offset % stride;
        let lane_scale = packed_challenge.pow([lane_offset as u64]);
        for term in &tbv.buckets[bucket_index].terms {
            let mut eta = term.eta * lane_scale;
            for (&(left, right), &challenge) in term.factors.iter().zip(&challenge_powers) {
                eta *= left + challenge * right;
            }
            reduced[reduced_index].basis.terms.push(TbvTerm {
                eta,
                factors: Vec::new(),
            });
        }
        destinations[vector_index] = PackedDestination {
            bucket_index: reduced_index,
            lane_offset,
        };
    }
    (reduced, destinations)
}

/// Move size-ordered items into round-robin task lanes, process each lane
/// serially, then restore canonical order without cloning item payloads.
fn map_owned_strided<T, U>(
    items: Vec<T>,
    map: impl Fn(usize, T) -> (U, u64) + Sync,
) -> (Vec<U>, u64)
where
    T: Send,
    U: Send,
{
    let item_count = items.len();
    if item_count == 0 {
        return (Vec::new(), 0);
    }
    let task_count = eo_strided_task_count(item_count);
    let mut lanes = (0..task_count)
        .map(|_| Vec::<(usize, T)>::new())
        .collect::<Vec<_>>();
    for (index, item) in items.into_iter().enumerate() {
        lanes[index % task_count].push((index, item));
    }
    let completed = lanes
        .into_par_iter()
        .map(|lane| {
            let mut operations = 0_u64;
            let mapped = lane
                .into_iter()
                .map(|(index, item)| {
                    let (item, item_operations) = map(index, item);
                    operations += item_operations;
                    (index, item)
                })
                .collect::<Vec<_>>();
            (mapped, operations)
        })
        .collect::<Vec<_>>();

    let mut restored = (0..item_count).map(|_| None).collect::<Vec<Option<U>>>();
    let mut operations = 0_u64;
    for (lane, lane_operations) in completed {
        operations += lane_operations;
        for (index, item) in lane {
            restored[index] = Some(item);
        }
    }
    (
        restored
            .into_iter()
            .map(|item| item.expect("every strided item is restored"))
            .collect(),
        operations,
    )
}

fn packed_reduced_inner_product<F: PrimeField>(buckets: &[PackedReducedBucket<F>]) -> (F, u64) {
    if buckets.is_empty() {
        return (F::zero(), 0);
    }
    let task_count = eo_strided_task_count(buckets.len());
    (0..task_count)
        .into_par_iter()
        .map(|task| {
            let mut sum = F::zero();
            let mut operations = 0_u64;
            for bucket_index in (task..buckets.len()).step_by(task_count) {
                let bucket = &buckets[bucket_index];
                let (contribution, contribution_operations) = bucket.basis.terms.iter().fold(
                    (F::zero(), 0_u64),
                    |(sum, operations), term| {
                        let (projected, projection_operations) =
                            tensor_project_strided_allocation_free(
                                &bucket.values,
                                0,
                                1,
                                bucket.values.len(),
                                &term.factors,
                            );
                        (
                            sum + term.eta * projected,
                            operations + projection_operations + 2,
                        )
                    },
                );
                sum += contribution;
                operations += contribution_operations + 1;
            }
            (sum, operations)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .fold((F::zero(), 0_u64), |left, right| {
            (left.0 + right.0, left.1 + right.1)
        })
}

fn packed_eo_cross_inner_products_allocation_free<F: PrimeField>(
    values: &[F],
    basis: &TbvBucket<F>,
) -> (F, F, u64, u64) {
    let mut iota = F::zero();
    let mut rho = F::zero();
    let mut fold_operations = 0_u64;
    let mut ip_operations = 0_u64;
    let even_len = values.len().div_ceil(2);
    let odd_len = values.len() / 2;
    for term in &basis.terms {
        let ((left_factor, right_factor), tail) =
            term.factors.split_first().expect("non-terminal EO round");
        let (even, even_operations) =
            tensor_project_strided_allocation_free(values, 0, 2, even_len, tail);
        let (odd, odd_operations) =
            tensor_project_strided_allocation_free(values, 1, 2, odd_len, tail);
        iota += even * term.eta * right_factor;
        rho += odd * term.eta * left_factor;
        fold_operations += even_operations + odd_operations;
        ip_operations += 5;
    }
    (iota, rho, fold_operations, ip_operations)
}

fn packed_eo_bucketed_cross_inner_products<F: PrimeField>(
    buckets: &[PackedReducedBucket<F>],
    counters: &mut PaddingWorkCounters,
) -> (F, F) {
    let singleton_start = buckets
        .iter()
        .position(|bucket| bucket.cover_size == 1)
        .unwrap_or(buckets.len());
    let singleton_pairs = (buckets.len() - singleton_start) / 2;
    let job_count = singleton_start + singleton_pairs;
    if job_count == 0 {
        return (F::zero(), F::zero());
    }
    let task_count = eo_strided_task_count(job_count);
    let contributions = (0..task_count)
        .into_par_iter()
        .map(|task| {
            let mut iota = F::zero();
            let mut rho = F::zero();
            let mut fold_operations = 0_u64;
            let mut ip_operations = 0_u64;
            for job in (task..job_count).step_by(task_count) {
                if job < singleton_start {
                    let bucket = &buckets[job];
                    let (bucket_iota, bucket_rho, bucket_fold_ops, bucket_ip_ops) =
                        packed_eo_cross_inner_products_allocation_free(
                            &bucket.values,
                            &bucket.basis,
                        );
                    iota += bucket_iota;
                    rho += bucket_rho;
                    fold_operations += bucket_fold_ops;
                    ip_operations += bucket_ip_ops;
                    continue;
                }
                let pair_index = job - singleton_start;
                let left = &buckets[singleton_start + 2 * pair_index];
                let right = &buckets[singleton_start + 2 * pair_index + 1];
                iota += left.values[0] * right.basis.reduced_scalar();
                rho += right.values[0] * left.basis.reduced_scalar();
                ip_operations += 4;
            }
            (iota, rho, fold_operations, ip_operations)
        })
        .collect::<Vec<_>>();
    let mut iota = F::zero();
    let mut rho = F::zero();
    for (task_iota, task_rho, fold_operations, ip_operations) in contributions {
        iota += task_iota;
        rho += task_rho;
        counters.real_fold_field_ops += fold_operations;
        counters.real_ip_field_ops += ip_operations;
    }
    (iota, rho)
}

pub(super) fn packed_eo_fold_prefix_in_place<F: Field>(values: &mut Vec<F>, challenge: F) -> u64 {
    let old_len = values.len();
    if old_len <= 1 {
        return 0;
    }
    let next_len = old_len.div_ceil(2);
    for output in 0..next_len {
        let input = 2 * output;
        let left = values[input];
        values[output] = if input + 1 < old_len {
            left + challenge * values[input + 1]
        } else {
            left
        };
    }
    values.truncate(next_len);
    2 * (old_len / 2) as u64
}

fn packed_eo_fold_buckets_in_place<F: PrimeField>(
    mut buckets: Vec<PackedReducedBucket<F>>,
    challenge: F,
    challenge_inv: F,
    counters: &mut PaddingWorkCounters,
) -> Vec<PackedReducedBucket<F>> {
    let singleton_start = buckets
        .iter()
        .position(|bucket| bucket.cover_size == 1)
        .unwrap_or(buckets.len());
    let singletons = buckets.split_off(singleton_start);
    let (mut buckets, bucket_operations) = map_owned_strided(buckets, |_, mut bucket| {
        let operations = packed_eo_fold_prefix_in_place(&mut bucket.values, challenge_inv);
        bucket.cover_size /= 2;
        let basis = std::mem::replace(&mut bucket.basis, TbvBucket { terms: Vec::new() });
        bucket.basis = basis.fold_interior_owned(challenge);
        (bucket, operations)
    });
    counters.real_fold_field_ops += bucket_operations;

    let mut singleton_pairs = Vec::with_capacity(singletons.len().div_ceil(2));
    let mut singleton_iter = singletons.into_iter();
    while let Some(left) = singleton_iter.next() {
        singleton_pairs.push((left, singleton_iter.next()));
    }
    let (folded_singletons, singleton_operations) =
        map_owned_strided(singleton_pairs, |_, (mut left, right)| {
            let operations = if let Some(right) = right {
                left.values[0] += challenge_inv * right.values[0];
                let folded_basis =
                    left.basis.reduced_scalar() + challenge * right.basis.reduced_scalar();
                left.basis = TbvBucket::from_factor_terms(vec![(folded_basis, Vec::new())]);
                4
            } else {
                0
            };
            (left, operations)
        });
    counters.real_fold_field_ops += singleton_operations;
    buckets.extend(folded_singletons);
    buckets
}

struct FlatCompressionTask<'a, F> {
    witness: &'a mut [F],
    basis: &'a mut [F],
    compact_basis: TbvBucket<F>,
    source_indices: Vec<usize>,
}

fn accumulate_compact_tensor_term<F: Field>(output: &mut [F], scale: F, factors: &[(F, F)]) -> u64 {
    debug_assert_eq!(output.len(), 1_usize << factors.len());
    let Some(((left, right), prefix)) = factors.split_last() else {
        output[0] += scale;
        return 1;
    };
    let half = output.len() / 2;
    let (left_output, right_output) = output.split_at_mut(half);
    2 + accumulate_compact_tensor_term(left_output, scale * left, prefix)
        + accumulate_compact_tensor_term(right_output, scale * right, prefix)
}

/// Expand one tensor term from a scalar to its complete bucket slice.
///
/// Each round doubles the initialized prefix in place. The bucket owns a
/// disjoint output slice, so different buckets still expand concurrently in
/// the outer strided Rayon schedule.
fn expand_compact_tensor_term_in_place<F: Field>(
    output: &mut [F],
    scale: F,
    factors: &[(F, F)],
) -> u64 {
    debug_assert_eq!(output.len(), 1_usize << factors.len());
    output[0] = scale;
    let mut initialized = 1_usize;
    let mut operations = 0_u64;
    for &(left, right) in factors {
        for index in 0..initialized {
            let value = output[index];
            output[index] = value * left;
            output[index + initialized] = value * right;
        }
        operations += 2 * initialized as u64;
        initialized *= 2;
    }
    debug_assert_eq!(initialized, output.len());
    operations
}

fn compress_single_indexed_integer_source<F: PrimeField, Entry: BvaInteger>(
    output: &mut [F],
    values: &[Entry],
    geometry: BvaI8Geometry,
    lane_offset: usize,
    inverse_power_limbs: &[F::BigInt],
    stride: usize,
    reduction_radix: F,
) -> u64 {
    let limb_count = inverse_power_limbs[0].as_ref().len();
    let mut accumulated = vec![0_i128; limb_count];
    let mut normalized = Vec::with_capacity(limb_count + 1);
    let mut bytes = Vec::with_capacity((limb_count + 1) * 8);
    let mut operations = 0_u64;

    if lane_offset == 0
        && geometry.logical_rows == geometry.physical_rows
        && geometry.logical_cols == geometry.physical_cols
    {
        for (output_index, row) in values.chunks(stride).enumerate() {
            accumulated.fill(0);
            for (lane, &value) in row.iter().enumerate() {
                if value.is_zero() {
                    continue;
                }
                accumulate_signed_short_integer_limbs(
                    &mut accumulated,
                    inverse_power_limbs[lane].as_ref(),
                    value.to_i32(),
                );
            }
            output[output_index] = signed_accumulated_limbs_to_field::<F>(
                &accumulated,
                &mut normalized,
                &mut bytes,
                reduction_radix,
            );
            operations += 1;
        }
        return operations;
    }

    let mut current_output = None;
    for (physical_index, &value) in values.iter().enumerate() {
        let local_index = geometry
            .logical_index(physical_index)
            .expect("validated geometry maps every physical entry");
        let packed_index = lane_offset + local_index;
        let output_index = packed_index / stride;
        if current_output != Some(output_index) {
            if let Some(previous_output) = current_output {
                output[previous_output] = signed_accumulated_limbs_to_field::<F>(
                    &accumulated,
                    &mut normalized,
                    &mut bytes,
                    reduction_radix,
                );
                operations += 1;
            }
            accumulated.fill(0);
            current_output = Some(output_index);
        }
        if value.is_zero() {
            continue;
        }
        accumulate_signed_short_integer_limbs(
            &mut accumulated,
            inverse_power_limbs[packed_index % stride].as_ref(),
            value.to_i32(),
        );
    }
    if let Some(output_index) = current_output {
        output[output_index] = signed_accumulated_limbs_to_field::<F>(
            &accumulated,
            &mut normalized,
            &mut bytes,
            reduction_radix,
        );
        operations += 1;
    }
    operations
}

/// Compress the integer witness and compact TBV into two global flat vectors.
///
/// The transient bucket metadata only partitions disjoint output slices. It is
/// dropped before the full-width EO rounds, which operate exclusively on the
/// two contiguous vectors.
fn compress_indexed_integer_and_tbv_flat<F: PrimeField, Entry: BvaInteger>(
    layout: &BvaLayout,
    tbv: &TensorBasisVector<F>,
    geometries: &[BvaI8Geometry],
    vectors: &[&[Entry]],
    packed_challenge: F,
    inverse_powers: &[F],
    stride: usize,
) -> (Vec<F>, Vec<F>, u64) {
    let (reduced_buckets, destinations) =
        build_packed_reduced_buckets(tbv, geometries, packed_challenge, stride, 0);
    let mut destination_sources = vec![Vec::<usize>::new(); reduced_buckets.len()];
    for vector_index in 0..vectors.len() {
        destination_sources[destinations[vector_index].bucket_index].push(vector_index);
    }

    let flat_len = layout.active_len().div_ceil(stride);
    let mut witness = vec![F::zero(); flat_len];
    let mut basis = vec![F::zero(); flat_len];
    let mut witness_tail = witness.as_mut_slice();
    let mut basis_tail = basis.as_mut_slice();
    let mut output_cursor = 0_usize;
    let mut tasks = Vec::with_capacity(reduced_buckets.len());
    for (bucket_index, bucket) in reduced_buckets.into_iter().enumerate() {
        let output_start = bucket.logical_offset / stride;
        debug_assert!(output_start >= output_cursor);
        let gap = output_start - output_cursor;
        let (_, witness_after_gap) = witness_tail.split_at_mut(gap);
        let (_, basis_after_gap) = basis_tail.split_at_mut(gap);
        let (witness_output, witness_next) = witness_after_gap.split_at_mut(bucket.cover_size);
        let (basis_output, basis_next) = basis_after_gap.split_at_mut(bucket.cover_size);
        witness_tail = witness_next;
        basis_tail = basis_next;
        output_cursor = output_start + bucket.cover_size;
        tasks.push(FlatCompressionTask {
            witness: witness_output,
            basis: basis_output,
            compact_basis: bucket.basis,
            source_indices: std::mem::take(&mut destination_sources[bucket_index]),
        });
    }

    let inverse_power_limbs = inverse_powers
        .iter()
        .map(|value| value.into_bigint())
        .collect::<Vec<_>>();
    let limb_count = inverse_power_limbs[0].as_ref().len();
    let reduction_radix = short_integer_reduction_radix::<F>();

    let (_, operations) = map_owned_strided(tasks, |_, task| {
        let FlatCompressionTask {
            witness,
            basis,
            compact_basis,
            source_indices,
        } = task;
        let mut operations = 0_u64;
        if source_indices.len() == 1 {
            let vector_index = source_indices[0];
            let destination = destinations[vector_index];
            operations += compress_single_indexed_integer_source(
                witness,
                vectors[vector_index],
                geometries[vector_index],
                destination.lane_offset,
                &inverse_power_limbs,
                stride,
                reduction_radix,
            );
        } else {
            let mut accumulated = vec![0_i128; witness.len() * limb_count];
            for vector_index in source_indices {
                let destination = destinations[vector_index];
                let geometry = geometries[vector_index];
                for (physical_index, &value) in vectors[vector_index].iter().enumerate() {
                    if value.is_zero() {
                        continue;
                    }
                    let local_index = geometry
                        .logical_index(physical_index)
                        .expect("validated geometry maps every physical entry");
                    let packed_index = destination.lane_offset + local_index;
                    let output_index = packed_index / stride;
                    let start = output_index * limb_count;
                    accumulate_signed_short_integer_limbs(
                        &mut accumulated[start..start + limb_count],
                        inverse_power_limbs[packed_index % stride].as_ref(),
                        value.to_i32(),
                    );
                }
            }
            let mut normalized = Vec::with_capacity(limb_count + 1);
            let mut bytes = Vec::with_capacity((limb_count + 1) * 8);
            for (output_index, output) in witness.iter_mut().enumerate() {
                let start = output_index * limb_count;
                let end = start + limb_count;
                *output = signed_accumulated_limbs_to_field::<F>(
                    &accumulated[start..end],
                    &mut normalized,
                    &mut bytes,
                    reduction_radix,
                );
                operations += 1;
            }
        }
        let mut tensor_terms = compact_basis.terms.into_iter();
        if let Some(term) = tensor_terms.next() {
            operations += expand_compact_tensor_term_in_place(basis, term.eta, &term.factors);
        }
        for term in tensor_terms {
            operations += accumulate_compact_tensor_term(basis, term.eta, &term.factors);
        }
        ((), operations)
    });
    (witness, basis, operations)
}

pub(super) fn flat_inner_product<F: PrimeField>(left: &[F], right: &[F]) -> (F, u64) {
    debug_assert_eq!(left.len(), right.len());
    let value = left
        .par_iter()
        .zip(right.par_iter())
        .map(|(&left, &right)| left * right)
        .reduce(F::zero, |left, right| left + right);
    (value, 2 * left.len() as u64)
}

pub(super) fn flat_eo_cross_inner_products<F: PrimeField>(
    witness: &[F],
    basis: &[F],
) -> (F, F, u64) {
    debug_assert_eq!(witness.len(), basis.len());
    let (iota, rho) = witness
        .par_chunks_exact(2)
        .zip(basis.par_chunks_exact(2))
        .map(|(witness, basis)| (witness[0] * basis[1], witness[1] * basis[0]))
        .reduce(
            || (F::zero(), F::zero()),
            |left, right| (left.0 + right.0, left.1 + right.1),
        );
    (iota, rho, 4 * (witness.len() / 2) as u64)
}

/// Fold two flat vectors in place without an auxiliary field buffer.
///
/// Output index `i` depends on input indices `2i` and `2i+1`. Processing
/// breadth-first index bands keeps each parallel band disjoint from all of its
/// unread inputs, then truncates the completed prefix.
pub(super) fn flat_eo_fold_pair_in_place<F: PrimeField>(
    witness: &mut Vec<F>,
    basis: &mut Vec<F>,
    challenge: F,
    challenge_inv: F,
) -> u64 {
    debug_assert_eq!(witness.len(), basis.len());
    let old_len = witness.len();
    if old_len <= 1 {
        return 0;
    }
    let pair_count = old_len / 2;
    let next_len = old_len.div_ceil(2);
    witness[0] = witness[0] + challenge_inv * witness[1];
    basis[0] = basis[0] + challenge * basis[1];

    let mut start = 1_usize;
    while start < pair_count {
        let end = (2 * start).min(pair_count);
        let (witness_prefix, witness_inputs) = witness.split_at_mut(2 * start);
        let (basis_prefix, basis_inputs) = basis.split_at_mut(2 * start);
        witness_prefix[start..end]
            .par_iter_mut()
            .zip(basis_prefix[start..end].par_iter_mut())
            .enumerate()
            .for_each(|(offset, (witness_output, basis_output))| {
                let input = 2 * offset;
                *witness_output = witness_inputs[input] + challenge_inv * witness_inputs[input + 1];
                *basis_output = basis_inputs[input] + challenge * basis_inputs[input + 1];
            });
        start = end;
    }
    if old_len % 2 == 1 {
        witness[pair_count] = witness[old_len - 1];
        basis[pair_count] = basis[old_len - 1];
    }
    witness.truncate(next_len);
    basis.truncate(next_len);
    4 * pair_count as u64
}

impl<F: PrimeField + Absorb> PackedEoLiteBulletProof<F> {
    pub fn to_bytes(&self) -> Result<Vec<u8>, SerializationError> {
        let mut bytes = Vec::new();
        self.serialize_compressed(&mut bytes)?;
        Ok(bytes)
    }

    pub fn from_bytes_exact(bytes: &[u8]) -> Result<Self, EoProofDecodeError> {
        let mut reader = Cursor::new(bytes);
        let packing_stride = usize::deserialize_compressed(&mut reader)?;
        if packing_stride < 2 || !packing_stride.is_power_of_two() {
            return Err(EoProofDecodeError::InvalidLength);
        }
        let field_element_size = F::zero().compressed_size();
        let binary_round_size = field_element_size
            .checked_mul(2)
            .ok_or(EoProofDecodeError::InvalidLength)?;
        let packed_len = packing_stride - 1;
        let packed_positive =
            deserialize_bounded_eo_vec(&mut reader, packed_len, packed_len, field_element_size)?;
        let packed_negative =
            deserialize_bounded_eo_vec(&mut reader, packed_len, packed_len, field_element_size)?;
        let binary_rounds =
            deserialize_bounded_eo_vec(&mut reader, 0, usize::BITS as usize, binary_round_size)?;
        let a_reduced = F::deserialize_compressed(&mut reader)?;
        let b_reduced = F::deserialize_compressed(&mut reader)?;
        if reader.position() != bytes.len() as u64 {
            return Err(EoProofDecodeError::TrailingBytes);
        }
        Ok(Self {
            packing_stride,
            packed_positive,
            packed_negative,
            binary_rounds,
            a_reduced,
            b_reduced,
        })
    }

    pub fn field_element_count(&self) -> usize {
        self.packed_positive.len() + self.packed_negative.len() + 2 * self.binary_rounds.len() + 2
    }

    /// Proves Packed EO over the native [`ShortInt`] type selected by `Entry`.
    pub fn prove_streaming<Entry, S>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>>
    where
        Entry: BvaInteger,
        S: BvaSource<Entry>,
    {
        let logical_len = <S as BvaSource<Entry>>::layout(source).logical_len();
        let stride = packing_stride_for_bit_width::<F>(logical_len, bit_width)?;
        Self::prove_integer_streaming_inner::<Entry, S>(
            source, tbv, claimed, bit_width, stride, true, None, None, None, None,
        )
    }

    /// Proves transcript-bound Packed EO over the native [`ShortInt`] type
    /// selected by `Entry`.
    pub fn prove_streaming_bound<Entry, S>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        binding: F,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>>
    where
        Entry: BvaInteger,
        S: BvaSource<Entry>,
    {
        let logical_len = <S as BvaSource<Entry>>::layout(source).logical_len();
        let stride = packing_stride_for_bit_width::<F>(logical_len, bit_width)?;
        Self::prove_integer_streaming_inner::<Entry, S>(
            source,
            tbv,
            claimed,
            bit_width,
            stride,
            true,
            Some(binding),
            None,
            None,
            None,
        )
    }

    /// Proves Packed EO with an explicit packing stride for tests and
    /// controlled performance measurements.
    pub fn prove_streaming_with_stride<Entry, S>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        stride: usize,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>>
    where
        Entry: BvaInteger,
        S: BvaSource<Entry>,
    {
        Self::prove_integer_streaming_inner::<Entry, S>(
            source, tbv, claimed, bit_width, stride, true, None, None, None, None,
        )
    }

    pub fn prove_i8_streaming<S: BvaI8Source>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>> {
        Self::prove_streaming::<i8, S>(source, tbv, claimed, bit_width)
    }

    pub fn prove_i8_streaming_bound<S: BvaI8Source>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        binding: F,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>> {
        Self::prove_streaming_bound::<i8, S>(source, tbv, claimed, bit_width, binding)
    }

    pub fn prove_i16_streaming<S: BvaI16Source>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>> {
        Self::prove_streaming::<i16, S>(source, tbv, claimed, bit_width)
    }

    pub fn prove_i16_streaming_bound<S: BvaI16Source>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        binding: F,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>> {
        Self::prove_streaming_bound::<i16, S>(source, tbv, claimed, bit_width, binding)
    }

    /// Same as [`Self::prove_i8_streaming_bound`], but takes the cross-term lane
    /// projections from the caller.
    ///
    /// The projections must match [`TensorBasisVector::packed_lane_requests`]
    /// for the same stride. Any bucket left as `None` falls back to the CPU
    /// pass, so a caller may accelerate only the buckets it can.
    pub fn prove_i8_streaming_bound_with_lane_projections<S: BvaI8Source>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        binding: F,
        lane_projections: &PackedLaneProjections<F>,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>> {
        let stride =
            packing_stride_for_bit_width::<F>(BvaI8Source::layout(source).logical_len, bit_width)?;
        Self::prove_integer_streaming_inner::<i8, S>(
            source,
            tbv,
            claimed,
            bit_width,
            stride,
            true,
            Some(binding),
            Some(lane_projections),
            None,
            None,
        )
    }

    /// Same as [`Self::prove_i8_streaming_bound_with_lane_projections`], but
    /// also lets an accelerator own the reduced vectors.
    ///
    /// Together these cover both witness-sized passes of the packed EO
    /// reduction: the caller supplies the cross-term lane projections, and the
    /// accelerator builds and folds the reduced vectors without ever returning
    /// a witness-sized buffer.
    pub fn prove_i8_streaming_bound_accelerated<S: BvaI8Source>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        binding: F,
        lane_projections: &PackedLaneProjections<F>,
        accelerator: &mut dyn PackedEoReducedVectors<F, Error = String>,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>> {
        let stride =
            packing_stride_for_bit_width::<F>(BvaI8Source::layout(source).logical_len, bit_width)?;
        Self::prove_integer_streaming_inner::<i8, S>(
            source,
            tbv,
            claimed,
            bit_width,
            stride,
            true,
            Some(binding),
            Some(lane_projections),
            Some(accelerator),
            None,
        )
    }

    pub fn prove_i8_streaming_with_stride<S: BvaI8Source>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        stride: usize,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>> {
        Self::prove_streaming_with_stride::<i8, S>(source, tbv, claimed, bit_width, stride)
    }

    /// Retained only for controlled A/B measurements against the previous
    /// per-bucket full-width rounds.
    #[doc(hidden)]
    pub fn prove_i8_streaming_with_stride_bucketed_reference<S: BvaI8Source>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        stride: usize,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>> {
        Self::prove_integer_streaming_inner::<i8, S>(
            source, tbv, claimed, bit_width, stride, false, None, None, None, None,
        )
    }

    /// Run Packed EO with challenges derived from hiding scalar commitments.
    ///
    /// The caller owns the commitment transcript and later turns the retained
    /// scalar witnesses into a zero-knowledge scalar-identity proof.
    pub fn prove_i8_streaming_with_commitment_transcript<S: BvaI8Source>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        transcript: &mut dyn PackedEoChallengeTranscript<F>,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>> {
        Self::prove_shortint_streaming_with_commitment_transcript::<i8, S>(
            source, tbv, claimed, bit_width, transcript,
        )
    }

    /// Run Packed EO with a commitment transcript over the selected native
    /// short-integer storage type.
    pub fn prove_shortint_streaming_with_commitment_transcript<Entry, S>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        transcript: &mut dyn PackedEoChallengeTranscript<F>,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>>
    where
        Entry: BvaInteger,
        S: BvaSource<Entry>,
    {
        let stride = packing_stride_for_bit_width::<F>(source.layout().logical_len, bit_width)?;
        Self::prove_integer_streaming_inner::<Entry, S>(
            source,
            tbv,
            claimed,
            bit_width,
            stride,
            true,
            None,
            None,
            None,
            Some(transcript),
        )
    }

    fn prove_integer_streaming_inner<Entry, S>(
        source: &mut S,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        bit_width: usize,
        stride: usize,
        use_flat_cpu: bool,
        binding: Option<F>,
        lane_projections: Option<&PackedLaneProjections<F>>,
        mut accelerator: Option<&mut dyn PackedEoReducedVectors<F, Error = String>>,
        mut commitment_transcript: Option<&mut dyn PackedEoChallengeTranscript<F>>,
    ) -> Result<(Self, PaddingWorkCounters, StreamingEoProfile), StreamingEoError<S::Error>>
    where
        Entry: BvaInteger,
        S: BvaSource<Entry>,
    {
        if bit_width == 0 || bit_width > Entry::BITS {
            return Err(BvaError::InvalidBitWidth(bit_width).into());
        }
        let layout = source.layout().clone();
        if tbv.layout != layout {
            return Err(BvaError::LayoutMismatch.into());
        }
        validate_packing_stride(layout.logical_len, stride)?;
        let geometries = source_geometries::<Entry, S>(source)?;
        let offsets = layout.bucket_offsets();
        let mut bucket_to_vector = vec![usize::MAX; layout.bucket_sizes.len()];
        for (vector_index, &bucket_index) in layout.vector_to_bucket.iter().enumerate() {
            if bucket_index >= bucket_to_vector.len()
                || bucket_to_vector[bucket_index] != usize::MAX
            {
                return Err(BvaError::VectorIndex.into());
            }
            bucket_to_vector[bucket_index] = vector_index;
        }
        if bucket_to_vector.contains(&usize::MAX) {
            return Err(BvaError::MissingVector.into());
        }
        let mut packed_positive = vec![F::zero(); stride - 1];
        let mut packed_negative = vec![F::zero(); stride - 1];
        let mut trace = F::zero();
        let mut visited = vec![false; layout.vector_lengths.len()];
        let materialized_padding_entries = source.materialized_padding_entries();
        let mut counters = PaddingWorkCounters {
            materialized_padding_entries: materialized_padding_entries as u64,
            ..Default::default()
        };
        let mut profile = StreamingEoProfile {
            source_passes: 1,
            materialized_padding_entries,
            ..Default::default()
        };
        let mut bva_error = None;
        let cross_terms_started = Instant::now();
        if let Some(vectors) = source.indexed_vectors() {
            if vectors.len() != layout.vector_lengths.len() {
                return Err(BvaError::MissingVector.into());
            }
            for (vector_index, values) in vectors.iter().enumerate() {
                if values.len() != geometries[vector_index].physical_len() {
                    return Err(BvaError::VectorLength.into());
                }
            }
            let task_count = eo_strided_task_count(layout.bucket_sizes.len());
            if bit_width < Entry::BITS {
                let bound = 1_u64 << bit_width;
                let invalid = (0..task_count)
                    .into_par_iter()
                    .map(|task| {
                        for bucket_index in (task..layout.bucket_sizes.len()).step_by(task_count) {
                            let vector_index = bucket_to_vector[bucket_index];
                            if let Some((entry_index, &value)) = vectors[vector_index]
                                .iter()
                                .enumerate()
                                .find(|(_, value)| value.unsigned_abs_u64() >= bound)
                            {
                                return Some((bucket_index, entry_index, value));
                            }
                        }
                        None
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .flatten()
                    .min_by_key(|(bucket_index, entry_index, _)| (*bucket_index, *entry_index));
                if let Some((_, _, value)) = invalid {
                    return Err(BvaError::ValueOutOfRange {
                        value: value.to_i32(),
                        bit_width,
                    }
                    .into());
                }
            }
            let contributions = (0..task_count)
                .into_par_iter()
                .map(|task| {
                    let mut positive = vec![F::zero(); stride - 1];
                    let mut negative = vec![F::zero(); stride - 1];
                    let mut trace = F::zero();
                    let mut operations = 0_u64;
                    for bucket_index in (task..layout.bucket_sizes.len()).step_by(task_count) {
                        let vector_index = bucket_to_vector[bucket_index];
                        let supplied = lane_projections
                            .and_then(|lanes| lanes.get(bucket_index))
                            .and_then(|lanes| lanes.as_deref());
                        let (local_positive, local_negative, local_trace, local_operations) =
                            packed_integer_cross_terms(
                                vectors[vector_index],
                                geometries[vector_index],
                                bucket_index,
                                offsets[bucket_index],
                                &offsets,
                                tbv,
                                stride,
                                supplied,
                            );
                        for (total, contribution) in positive.iter_mut().zip(local_positive) {
                            *total += contribution;
                        }
                        for (total, contribution) in negative.iter_mut().zip(local_negative) {
                            *total += contribution;
                        }
                        trace += local_trace;
                        operations += local_operations;
                    }
                    (positive, negative, trace, operations)
                })
                .collect::<Vec<_>>();
            for (positive, negative, local_trace, operations) in contributions {
                for (total, contribution) in packed_positive.iter_mut().zip(positive) {
                    *total += contribution;
                }
                for (total, contribution) in packed_negative.iter_mut().zip(negative) {
                    *total += contribution;
                }
                trace += local_trace;
                counters.real_ip_field_ops += operations;
            }
            profile.physical_entries_per_pass = vectors.iter().map(|values| values.len()).sum();
            profile.total_visited_entries = profile.physical_entries_per_pass;
            visited.fill(true);
        } else {
            source
                .for_each_vector(&mut |vector_index, values| {
                    if bva_error.is_some() {
                        return;
                    }
                    let Some(&bucket_index) = layout.vector_to_bucket.get(vector_index) else {
                        bva_error = Some(BvaError::VectorIndex);
                        return;
                    };
                    if visited[vector_index] {
                        bva_error = Some(BvaError::DuplicateVector);
                        return;
                    }
                    visited[vector_index] = true;
                    let geometry = geometries[vector_index];
                    if values.len() != geometry.physical_len() {
                        bva_error = Some(BvaError::VectorLength);
                        return;
                    }
                    profile.physical_entries_per_pass += values.len();
                    profile.total_visited_entries += values.len();
                    if bit_width < Entry::BITS {
                        if let Some(&value) = values
                            .iter()
                            .find(|value| value.unsigned_abs_u64() >= (1_u64 << bit_width))
                        {
                            bva_error = Some(BvaError::ValueOutOfRange {
                                value: value.to_i32(),
                                bit_width,
                            });
                            return;
                        }
                    }
                    let logical_offset = offsets[bucket_index];
                    let supplied = lane_projections
                        .and_then(|lanes| lanes.get(bucket_index))
                        .and_then(|lanes| lanes.as_deref());
                    let (positive, negative, local_trace, operations) = packed_integer_cross_terms(
                        values,
                        geometry,
                        bucket_index,
                        logical_offset,
                        &offsets,
                        tbv,
                        stride,
                        supplied,
                    );
                    for (total, contribution) in packed_positive.iter_mut().zip(positive) {
                        *total += contribution;
                    }
                    for (total, contribution) in packed_negative.iter_mut().zip(negative) {
                        *total += contribution;
                    }
                    trace += local_trace;
                    counters.real_ip_field_ops += operations;
                })
                .map_err(StreamingEoError::Source)?;
        }
        profile.timings.packed_cross_terms_seconds = cross_terms_started.elapsed().as_secs_f64();
        if let Some(error) = bva_error {
            return Err(error.into());
        }
        if visited.iter().any(|was_visited| !was_visited) {
            return Err(BvaError::MissingVector.into());
        }
        if trace != claimed {
            return Err(BvaError::ClaimMismatch.into());
        }

        let mut fs = commitment_transcript.is_none().then(|| {
            packed_eo_litebullet_fiat_shamir(layout.logical_len, stride, claimed, binding)
        });
        let packed_challenge = if let Some(transcript) = commitment_transcript.as_deref_mut() {
            transcript
                .packed_challenge(&packed_positive, &packed_negative)
                .map_err(StreamingEoError::ChallengeTranscript)?
        } else {
            let fs = fs.as_mut().expect("public transcript is initialized");
            for value in &packed_positive {
                fs.push(value);
            }
            for value in &packed_negative {
                fs.push(value);
            }
            fs.gen_challenge()
        };
        let packed_challenge_inv = packed_challenge.inverse().ok_or(BvaError::ZeroChallenge)?;
        let mut inverse_powers = Vec::with_capacity(stride);
        let mut inverse_power = F::one();
        for _ in 0..stride {
            inverse_powers.push(inverse_power);
            inverse_power *= packed_challenge_inv;
        }

        // The CPU indexed path materializes both packed vectors once, then
        // runs ordinary full-width EO rounds over their contiguous storage.
        // At the doubled stride the two vectors together occupy the same
        // number of field entries as the old one-sided packed witness.
        if use_flat_cpu && accelerator.is_none() {
            if let Some(vectors) = source.indexed_vectors() {
                let fold_started = Instant::now();
                let (mut flat_witness, mut flat_basis, compression_operations) =
                    compress_indexed_integer_and_tbv_flat(
                        &layout,
                        tbv,
                        &geometries,
                        &vectors,
                        packed_challenge,
                        &inverse_powers,
                        stride,
                    );
                profile.timings.first_fold_seconds = fold_started.elapsed().as_secs_f64();
                profile.source_passes += 1;
                profile.total_visited_entries +=
                    vectors.iter().map(|values| values.len()).sum::<usize>();
                profile.maximum_live_vector_entries = flat_witness
                    .len()
                    .checked_add(flat_basis.len())
                    .ok_or(BvaError::LengthOverflow)?;
                counters.real_fold_field_ops += compression_operations;

                let reduced_check_started = Instant::now();
                let mut reduced_claim = claimed;
                let mut positive_power = packed_challenge;
                let mut negative_power = packed_challenge_inv;
                for (&positive, &negative) in packed_positive.iter().zip(&packed_negative) {
                    reduced_claim += positive * positive_power + negative * negative_power;
                    positive_power *= packed_challenge;
                    negative_power *= packed_challenge_inv;
                }
                let (reduced_actual, reduced_operations) =
                    flat_inner_product(&flat_witness, &flat_basis);
                counters.real_ip_field_ops += reduced_operations;
                if reduced_actual != reduced_claim {
                    return Err(BvaError::ClaimMismatch.into());
                }
                profile.timings.reduced_check_seconds =
                    reduced_check_started.elapsed().as_secs_f64();

                let binary_round_count = (layout.logical_len / stride).ilog2() as usize;
                let mut binary_rounds = Vec::with_capacity(binary_round_count);
                for round in 0..binary_round_count {
                    let binary_cross_terms_started = Instant::now();
                    let (iota, rho, ip_operations) =
                        flat_eo_cross_inner_products(&flat_witness, &flat_basis);
                    profile.timings.binary_cross_terms_seconds +=
                        binary_cross_terms_started.elapsed().as_secs_f64();
                    counters.real_ip_field_ops += ip_operations;

                    let binary_challenge_started = Instant::now();
                    binary_rounds.push((iota, rho));
                    let challenge = if let Some(transcript) = commitment_transcript.as_deref_mut() {
                        transcript
                            .binary_challenge(round, iota, rho)
                            .map_err(StreamingEoError::ChallengeTranscript)?
                    } else {
                        let fs = fs.as_mut().expect("public transcript is initialized");
                        fs.push(&iota);
                        fs.push(&rho);
                        fs.gen_challenge()
                    };
                    let challenge_inv = challenge.inverse().ok_or(BvaError::ZeroChallenge)?;
                    profile.timings.binary_challenge_seconds +=
                        binary_challenge_started.elapsed().as_secs_f64();

                    let binary_fold_started = Instant::now();
                    counters.real_fold_field_ops += flat_eo_fold_pair_in_place(
                        &mut flat_witness,
                        &mut flat_basis,
                        challenge,
                        challenge_inv,
                    );
                    profile.timings.binary_fold_seconds +=
                        binary_fold_started.elapsed().as_secs_f64();
                }
                if flat_witness.len() != 1 || flat_basis.len() != 1 {
                    return Err(BvaError::MissingFinalValue.into());
                }
                let a_reduced = flat_witness[0];
                let b_reduced = flat_basis[0];
                if let Some(transcript) = commitment_transcript.as_deref_mut() {
                    transcript
                        .bind_reduced(a_reduced, b_reduced)
                        .map_err(StreamingEoError::ChallengeTranscript)?;
                }
                return Ok((
                    Self {
                        packing_stride: stride,
                        packed_positive,
                        packed_negative,
                        binary_rounds,
                        a_reduced,
                        b_reduced,
                    },
                    counters,
                    profile,
                ));
            }
        }

        let unallocated_from = if accelerator.is_some() {
            ACCELERATED_MINIMUM_ENTRIES
        } else {
            usize::MAX
        };
        let (mut reduced_buckets, destinations) = build_packed_reduced_buckets(
            tbv,
            &geometries,
            packed_challenge,
            stride,
            unallocated_from,
        );
        profile.maximum_live_vector_entries =
            reduced_buckets.iter().map(|bucket| bucket.entries).sum();

        // Long reduced vectors move to the accelerator, which builds them from
        // its own witness copy and keeps them until folding has made them
        // small. Their CPU-side entry keeps the cover size and the symbolic
        // basis, but drops its values so nothing witness-sized is allocated
        // here.
        let mut accelerated_slots = 0_usize;
        if let Some(accelerator) = accelerator.as_deref_mut() {
            let specs = reduced_buckets
                .iter()
                .enumerate()
                .filter(|(_, bucket)| {
                    bucket.entries >= ACCELERATED_MINIMUM_ENTRIES && bucket.basis.terms.len() == 1
                })
                .map(|(bucket, entry)| PackedReducedSpec {
                    bucket,
                    logical_offset: entry.logical_offset,
                    len: entry.entries,
                })
                .collect::<Vec<_>>();
            if !specs.is_empty() {
                accelerator
                    .build(&specs, &inverse_powers)
                    .map_err(|error| StreamingEoError::Accelerator(error.to_string()))?;
                for (slot, spec) in specs.iter().enumerate() {
                    reduced_buckets[spec.bucket].accelerator_slot = Some(slot);
                }
            }
            accelerated_slots = specs.len();
        }

        visited.fill(false);
        bva_error = None;
        let fold_started = Instant::now();
        if let Some(vectors) = source.indexed_vectors() {
            if vectors.len() != layout.vector_lengths.len() {
                return Err(BvaError::MissingVector.into());
            }
            let mut destination_sources = vec![Vec::<usize>::new(); reduced_buckets.len()];
            for (vector_index, values) in vectors.iter().enumerate() {
                if values.len() != geometries[vector_index].physical_len() {
                    return Err(BvaError::VectorLength.into());
                }
                let destination = destinations[vector_index].bucket_index;
                let Some(sources) = destination_sources.get_mut(destination) else {
                    return Err(BvaError::VectorIndex.into());
                };
                sources.push(vector_index);
            }
            let (filled_buckets, operations) =
                map_owned_strided(reduced_buckets, |destination_index, mut bucket| {
                    let mut operations = 0_u64;
                    for &vector_index in &destination_sources[destination_index] {
                        let values = vectors[vector_index];
                        let geometry = geometries[vector_index];
                        let bucket_index = layout.vector_to_bucket[vector_index];
                        let destination = destinations[vector_index];
                        if layout.bucket_sizes[bucket_index] >= stride {
                            for (packed_index, output) in bucket.values.iter_mut().enumerate() {
                                let mut sum = F::zero();
                                let logical_start = packed_index * stride;
                                for (lane, &inverse_power) in inverse_powers.iter().enumerate() {
                                    let Some(physical_index) =
                                        geometry.physical_index(logical_start + lane)
                                    else {
                                        continue;
                                    };
                                    let value = values[physical_index];
                                    if value.is_zero() {
                                        continue;
                                    }
                                    sum += value.to_field::<F>() * inverse_power;
                                    operations += 2;
                                }
                                *output = sum;
                            }
                            continue;
                        }
                        for (physical_index, &value) in values.iter().enumerate() {
                            if value.is_zero() {
                                continue;
                            }
                            let local_index = geometry
                                .logical_index(physical_index)
                                .expect("validated geometry maps every physical entry");
                            bucket.values[0] += value.to_field::<F>()
                                * inverse_powers[destination.lane_offset + local_index];
                            operations += 2;
                        }
                    }
                    (bucket, operations)
                });
            reduced_buckets = filled_buckets;
            counters.real_fold_field_ops += operations;
            profile.total_visited_entries +=
                vectors.iter().map(|values| values.len()).sum::<usize>();
            visited.fill(true);
        } else {
            source
                .for_each_vector(&mut |vector_index, values| {
                    if bva_error.is_some() {
                        return;
                    }
                    let Some(&bucket_index) = layout.vector_to_bucket.get(vector_index) else {
                        bva_error = Some(BvaError::VectorIndex);
                        return;
                    };
                    if visited[vector_index] {
                        bva_error = Some(BvaError::DuplicateVector);
                        return;
                    }
                    visited[vector_index] = true;
                    let geometry = geometries[vector_index];
                    if values.len() != geometry.physical_len() {
                        bva_error = Some(BvaError::VectorLength);
                        return;
                    }
                    profile.total_visited_entries += values.len();
                    let destination = destinations[vector_index];
                    if layout.bucket_sizes[bucket_index] >= stride {
                        for (packed_index, output) in reduced_buckets[destination.bucket_index]
                            .values
                            .iter_mut()
                            .enumerate()
                        {
                            let mut sum = F::zero();
                            let logical_start = packed_index * stride;
                            for (lane, &inverse_power) in inverse_powers.iter().enumerate() {
                                let Some(physical_index) =
                                    geometry.physical_index(logical_start + lane)
                                else {
                                    continue;
                                };
                                let value = values[physical_index];
                                if value.is_zero() {
                                    continue;
                                }
                                sum += value.to_field::<F>() * inverse_power;
                                counters.real_fold_field_ops += 2;
                            }
                            *output = sum;
                        }
                    } else {
                        for (physical_index, &value) in values.iter().enumerate() {
                            if value.is_zero() {
                                continue;
                            }
                            let local_index = geometry
                                .logical_index(physical_index)
                                .expect("validated geometry maps every physical entry");
                            reduced_buckets[destination.bucket_index].values[0] += value
                                .to_field::<F>()
                                * inverse_powers[destination.lane_offset + local_index];
                            counters.real_fold_field_ops += 2;
                        }
                    }
                })
                .map_err(StreamingEoError::Source)?;
        }
        profile.timings.first_fold_seconds = fold_started.elapsed().as_secs_f64();
        profile.source_passes += 1;
        if let Some(error) = bva_error {
            return Err(error.into());
        }
        if visited.iter().any(|was_visited| !was_visited) {
            return Err(BvaError::MissingVector.into());
        }

        let reduced_check_started = Instant::now();
        let mut reduced_claim = claimed;
        let mut positive_power = packed_challenge;
        let mut negative_power = packed_challenge_inv;
        for (&positive, &negative) in packed_positive.iter().zip(&packed_negative) {
            reduced_claim += positive * positive_power + negative * negative_power;
            positive_power *= packed_challenge;
            negative_power *= packed_challenge_inv;
        }
        let (mut reduced_actual, reduced_operations) =
            packed_reduced_inner_product(&reduced_buckets);
        counters.real_ip_field_ops += reduced_operations;
        if let Some(accelerator) = accelerator.as_deref_mut() {
            if accelerated_slots != 0 {
                let mut factors = vec![Vec::new(); accelerated_slots];
                for bucket in &reduced_buckets {
                    if let Some(slot) = bucket.accelerator_slot {
                        factors[slot] = bucket.basis.terms[0].factors.clone();
                    }
                }
                let sums = accelerator
                    .weighted_sums(&factors)
                    .map_err(|error| StreamingEoError::Accelerator(error.to_string()))?;
                for bucket in &reduced_buckets {
                    if let Some(slot) = bucket.accelerator_slot {
                        reduced_actual += bucket.basis.terms[0].eta * sums[slot];
                    }
                }
            }
        }
        if reduced_actual != reduced_claim {
            return Err(BvaError::ClaimMismatch.into());
        }
        profile.timings.reduced_check_seconds = reduced_check_started.elapsed().as_secs_f64();

        let binary_round_count = (layout.logical_len / stride).ilog2() as usize;
        let mut binary_rounds = Vec::with_capacity(binary_round_count);
        for round in 0..binary_round_count {
            let binary_cross_terms_started = Instant::now();
            let (mut iota, mut rho) =
                packed_eo_bucketed_cross_inner_products(&reduced_buckets, &mut counters);
            if let Some(accelerator) = accelerator.as_deref_mut() {
                if accelerated_slots != 0 {
                    // The first factor pair belongs to the round itself; the
                    // tail is the tensor the even and odd halves project on.
                    let mut tails = vec![Vec::new(); accelerated_slots];
                    for bucket in &reduced_buckets {
                        if let Some(slot) = bucket.accelerator_slot {
                            tails[slot] = bucket.basis.terms[0].factors[1..].to_vec();
                        }
                    }
                    let sums = accelerator
                        .even_odd_sums(&tails)
                        .map_err(|error| StreamingEoError::Accelerator(error.to_string()))?;
                    for bucket in &reduced_buckets {
                        let Some(slot) = bucket.accelerator_slot else {
                            continue;
                        };
                        let term = &bucket.basis.terms[0];
                        let (left_factor, right_factor) = term.factors[0];
                        let (even, odd) = sums[slot];
                        iota += even * term.eta * right_factor;
                        rho += odd * term.eta * left_factor;
                    }
                }
            }
            profile.timings.binary_cross_terms_seconds +=
                binary_cross_terms_started.elapsed().as_secs_f64();

            let binary_challenge_started = Instant::now();
            binary_rounds.push((iota, rho));
            let challenge = if let Some(transcript) = commitment_transcript.as_deref_mut() {
                transcript
                    .binary_challenge(round, iota, rho)
                    .map_err(StreamingEoError::ChallengeTranscript)?
            } else {
                let fs = fs.as_mut().expect("public transcript is initialized");
                fs.push(&iota);
                fs.push(&rho);
                fs.gen_challenge()
            };
            let challenge_inv = challenge.inverse().ok_or(BvaError::ZeroChallenge)?;
            profile.timings.binary_challenge_seconds +=
                binary_challenge_started.elapsed().as_secs_f64();

            let binary_fold_started = Instant::now();
            reduced_buckets = packed_eo_fold_buckets_in_place(
                reduced_buckets,
                challenge,
                challenge_inv,
                &mut counters,
            );
            if let Some(accelerator) = accelerator.as_deref_mut() {
                if accelerated_slots != 0 {
                    accelerator
                        .fold(challenge_inv)
                        .map_err(|error| StreamingEoError::Accelerator(error.to_string()))?;
                    // Once a vector is short enough the CPU finishes it, so the
                    // remaining rounds need no device round trips at all.
                    let mut retired = accelerator
                        .retire_below(ACCELERATED_RETIRE_ENTRIES)
                        .map_err(|error| StreamingEoError::Accelerator(error.to_string()))?;
                    for bucket in &mut reduced_buckets {
                        let Some(slot) = bucket.accelerator_slot else {
                            continue;
                        };
                        if let Some(values) = retired[slot].take() {
                            bucket.values = values;
                            bucket.accelerator_slot = None;
                        }
                    }
                }
            }
            profile.timings.binary_fold_seconds += binary_fold_started.elapsed().as_secs_f64();
        }
        if reduced_buckets.len() != 1
            || reduced_buckets[0].cover_size != 1
            || reduced_buckets[0].values.len() != 1
        {
            return Err(BvaError::MissingFinalValue.into());
        }
        let mut final_bucket = reduced_buckets.pop().ok_or(BvaError::MissingFinalValue)?;
        let a_reduced = final_bucket
            .values
            .pop()
            .ok_or(BvaError::MissingFinalValue)?;
        let b_reduced = final_bucket.basis.reduced_scalar();
        if let Some(transcript) = commitment_transcript.as_deref_mut() {
            transcript
                .bind_reduced(a_reduced, b_reduced)
                .map_err(StreamingEoError::ChallengeTranscript)?;
        }
        Ok((
            Self {
                packing_stride: stride,
                packed_positive,
                packed_negative,
                binary_rounds,
                a_reduced,
                b_reduced,
            },
            counters,
            profile,
        ))
    }

    fn verify_scalar_identity_inner(
        &self,
        logical_len: usize,
        claimed: F,
        binding: Option<F>,
    ) -> EoLiteBulletVerification<F> {
        let rejected = || EoLiteBulletVerification {
            accepted: false,
            challenges: Vec::new(),
            challenges_inv: Vec::new(),
        };
        if validate_packing_stride(logical_len, self.packing_stride).is_err()
            || self.packed_positive.len() != self.packing_stride - 1
            || self.packed_negative.len() != self.packing_stride - 1
            || self.binary_rounds.len() != (logical_len / self.packing_stride).ilog2() as usize
        {
            return rejected();
        }
        let mut fs =
            packed_eo_litebullet_fiat_shamir(logical_len, self.packing_stride, claimed, binding);
        for value in &self.packed_positive {
            fs.push(value);
        }
        for value in &self.packed_negative {
            fs.push(value);
        }
        let packed_challenge = fs.gen_challenge();
        let Some(packed_challenge_inv) = packed_challenge.inverse() else {
            return rejected();
        };
        let stride_log = self.packing_stride.ilog2() as usize;
        let mut challenges = Vec::with_capacity(logical_len.ilog2() as usize);
        let mut challenges_inv = Vec::with_capacity(logical_len.ilog2() as usize);
        let mut power = packed_challenge;
        let mut inverse_power = packed_challenge_inv;
        for _ in 0..stride_log {
            challenges.push(power);
            challenges_inv.push(inverse_power);
            power.square_in_place();
            inverse_power.square_in_place();
        }
        let mut reduced_claim = claimed;
        let mut positive_power = packed_challenge;
        let mut negative_power = packed_challenge_inv;
        for (&positive, &negative) in self.packed_positive.iter().zip(&self.packed_negative) {
            reduced_claim += positive * positive_power + negative * negative_power;
            positive_power *= packed_challenge;
            negative_power *= packed_challenge_inv;
        }
        for &(iota, rho) in &self.binary_rounds {
            fs.push(&iota);
            fs.push(&rho);
            let challenge = fs.gen_challenge();
            let Some(challenge_inv) = challenge.inverse() else {
                return rejected();
            };
            reduced_claim += challenge * iota + challenge_inv * rho;
            challenges.push(challenge);
            challenges_inv.push(challenge_inv);
        }
        EoLiteBulletVerification {
            accepted: self.a_reduced * self.b_reduced == reduced_claim,
            challenges,
            challenges_inv,
        }
    }

    pub fn verify_with_tbv(
        &self,
        tbv: &TensorBasisVector<F>,
        claimed: F,
    ) -> EoLiteBulletVerification<F> {
        self.verify_with_tbv_inner(tbv, claimed, None)
    }

    pub fn verify_with_tbv_bound(
        &self,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        binding: F,
    ) -> EoLiteBulletVerification<F> {
        self.verify_with_tbv_inner(tbv, claimed, Some(binding))
    }

    /// Verify the Packed EO scalar reduction before checking the terminal TBV
    /// fold. This split lets callers verify the BVA opening and the TBV inner
    /// product as two explicit end-to-end stages.
    pub fn verify_scalar_identity_bound(
        &self,
        logical_len: usize,
        claimed: F,
        binding: F,
    ) -> EoLiteBulletVerification<F> {
        self.verify_scalar_identity_inner(logical_len, claimed, Some(binding))
    }

    fn verify_with_tbv_inner(
        &self,
        tbv: &TensorBasisVector<F>,
        claimed: F,
        binding: Option<F>,
    ) -> EoLiteBulletVerification<F> {
        let mut verification =
            self.verify_scalar_identity_inner(tbv.layout.logical_len, claimed, binding);
        verification.accepted = verification.accepted
            && tbv
                .fold_to_scalar(&verification.challenges)
                .map(|expected| expected == self.b_reduced)
                .unwrap_or(false);
        verification
    }
}

fn deserialize_bounded_eo_vec<T: CanonicalDeserialize>(
    reader: &mut Cursor<&[u8]>,
    minimum_len: usize,
    maximum_len: usize,
    encoded_element_size: usize,
) -> Result<Vec<T>, EoProofDecodeError> {
    let encoded_len = u64::deserialize_compressed(&mut *reader)?;
    let len = usize::try_from(encoded_len).map_err(|_| EoProofDecodeError::InvalidLength)?;
    if len < minimum_len || len > maximum_len {
        return Err(EoProofDecodeError::InvalidLength);
    }
    let position =
        usize::try_from(reader.position()).map_err(|_| EoProofDecodeError::InvalidLength)?;
    let remaining_bytes = reader
        .get_ref()
        .len()
        .checked_sub(position)
        .ok_or(EoProofDecodeError::InvalidLength)?;
    let required_bytes = len
        .checked_mul(encoded_element_size)
        .ok_or(EoProofDecodeError::InvalidLength)?;
    if required_bytes > remaining_bytes {
        return Err(EoProofDecodeError::InvalidLength);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| EoProofDecodeError::AllocationFailed)?;
    for _ in 0..len {
        values.push(T::deserialize_compressed(&mut *reader)?);
    }
    Ok(values)
}
