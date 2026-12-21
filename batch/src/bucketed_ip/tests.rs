use std::convert::Infallible;

use crate::fiat_shamir::FiatShamir;
use ark_bls12_381::Fr;
use ark_ff::{Field, One, PrimeField, Zero};
use rayon::ThreadPoolBuilder;

use super::packed_eo::{packed_eo_fold_prefix_in_place, packed_eo_litebullet_fiat_shamir};
use super::{
    add_short_integer_product, i8_to_field, packing_stride_for_bit_width,
    project_short_integer_rows_lazy, short_integer_bytes_to_field, short_integer_reduction_radix,
    short_integer_window_multiples, BvaI8Geometry, BvaI8Source, BvaInteger, BvaLayout,
    EoProofDecodeError, PackedEoLiteBulletProof, TensorBasisVector,
};

#[derive(Clone)]
struct ReplayI8Source {
    layout: BvaLayout,
    vectors: Vec<Vec<i8>>,
}

impl BvaI8Source for ReplayI8Source {
    type Error = Infallible;

    fn layout(&self) -> &BvaLayout {
        &self.layout
    }

    fn indexed_vectors(&self) -> Option<Vec<&[i8]>> {
        Some(self.vectors.iter().map(Vec::as_slice).collect())
    }

    fn for_each_vector(&mut self, visit: &mut dyn FnMut(usize, &[i8])) -> Result<(), Self::Error> {
        for (index, vector) in self.vectors.iter().enumerate() {
            visit(index, vector);
        }
        Ok(())
    }
}

#[derive(Clone)]
struct StreamingOnlyI8Source {
    layout: BvaLayout,
    vectors: Vec<Vec<i8>>,
}

impl BvaI8Source for StreamingOnlyI8Source {
    type Error = Infallible;

    fn layout(&self) -> &BvaLayout {
        &self.layout
    }

    fn for_each_vector(&mut self, visit: &mut dyn FnMut(usize, &[i8])) -> Result<(), Self::Error> {
        for (index, vector) in self.vectors.iter().enumerate() {
            visit(index, vector);
        }
        Ok(())
    }
}

struct CompactRectangleI8Source {
    layout: BvaLayout,
    values: Vec<i8>,
}

#[test]
fn direct_short_integer_field_products_match_full_width_products() {
    let coefficients = [Fr::from(1_u64), Fr::from(17_u64), Fr::from(1_000_003_u64)];
    for coefficient in coefficients {
        let (i8_multiples, _) = short_integer_window_multiples::<Fr, i8>(coefficient);
        for value in i8::MIN..=i8::MAX {
            let initial = Fr::from(23_u64);
            let mut direct = initial;
            add_short_integer_product(&mut direct, value, &i8_multiples);
            assert_eq!(direct, initial + i8_to_field::<Fr>(value) * coefficient);
        }

        let (i16_multiples, _) = short_integer_window_multiples::<Fr, i16>(coefficient);
        for value in [
            i16::MIN,
            -32_767,
            -1_001,
            -128,
            -1,
            0,
            1,
            127,
            1_001,
            32_767,
            i16::MAX,
        ] {
            let initial = Fr::from(29_u64);
            let expected_value = if value >= 0 {
                Fr::from(value as u64)
            } else {
                -Fr::from((-(value as i32)) as u64)
            };
            let mut direct = initial;
            add_short_integer_product(&mut direct, value, &i16_multiples);
            assert_eq!(direct, initial + expected_value * coefficient);
        }
    }
}

#[test]
fn short_integer_word_reduction_matches_generic_byte_reduction() {
    let radix = short_integer_reduction_radix::<Fr>();
    for byte_len in [0, 1, 30, 31, 32, 33, 35, 37, 40] {
        let bytes = (0..byte_len)
            .map(|index| (index as u8).wrapping_mul(73).wrapping_add(19))
            .collect::<Vec<_>>();
        assert_eq!(
            short_integer_bytes_to_field::<Fr>(&bytes, radix),
            Fr::from_le_bytes_mod_order(&bytes)
        );
    }
}

#[test]
fn lazy_short_integer_projection_matches_full_width_with_implicit_zeros() {
    let stride = 64;
    let geometry = BvaI8Geometry::rectangle(64, 64, 63, 60).unwrap();
    let values = (0..geometry.physical_len())
        .map(|index| ((index % 256) as i16 - 128) as i8)
        .collect::<Vec<_>>();
    let coefficients = (0..64)
        .map(|row| Fr::from((row * 17 + 3) as u64))
        .collect::<Vec<_>>();
    let (actual, _) = project_short_integer_rows_lazy(&values, geometry, &coefficients, stride);
    let mut expected = vec![Fr::zero(); stride];
    for (row, &coefficient) in coefficients.iter().enumerate() {
        for (lane, projection) in expected.iter_mut().enumerate() {
            let Some(physical_index) = geometry.physical_index(row * stride + lane) else {
                continue;
            };
            *projection += values[physical_index].to_field::<Fr>() * coefficient;
        }
    }
    assert_eq!(actual, expected);

    let stride = 32;
    let geometry = BvaI8Geometry::prefix(64 * stride, 64 * stride).unwrap();
    let values = (0..geometry.physical_len())
        .map(|index| match index % 6 {
            0 => i16::MIN,
            1 => i16::MAX,
            2 => -30_001,
            3 => 17_003,
            4 => -1,
            _ => 0,
        })
        .collect::<Vec<_>>();
    let (actual, _) = project_short_integer_rows_lazy(&values, geometry, &coefficients, stride);
    let mut expected = vec![Fr::zero(); stride];
    for (row, &coefficient) in coefficients.iter().enumerate() {
        for (lane, projection) in expected.iter_mut().enumerate() {
            *projection += values[row * stride + lane].to_field::<Fr>() * coefficient;
        }
    }
    assert_eq!(actual, expected);
}

impl BvaI8Source for CompactRectangleI8Source {
    type Error = Infallible;

    fn layout(&self) -> &BvaLayout {
        &self.layout
    }

    fn vector_geometry(&self, vector_index: usize) -> Option<BvaI8Geometry> {
        (vector_index == 0).then(|| BvaI8Geometry::rectangle(8, 8, 8, 4).expect("valid rectangle"))
    }

    fn indexed_vectors(&self) -> Option<Vec<&[i8]>> {
        Some(vec![&self.values])
    }

    fn for_each_vector(&mut self, visit: &mut dyn FnMut(usize, &[i8])) -> Result<(), Self::Error> {
        visit(0, &self.values);
        Ok(())
    }
}

fn claimed_inner_product(vectors: &[Vec<i8>], tbv: &TensorBasisVector<Fr>) -> Fr {
    vectors
        .iter()
        .enumerate()
        .fold(Fr::zero(), |sum, (vector_index, vector)| {
            sum + vector
                .iter()
                .enumerate()
                .fold(Fr::zero(), |vector_sum, (entry_index, value)| {
                    vector_sum
                        + i8_to_field::<Fr>(*value)
                            * tbv
                                .physical_coefficient_at(vector_index, entry_index)
                                .unwrap()
                })
        })
}

fn dense_fold_witness(layout: &BvaLayout, vectors: &[Vec<i8>], challenges: &[Fr]) -> Fr {
    let mut dense = vec![Fr::zero(); layout.logical_len()];
    for (vector_index, vector) in vectors.iter().enumerate() {
        let offset = layout.vector_offset(vector_index).unwrap();
        for (entry_index, value) in vector.iter().enumerate() {
            dense[offset + entry_index] = i8_to_field::<Fr>(*value);
        }
    }
    for challenge in challenges {
        let next_len = dense.len().div_ceil(2);
        for output in 0..next_len {
            let left = dense[2 * output];
            let right = dense.get(2 * output + 1).copied().unwrap_or_default();
            dense[output] = left + *challenge * right;
        }
        dense.truncate(next_len);
    }
    dense[0]
}

fn dense_packed_cross_terms(
    layout: &BvaLayout,
    vectors: &[Vec<i8>],
    tbv: &TensorBasisVector<Fr>,
    stride: usize,
) -> (Vec<Fr>, Vec<Fr>, Fr) {
    let mut dense = vec![Fr::zero(); layout.logical_len()];
    for (vector_index, vector) in vectors.iter().enumerate() {
        let offset = layout.vector_offset(vector_index).unwrap();
        for (entry_index, value) in vector.iter().enumerate() {
            dense[offset + entry_index] = i8_to_field::<Fr>(*value);
        }
    }
    let offsets = layout.bucket_offsets();
    let mut positive = vec![Fr::zero(); stride - 1];
    let mut negative = vec![Fr::zero(); stride - 1];
    let mut trace = Fr::zero();
    for row_start in (0..layout.logical_len()).step_by(stride) {
        for left_lane in 0..stride {
            let left = dense[row_start + left_lane];
            for right_lane in 0..stride {
                let right = tbv.logical_coefficient_at(&offsets, row_start + right_lane);
                let product = left * right;
                if right_lane == left_lane {
                    trace += product;
                } else if right_lane > left_lane {
                    positive[right_lane - left_lane - 1] += product;
                } else {
                    negative[left_lane - right_lane - 1] += product;
                }
            }
        }
    }
    (positive, negative, trace)
}

fn dense_packed_proof(
    layout: &BvaLayout,
    vectors: &[Vec<i8>],
    tbv: &TensorBasisVector<Fr>,
    claimed: Fr,
    stride: usize,
) -> PackedEoLiteBulletProof<Fr> {
    let mut witness = vec![Fr::zero(); layout.logical_len()];
    for (vector_index, vector) in vectors.iter().enumerate() {
        let offset = layout.vector_offset(vector_index).unwrap();
        for (entry_index, value) in vector.iter().enumerate() {
            witness[offset + entry_index] = i8_to_field::<Fr>(*value);
        }
    }
    let offsets = layout.bucket_offsets();
    let basis = (0..layout.logical_len())
        .map(|index| tbv.logical_coefficient_at(&offsets, index))
        .collect::<Vec<_>>();
    let (packed_positive, packed_negative, trace) =
        dense_packed_cross_terms(layout, vectors, tbv, stride);
    assert_eq!(trace, claimed);

    let mut transcript =
        packed_eo_litebullet_fiat_shamir(layout.logical_len(), stride, claimed, None);
    for value in &packed_positive {
        transcript.push(value);
    }
    for value in &packed_negative {
        transcript.push(value);
    }
    let packed_challenge = transcript.gen_challenge();
    let packed_challenge_inv = packed_challenge.inverse().unwrap();
    let powers = std::iter::successors(Some(Fr::one()), |power| Some(*power * packed_challenge))
        .take(stride)
        .collect::<Vec<_>>();
    let inverse_powers =
        std::iter::successors(Some(Fr::one()), |power| Some(*power * packed_challenge_inv))
            .take(stride)
            .collect::<Vec<_>>();
    let mut reduced_witness = witness
        .chunks(stride)
        .map(|row| {
            row.iter()
                .zip(&inverse_powers)
                .map(|(value, power)| *value * power)
                .sum::<Fr>()
        })
        .collect::<Vec<_>>();
    let mut reduced_basis = basis
        .chunks(stride)
        .map(|row| {
            row.iter()
                .zip(&powers)
                .map(|(value, power)| *value * power)
                .sum::<Fr>()
        })
        .collect::<Vec<_>>();

    let mut binary_rounds = Vec::new();
    while reduced_witness.len() > 1 {
        let mut iota = Fr::zero();
        let mut rho = Fr::zero();
        for row in 0..reduced_witness.len() / 2 {
            iota += reduced_witness[2 * row] * reduced_basis[2 * row + 1];
            rho += reduced_witness[2 * row + 1] * reduced_basis[2 * row];
        }
        binary_rounds.push((iota, rho));
        transcript.push(&iota);
        transcript.push(&rho);
        let challenge = transcript.gen_challenge();
        let challenge_inv = challenge.inverse().unwrap();
        for row in 0..reduced_witness.len() / 2 {
            reduced_witness[row] =
                reduced_witness[2 * row] + challenge_inv * reduced_witness[2 * row + 1];
            reduced_basis[row] = reduced_basis[2 * row] + challenge * reduced_basis[2 * row + 1];
        }
        let next_len = reduced_witness.len() / 2;
        reduced_witness.truncate(next_len);
        reduced_basis.truncate(next_len);
    }
    PackedEoLiteBulletProof {
        packing_stride: stride,
        packed_positive,
        packed_negative,
        binary_rounds,
        a_reduced: reduced_witness[0],
        b_reduced: reduced_basis[0],
    }
}

#[test]
fn bva_layout_matches_decreasing_paper_layout_without_empty_buckets() {
    let layout = BvaLayout::from_lengths(&[3, 5, 2]).unwrap();

    assert_eq!(layout.logical_len(), 16);
    assert_eq!(layout.active_len(), 14);
    assert_eq!(layout.bucket_sizes(), &[8, 4, 2]);
    assert_eq!(layout.vector_to_bucket(), &[1, 0, 2]);
    assert_eq!(layout.padding_bucket_count(), 0);
    assert_eq!(layout.materialized_padding_entries(), 0);
}

#[test]
fn packing_doubles_the_base_mixed_width_ratio() {
    assert_eq!(std::mem::size_of::<i8>(), 1);
    assert_eq!(std::mem::size_of::<i16>(), 2);
    assert_eq!(Fr::MODULUS_BIT_SIZE, 255);
    assert_eq!(packing_stride_for_bit_width::<Fr>(64, 8).unwrap(), 64);
    assert_eq!(packing_stride_for_bit_width::<Fr>(64, 16).unwrap(), 32);
    assert_eq!(packing_stride_for_bit_width::<Fr>(16, 8).unwrap(), 16);
}

#[test]
fn compact_tbv_transcript_binding_is_deterministic_and_term_sensitive() {
    let layout = BvaLayout::from_lengths(&[5, 3, 2]).unwrap();
    let challenges: [Fr; 4] = [2.into(), 3.into(), 5.into(), 7.into()];
    let tbv = TensorBasisVector::global_tensor(&layout, &challenges).unwrap();
    let mut left = FiatShamir::new();
    let mut right = FiatShamir::new();
    tbv.absorb_transcript(&mut left);
    tbv.absorb_transcript(&mut right);
    assert_eq!(left.state(), right.state());

    let changed =
        TensorBasisVector::global_tensor(&layout, &[2.into(), 3.into(), 5.into(), 11.into()])
            .unwrap();
    let mut different = FiatShamir::new();
    changed.absorb_transcript(&mut different);
    assert_ne!(left.state(), different.state());
}

#[test]
fn packed_eo_reads_native_i8_and_crosses_bucket_boundaries() {
    let vectors = vec![vec![-3_i8, 2, 7, -1, 4, 6, -2], vec![5], vec![-4]];
    let layout =
        BvaLayout::from_lengths(&vectors.iter().map(Vec::len).collect::<Vec<_>>()).unwrap();
    assert_eq!(layout.bucket_sizes(), &[8, 1, 1]);
    assert_eq!(layout.active_len(), 10);
    assert_eq!(layout.logical_len(), 16);
    let tbv = TensorBasisVector::global_tensor(&layout, &[2.into(), 3.into(), 5.into(), 7.into()])
        .unwrap();
    let claimed = claimed_inner_product(&vectors, &tbv);
    let mut source = ReplayI8Source {
        layout: layout.clone(),
        vectors: vectors.clone(),
    };

    let (proof, counters, profile) =
        PackedEoLiteBulletProof::prove_i8_streaming_with_stride(&mut source, &tbv, claimed, 8, 4)
            .unwrap();
    let verification = proof.verify_with_tbv(&tbv, claimed);
    let mut streaming_source = StreamingOnlyI8Source {
        layout: layout.clone(),
        vectors: vectors.clone(),
    };
    let (streaming_proof, _, streaming_profile) =
        PackedEoLiteBulletProof::prove_i8_streaming_with_stride(
            &mut streaming_source,
            &tbv,
            claimed,
            8,
            4,
        )
        .unwrap();

    assert!(verification.accepted);
    assert_eq!(streaming_proof, proof);
    assert_eq!(proof.packing_stride, 4);
    assert_eq!(proof.packed_positive.len(), 3);
    assert_eq!(proof.packed_negative.len(), 3);
    assert_eq!(proof.binary_rounds.len(), 2);
    assert_eq!(proof.field_element_count(), 12);
    assert_eq!(verification.challenges.len(), 4);
    assert_eq!(profile.source_passes, 2);
    assert_eq!(profile.physical_entries_per_pass, 9);
    assert_eq!(profile.total_visited_entries, 18);
    assert_eq!(
        profile.maximum_live_vector_entries,
        2 * layout.active_len().div_ceil(proof.packing_stride)
    );
    assert_eq!(profile.materialized_padding_entries, 0);
    assert_eq!(counters.materialized_padding_entries, 0);
    assert_eq!(counters.padding_ip_field_ops, 0);
    assert_eq!(counters.padding_fold_field_ops, 0);
    for timings in [profile.timings, streaming_profile.timings] {
        for seconds in [
            timings.packed_cross_terms_seconds,
            timings.first_fold_seconds,
            timings.reduced_check_seconds,
            timings.binary_cross_terms_seconds,
            timings.binary_challenge_seconds,
            timings.binary_fold_seconds,
        ] {
            assert!(seconds.is_finite());
            assert!(seconds >= 0.0);
        }
        assert_eq!(
            timings.binary_rounds_seconds(),
            timings.binary_cross_terms_seconds
                + timings.binary_challenge_seconds
                + timings.binary_fold_seconds
        );
        assert_eq!(
            timings.accounted_seconds(),
            timings.packed_cross_terms_seconds
                + timings.first_fold_seconds
                + timings.reduced_check_seconds
                + timings.binary_rounds_seconds()
        );
    }
    assert_eq!(
        proof.a_reduced,
        dense_fold_witness(&layout, &vectors, &verification.challenges_inv)
    );

    let mut no_binary_source = ReplayI8Source {
        layout: layout.clone(),
        vectors: vectors.clone(),
    };
    let (_, _, no_binary_profile) = PackedEoLiteBulletProof::prove_i8_streaming_with_stride(
        &mut no_binary_source,
        &tbv,
        claimed,
        8,
        layout.logical_len(),
    )
    .unwrap();
    assert_eq!(no_binary_profile.timings.binary_cross_terms_seconds, 0.0);
    assert_eq!(no_binary_profile.timings.binary_challenge_seconds, 0.0);
    assert_eq!(no_binary_profile.timings.binary_fold_seconds, 0.0);

    let encoded = proof.to_bytes().unwrap();
    let decoded = PackedEoLiteBulletProof::<Fr>::from_bytes_exact(&encoded).unwrap();
    assert_eq!(decoded, proof);
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(PackedEoLiteBulletProof::<Fr>::from_bytes_exact(&trailing).is_err());
    assert!(
        PackedEoLiteBulletProof::<Fr>::from_bytes_exact(&encoded[..encoded.len() - 1]).is_err()
    );

    let mut malicious_length = 4_u64.to_le_bytes().to_vec();
    malicious_length.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        PackedEoLiteBulletProof::<Fr>::from_bytes_exact(&malicious_length),
        Err(EoProofDecodeError::InvalidLength)
    ));

    let wide_stride_proof = PackedEoLiteBulletProof {
        packing_stride: 512,
        packed_positive: vec![Fr::zero(); 511],
        packed_negative: vec![Fr::zero(); 511],
        binary_rounds: Vec::new(),
        a_reduced: Fr::zero(),
        b_reduced: Fr::zero(),
    };
    let wide_stride_encoded = wide_stride_proof.to_bytes().unwrap();
    assert_eq!(
        PackedEoLiteBulletProof::<Fr>::from_bytes_exact(&wide_stride_encoded).unwrap(),
        wide_stride_proof
    );

    let mut tampered = proof;
    tampered.packed_positive[0] += Fr::from(1_u64);
    assert!(!tampered.verify_with_tbv(&tbv, claimed).accepted);
}

#[test]
fn compact_rectangle_allocates_every_occupied_packed_row() {
    let layout = BvaLayout {
        logical_len: 64,
        bucket_sizes: vec![64],
        vector_to_bucket: vec![0],
        vector_lengths: vec![32],
    };
    let values = (0..32)
        .map(|index| (index % 17) as i8 - 8)
        .collect::<Vec<_>>();
    let challenges = (0..6)
        .map(|round| Fr::from(round as u64 + 2))
        .collect::<Vec<_>>();
    let tbv = TensorBasisVector::global_tensor(&layout, &challenges).unwrap();
    let mut source = CompactRectangleI8Source { layout, values };
    let claimed = tbv.inner_product_i8_streaming(&mut source).unwrap();

    let (proof, _, profile) =
        PackedEoLiteBulletProof::prove_i8_streaming_with_stride(&mut source, &tbv, claimed, 8, 32)
            .unwrap();

    assert!(proof.verify_with_tbv(&tbv, claimed).accepted);
    assert_eq!(profile.maximum_live_vector_entries, 4);
}

#[test]
fn plus_one_lengths_keep_internal_cover_zeros_implicit_after_packing() {
    let vectors = (0..=8)
        .rev()
        .map(|log| {
            let length = (1_usize << log) + 1;
            (0..length)
                .map(|index| ((index + log) % 23) as i8 - 11)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let layout =
        BvaLayout::from_lengths(&vectors.iter().map(Vec::len).collect::<Vec<_>>()).unwrap();
    assert_eq!(layout.logical_len(), 1 << 10);
    assert_eq!(layout.active_len(), (1 << 10) - 2);
    let challenges = (0..layout.logical_len().ilog2())
        .map(|round| Fr::from(u64::from(round) + 2))
        .collect::<Vec<_>>();
    let tbv = TensorBasisVector::global_tensor(&layout, &challenges).unwrap();
    let claimed = claimed_inner_product(&vectors, &tbv);
    let expected = dense_packed_cross_terms(&layout, &vectors, &tbv, 64);
    let mut source = ReplayI8Source {
        layout: layout.clone(),
        vectors: vectors.clone(),
    };

    assert_eq!(
        tbv.inner_product_i8_streaming(&mut source).unwrap(),
        claimed
    );

    let (proof, counters, profile) =
        PackedEoLiteBulletProof::prove_i8_streaming_with_stride(&mut source, &tbv, claimed, 8, 64)
            .unwrap();
    let verification = proof.verify_with_tbv(&tbv, claimed);

    assert_eq!(
        proof,
        dense_packed_proof(&layout, &vectors, &tbv, claimed, 64)
    );
    assert_eq!(proof.packed_positive, expected.0);
    assert_eq!(proof.packed_negative, expected.1);
    assert_eq!(claimed, expected.2);
    assert!(verification.accepted);
    assert_eq!(
        proof.a_reduced,
        dense_fold_witness(&layout, &vectors, &verification.challenges_inv)
    );
    assert_eq!(
        profile.maximum_live_vector_entries,
        2 * layout.active_len().div_ceil(64)
    );
    assert_eq!(profile.materialized_padding_entries, 0);
    assert_eq!(counters.materialized_padding_entries, 0);
    assert_eq!(counters.padding_ip_field_ops, 0);
    assert_eq!(counters.padding_fold_field_ops, 0);
}

#[test]
fn packed_field_folding_reuses_the_same_allocation() {
    let mut values = (1_u64..=17).map(Fr::from).collect::<Vec<_>>();
    let original = values.clone();
    let pointer = values.as_ptr();
    let capacity = values.capacity();
    let challenge = Fr::from(9_u64);

    let operations = packed_eo_fold_prefix_in_place(&mut values, challenge);

    let expected = original
        .chunks(2)
        .map(|pair| pair[0] + challenge * pair.get(1).copied().unwrap_or_default())
        .collect::<Vec<_>>();
    assert_eq!(values, expected);
    assert_eq!(values.as_ptr(), pointer);
    assert_eq!(values.capacity(), capacity);
    assert_eq!(operations, 16);
}

#[test]
fn packed_eo_is_deterministic_across_heterogeneous_strided_workers() {
    let lengths = [
        1 << 15,
        (1 << 14) + 1,
        1 << 13,
        (1 << 12) + 1,
        1 << 11,
        (1 << 10) + 1,
        513,
        257,
        129,
        65,
        33,
        17,
        7,
        3,
        1,
        1,
    ];
    let vectors = lengths
        .iter()
        .enumerate()
        .map(|(vector_index, &length)| {
            (0..length)
                .map(|entry_index| ((entry_index + 3 * vector_index) % 127) as i8 - 63)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let layout =
        BvaLayout::from_lengths(&vectors.iter().map(Vec::len).collect::<Vec<_>>()).unwrap();
    let challenges = (0..layout.logical_len().ilog2())
        .map(|round| Fr::from(u64::from(round) + 2))
        .collect::<Vec<_>>();
    let tbv = TensorBasisVector::global_tensor(&layout, &challenges).unwrap();
    let claimed = claimed_inner_product(&vectors, &tbv);

    let prove = |threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut source = ReplayI8Source {
                    layout: layout.clone(),
                    vectors: vectors.clone(),
                };
                PackedEoLiteBulletProof::prove_i8_streaming(&mut source, &tbv, claimed, 8)
                    .unwrap()
                    .0
            })
    };

    let serial = prove(1);
    let eight_threads = prove(8);
    let sixty_four_threads = prove(64);
    assert_eq!(serial, eight_threads);
    assert_eq!(serial, sixty_four_threads);
    assert!(sixty_four_threads.verify_with_tbv(&tbv, claimed).accepted);
}
