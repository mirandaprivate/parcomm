//! Decreasing-size BVA metadata and packed EO-LiteBullet for signed integers.
//!
//! [`BvaSource`] supplies signed `i8` or `i16` entries and [`TensorBasisVector`]
//! describes the matching basis. [`PackedEoLiteBulletProof`] reduces the
//! witness to one field element per packing stride, then reuses the allocation
//! for the binary folds. The `bench-bitwidth` feature adds the component
//! benchmark kernels in `bitwidth`.

use std::{
    fmt::{Display, Formatter},
    mem::size_of,
};

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::{Field, PrimeField};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, SerializationError};
use mat::ShortInt;
use rayon::prelude::*;

use crate::fiat_shamir::FiatShamir;

mod packed_eo;

/// Primitive [`ShortInt`] storage accepted by the packed BVA path.
///
/// The entry type is the only width selector used by Packed EO: choose `i8`
/// for native 8-bit storage or `i16` for native 16-bit storage. Both choices
/// execute the same generic projection, compression, and folding code.
pub trait BvaInteger: ShortInt + 'static {
    const BITS: usize;

    fn is_zero(self) -> bool;

    fn unsigned_abs_u64(self) -> u64;

    fn to_i32(self) -> i32;

    fn to_field<F: PrimeField>(self) -> F;
}

impl BvaInteger for i8 {
    const BITS: usize = 8;

    fn is_zero(self) -> bool {
        self == 0
    }

    fn unsigned_abs_u64(self) -> u64 {
        u64::from(self.unsigned_abs())
    }

    fn to_i32(self) -> i32 {
        i32::from(self)
    }

    fn to_field<F: PrimeField>(self) -> F {
        i8_to_field(self)
    }
}

impl BvaInteger for i16 {
    const BITS: usize = 16;

    fn is_zero(self) -> bool {
        self == 0
    }

    fn unsigned_abs_u64(self) -> u64 {
        u64::from(self.unsigned_abs())
    }

    fn to_i32(self) -> i32 {
        i32::from(self)
    }

    fn to_field<F: PrimeField>(self) -> F {
        if self >= 0 {
            F::from(self as u64)
        } else {
            -F::from((-(self as i32)) as u64)
        }
    }
}

/// A rewindable source backed by one contiguous signed-byte BVA.
pub trait BvaI8Source {
    type Error;

    fn layout(&self) -> &BvaLayout;

    /// Describe how the stored entries sit inside one logical bucket.
    ///
    /// Ordinary vectors occupy a prefix. Matrix boundary buckets override this
    /// with a row-major rectangle whose missing row and column suffixes are
    /// conceptual zeros.
    fn vector_geometry(&self, vector_index: usize) -> Option<BvaI8Geometry> {
        let layout = self.layout();
        let bucket_index = *layout.vector_to_bucket().get(vector_index)?;
        BvaI8Geometry::prefix(
            *layout.bucket_sizes().get(bucket_index)?,
            *layout.vector_lengths().get(vector_index)?,
        )
    }

    /// Number of stored zero-extension bytes in the complete BVA allocation.
    fn materialized_padding_entries(&self) -> usize {
        0
    }

    /// Return all physical vectors in canonical vector-index order when the
    /// source supports zero-copy indexed access.
    ///
    /// Packed EO uses this snapshot to schedule size-ordered buckets in
    /// strided worker lanes. Rewind-only sources may keep the default and use
    /// the serial compatibility path.
    fn indexed_vectors(&self) -> Option<Vec<&[i8]>> {
        None
    }

    fn for_each_vector(&mut self, visit: &mut dyn FnMut(usize, &[i8])) -> Result<(), Self::Error>;
}

/// A rewindable source backed by one contiguous signed-16-bit BVA.
pub trait BvaI16Source {
    type Error;

    fn layout(&self) -> &BvaLayout;

    fn vector_geometry(&self, vector_index: usize) -> Option<BvaI8Geometry> {
        let layout = self.layout();
        let bucket_index = *layout.vector_to_bucket().get(vector_index)?;
        BvaI8Geometry::prefix(
            *layout.bucket_sizes().get(bucket_index)?,
            *layout.vector_lengths().get(vector_index)?,
        )
    }

    fn materialized_padding_entries(&self) -> usize {
        0
    }

    fn indexed_vectors(&self) -> Option<Vec<&[i16]>> {
        None
    }

    fn for_each_vector(&mut self, visit: &mut dyn FnMut(usize, &[i16])) -> Result<(), Self::Error>;
}

/// A rewindable BVA source selected by its native [`ShortInt`] entry type.
///
/// Implement this interface when the source itself is generic over `i8` and
/// `i16`. [`BvaI8Source`] and [`BvaI16Source`] remain compatibility adapters
/// for existing sources.
pub trait BvaSource<Entry: BvaInteger> {
    type Error;

    fn layout(&self) -> &BvaLayout;

    fn vector_geometry(&self, vector_index: usize) -> Option<BvaGeometry> {
        let layout = self.layout();
        let bucket_index = *layout.vector_to_bucket().get(vector_index)?;
        BvaGeometry::prefix(
            *layout.bucket_sizes().get(bucket_index)?,
            *layout.vector_lengths().get(vector_index)?,
        )
    }

    fn materialized_padding_entries(&self) -> usize {
        0
    }

    fn indexed_vectors(&self) -> Option<Vec<&[Entry]>> {
        None
    }

    fn for_each_vector(
        &mut self,
        visit: &mut dyn FnMut(usize, &[Entry]),
    ) -> Result<(), Self::Error>;
}

impl<Source: BvaI8Source> BvaSource<i8> for Source {
    type Error = Source::Error;

    fn layout(&self) -> &BvaLayout {
        BvaI8Source::layout(self)
    }

    fn vector_geometry(&self, vector_index: usize) -> Option<BvaI8Geometry> {
        BvaI8Source::vector_geometry(self, vector_index)
    }

    fn materialized_padding_entries(&self) -> usize {
        BvaI8Source::materialized_padding_entries(self)
    }

    fn indexed_vectors(&self) -> Option<Vec<&[i8]>> {
        BvaI8Source::indexed_vectors(self)
    }

    fn for_each_vector(&mut self, visit: &mut dyn FnMut(usize, &[i8])) -> Result<(), Self::Error> {
        BvaI8Source::for_each_vector(self, visit)
    }
}

impl<Source: BvaI16Source> BvaSource<i16> for Source {
    type Error = Source::Error;

    fn layout(&self) -> &BvaLayout {
        BvaI16Source::layout(self)
    }

    fn vector_geometry(&self, vector_index: usize) -> Option<BvaI8Geometry> {
        BvaI16Source::vector_geometry(self, vector_index)
    }

    fn materialized_padding_entries(&self) -> usize {
        BvaI16Source::materialized_padding_entries(self)
    }

    fn indexed_vectors(&self) -> Option<Vec<&[i16]>> {
        BvaI16Source::indexed_vectors(self)
    }

    fn for_each_vector(&mut self, visit: &mut dyn FnMut(usize, &[i16])) -> Result<(), Self::Error> {
        BvaI16Source::for_each_vector(self, visit)
    }
}

/// Placement of one stored short-integer slice in a logical power-of-two bucket.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BvaGeometry {
    logical_rows: usize,
    logical_cols: usize,
    physical_rows: usize,
    physical_cols: usize,
    logical_col_log: usize,
}

impl BvaGeometry {
    pub fn prefix(logical_len: usize, physical_len: usize) -> Option<Self> {
        Self::rectangle(1, logical_len, 1, physical_len)
    }

    pub fn rectangle(
        logical_rows: usize,
        logical_cols: usize,
        physical_rows: usize,
        physical_cols: usize,
    ) -> Option<Self> {
        if logical_rows == 0
            || logical_cols == 0
            || !logical_rows.is_power_of_two()
            || !logical_cols.is_power_of_two()
            || physical_rows == 0
            || physical_cols == 0
            || physical_rows > logical_rows
            || physical_cols > logical_cols
        {
            return None;
        }
        Some(Self {
            logical_rows,
            logical_cols,
            physical_rows,
            physical_cols,
            logical_col_log: logical_cols.ilog2() as usize,
        })
    }

    pub fn logical_len(self) -> usize {
        self.logical_rows * self.logical_cols
    }

    pub fn physical_len(self) -> usize {
        self.physical_rows * self.physical_cols
    }

    pub fn logical_rows(self) -> usize {
        self.logical_rows
    }

    pub fn logical_cols(self) -> usize {
        self.logical_cols
    }

    pub fn physical_rows(self) -> usize {
        self.physical_rows
    }

    pub fn physical_cols(self) -> usize {
        self.physical_cols
    }

    pub fn logical_index(self, physical_index: usize) -> Option<usize> {
        if physical_index >= self.physical_len() {
            return None;
        }
        let row = physical_index / self.physical_cols;
        let col = physical_index % self.physical_cols;
        Some(row * self.logical_cols + col)
    }

    pub fn physical_index(self, logical_index: usize) -> Option<usize> {
        if logical_index >= self.logical_len() {
            return None;
        }
        let row = logical_index >> self.logical_col_log;
        let col = logical_index & (self.logical_cols - 1);
        (row < self.physical_rows && col < self.physical_cols)
            .then_some(row * self.physical_cols + col)
    }
}

/// Compatibility name for the geometry type used by the original i8 API.
pub type BvaI8Geometry = BvaGeometry;

/// Metadata for a decreasing-size bucketed vector assembly.
///
/// Each input vector owns exactly one real power-of-two cover bucket. Internal
/// suffixes and the final logical suffix are implicit zeros, not empty buckets.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BvaLayout {
    logical_len: usize,
    bucket_sizes: Vec<usize>,
    vector_to_bucket: Vec<usize>,
    vector_lengths: Vec<usize>,
}

impl BvaLayout {
    pub fn from_lengths(lengths: &[usize]) -> Result<Self, BvaError> {
        if lengths.is_empty() {
            return Err(BvaError::EmptyAssembly);
        }
        if lengths.contains(&0) {
            return Err(BvaError::ZeroLengthVector);
        }

        let mut sorted = lengths
            .iter()
            .copied()
            .enumerate()
            .map(|(original_index, len)| {
                len.checked_next_power_of_two()
                    .map(|cover| (original_index, cover))
                    .ok_or(BvaError::LengthOverflow)
            })
            .collect::<Result<Vec<_>, _>>()?;
        sorted.sort_by(|(left_index, left_cover), (right_index, right_cover)| {
            right_cover
                .cmp(left_cover)
                .then_with(|| left_index.cmp(right_index))
        });

        let mut active_len = 0_usize;
        let mut bucket_sizes = Vec::with_capacity(lengths.len());
        let mut vector_to_bucket = vec![0_usize; lengths.len()];
        for (original_index, cover) in sorted {
            vector_to_bucket[original_index] = bucket_sizes.len();
            bucket_sizes.push(cover);
            active_len = active_len
                .checked_add(cover)
                .ok_or(BvaError::LengthOverflow)?;
        }
        let logical_len = active_len
            .checked_next_power_of_two()
            .ok_or(BvaError::LengthOverflow)?;

        Ok(Self {
            logical_len,
            bucket_sizes,
            vector_to_bucket,
            vector_lengths: lengths.to_vec(),
        })
    }

    /// Extend the implicit trailing zero suffix to a larger fixed power-of-two capacity.
    pub fn with_logical_len(mut self, logical_len: usize) -> Result<Self, BvaError> {
        if logical_len == 0 || !logical_len.is_power_of_two() || logical_len < self.logical_len {
            return Err(BvaError::LengthOverflow);
        }
        self.logical_len = logical_len;
        Ok(self)
    }

    pub fn logical_len(&self) -> usize {
        self.logical_len
    }

    pub fn bucket_sizes(&self) -> &[usize] {
        &self.bucket_sizes
    }

    pub fn vector_to_bucket(&self) -> &[usize] {
        &self.vector_to_bucket
    }

    pub fn vector_lengths(&self) -> &[usize] {
        &self.vector_lengths
    }

    pub fn active_len(&self) -> usize {
        self.bucket_sizes.iter().sum()
    }

    pub fn bucket_offsets(&self) -> Vec<usize> {
        let mut offset = 0_usize;
        self.bucket_sizes
            .iter()
            .map(|&size| {
                let current = offset;
                offset += size;
                current
            })
            .collect()
    }

    pub fn vector_offset(&self, vector_index: usize) -> Option<usize> {
        let bucket = *self.vector_to_bucket.get(vector_index)?;
        self.bucket_offsets().get(bucket).copied()
    }

    pub fn padding_bucket_count(&self) -> usize {
        0
    }

    pub fn materialized_padding_entries(&self) -> usize {
        0
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct TbvTerm<F> {
    eta: F,
    factors: Vec<(F, F)>,
}

/// A compact sum of tensor terms over one BVA bucket.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TbvBucket<F> {
    terms: Vec<TbvTerm<F>>,
}

impl<F: From<u64>> TbvBucket<F> {
    pub fn new(eta: F, challenges: Vec<F>) -> Self {
        Self {
            terms: vec![TbvTerm {
                eta,
                factors: challenges
                    .into_iter()
                    .map(|challenge| (F::from(1_u64), challenge))
                    .collect(),
            }],
        }
    }

    pub fn from_terms(terms: Vec<(F, Vec<F>)>) -> Self {
        Self {
            terms: terms
                .into_iter()
                .map(|(eta, challenges)| TbvTerm {
                    eta,
                    factors: challenges
                        .into_iter()
                        .map(|challenge| (F::from(1_u64), challenge))
                        .collect(),
                })
                .collect(),
        }
    }

    fn from_factor_terms(terms: Vec<(F, Vec<(F, F)>)>) -> Self {
        Self {
            terms: terms
                .into_iter()
                .map(|(eta, factors)| TbvTerm { eta, factors })
                .collect(),
        }
    }
}

impl<F: Field> TbvBucket<F> {
    fn reduced_scalar(&self) -> F {
        self.terms.iter().fold(F::zero(), |sum, term| {
            debug_assert!(term.factors.is_empty());
            sum + term.eta
        })
    }

    fn fold_interior_owned(mut self, challenge: F) -> Self {
        for term in &mut self.terms {
            debug_assert!(!term.factors.is_empty());
            let (left, right) = term.factors.remove(0);
            term.eta *= left + challenge * right;
        }
        self
    }
}

/// A public tensor basis represented only over real BVA buckets.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorBasisVector<F> {
    layout: BvaLayout,
    buckets: Vec<TbvBucket<F>>,
}

/// What one bucket needs from the witness during the packed EO cross-term pass.
///
/// For a bucket at or above the packing stride, each tensor term contributes one
/// projection per lane, and those projections are the only place the cross terms
/// read the witness. Everything the prover derives from them costs
/// `O(stride^2)`. Publishing the request lets an accelerator that already holds
/// the witness compute the projections and hand them back, replacing a full CPU
/// pass over the witness.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackedLaneRequest<F> {
    /// Where the bucket starts in the logical vector.
    pub logical_offset: usize,
    /// How many logical entries the bucket covers.
    pub cover: usize,
    /// Tensor factors above the lane bits, one entry per term.
    pub term_row_factors: Vec<Vec<(F, F)>>,
}

/// Lane projections indexed by bucket, then term, then lane.
///
/// A `None` entry leaves that bucket to the CPU, which is what buckets narrower
/// than the packing stride always need because they share a packed row.
pub type PackedLaneProjections<F> = Vec<Option<Vec<Vec<F>>>>;

/// Where one accelerated reduced vector comes from and how long it is.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PackedReducedSpec {
    /// Index of the reduced bucket the vector belongs to.
    pub bucket: usize,
    /// Where the bucket's witness entries start in the logical vector.
    pub logical_offset: usize,
    /// Entries the reduced vector holds.
    pub len: usize,
}

/// Device-side owner of the packed EO reduced vectors.
///
/// The reduced vector is the largest intermediate this reduction builds: one
/// field element per packed row, so the witness length divided by the packing
/// stride. An implementation keeps it in device memory across the rounds where
/// it is large and returns it only once folding has shrunk it, which keeps a
/// witness-sized buffer off the bus entirely.
///
/// The prover keeps every piece of protocol bookkeeping, including the cover
/// sizes, the symbolic tensor bases and the singleton merges. An implementation
/// only answers the three questions that depend on the values themselves.
pub trait PackedEoReducedVectors<F> {
    type Error: ToString;

    /// Builds one reduced vector per spec, where entry `j` is
    /// `sum_{t < stride} witness[logical_offset + j*stride + t] * inverse_powers[t]`.
    fn build(
        &mut self,
        specs: &[PackedReducedSpec],
        inverse_powers: &[F],
    ) -> Result<(), Self::Error>;

    /// `sum_i values[i] * tensor(factors[slot])[i]`, one entry per slot.
    fn weighted_sums(&mut self, factors: &[Vec<(F, F)>]) -> Result<Vec<F>, Self::Error>;

    /// `(sum_i values[2i] * T(i), sum_i values[2i+1] * T(i))` per slot, where
    /// `T` is the tensor of `factors[slot]`.
    fn even_odd_sums(&mut self, factors: &[Vec<(F, F)>]) -> Result<Vec<(F, F)>, Self::Error>;

    /// `values[i] = values[2i] + challenge * values[2i+1]`, halving every slot.
    fn fold(&mut self, challenge: F) -> Result<(), Self::Error>;

    /// Returns every still-resident slot whose length has fallen to `threshold`
    /// or below, retiring it so later calls skip it.
    ///
    /// A retired slot contributes zero to [`Self::weighted_sums`] and
    /// [`Self::even_odd_sums`] and is ignored by [`Self::fold`], because the
    /// prover has taken its values back and folds them itself.
    fn retire_below(&mut self, threshold: usize) -> Result<Vec<Option<Vec<F>>>, Self::Error>;
}

/// Commitment-first Fiat--Shamir driver for a hiding Packed EO reduction.
///
/// The driver receives each scalar only on the prover side. It must commit to
/// the ordered scalars before returning the challenge that folds them. The
/// verifier reconstructs the same challenges from the commitments, so none of
/// these values need to appear in the public proof.
pub trait PackedEoChallengeTranscript<F> {
    fn packed_challenge(&mut self, positive: &[F], negative: &[F]) -> Result<F, String>;

    fn binary_challenge(&mut self, round: usize, iota: F, rho: F) -> Result<F, String>;

    fn bind_reduced(&mut self, a_reduced: F, b_reduced: F) -> Result<(), String>;
}

/// Shortest reduced vector worth handing to an accelerator.
const ACCELERATED_MINIMUM_ENTRIES: usize = 1 << 16;

/// Length at which a reduced vector goes back to the CPU.
///
/// Below this the rounds cost less than the launches they would need, and
/// finishing on the CPU also keeps the singleton merges in one place.
const ACCELERATED_RETIRE_ENTRIES: usize = 1 << 12;

impl<F> TensorBasisVector<F> {
    pub fn new(layout: &BvaLayout, buckets: Vec<TbvBucket<F>>) -> Result<Self, BvaError> {
        if buckets.len() != layout.bucket_sizes.len() {
            return Err(BvaError::BucketCount {
                expected: layout.bucket_sizes.len(),
                actual: buckets.len(),
            });
        }
        for (bucket_index, (&bucket_size, bucket)) in
            layout.bucket_sizes.iter().zip(&buckets).enumerate()
        {
            let expected = bucket_size.ilog2() as usize;
            for term in &bucket.terms {
                if term.factors.len() != expected {
                    return Err(BvaError::ChallengeCount {
                        bucket: bucket_index,
                        expected,
                        actual: term.factors.len(),
                    });
                }
            }
        }
        Ok(Self {
            layout: layout.clone(),
            buckets,
        })
    }

    pub fn layout(&self) -> &BvaLayout {
        &self.layout
    }
}

impl<F: Field> TensorBasisVector<F> {
    /// Builds the tensor coefficients induced by low-to-high EO challenges.
    pub fn global_tensor(layout: &BvaLayout, challenges: &[F]) -> Result<Self, BvaError> {
        let expected = layout.logical_len.ilog2() as usize;
        if challenges.len() != expected {
            return Err(BvaError::FoldChallengeCount {
                expected,
                actual: challenges.len(),
            });
        }
        let offsets = layout.bucket_offsets();
        let buckets = layout
            .bucket_sizes
            .iter()
            .zip(offsets)
            .map(|(&size, offset)| {
                let interior_log = size.ilog2() as usize;
                let mut eta = F::one();
                for (bit, challenge) in challenges.iter().enumerate().skip(interior_log) {
                    if (offset >> bit) & 1 == 1 {
                        eta *= challenge;
                    }
                }
                TbvBucket::from_factor_terms(vec![(
                    eta,
                    challenges[..interior_log]
                        .iter()
                        .map(|challenge| (F::one(), *challenge))
                        .collect(),
                )])
            })
            .collect();
        Self::new(layout, buckets)
    }

    pub fn physical_coefficient_at(
        &self,
        vector_index: usize,
        entry_index: usize,
    ) -> Result<F, BvaError> {
        let Some(&bucket_index) = self.layout.vector_to_bucket.get(vector_index) else {
            return Err(BvaError::VectorIndex);
        };
        if entry_index >= self.layout.vector_lengths[vector_index] {
            return Err(BvaError::VectorLength);
        }
        Ok(self.bucket_coefficient_at(bucket_index, entry_index))
    }

    fn bucket_coefficient_at(&self, bucket_index: usize, local_index: usize) -> F {
        self.buckets[bucket_index]
            .terms
            .iter()
            .fold(F::zero(), |sum, term| {
                sum + term.factors.iter().enumerate().fold(
                    term.eta,
                    |product, (bit, (left, right))| {
                        product
                            * if (local_index >> bit) & 1 == 0 {
                                *left
                            } else {
                                *right
                            }
                    },
                )
            })
    }

    fn logical_coefficient_at(&self, offsets: &[usize], flat_index: usize) -> F {
        if flat_index >= self.layout.active_len() {
            return F::zero();
        }
        let bucket_index = offsets.partition_point(|offset| *offset <= flat_index) - 1;
        self.bucket_coefficient_at(bucket_index, flat_index - offsets[bucket_index])
    }

    pub fn fold_to_scalar(&self, challenges: &[F]) -> Result<F, BvaError> {
        let expected = self.layout.logical_len.ilog2() as usize;
        if challenges.len() != expected {
            return Err(BvaError::FoldChallengeCount {
                expected,
                actual: challenges.len(),
            });
        }
        let mut buckets = self
            .layout
            .bucket_sizes
            .iter()
            .copied()
            .zip(self.buckets.clone())
            .collect::<Vec<_>>();
        for &challenge in challenges {
            let singleton_start = buckets
                .iter()
                .position(|(size, _)| *size == 1)
                .unwrap_or(buckets.len());
            let singleton_count = buckets.len() - singleton_start;
            let mut folded = Vec::with_capacity(singleton_start + singleton_count.div_ceil(2));
            for (size, basis) in buckets.drain(..singleton_start) {
                folded.push((size / 2, basis.fold_interior_owned(challenge)));
            }
            let singletons = buckets;
            let mut pairs = singletons.chunks_exact(2);
            for pair in &mut pairs {
                folded.push((
                    1,
                    TbvBucket::from_factor_terms(vec![(
                        pair[0].1.reduced_scalar() + challenge * pair[1].1.reduced_scalar(),
                        Vec::new(),
                    )]),
                ));
            }
            if let Some(last) = pairs.remainder().first() {
                folded.push(last.clone());
            }
            buckets = folded;
        }
        if buckets.len() != 1 || buckets[0].0 != 1 {
            return Err(BvaError::MissingFinalValue);
        }
        Ok(buckets
            .pop()
            .expect("checked final bucket")
            .1
            .reduced_scalar())
    }
}

impl<F: Clone> TensorBasisVector<F> {
    /// Describes the lane projections the packed EO cross terms read from the
    /// witness, one entry per bucket.
    ///
    /// Buckets narrower than `stride` share a packed row and take a different
    /// path that also needs cross-bucket terms, so they report `None` and stay
    /// on the CPU.
    pub fn packed_lane_requests(&self, stride: usize) -> Vec<Option<PackedLaneRequest<F>>> {
        let stride_log = stride.ilog2() as usize;
        let offsets = self.layout.bucket_offsets();
        self.layout
            .bucket_sizes
            .iter()
            .zip(offsets)
            .zip(&self.buckets)
            .map(|((&cover, logical_offset), bucket)| {
                if cover < stride {
                    return None;
                }
                Some(PackedLaneRequest {
                    logical_offset,
                    cover,
                    term_row_factors: bucket
                        .terms
                        .iter()
                        .map(|term| term.factors[stride_log..].to_vec())
                        .collect(),
                })
            })
            .collect()
    }
}

impl<F: PrimeField> TensorBasisVector<F> {
    /// Computes the witness inner product using the native [`ShortInt`] entry
    /// type selected by `Entry`.
    pub fn inner_product_streaming<Entry, S>(
        &self,
        source: &mut S,
    ) -> Result<F, StreamingEoError<S::Error>>
    where
        Entry: BvaInteger,
        S: BvaSource<Entry>,
    {
        self.inner_product_integer_streaming::<Entry, S>(source)
    }

    /// Computes the physical i8 witness inner product without expanding cover
    /// zeros or evaluating one tensor coefficient at a time.
    pub fn inner_product_i8_streaming<S: BvaI8Source>(
        &self,
        source: &mut S,
    ) -> Result<F, StreamingEoError<S::Error>> {
        self.inner_product_streaming::<i8, S>(source)
    }

    /// Computes the physical i16 witness inner product without widening the
    /// stored BVA to a field vector.
    pub fn inner_product_i16_streaming<S: BvaI16Source>(
        &self,
        source: &mut S,
    ) -> Result<F, StreamingEoError<S::Error>> {
        self.inner_product_streaming::<i16, S>(source)
    }

    fn inner_product_integer_streaming<Entry, S>(
        &self,
        source: &mut S,
    ) -> Result<F, StreamingEoError<S::Error>>
    where
        Entry: BvaInteger,
        S: BvaSource<Entry>,
    {
        let layout = source.layout().clone();
        if self.layout != layout {
            return Err(BvaError::LayoutMismatch.into());
        }
        let geometries = source_geometries::<Entry, S>(source)?;
        if let Some(vectors) = source.indexed_vectors() {
            if vectors.len() != layout.vector_lengths.len() {
                return Err(BvaError::MissingVector.into());
            }
            let mut bucket_to_vector = vec![usize::MAX; layout.bucket_sizes.len()];
            for (vector_index, &bucket_index) in layout.vector_to_bucket.iter().enumerate() {
                if bucket_index >= bucket_to_vector.len()
                    || bucket_to_vector[bucket_index] != usize::MAX
                {
                    return Err(BvaError::VectorIndex.into());
                }
                if vectors[vector_index].len() != geometries[vector_index].physical_len() {
                    return Err(BvaError::VectorLength.into());
                }
                bucket_to_vector[bucket_index] = vector_index;
            }
            if bucket_to_vector.contains(&usize::MAX) {
                return Err(BvaError::MissingVector.into());
            }
            let task_count = eo_strided_task_count(layout.bucket_sizes.len());
            return Ok((0..task_count)
                .into_par_iter()
                .map(|task| {
                    let mut result = F::zero();
                    for bucket_index in (task..layout.bucket_sizes.len()).step_by(task_count) {
                        let vector_index = bucket_to_vector[bucket_index];
                        for term in &self.buckets[bucket_index].terms {
                            let (projected, _) = tensor_project_integer_geometry(
                                vectors[vector_index],
                                geometries[vector_index],
                                &term.factors,
                            );
                            result += term.eta * projected;
                        }
                    }
                    result
                })
                .collect::<Vec<_>>()
                .into_iter()
                .sum());
        }
        let mut visited = vec![false; layout.vector_lengths.len()];
        let mut result = F::zero();
        let mut bva_error = None;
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
                for term in &self.buckets[bucket_index].terms {
                    let (projected, _) =
                        tensor_project_integer_geometry(values, geometry, &term.factors);
                    result += term.eta * projected;
                }
            })
            .map_err(StreamingEoError::Source)?;
        if let Some(error) = bva_error {
            return Err(error.into());
        }
        if visited.iter().any(|was_visited| !was_visited) {
            return Err(BvaError::MissingVector.into());
        }
        Ok(result)
    }
}

impl<F: PrimeField + Absorb> TensorBasisVector<F> {
    /// Binds the exact compact BVA layout and tensor terms to an outer
    /// transcript without expanding logical coefficients or implicit zeros.
    pub fn absorb_transcript(&self, transcript: &mut FiatShamir<F>) {
        transcript.push(&0x5442_5654_5241_4e53_u64);
        transcript.push(&(self.layout.logical_len as u64));
        transcript.push(&(self.layout.vector_lengths.len() as u64));
        let offsets = self.layout.bucket_offsets();
        for vector_index in 0..self.layout.vector_lengths.len() {
            let bucket_index = self.layout.vector_to_bucket[vector_index];
            transcript.push(&(self.layout.vector_lengths[vector_index] as u64));
            transcript.push(&(offsets[bucket_index] as u64));
        }
        transcript.push(&(self.buckets.len() as u64));
        for bucket in &self.buckets {
            transcript.push(&(bucket.terms.len() as u64));
            for term in &bucket.terms {
                transcript.push(&term.eta);
                transcript.push(&(term.factors.len() as u64));
                for (left, right) in &term.factors {
                    transcript.push(left);
                    transcript.push(right);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PaddingWorkCounters {
    pub materialized_padding_entries: u64,
    pub padding_ip_field_ops: u64,
    pub padding_fold_field_ops: u64,
    pub real_ip_field_ops: u64,
    pub real_fold_field_ops: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StreamingEoProfile {
    pub source_passes: usize,
    pub physical_entries_per_pass: usize,
    pub total_visited_entries: usize,
    pub maximum_live_vector_entries: usize,
    pub materialized_padding_entries: usize,
    pub padding_field_operations: u64,
    pub timings: StreamingEoTimings,
}

/// Wall-clock split of the packed EO prover stages.
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamingEoTimings {
    /// First witness pass, producing the packed cross terms.
    pub packed_cross_terms_seconds: f64,
    /// Second witness pass, folding `stride` bytes into one field element.
    pub first_fold_seconds: f64,
    /// Consistency check on the reduced vector.
    pub reduced_check_seconds: f64,
    /// Cross terms computed by the later binary LiteBullet rounds.
    pub binary_cross_terms_seconds: f64,
    /// Fiat--Shamir challenge derivation in the later binary rounds.
    pub binary_challenge_seconds: f64,
    /// In-place witness and basis folds in the later binary rounds.
    pub binary_fold_seconds: f64,
}

impl StreamingEoTimings {
    /// Aggregate time for all work inside the later binary rounds.
    pub fn binary_rounds_seconds(&self) -> f64 {
        self.binary_cross_terms_seconds + self.binary_challenge_seconds + self.binary_fold_seconds
    }

    /// Sum of the mutually exclusive timed Packed EO stages.
    pub fn accounted_seconds(&self) -> f64 {
        self.packed_cross_terms_seconds
            + self.first_fold_seconds
            + self.reduced_check_seconds
            + self.binary_rounds_seconds()
    }
}

// Timings vary run to run, so equality compares only the deterministic
// counters that the thread-count determinism tests care about.
impl PartialEq for StreamingEoProfile {
    fn eq(&self, other: &Self) -> bool {
        self.source_passes == other.source_passes
            && self.physical_entries_per_pass == other.physical_entries_per_pass
            && self.total_visited_entries == other.total_visited_entries
            && self.maximum_live_vector_entries == other.maximum_live_vector_entries
            && self.materialized_padding_entries == other.materialized_padding_entries
            && self.padding_field_operations == other.padding_field_operations
    }
}

impl Eq for StreamingEoProfile {}

#[derive(Debug)]
pub enum StreamingEoError<SourceError> {
    Bva(BvaError),
    Source(SourceError),
    Accelerator(String),
    ChallengeTranscript(String),
}

impl<SourceError> From<BvaError> for StreamingEoError<SourceError> {
    fn from(error: BvaError) -> Self {
        Self::Bva(error)
    }
}

impl<SourceError: Display> Display for StreamingEoError<SourceError> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bva(error) => Display::fmt(error, formatter),
            Self::Source(error) => Display::fmt(error, formatter),
            Self::Accelerator(message) => write!(formatter, "accelerator: {message}"),
            Self::ChallengeTranscript(message) => {
                write!(formatter, "challenge transcript: {message}")
            }
        }
    }
}

impl<SourceError> std::error::Error for StreamingEoError<SourceError> where
    SourceError: std::error::Error + 'static
{
}

/// Packed EO-LiteBullet for a native short-width witness and a public TBV.
#[derive(Clone, Debug, Eq, PartialEq, CanonicalDeserialize, CanonicalSerialize)]
pub struct PackedEoLiteBulletProof<F: PrimeField> {
    pub packing_stride: usize,
    pub packed_positive: Vec<F>,
    pub packed_negative: Vec<F>,
    pub binary_rounds: Vec<(F, F)>,
    pub a_reduced: F,
    pub b_reduced: F,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EoLiteBulletVerification<F> {
    pub accepted: bool,
    pub challenges: Vec<F>,
    pub challenges_inv: Vec<F>,
}

#[derive(Debug)]
pub enum EoProofDecodeError {
    Serialization(SerializationError),
    InvalidLength,
    AllocationFailed,
    TrailingBytes,
}

impl Display for EoProofDecodeError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Serialization(error) => Display::fmt(error, formatter),
            Self::InvalidLength => write!(formatter, "EO proof contains an invalid vector length"),
            Self::AllocationFailed => write!(formatter, "EO proof allocation failed"),
            Self::TrailingBytes => write!(formatter, "EO proof contains trailing bytes"),
        }
    }
}

impl std::error::Error for EoProofDecodeError {}

impl From<SerializationError> for EoProofDecodeError {
    fn from(error: SerializationError) -> Self {
        Self::Serialization(error)
    }
}

#[cfg(feature = "bench-bitwidth")]
pub mod bitwidth;

/// Returns twice the largest power-of-two packing ratio supported by the field.
pub fn packing_stride_for_bit_width<F: PrimeField>(
    logical_len: usize,
    bit_width: usize,
) -> Result<usize, BvaError> {
    packing_stride::<F>(logical_len, bit_width, 32, 2)
}

// Keep the production and component bit-width domains separate.
fn packing_stride<F: PrimeField>(
    logical_len: usize,
    bit_width: usize,
    max_bits: usize,
    min_ratio: usize,
) -> Result<usize, BvaError> {
    if bit_width == 0 || bit_width > max_bits {
        return Err(BvaError::InvalidBitWidth(bit_width));
    }
    if logical_len < 2 || !logical_len.is_power_of_two() {
        return Err(BvaError::InvalidPackingStride {
            stride: 0,
            logical_len,
        });
    }
    let field_storage_bits = (F::MODULUS_BIT_SIZE as usize).next_power_of_two();
    let ratio = field_storage_bits / bit_width;
    if ratio < min_ratio {
        return Err(BvaError::InvalidBitWidth(bit_width));
    }
    let base_stride = 1_usize << ratio.ilog2();
    let stride = base_stride
        .checked_mul(2)
        .ok_or(BvaError::InvalidBitWidth(bit_width))?;
    Ok(stride.min(logical_len))
}

fn validate_packing_stride(logical_len: usize, stride: usize) -> Result<(), BvaError> {
    if logical_len < 2
        || !logical_len.is_power_of_two()
        || stride < 2
        || !stride.is_power_of_two()
        || stride > logical_len
    {
        return Err(BvaError::InvalidPackingStride {
            stride,
            logical_len,
        });
    }
    Ok(())
}

#[inline]
fn i8_to_field<F: PrimeField>(value: i8) -> F {
    if value >= 0 {
        F::from(value as u64)
    } else {
        -F::from((-(value as i16)) as u64)
    }
}

fn tensor_coefficients<F: Field>(factors: &[(F, F)]) -> Vec<F> {
    let mut coefficients = vec![F::one()];
    for &(left, right) in factors {
        let old_len = coefficients.len();
        coefficients.resize(2 * old_len, F::zero());
        for index in (0..old_len).rev() {
            let coefficient = coefficients[index];
            coefficients[index] = coefficient * left;
            coefficients[index + old_len] = coefficient * right;
        }
    }
    coefficients
}

const SHORT_INTEGER_WINDOW_BITS: usize = 4;
const SHORT_INTEGER_WINDOW_SIZE: usize = 1 << SHORT_INTEGER_WINDOW_BITS;
const MAX_SHORT_INTEGER_WINDOWS: usize = 4;
const SHORT_INTEGER_LAZY_MIN_ROWS: usize = 32;
const SHORT_INTEGER_LAZY_BLOCK_ROWS: usize = 1 << 20;

/// Precomputes signed-short-integer multiples of one field coefficient.
///
/// The packed projection reuses one row coefficient across every lane. Four-bit
/// windows replace one field conversion and one full-width field multiplication
/// per non-zero lane with a small number of field additions.
fn short_integer_window_multiples<F: Field, Entry: BvaInteger>(
    coefficient: F,
) -> (
    [[F; SHORT_INTEGER_WINDOW_SIZE]; MAX_SHORT_INTEGER_WINDOWS],
    u64,
) {
    debug_assert!(Entry::BITS <= SHORT_INTEGER_WINDOW_BITS * MAX_SHORT_INTEGER_WINDOWS);
    let window_count = Entry::BITS.div_ceil(SHORT_INTEGER_WINDOW_BITS);
    let mut multiples = [[F::zero(); SHORT_INTEGER_WINDOW_SIZE]; MAX_SHORT_INTEGER_WINDOWS];
    let mut window_unit = coefficient;
    let mut operations = 0_u64;
    for (window, values) in multiples.iter_mut().enumerate().take(window_count) {
        values[1] = window_unit;
        for digit in 2..SHORT_INTEGER_WINDOW_SIZE {
            values[digit] = values[digit - 1] + window_unit;
            operations += 1;
        }
        if window + 1 < window_count {
            for _ in 0..SHORT_INTEGER_WINDOW_BITS {
                window_unit.double_in_place();
                operations += 1;
            }
        }
    }
    (multiples, operations)
}

#[inline]
fn add_short_integer_product<F: Field, Entry: BvaInteger>(
    accumulator: &mut F,
    value: Entry,
    multiples: &[[F; SHORT_INTEGER_WINDOW_SIZE]; MAX_SHORT_INTEGER_WINDOWS],
) -> u64 {
    let subtract = value.to_i32() < 0;
    let mut magnitude = value.unsigned_abs_u64();
    let mut window = 0_usize;
    let mut operations = 0_u64;
    while magnitude != 0 {
        let digit = (magnitude & (SHORT_INTEGER_WINDOW_SIZE as u64 - 1)) as usize;
        if digit != 0 {
            if subtract {
                *accumulator -= multiples[window][digit];
            } else {
                *accumulator += multiples[window][digit];
            }
            operations += 1;
        }
        magnitude >>= SHORT_INTEGER_WINDOW_BITS;
        window += 1;
    }
    operations
}

fn project_short_integer_rows_window<F: Field, Entry: BvaInteger>(
    values: &[Entry],
    geometry: BvaI8Geometry,
    row_coefficients: &[F],
    stride: usize,
) -> (Vec<F>, u64) {
    let mut computed = vec![F::zero(); stride];
    let mut operations = 0_u64;
    for (row, &coefficient) in row_coefficients.iter().enumerate() {
        let mut multiples = None;
        for (lane, projection) in computed.iter_mut().enumerate() {
            let logical_index = row * stride + lane;
            let Some(physical_index) = geometry.physical_index(logical_index) else {
                continue;
            };
            let value = values[physical_index];
            if value.is_zero() {
                continue;
            }
            if multiples.is_none() {
                let (row_multiples, row_operations) =
                    short_integer_window_multiples::<F, Entry>(coefficient);
                multiples = Some(row_multiples);
                operations += row_operations;
            }
            operations += add_short_integer_product(
                projection,
                value,
                multiples
                    .as_ref()
                    .expect("a non-zero row initializes short multiples"),
            );
        }
    }
    (computed, operations)
}

fn project_short_integer_rows_lazy<F: PrimeField, Entry: BvaInteger>(
    values: &[Entry],
    geometry: BvaI8Geometry,
    row_coefficients: &[F],
    stride: usize,
) -> (Vec<F>, u64) {
    let limb_count = F::zero().into_bigint().as_ref().len();
    let mut computed = vec![F::zero(); stride];
    let mut accumulated = vec![0_i128; stride * limb_count];
    let mut bytes = Vec::with_capacity((limb_count + 1) * 8);
    let mut normalized = Vec::with_capacity(limb_count + 1);
    let mut operations = 0_u64;
    let reduction_radix = short_integer_reduction_radix::<F>();

    for block_start in (0..row_coefficients.len()).step_by(SHORT_INTEGER_LAZY_BLOCK_ROWS) {
        let block_end = block_start
            .saturating_add(SHORT_INTEGER_LAZY_BLOCK_ROWS)
            .min(row_coefficients.len());
        accumulated.fill(0);
        for (local_row, &coefficient) in row_coefficients[block_start..block_end].iter().enumerate()
        {
            let row = block_start + local_row;
            let coefficient = coefficient.into_bigint();
            let coefficient_limbs = coefficient.as_ref();
            operations += 1;
            for lane in 0..stride {
                let logical_index = row * stride + lane;
                let Some(physical_index) = geometry.physical_index(logical_index) else {
                    continue;
                };
                let value = values[physical_index];
                if value.is_zero() {
                    continue;
                }
                let start = lane * limb_count;
                accumulate_signed_short_integer_limbs(
                    &mut accumulated[start..start + limb_count],
                    coefficient_limbs,
                    value.to_i32(),
                );
            }
        }
        for lane in 0..stride {
            let start = lane * limb_count;
            let end = start + limb_count;
            computed[lane] += signed_accumulated_limbs_to_field::<F>(
                &accumulated[start..end],
                &mut normalized,
                &mut bytes,
                reduction_radix,
            );
            operations += 2;
        }
    }
    (computed, operations)
}

#[inline]
fn accumulate_signed_short_integer_limbs(
    accumulator: &mut [i128],
    coefficient_limbs: &[u64],
    value: i32,
) {
    let negative = value < 0;
    let magnitude = u128::from(value.unsigned_abs());
    for (accumulator, &limb) in accumulator.iter_mut().zip(coefficient_limbs) {
        let product = (u128::from(limb) * magnitude) as i128;
        if negative {
            *accumulator -= product;
        } else {
            *accumulator += product;
        }
    }
}

fn normalize_signed_accumulated_limbs(accumulated: &[i128], normalized: &mut Vec<u64>) -> bool {
    normalized.clear();
    let radix = 1_i128 << 64;
    let mut carry = 0_i128;
    for &limb in accumulated {
        let value = limb
            .checked_add(carry)
            .expect("lazy short-integer accumulator stays within its block bound");
        normalized.push(value.rem_euclid(radix) as u64);
        carry = value.div_euclid(radix);
    }
    let negative = carry < 0;
    if negative {
        let mut add_one = true;
        for limb in normalized.iter_mut() {
            let (value, carry_out) = (!*limb).overflowing_add(u64::from(add_one));
            *limb = value;
            add_one = carry_out;
        }
        let mut high = carry
            .checked_neg()
            .expect("lazy short-integer carry is not i128::MIN")
            - 1
            + i128::from(add_one);
        while high != 0 {
            normalized.push(high as u64);
            high >>= 64;
        }
    } else {
        while carry != 0 {
            normalized.push(carry as u64);
            carry >>= 64;
        }
    }
    while normalized.last() == Some(&0) {
        normalized.pop();
    }
    negative
}

fn signed_accumulated_limbs_to_field<F: PrimeField>(
    accumulated: &[i128],
    normalized: &mut Vec<u64>,
    bytes: &mut Vec<u8>,
    reduction_radix: F,
) -> F {
    let negative = normalize_signed_accumulated_limbs(accumulated, normalized);
    if normalized.is_empty() {
        return F::zero();
    }
    bytes.clear();
    for &limb in normalized.iter() {
        bytes.extend_from_slice(&limb.to_le_bytes());
    }
    let magnitude = short_integer_bytes_to_field(bytes, reduction_radix);
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

#[inline]
fn short_integer_reduction_direct_bytes<F: PrimeField>() -> usize {
    (((F::MODULUS_BIT_SIZE + 7) / 8) as usize).saturating_sub(1)
}

fn short_integer_reduction_radix<F: PrimeField>() -> F {
    let direct_bytes = short_integer_reduction_direct_bytes::<F>();
    F::from(2_u64).pow([(8 * direct_bytes) as u64])
}

/// Reduce a short-integer accumulation using one high-word field multiply.
///
/// Arkworks' generic byte reduction consumes every byte above the directly
/// convertible prefix with a separate field multiplication. Packed EO
/// accumulators have at most one extra `u64` above that prefix, so parsing the
/// entire high word at once avoids repeated full-width multiplication.
fn short_integer_bytes_to_field<F: PrimeField>(bytes: &[u8], reduction_radix: F) -> F {
    let direct_bytes = short_integer_reduction_direct_bytes::<F>();
    if bytes.len() <= direct_bytes {
        return F::from_le_bytes_mod_order(bytes);
    }
    let (low_bytes, high_bytes) = bytes.split_at(direct_bytes);
    if high_bytes.len() > size_of::<u64>() {
        return F::from_le_bytes_mod_order(bytes);
    }
    let mut high_word_bytes = [0_u8; size_of::<u64>()];
    high_word_bytes[..high_bytes.len()].copy_from_slice(high_bytes);
    let high_word = u64::from_le_bytes(high_word_bytes);
    F::from_le_bytes_mod_order(low_bytes) + F::from(high_word) * reduction_radix
}

fn source_geometries<Entry, Source>(source: &Source) -> Result<Vec<BvaI8Geometry>, BvaError>
where
    Entry: BvaInteger,
    Source: BvaSource<Entry>,
{
    let layout = source.layout();
    (0..layout.vector_lengths.len())
        .map(|vector_index| {
            let geometry = source
                .vector_geometry(vector_index)
                .ok_or(BvaError::VectorGeometry)?;
            let bucket_index = *layout
                .vector_to_bucket
                .get(vector_index)
                .ok_or(BvaError::VectorIndex)?;
            if geometry.logical_len() != layout.bucket_sizes[bucket_index] {
                return Err(BvaError::VectorGeometry);
            }
            Ok(geometry)
        })
        .collect()
}

fn tensor_project_integer_geometry<F: PrimeField, Entry: BvaInteger>(
    values: &[Entry],
    geometry: BvaI8Geometry,
    factors: &[(F, F)],
) -> (F, u64) {
    debug_assert_eq!(values.len(), geometry.physical_len());
    debug_assert_eq!(1_usize << factors.len(), geometry.logical_len());
    if geometry.logical_rows() == 1 {
        return tensor_project_integer_prefix_strided(values, 0, 1, values.len(), factors);
    }

    let col_log = geometry.logical_cols().ilog2() as usize;
    let col_coefficients = tensor_coefficients(&factors[..col_log]);
    let row_coefficients = tensor_coefficients(&factors[col_log..]);
    values
        .chunks(geometry.physical_cols())
        .zip(&row_coefficients)
        .map(|(row, &row_coefficient)| {
            let mut projected = F::zero();
            let mut operations = 0_u64;
            for (&value, &col_coefficient) in row.iter().zip(&col_coefficients) {
                if value.is_zero() {
                    continue;
                }
                projected += value.to_field::<F>() * col_coefficient;
                operations += 2;
            }
            (projected * row_coefficient, operations + 1)
        })
        .fold((F::zero(), 0_u64), |left, right| {
            (left.0 + right.0, left.1 + right.1 + 1)
        })
}

fn tensor_project_integer_prefix_strided<F: PrimeField, Entry: BvaInteger>(
    values: &[Entry],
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
        return (values[start].to_field(), 0);
    }

    let high_bit = factors.len() - 1;
    let half = 1_usize << high_bit;
    let left_len = physical_len.min(half);
    let right_len = physical_len.saturating_sub(half);
    let (left, left_operations) = tensor_project_integer_prefix_strided(
        values,
        start,
        stride,
        left_len,
        &factors[..high_bit],
    );
    let (right, right_operations) = tensor_project_integer_prefix_strided(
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

fn packed_integer_cross_terms<F: PrimeField, Entry: BvaInteger>(
    values: &[Entry],
    geometry: BvaI8Geometry,
    bucket_index: usize,
    logical_offset: usize,
    offsets: &[usize],
    tbv: &TensorBasisVector<F>,
    stride: usize,
    supplied_lanes: Option<&[Vec<F>]>,
) -> (Vec<F>, Vec<F>, F, u64) {
    let bucket_size = tbv.layout.bucket_sizes[bucket_index];
    if bucket_size >= stride {
        debug_assert_eq!(logical_offset % stride, 0);
        let stride_log = stride.ilog2() as usize;
        let mut positive = vec![F::zero(); stride - 1];
        let mut negative = vec![F::zero(); stride - 1];
        let mut trace = F::zero();
        let mut operations = 0_u64;

        for (term_index, term) in tbv.buckets[bucket_index].terms.iter().enumerate() {
            let (lane_factors, row_factors) = term.factors.split_at(stride_log);
            let lane_coefficients = tensor_coefficients(lane_factors);
            debug_assert_eq!(lane_coefficients.len(), stride);
            let lane_projections = match supplied_lanes {
                Some(lanes) => lanes[term_index].clone(),
                None => {
                    let row_coefficients = tensor_coefficients(row_factors);
                    let (computed, projection_operations) = if row_coefficients.len()
                        >= SHORT_INTEGER_LAZY_MIN_ROWS
                    {
                        project_short_integer_rows_lazy(values, geometry, &row_coefficients, stride)
                    } else {
                        project_short_integer_rows_window(
                            values,
                            geometry,
                            &row_coefficients,
                            stride,
                        )
                    };
                    operations += projection_operations;
                    computed
                }
            };

            for lane in 0..stride {
                trace += term.eta * lane_projections[lane] * lane_coefficients[lane];
                operations += 3;
            }
            for distance in 1..stride {
                let mut positive_sum = F::zero();
                let mut negative_sum = F::zero();
                for lane in 0..stride - distance {
                    positive_sum += lane_projections[lane] * lane_coefficients[lane + distance];
                    negative_sum += lane_projections[lane + distance] * lane_coefficients[lane];
                    operations += 4;
                }
                positive[distance - 1] += term.eta * positive_sum;
                negative[distance - 1] += term.eta * negative_sum;
                operations += 4;
            }
        }
        return (positive, negative, trace, operations);
    }

    // Buckets smaller than one packed row may share that row. This exact
    // fallback includes cross-bucket terms while remaining O(I * stride^2).
    let vector_end = logical_offset + geometry.logical_len();
    let first_row = logical_offset / stride;
    let row_count = vector_end.div_ceil(stride) - first_row;
    let mut positive = vec![F::zero(); stride - 1];
    let mut negative = vec![F::zero(); stride - 1];
    let mut trace = F::zero();
    let mut operations = 0_u64;
    let mut coefficients = vec![F::zero(); stride];
    for row_index in 0..row_count {
        let row_start = (first_row + row_index) * stride;
        for (lane, coefficient) in coefficients.iter_mut().enumerate() {
            *coefficient = tbv.logical_coefficient_at(offsets, row_start + lane);
        }
        let entry_start = row_start.max(logical_offset);
        let entry_end = (row_start + stride).min(vector_end);
        for flat_index in entry_start..entry_end {
            let Some(physical_index) = geometry.physical_index(flat_index - logical_offset) else {
                continue;
            };
            let value = values[physical_index];
            if value.is_zero() {
                continue;
            }
            let left_value = value.to_field::<F>();
            let left_lane = flat_index - row_start;
            for (right_lane, &right_value) in coefficients.iter().enumerate() {
                if right_value.is_zero() {
                    continue;
                }
                let product = left_value * right_value;
                operations += 1;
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
    (positive, negative, trace, operations)
}

fn eo_strided_task_count(item_count: usize) -> usize {
    item_count.min(rayon::current_num_threads().max(1))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BvaError {
    EmptyAssembly,
    ZeroLengthVector,
    LengthOverflow,
    BucketCount {
        expected: usize,
        actual: usize,
    },
    ChallengeCount {
        bucket: usize,
        expected: usize,
        actual: usize,
    },
    FoldChallengeCount {
        expected: usize,
        actual: usize,
    },
    LayoutMismatch,
    ClaimMismatch,
    VectorIndex,
    DuplicateVector,
    MissingVector,
    VectorLength,
    VectorGeometry,
    InvalidBitWidth(usize),
    InvalidPackingStride {
        stride: usize,
        logical_len: usize,
    },
    ValueOutOfRange {
        value: i32,
        bit_width: usize,
    },
    ZeroChallenge,
    MissingFinalValue,
}

impl Display for BvaError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyAssembly => write!(formatter, "a BVA needs at least one vector"),
            Self::ZeroLengthVector => write!(formatter, "BVA vectors must be non-empty"),
            Self::LengthOverflow => write!(formatter, "BVA logical length overflowed usize"),
            Self::BucketCount { expected, actual } => write!(
                formatter,
                "TBV bucket count mismatch: expected {expected}, got {actual}"
            ),
            Self::ChallengeCount {
                bucket,
                expected,
                actual,
            } => write!(
                formatter,
                "TBV bucket {bucket} challenge count mismatch: expected {expected}, got {actual}"
            ),
            Self::FoldChallengeCount { expected, actual } => write!(
                formatter,
                "EO-fold challenge count mismatch: expected {expected}, got {actual}"
            ),
            Self::LayoutMismatch => write!(formatter, "BVA and TBV layouts do not match"),
            Self::ClaimMismatch => {
                write!(formatter, "claimed inner product does not match BVA/TBV")
            }
            Self::VectorIndex => write!(formatter, "BVA source emitted an invalid vector index"),
            Self::DuplicateVector => write!(formatter, "BVA source emitted a vector twice"),
            Self::MissingVector => write!(formatter, "BVA source omitted a physical vector"),
            Self::VectorLength => write!(formatter, "BVA source emitted an invalid vector length"),
            Self::VectorGeometry => {
                write!(
                    formatter,
                    "BVA source emitted an invalid compact vector geometry"
                )
            }
            Self::InvalidBitWidth(bit_width) => {
                write!(formatter, "invalid packed BVA bit width {bit_width}")
            }
            Self::InvalidPackingStride {
                stride,
                logical_len,
            } => write!(
                formatter,
                "invalid packed BVA stride {stride} for logical length {logical_len}"
            ),
            Self::ValueOutOfRange { value, bit_width } => write!(
                formatter,
                "value {value} does not fit the configured {bit_width}-bit magnitude"
            ),
            Self::ZeroChallenge => write!(formatter, "Fiat-Shamir produced a zero challenge"),
            Self::MissingFinalValue => write!(formatter, "EO-folding produced no final value"),
        }
    }
}

impl std::error::Error for BvaError {}

#[cfg(test)]
mod tests;
