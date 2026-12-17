// Compiled only in the disposable differential test, inside phase_2.
pub(crate) fn compare_padding<P: PackedField<Scalar = binius_field::Ghash128b>>() {
	use binius_alloc::GlobalAllocator;
	use binius_field::Ghash128b as F;
	use binius_math::FieldBuffer;

	let field = |i: usize| F::new((i as u128 + 1).wrapping_mul(0x9372be42fe18394b4bce078d113ebc87));
	let column = |log: usize, words: usize, seed: usize| {
		let packs = (0..(1usize << log.saturating_sub(P::LOG_WIDTH)))
			.map(|i| P::from_fn(|lane| {
				let j = i * P::WIDTH + lane;
				if j < words { field(seed + j) } else { F::ZERO }
			}))
			.collect::<Vec<_>>();
		FieldBuffer::new(log, packs)
	};
	let public = column(3, 5, 13);
	let public_weight = column(3, 5, 41);
	for n in [0usize, 1, 3, 4, 5, 7, 11, 32, 33, 63, 64] {
		let witness = || SegmentPair::<P, GlobalAllocator>::new(&public, column(6, n, 71));
		let monster = || SegmentPair::<P, GlobalAllocator>::new(&public_weight, column(6, n, 197));
		let active = n.div_ceil(P::WIDTH);
		let full = 64 / P::WIDTH;
		let gamma = field(288);
		assert_eq!(
			first_round_coeffs(&witness(), &monster(), gamma, active),
			first_round_coeffs(&witness(), &monster(), gamma, full),
		);
		for alpha in [F::ZERO, F::ONE, field(319)] {
			assert_eq!(witness().fold(alpha, active).as_ref(), witness().fold(alpha, full).as_ref());
			assert_eq!(monster().fold(alpha, active).as_ref(), monster().fold(alpha, full).as_ref());
		}
	}
}
