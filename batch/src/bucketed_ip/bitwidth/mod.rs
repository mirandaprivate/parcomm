//! Isolated implicit-eq component kernels, including the dense reference.
use super::packed_eo::{
    flat_eo_cross_inner_products, flat_eo_fold_pair_in_place, flat_inner_product,
};
use super::*;
use std::time::Instant;

pub fn packing_stride_for_bit_width<F: PrimeField>(
    logical_len: usize,
    bit_width: usize,
) -> Result<usize, BvaError> {
    packing_stride::<F>(logical_len, bit_width, F::MODULUS_BIT_SIZE as usize, 1)
}

include!("packed_eo_aware.inc.rs");
include!("packed_eo_eq.inc.rs");

#[cfg(test)]
mod tests {
    #[test]
    fn wide_inputs_are_component_only() {
        use ark_bn254::Fr;
        for (bits, stride) in [
            (4, 128),
            (8, 64),
            (16, 32),
            (32, 16),
            (64, 8),
            (128, 4),
            (254, 2),
        ] {
            assert_eq!(
                super::packing_stride_for_bit_width::<Fr>(256, bits).unwrap(),
                stride
            );
            let production = super::super::packing_stride_for_bit_width::<Fr>(256, bits);
            if bits <= 32 {
                assert_eq!(production.unwrap(), stride);
            } else {
                assert!(production.is_err());
            }
        }
    }
}
