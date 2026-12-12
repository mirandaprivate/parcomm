use binius_circuits::sha256::sha256_fixed;
use binius_core::{Word, constraint_system::ValueVec};
use binius_frontend::{Circuit, CircuitBuilder, Wire};
use sha2::{Digest, Sha256};

use crate::field;

pub const LANES: usize = 64;
pub type Digest32 = [u8; 32];
const DOMAIN: [u8; 4] = *b"PCR1";
const MODULUS: u64 = 65_521;
const WIDTH: usize = 16;
const LHS_BASE: u64 = MODULUS - 3;
const RHS_BASE: u64 = MODULUS - 5;
const ADDEND: u64 = 3;

pub struct Batch {
    operands: [[u64; WIDTH]; 5],
}

impl Batch {
    pub fn fixture(seed: &Digest32, index: usize) -> Self {
        let mut operands = [[0; WIDTH]; 5];
        for lane in 0..LANES {
            let mut hash = Sha256::new();
            hash.update(seed);
            hash.update((index as u64).to_be_bytes());
            hash.update([lane as u8]);
            let bytes = hash.finalize();
            let (lhs, rhs, addend) = (
                LHS_BASE | u64::from(bytes[0] & 1),
                RHS_BASE | u64::from(bytes[1] & 1),
                ADDEND,
            );
            let value = lhs * rhs + addend;
            let assigned = [lhs, rhs, addend, value % MODULUS, value / MODULUS];
            for (bits, value) in operands.iter_mut().zip(assigned) {
                for (position, column) in bits.iter_mut().enumerate() {
                    *column |= ((value >> position) & 1) << lane;
                }
            }
        }
        Self { operands }
    }

    pub fn end_state(&self, start: &Digest32) -> Digest32 {
        let mut hash = Sha256::new();
        hash.update(DOMAIN);
        hash.update(start);
        for value in [self.operands[0][0], self.operands[1][0]] {
            hash.update(value.to_be_bytes());
        }
        hash.finalize().into()
    }
}

pub fn digest_words(digest: &Digest32) -> [Word; 8] {
    std::array::from_fn(|index| {
        let start = 4 * index;
        Word::from_u64(u64::from(u32::from_be_bytes(
            digest[start..start + 4].try_into().unwrap(),
        )))
    })
}

pub struct Leaf {
    pub circuit: Circuit,
    start: [Wire; 8],
    end: [Wire; 8],
    selectors: [Wire; 2],
    outputs: [[Wire; WIDTH]; 2],
}

impl Leaf {
    pub fn new() -> Self {
        let builder = CircuitBuilder::new();
        let start = std::array::from_fn(|_| builder.add_inout());
        let end = std::array::from_fn(|_| builder.add_inout());
        let selectors = std::array::from_fn(|_| builder.add_witness());
        let outputs = std::array::from_fn(|_| std::array::from_fn(|_| builder.add_witness()));
        let constant = |value: u64| {
            std::array::from_fn(|bit| builder.add_constant_64(0u64.wrapping_sub(value >> bit & 1)))
        };
        let (mut lhs, mut rhs) = (constant(LHS_BASE), constant(RHS_BASE));
        lhs[0] = selectors[0];
        rhs[0] = selectors[1];
        let [result, quotient] = &outputs;
        field::constrain_mul_add(&builder, &lhs, &rhs, &constant(ADDEND), result, quotient);

        let mut message: Vec<_> = DOMAIN
            .chunks_exact(4)
            .map(|bytes| {
                builder.add_constant_64(u64::from(u32::from_be_bytes(bytes.try_into().unwrap())))
            })
            .collect();
        message.extend(start);
        let low = builder.add_constant_64(u64::from(u32::MAX));
        for column in selectors {
            message.extend([builder.shr(column, 32), builder.band(column, low)]);
        }
        let computed = sha256_fixed(&builder, &message, 4 * message.len());
        builder.assert_eq_v("committed batch transition", computed, end);
        Self {
            circuit: builder.build(),
            start,
            end,
            selectors,
            outputs,
        }
    }

    pub fn witness(
        &self,
        batch: &Batch,
        start: &Digest32,
        end: &Digest32,
    ) -> anyhow::Result<ValueVec> {
        let mut witness = self.circuit.new_witness_filler();
        for (wire, word) in self
            .start
            .into_iter()
            .zip(digest_words(start))
            .chain(self.end.into_iter().zip(digest_words(end)))
        {
            witness[wire] = word;
        }
        for (wire, value) in self
            .selectors
            .into_iter()
            .zip([batch.operands[0][0], batch.operands[1][0]])
            .chain(
                self.outputs
                    .iter()
                    .flatten()
                    .copied()
                    .zip(batch.operands[3..].iter().flatten().copied()),
            )
        {
            witness[wire] = Word::from_u64(value);
        }
        self.circuit.populate_wire_witness(&mut witness)?;
        Ok(witness.into_value_vec())
    }
}
