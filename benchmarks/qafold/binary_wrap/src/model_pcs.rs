//! Composed relation for one native interleaved PCS opening.
//! The verifier supplies the expected PCS statement and trusted native setup.
use anyhow::{Context, Result, ensure};
use binius_core::{Word, constraint_system::ValueIndex};
use binius_frontend::{Circuit, CircuitBuilder, Wire, WitnessFiller};
use mikros_qafold::{
    ShortBaseField,
    qafold_short_pc::{ShortQaFoldParameters, ShortQaFoldSetupCommitments},
};
use serde::{Deserialize, Serialize};

use crate::{
    hashes::{self, Digest},
    interleaved::{self, InterleavedPrefix},
    model_decide::{self, DecideConfig, DecideProof},
    model_opening::{self, FieldShape, OpeningShape, OpeningWitness},
    model_wire::InterleavedWitness,
    pcs_algebra::Extension,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Statement {
    pub commitment: [u8; 32],
    pub point: Vec<[u8; 16]>,
    pub value: [u8; 16],
    pub context: Vec<u8>,
}

pub struct PcsCircuit {
    pub circuit: Circuit,
    field: FieldShape,
    commitment: RootWires,
    point: Vec<Extension>,
    value: Extension,
    context: Vec<Wire>,
    native: NativeWires,
}

pub(crate) struct RootWires {
    pub(crate) digest: [Wire; 4],
    pub(crate) root: Digest,
    salt: [Wire; 4],
}

impl RootWires {
    pub(crate) fn allocate(builder: &mut CircuitBuilder) -> Self {
        let digest = std::array::from_fn(|_| builder.add_inout());
        let root = allocate_root(builder);
        let salt = std::array::from_fn(|_| builder.add_witness());
        let computed = hashes::hiding_commitment(builder, &root, &salt);
        for (&wire, computed) in digest.iter().zip(hashes::quad_words(builder, &computed)) {
            builder.assert_eq("wrapped model PCS commitment", wire, computed);
        }
        Self { digest, root, salt }
    }

    pub(crate) fn fill(
        &self,
        filler: &mut WitnessFiller<'_>,
        root: &[u8; 32],
        salt: &[u8; 32],
    ) -> Result<()> {
        for (&wire, bytes) in self.root.iter().zip(root.chunks_exact(4)) {
            filler[wire] = Word::from_u64(u32::from_le_bytes(bytes.try_into()?).into());
        }
        filler.pack_bytes_le(&self.salt, salt);
        Ok(())
    }
}

pub(crate) struct NativeWires {
    field: FieldShape,
    prefix: InterleavedPrefix,
    opening: OpeningWitness,
    single_switch_root: Option<Digest>,
    decide: DecideProof,
}

impl PcsCircuit {
    pub fn public_witness<F: ShortBaseField>(
        &self,
        statement: &Statement,
    ) -> Result<WitnessFiller<'_>> {
        ensure!(F::MODULUS == self.field.modulus as u128, "wrong PCS field");
        ensure!(
            statement.point.len() == self.point.len()
                && statement.context.len() == self.context.len(),
            "wrong PCS statement dimensions"
        );
        let mut filler = self.circuit.new_witness_filler();
        for (index, &constant) in self
            .circuit
            .constraint_system()
            .constants
            .iter()
            .enumerate()
        {
            filler.value_vec_mut()[ValueIndex(index as u32)] = constant;
        }
        filler.pack_bytes_le(&self.commitment.digest, &statement.commitment);
        for (wires, encoded) in self.point.iter().zip(&statement.point) {
            self.field.fill(
                &mut filler,
                wires,
                F::from_canonical_bytes(encoded).context("noncanonical PCS point")?,
            );
        }
        self.field.fill(
            &mut filler,
            &self.value,
            F::from_canonical_bytes(&statement.value).context("noncanonical PCS value")?,
        );
        for (&wire, &byte) in self.context.iter().zip(&statement.context) {
            filler[wire] = Word::from_u64(byte.into());
        }
        Ok(filler)
    }

    pub fn fill<F: ShortBaseField<Extension = F>>(
        &self,
        statement: &Statement,
        root: &[u8; 32],
        salt: &[u8; 32],
        native: &InterleavedWitness<F>,
    ) -> Result<WitnessFiller<'_>> {
        ensure!(
            hiding_digest(root, salt) == statement.commitment,
            "opening root does not match the published commitment"
        );
        ensure!(
            F::from_canonical_bytes(&statement.value) == Some(native.claimed_value),
            "opening value does not match the PCS statement"
        );
        let mut filler = self.public_witness::<F>(statement)?;
        self.commitment.fill(&mut filler, root, salt)?;
        self.native.fill(&mut filler, native)?;
        self.circuit.populate_wire_witness(&mut filler)?;
        Ok(filler)
    }
}

impl NativeWires {
    pub(crate) fn fill<F: ShortBaseField<Extension = F>>(
        &self,
        filler: &mut WitnessFiller<'_>,
        native: &InterleavedWitness<F>,
    ) -> Result<()> {
        for (wires, fields) in [
            (&self.prefix.evaluations, &native.evaluations),
            (&self.prefix.positive, &native.positive),
            (&self.prefix.negative, &native.negative),
        ] {
            ensure!(
                wires.len() == fields.len(),
                "bad interleaved prefix dimensions"
            );
            for (wires, &value) in wires.iter().zip(fields) {
                self.field.fill(filler, wires, value);
            }
        }
        ensure!(
            self.prefix.rounds.len() == native.rounds.len(),
            "bad interleaved round count"
        );
        for (wires, &fields) in self.prefix.rounds.iter().zip(&native.rounds) {
            for (wires, value) in wires.iter().zip(fields) {
                self.field.fill(filler, wires, value);
            }
        }
        self.field
            .fill(filler, &self.prefix.final_value, native.final_value);
        ensure!(
            self.single_switch_root.is_some() == native.single_switch_root.is_some(),
            "opening does not match the pinned switch mode"
        );
        if let (Some(wires), Some(root)) = (&self.single_switch_root, &native.single_switch_root) {
            for (&wire, bytes) in wires.iter().zip(root.chunks_exact(4)) {
                filler[wire] = Word::from_u64(u32::from_le_bytes(bytes.try_into()?).into());
            }
        }
        self.opening.fill(filler, &native.opening)?;
        self.decide.fill(filler, &native.decide)?;
        Ok(())
    }
}

impl PcsCircuit {
    pub fn build<F: ShortBaseField<Extension = F>>(
        parameters: &ShortQaFoldParameters<F>,
        setup: &ShortQaFoldSetupCommitments<F>,
        context_len: usize,
    ) -> Result<Self> {
        let shape = OpeningShape::from_parameters(parameters)?;
        let field = shape.field;
        let top = shape.rounds.first().context("empty opening shape")?;
        let row_log = top.message_rows.ilog2() as usize;
        let logical_log = row_log + top.columns.ilog2() as usize + field.degree.ilog2() as usize;
        let mut builder = CircuitBuilder::new();
        let commitment = RootWires::allocate(&mut builder);
        let point = (0..logical_log)
            .map(|_| allocate_field(&builder, field))
            .collect::<Vec<_>>();
        let value = allocate_field(&builder, field);
        let context: Vec<_> = (0..context_len).map(|_| builder.add_inout()).collect();
        let byte_bound = builder.add_constant_64(256);
        for &byte in &context {
            builder.assert_true(
                "context byte is canonical",
                builder.icmp_ult(byte, byte_bound),
            );
        }
        let native = NativeWires::constrain(
            &mut builder,
            parameters,
            setup,
            &shape,
            &commitment.root,
            &context,
            &point,
            &value,
        )?;
        Ok(Self {
            circuit: builder.build(),
            field,
            commitment,
            point,
            value,
            context,
            native,
        })
    }
}

impl NativeWires {
    pub(crate) fn constrain<F: ShortBaseField<Extension = F>>(
        builder: &mut CircuitBuilder,
        parameters: &ShortQaFoldParameters<F>,
        setup: &ShortQaFoldSetupCommitments<F>,
        shape: &OpeningShape,
        root: &Digest,
        context: &[Wire],
        point: &[Extension],
        value: &Extension,
    ) -> Result<Self> {
        Self::constrain_with_mode(
            builder, parameters, setup, shape, root, context, point, value, false,
        )
    }

    pub(crate) fn constrain_with_mode<F: ShortBaseField<Extension = F>>(
        builder: &mut CircuitBuilder,
        parameters: &ShortQaFoldParameters<F>,
        setup: &ShortQaFoldSetupCommitments<F>,
        shape: &OpeningShape,
        root: &Digest,
        context: &[Wire],
        point: &[Extension],
        value: &Extension,
        single_switch: bool,
    ) -> Result<Self> {
        let field = shape.field;
        let top = shape.rounds.first().context("empty opening shape")?;
        let row_log = top.message_rows.ilog2() as usize;
        let decide_config = DecideConfig::from_parameters(parameters, setup)?;
        ensure!(
            !single_switch
                || ((2..=3).contains(&decide_config.codes.len())
                    && shape.rounds.len() == decide_config.codes.len()
                    && parameters.sequence.recursive_index() == 2
                    && decide_config.codes.iter().all(|code| code.index == 2)),
            "expected one or two merged switches with rate-1/2 codes"
        );
        let base_code = &parameters.sequence.codes()[0];
        let words = |length| {
            (0..length)
                .map(|_| field.alloc_private(builder))
                .collect::<Vec<_>>()
        };
        let prefix = InterleavedPrefix {
            evaluations: words(field.degree),
            positive: words(top.columns - 1),
            negative: words(top.columns - 1),
            rounds: (0..row_log)
                .map(|_| std::array::from_fn(|_| field.alloc_private(builder)))
                .collect(),
            final_value: field.alloc_private(builder),
        };
        let claim = interleaved::verify(
            builder,
            field.modulus,
            &parameters.parameter_digest,
            root,
            context,
            point,
            value,
            &prefix,
        )?;
        let single_switch_root = single_switch.then(|| allocate_root(builder));
        let (opening, pending, continuation) = model_opening::constrain_opening_with_switch(
            builder,
            shape,
            root,
            &claim.point,
            &claim.value,
            base_code,
            single_switch_root.map(|root| (root, decide_config.setup_digest)),
        )?;
        let decide = DecideProof::alloc_with_mode(builder, &decide_config, single_switch)?;
        model_decide::verify_decide_with_switch(
            builder,
            &decide_config,
            &pending,
            &decide,
            base_code,
            continuation,
        )?;
        Ok(Self {
            field,
            prefix,
            opening,
            single_switch_root,
            decide,
        })
    }
}

pub fn hiding_digest(root: &[u8; 32], salt: &[u8; 32]) -> [u8; 32] {
    use mikros_qafold::{ProtocolHash, Digest};
    let mut hash = ProtocolHash::new();
    for (label, value) in [
        (b"domain".as_slice(), hashes::COMMITMENT_DOMAIN),
        (b"root".as_slice(), root.as_slice()),
        (b"salt".as_slice(), salt.as_slice()),
    ] {
        hash.update((label.len() as u64).to_le_bytes());
        hash.update(label);
        hash.update((value.len() as u64).to_le_bytes());
        hash.update(value);
    }
    hash.finalize().into()
}

fn allocate_field(builder: &CircuitBuilder, field: FieldShape) -> Extension {
    let prime = crate::field::PrimeField::new(builder, field.modulus);
    (0..field.degree)
        .map(|_| {
            let wire = builder.add_inout();
            prime.constrain(wire);
            wire
        })
        .collect()
}

pub(crate) fn allocate_root(builder: &CircuitBuilder) -> Digest {
    let upper = builder.add_constant_64(1 << 32);
    std::array::from_fn(|_| {
        let wire = builder.add_witness();
        builder.assert_true(
            "native root word is canonical",
            builder.icmp_ult(wire, upper),
        );
        wire
    })
}
