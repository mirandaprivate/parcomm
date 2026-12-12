//! Full version-3 ParComm relation with public layout and claims.
use anyhow::{Context, Result, ensure};
use binius_core::constraint_system::ValueIndex;
use binius_frontend::{Circuit, CircuitBuilder, WitnessFiller};
use mikros_qafold::{
    ShortBaseField, ShortQaFoldPC,
    qafold_short_pc::{ShortQaFoldParameters, ShortQaFoldSetupCommitments},
};
use rand08::{SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

use crate::{
    collection_eo::{self, EoProof},
    collection_transcript::Transcript,
    model_opening::{FieldShape, OpeningShape},
    model_pcs::{NativeWires, RootWires, hiding_digest},
    model_wire::{
        Claim, Commitment, Config, Geometry, MatrixShape, ModelField, OpeningWitness, make_buckets,
    },
    pcs_algebra::{Extension, PcsAlgebra},
};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicCommitment {
    pub field: ModelField,
    pub config: Config,
    pub shapes: Vec<MatrixShape>,
    pub parameter_digest: [u8; 32],
    pub digest: [u8; 32],
}

impl PublicCommitment {
    pub fn from_native(field: ModelField, native: &Commitment, salt: &[u8; 32]) -> Result<Self> {
        ensure!(
            native.version == 3 && native.roots.len() == 1,
            "expected one v3 native root"
        );
        Ok(Self {
            field,
            config: native.config.clone(),
            shapes: native.shapes.clone(),
            parameter_digest: native.parameter_digest,
            digest: hiding_digest(&native.roots[0], salt),
        })
    }

    pub fn geometry(&self, claims: &[Claim]) -> Result<Geometry> {
        Geometry::from_statement(&self.native_with_roots(vec![[0; 32]]), claims)
    }

    fn native_with_roots(&self, roots: Vec<[u8; 32]>) -> Commitment {
        Commitment {
            version: 3,
            config: self.config.clone(),
            shapes: self.shapes.clone(),
            parameter_digest: self.parameter_digest,
            roots,
        }
    }
}

pub struct CollectionCircuit {
    pub circuit: Circuit,
    field: FieldShape,
    commitment: RootWires,
    eo: EoProof,
    native_value: Extension,
    native: NativeWires,
}

impl CollectionCircuit {
    /// Reproduce the production parameter setup from the public geometry.
    pub fn prepare<F: ShortBaseField<Extension = F>>(
        public: &PublicCommitment,
        claims: &[Claim],
    ) -> Result<Self> {
        let g = public.geometry(claims)?;
        let (parameters, setup) = Self::parameters::<F>(public.field, &g)?;
        Self::build(public, claims, &parameters, &setup)
    }

    pub(crate) fn parameters<F: ShortBaseField<Extension = F>>(
        field: ModelField,
        g: &Geometry,
    ) -> Result<(ShortQaFoldParameters<F>, ShortQaFoldSetupCommitments<F>)> {
        let packing_log = field.lanes().ilog2() as usize;
        let pcs = ShortQaFoldPC::<F>::new_with_recursive_index(
            1 << (g.logical_log - packing_log),
            1 << g.interleave_log,
            2,
            2,
            g.rf_bits,
        )?
        .with_terminal_message_limit(1 << g.terminal_log)?;
        let (parameters, setup) = pcs.setup(&mut StdRng::from_seed([0x51; 32]))?;
        pcs.validate_setup_commitments(&parameters, &setup)?;
        Ok((parameters, setup))
    }

    pub fn public_witness(&self, commitment: &[u8; 32]) -> WitnessFiller<'_> {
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
        filler.pack_bytes_le(&self.commitment.digest, commitment);
        filler
    }

    pub fn fill<F: ShortBaseField<Extension = F>>(
        &self,
        public: &PublicCommitment,
        root: &[u8; 32],
        salt: &[u8; 32],
        witness: &OpeningWitness<F>,
    ) -> Result<WitnessFiller<'_>> {
        self.fill_with(&public.digest, root, salt, witness, |_| Ok(()))
    }

    pub fn fill_with<F: ShortBaseField<Extension = F>>(
        &self,
        digest: &[u8; 32],
        root: &[u8; 32],
        salt: &[u8; 32],
        witness: &OpeningWitness<F>,
        populate: impl FnOnce(&mut WitnessFiller<'_>) -> Result<()>,
    ) -> Result<WitnessFiller<'_>> {
        ensure!(
            F::MODULUS == self.field.modulus as u128,
            "wrong witness field"
        );
        ensure!(
            hiding_digest(root, salt) == *digest,
            "native root does not match the published commitment"
        );
        let mut filler = self.public_witness(digest);
        populate(&mut filler)?;
        self.commitment.fill(&mut filler, root, salt)?;
        for (wires, values) in [
            (&self.eo.positive, &witness.eo.positive),
            (&self.eo.negative, &witness.eo.negative),
        ] {
            ensure!(wires.len() == values.len(), "wrong packed EO dimensions");
            for (wires, &value) in wires.iter().zip(values) {
                self.field.fill(&mut filler, wires, value);
            }
        }
        ensure!(
            self.eo.rounds.len() == witness.eo.rounds.len(),
            "wrong EO round count"
        );
        for (wires, &round) in self.eo.rounds.iter().zip(&witness.eo.rounds) {
            for (wires, value) in wires.iter().zip(round) {
                self.field.fill(&mut filler, wires, value);
            }
        }
        self.field
            .fill(&mut filler, &self.eo.value, witness.eo.value);
        self.field
            .fill(&mut filler, &self.eo.query, witness.eo.query);
        self.field.fill(
            &mut filler,
            &self.native_value,
            witness.interleaved.claimed_value,
        );
        self.native.fill(&mut filler, &witness.interleaved)?;
        self.circuit.populate_wire_witness(&mut filler)?;
        Ok(filler)
    }

    pub fn build<F: ShortBaseField<Extension = F>>(
        public: &PublicCommitment,
        claims: &[Claim],
        parameters: &ShortQaFoldParameters<F>,
        setup: &ShortQaFoldSetupCommitments<F>,
    ) -> Result<Self> {
        let g = public.geometry(claims)?;
        ensure!(
            g.terminal_log > 0 && parameters.parameter_digest == public.parameter_digest,
            "collection does not match the pinned native parameters"
        );
        let shape = OpeningShape::from_parameters(parameters)?;
        let field = shape.field;
        let top = shape.rounds.first().context("empty native opening shape")?;
        ensure!(
            field.degree == public.field.lanes()
                && top.columns == 1 << g.interleave_log
                && top.message_rows * top.columns * field.degree == 1 << g.logical_log
                && g.rf_bits == parameters.security_bits
                && 1 << g.terminal_log == parameters.sequence.terminal_message_limit(),
            "collection dimensions differ from the trusted setup"
        );
        let mut builder = CircuitBuilder::new();
        let commitment = RootWires::allocate(&mut builder);
        let collection_json = serde_json::to_vec(&public.native_with_roots(Vec::new()))?;
        let collection_prefix = collection_json
            .strip_suffix(b"]}")
            .context("noncanonical statement serialization")?;
        let mut transcript = Transcript::new(&mut builder, field.modulus)?;
        transcript.initial(
            &mut builder,
            collection_prefix,
            &commitment.root,
            b"]}",
            &serde_json::to_vec(claims)?,
        );
        let batch: Vec<_> = (0..claims.len().next_power_of_two().ilog2())
            .map(|_| transcript.challenge(&mut builder, b"batch"))
            .collect();
        let padding: Vec<_> = (0..g.logical_log)
            .map(|_| transcript.challenge(&mut builder, b"padding-point"))
            .collect();
        let padding_mix = transcript.nonzero(&mut builder, b"padding-mix");
        let (active, buckets) = make_buckets(&public.shapes)?;
        let field_claims = compile_claims::<F>(&builder, field, claims)?;
        let query = collection_eo::compile(
            &builder,
            field.modulus,
            active,
            &buckets,
            &field_claims,
            &batch,
            &padding,
            &padding_mix,
        )?;
        Self::finish(
            builder,
            commitment,
            transcript,
            &g,
            parameters,
            setup,
            &shape,
            |_, _, _| Ok(query),
        )
    }

    /// Share all EO messages, the opening context, PCS and Decide checks.
    /// A private layout can evaluate its TBV directly at the fold challenges.
    pub(crate) fn finish<F: ShortBaseField<Extension = F>>(
        mut builder: CircuitBuilder,
        commitment: RootWires,
        mut transcript: Transcript,
        g: &Geometry,
        parameters: &ShortQaFoldParameters<F>,
        setup: &ShortQaFoldSetupCommitments<F>,
        shape: &OpeningShape,
        compile_query: impl FnOnce(
            &CircuitBuilder,
            &Extension,
            &[Extension],
        ) -> Result<collection_eo::Query>,
    ) -> Result<Self> {
        let field = shape.field;
        let cross_count = (1 << g.packed_log) - 1;
        let eo = EoProof {
            positive: (0..cross_count)
                .map(|_| field.alloc_private(&builder))
                .collect(),
            negative: (0..cross_count)
                .map(|_| field.alloc_private(&builder))
                .collect(),
            rounds: (g.packed_log..g.logical_log)
                .map(|_| std::array::from_fn(|_| field.alloc_private(&builder)))
                .collect(),
            value: field.alloc_private(&builder),
            query: field.alloc_private(&builder),
        };
        transcript.object(&mut builder, b"packed-positive", &eo.positive);
        transcript.object(&mut builder, b"packed-negative", &eo.negative);
        let packed = transcript.fold_challenge(&mut builder, g.packed_log);
        let binary = eo
            .rounds
            .iter()
            .map(|round| {
                transcript.object(&mut builder, b"binary-cross", round);
                transcript.fold_challenge(&mut builder, 1)
            })
            .collect::<Vec<_>>();
        let query = compile_query(&builder, &packed, &binary)?;
        let terminal = collection_eo::verify(
            &builder,
            field.modulus,
            g.logical_log,
            g.packed_log,
            &query,
            &eo,
            &packed,
            &binary,
        )?;
        transcript.scalar(&mut builder, b"terminal-value", &eo.value);
        transcript.scalar(&mut builder, b"terminal-query", &eo.query);
        let context = transcript.opening_context(&mut builder, 0);
        let native_value = field.alloc_private(&builder);
        let algebra = PcsAlgebra::new(&builder, field.modulus, field.degree, field.nonresidue);
        let scaled = algebra.mul(&native_value, &terminal.scale);
        algebra.assert_eq("PCS terminal scaling", &scaled, &terminal.value);
        let native = NativeWires::constrain_with_mode(
            &mut builder,
            parameters,
            setup,
            shape,
            &commitment.root,
            &context,
            &terminal.point_msb,
            &native_value,
            g.merged_switches != 0,
        )?;
        Ok(Self {
            circuit: builder.build(),
            field,
            commitment,
            eo,
            native_value,
            native,
        })
    }
}

fn compile_claims<F: ShortBaseField>(
    builder: &CircuitBuilder,
    field: FieldShape,
    claims: &[Claim],
) -> Result<Vec<collection_eo::Claim>> {
    let constant = |bytes: &[u8; 16]| -> Result<Extension> {
        F::from_canonical_bytes(bytes).context("noncanonical public evaluation")?;
        Ok(bytes
            .chunks_exact(field.limb_bytes)
            .map(|chunk| {
                let mut bytes = [0; 8];
                bytes[..chunk.len()].copy_from_slice(chunk);
                builder.add_constant_64(u64::from_le_bytes(bytes))
            })
            .collect())
    };
    claims
        .iter()
        .map(|claim| {
            Ok(collection_eo::Claim {
                row: claim.row.iter().map(constant).collect::<Result<_>>()?,
                col: claim.col.iter().map(constant).collect::<Result<_>>()?,
                value: constant(&claim.value)?,
            })
        })
        .collect()
}
