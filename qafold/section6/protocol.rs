//! Native, unblinded Section 6 protocol. Certificates, openings and raw
//! roots are private inputs for the Section 6 wrapper. Never send these as ZK.
//! This module uses a separate transcript from the v16 padding relation.
use super::*;
use crate::{
    section6_aux::{AuxData, AuxPcs},
    section6_shape::ShapeCertificate,
};
use rand::RngCore;

#[path = "logup.rs"]
mod logup;
#[path = "reduction.rs"]
mod reduction;
#[path = "shape_validity.rs"]
pub mod shape_validity;
#[path = "sumcheck.rs"]
pub(crate) mod sumcheck;
#[path = "tables.rs"]
mod tables;
pub use shape_validity::RegistrationOpening;
use tables::Schema;

type Root = [u8; 32];
const DOMAIN: &[u8] = b"ParComm/padded-projection/section6/v3";
const MAGIC: &[u8] = b"PCQA-S6\x03";

/// Two independent, private salts. Never derive them from the model.
#[derive(Clone, Serialize, Deserialize)]
pub struct Salts([Root; 2]);
impl Salts {
    pub fn random() -> Self {
        let mut out = Self([[0; 32]; 2]);
        for salt in &mut out.0 {
            rand::rngs::OsRng.fill_bytes(salt);
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prior {
    pub value_root: Root,
    pub shape_root: Root,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expected {
    pub points: Root,
    pub values: Root,
}

fn seal(label: &[u8], context: Root, salt: Root, root: Root) -> Root {
    let mut t = Transcript::new();
    t.bytes(b"mode", DOMAIN);
    t.bytes(b"context", &context);
    t.bytes(b"salt", &salt);
    t.bytes(label, &root);
    t.state()
}

/// The private model cache is validated once, before accepting any opening.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Certificate {
    shape: ShapeCertificate,
    aux_interleave_log: usize,
    salts: Salts,
    pub prior: Prior,
}

/// Serialized inner witness. The EO and auxiliary transcripts have separate
/// domains; the second branches from the first *after* the EO terminal.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Opening {
    salts: Salts,
    roots: [Root; 3],
    combined: Scalar,
    pub large: Proof,
    reduction: reduction::Reduction,
    pub small: Vec<u8>,
}

impl Opening {
    pub fn claim_salts(&self) -> &Salts {
        &self.salts
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = MAGIC.to_vec();
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_PROOF_BYTES)
            .serialize_into(&mut bytes, self)?;
        check(
            bytes.len() as u64 <= MAX_PROOF_BYTES,
            "oversized Section 6 opening",
        )?;
        Ok(bytes)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        check(
            bytes.starts_with(MAGIC) && bytes.len() as u64 <= MAX_PROOF_BYTES,
            "invalid Section 6 envelope",
        )?;
        Ok(bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_PROOF_BYTES)
            .reject_trailing_bytes()
            .deserialize(&bytes[MAGIC.len()..])?)
    }
}

pub struct Model {
    pp: Parameters,
    statement: Commitment,
    schema: Schema,
    aux: AuxPcs,
    shape: AuxData,
    capacity: HiddenCapacity,
    salts: Salts,
    aux_setup_seconds: f64,
    context: Root,
    prior: Prior,
}

impl Model {
    pub fn issue(
        pp: Parameters,
        cap: HiddenCapacity,
        statement: Commitment,
        salts: Salts,
    ) -> Result<(Self, Certificate)> {
        Self::issue_with_interleave(pp, cap, statement, salts, None)
    }
    pub fn issue_with_interleave(
        pp: Parameters,
        cap: HiddenCapacity,
        statement: Commitment,
        salts: Salts,
        aux_interleave_log: Option<usize>,
    ) -> Result<(Self, Certificate)> {
        pp.validate_statement(&statement)?;
        let shape = ShapeCertificate::issue(&pp.layout, cap, &statement)?;
        let model = Self::prepare(pp, cap, statement, &salts, aux_interleave_log)?;
        let cert = Certificate {
            shape,
            salts,
            prior: model.prior,
            aux_interleave_log: model.aux.interleave_log(),
        };
        Ok((model, cert))
    }
    pub fn restore(
        pp: Parameters,
        cap: HiddenCapacity,
        statement: Commitment,
        cert: Certificate,
    ) -> Result<Self> {
        pp.validate_statement(&statement)?;
        cert.shape.verify(&pp.layout, cap, &statement)?;
        let model = Self::prepare(
            pp,
            cap,
            statement,
            &cert.salts,
            Some(cert.aux_interleave_log),
        )?;
        check(
            model.prior == cert.prior,
            "shape certificate binding rejected",
        )?;
        Ok(model)
    }
    fn prepare(
        pp: Parameters,
        cap: HiddenCapacity,
        statement: Commitment,
        salts: &Salts,
        aux_interleave_log: Option<usize>,
    ) -> Result<Self> {
        check(
            pp.hidden
                .as_ref()
                .is_some_and(|h| h.slots == cap.slots && h.records.is_none())
                && pp.config.merged_switches == 2
                && pp.config.query_rf_bits == 100,
            "Section 6 requires a fresh fixed-capacity, two-switch, 100-bit profile",
        )?;
        let schema = Schema::from(cap);
        let start = Instant::now();
        let aux = AuxPcs::profile(schema.rows(), schema.widths(), aux_interleave_log)?;
        let aux_setup_seconds = start.elapsed().as_secs_f64();
        let shape = schema.commit(&aux, &schema.shape(&pp.layout))?;
        let mut t = Transcript::new();
        t.bytes(b"mode", DOMAIN);
        t.bytes(b"large-parameters", &statement.parameter_digest);
        t.bytes(b"aux-parameters", &aux.parameter_digest());
        t.bytes(b"shape-oracle", &shape.root());
        let context = t.state();
        let prior = Prior {
            value_root: seal(b"C_a", context, salts.0[0], statement.roots[0]),
            shape_root: seal(b"C_shape", context, salts.0[1], shape.root()),
        };
        Ok(Self {
            pp,
            statement,
            schema,
            aux,
            shape,
            context,
            prior,
            capacity: cap,
            salts: salts.clone(),
            aux_setup_seconds,
        })
    }

    pub fn prior(&self) -> Prior {
        self.prior
    }

    /// The small oracle has separate one-time setup from the large PCS.
    pub fn aux_setup_seconds(&self) -> f64 {
        self.aux_setup_seconds
    }

    fn expected(&self, roots: [Root; 2], salts: &Salts) -> Expected {
        Expected {
            points: seal(b"C_X", self.context, salts.0[0], roots[0]),
            values: seal(b"C_V", self.context, salts.0[1], roots[1]),
        }
    }

    /// Independent input binding. A native caller who already has the two
    /// authenticated input commitments uses verify_bound instead of hashing
    /// or encoding the fixed-capacity claim tables again.
    pub fn bind_claims(&self, claims: &[Claim], salts: &Salts) -> Result<Expected> {
        let (x, v) = self.schema.inputs(&self.pp.layout, claims)?;
        let rx = self.schema.commit(&self.aux, &x)?.root();
        let rv = self.schema.commit(&self.aux, &v)?.root();
        Ok(self.expected([rx, rv], salts))
    }

    fn start(&self, expected: Expected) -> (Transcript, Vec<F>) {
        let mut t = Transcript::new();
        t.bytes(b"mode", DOMAIN);
        t.bytes(b"prior/a", &self.prior.value_root);
        t.bytes(b"prior/shape", &self.prior.shape_root);
        t.bytes(b"inputs/X", &expected.points);
        t.bytes(b"inputs/V", &expected.values);
        let batch = (0..self.schema.slots.ilog2())
            .map(|_| t.fold_challenge(1))
            .collect();
        (t, batch)
    }

    pub fn prove(
        &self,
        committed: Committed,
        claims: &[Claim],
        salts: Salts,
    ) -> Result<(Opening, ProverProfile)> {
        let start = Instant::now();
        check(
            committed.statement == self.statement,
            "different model commitment",
        )?;
        let s = self.schema;
        let (x, v) = s.inputs(&self.pp.layout, claims)?;
        let cx = s.commit(&self.aux, &x)?;
        let cv = s.commit(&self.aux, &v)?;
        let (mut t, batch) = self.start(self.expected([cx.root(), cv.root()], &salts));
        let xi: Vec<_> = (0..claims.len())
            .map(|i| monomial_weight(i, &batch))
            .collect();
        let query = tbv::projection(&self.pp.layout, claims, &xi)?;
        let initial = query.claim;
        t.scalar(b"s6/combined", initial);
        let profile = ProverProfile {
            conversion_seconds: start.elapsed().as_secs_f64(),
            ..Default::default()
        };
        let (large, mut profile) = self.pp.prove_query(committed, query, t.clone(), profile)?;
        let start = Instant::now();
        let (_, y) = eo::replay(
            &large.eo,
            self.pp.layout.logical,
            1 << self.pp.config.packed_log,
            initial,
            &mut t,
        )?;
        let trace = s.trace(&self.pp.layout, &x, &xi, &y);
        let cg = s.commit(&self.aux, &trace)?;
        t.bytes(b"s6/trace", &cg.root());
        let totals = [large.eo.query.field()?, initial];
        let (reduction, claim) = reduction::prove(
            &mut t,
            s,
            [s.shape(&self.pp.layout), x, v, trace],
            &batch,
            &y,
            totals,
        )?;
        profile.conversion_seconds += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let small = self.aux.open_four(
            [&self.shape, &cx, &cv, &cg],
            &claim.point,
            &claim.column,
            claim.weights,
            claim.value,
            &t.state(),
        )?;
        profile.native_openings += 1;
        profile.pcs_open_seconds += start.elapsed().as_secs_f64();
        Ok((
            Opening {
                salts,
                roots: [cx.root(), cv.root(), cg.root()],
                combined: initial.into(),
                large,
                reduction,
                small,
            },
            profile,
        ))
    }

    /// Convenience check against plaintext inputs. Includes recomputing
    /// their commitments. No serialized proof supplies its own statement.
    pub fn verify(&self, claims: &[Claim], proof: &Opening) -> Result<VerifierProfile> {
        let start = Instant::now();
        let expected = self.bind_claims(claims, &proof.salts)?;
        let binding = start.elapsed().as_secs_f64();
        let mut profile = self.verify_bound(&expected, proof)?;
        profile.conversion_eo_seconds += binding;
        Ok(profile)
    }

    /// Online native verification against externally fixed commitments.
    /// No shape sorting, bucket iteration, X/V encoding or TBV expansion.
    pub fn verify_bound(&self, expected: &Expected, proof: &Opening) -> Result<VerifierProfile> {
        let start = Instant::now();
        let [x, v, g] = proof.roots;
        check(
            *expected == self.expected([x, v], &proof.salts),
            "claim commitments rejected",
        )?;
        let (mut t, batch) = self.start(*expected);
        let initial = proof.combined.field()?;
        t.scalar(b"s6/combined", initial);
        let (terminal, y) = eo::replay(
            &proof.large.eo,
            self.pp.layout.logical,
            1 << self.pp.config.packed_log,
            initial,
            &mut t,
        )?;
        let large_t = t.clone();
        t.bytes(b"s6/trace", &g);
        let totals = [proof.large.eo.query.field()?, initial];
        let claim = reduction::verify(&mut t, self.schema, &proof.reduction, &batch, &y, totals)?;
        let conversion = start.elapsed().as_secs_f64();
        let start = Instant::now();
        self.aux.verify_four(
            [self.shape.root(), x, v, g],
            &claim.point,
            &claim.column,
            claim.weights,
            claim.value,
            &t.state(),
            &proof.small,
        )?;
        let elapsed = start.elapsed().as_secs_f64();
        let mut profile = self.pp.verify_terminal(
            &self.statement,
            &proof.large,
            terminal,
            large_t,
            conversion,
        )?;
        profile.native_openings += 1;
        profile.authenticated_roots += 4;
        profile.pcs_seconds += elapsed;
        Ok(profile)
    }
}

impl Model {
    /// Build the verifier input from the registered model and the expected
    /// claim commitments, without consulting a prover-supplied opening.
    pub fn public_statement(&self, expected: &Expected) -> serde_json::Value {
        let cap = self.capacity;
        serde_json::json!({
            "version":3,"aux_interleave_log":self.aux.interleave_log(),
            "field":if B::EXTENSION_DEGREE==8 {"f65521-ext8"} else {"koalabear-ext4"},
            "capacity":{"slots":cap.slots,"dimension_log":cap.dimension_log,"logical_log":cap.logical_log,"max_entries":cap.max_entries},
            "config":self.statement.config,
            "parameter_digest":self.statement.parameter_digest,
            "aux_parameters":self.aux.parameter_digest(),
            "value_root":self.prior.value_root,"shape_root":self.prior.shape_root,
            "points":expected.points,"values":expected.values,
        })
    }

    /// One-time commit-phase shape-validity proof for persistent `C_shape`.
    pub fn prove_registration(&self) -> Result<RegistrationOpening> {
        shape_validity::prove(
            self.capacity,
            &self.pp.layout,
            &self.aux,
            &self.shape,
            self.prior.shape_root,
        )
    }

    /// Native verification of the commit-phase shape-validity proof.
    pub fn verify_registration(&self, proof: &RegistrationOpening) -> Result<()> {
        shape_validity::verify(
            self.capacity,
            &self.aux,
            self.prior.shape_root,
            self.shape.root(),
            proof,
        )
    }

    /// Public statement for the commit-phase ZK shape-validity wrapper.
    pub fn registration_statement(&self) -> Result<serde_json::Value> {
        let cap = self.capacity;
        let reg_pcs = shape_validity::reg_aux(&self.aux, cap)?;
        Ok(serde_json::json!({
            "version": 2,
            "aux_interleave_log": self.aux.interleave_log(),
            "reg_interleave_log": reg_pcs.interleave_log(),
            "field": if B::EXTENSION_DEGREE == 8 { "f65521-ext8" } else { "koalabear-ext4" },
            "capacity": {
                "slots": cap.slots,
                "dimension_log": cap.dimension_log,
                "logical_log": cap.logical_log,
                "max_entries": cap.max_entries,
            },
            "config": self.statement.config,
            "parameter_digest": self.statement.parameter_digest,
            "aux_parameters": self.aux.parameter_digest(),
            "reg_parameters": reg_pcs.parameter_digest(),
            "shape_root": self.prior.shape_root,
        }))
    }

    /// Public and private records for the commit-phase ZK shape-validity wrapper.
    pub fn registration_records(
        &self,
        proof: &RegistrationOpening,
    ) -> Result<(serde_json::Value, serde_json::Value)> {
        let public = self.registration_statement()?;
        let private = serde_json::json!({
            "salt": self.salts.0[1],
            "roots": [self.shape.root(), proof.roots[0], proof.roots[1], proof.roots[2]],
            "scalars": proof.scalars(),
        });
        Ok((public, private))
    }

    /// Reuse the registration checked on issue/restore. Raw roots, salts
    /// and scalars must remain private, even after the outer proof is made.
    pub fn circuit_records(&self, opening: &Opening) -> (serde_json::Value, serde_json::Value) {
        let [x, v, g] = opening.roots;
        let expected = self.expected([x, v], &opening.salts);
        let public = self.public_statement(&expected);
        let private = serde_json::json!({
            "salts":[self.salts.0[0],self.salts.0[1],opening.salts.0[0],opening.salts.0[1]],
            "roots":[self.statement.roots[0],self.shape.root(),x,v,g],
            "combined":opening.combined,
            "scalars":opening.reduction.scalars(),
        });
        (public, private)
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
