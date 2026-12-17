//! One packed group of 128 Boolean R1CS instances. Non-hiding benchmark.
//! Public CSC matrices and one shared, online F128 additive FRI commitment.

// Use the same PoW policy and canonical MLE checks as the upstream examples.
#[rustfmt::skip]
#[allow(dead_code)]
#[path = "../../../../../../../mikros_flock/mikros/examples/e2e_common/grinding.rs"]
mod grinding;
#[rustfmt::skip]
#[allow(dead_code, unused_imports)]
#[path = "../../../../../../../mikros_flock/mikros/examples/e2e_plonk_fri/pcs.rs"]
mod pcs;

use flock_core::{
    challenger::{Challenger, FsChallenger},
    lincheck::{CscCircuit, LincheckCircuit},
    pcs::functional::{TensorClaim, row_weights},
    r1cs::SparseBinaryMatrix,
};
use flock_field::F128;
use grinding::GrindingChallenger;
use mikros::{circuit::multiple::matrix, hadamard, pcs::pack::packed_opening};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn packed(bits: u128) -> F128 {
    F128::new(bits as u64, (bits >> 64) as u64)
}

fn bytes(words: &[F128]) -> &[u8] {
    const { assert!(cfg!(target_endian = "little") && size_of::<F128>() == 16) };
    // SAFETY: flock_field::F128 is repr(C), two initialized u64s (lo, hi)
    // with no padding. The immutable byte slice borrows the same storage.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
}

/// The index of each gate in the list is its output wire.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Gate {
    Input,
    Const(bool),
    Xor(usize, usize),
    And(usize, usize),
}

const MAX_FORM_TERMS: usize = 32;

// Operands are sorted unique column lists. Over GF(2) a repeated column
// cancels, including when two different wires expand to the same form.
fn xor_form(mut left: &[usize], mut right: &[usize]) -> Vec<usize> {
    let mut sum = Vec::with_capacity(left.len() + right.len());
    while let (Some(&x), Some(&y)) = (left.first(), right.first()) {
        if x != y {
            sum.push(x.min(y));
        }
        if x <= y {
            left = &left[1..];
        }
        if y <= x {
            right = &right[1..];
        }
    }
    sum.extend_from_slice(left);
    sum.extend_from_slice(right);
    sum
}

struct Statement<'g> {
    gates: &'g [Gate],
    // A zero entry denotes an eliminated XOR. Actual gate columns start at
    // one because witness coordinate zero is reserved for the constant.
    cols: Vec<usize>,
    kept_rows: usize,
    nnz_a: usize,
    nnz_b: usize,
    expected: Vec<F128>,
    digest: [u8; 32],
    csc: CscCircuit,
    a: SparseBinaryMatrix,
    b: SparseBinaryMatrix,
}

impl<'g> Statement<'g> {
    fn new(gates: &'g [Gate], public: &[(usize, u128)], inline: bool) -> Result<Self, String> {
        if gates.is_empty() || gates.len() >= (1usize << 31) {
            return Err("invalid Boolean circuit length".into());
        }
        // Simultaneously permute the equations and witness coordinates so
        // all designated wires follow the all-ones word in a public prefix.
        let mut cols = vec![0; gates.len()];
        let mut expected = vec![packed(u128::MAX)];
        for &(wire, value) in public {
            let col = cols.get_mut(wire).ok_or("public wire out of range")?;
            if *col == 0 {
                *col = expected.len();
                expected.push(packed(value));
            } else if expected[*col] != packed(value) {
                return Err("conflicting public values for one wire".into());
            }
        }
        let mut forms = vec![Vec::new(); if inline { gates.len() } else { 0 }];
        let mut left = vec![vec![]; expected.len()];
        let mut right = vec![vec![]; expected.len()];
        left[0].push(0);
        right[0].push(0);
        // C = I. Each input obeys z_i * 1 = z_i. Empty rows enforce
        // zero for Const(false), cancelled XORs and every padding word.
        for (i, &gate) in gates.iter().enumerate() {
            if let Gate::Xor(x, y) | Gate::And(x, y) = gate
                && (x >= i || y >= i)
            {
                return Err(format!("gate {i} refers to a non-preceding wire"));
            }
            let row = if cols[i] == 0 { left.len() } else { cols[i] };
            let form = |wire: usize| {
                if cols[wire] == 0 {
                    forms[wire].as_slice()
                } else {
                    std::slice::from_ref(&cols[wire])
                }
            };
            let (lhs, rhs) = match gate {
                Gate::Input => (vec![row], vec![0]),
                Gate::Const(true) => (vec![0], vec![0]),
                Gate::Const(false) => (vec![], vec![]),
                Gate::Xor(x, y) if inline => {
                    let sum = xor_form(form(x), form(y));
                    if cols[i] == 0 && sum.len() <= MAX_FORM_TERMS {
                        forms[i] = sum;
                        continue;
                    }
                    // A public or long sum gets its own equation. All later
                    // uses refer to that single column, bounding expansion.
                    if sum.is_empty() {
                        (vec![], vec![])
                    } else {
                        (sum, vec![0])
                    }
                }
                Gate::Xor(x, y) if x == y => (vec![], vec![]),
                Gate::Xor(x, y) => (vec![cols[x], cols[y]], vec![0]),
                Gate::And(x, y) => (form(x).to_vec(), form(y).to_vec()),
            };
            if cols[i] == 0 {
                cols[i] = row;
                left.push(lhs);
                right.push(rhs);
            } else {
                left[row] = lhs;
                right[row] = rhs;
            }
        }
        drop(forms);
        let kept_rows = left.len();
        let nnz_a = left.iter().map(Vec::len).sum::<usize>();
        let nnz_b = right.iter().map(Vec::len).sum::<usize>();
        if nnz_a.max(nnz_b) > u32::MAX as usize {
            return Err("public CSC nonzero count exceeds u32".into());
        }
        let n = kept_rows.next_power_of_two().max(128);
        left.resize_with(n, Vec::new);
        right.resize_with(n, Vec::new);
        let a = SparseBinaryMatrix::new(n, n, left);
        let b = SparseBinaryMatrix::new(n, n, right);
        let csc = CscCircuit::from_matrices(&a, &b).with_const_pin(Some(0));
        let mut hasher = blake3::Hasher::new();
        if inline {
            hasher.update(b"parcomm-mikros128-xor-substitution-v1");
            bincode::serialize_into(&mut hasher, &(MAX_FORM_TERMS, kept_rows, n))
                .map_err(|e| e.to_string())?;
        }
        bincode::serialize_into(&mut hasher, &(gates, &cols)).map_err(|e| e.to_string())?;
        let digest = *hasher.finalize().as_bytes();
        Ok(Self {
            gates,
            cols,
            kept_rows,
            nnz_a,
            nnz_b,
            expected,
            digest,
            csc,
            a,
            b,
        })
    }

    fn log_words(&self) -> usize {
        self.csc.n_cols().ilog2() as usize
    }

    fn bind(&self, key: &pcs::VerifierKey, cm: &pcs::Commitment) -> FsChallenger {
        let mut ch = FsChallenger::new(b"parcomm-mikros128-bool-public-csc-fri-v1");
        ch.observe_bytes(&self.digest);
        ch.observe_bytes(&(self.expected.len() as u64).to_le_bytes());
        ch.observe_f128_slice(&self.expected);
        ch.observe_bytes(&key.parameter_digest());
        ch.observe_bytes(&cm.root());
        ch
    }

    fn witness(&self, values: &[u128]) -> Result<Witness, String> {
        if values.len() != self.cols.len() {
            return Err("one packed word required per gate".into());
        }
        let mut z = vec![F128::ZERO; self.csc.n_cols()];
        z[0] = packed(u128::MAX);
        for (i, (&col, &word)) in self.cols.iter().zip(values).enumerate() {
            if col == 0 {
                // Eliminated wires have no committed slot. Validate their
                // supplied trace values so both APIs accept the same traces.
                let Gate::Xor(x, y) = self.gates[i] else {
                    return Err("non-XOR gate missing from witness layout".into());
                };
                if word != values[x] ^ values[y] {
                    return Err(format!("inconsistent eliminated XOR at wire {i}"));
                }
            } else {
                z[col] = packed(word);
            }
        }
        if !z.starts_with(&self.expected) {
            return Err("witness disagrees with public I/O".into());
        }
        let apply = |m: &SparseBinaryMatrix| -> Vec<F128> {
            m.rows
                .iter()
                .map(|row| row.iter().fold(F128::ZERO, |acc, &col| acc + z[col]))
                .collect()
        };
        let a = apply(&self.a);
        let b = apply(&self.b);
        for (row, ((x, y), out)) in a.iter().zip(&b).zip(&z).enumerate() {
            if x.lo & y.lo != out.lo || x.hi & y.hi != out.hi {
                return Err(format!("unsatisfied Boolean R1CS row {row}"));
            }
        }
        Ok(Witness { z, a, b })
    }

    fn queries(
        &self,
        sources: hadamard::Claims,
        images: [matrix::PointClaim; 2],
        ch: &mut impl Challenger,
    ) -> Vec<TensorClaim> {
        let mut claims = vec![TensorClaim {
            columns: sources.c.column_weights,
            // Hadamard orders the variables high first. PCS uses low first.
            rows: sources.c.row_factors.into_iter().rev().collect(),
            value: sources.c.value,
        }];
        let basis: Vec<_> = (0..128).map(|bit| packed(1u128 << bit)).collect();
        let eq = |x: F128| [F128::ONE + x, x];
        for claim in images {
            claims.push(TensorClaim {
                columns: basis.clone(),
                rows: claim.point.into_iter().map(eq).collect(),
                value: claim.value,
            });
        }
        // Exact disjoint dyadic cover. Each block opens an MLE of packed
        // words on its low variables and pins all remaining address bits.
        // No point evaluation includes any private wire in a public block.
        ch.observe_label(b"parcomm-mikros128-public-prefix-v1");
        let mut start = 0;
        while start < self.expected.len() {
            let log = (self.expected.len() - start).ilog2() as usize;
            let end = start + (1 << log);
            let mut rows: Vec<_> = if log == 0 {
                Vec::new()
            } else {
                ch.sample_f128_vec(log).into_iter().map(eq).collect()
            };
            let value = row_weights(&rows)
                .into_iter()
                .zip(&self.expected[start..end])
                .fold(F128::ZERO, |sum, (w, &word)| sum + w * word);
            rows.extend(
                (log..self.log_words()).map(|bit| eq(packed(((start >> bit) & 1) as u128))),
            );
            claims.push(TensorClaim {
                columns: basis.clone(),
                rows,
                value,
            });
            start = end;
        }
        claims
    }
}

struct Witness {
    z: Vec<F128>,
    a: Vec<F128>,
    b: Vec<F128>,
}

#[derive(Serialize, Deserialize)]
struct Proof {
    commitment: pcs::Commitment,
    gates: hadamard::Proof,
    images: [matrix::PublicProof; 2],
    opening: packed_opening::Proof,
    nonces: Vec<u64>,
    fri: Vec<u8>,
}

fn prove(
    statement: &Statement,
    source: &pcs::Source,
    values: &[u128],
) -> Result<(Proof, Value), String> {
    let begin = Instant::now();
    let Witness { z, a, b } = statement.witness(values)?;
    let witness_ms = ms(begin);
    let t = Instant::now();
    let (commitment, cache) = source.commit(&z)?;
    let commit_ms = ms(t);
    let t = Instant::now();
    let mut ch = GrindingChallenger::prover(statement.bind(source.verifier_key(), &commitment));
    let (gates, claims) = hadamard::prove(
        bytes(&a),
        bytes(&b),
        bytes(&z),
        statement.log_words() + 7,
        mikros::Kernel::PairAggregate,
        &mut ch,
    )
    .map_err(|e| format!("Hadamard: {e:?}"))?;
    let hadamard_ms = ms(t);
    let t = Instant::now();
    let (left, x) = matrix::prove_public(&statement.csc, true, &z, &a, &claims.a, &mut ch)?;
    let (right, y) = matrix::prove_public(&statement.csc, false, &z, &b, &claims.b, &mut ch)?;
    drop((a, b));
    let lincheck_ms = ms(t);
    let t = Instant::now();
    let queries = statement.queries(claims, [x, y], &mut ch);
    let public_io_ms = ms(t);
    let t = Instant::now();
    let (opening, terminal) = packed_opening::prove_with_direct(&[(&z, &queries)], &mut ch)?;
    let [claim] = terminal.as_slice() else {
        return Err("expected a single packed terminal".into());
    };
    let grinding_ms = ch.grinding_ms();
    let (_, nonces) = ch.finish()?;
    let packed_opening_ms = ms(t);
    let t = Instant::now();
    let fri = source.open(&commitment, claim, cache)?;
    let fri_open_ms = ms(t);
    let proof = Proof {
        commitment,
        gates,
        images: [left, right],
        opening,
        nonces,
        fri,
    };
    drop(z);
    let prover_ms = ms(begin);
    Ok((
        proof,
        json!({
            "witness_ms": witness_ms,
            "commit_ms": commit_ms,
            "hadamard_ms": hadamard_ms,
            "lincheck_ms": lincheck_ms,
            "public_io_ms": public_io_ms,
            "packed_opening_ms": packed_opening_ms,
            "fri_open_ms": fri_open_ms,
            "grinding_ms_included": grinding_ms,
            "public_blocks": queries.len() - 3,
            "prover_ms": prover_ms,
        }),
    ))
}

// Verification consumes only public configuration and deserialized messages.
fn verify(statement: &Statement, key: &pcs::VerifierKey, proof: &Proof) -> Result<(), String> {
    if key.words() != statement.csc.n_cols() || proof.commitment.words() != key.words() {
        return Err("statement/commitment shape mismatch".into());
    }
    let mut ch =
        GrindingChallenger::verifier(statement.bind(key, &proof.commitment), &proof.nonces);
    let claims = hadamard::verify(&proof.gates, statement.log_words() + 7, &mut ch)
        .map_err(|e| format!("Hadamard verification: {e:?}"))?;
    let x = matrix::verify_public(&statement.csc, true, &claims.a, &proof.images[0], &mut ch)?;
    let y = matrix::verify_public(&statement.csc, false, &claims.b, &proof.images[1], &mut ch)?;
    let queries = statement.queries(claims, [x, y], &mut ch);
    let terminal = packed_opening::verify(
        &[statement.log_words()],
        &[&queries],
        &proof.opening,
        &mut ch,
    )?;
    ch.finish()?;
    let [claim] = terminal.as_slice() else {
        return Err("expected a single packed terminal".into());
    };
    pcs::verify(key, &proof.commitment, claim, &proof.fri)
}

/// Benchmark one proof across 128 executions, with lane i at bit i of every
/// wire. Public pins are (wire index, expected word) pairs. All other input
/// values are prover data. The proof is **not zero knowledge**.
///
/// Prover timing starts with packed wire values, includes matrix application
/// and the online commitment, and ends before serialization. Setup consists
/// only of circuit preprocessing and witness-independent FRI parameters.
pub fn benchmark(
    gates: &[Gate],
    values: &[u128],
    public: &[(usize, u128)],
) -> Result<Value, String> {
    run(gates, values, public, false)
}

/// Same benchmark as [`benchmark`], substituting internal XORs into the
/// public matrices. Every pinned wire and every form with more than 32
/// terms retains its own equation and packed witness coordinate.
pub fn benchmark_inlined(
    gates: &[Gate],
    values: &[u128],
    public: &[(usize, u128)],
) -> Result<Value, String> {
    run(gates, values, public, true)
}

fn run(
    gates: &[Gate],
    values: &[u128],
    public: &[(usize, u128)],
    inline: bool,
) -> Result<Value, String> {
    let t = Instant::now();
    let statement = Statement::new(gates, public, inline)?;
    let n = statement.csc.n_cols();
    let source = pcs::Source::new(n, 0)?;
    let key = source.verifier_key().clone();
    let setup_ms = ms(t);
    let (proof, mut stats) = prove(&statement, &source, values)?;
    drop(source);
    let t = Instant::now();
    let encoded = bincode::serialize(&proof).map_err(|e| e.to_string())?;
    let serialize_ms = ms(t);
    drop(proof);
    let t = Instant::now();
    let mut proof: Proof = bincode::deserialize(&encoded).map_err(|e| e.to_string())?;
    let deserialize_ms = ms(t);
    let t = Instant::now();
    verify(&statement, &key, &proof)?;
    let verifier_ms = ms(t);
    let last = proof.fri.last_mut().ok_or("empty FRI opening")?;
    *last ^= 1;
    if verify(&statement, &key, &proof).is_ok() {
        return Err("verifier accepted a modified FRI opening".into());
    }
    let mut report = json!({
        "instances": 128,
        "gates": gates.len(),
        "public_wires": statement.expected.len() - 1,
        "kept_rows": statement.kept_rows,
        "inlined_xors": gates.len() + 1 - statement.kept_rows,
        "nnz_a": statement.nnz_a,
        "nnz_b": statement.nnz_b,
        "nnz": statement.nnz_a + statement.nnz_b,
        "padded_rows": n,
        "pcs": pcs::BACKEND_NAME,
        "fri_query_target_bits": mikros_fri::QUERY_SECURITY_BITS,
        "piop_grind_bits": grinding::PIOP_GRIND_BITS,
        "setup_ms": setup_ms,
        "serialize_ms": serialize_ms,
        "deserialize_ms": deserialize_ms,
        "verifier_ms": verifier_ms,
        "proof_bytes": encoded.len(),
        "fri_proof_bytes": proof.fri.len(),
        "verified": true,
        "tamper_rejected": true,
        "zero_knowledge": false,
    });
    report
        .as_object_mut()
        .unwrap()
        .append(stats.as_object_mut().unwrap());
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Gate::*;

    #[test]
    fn all_lanes_and_public_outputs() {
        let gates = [
            Input,
            Input,
            Const(true),
            Const(false),
            Xor(0, 1),
            And(2, 4),
            And(0, 1),
            Xor(6, 6),
            Xor(4, 6),
        ];
        let x = 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa;
        let y = 0xcccccccccccccccccccccccccccccccc;
        let values = [x, y, !0, 0, x ^ y, x ^ y, x & y, 0, x | y];
        let public = [(8, x | y), (0, x), (5, x ^ y), (7, 0), (3, 0)];
        let stats = benchmark(&gates, &values, &public).unwrap();
        assert_eq!(stats["public_blocks"], 2);
        assert_eq!(stats["tamper_rejected"], true);
        assert_eq!(stats["verified"], true);
        println!("{stats}");
    }

    #[test]
    fn modified_statement_and_messages_are_rejected() {
        let gates = [Input, Const(true), Xor(0, 1), And(1, 2)];
        let x = 1u128 << 127;
        let values = [x, !0, !x, !x];
        let mut statement = Statement::new(&gates, &[(3, !x)], false).unwrap();
        let source = pcs::Source::new(statement.csc.n_cols(), 0).unwrap();
        let key = source.verifier_key();
        let (mut proof, _) = prove(&statement, &source, &values).unwrap();
        verify(&statement, key, &proof).unwrap();
        for col in 0..2 {
            statement.expected[col] += packed(x);
            assert!(verify(&statement, key, &proof).is_err());
            statement.expected[col] += packed(x);
        }
        let different = Statement::new(
            &[Input, Const(true), Xor(0, 1), And(2, 2)],
            &[(3, !x)],
            false,
        )
        .unwrap();
        assert!(verify(&different, key, &proof).is_err());
        proof.images[0].columns[127] += F128::ONE;
        assert!(verify(&statement, key, &proof).is_err());
        proof.images[0].columns[127] += F128::ONE;
        proof.gates.quotients[0] += F128::ONE;
        assert!(verify(&statement, key, &proof).is_err());
    }

    #[test]
    fn invalid_witness_or_wiring() {
        assert!(Statement::new(&[Xor(0, 0)], &[], false).is_err());
        assert!(Statement::new(&[Input], &[(0, 0), (0, 1)], false).is_err());
        assert!(Statement::new(&[Input], &[(1, 0)], false).is_err());
        let stmt = Statement::new(
            &[Input, Const(false), Const(true), Xor(0, 2), And(0, 3)],
            &[],
            false,
        )
        .unwrap();
        let valid = [1, 0, !0, !1, 0];
        for wire in 1..valid.len() {
            let mut wrong = valid;
            wrong[wire] ^= 1 << 127;
            assert!(stmt.witness(&wrong).is_err());
        }
    }

    #[test]
    fn inlining_preserves_matrix_images_and_public_pins() {
        // All eight Boolean triples occur in the 128 packed executions.
        let x = 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaau128;
        let y = 0xccccccccccccccccccccccccccccccccu128;
        let z = 0xf0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0u128;
        let product = (x ^ z) & (x ^ y);
        let gates = [
            Input,
            Input,
            Input,
            Xor(0, 1),
            Xor(1, 2),
            Xor(3, 4),
            And(5, 3),
            Xor(5, 6),
            Xor(3, 3),
            Xor(8, 5),
            And(9, 7),
            Xor(8, 8),
        ];
        let values = [
            x,
            y,
            z,
            x ^ y,
            y ^ z,
            x ^ z,
            product,
            x ^ z ^ product,
            0,
            x ^ z,
            (x ^ z) & (x ^ z ^ product),
            0,
        ];
        let pins = [9, 7, 10, 11, 1, 7].map(|i| (i, values[i]));
        let full = Statement::new(&gates, &pins, false).unwrap();
        let compact = Statement::new(&gates, &pins, true).unwrap();
        let base = full.witness(&values).unwrap();
        let short = compact.witness(&values).unwrap();
        assert_eq!(compact.kept_rows, 9);
        assert_eq!(compact.expected, full.expected);
        assert_eq!(compact.cols, [6, 5, 7, 0, 0, 0, 8, 2, 0, 1, 3, 4]);
        assert_eq!(compact.a.rows[8], [6, 7]); // y cancels in (x+y)+(y+z).
        assert_eq!(compact.b.rows[8], [5, 6]);
        assert_eq!(compact.a.rows[3], [1]); // Public XOR 9 is materialized.
        for (wire, &col) in compact.cols.iter().enumerate() {
            if col != 0 {
                let original = full.cols[wire];
                assert_eq!(short.z[col], base.z[original]);
                assert_eq!(short.a[col], base.a[original]);
                assert_eq!(short.b[col], base.b[original]);
            }
            let mut wrong = values;
            wrong[wire] ^= 1 << 127;
            assert!(compact.witness(&wrong).is_err());
            assert!(full.witness(&wrong).is_err());
        }
        let stats = benchmark_inlined(&gates, &values, &pins).unwrap();
        assert_eq!(stats["kept_rows"], 9);
        assert_eq!(stats["inlined_xors"], 4);
        assert_eq!(stats["nnz"], compact.nnz_a + compact.nnz_b);
        assert_eq!(stats["tamper_rejected"], true);
    }

    #[test]
    fn long_forms_materialize_before_reuse() {
        let mut gates = vec![Input; 64];
        let mut values: Vec<u128> = (0..64).map(|i| 1u128 << i).collect();
        let [first, second] = [0, 32].map(|start| {
            let mut prev = start;
            for i in start + 1..start + 32 {
                gates.push(Xor(prev, i));
                values.push(values[prev] ^ values[i]);
                prev = gates.len() - 1;
            }
            prev
        });
        let sum = gates.len();
        gates.extend([Xor(first, second), And(first, second), And(sum, first)]);
        values.extend([u64::MAX as u128, 0, u32::MAX as u128]);
        let stmt = Statement::new(&gates, &[], true).unwrap();
        stmt.witness(&values).unwrap();
        assert_eq!(stmt.cols[first], 0);
        assert_eq!(stmt.cols[second], 0);
        assert_eq!(stmt.a.rows[stmt.cols[sum]].len(), 64);
        assert_eq!(stmt.a.rows[stmt.cols[sum + 1]].len(), MAX_FORM_TERMS);
        assert_eq!(stmt.b.rows[stmt.cols[sum + 1]].len(), MAX_FORM_TERMS);
        assert_eq!(stmt.a.rows[stmt.cols[sum + 2]], [stmt.cols[sum]]);
    }

    #[test]
    fn inlined_statement_rejects_replay_and_tampering() {
        assert!(Statement::new(&[Input, Xor(0, 2)], &[], true).is_err());
        assert!(Statement::new(&[Input], &[(0, 0), (0, 1)], true).is_err());
        let gates = [Input, Const(true), Xor(0, 1), And(2, 1)];
        let values = [5, !0, !5, !5];
        let pins = [(3, !5)];
        let mut stmt = Statement::new(&gates, &pins, true).unwrap();
        let source = pcs::Source::new(stmt.csc.n_cols(), 0).unwrap();
        let key = source.verifier_key();
        let (mut proof, _) = prove(&stmt, &source, &values).unwrap();
        verify(&stmt, key, &proof).unwrap();
        let base = Statement::new(&gates, &pins, false).unwrap();
        assert!(verify(&base, key, &proof).is_err());
        stmt.expected[1] += F128::ONE;
        assert!(verify(&stmt, key, &proof).is_err());
        stmt.expected[1] += F128::ONE;
        proof.images[1].columns[0] += F128::ONE;
        assert!(verify(&stmt, key, &proof).is_err());
        // Distinct domains even when the only XOR is pinned in both layouts.
        let pinned = [(2, !5)];
        let base = Statement::new(&gates, &pinned, false).unwrap();
        let optimized = Statement::new(&gates, &pinned, true).unwrap();
        assert_eq!(base.cols, optimized.cols);
        assert_ne!(base.digest, optimized.digest);
    }
}
