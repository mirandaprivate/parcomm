//! Size the private single-root QAINTLV1 or QAMERGE1 witness before committing.
//! Only public capacities enter this calculation. It neither samples generators
//! nor allocates a codeword. This is not the size of the published ZK proof.
use anyhow::{Result, ensure};
use mikros_qafold::{
    Error, FullPrime65521Ext8, ShortBaseField, koalabear::KoalaBearExt4,
    packed_koalabear::InterleavedPcs, qafold::qa_distance_bound_with_modulus_log2,
    queries_for_relative_distance,
};
use opening_gadgets::model_wire::ModelField;
use serde::Serialize;

const BITS: usize = 100;
const SYMBOL: usize = 16;
const HASH: usize = 32;

#[derive(Debug, Serialize)]
pub struct Plan {
    field: ModelField,
    lanes: usize,
    logical_log: usize,
    packed_log: usize,
    interleave_log: usize,
    terminal_log: usize,
    merged_switches: usize,
    query_rf_bits: usize,
    top_distance_bound: Option<f64>,
    opening_queries_and_rows: Vec<(usize, usize)>,
    opening_bytes: usize,
    decide_bytes: usize,
    interleaved_bytes: usize,
    native_proof_bytes: usize,
}

// Direct interleaving uses no RF layers. The row sampler sees cardinality
// p^lanes even at the top level, not the characteristic of the input lanes.
fn schedule<F: ShortBaseField<Extension = F>>(rows: usize) -> Result<(Option<f64>, usize)> {
    ensure!(
        F::CANONICAL_BYTES == SYMBOL
            && F::EXTENSION_DEGREE == 1
            && F::DECIDE_SETUP_MODE.domain_label() == b"direct-interleaved-v1"
            && F::FINITE_LENGTH_PROXIMITY
            && !F::NONZERO_QA_SAMPLING,
        "unexpected QA profile"
    );
    match qa_distance_bound_with_modulus_log2(rows, 2, BITS, (F::CARDINALITY as f64).log2()) {
        Ok(bound) => Ok((
            Some(bound.relative_distance),
            queries_for_relative_distance(BITS, bound.relative_distance)?.min(2 * rows),
        )),
        Err(Error::InvalidParameters(_)) => Ok((None, 2 * rows)),
        Err(e) => Err(e.into()),
    }
}

// Partial setup rows additionally carry the sampled index. AllRows encodes
// the dimensions once and has no Merkle siblings.
fn row_bytes(n: usize, queries: usize, width: usize, setup: bool) -> usize {
    if queries == n {
        let header = if setup { 1 + 8 * 8 } else { 1 + 3 * 8 };
        header + n * width * SYMBOL
    } else {
        9 + queries * (16 + 8 * usize::from(setup) + width * SYMBOL + HASH * n.ilog2() as usize)
    }
}

fn native_bytes(logical_log: usize, packed_log: usize, interleaved_bytes: usize) -> usize {
    let eo_pairs = (1usize << packed_log) - 1 + logical_log - packed_log;
    5 * 8 + SYMBOL * (3 + 2 * eo_pairs) + interleaved_bytes
}

/// Size one fixed direct chain. The top opening sends only its own rows.
/// Every switch authenticates both the two generator columns and the witness
/// fold at the same sampled indices, with separate paths for each tree.
pub fn merged(
    field: ModelField,
    logical_log: usize,
    packed_log: usize,
    interleave_log: usize,
    merged_switches: usize,
) -> Result<Plan> {
    ensure!(
        (10..=37).contains(&logical_log)
            && (1..=6).contains(&packed_log)
            && (1..=7).contains(&interleave_log)
            && (1..=2).contains(&merged_switches)
            && logical_log - interleave_log <= InterleavedPcs::MAX_COLUMN_INPUT_LOG,
        "invalid merged planning bounds"
    );
    let lanes = field.lanes();
    let columns = 1usize << interleave_log;
    let top_log = logical_log - lanes.ilog2() as usize - interleave_log;
    let terminal_log = top_log.saturating_sub(merged_switches * interleave_log);
    let max_terminal = if merged_switches == 1 { 21 } else { 16 };
    ensure!(
        (1..=max_terminal).contains(&terminal_log),
        "merged switch count does not yield an admissible terminal size"
    );
    let mut rounds = Vec::with_capacity(merged_switches + 1);
    let mut top_distance_bound = None;
    // Both native parts have an 8-byte magic and three 8-byte lengths.
    // The terminal vector is bound by digest but transmitted only once.
    let mut opening_bytes = 32;
    let mut decide_bytes = 32 + SYMBOL * (1usize << terminal_log);
    for depth in 0..=merged_switches {
        let log = top_log - depth * interleave_log;
        let message = 1usize << log;
        let n = 2 * message;
        let (distance, queries) = match field {
            ModelField::F65521Ext8 => schedule::<FullPrime65521Ext8>(message)?,
            ModelField::KoalaBearExt4 => schedule::<KoalaBearExt4>(message)?,
        };
        rounds.push((queries, n));
        if depth == 0 {
            top_distance_bound = distance;
            opening_bytes += row_bytes(n, queries, columns, false)
                + SYMBOL * (columns + 2 * log + 2 * (log + 1) + 4);
        } else {
            let source_log = log + interleave_log;
            // Two H columns and one W column pad to four logical columns.
            let responses = 2 * (2 + source_log + log + (log + 1)) + 6 + queries;
            decide_bytes += 10
                + HASH * usize::from(depth < merged_switches)
                + row_bytes(n, queries, 2 * columns, true)
                + row_bytes(n, queries, columns, false)
                + SYMBOL * responses;
        }
    }
    // The first carry root is serialized between the two length-framed parts.
    let prefix = 24 + SYMBOL * (lanes + 2 * columns + 2 * top_log);
    let interleaved_bytes = prefix + opening_bytes + HASH + decide_bytes;
    Ok(Plan {
        field,
        lanes,
        logical_log,
        packed_log,
        interleave_log,
        terminal_log,
        merged_switches,
        query_rf_bits: BITS,
        top_distance_bound,
        opening_queries_and_rows: rounds,
        opening_bytes,
        decide_bytes,
        interleaved_bytes,
        native_proof_bytes: native_bytes(logical_log, packed_log, interleaved_bytes),
    })
}

pub fn candidates(
    field: ModelField,
    logical_log: usize,
    packed_log: usize,
    min_columns_log: usize,
    max_terminal_log: usize,
) -> Result<Vec<Plan>> {
    ensure!(
        (10..=37).contains(&logical_log)
            && (1..=6).contains(&packed_log)
            && (1..=7).contains(&min_columns_log)
            && (1..=16).contains(&max_terminal_log),
        "invalid public planning bounds"
    );
    let lanes = field.lanes();
    let packed_rows_log = logical_log - lanes.ilog2() as usize;
    let mut plans = Vec::new();
    for interleave_log in min_columns_log..=7 {
        if logical_log - interleave_log > InterleavedPcs::MAX_COLUMN_INPUT_LOG {
            continue;
        }
        let columns = 1usize << interleave_log;
        let top_log = packed_rows_log - interleave_log;
        let mut rounds = Vec::new();
        let mut top_distance_bound = None;
        // QA opening and Decide each have a magic and three u64 lengths.
        let (mut opening, mut decide) = (32, 32);
        let mut log = top_log;
        loop {
            let message = 1usize << log;
            let n = 2 * message;
            let (distance, queries) = match field {
                ModelField::F65521Ext8 => schedule::<FullPrime65521Ext8>(message)?,
                ModelField::KoalaBearExt4 => schedule::<KoalaBearExt4>(message)?,
            };
            let level = rounds.len();
            if level == 0 {
                top_distance_bound = distance;
            } else {
                // Each switch authenticates 2t fixed generator columns.
                // From the second switch, also open t dynamic carry columns.
                let carry = level > 1;
                let log_cols = 1 + usize::from(carry);
                let source_log = log + interleave_log;
                let responses = 2 * (log_cols + source_log + log + (log + 1)) + 6 + queries;
                decide += 10 + row_bytes(n, queries, 2 * columns, true) + SYMBOL * responses;
                if carry {
                    decide += HASH + row_bytes(n, queries, columns, false);
                }
                opening += HASH;
            }
            opening += row_bytes(n, queries, columns, false)
                + SYMBOL * (columns + 2 * log + 2 * (log + 1) + 4);
            rounds.push((queries, n));
            let last = log < interleave_log;
            if log <= max_terminal_log || last {
                let terminal_log = if last { 1 } else { log };
                let opening_bytes = opening + message * SYMBOL;
                // The last Decide vector is both a response and a base vector.
                let decide_bytes = decide + if level == 0 { 0 } else { 2 * message * SYMBOL };
                let prefix = 24 + SYMBOL * (lanes + 2 * columns + 2 * top_log);
                let interleaved_bytes = prefix + opening_bytes + decide_bytes;
                let native_proof_bytes = native_bytes(logical_log, packed_log, interleaved_bytes);
                plans.push(Plan {
                    field,
                    lanes,
                    logical_log,
                    packed_log,
                    interleave_log,
                    terminal_log,
                    merged_switches: 0,
                    query_rf_bits: BITS,
                    top_distance_bound,
                    opening_queries_and_rows: rounds.clone(),
                    opening_bytes,
                    decide_bytes,
                    interleaved_bytes,
                    native_proof_bytes,
                });
            }
            if last || log == 1 {
                break;
            }
            log -= interleave_log;
        }
    }
    // A tie favors fewer encoded rows and hence fewer live hash states.
    plans.sort_by_key(|p| (p.native_proof_bytes, 7 - p.interleave_log, p.terminal_log));
    ensure!(!plans.is_empty(), "no admissible extension-field geometry");
    Ok(plans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ModelField::*;

    #[test]
    fn merged_lengths_match_native_serialization() -> Result<()> {
        use mikros_qafold::koalabear::{KoalaBear, KoalaBearExt4 as Ext};

        // Exercise both AllRows and sampled Merkle paths without a model.
        for (log, switches) in [(10, 1), (12, 2), (15, 1)] {
            let plan = merged(ModelField::KoalaBearExt4, log, 2, 2, switches)?;
            let pcs = InterleavedPcs::new_merged(
                log,
                4,
                BITS,
                [0x51; 32],
                1 << plan.terminal_log,
                switches,
            )?;
            let source = |i: usize| KoalaBear::from_u64(i as u64 + 5);
            let data = pcs.commit_from_fn(source)?;
            let root = data.commitment();
            let point = (0..log)
                .map(|i| Ext::from_u64(i as u64 + 7))
                .collect::<Vec<_>>();
            let proof = pcs.open_from_fn(data, &point, b"plan-merged", source)?;
            let bytes = proof.to_bytes()?;
            pcs.verify(&root, &point, proof.claimed_value, &bytes, b"plan-merged")?;
            assert_eq!(&bytes[..8], b"QAMERGE1");
            assert_eq!(bytes.len(), plan.interleaved_bytes);
            assert_eq!(
                plan.native_proof_bytes - bytes.len(),
                88 + 32 * (3 + log - 2)
            );
            assert_eq!(plan.opening_queries_and_rows.len(), switches + 1);
            assert_eq!(plan.merged_switches, switches);
        }
        Ok(())
    }

    #[test]
    fn merged_plans_require_exact_geometry() -> Result<()> {
        for (field, log, terminal) in [
            (F65521Ext8, 34, 17),
            (ModelField::KoalaBearExt4, 34, 18),
            (F65521Ext8, 37, 20),
            (ModelField::KoalaBearExt4, 37, 21),
        ] {
            let one = merged(field, log, 4, 7, 1)?;
            let two = merged(field, log, 4, 7, 2)?;
            assert_eq!(one.terminal_log, terminal);
            assert_eq!(two.terminal_log, terminal - 7);
            assert_eq!(one.opening_bytes, two.opening_bytes);
            assert_eq!(
                one.opening_queries_and_rows,
                two.opening_queries_and_rows[..2]
            );
        }
        for count in [0, 3, usize::MAX] {
            assert!(merged(F65521Ext8, 34, 4, 7, count).is_err());
        }
        assert_eq!(merged(F65521Ext8, 10, 2, 2, 2)?.terminal_log, 1);
        assert!(merged(F65521Ext8, 10, 2, 3, 2).is_err());
        assert!(merged(ModelField::KoalaBearExt4, 37, 6, 6, 1).is_err());
        assert!(merged(ModelField::KoalaBearExt4, 37, 6, 6, 2).is_err());
        Ok(())
    }

    #[test]
    fn historical_wires_and_hidden_top_queries() -> Result<()> {
        for (field, log, packed, bytes, queries) in [
            (F65521Ext8, 33, 4, 8_553_914, 487),
            (KoalaBearExt4, 33, 4, 8_787_162, 496),
            (F65521Ext8, 37, 6, 10_275_047, 502),
            (KoalaBearExt4, 37, 6, 11_569_063, 513),
        ] {
            let plans = candidates(field, log, packed, 7, 10)?;
            assert!(plans.iter().all(|p| p.merged_switches == 0));
            assert_eq!(
                plans
                    .iter()
                    .min_by_key(|p| p.opening_queries_and_rows.len())
                    .unwrap()
                    .interleaved_bytes,
                bytes
            );
            let hidden = candidates(field, log.max(34), packed, 5, 16)?;
            let reference = hidden.iter().find(|p| p.interleave_log == 7).unwrap();
            assert_eq!(reference.opening_queries_and_rows[0].0, queries);
            assert!(hidden[0].interleaved_bytes < bytes);
        }
        Ok(())
    }
}
