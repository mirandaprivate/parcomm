//! A public statement contains commitments and positions. Only the prover gets
//! the original sampled rows and siblings. No model weights enter setup.
use crate::path_step::{INITIAL, Step, leaf_prefix, native_step};
use crate::projection::{COLUMNS, STEPS, log_instances};
use crate::zk_iop::{Prover, Verifier};
use anyhow::{Context, Result, ensure};
use binius_alloc::GlobalAllocator;
use binius_core::{ValueTable, Word, constraint_system::ValueIndex};
use serde::Deserialize;
use std::{fs, io::Write, path::Path, time::Instant};

const LEAF_STEPS: usize = 17;
const ROW_LEN: usize = 2048;
// Bound the supported single-batch memory footprint. The number and ordering
// of paths are chosen by the application/verifier, never by the proof.
const MAX_PATHS: usize = 1024;

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct PublicPath {
    root: Option<[u8; 32]>,
    commitment: Option<[u8; 32]>,
    pub depth: usize,
    pub index: u64,
}

#[derive(Deserialize)]
struct PrivatePath {
    row: Vec<u8>,
    siblings: Vec<[u8; 32]>,
    index: u64,
    root: [u8; 32],
    salt: Option<[u8; 32]>,
}

impl PublicPath {
    fn endpoint(&self) -> &[u8; 32] {
        self.commitment
            .as_ref()
            .or(self.root.as_ref())
            .expect("validated endpoint")
    }
    pub fn endpoint_word(&self, index: usize) -> u64 {
        u32::from_le_bytes(self.endpoint()[4 * index..][..4].try_into().unwrap()).into()
    }
    /// Mode, orientation and leaf offset are all fixed by the verifier.
    pub fn schedule(&self, j: usize) -> [u64; 3] {
        if j < LEAF_STEPS {
            [0, 0, j as u64]
        } else if j < LEAF_STEPS + self.depth {
            [1, (self.index >> (j - LEAF_STEPS)) & 1, 0]
        } else if self.commitment.is_some() && j < LEAF_STEPS + self.depth + 2 {
            [3 + (j - LEAF_STEPS - self.depth) as u64, 0, 0]
        } else {
            [2, 0, 0]
        }
    }
}

pub fn statement_words(paths: &[PublicPath]) -> Vec<Word> {
    let mut out = vec![
        Word(u64::from_le_bytes(*b"QAPATH03")),
        Word(paths.len() as u64),
        Word(STEPS as u64),
    ];
    for path in paths {
        out.extend([
            Word(path.commitment.is_some() as u64),
            Word(path.depth as u64),
            Word(path.index),
        ]);
        out.extend(
            path.endpoint()
                .chunks_exact(8)
                .map(|v| Word(u64::from_le_bytes(v.try_into().unwrap()))),
        );
    }
    out
}

fn read_statement(public: &Path) -> Result<(Vec<PublicPath>, usize)> {
    let mut paths: Vec<PublicPath> = serde_json::from_slice(&fs::read(public)?)?;
    ensure!(
        (1..=MAX_PATHS).contains(&paths.len()),
        "expected 1..={MAX_PATHS} paths"
    );
    let mut seen = std::collections::HashSet::new();
    for path in &paths {
        ensure!(
            path.root.is_some() ^ path.commitment.is_some(),
            "require exactly one endpoint"
        );
        ensure!(
            path.commitment.is_some() == paths[0].commitment.is_some(),
            "mixed commitment modes"
        );
        ensure!(
            seen.insert((*path.endpoint(), path.index)),
            "duplicate path"
        );
        ensure!(
            (1..=STEPS - LEAF_STEPS - 2).contains(&path.depth) && path.index < 1u64 << path.depth,
            "out-of-range tree depth or index"
        );
    }
    // Real requests are unique. Only padding can repeat the final position.
    // Consequently this expansion has an unambiguous inverse, including N=1.
    println!("paths={}", paths.len());
    println!("salted={}", paths[0].commitment.is_some());
    println!(
        "active_compressions={}",
        paths
            .iter()
            .map(|p| 2 * (LEAF_STEPS + p.depth) + 2 + 3 * usize::from(p.commitment.is_some()))
            .sum::<usize>()
    );
    let requested = paths.len();
    let padded_len = requested.next_multiple_of(2);
    paths.resize(padded_len, paths.last().unwrap().clone());
    println!("padded_paths={}", paths.len());
    Ok((paths, requested))
}

fn check_layout(step: &Step) -> Result<()> {
    let cs = step.circuit.constraint_system();
    cs.validate()?;
    ensure!(
        cs.n_inout == COLUMNS && step.wires.len() == COLUMNS + 32 && cs.n_imul_constraints() == 0,
        "unexpected M4 circuit shape"
    );
    for (id, wire) in step.wires[..COLUMNS].iter().enumerate() {
        ensure!(
            step.circuit.witness_index(*wire) == ValueIndex::inout(id as u32),
            "unexpected M4 inout order"
        );
    }
    Ok(())
}

fn rows(path: &PublicPath, witness: &PrivatePath) -> Result<Vec<[u64; 51]>> {
    ensure!(
        path.index == witness.index
            && path.commitment.is_some() == witness.salt.is_some()
            && path.depth == witness.siblings.len()
            && witness.row.len() == ROW_LEN,
        "witness dimensions, index or root do not match the expected statement"
    );
    let mut framed = leaf_prefix().to_vec();
    framed.extend(&witness.row);
    framed.resize(LEAF_STEPS * 128, 0);
    let mut state = INITIAL.map(u64::from);
    let mut rows = Vec::with_capacity(STEPS);
    for j in 0..STEPS {
        let [mode, dir, offset] = path.schedule(j);
        let bytes: &[u8] = match mode {
            0 => &framed[128 * j..128 * j + 128],
            1 => &witness.siblings[j - LEAF_STEPS],
            4 => witness.salt.as_ref().context("missing private salt")?,
            _ => &[],
        };
        let mut data = [0; 32];
        for (word, chunk) in data.iter_mut().zip(bytes.chunks_exact(4)) {
            *word = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        let next = native_step(state, mode, dir, offset, data);
        if j + 1 == LEAF_STEPS + path.depth {
            ensure!(
                next.iter()
                    .flat_map(|v| (*v as u32).to_le_bytes())
                    .eq(witness.root),
                "native Merkle reconstruction failed"
            );
        }
        let mut row = [0; 51];
        row[..8].copy_from_slice(&state.map(u64::from));
        row[8..16].copy_from_slice(&next.map(u64::from));
        row[16..19].copy_from_slice(&[mode, dir, offset]);
        row[19..].copy_from_slice(&data.map(u64::from));
        rows.push(row);
        state = next;
    }
    ensure!(
        (0..8).all(|i| u64::from(state[i]) == path.endpoint_word(i)),
        "path does not reach the expected commitment"
    );
    Ok(rows)
}

fn table(
    step: &Step,
    public: &[PublicPath],
    private: &[PrivatePath],
) -> Result<ValueTable<Vec<Word>>> {
    let n = private.len();
    let rows = public
        .iter()
        .zip(private)
        .map(|(p, w)| rows(p, w))
        .collect::<Result<Vec<_>>>()?;
    Ok(step.circuit.populate_batch_parallel(
        &GlobalAllocator,
        log_instances(public.len()),
        |i, filler| {
            let path = 2 * (i / 2 / STEPS) + i % 2;
            let words = if path < public.len() {
                rows[path.min(n - 1)][(i / 2) % STEPS]
            } else {
                let mut noop = [0; 51];
                noop[16] = 2;
                noop
            };
            for (&wire, word) in step.wires.iter().zip(words) {
                filler[wire] = Word(word);
            }
        },
    )?)
}

pub fn prove(public: &Path, private: &Path, out: &Path) -> Result<()> {
    ensure!(!out.exists(), "refusing to overwrite proof");
    let io = Instant::now();
    let (paths, n) = read_statement(public)?;
    let witness: Vec<PrivatePath> = serde_json::from_slice(&fs::read(private)?)?;
    ensure!(n == witness.len(), "missing or extra path witness");
    println!("input_decode_s={:.9}", io.elapsed().as_secs_f64());
    println!("instances={}", 1usize << log_instances(paths.len()));
    let clock = Instant::now();
    let step = Step::new();
    check_layout(&step)?;
    let verifier = Verifier::new(&step, paths.len())?;
    let prover = Prover::new(&verifier);
    println!("setup_s={:.9}", clock.elapsed().as_secs_f64());
    let clock = Instant::now();
    let values = table(&step, &paths, &witness)?;
    println!("witness_s={:.9}", clock.elapsed().as_secs_f64());
    let proof = prover.prove(&verifier, &paths, values)?;
    println!("prover_s={:.9}", clock.elapsed().as_secs_f64());
    println!("proof_bytes={}", proof.len());
    verifier
        .verify(&paths, proof.clone())
        .context("in-process verification")?;
    fs::File::create_new(out)?.write_all(&proof)?;
    println!("self_verified=true");
    Ok(())
}

pub fn verify(public: &Path, proof: &Path) -> Result<()> {
    let io = Instant::now();
    let (paths, _) = read_statement(public)?;
    let public_io = io.elapsed();
    let clock = Instant::now();
    let step = Step::new();
    check_layout(&step)?;
    let verifier = Verifier::new(&step, paths.len())?;
    println!("verifier_setup_s={:.9}", clock.elapsed().as_secs_f64());
    let clock = Instant::now();
    verifier.verify(&paths, fs::read(proof)?)?;
    println!(
        "independent_verifier_s={:.9}",
        (clock.elapsed() + public_io).as_secs_f64()
    );
    println!("verified=true");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection;
    use binius_field::{Ghash128b as F, arch::OptimalPackedB128};
    use mikros_qafold::{Digest, ProtocolHash};

    #[test]
    fn valid_compressions_cannot_be_spliced_between_paths() -> Result<()> {
        let step = Step::new();
        check_layout(&step)?;
        let leaves = [vec![0x37; ROW_LEN], vec![0xc2; ROW_LEN]];
        let digests: [[u8; 32]; 2] = leaves.each_ref().map(|leaf| {
            ProtocolHash::new()
                .chain_update(leaf_prefix())
                .chain_update(leaf)
                .finalize()
                .into()
        });
        let root: [u8; 32] = ProtocolHash::new()
            .chain_update(6u64.to_le_bytes())
            .chain_update(b"domain")
            .chain_update(28u64.to_le_bytes())
            .chain_update(b"qafold-short/merkle-inner/v1")
            .chain_update(digests.concat())
            .finalize()
            .into();
        let paths = [0, 1].map(|index| PublicPath {
            root: Some(root),
            commitment: None,
            depth: 1,
            index,
        });
        let witnesses = [0, 1].map(|i| PrivatePath {
            row: leaves[i].clone(),
            siblings: vec![digests[1 - i]],
            index: i as u64,
            root,
            salt: None,
        });
        let honest = table(&step, &paths, &witnesses)?;
        // Swap the entire instance, including its intermediate wires. Each
        // compression is still correct and the two public endpoints agree.
        let mut words = honest.as_words().to_vec();
        for wire in words.chunks_exact_mut(honest.n_instances()) {
            wire.swap(20, 21);
        }
        let broken =
            ValueTable::from_hidden_words(honest.layout().clone(), honest.log_instances(), words);
        let cs = step.circuit.constraint_system();
        for i in 0..broken.n_instances() {
            cs.verify(&broken.instance_value_vec(i, &cs.constants))?;
        }
        let challenges = [F::new(17), F::new(31), F::new(43)];
        let expected = projection::target(&paths, challenges);
        let evaluate = |values: &ValueTable| {
            let packed =
                binius_m4_prover::pack_table::<OptimalPackedB128, _, _>(values, &GlobalAllocator);
            let weights = projection::transparent(
                binius_m4_prover::commit_layout(values).log_witness_elems,
                1,
                challenges,
            );
            packed
                .iter_scalars()
                .zip(weights.iter_scalars())
                .map(|(v, w)| v * w)
                .sum::<F>()
        };
        assert_eq!(evaluate(&honest), expected);
        assert_ne!(evaluate(&broken), expected);
        let verifier = Verifier::new(&step, paths.len())?;
        let prover = Prover::new(&verifier);
        verifier.verify(&paths, prover.prove(&verifier, &paths, honest)?)?;
        let spliced_proof = prover.prove(&verifier, &paths, broken)?;
        assert!(verifier.verify(&paths, spliced_proof).is_err());
        Ok(())
    }
}
