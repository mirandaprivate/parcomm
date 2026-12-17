//! Two-stage native one-level QAFold benchmark. Only the salted digests are
//! published at commit time. Each request samples fresh points after that.

use anyhow::{Context, Result, anyhow, bail, ensure};
use mikros_qafold::{ProtocolHash, Digest};
use mikros_qafold::{
    Prime65521, ShortBaseField, ShortExtensionField,
    koalabear::KoalaBear,
    qafold_short_pc::{ShortQaBaseRows, ShortQaFoldOpeningProof},
};
use qafold_binary_wrap_fixtures::{NativeOpening, coefficients, setup, statement};
use rand08::rngs::OsRng;
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fs, io::Write, path::Path};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prior {
    pub field: String,
    pub digests: Vec<[u8; 32]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Private {
    coefficients: Vec<u64>,
    salt: [u8; 32],
}

fn hiding_digest(root: &[u8; 32], salt: &[u8; 32]) -> [u8; 32] {
    let mut hash = ProtocolHash::new();
    for (label, value) in [
        (
            b"domain".as_slice(),
            b"parcomm/qafold/binary-wrap/hiding/v1".as_slice(),
        ),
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

pub fn commit(field: &str, count: usize, private_dir: &Path, public_file: &Path) -> Result<()> {
    ensure!(count > 0, "empty native commitment batch");
    let (digests, private) = match field {
        "f65521-ext8" => commit_batch::<Prime65521>(count)?,
        "koalabear-ext4" => commit_batch::<KoalaBear>(count)?,
        _ => bail!("unknown native field"),
    };
    let prior = Prior {
        field: field.to_owned(),
        digests,
    };
    let mut directory = fs::DirBuilder::new();
    let mut options = fs::OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        directory.mode(0o700);
        options.mode(0o600);
    }
    directory.recursive(true).create(private_dir)?;
    let mut state = options
        .create_new(true)
        .write(true)
        .open(private_dir.join("coefficients-and-salts.json"))?;
    state.write_all(&serde_json::to_vec(&private)?)?;
    fs::File::create_new(public_file)?.write_all(&serde_json::to_vec(&prior)?)?;
    Ok(())
}

fn commit_batch<B: ShortBaseField>(count: usize) -> Result<(Vec<[u8; 32]>, Vec<Private>)> {
    let (pcs, pp) = setup::<B>().map_err(|e| anyhow!(e.to_string()))?;
    let mut roots = HashSet::new();
    let mut salts = HashSet::new();
    let mut digests = Vec::new();
    let mut private = Vec::new();
    for _ in 0..count {
        let message: Vec<B> = (0..pcs.n_witness)
            .map(|_| B::sample_uniform(&mut OsRng))
            .collect();
        let coefficients = message.iter().map(|x| x.to_canonical_u64()).collect();
        let (commitment, _) = pcs.commit_owned(&pp, message)?;
        let salt: [u8; 32] = rand::random();
        ensure!(roots.insert(commitment.root), "duplicate native root");
        ensure!(salts.insert(salt), "duplicate random salt");
        digests.push(hiding_digest(&commitment.root, &salt));
        private.push(Private { coefficients, salt });
    }
    Ok((digests, private))
}

pub fn open(prior: &Prior, private_dir: &Path) -> Result<Vec<([u8; 32], NativeOpening)>> {
    let private: Vec<Private> =
        serde_json::from_slice(&fs::read(private_dir.join("coefficients-and-salts.json"))?)?;
    ensure!(
        !private.is_empty() && private.len() == prior.digests.len(),
        "invalid batch size"
    );
    match prior.field.as_str() {
        "f65521-ext8" => open_batch::<Prime65521>(prior, private),
        "koalabear-ext4" => open_batch::<KoalaBear>(prior, private),
        _ => bail!("unknown native field"),
    }
}

fn open_batch<B: ShortBaseField>(
    prior: &Prior,
    private: Vec<Private>,
) -> Result<Vec<([u8; 32], NativeOpening)>> {
    let (pcs, pp) = setup::<B>().map_err(|e| anyhow!(e.to_string()))?;
    let mut results = Vec::new();
    let mut roots = HashSet::new();
    let mut salts = HashSet::new();
    for (idx, (row, expected)) in private.into_iter().zip(&prior.digests).enumerate() {
        ensure!(
            row.coefficients.len() == pcs.n_witness,
            "incorrect coefficient count"
        );
        let message = row
            .coefficients
            .into_iter()
            .map(|x| B::from_canonical_u64_checked(x).context("noncanonical coefficient"))
            .collect::<Result<Vec<_>>>()?;
        let (commitment, cache) = pcs.commit_owned(&pp, message)?;
        ensure!(
            roots.insert(commitment.root) && salts.insert(row.salt),
            "duplicate private row"
        );
        ensure!(
            hiding_digest(&commitment.root, &row.salt) == *expected,
            "opening {idx} disagrees with the prior commitment"
        );
        // Point generation is distinct from the native Fiat-Shamir draws.
        // A circuit rejection of a native transcript is never retried here.
        let point: Vec<B::Extension> = (0..pcs.n_witness.ilog2())
            .map(|_| B::Extension::from_basis_coefficients_fn(|_| B::sample_uniform(&mut OsRng)))
            .collect();
        let (value, proof) = pcs.open(&pp, &commitment, &point, cache)?;
        let decoded = ShortQaFoldOpeningProof::<B>::from_bytes(&proof.to_bytes()?)?;
        ensure!(
            pcs.verify(&pp, &commitment, &point, value, &decoded)?,
            "native verifier rejected opening {idx}"
        );
        let statement = statement::<B>(&prior.field, &pp, &commitment, &point, value)
            .map_err(|e| anyhow!(e.to_string()))?;
        ensure!(
            decoded.extension_rounds.is_empty()
                && decoded.base_vector.len() == statement.message_rows,
            "expected a single code level with a full terminal vector"
        );
        let codeword = match &decoded.top_round.rows {
            ShortQaBaseRows::AllRows {
                encoded_entries,
                n_rows,
                n_cols,
            } if *n_rows == statement.encoded_rows && *n_cols == statement.base_columns => {
                encoded_entries
            }
            _ => bail!("expected all top rows"),
        };
        results.push((
            row.salt,
            NativeOpening {
                statement,
                encoded_codeword: codeword.iter().map(|x| x.to_canonical_u64()).collect(),
                responses: decoded.responses.iter().map(coefficients::<B>).collect(),
                terminal: decoded.base_vector.iter().map(coefficients::<B>).collect(),
            },
        ));
    }
    Ok(results)
}
