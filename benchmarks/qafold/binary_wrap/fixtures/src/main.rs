use mikros_qafold::koalabear::KoalaBear;
use mikros_qafold::qafold_short_pc::{ShortQaBaseRows, ShortQaFoldOpeningProof};
use mikros_qafold::{Prime65521, ShortBaseField, ShortExtensionField, ShortFieldElement};
use qafold_binary_wrap_fixtures::{
    NativeCommitment, coefficients, read_commitment, setup, statement, verify_fixture,
};
use rand::{SeedableRng, rngs::StdRng};
use serde::Serialize;
use std::{env, error::Error, fs, path::Path, process::ExitCode};

const POINT_SEED: u64 = 0x504f_494e_5453;
const USAGE: &str = "usage: qafold-binary-wrap-fixtures {commit|open|generate|verify} DIRECTORY";

#[derive(Serialize)]
struct Witness {
    // Flat column-major message and authenticated codeword.
    message: Vec<u64>,
    encoded_codeword: Vec<u64>,
    responses: Vec<Vec<u64>>,
    terminal: Vec<Vec<u64>>,
}

fn reference_evaluation<B: ShortBaseField>(message: &[B], point: &[B::Extension]) -> B::Extension {
    // The raw PCS witness is a monomial coefficient table, so each basis
    // factor is either 1 or x_i. The first variable is the most significant.
    message
        .iter()
        .enumerate()
        .fold(B::Extension::zero(), |sum, (index, value)| {
            let weight = point.iter().copied().enumerate().fold(
                B::Extension::one(),
                |weight, (axis, coordinate)| {
                    if index & (1 << (point.len() - 1 - axis)) != 0 {
                        weight * coordinate
                    } else {
                        weight
                    }
                },
            );
            sum + B::Extension::from_base(*value) * weight
        })
}

fn write_json(path: &Path, data: &impl Serialize) -> Result<(), Box<dyn Error>> {
    let mut bytes = serde_json::to_vec_pretty(data)?;
    bytes.push(b'\n');
    fs::write(path, bytes)?;
    Ok(())
}

fn commit<B: ShortBaseField>(directory: &Path, name: &str) -> Result<(), Box<dyn Error>> {
    let (pcs, parameters) = setup::<B>()?;
    let modulus = i64::try_from(B::MODULUS)?;
    // Alternating signed coefficients fit both an i8 and i16 witness.
    let message: Vec<B> = (0..pcs.n_witness)
        .map(|index| {
            let magnitude = (index * 17 % 127) as i64 + 1;
            let signed = if index % 2 == 0 {
                magnitude
            } else {
                -magnitude
            };
            B::from_u64(signed.rem_euclid(modulus) as u64)
        })
        .collect();
    let private: Vec<_> = message
        .iter()
        .map(|value| value.to_canonical_u64())
        .collect();
    let (commitment, _) = pcs.commit_owned(&parameters, message)?;
    let public = NativeCommitment {
        field: name.into(),
        root: commitment.root,
    };
    let path = directory.join(name);
    fs::create_dir_all(&path)?;
    write_json(&path.join("coefficients.json"), &private)?;
    write_json(&path.join("commitment.json"), &public)?;
    println!(
        "{name}: committed {} native QAFold coefficients before opening",
        private.len()
    );
    Ok(())
}

fn open<B: ShortBaseField>(directory: &Path, name: &str) -> Result<(), Box<dyn Error>> {
    let (pcs, parameters) = setup::<B>()?;
    let path = directory.join(name);
    let committed = read_commitment(&path)?;
    if committed.field != name {
        return Err("the pre-opening field does not match the fixture".into());
    }
    let private: Vec<u64> =
        serde_json::from_reader(fs::File::open(path.join("coefficients.json"))?)?;
    if private.len() != pcs.n_witness {
        return Err("the pre-opening coefficient count does not match the fixture".into());
    }
    let message: Vec<B> = private
        .into_iter()
        .map(|entry| B::from_canonical_u64_checked(entry).ok_or("noncanonical coefficient"))
        .collect::<Result<_, _>>()?;
    // The native cache stays in memory, so regenerate it from the saved
    // coefficients and bind the opening to the previously committed root.
    let (commitment, cache) = pcs.commit_owned(&parameters, message.clone())?;
    if commitment.root != committed.root {
        return Err("the coefficients do not match the pre-opening commitment".into());
    }
    let mut rng = StdRng::seed_from_u64(POINT_SEED);
    let point: Vec<B::Extension> = (0..pcs.n_witness.ilog2())
        .map(|_| B::Extension::from_basis_coefficients_fn(|_| B::sample_uniform(&mut rng)))
        .collect();
    let (value, proof) = pcs.open(&parameters, &commitment, &point, cache)?;
    if value != reference_evaluation::<B>(&message, &point) {
        return Err("independent direct MLE evaluation disagreed".into());
    }
    let bytes = proof.to_bytes()?;
    let decoded = ShortQaFoldOpeningProof::<B>::from_bytes(&bytes)?;
    if !pcs.verify(&parameters, &commitment, &point, value, &decoded)? {
        return Err("native verifier did not accept the serialized opening".into());
    }
    if !decoded.extension_rounds.is_empty() {
        return Err("unexpected recursive code switch".into());
    }
    let public = statement::<B>(name, &parameters, &commitment, &point, value)?;
    let encoded = match &decoded.top_round.rows {
        ShortQaBaseRows::AllRows {
            encoded_entries,
            n_rows,
            n_cols,
        } if *n_rows == public.encoded_rows && *n_cols == public.base_columns => encoded_entries,
        _ => return Err("expected complete top codeword".into()),
    };
    let private = Witness {
        message: message.iter().map(|x| x.to_canonical_u64()).collect(),
        encoded_codeword: encoded.iter().map(|x| x.to_canonical_u64()).collect(),
        responses: decoded.responses.iter().map(coefficients::<B>).collect(),
        terminal: decoded.base_vector.iter().map(coefficients::<B>).collect(),
    };

    write_json(&path.join("statement.json"), &public)?;
    write_json(&path.join("witness.json"), &private)?;
    fs::write(path.join("proof.bin"), &bytes)?;
    println!(
        "{name}: generated native QAFold opening, {} coefficients, {} encoded rows, {} proof bytes",
        public.witness_size,
        public.encoded_rows,
        bytes.len()
    );
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let command = args.next().and_then(|arg| arg.into_string().ok());
    let dir = args.next().ok_or(USAGE)?;
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let directory = Path::new(&dir);
    match command.as_deref() {
        Some("commit" | "open" | "generate") => {
            if command.as_deref() != Some("open") {
                commit::<Prime65521>(directory, "f65521-ext8")?;
                commit::<KoalaBear>(directory, "koalabear-ext4")?;
            }
            if command.as_deref() != Some("commit") {
                open::<Prime65521>(directory, "f65521-ext8")?;
                open::<KoalaBear>(directory, "koalabear-ext4")?;
            }
        }
        Some("verify") => {
            for field in ["f65521-ext8", "koalabear-ext4"] {
                verify_fixture(&directory.join(field))?;
                println!(
                    "{field}: native verify passed; modified claim, root and terminal value rejected"
                );
            }
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("QAFold fixture generation and verification: {error}");
            ExitCode::FAILURE
        }
    }
}
