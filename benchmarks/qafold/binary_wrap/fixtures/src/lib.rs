use mikros_qafold::koalabear::KoalaBear;
use mikros_qafold::qafold_short_pc::{
    ShortQaBaseRows, ShortQaFoldCommitment, ShortQaFoldOpeningProof, ShortQaFoldParameters,
};
use mikros_qafold::{
    Prime65521, ShortBaseField, ShortExtensionField, ShortFieldElement, ShortQaFoldPC,
};
use rand::{SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use std::{error::Error, fs, path::Path};

const MESSAGE_ROWS: usize = 2;
const EXTENSION_COLUMNS: usize = 2;
const TOP_INDEX: usize = 2;
const SECURITY_BITS: usize = 100;
const SETUP_SEED: u64 = 0x5141_464f_4c44;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeCommitment {
    pub field: String,
    pub root: [u8; 32],
}

/// Read the pre-opening commitment without loading coefficients or a proof.
pub fn read_commitment(directory: &Path) -> Result<NativeCommitment, Box<dyn Error>> {
    let file = fs::File::open(directory.join("commitment.json"))?;
    let commitment: NativeCommitment = serde_json::from_reader(file)?;
    match commitment.field.as_str() {
        "f65521-ext8" | "koalabear-ext4" => Ok(commitment),
        _ => Err("unknown fixture field".into()),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Statement {
    pub format_version: u32,
    pub field: String,
    pub modulus: u64,
    pub base_bytes: usize,
    pub extension_degree: usize,
    pub witness_size: usize,
    pub extension_columns: usize,
    pub message_rows: usize,
    pub encoded_rows: usize,
    pub base_columns: usize,
    pub security_bits: usize,
    pub terminal_message_limit: usize,
    pub setup_seed: u64,
    pub parameter_digest: [u8; 32],
    pub root: [u8; 32],
    pub point: Vec<Vec<u64>>,
    pub value: Vec<u64>,
    // One row per encoded coordinate, one column per message coordinate.
    pub generator: Vec<Vec<u64>>,
}

pub fn setup<B: ShortBaseField>()
-> Result<(ShortQaFoldPC<B>, ShortQaFoldParameters<B>), Box<dyn Error>> {
    let witness_size = MESSAGE_ROWS * EXTENSION_COLUMNS * B::EXTENSION_DEGREE;
    let pcs = ShortQaFoldPC::new(witness_size, EXTENSION_COLUMNS, TOP_INDEX, SECURITY_BITS)?
        .with_terminal_message_limit(MESSAGE_ROWS)?;
    let (parameters, _) = pcs.setup(&mut StdRng::seed_from_u64(SETUP_SEED))?;
    if parameters.sequence.codes().len() != 1 {
        return Err("expected one QA code level".into());
    }
    let encoded_rows = parameters.sequence.top_code()?.codeword_len()?;
    if parameters
        .sequence
        .num_queries(0, parameters.security_bits, encoded_rows)?
        != encoded_rows
    {
        return Err("the wrapper requires an all-rows query policy".into());
    }
    Ok((pcs, parameters))
}

pub fn coefficients<B: ShortBaseField>(value: &B::Extension) -> Vec<u64> {
    value
        .basis_coefficients()
        .iter()
        .map(|value| value.to_canonical_u64())
        .collect()
}

fn decode_extension<B: ShortBaseField>(limbs: &[u64]) -> Result<B::Extension, Box<dyn Error>> {
    if limbs.len() != B::EXTENSION_DEGREE {
        return Err("unexpected extension degree".into());
    }
    let digits = limbs
        .iter()
        .map(|&limb| B::from_canonical_u64_checked(limb).ok_or("noncanonical limb"))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(B::Extension::from_basis_coefficients_fn(|index| {
        digits[index]
    }))
}

pub fn statement<B: ShortBaseField>(
    name: &str,
    pp: &ShortQaFoldParameters<B>,
    commitment: &ShortQaFoldCommitment,
    point: &[B::Extension],
    value: B::Extension,
) -> Result<Statement, Box<dyn Error>> {
    let top = pp.sequence.top_code()?;
    let message_rows = top.message_len();
    let encoded_rows = top.codeword_len()?;
    let mut generator = vec![vec![0; message_rows]; encoded_rows];
    let mut basis = vec![B::zero(); message_rows];
    let mut encoded = vec![B::zero(); encoded_rows];
    for column in 0..message_rows {
        basis[column] = B::one();
        top.encode_base_into(&basis, &mut encoded)?;
        basis[column] = B::zero();
        for (row, value) in generator.iter_mut().zip(&encoded) {
            row[column] = value.to_canonical_u64();
        }
    }
    Ok(Statement {
        format_version: 1,
        field: name.into(),
        modulus: B::MODULUS.try_into()?,
        base_bytes: B::CANONICAL_BYTES,
        extension_degree: B::EXTENSION_DEGREE,
        witness_size: pp.sequence.witness_size(),
        extension_columns: EXTENSION_COLUMNS,
        message_rows,
        encoded_rows,
        base_columns: pp.sequence.base_columns()?,
        security_bits: pp.security_bits,
        terminal_message_limit: pp.sequence.terminal_message_limit(),
        setup_seed: SETUP_SEED,
        parameter_digest: pp.parameter_digest,
        root: commitment.root,
        point: point.iter().map(coefficients::<B>).collect(),
        value: coefficients::<B>(&value),
        generator,
    })
}

/// Parsed canonical opening values. The fields come from proof.bin, with no
/// dependency on the generator's separate witness.json.
pub struct NativeOpening {
    pub statement: Statement,
    pub encoded_codeword: Vec<u64>,
    pub responses: Vec<Vec<u64>>,
    pub terminal: Vec<Vec<u64>>,
}

/// Reconstruct the fixed QA parameters using only the field name.
/// The returned root, point and value are zero placeholders.
pub fn public_setup(field: &str) -> Result<Statement, Box<dyn Error>> {
    fn for_field<B: ShortBaseField>(field: &str) -> Result<Statement, Box<dyn Error>> {
        let (pcs, pp) = setup::<B>()?;
        let root = ShortQaFoldCommitment { root: [0; 32] };
        let point = vec![B::Extension::zero(); pcs.n_witness.ilog2() as usize];
        statement::<B>(field, &pp, &root, &point, B::Extension::zero())
    }
    match field {
        "f65521-ext8" => for_field::<Prime65521>(field),
        "koalabear-ext4" => for_field::<KoalaBear>(field),
        _ => Err("unknown fixture field".into()),
    }
}

pub fn load_verified(directory: &Path) -> Result<NativeOpening, Box<dyn Error>> {
    load_fixture(directory, false)
}

/// Standalone fixture verification, including three negative native checks.
pub fn verify_fixture(directory: &Path) -> Result<NativeOpening, Box<dyn Error>> {
    load_fixture(directory, true)
}

fn load_fixture(directory: &Path, check_rejections: bool) -> Result<NativeOpening, Box<dyn Error>> {
    let expected: Statement =
        serde_json::from_reader(fs::File::open(directory.join("statement.json"))?)?;
    let bytes = fs::read(directory.join("proof.bin"))?;
    match expected.field.as_str() {
        "f65521-ext8" => {
            load_native::<Prime65521>(expected, "f65521-ext8", &bytes, check_rejections)
        }
        "koalabear-ext4" => {
            load_native::<KoalaBear>(expected, "koalabear-ext4", &bytes, check_rejections)
        }
        _ => Err("unknown fixture field".into()),
    }
}

fn load_native<B: ShortBaseField>(
    expected: Statement,
    name: &str,
    bytes: &[u8],
    check_rejections: bool,
) -> Result<NativeOpening, Box<dyn Error>> {
    let (pcs, parameters) = setup::<B>()?;
    let commitment = ShortQaFoldCommitment {
        root: expected.root,
    };
    let point: Vec<_> = expected
        .point
        .iter()
        .map(|limbs| decode_extension::<B>(limbs))
        .collect::<Result<_, _>>()?;
    let value = decode_extension::<B>(&expected.value)?;
    if statement::<B>(name, &parameters, &commitment, &point, value)? != expected {
        return Err("public statement does not match regenerated parameters".into());
    }
    let proof = ShortQaFoldOpeningProof::<B>::from_bytes(bytes)?;
    if !pcs.verify(&parameters, &commitment, &point, value, &proof)? {
        return Err("native verifier rejected the opening".into());
    }
    if !proof.extension_rounds.is_empty() || proof.base_vector.len() != expected.message_rows {
        return Err("expected one code level and a complete terminal vector".into());
    }
    let codeword = match &proof.top_round.rows {
        ShortQaBaseRows::AllRows {
            encoded_entries,
            n_rows,
            n_cols,
        } if *n_rows == expected.encoded_rows && *n_cols == expected.base_columns => {
            encoded_entries
        }
        _ => return Err("expected the complete top codeword".into()),
    };
    if check_rejections {
        let accepts = |root, claim, opening| {
            pcs.verify(&parameters, root, &point, claim, opening)
                .unwrap_or(false)
        };
        let mut altered_root = commitment;
        altered_root.root[0] ^= 1;
        let mut altered_proof = proof.clone();
        altered_proof.base_vector[0] += B::Extension::one();
        if accepts(&commitment, value + B::Extension::one(), &proof)
            || accepts(&altered_root, value, &proof)
            || accepts(&commitment, value, &altered_proof)
        {
            return Err("native verifier accepted a tampered opening".into());
        }
    }
    Ok(NativeOpening {
        statement: expected,
        encoded_codeword: codeword
            .iter()
            .map(|entry| entry.to_canonical_u64())
            .collect(),
        responses: proof.responses.iter().map(coefficients::<B>).collect(),
        terminal: proof.base_vector.iter().map(coefficients::<B>).collect(),
    })
}
