use anyhow::{Result, bail};
use parcomm_repeated_r1cs_wrap::collection::section6::{
    prove, prove_batch, register, verify, verify_batch, verify_registered, verify_registration,
};
use std::{env, path::Path};

fn main() -> Result<()> {
    run(&env::args_os().skip(1).collect::<Vec<_>>())
}

pub fn run(args: &[std::ffi::OsString]) -> Result<()> {
    let result = match args {
        [op, public, private, proof] if op == "prove" => {
            prove(Path::new(public), Path::new(private), Path::new(proof))?
        }
        [op, public, proof] if op == "verify" => verify(Path::new(public), Path::new(proof))?,
        [op, public, private, proof] if op == "register" => {
            register(Path::new(public), Path::new(private), Path::new(proof))?
        }
        [op, public, proof] if op == "verify-registration" => {
            verify_registration(Path::new(public), Path::new(proof))?
        }
        [op, prior, registration, reg_proof, rest @ ..]
            if op == "verify-registered" && !rest.is_empty() && rest.len() % 2 == 0 =>
        {
            let items: Vec<_> = rest
                .chunks_exact(2)
                .map(|c| (Path::new(&c[0]), Path::new(&c[1])))
                .collect();
            verify_registered(
                Path::new(prior),
                Path::new(registration),
                Path::new(reg_proof),
                &items,
            )?
        }
        [op, rest @ ..] if op == "prove-batch" && !rest.is_empty() && rest.len() % 3 == 0 => {
            let items: Vec<_> = rest
                .chunks_exact(3)
                .map(|c| (Path::new(&c[0]), Path::new(&c[1]), Path::new(&c[2])))
                .collect();
            prove_batch(&items)?
        }
        [op, rest @ ..] if op == "verify-batch" && !rest.is_empty() && rest.len() % 2 == 0 => {
            let items: Vec<_> = rest
                .chunks_exact(2)
                .map(|c| (Path::new(&c[0]), Path::new(&c[1])))
                .collect();
            verify_batch(&items)?
        }
        _ => bail!(
            "usage:\n  section6-zk verify-registered TRUSTED_PRIOR.json REG_PUBLIC.json reg_proof.bin EXPECTED_1.json PROOF_1.bin ...\n  section6-zk register REG_PUBLIC.json PRIVATE_DIR reg_proof.bin\n  section6-zk verify-registration REG_PUBLIC.json reg_proof.bin\n  section6-zk prove PUBLIC.json PRIVATE_DIR proof.bin\n  section6-zk verify PUBLIC.json proof.bin\n  section6-zk prove-batch PUBLIC_1.json PRIVATE_1 PROOF_1.bin ...\n  section6-zk verify-batch PUBLIC_1.json PROOF_1.bin ...\nUse independently authenticated TRUSTED_PRIOR and EXPECTED files. Only verify-registered checks both proofs together."
        ),
    };
    println!("{result}");
    Ok(())
}
