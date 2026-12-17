use anyhow::{Result, bail};
use parcomm_repeated_r1cs_wrap::collection::section6::{prove, verify};
use std::{env, path::Path};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let result = match args.as_slice() {
        [op, public, private, proof] if op == "prove" => {
            prove(Path::new(public), Path::new(private), Path::new(proof))?
        }
        [op, public, proof] if op == "verify" => verify(Path::new(public), Path::new(proof))?,
        _ => bail!(
            "usage: section6-zk prove PUBLIC.json PRIVATE_DIR proof.bin\n       section6-zk verify PUBLIC.json proof.bin"
        ),
    };
    println!("{result}");
    Ok(())
}
