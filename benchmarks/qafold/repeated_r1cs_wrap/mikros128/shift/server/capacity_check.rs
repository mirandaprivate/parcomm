//! Compile only the public relation. This is never a proof or a verification result.
use anyhow::{Result, ensure};
use parcomm_repeated_r1cs_wrap::outer;
use std::{env,fs,path::Path};
fn main() -> Result<()> {
    ensure!(outer::BACKEND == "parcomm-single-packed-v10", "unexpected backend");
    let dir = env::args_os().nth(1).expect("directory of public statements");
    let dir = Path::new(&dir);
    let statement = outer::Statement::new(
        serde_json::from_slice(&fs::read(dir.join("zk-commitment.json"))?)?,
        serde_json::from_slice(&fs::read(dir.join("zk-claims.json"))?)?,
    )?;
    let verifier = statement.verifier()?;
    println!("CAPACITY_OK compile={:?} setup={:?}", verifier.compile, verifier.setup);
    Ok(())
}
