#!/usr/bin/env python3
"""Select Binius's BLAKE3 Merkle and Fiat-Shamir suite in the v15 outer proof only."""
import argparse
import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")


def prepare(tree):
    root = tree.resolve(strict=True)
    w = root / WRAP
    if ((root / ".git").exists() or w.resolve() in HERE.parents
            or not (root / "b3-v7-source.sha256").is_file()
            or not (w / "src/range_table.rs").is_file()):
        raise ValueError("expected a prepared v14 tree")
    files = {}

    def edit(rel, old, new, count=1):
        path = w / rel
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"unexpected source {path}")
        text = files.setdefault(path, path.read_text(encoding="utf8"))
        if text.count(old) != count:
            raise ValueError(f"source changed at {path}: {old[:50]}")
        files[path] = text.replace(old, new)

    edit("Cargo.toml", "outer-offset-suffix = [",
         'outer-blake3 = ["outer-offset-suffix"]\nouter-offset-suffix = [')
    edit("src/outer.rs", 'if cfg!(feature = "outer-offset-suffix") {\n    ("parcomm-single-packed-v14"',
         '''if cfg!(feature = "outer-blake3") {
    ("parcomm-single-packed-v15", b"PCB3V015", b"ParComm/Binary/collection-v4/single-packed/v15")
} else if cfg!(feature = "outer-offset-suffix") {
    ("parcomm-single-packed-v14"''')
    edit("src/outer.rs", "h.update([4u8, 3, 1]); }",
         '''h.update([4u8, 3, 1]); }
            // BLAKE3-256 for Merkle and Fiat-Shamir, 32-byte digests.
            if cfg!(feature = "outer-blake3") { h.update([3u8, 3, 32]); }''')
    edit("run_outer.py", "V14_PARAMS = [*V13_PARAMS, 4, 3, 1]",
         '''V14_PARAMS = [*V13_PARAMS, 4, 3, 1]
BACKENDS[15] = "parcomm-single-packed-v15"
V15_PARAMS = [*V14_PARAMS, 3, 3, 32]
BLAKE3_BACKENDS = {BACKENDS[15]}''')
    edit("run_outer.py", "10, 11, 12, 13, 14)", "10, 11, 12, 13, 14, 15)", 5)
    edit("run_outer.py", "14: V14_PARAMS}[version]", "14: V14_PARAMS, 15: V15_PARAMS}[version]")

    # Pin the same suite when planning the oracles, committing, reconstructing
    # cached trees, opening, and verifying. The proof never chooses its own suite.
    for source, uses in (("additive_fri", 2), ("native", 2), ("outer_merkle", 2), ("zk_iop", 1)):
        rel = f"src/{source}.rs"
        edit(rel, "use binius_hash::StdHashSuite;", '''#[cfg(feature = "outer-blake3")]
pub(crate) use binius_hash::Blake3HashSuite as OuterHashSuite;
#[cfg(not(feature = "outer-blake3"))]
pub(crate) use binius_hash::Sha256HashSuite as OuterHashSuite;
pub(crate) type OuterChallenger = binius_transcript::fiat_shamir::HasherChallenger<
    <OuterHashSuite as binius_hash::HashSuite>::LeafHash,
>;
pub const HASH_NAME: &str = if cfg!(feature = "outer-blake3") { "blake3-256" } else { "sha256" };''' if source == "additive_fri"
             else "use crate::additive_fri::{OuterChallenger, OuterHashSuite};")
        edit(rel, "StdHashSuite", "OuterHashSuite", uses)

        if source in ("zk_iop", "native"):
            edit(rel, "config::StdChallenger, ", "")
        else:
            edit(rel, "use binius_verifier::config::StdChallenger;\n", "")
        edit(rel, "StdChallenger", "OuterChallenger",
             dict(native=4, outer_merkle=8, zk_iop=3, additive_fri=3)[source])

    edit("src/bin/model_zk.rs", '"outer_pcs":"masked-additive-fri-ghash128",',
         '''"outer_merkle_hash":additive_fri::HASH_NAME, "outer_fiat_shamir":additive_fri::HASH_NAME,
                    "outer_pcs":"masked-additive-fri-ghash128",''', 2)
    policy = "def check_fri_policy(data):"
    edit("run_outer.py", policy, policy + '''
    if data.get("backend") in BLAKE3_BACKENDS:
        require(data.get("outer_merkle_hash") == data.get("outer_fiat_shamir") == "blake3-256",
                "outer hash suite mismatch")''')
    for phase in ("outer", "verify"):
        marker = f"{phase}.update(backend=backend, zk=True,"
        pad = " " * (8 if phase == "outer" else 4)
        edit("run_outer.py", marker, f"""if backend in BLAKE3_BACKENDS:
{pad}    {phase}.update(outer_merkle_hash=data["outer_merkle_hash"], outer_fiat_shamir=data["outer_fiat_shamir"])
{pad}{marker}""")
    ast.parse(files[w / "run_outer.py"])

    # Test the underlying proof, independent of the version check in the frame.
    anchor = "    #[test]\n    fn native_single_matches_standard_zk_verifier()"
    edit("src/native.rs", anchor, '''    #[cfg(feature = "outer-blake3")]
    #[test]
    fn reject_mixed_outer_hashes_below_frame() -> Result<()> {
        use binius_hash::{Blake3HashSuite, Sha256HashSuite};
        use binius_transcript::fiat_shamir::HasherChallenger;
        type Blake3Challenger =
            HasherChallenger<<Blake3HashSuite as binius_hash::HashSuite>::LeafHash>;
        let (cs, witness) = fixture(true)?;
        let blake = ZKVerifier::<Blake3HashSuite>::setup(cs.clone(), LOG_RATE)?;
        let sha = ZKVerifier::<Sha256HashSuite>::setup(cs.clone(), LOG_RATE)?;
        let verifier = Verifier::new(cs)?;
        let proof = Prover::new(&verifier)?.prove(&verifier, &witness)?;
        let words: [Word; 8] = witness.inout().try_into()?;
        let mut good = VerifierTranscript::new(Blake3Challenger::default(), proof.clone());
        blake.verify(&words, &mut good)?;
        good.finalize()?;

        let mut wrong_tree = VerifierTranscript::new(Blake3Challenger::default(), proof.clone());
        assert!(sha.verify(&words, &mut wrong_tree).is_err());
        let mut wrong_fs =
            VerifierTranscript::new(binius_verifier::config::StdChallenger::default(), proof);
        assert!(blake.verify(&words, &mut wrong_fs).is_err());
        Ok(())
    }

''' + anchor)
    for path, text in files.items():
        path.write_text(text, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
