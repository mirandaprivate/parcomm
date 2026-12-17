#!/usr/bin/env python3
"""Install the optional streaming ZK mask encoder in a disposable v14 tree."""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path("binius/crates/iop-prover/src/fri/encode.rs")
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")


def prepare(tree):
    tree = tree.resolve(strict=True)
    path = tree / SOURCE
    if ((tree / ".git").exists() or tree in HERE.parents
            or not (tree / "b3-v7-source.sha256").is_file()
            or not (tree / WRAP / "opening_gadgets/offset_suffix.rs").is_file()
            or not path.is_file() or path.resolve() != path):
        raise ValueError("expected a disposable v14 tree")
    text = path.read_text(encoding="utf8")
    old = '''    static DIRECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if params.rs_code().log_inv_rate() == 1 && log_len >= P::LOG_WIDTH
        && *DIRECT.get_or_init(|| std::env::var("PARCOMM_DIRECT_FRI").as_deref().unwrap_or("1") == "1")
    {'''
    anchor = 'let gen_mask_scope = tracing::debug_span!("Generate random mask").entered();'
    if text.count(old) != 1 or text.count(anchor) != 1 or "PARCOMM_STREAM_MASK" in text:
        raise ValueError("expected the original direct masked FRI path")
    # Keep the old RNG draw and fallback encoder unchanged when switched off.
    branch = '''static DIRECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let direct = params.rs_code().log_inv_rate() == 1 && log_len >= P::LOG_WIDTH
        && *DIRECT.get_or_init(|| std::env::var("PARCOMM_DIRECT_FRI").as_deref().unwrap_or("1") == "1");
    if direct && log_len >= P::LOG_WIDTH + 2
        && *STREAM.get_or_init(|| std::env::var("PARCOMM_STREAM_MASK").as_deref().unwrap_or("1") == "1")
    {
        return stream_mask(ntt, message, &mut rng, alloc);
    }

    '''
    text = text.replace(old, "    if direct {").replace(anchor, branch + anchor)
    text += "\n" + (HERE / "stream_mask.rs").read_text(encoding="utf8")
    path.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
