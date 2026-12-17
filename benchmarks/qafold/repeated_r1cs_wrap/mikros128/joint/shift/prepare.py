#!/usr/bin/env python3
"""Stream Shift weights into their final packs and avoid scans of public padding."""
import argparse
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")
SHIFT = Path("binius/crates/prover/src/protocols/shift")


def prepare(tree):
    if not tree.is_absolute():
        raise ValueError("expected an absolute path to an isolated stream_cap tree")
    root = tree.resolve(strict=True)
    if ((root / ".git").exists() or root in HERE.parents
            or not (root / "b3-v7-source.sha256").is_file()
            or "PCB3V016" not in (root / WRAP / "src/outer.rs").read_text(encoding="utf8")
            or "merkle_stream_trees" not in (root / WRAP / "src/outer_merkle.rs").read_text(encoding="utf8")):
        raise ValueError("expected a prepared stream_cap v16 tree")
    shared = root / SHIFT / "key_collection/shared.rs"
    phase = root / SHIFT / "phase_2.rs"
    for path, digest in (
        (shared, "cf54b32173c02a473e181b1bf4225ae8be430208a530ec384050d8b10354c967"),
        (phase, "02bceb13d37affa5049d7013d8c0ed1992ae094d613a2b6045a96e46d2c04aee"),
    ):
        if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected stream_cap Shift source: {path}")

    code = shared.read_text(encoding="utf8")
    code = code.replace("\t\t\tvalues.resize(capacity, P::default());\n", "")
    start = code.index("\t\t\t\tlet end = first + part.instances")
    stop = code.index("\t\t\tFieldBuffer::new(log, values)", start)
    code = code[:start] + (HERE / "monster.rs").read_text(encoding="utf8") + code[stop:]
    # Share the same weighted reduction between crossing packs and complete runs.
    start = code.index("\t\t\t\tfor key in self.segment.word_keys(index % width)")
    stop = code.index("\t\t\t} else {", start)
    body = code[start:stop].replace("index % width", "index").replace("&offsets,", "offsets,")
    code = code[:start] + "\t\t\t\treturn self.run_word(index % width, &offsets, scalars, prepared);\n" + code[stop:]
    marker = "\t#[inline(always)]\n\tfn word("
    helper = """	#[inline(always)]
	fn run_word(&self, index: usize, offsets: &[usize; 14], scalars: &[F],
		prepared: &PreparedOperandClaims<F>) -> F {
		let mut total = <F as WideMul>::Output::default();
		let stride = prepared.operand_weights.len();
""" + "".join(line[2:] for line in body.splitlines(keepends=True)) + """		F::reduce(total)
	}

"""
    code = code.replace(marker, helper + marker)

    src = phase.read_text(encoding="utf8")
    # The external entry point accepts arbitrary packed buffers. Only the
    # internal call knows the declared length before zero extension.
    start = src.index("pub fn run_sumcheck<")
    stop = src.index("\t// The hidden pair is the dense one", start)
    sig = src[start:stop]
    inner = sig.replace("pub fn run_sumcheck<", "fn run_sumcheck_prefix<").replace(
        "\tpublic_words: &[Word],", "\tpublic_words: &[Word],\n\thidden_packs: usize,")
    src = src[:stop] + """	let hidden_packs = hidden_folded.as_ref().len();
	run_sumcheck_prefix(public_folded, hidden_folded, public_monster, hidden_monster,
		shift_ind_eval, public_words, hidden_packs, r_j, gamma, channel, alloc)
}

#[allow(clippy::too_many_arguments)]
""" + inner + src[stop:]
    src = src.replace("\n\trun_sumcheck(\n", "\n\trun_sumcheck_prefix(\n")
    src = src.replace("\t\twords.public,\n\t\tr_j,", """		words.public,
		words.hidden.len().div_ceil(P::WIDTH),
		r_j,""")
    src = src.replace("fn fold<F>(self, alpha: F)", "fn fold<F>(self, alpha: F, hidden_packs: usize)")
    src = src.replace("hidden\n\t\t\t.as_mut()\n", "hidden.as_mut()[..hidden_packs]\n")
    src = src.replace(".fold(alpha);", ".fold(alpha, hidden_packs);")
    src = src.replace("gamma: F,\n) -> RoundCoeffs<F>", "gamma: F,\n\thidden_packs: usize,\n) -> RoundCoeffs<F>")
    src = src.replace("(witness.hidden.as_ref(), monster.hidden.as_ref())",
                      "(&witness.hidden.as_ref()[..hidden_packs], &monster.hidden.as_ref()[..hidden_packs])")
    src = src.replace("first_round_coeffs(&witness, &monster, gamma);",
                      "first_round_coeffs(&witness, &monster, gamma, hidden_packs);")
    if src.count("hidden_packs") != 11 or code.count("fn run_word(") != 1:
        raise ValueError("unexpected Shift edits")
    shared.write_text(code, encoding="utf8", newline="\n")
    phase.write_text(src, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
