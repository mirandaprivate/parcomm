#!/usr/bin/env python3
"""Apply the Spartan allocation and wiring changes to a fresh v16 stream_cap tree."""
import argparse
from pathlib import Path
from textwrap import indent

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")
SRC = Path("binius/crates/spartan-prover/src")


def prepare(tree):
    if not tree.is_absolute():
        raise ValueError("expected an absolute tree path")
    root = tree.resolve(strict=True)
    if ((root / ".git").exists() or root in HERE.parents
            or not (root / SRC / "lib.rs").is_file()
            or "PCB3V016" not in (root / WRAP / "src/outer.rs").read_text(encoding="utf8")
            or "PARCOMM_STREAM_CAP" not in (root / WRAP / "src/outer_merkle.rs").read_text(encoding="utf8")):
        raise ValueError("expected a prepared v16 stream_cap tree")
    files = {}

    def edit(name, old, new, until=None):
        path = root / SRC / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"unexpected source {path}")
        if path not in files:
            files[path] = path.read_text(encoding="utf8")
        source = files[path]
        if source.count(old) != 1:
            raise ValueError(f"unexpected source at {name}: {old[:60]}")
        start = source.index(old)
        end = start + len(old) if until is None else source.index(until, start + len(old))
        files[path] = source[:start] + new + source[end:]

    lib, wiring = "lib.rs", "wiring.rs"
    edit(lib, "Allocator, BufferPool, VecLike", "Allocator, BufferPool, CollectIntoAllocVec, VecLike")
    edit(lib, "\tMulConstraint, Witness, WitnessIndex, WitnessSegment,", "\tMulConstraint, Witness, WitnessIndex,")
    edit(lib, "\twiring::evaluate_wiring_mle_public,\n", "")
    edit(lib, "let precommit_wiring_transpose = WiringTranspose::transpose(", """let [precommit_wiring_transpose, private_wiring_transpose] = wiring::committed_transposes(
			constraint_system.precommit_size(),
			constraint_system.private_size(),
			constraint_system.mul_constraints(),
		);
""", "\t\tSelf {")
    edit(lib, "let public_eval = evaluate_wiring_mle_public(", "let public_eval = wiring::public_contribution(")
    edit(lib, "\t\t// Compute the mask folding polynomial", "\t\tdrop(r_x_tensor);\n\n\t\t// Compute the mask folding polynomial")
    edit(lib, "\tlet mut packed = alloc.alloc::<P>(packed_len);", """	assert!(private.len() <= 1 << log_private);
	let packed = if log_private < P::LOG_WIDTH {
		let mut word = alloc.alloc::<P>(1);
		let padding = repeat_n(F::ZERO, (1 << log_private) - private.len());
		word.push(P::from_scalars(chain!(private.iter().copied(), padding)));
		word
	} else {
		// Write each packed word once, including any zero padding after the
		// real prefix. from_scalars zero-pads a partial final word.
		(0..packed_len)
			.into_par_iter()
			.map(|idx| {
				let start = idx * P::WIDTH;
				if start >= private.len() {
					return P::zero();
				}
				let end = (start + P::WIDTH).min(private.len());
				P::from_scalars(private[start..end].iter().copied())
			})
			.collect_into_alloc_vec(alloc)
	};

""", "\tlet mut buffer = FieldBuffer::new(log_private, packed);")
    edit(wiring, "impl WiringTranspose {", (HERE / "wiring.rs").read_text(encoding="utf8") + "\nimpl WiringTranspose {")
    edit(wiring, "\tpub fn transpose(", "\t#[cfg(test)]\n\tpub fn transpose(")
    edit(wiring, "\tconst fn get_a(", "", "\tlet n_constraints = mul_constraints.len();")
    edit(wiring, "\t\t\tfor (dst, get_operand) in [", """			let eval = |operand| {
				eval_operand(public, &precommit_packed, &private_packed, operand)
			};
			a_i.write(P::from_iter(constraints_chunk.iter().map(|row| eval(&row.a))));
			b_i.write(P::from_iter(constraints_chunk.iter().map(|row| eval(&row.b))));
			c_i.write(P::from_iter(constraints_chunk.iter().map(|row| eval(&row.c))));
""", "\t\t});\n\n\t// SAFETY:")
    test = "\t#[test]\n\tfn test_wiring_transpose_equivalence()"
    edit(wiring, test, indent((HERE / "tests.rs").read_text(encoding="utf8"), "\t") + "\n" + test)
    edit("wrapper/zk_wrapped_prover_channel.rs", "\t\t// Both the inner and outer proofs",
         "\t\tdrop(witness);\n\t\tdrop(precommit_packed);\n\t\t// Both the inner and outer proofs")

    for path, source in files.items():
        path.write_text(source, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
