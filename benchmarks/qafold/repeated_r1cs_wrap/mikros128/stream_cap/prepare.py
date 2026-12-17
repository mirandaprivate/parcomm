#!/usr/bin/env python3
"""Bound temporary Merkle allocations in an isolated v16 prover."""
import argparse
from pathlib import Path
from textwrap import indent

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")
HASH = Path("binius/crates/hash-prover/src")


def prepare(tree):
    root = tree.resolve(strict=True)
    if ((root / ".git").exists() or root in HERE.parents
            or not (root / "b3-v7-source.sha256").is_file()
            or "PCB3V016" not in (root / WRAP / "src/outer.rs").read_text()):
        raise ValueError("expected a prepared v16 tree")
    files = {}

    def edit(name, old, new):
        path = root / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"unexpected source {path}")
        source = files.setdefault(path, path.read_text(encoding="utf8"))
        if source.count(old) != 1:
            raise ValueError(f"unexpected source at {name}: {old[:60]}")
        files[path] = source.replace(old, new)

    m = WRAP / "src/outer_merkle.rs"
    edit(m, "    cut_log: Option<usize>,", "    cut_log: Option<usize>,\n    stream_from: usize,")
    edit(m, "    budget: usize,\n    build:", "    budget: usize,\n    stream_trees: usize,\n    build:")
    edit(m, "            build: Duration::ZERO,", "            stream_trees: 0,\n                build: Duration::ZERO,")
    edit(m, '            "merkle_build_s=', '            "merkle_stream_trees={} merkle_build_s=')
    edit(m, '            self.build.as_secs_f64(),', '            self.stream_trees,\n            self.build.as_secs_f64(),')
    edit(m, '            cut_log: std::env::var', '''            stream_from: if std::env::var("PARCOMM_STREAM_CAP").as_deref() == Ok("0") {
                usize::MAX
            } else {
                20
            },
            cut_log: std::env::var''')
    edit(m, "impl Cap {", (HERE / "cap.rs").read_text() + "\nimpl Cap {")
    marker = "        let (commitment, tree) = Tree::new().commit_field_buffer(data, log_leaf_size);"
    edit(m, marker, '''        let depth = data.log_len() - log_leaf_size;
        if let Some(log) = self.cut_log.filter(|&k| {
            depth >= self.stream_from && depth >= k + 2
                && ((2usize << k) - 1) * size_of::<ProverDigest<F, Tree>>() <= self.cache_remaining
        }) {
            let cap = build_cap(data, log_leaf_size, log);
            let root = cap.nodes[0];
            let used = std::mem::size_of_val(&*cap.nodes);
            self.cache_remaining -= used;
            if let (Some(profile), Some(start)) = (&mut self.profile, start) {
                profile.build += start.elapsed();
                profile.cached_bytes += used;
                profile.stream_trees += 1;
                // Count all logical nodes, independent of their lifetimes.
                profile.node_bytes += ((2u128 << depth) - 1) * size_of::<ProverDigest<F, Tree>>() as u128;
            }
            self.transcript.message().write(&root);
            return Handle::Recompute { root, cap: Some(cap), depth, log_leaf_size };
        }
''' + marker)
    test = "    #[test]\n    fn cap_matches_reference_including_duplicate_nonmonotone_queries()"
    edit(m, test, indent((HERE / "cap_tests.rs").read_text(), "    ") + "\n" + test)

    # The outer tree already splits over subtrees. Keep 16-lane BLAKE3
    # compression in the same worker through the last ten levels.
    edit(HASH / "binary_merkle_tree.rs", "const SUBTREE_LOG_DEPTH: usize = 6;",
         "const SUBTREE_LOG_DEPTH: usize = 10;")
    marker = "\t\t// Fold " + chr(96) + "LANES" + chr(96) + " pairs per batch."
    edit(HASH / "blake3/portable.rs", marker, '''		if out.len() <= 512 {
			for (src, dst) in inputs.chunks(2 * LANES).zip(out.chunks_mut(LANES)) {
				compress_node_pairs::<LANES>(src, dst);
			}
			return;
		}
''' + marker)
    for path, text in files.items():
        path.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
