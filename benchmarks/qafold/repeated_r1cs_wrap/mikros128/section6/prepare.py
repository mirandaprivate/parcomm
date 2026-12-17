#!/usr/bin/env python3
"""Add section6-zk to a disposable v16 joint tree, keeping model_zk intact."""
import argparse
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")
SINGLE_SHA256 = "8c86aaad676da68a788ea067e2bdc88e41e72684f6b17ce463934a033f2c2df6"


def adapt(source: str) -> str:
    """Reuse the prepared implicit templates, range checks and native proof path."""
    code = source.split("#[cfg(test)]\nmod tests {", 1)[0]

    def swap(before, after):
        nonlocal code
        if code.count(before) != 1:
            raise ValueError(f"unexpected v16 source near {before!r}")
        code = code.replace(before, after)

    swap("""    hidden::{self, Expected, Metadata, Prior, Private},
    model_collection::CollectionCircuit,
    model_wire::{ModelField, OpeningWitness},""", """    model_wire::ModelField,
    section6::{self, Control, Statement},""")
    swap("""    control: CollectionCircuit,
    metadata: Metadata,
    root_digest: [u8; 32],""", "    control: Control,")
    swap("        prior: &Prior,\n        expected: &Expected,", "        statement: &Statement,")
    swap("""        let ((control, metadata), schedule) =
            dispatch::collect_with_dots(|| hidden::prepare_shared::<F>(prior, expected))?;""",
         """        let (control, schedule) =
            dispatch::collect_with_dots(|| section6::prepare::<F>(statement))?;""")
    swap("match prior.field", "match statement.field")
    swap("&prior.digest", "&statement.value_root")
    swap("            metadata,\n            root_digest: prior.digest,\n", "")
    swap("""        data: &Private,
        root: &[u8; 32],
        salt: &[u8; 32],
        proof: &OpeningWitness<F>,""", "        private_dir: &std::path::Path,")
    swap("""        let values = self
            .control
            .fill_with(&self.root_digest, root, salt, proof, |filler| {
                self.metadata.fill(filler, data)
            })?
            .into_value_vec();""",
         "        let values = self.control.fill::<F>(private_dir)?.into_value_vec();")
    swap("            self.metadata,\n", "")
    return code + '#[path = "section6_api.rs"]\nmod api;\npub use api::{prove, verify};\n'


def prepare(tree: Path):
    tree = tree.resolve(strict=True)
    wrap = tree / WRAP
    src = wrap / "src"
    if ((tree / ".git").exists() or tree in HERE.parents
            or not (tree / "b3-v7-source.sha256").is_file()
            or not (wrap / "tests/check_joint_pcs.rs").is_file()):
        raise ValueError("expected a disposable tree after joint/prepare.py")
    cargo, collection = wrap / "Cargo.toml", src / "collection.rs"
    for file in (cargo, collection):
        if file != file.resolve(strict=True) or file.stat().st_nlink != 1:
            raise ValueError(f"expected a private copy of {file}")
    template = (src / "single.rs").read_bytes()
    if sha256(template).hexdigest() != SINGLE_SHA256:
        raise ValueError("unexpected single.rs, expected the prepared v16 joint implementation")
    manifest = cargo.read_text(encoding="utf8")
    if ('section6 = ["opening-gadgets/section6"]' not in manifest
            or 'outer-packed-guard = ["outer-blake3"]' not in manifest
            or "outer-section6" in manifest
            or "mod section6;" in collection.read_text(encoding="utf8")):
        raise ValueError("expected a fresh v16 tree with the section6 gadget feature")
    profile = Path("qafold/section6/ligero_profile.rs")
    output = {
        tree / profile: (HERE.parents[4] / profile).read_bytes(),
        src / "section6.rs": adapt(template.decode()).encode(),
        src / "section6_api.rs": (HERE / "api.rs").read_bytes(),
        src / "bin/section6-zk.rs": (HERE / "main.rs").read_bytes(),
    }
    for path in output:
        if path != path.resolve() or path.exists():
            raise ValueError(f"refusing to replace {path}")
    (tree / profile).parent.mkdir(exist_ok=True)
    for path, data in output.items():
        with path.open("xb") as handle:
            handle.write(data)
    # Register a sibling rather than replacing the old collection or version.
    with collection.open("a", encoding="utf8", newline="\n") as out:
        out.write('\n#[cfg(feature = "outer-section6")]\n#[path = "section6.rs"]\npub mod section6;\n')
    manifest = manifest.replace("[features]\n",
        '[features]\nouter-section6 = ["section6", "outer-packed-guard"]\n', 1)
    cargo.write_text(manifest + """
[[bin]]
name = "section6-zk"
path = "src/bin/section6-zk.rs"
required-features = ["outer-section6"]
""", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
