"""Insert the same timers around both versions in a disposable v10 tree."""
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve(strict=True)
src = root / "binius/crates/prover/src/protocols/intmul"
if ((root/".git").exists() or not (root/"b3-v7-source.sha256").exists()
        or not (src.parent/"shift/key_collection/shared.rs").is_file()):
    raise ValueError("expected an isolated shared-key v10 tree")

def instrument(file, spans):
    path = src / file
    text = path.read_text()
    if "native_imul_" in text:
        raise ValueError("timers already present")
    for name, before, after in spans:
        if text.count(before) != 1 or text.count(after) != 1:
            raise ValueError(f"ambiguous phase {name}")
        start = text.index(before)
        end = text.index(after, start) + len(after)
        text = (text[:start] + f"let tick_{name} = std::time::Instant::now();\n\t\t" +
                text[start:end] + f'\n\t\teprintln!("native_imul_{name}_s={{:.9}}", tick_{name}.elapsed().as_secs_f64());' +
                text[end:])
    path.write_text(text)

instrument("witness.rs", [
    ("fixed", "let fixed_base_tree_scope =", "drop(fixed_base_tree_scope);"),
    ("variable", "let variable_base_tree_scope =", "drop(variable_base_tree_scope);"),
])
instrument("prove.rs", [
    ("phase1", "// Phase 1: Prodcheck", "// Phase 2"),
    ("phase3", "// Phase 3\n", "// Phase 4"),
    ("fixed_check", "let prodcheck_guard =", "drop(prodcheck_guard);"),
    ("regather", "let regather_guard =", "drop(regather_guard);"),
    ("lookup", "let columns_guard =", "self.alloc,\n\t\t);"),
    ("fold", "let fold_guard =", "drop(fold_guard);"),
    ("final_check", "let batch_guard =", "drop(batch_guard);"),
])
