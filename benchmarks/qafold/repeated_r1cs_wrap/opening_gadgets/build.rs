//! Reuse the archived verifier without changing its pinned legacy build.
use std::{env, fs, path::PathBuf};

const COPY_CONSTANTS: &str = r#"        for (index, &constant) in self
            .circuit
            .constraint_system()
            .constants
            .iter()
            .enumerate()
        {
            filler.value_vec_mut()[ValueIndex(index as u32)] = constant;
        }
"#;

fn replace_once(source: &mut String, old: &str, new: &str) {
    assert_eq!(
        source.matches(old).count(),
        1,
        "shared verifier changed, review the Binius adapter for {old:?}"
    );
    *source = source.replacen(old, new, 1);
}

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for name in ["model_collection.rs", "model_pcs.rs"] {
        let file = format!("../../binary_wrap/src/{name}");
        println!("cargo:rerun-if-changed={file}");
        let mut source = fs::read_to_string(&file)
            .expect("read shared verifier")
            .replace("\r\n", "\n")
            .replace("//!", "//");
        // The current frontend initializes all constants in
        // Circuit::populate_wire_witness and exposes only inout columns to M4.
        replace_once(&mut source, COPY_CONSTANTS, "");
        if name == "model_collection.rs" {
            replace_once(
                &mut source,
                "use binius_core::constraint_system::ValueIndex;\n",
                "",
            );
            replace_once(
                &mut source,
                "        Ok(Self {\n            circuit: builder.build(),",
                "        crate::dispatch::finalize(&builder, &commitment.digest, &shape.rounds);\n        Ok(Self {\n            circuit: builder.build(),",
            );
        } else {
            replace_once(
                &mut source,
                "use binius_core::{Word, constraint_system::ValueIndex};",
                "use binius_core::Word;",
            );
        }
        fs::write(out.join(name), source).expect("write verifier adapter");
    }
}
