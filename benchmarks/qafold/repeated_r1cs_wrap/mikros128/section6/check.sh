#!/usr/bin/env bash
# Exercise independent verification with no private inputs in the verifier directory.
set -euo pipefail
umask 077
[[ $# == 2 ]] || { echo "usage: bash check.sh BUILD_DIR NEW_RUN_DIR" >&2; exit 2; }
build=$(cd "$1" && pwd)
mkdir -- "$2"
cd "$2"
export PARCOMM_STREAM_MASK=1 PARCOMM_STREAM_CAP=1 PARCOMM_CUT_LOG=14
export PARCOMM_OUTER_TREE_CACHE_BYTES=268435456
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-4}
outer="$build/outer/release/section6-zk"
for field in f65521 koalabear; do
    native="$build/$field/release/examples/section6"
    mkdir -p "$field/public"
    "$native" demo --output "$field/private" > "$field/native.log"
    RAYON_NUM_THREADS=1 "$native" verify --output "$field/private" > "$field/check.log"
    cp "$field/private/public.json" "$field/public/public.json"
    /usr/bin/time -v -o "$field/wrap.resources" "$outer" prove "$field/public/public.json" "$field/private" "$field/public/proof.bin" > "$field/wrap.log"
    (
        cd "$field/public"
        export RAYON_NUM_THREADS=1
        /usr/bin/time -v -o ../verify.resources "$outer" verify public.json proof.bin > ../verify.log
        python3 - <<'PY'
from pathlib import Path
import json

def result(name):
    return json.loads(Path("../" + name + ".log").read_text().splitlines()[-1])

inner, outer, verifier = map(result, ("check", "wrap", "verify"))
native = result("native")
assert native["aux_pcs"] == "direct-rs-ligero" and native["aux_code_switches"] == 0
assert Path("../private/small.bin").read_bytes()[:8] == b"PCLIG001"
assert Path("proof.bin").read_bytes()[:8] == b"PCS6J002"
assert inner["verified"] and outer["verified"] and verifier["verified"]
assert inner["profile"]["native_openings"] == 2
assert inner["profile"]["authenticated_roots"] == 5
assert outer["proof_bytes"] == verifier["proof_bytes"] == Path("proof.bin").stat().st_size
print(verifier["field"], outer["wrapper_prover_seconds"], verifier["proof_bytes"],
      verifier["independent_verifier_seconds"])
statement = json.loads(Path("public.json").read_text())
assert statement["version"] == 2 and statement["config"]["merged_switches"] == 2
assert native["aux_interleave_log"] == statement["aux_interleave_log"]
statement["values"][0] ^= 1
Path("../wrong.json").write_text(json.dumps(statement))
body = bytearray(Path("proof.bin").read_bytes())
body[len(body) // 2] ^= 1
Path("../wrong.bin").write_bytes(body)
PY
        if "$outer" verify ../wrong.json proof.bin > ../wrong-statement.log 2>&1; then
            echo "accepted a different public statement" >&2
            exit 1
        fi
        grep -q "public statement mismatch" ../wrong-statement.log
        if "$outer" verify public.json ../wrong.bin > ../wrong-proof.log 2>&1; then
            echo "accepted a modified proof" >&2
            exit 1
        fi
        grep -q "FRI: Merkle tree error" ../wrong-proof.log
    )
done
