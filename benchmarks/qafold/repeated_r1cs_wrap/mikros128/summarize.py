"""Validate the two separate experiments and summarize timings without mixing scopes."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def require(test, message):
    if not test:
        raise ValueError(message)


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def wrappers(root):
    rows = []
    for field in ("f65521-ext8", "koalabear-ext4"):
        reference = None
        for version in (7, 8, 9):
            key = f"{field}-v{version}"
            rec = json.loads((root / (key + ".json")).read_bytes())
            w = rec["wrapper"]
            proof = (root / key / "proof.bin").read_bytes()
            require(rec["verified"] and rec["shared_native"] and rec["zk"] and
                    rec["field"] == field and w["backend"] == f"parcomm-matrix-outer-v{version}" and
                    w["verified"] and rec["verifier"]["verified"] and rec["verifier_threads"] == 1 and
                    rec["native"]["merged_switches"] == w["decide_levels"] == 2 and
                    w["outer_pcs"] == "masked-additive-fri-ghash128" and
                    hashlib.sha256(proof).hexdigest() == rec["proof_sha256"] and
                    len(proof) == rec["proof_bytes"] == rec["verifier"]["proof_bytes"] and
                    proof[:8] == f"PCB3V{version:03}".encode(), key)
            inputs = [(root / key / name).read_bytes() for name in ("zk-commitment.json", "zk-claims.json")]
            if not reference:
                reference = inputs, rec["native"], w["wrapper_prover_seconds"]
            require((inputs, rec["native"]) == reference[:2], key + " input mismatch")
            if version > 7:
                rejected = json.loads((root / (key + "-rejections.json")).read_bytes())
                require(set(rejected) == {"switch_policy", "bit_flip", "projection_flip"} |
                        {f"v{i}" for i in (7, 8, 9) if i != version}, key + " missing rejection")
            trace, timings, phases = [], [], {}
            for line in rec["profile"]:
                fields = dict(t.split("=") for t in line.split())
                if "chip" in fields:
                    require(int(fields["chip"]) == len(trace), key)
                    trace.append(int(fields["trace_elements"]))
                elif "m4_chip" in fields:
                    require(int(fields["m4_chip"]) == len(timings), key)
                    timings.append(float(fields["populate_and_prove_s"]))
                else:
                    phases.update({k: float(v) for k, v in fields.items()})
            # Same order as Batches::range in src/binding.rs.
            sizes = [w[k] for k in ("control_shards", "hash_batches", "product_batches",
                                    "sum_batches", "dot_batches")]
            require(len(trace) == len(timings) == sum(sizes), key + " incomplete chip profile")
            total = w["wrapper_prover_seconds"]
            row = dict(field=field, version=version, threads=rec["prover_threads"],
                       wrap_s=total, delta_vs_v7_pct=round((total / reference[2]-1)*100, 3),
                       wrapper_setup_s=w["zk_setup_seconds"]+w["circuit_setup_seconds"],
                       proof_KiB=len(proof)/1024, verify_s=rec["independent_verifier_seconds"],
                       verifier_setup_s=rec["verifier_setup_seconds"], wrapper_peak_GiB=w["peak_rss_kib"]/2**20,
                       witness_s=w["witness_seconds"], zk_prover_s=w["zk_prover_seconds"],
                       sums=w["modular_sums"], **phases)
            start = 0
            for name, n in zip(("control", "hash", "product", "sum", "dot"), sizes):
                row[name + "_trace"] = sum(trace[start:start+n])
                row[name + "_chip_s"] = round(sum(timings[start:start+n]), 9)
                start += n
            rows.append(row)
    return rows


def components(root):
    rows = []
    for op in ("sum16", "sum31", "ext8", "ext4", "dot8", "dot4", "blake3"):
        raw, optimized = map(json.loads, (root / (op + ".jsonl")).read_bytes().splitlines())
        require(raw["mode"] == "explicit" and optimized["mode"] == "inlined" and
                raw["gates"] == optimized["gates"] and raw["public_wires"] == optimized["public_wires"], op)
        for rec in (raw, optimized):
            require(rec["verified"] and rec["tamper_rejected"] and not rec["zero_knowledge"] and
                    rec["instances"] == 128 and rec["operation"] == op, op)
            rows.append(dict(**rec, speedup_vs_explicit=round(raw["prover_ms"]/rec["prover_ms"], 3)))
    return rows


if __name__ == "__main__":
    path = Path(sys.argv[1])
    outer = wrappers(path / "results")
    packed = components(path / "mikros")
    save_csv(path / "wrappers.csv", outer)
    save_csv(path / "components.csv", packed)
    print(f"Checked {len(outer)} masked wrappers, {len(packed)} non-hiding component proofs")
