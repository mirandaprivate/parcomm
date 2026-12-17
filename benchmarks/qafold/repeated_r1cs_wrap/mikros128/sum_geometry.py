"""Predict only modular-sum layout from the four historical BLAKE3 v7 traces."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from summarize import require, save_csv


def per_chip(count, words_per_128):
    # As in Batches::range. Minimum 128 only affects the v9 packed chip.
    sizes = []
    for start in range(0, count, 65536):
        n = min(count - start, 65536)
        lanes = max(1 << (n - 1).bit_length(), 128 if words_per_128 != 512 else 2)
        sizes.append(lanes * words_per_128 // 128)
    return sizes


def main():
    audit = Path(sys.argv[1])
    current = Path(sys.argv[2])
    for line in (audit / "checksums.sha256").read_text().splitlines():
        digest, path = line.split()
        if path in ("geometry.json", "packing.csv"):
            require(hashlib.sha256((audit / path).read_bytes()).hexdigest() == digest, path)
    capacities = json.loads(Path(__file__).resolve().parents[1].joinpath("model-capacities.json").read_bytes())
    history = json.loads((audit / "geometry.json").read_bytes())
    with (current / "wrappers.csv").open() as f:
        layouts = {(r["field"], int(r["version"])): r for r in csv.DictReader(f)}
    rows = []
    with (audit / "packing.csv").open() as f:
        for rec in csv.DictReader(f):
            name = rec["case"]
            original = history[name]
            require(original["proof_sha256"] == rec["proof_sha256"], name)
            cap = capacities[name]
            field, degree = ("f65521-ext8", 8) if name.endswith("b8") else ("koalabear-ext4", 4)
            removed = 10 * cap["slots"] * cap["dimension_log"] * (degree - 1)
            require(removed == int(rec["mod_adds_avoidable_estimate"]), name)
            n = int(rec["modular_sums"])
            for version in (7, 8, 9):
                sample = layouts[field, version]
                # In this fixture each version has a single 2^16-capacity sum chip.
                require(32768 < int(sample["sums"]) <= 65536 and int(sample["sum_trace"]) % 512 == 0, name)
                per_group = int(sample["sum_trace"]) // 512
                count = n if version == 7 else n - removed
                chips = per_chip(count, per_group)
                padded = sum(1 << (size - 1).bit_length() for size in chips)
                if version == 7:
                    data = original["sum_batches"]
                    require((len(chips), sum(chips), padded) == (data[0], data[2], data[3]), name)
                rows.append(dict(case=name, version=version, measured=version == 7, sums=count,
                                 batches=len(chips), trace_per_128=per_group, trace=sum(chips),
                                 sum_of_padded_traces=padded))
    save_csv(current / "sum_geometry.csv", rows)


if __name__ == "__main__":
    main()
