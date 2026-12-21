#!/usr/bin/env python3
"""Small signed inputs, ragged bucket reconstruction, batching, and independent rejection."""

import argparse
import json
import struct
import subprocess
from pathlib import Path

from run_models import layout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if not __debug__:
        p.error("Run without Python optimization so all tests are enabled")
    if not 1 <= a.threads <= 256:
        p.error("--threads must be between 1 and 256")
    a.binary = a.binary.resolve()
    if not a.binary.is_file():
        p.error(f"Missing adapter executable {a.binary}")
    a.output.mkdir(parents=True, exist_ok=False)
    subprocess.run([str(a.binary), "selftest", str(a.threads)], check=True)
    for width in [1, 2]:
        dest = a.output / str(width)
        dest.mkdir()
        pcs = dest / "pcs"
        pcs.mkdir()
        # Two matrices in the n=8 group and one in n=12 (64 rows, exercises all
        # 48 workers on the server). Split the first matrix
        # into two column buckets, including stream padding that must be ignored.
        shapes = [(7, 19), (10, 17), (39, 101)]
        desc = dict(tensors=[], buckets=[], stream_entries=0)
        raw, flat = bytearray(), bytearray()
        flat_desc = dict(tensors=[], buckets=[], stream_entries=0)
        for index, (rows, cols) in enumerate(shapes):
            desc["tensors"].append(
                dict(index=index, matrix_shape=[rows, cols], element_count=rows * cols)
            )
            expected = [[None for _ in range(cols)] for _ in range(rows)]
            blocks = (
                [(0, 0, rows, 9, 16), (0, 9, rows, 10, 16)]
                if index == 0
                else [(0, 0, rows, cols, cols)]
            )
            for ro, co, rr, cc, stride in blocks:
                desc["buckets"].append(
                    dict(
                        tensor_index=index,
                        row_offset=ro,
                        col_offset=co,
                        physical_row_len=rr,
                        physical_col_len=cc,
                        col_len=stride,
                        entry_count=rr * stride,
                    )
                )
                for row in range(rr):
                    for col in range(stride):
                        value = ((index * 103 + row * 79 + col * 919) % (1 << (8 * width))) - (
                            1 << (8 * width - 1)
                        )
                        raw.extend(struct.pack("b" if width == 1 else "<h", value))
                        if col < cc:
                            expected[ro + row][co + col] = value
                desc["stream_entries"] += rr * stride
            for row in expected:
                assert all(v is not None for v in row)
                for value in row:
                    flat.extend(struct.pack("b" if width == 1 else "<h", value))
            flat_desc["tensors"].append(desc["tensors"][-1])
            flat_desc["buckets"].append(
                dict(
                    tensor_index=index,
                    row_offset=0,
                    col_offset=0,
                    physical_row_len=rows,
                    physical_col_len=cols,
                    col_len=cols,
                    entry_count=rows * cols,
                )
            )
            flat_desc["stream_entries"] += rows * cols
        input_file, plan = dest / "input.bin", dest / "layout.tbl"
        input_file.write_bytes(raw)
        plan.write_text(layout(desc, width))
        subprocess.run(
            [str(a.binary), "prove", str(input_file), str(plan), str(pcs), str(a.threads)],
            check=True,
        )
        reference = dest / "reference"
        reference.mkdir()
        flat_file, flat_plan = dest / "flat.bin", dest / "flat.tbl"
        flat_file.write_bytes(flat)
        flat_plan.write_text(layout(flat_desc, width))
        subprocess.run(
            [
                str(a.binary),
                "prove",
                str(flat_file),
                str(flat_plan),
                str(reference),
                str(a.threads),
            ],
            check=True,
        )
        assert (pcs / "commitments.bin").read_bytes() == (
            reference / "commitments.bin"
        ).read_bytes(), "bucket reconstruction differs from flat matrix"
        cmd = [str(a.binary), "verify", str(pcs), "1"]
        good = json.loads(subprocess.check_output(cmd))
        assert good["verified"]
        # Re-running only the verifier after removing access to the input checks
        # that it needs no witness. This does not repeat the model benchmark.
        input_file.rename(dest / "input-hidden.bin")
        subprocess.run(cmd, check=True)
        proof = pcs / "group-8.proof"
        original = proof.read_bytes()
        proof.write_bytes(original[:-1])
        assert subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode != 0
        proof.write_bytes(original)
        commitment = pcs / "commitments.bin"
        original_c = commitment.read_bytes()
        altered = bytearray(original_c)
        # Swap two entire (length-prefixed) row commitments, keeping the encoding valid.
        start = 24
        size = 8 + struct.unpack_from("<Q", altered, start)[0]
        altered[start : start + size], altered[start + size : start + 2 * size] = (
            altered[start + size : start + 2 * size],
            altered[start : start + size],
        )
        commitment.write_bytes(altered)
        assert subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode != 0
        commitment.write_bytes(original_c)
        print(
            f"PASS width={width * 8} signed values, ragged layout, two homomorphic groups, independent verify, proof/commitment rejection"
        )
    print("ADAPTER_TESTS_PASSED")


if __name__ == "__main__":
    main()
