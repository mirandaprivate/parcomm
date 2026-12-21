#!/usr/bin/env python3
"""Safetensors -> upstream W layout for standalone PCS, not an inference model.

Uses power-of-two scaling and nearest-even rounding (fold::integers, gamma=null).
No norm folding/calibration or inference-equivalence claim is made. Integer I8
weights are preserved. Float weights use the requested signed integer budget;
the 16-bit bound is 32639 so two balanced base-256 digits represent every value.
The upstream layout retains two digits (four for embeddings) at either bitwidth.
"""

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        self.config = json.loads((self.path / "config.json").read_text())
        self.tensors = {}
        for file in sorted(self.path.glob("*.safetensors")):
            with file.open("rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                if size > 64 << 20:
                    raise ValueError("safetensors header too large")
                header = json.loads(stream.read(size))
            for name, item in header.items():
                if name == "__metadata__":
                    continue
                if name in self.tensors:
                    raise ValueError("duplicate tensor " + name)
                self.tensors[name] = (file, size + 8, item)

    def integers(self, name, bits):
        file, base, meta = self.tensors[name]
        dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "I8": "i1"}[meta["dtype"]]
        low, high = meta["data_offsets"]
        count = math.prod(meta["shape"])
        if high - low != count * np.dtype(dtype).itemsize or base + high > file.stat().st_size:
            raise ValueError("invalid tensor size")
        data = np.memmap(file, dtype=dtype, offset=base + low, mode="r", shape=(count,))
        if meta["dtype"] == "I8":
            return data.reshape(meta["shape"]), {
                "name": name,
                "dtype": "I8",
                "exponent": 0,
                "conversion": "preserve_integer",
            }
        limit = 127 if bits == 8 else 32639

        def decoded(first, stop):
            raw = data[first:stop]
            return (
                (raw.astype(np.uint32) << 16).view(np.float32)
                if meta["dtype"] == "BF16"
                else raw.astype(np.float32)
            )

        maximum = 0.0
        for first in range(0, count, 1 << 20):
            values = decoded(first, min(count, first + (1 << 20)))
            if not np.isfinite(values).all():
                raise ValueError("non-finite tensor " + name)
            maximum = max(maximum, float(np.max(np.abs(values))))
        exponent = min(896, math.floor(math.log2(limit / maximum))) if maximum else 0
        # Boundary-safe selection: binary64 scaling followed by nearest-even.
        while maximum and round(math.ldexp(maximum, exponent)) > limit:
            exponent -= 1
        out = np.empty(count, dtype=np.int16 if bits == 16 else np.int8)
        digest = hashlib.sha256()
        for first in range(0, count, 1 << 20):
            stop = min(count, first + (1 << 20))
            integer = np.rint(np.ldexp(decoded(first, stop).astype(np.float64), exponent))
            if np.any(np.abs(integer) > limit):
                raise ValueError("quantization overflow")
            out[first:stop] = integer
            digest.update(out[first:stop].tobytes())
        return out.reshape(meta["shape"]), {
            "name": name,
            "dtype": meta["dtype"],
            "exponent": exponent,
            "conversion": "power_of_two_nearest_even_gamma_null",
            "integer_sha256": digest.hexdigest(),
        }


def model_layout(checkpoint, executable, column_log=18):
    c = checkpoint.config
    if c.get("model_type") != "llama":
        raise ValueError("only dense Llama checkpoint supported")
    dims = [
        c["num_hidden_layers"],
        c["hidden_size"],
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
        c["intermediate_size"],
        c["vocab_size"],
        column_log,
    ]
    return json.loads(subprocess.check_output([str(executable), *map(str, dims)]))


def coordinates(unit, rows, columns):
    remainder = rows.copy()
    indices = []
    valid = np.broadcast_to(
        columns < (1 << unit["column_bits"]), np.broadcast_shapes(rows.shape, columns.shape)
    ).copy()
    for group in unit["groups"]:
        left = remainder % group["left"]
        remainder //= group["left"]
        col = (columns >> group["column_bit"]) & ((1 << group["take"]) - 1)
        if group["class"] == "A":
            index = col if group["take"] else left
        elif group["class"] == "S":
            index = (left << group["take"]) | col
        else:
            rest = group["z"] - group["take"]
            index = ((left >> rest) << group["z"]) | (col << rest) | (left & ((1 << rest) - 1))
        valid &= index < group["extent"]
        indices.append(np.broadcast_to(index, valid.shape))
    return indices, np.broadcast_to(remainder, valid.shape), valid


SUFFIX = {
    1: "self_attn.v_proj.weight",
    2: "self_attn.o_proj.weight",
    3: "mlp.gate_proj.weight",
    4: "mlp.up_proj.weight",
    9: "mlp.down_proj.weight",
}


def unit_tensors(checkpoint, unit, bits):
    prefix = f"model.layers.{unit['layer']}."
    kind = unit["kind"]
    if kind == 0:
        names = [prefix + "self_attn.q_proj.weight", prefix + "self_attn.k_proj.weight"]
    elif kind == 12:
        names = ["model.embed_tokens.weight"]
    elif kind == 13:
        names = ["lm_head.weight"]
    else:
        names = [prefix + SUFFIX[kind]]
    if (
        names == ["lm_head.weight"]
        and names[0] not in checkpoint.tensors
        and checkpoint.config.get("tie_word_embeddings")
    ):
        names = ["model.embed_tokens.weight"]
    pairs = [checkpoint.integers(name, bits) for name in names]
    c = checkpoint.config
    d = c["hidden_size"]
    dh = c.get("head_dim", d // c["num_attention_heads"])
    expected = {
        0: [(c["num_attention_heads"] * dh, d), (c["num_key_value_heads"] * dh, d)],
        1: [(c["num_key_value_heads"] * dh, d)],
        2: [(d, c["num_attention_heads"] * dh)],
        3: [(c["intermediate_size"], d)],
        4: [(c["intermediate_size"], d)],
        9: [(d, c["intermediate_size"])],
        12: [(c["vocab_size"], d)],
        13: [(c["vocab_size"], d)],
    }[kind]
    if [x.shape for x, _ in pairs] != expected:
        raise ValueError("tensor shape mismatch")
    return [x for x, _ in pairs], [m for _, m in pairs]


def gather(unit, arrays, indices, valid, config):
    value = np.zeros(valid.shape, dtype=np.int64)
    kind = unit["kind"]
    if kind == 0:
        hd, cd, kk = indices
        H = config["num_attention_heads"]
        G = config["num_key_value_heads"]
        dh = config.get("head_dim", config["hidden_size"] // H)
        for array, lo, hi in [(arrays[0], 0, H), (arrays[1], H, H + G)]:
            take = valid & (hd >= lo) & (hd < hi)
            value[take] = array[(hd[take] - lo) * dh + cd[take], kk[take]]
    else:
        first, second = indices
        rr, cc = (first, second) if kind in (12, 13) else (second, first)
        value[valid] = arrays[0][rr[valid], cc[valid]]
    return value


def write_matrix(checkpoint, layout, path, bits, metadata_path):
    start = time.monotonic()
    total = layout["rows"] * layout["columns"]
    free = os.statvfs(Path(path).parent).f_bavail * os.statvfs(Path(path).parent).f_frsize
    if total + (2 << 30) > free:
        raise ValueError("insufficient scratch capacity for production W")
    with open(path, "xb") as stream:
        stream.truncate(total)
    out = np.memmap(path, dtype=np.int8, mode="r+", shape=(layout["rows"], layout["columns"]))
    metadata = {
        "bits": bits,
        "scope": "standalone native PCS; no inference calibration",
        "layout": layout,
        "tensors": [],
        "conversion_seconds": None,
    }
    columns = np.arange(layout["columns"], dtype=np.int64)[None, :]
    for unit in layout["units"]:
        arrays, records = unit_tensors(checkpoint, unit, bits)
        metadata["tensors"].extend(records)
        step = max(1, (1 << 20) // layout["columns"])
        for first in range(0, unit["rows"], step):
            stop = min(unit["rows"], first + step)
            rows = np.arange(first, stop, dtype=np.int64)[:, None]
            ix, digit, valid = coordinates(unit, rows, columns)
            values = gather(unit, arrays, ix, valid, checkpoint.config)
            result = np.zeros(values.shape, dtype=np.int8)
            for limb in range(unit["digits"]):
                byte = ((values + 128) & 255) - 128
                np.copyto(result, byte, where=digit == limb, casting="unsafe")
                values = (values - byte) // 256
            if np.any(values):
                raise ValueError("unrepresentable balanced digits")
            out[unit["offset"] + first : unit["offset"] + stop] = result
        del arrays
        print(f"converted layer={unit['layer']} kind={unit['kind']}", flush=True)
    out.flush()
    del out
    metadata["conversion_seconds"] = time.monotonic() - start
    Path(metadata_path).write_text(json.dumps(metadata, indent=2) + "\n")


def policy_for(layout):
    # Native policy grammar and planner, with no proof-of-work or trust bypass.
    block_log = layout["columns"].bit_length() - 1
    row_log = min(13, block_log - 1)
    data = layout["rows"] * (1 << (block_log - row_log)) + 3
    data = (data + 4095) // 4096 * 4096
    domain = max(14, (data + 1023 - 1).bit_length() + 1)
    head = "version H821\nsec 128\nreading 1\nrowcost 1\nslots 1\nanswers 1\nrecord 1\n"
    for name in ["field", "sample", "closeness", "positions", "smallness"]:
        head += f"work {name} 0 0 0\n"
    head += "salt 40\nlisted 0\n"
    for name in [
        "link",
        "folded",
        "omega",
        "own",
        "once-folded",
        "once-omega",
        "once-own",
        "once-ranges",
    ]:
        head += f"group {name} 1 21 16 21 8\nstages {name} 2 1 21 21 0 0 23 23\n"
    return head + f"ranges-part 16\ntable {row_log} {domain} {data} 1023 0 {block_log}\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--layout-binary", required=True)
    p.add_argument("--bits", type=int, choices=[8, 16], required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    model = Checkpoint(args.model)
    layout = model_layout(model, args.layout_binary)
    Path(args.prefix + ".layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    Path(args.prefix + ".policy").write_text(policy_for(layout))
    print(
        json.dumps({"W_rows": layout["rows"], "W_bytes": layout["rows"] * layout["columns"]}),
        flush=True,
    )
    if not args.plan_only:
        write_matrix(model, layout, args.prefix + ".W", args.bits, args.prefix + ".conversion.json")


if __name__ == "__main__":
    main()
