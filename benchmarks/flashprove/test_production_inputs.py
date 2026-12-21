#!/usr/bin/env python3
"""Independent forward-layout reconstruction and conversion checks."""

import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from production_inputs import SUFFIX, Checkpoint, model_layout, unit_tensors, write_matrix


def fixture(folder):
    c = dict(
        model_type="llama",
        num_hidden_layers=1,
        hidden_size=4,
        num_attention_heads=1,
        num_key_value_heads=1,
        intermediate_size=8,
        vocab_size=4,
        tie_word_embeddings=False,
    )
    (folder / "config.json").write_text(json.dumps(c))
    header = {}
    payload = bytearray()
    shapes = {"model.embed_tokens.weight": (4, 4), "lm_head.weight": (4, 4)}
    for suffix in ["self_attn.q_proj.weight", "self_attn.k_proj.weight", *SUFFIX.values()]:
        shapes["model.layers.0." + suffix] = (
            (4, 8)
            if suffix == "mlp.down_proj.weight"
            else ((8, 4) if suffix.startswith("mlp.") else (4, 4))
        )
    for index, (name, shape) in enumerate(shapes.items()):
        f = (np.arange(math.prod(shape), dtype=np.float32) - math.prod(shape) / 2) * np.float32(
            0.03125
        )
        data = (f.view(np.uint32) >> 16).astype("<u2").tobytes()
        dtype = "BF16"
        if index == 3:
            data = np.arange(-8, 8, dtype=np.int8).tobytes()
            dtype = "I8"
        start = len(payload)
        payload.extend(data)
        header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[start, len(payload)])
    raw = json.dumps(header).encode()
    (folder / "weights.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def address(unit, indices):
    row = 0
    column = 0
    stride = 1
    for g, index in zip(unit["groups"], indices, strict=True):
        take = g["take"]
        mask = (1 << take) - 1
        if g["class"] == "A":
            col, left = (index, 0) if take else (0, index)
        elif g["class"] == "S":
            col, left = index & mask, index >> take
        else:
            rest = g["z"] - take
            col = (index >> rest) & mask
            left = ((index >> g["z"]) << rest) | (index & ((1 << rest) - 1))
        row += stride * left
        stride *= g["left"]
        column |= col << g["column_bit"]
    return row + unit["offset"], column, stride


def main():
    executable = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="flashprove-input-test-") as temporary:
        folder = Path(temporary)
        fixture(folder)
        checkpoint = Checkpoint(folder)
        layout = model_layout(checkpoint, executable, 6)
        for bits in (8, 16):
            path = folder / f"{bits}.W"
            write_matrix(checkpoint, layout, path, bits, folder / f"{bits}.json")
            W = np.memmap(path, dtype=np.int8, mode="r", shape=(layout["rows"], layout["columns"]))
            occupied = np.zeros(W.shape, dtype=bool)
            for unit in layout["units"]:
                arrays, _ = unit_tensors(checkpoint, unit, bits)
                for which, array in enumerate(arrays):
                    for rr, cc in np.ndindex(array.shape):
                        if unit["kind"] == 0:
                            ix = [rr // 4 + which, rr % 4, cc]
                        elif unit["kind"] in (12, 13):
                            ix = [rr, cc]
                        else:
                            ix = [cc, rr]
                        row, col, stride = address(unit, ix)
                        value = 0
                        for digit in range(unit["digits"]):
                            value += int(W[row + digit * stride, col]) * (256**digit)
                            occupied[row + digit * stride, col] = True
                        assert value == int(array[rr, cc]), (unit, ix, value, int(array[rr, cc]))
            assert np.all(W[~occupied] == 0), "nonzero padding"
            assert path.stat().st_size == layout["rows"] * layout["columns"]
            del W
        print(
            "PASS both widths: every tensor element reconstructed; q/k heads, transpose, signed carries and zero padding"
        )


if __name__ == "__main__":
    main()
