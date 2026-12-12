#!/usr/bin/env python3
"""Export authenticated top rows from the four archived ParComm v3 bundles.

Replay Fiat-Shamir up to the first QFSHORT2 row selection. Authenticate each
row against the archived commitment at its sampled index. The rest of the
native verification is covered by the pinned archive's verifier receipt.
This exporter does not prove the sampling transcript. Salted commitments are
fresh benchmark fixtures created after the original proofs were published.
"""

import argparse
import hashlib
import itertools
import json
import os
import secrets
import sys
from pathlib import Path


EVIDENCE = (Path(__file__).resolve().parents[3]
            / "qafold/brakefold_refresh_four_20261128/evidence")
MANIFEST_SHA256 = "0ffb841e96854e9af85110faec00d1408211c3848eb029a3b0744ec909592148"
MODELS = {"8b8": (33, 2), "8b16": (33, 4), "70b8": (37, 2), "70b16": (37, 4)}
# Ordinals of the original archived-model-top-paths.json component fixtures.
# The actual row indices are derived from the transcript, never copied here.
START = {"8b8": 226, "8b16": 38, "70b8": 125, "70b16": 87}
COLUMNS = 128


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def u64(value):
    return value.to_bytes(8, "little")


def sized(data):
    return u64(len(data)) + data


def frame(label, data):
    return sized(label) + sized(data)


def digest(data):
    return hashlib.blake2s(data).digest()


def canonical(data):
    # The archive's JSON preserves the field order of the Rust structures.
    return json.dumps(data, separators=(",", ":")).encode("ascii")


class Reader:
    def __init__(self, data):
        self.data = memoryview(data)

    def take(self, size):
        require(size <= len(self.data), "truncated proof")
        part, self.data = self.data[:size], self.data[size:]
        return bytes(part)

    def length(self):
        return int.from_bytes(self.take(8), "little")

    def vector(self):
        return self.take(self.length())

    def fields(self, count):
        return [self.take(16) for _ in range(count)]


class Field:
    """Polynomial basis X^degree = nonresidue, canonical low coefficient first."""

    def __init__(self, width):
        self.width = width
        self.degree = 16 // width
        if width == 2:
            self.prime, self.nonresidue = 65521, 17
            self.public = b"parcomm-qafold/public/v1"
            self.context = b"parcomm/qafold/terminal/v2"
            self.packed = b"mikros/qafold-f65521-ext8/packed-boolean-mle/v1"
        else:
            self.prime, self.nonresidue = 2130706433, 3
            self.public = b"parcomm-koalabear-i16/public/v1"
            self.context = b"parcomm/koalabear-i16/terminal/v2"
            self.packed = b"mikros/qafold-koalabear-ext4/packed-boolean-mle/v1"

    def candidate(self, data):
        mask = (1 << self.prime.bit_length()) - 1
        limbs = [int.from_bytes(data[i:i+self.width], "little") & mask
                 for i in range(0, 16, self.width)]
        return limbs if max(limbs) < self.prime else None

    def encode(self, value):
        return b"".join(x.to_bytes(self.width, "little") for x in value)

    def mul(self, left, right):
        n = self.degree
        out = [0] * (2 * n)
        for i, x in enumerate(left):
            for j, y in enumerate(right):
                out[i + j] += x * y
        return [(out[i] + self.nonresidue * out[i + n]) % self.prime for i in range(n)]

    def inverse(self, value):
        require(any(value), "noninvertible challenge")
        acc = [1] + [0] * (self.degree - 1)
        for bit in bin(self.prime ** self.degree - 2)[2:]:
            acc = self.mul(acc, acc)
            if bit == "1":
                acc = self.mul(acc, value)
        return acc

    def squares(self, value, count):
        values = []
        for _ in range(count):
            values.append(value)
            value = self.mul(value, value)
        return values


def collection_prefix(reader, field, statement, claims, logical_log):
    """Rebuild the normalized packed EO point and the terminal transcript."""
    state = digest(field.public)
    counters = itertools.count()

    def absorb(label, data):
        nonlocal state
        state = digest(state + frame(label, data))

    def draw(label, nonzero=False):
        for counter in counters:
            absorb(label, u64(counter))
            value = field.candidate(state)
            if value is not None and (not nonzero or any(value)):
                return value

    def fold(count):
        minus_one = [field.prime - 1] + [0] * (field.degree - 1)
        while True:
            powers = field.squares(draw(b"eo-fold", True), count)
            if minus_one not in powers:
                return powers

    absorb(b"collection", canonical(statement))
    absorb(b"claims", canonical(claims))
    for _ in range((len(claims) - 1).bit_length()):
        draw(b"batch")
    for _ in range(logical_log):
        draw(b"padding-point")
    draw(b"padding-mix", True)
    packed_log = statement["config"]["packed_log"]
    for label in (b"packed-positive", b"packed-negative"):
        count = reader.length()
        require(count == (1 << packed_log) - 1, "incorrect packed EO width")
        absorb(label, canonical(list(map(list, reader.fields(count)))))
    challenges = fold(packed_log)
    count = reader.length()
    require(count + packed_log == logical_log, "incorrect binary EO length")
    for _ in range(count):
        absorb(b"binary-cross", canonical(list(map(list, reader.fields(2)))))
        challenges.extend(fold(1))
    absorb(b"terminal-value", reader.take(16))
    absorb(b"terminal-query", reader.take(16))

    # normalized(t) = (1/t)/(1+1/t) = 1/(1+t), reversed to MSB order.
    point = []
    for value in reversed(challenges):
        value[0] = (value[0] + 1) % field.prime
        point.append(field.encode(field.inverse(value)))
    return point, field.context + state + u64(0)


def interleaved_prefix(reader, field, params, root, point, context, row_log):
    require(reader.length() == 1, "one native opening required")
    value = reader.take(16)
    packed = Reader(reader.vector())
    require(not reader.data, "unexpected trailing bytes in ParComm proof")
    require(packed.take(8) == b"QAINTLV1" and packed.take(16) == value,
            "incorrect interleaved proof tag or repeated claim")
    state = hashlib.blake2s()

    def append(data):
        state.update(sized(data))

    def draw():
        for counter in itertools.count():
            trial = state.copy()
            trial.update(b"challenge" + u64(counter))
            raw = trial.digest()
            value = field.candidate(raw)
            if value is not None:
                append(raw)
                return value

    for data in (field.packed, params, u64(len(point)), root, context, *point, value,
                 b"whole-matrix-interleaved-boolean-mle/v1", u64(COLUMNS)):
        append(data)
    for item in packed.fields(field.degree):
        append(item)
    draw()
    append(b"block-packed-eo-cross")
    for item in packed.fields(2 * (COLUMNS - 1)):
        append(item)
    column = draw()
    while not any(column):
        column = draw()
    powers = field.squares(field.inverse(column), COLUMNS.bit_length() - 1)
    native_point = [field.encode(item) for item in reversed(powers)]
    for _ in range(row_log):
        for item in packed.fields(2):
            append(item)
        native_point.append(field.encode(draw()))
    final = packed.take(16)
    opening = Reader(packed.vector())
    packed.vector()  # Decide is outside the scope of this path export.
    require(not packed.data, "unexpected trailing bytes in packed opening")
    return native_point, final, opening


def selection_seed(field, params, root, point, value, responses, next_root):
    state = hashlib.blake2s()

    def absorb(label, data):
        state.update(frame(label, data))

    def derive(label, counter, attempt):
        trial = state.copy()
        trial.update(frame(b"challenge-label", label) + u64(counter) + u64(0) + u64(attempt))
        return trial.digest()

    absorb(b"domain", b"brakefold/qafold-short-pcs/v2")
    absorb(b"parameters", params)
    absorb(b"commitment", root)
    absorb(b"vector-label", b"point")
    absorb(b"vector-length", u64(len(point)))
    for item in point:
        absorb(b"vector-element", item)
    absorb(b"claimed-value", value)
    absorb(b"round-root", root)
    for item in responses:
        absorb(b"response", item)
    for counter in range(COLUMNS):
        for attempt in itertools.count():
            candidate = field.candidate(derive(b"freivalds", counter, attempt))
            if candidate is not None:
                break
        absorb(b"field-challenge-label", b"freivalds")
        absorb(b"field-challenge", field.encode(candidate))
    absorb(b"next-layer-kind", b"extension-root")
    absorb(b"next-layer-binding", next_root)
    return derive(b"row-selection", COLUMNS, 0)


def sample(seed, population, count):
    """Native truncated Fisher-Yates, using unbiased 64-bit rejection sampling."""
    swaps = {}
    counters = itertools.count()
    for remaining in range(population, population - count, -1):
        limit = (1 << 64) // remaining * remaining
        for counter in counters:
            raw = digest(b"qafold-short-index/v1" + seed + u64(counter))
            candidate = int.from_bytes(raw[:8], "little")
            if candidate < limit:
                break
        slot = candidate % remaining
        yield swaps.get(slot, slot)
        swaps[slot] = swaps.get(remaining - 1, remaining - 1)


def authenticate(root, index, row, siblings):
    node = digest(frame(b"domain", b"qafold-short/base-row/v1")
                  + frame(b"width", u64(COLUMNS)) + row)
    for level, sibling in enumerate(siblings):
        pair = sibling + node if (index >> level) & 1 else node + sibling
        node = digest(frame(b"domain", b"qafold-short/merkle-inner/v1") + pair)
    require(node == root, f"invalid archived Merkle path for row {index}")


def export(label, count, manifest):
    def load(name):
        key = f"bundles/{label}-recompute/{name}"
        raw = (EVIDENCE / key).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == manifest[key], f"checksum mismatch in {key}")
        return raw

    logical_log, width = MODELS[label]
    field = Field(width)
    statement = json.loads(load("commitment.json"))
    claims = json.loads(load("claims.json"))
    result = json.loads(load("result.json"))
    verification = json.loads(load("verification.json"))
    require(result["verified"] is True and verification["verified"] is True
            and result["logical_entries"] == (1 << logical_log)
            and statement["version"] == 3 and len(statement["roots"]) == 1
            and 1 << statement["config"]["interleave_log"] == COLUMNS,
            "unsupported or unverified model archive")
    root = bytes(statement["roots"][0])
    params = bytes(statement["parameter_digest"])
    row_log = logical_log - (COLUMNS * field.degree).bit_length() + 1
    depth = row_log + 1
    reader = Reader(load("proof.bin"))
    point, context = collection_prefix(reader, field, statement, claims, logical_log)
    native, final, opening = interleaved_prefix(reader, field, params, root, point, context, row_log)
    require(opening.take(8) == b"QFSHORT2", "incorrect QAFold proof tag")
    responses = Reader(opening.take(opening.length() * 16)).fields(COLUMNS)
    require(opening.take(1) == b"\0", "expected partial top row openings")
    available = opening.length()
    if count is None:
        start, count = 0, available
    else:
        start = START[label]
    require(0 < count <= available < 1 << depth, f"{label} has only {available} sampled paths")
    paths = []
    for _ in range(available):
        row = opening.take(opening.length() * 16)
        require(len(row) == 2048 and opening.length() == depth, "incorrect top path shape")
        paths.append((row, [opening.take(32) for _ in range(depth)]))
    require(opening.length() > 0, "missing next-layer commitment")
    seed = selection_seed(field, params, root, native, final, responses, opening.take(32))
    indices = list(sample(seed, 1 << depth, available))
    require(len(set(indices)) == available, "duplicate sampled row")
    for index, (row, siblings) in zip(indices, paths):
        authenticate(root, index, row, siblings)
    # Limited batches start at the historical fixture. Full exports preserve
    # the native query order exactly, without any duplication or padding.
    selected = []
    for offset in range(count):
        ordinal = (start + offset) % available
        row, siblings = paths[ordinal]
        selected.append(dict(label=label, limb_bytes=width, root=list(root), row=list(row),
                             siblings=list(map(list, siblings)), index=indices[ordinal],
                             source_proof_sha256=manifest[f"bundles/{label}-recompute/proof.bin"]))
    return selected


def statements(rows, salted):
    """Attach one private salt per distinct native root for this export."""
    commitments = {}
    public = []
    for row in rows:
        if salted:
            root = bytes(row["root"])
            if root not in commitments:
                salt = secrets.token_bytes(32)
                commitment = digest(frame(b"domain", b"parcomm/qafold/binary-wrap/hiding/v1")
                                    + frame(b"root", root) + frame(b"salt", salt))
                commitments[root] = salt, commitment
            salt, commitment = commitments[root]
            row["salt"] = list(salt)
            item = dict(commitment=list(commitment))
        else:
            item = dict(root=row["root"])
        item.update(index=row["index"], depth=len(row["siblings"]))
        public.append(item)
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--model", choices=MODELS)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--per-model", type=int,
                      help="power-of-two subset starting at the archived fixture (default 1)")
    size.add_argument("--all-paths", action="store_true",
                      help="export every sampled path in original proof order")
    parser.add_argument("--salted", action="store_true",
                        help="create fresh salted commitments and include salts only in private JSON")
    args = parser.parse_args()
    count = args.per_model
    if not args.all_paths and count is None:
        count = 1
    if count is not None and (count <= 0 or count & (count - 1)):
        parser.error("--per-model must be a positive power of two")
    if (args.public.resolve() == args.private.resolve()
            or args.public.exists() or args.private.exists()):
        parser.error("supply two distinct new output paths")
    raw = (EVIDENCE / "artifacts-sha256.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA256, "archive manifest changed")
    manifest = json.loads(raw)
    labels = [args.model] if args.model else MODELS
    rows = [row for label in labels for row in export(label, count, manifest)]
    public = statements(rows, args.salted)
    with open(args.private, "x", encoding="ascii", opener=lambda p, f: os.open(p, f, 0o600)) as out:
        json.dump(rows, out)
    with args.public.open("x", encoding="ascii") as out:
        json.dump(public, out)
    print(f"Authenticated {len(rows)} exported paths from {len(labels)} model bundle(s)")
    print("Fiat-Shamir replay is an offline extraction check. Its correctness is not proved "
          "by a path-membership proof.", file=sys.stderr)
    if args.salted:
        print("Salted commitments were generated for this benchmark after the archived openings. "
              "They were not published before those queries.", file=sys.stderr)


if __name__ == "__main__":
    main()
