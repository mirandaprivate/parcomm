# BLAKE3 outer proofs

The new entry point builds **v16**. It uses BLAKE3-256 for the private
QAFold opening, the statement binding, the Fiat–Shamir challenger, FRI
leaves and all Merkle parents. The prover and verifier derive the challenger
from the same hash suite. File checksums in the experiment archive use SHA-256.

## Local results

One private synthetic opening per field, shared across the four rows of each
comparison. The public capacity has eight slots, dimension log 9 and logical
log 17. Each configuration ran once on an i7-8700K under WSL with four prover
threads, one verifier thread and a 256 MiB tree cache. The second field used
the reverse execution order. These measurements cover the outer wrapper.
They do not estimate Llama-8B or Llama-70B timings.

| Field | Configuration | Wrap s | Merkle build s | Proof KiB | Verify s | Peak GiB | Setup P/V s |
|---|---|---:|---:|---:|---:|---:|---:|
| F65521 | v14 | 6.331 | 2.039 | 763.59 | 2.870 | 2.922 | 4.748 / 3.918 |
| F65521 | v15 | 5.700 | 0.703 | 763.59 | 2.764 | 2.923 | 6.086 / 3.875 |
| F65521 | v15 + stream | 5.359 | 0.665 | 763.59 | 2.751 | 2.923 | 6.020 / 4.086 |
| F65521 | v16 | 4.890 | 0.621 | 763.59 | 2.748 | 2.923 | 4.843 / 3.896 |
| KoalaBear | v14 | 6.708 | 1.901 | 764.69 | 3.019 | 3.063 | 5.156 / 4.332 |
| KoalaBear | v15 | 5.555 | 0.653 | 764.69 | 3.053 | 3.063 | 5.227 / 4.129 |
| KoalaBear | v15 + stream | 5.343 | 0.640 | 764.69 | 3.035 | 3.063 | 5.141 / 4.197 |
| KoalaBear | v16 | 5.357 | 0.630 | 764.69 | 3.161 | 3.065 | 5.112 / 4.162 |

Wrap includes witness construction and online proving. Merkle build is a
nested timer and excludes reconstruction during opening. Verify includes
input and proof decoding in a fresh process after the private bundle is
removed. Setup includes circuit compilation and ZK setup on each side.
Peak is the wrapper process's maximum RSS. See [measurements.csv](measurements.csv)
for the unrounded measurements, including per-phase timings and hashes.

The v16 wrap took 22.76% and 20.14% less time than v14. The v16 KoalaBear
verification took 0.141 s longer. Its wrap also took 0.015 s longer than
v15 with streamed masks. Treat differences between individual trials as
observations. Faster verification and a speedup for every individual change
are not established.

## Protocol and implementation

* v14 uses SHA-256 for the outer tree and challenger. v15 selects
  Binius's `Blake3HashSuite` and `HasherChallenger` with its leaf digest.
  Both the frame and statement domain change. Tests reject a mismatch of
  either hash below the frame. Proofs must use the matching verifier.
* [Streamed masks](../stream_mask/stream_mask.rs) use a fresh private
  256-bit seed per tile. Each tile draws four planes of packed symbols from
  its own cryptographic generator and initializes the rate-1/2 codeword
  with its first two active NTT layers. The verifier sees the original
  layout. Separate pad symbols and all 232 queries are retained. Set
  `PARCOMM_STREAM_MASK=0` to use the previous encoder.
* [v16](../packed_guard/prepare.py) checks the two 32-bit words of each
  BLAKE3 port pair with one word equality. For 64-bit inputs x and y and
  p = x XOR (y << 32), the equality (p >> 32) = y forces the high half
  of y to zero. The low half of the equality then forces the high half of
  x to zero. Tests cover high-bit truncation and cancellation on all 35
  pairs. Each compression pair now uses 191 zero constraints, 336 ANDs
  and 484 private words. The previous counts were 226, 336 and 484.
* The public capacity, two code switches, private shape/point/value
  commitments, one Spartan reduction and masked additive FRI over GHASH128
  are unchanged. These tests check implementation behavior. They provide
  no new formal proof of zero knowledge.

## Build and verify

Run from the repository root in Linux or WSL. The existing merged BLAKE3
build requires the pinned Binius checkout, the offline Cargo cache, Rust
1.97.1, Python with `blake3`, and GNU time. Choose a new working directory.

```bash
src=benchmarks/qafold/repeated_r1cs_wrap/mikros128/fast_commit
bash "$src/run.sh" /tmp/parcomm-v16
/tmp/parcomm-v16/run_outer --help
```

The generated launcher selects the matching v16 binary and version. Pass
the usual private opening arguments, including `--merged-switches 2`.
Only the public directory should be distributed. Use the named
`model-v16` binary for standalone `verify-outer`. The older repository
entry points remain available for historical proofs.

For a paired comparison, provide the native directory containing
`parcomm-qafold` and `parcomm-qafold-koalabear-8b` from the merged BLAKE3 build.

```bash
bash "$src/run.sh" /tmp/parcomm-v16-comparison "$NATIVE_BIN_DIR"
```

The script prepares a fresh tree, runs library tests and mask differential
tests, checks both end-to-end CLIs and verifies each benchmark proof.
The v16 negative tests change the protocol, proof bytes and each of the
three hidden claim digests. The audit checks circuit counts, a common
statement and schedule, hash policy, proof files and timings. It writes
`results.csv` and a checksum manifest in the working directory.
