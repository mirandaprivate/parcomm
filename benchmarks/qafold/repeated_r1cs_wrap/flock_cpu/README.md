# Flock-style CPU kernels for the v7 outer proof

This independent experiment uses two active synthetic matrices per field, eight public slots, dimension log 9 and logical log 14. The outer prover uses GHASH over GF(2^128) and masked additive FRI with rate 1/2 and 232 queries. Each field uses one hidden v4 opening shared by all six variants. Each proof gets fresh randomness.

## Server measurements

The Xeon Gold 6342 run used 32 prover threads on CPUs 0–31 and one verifier thread. The same native build was used throughout. The private bundle was released before independent verification, which received only the public commitment, claims file and proof. All 12 proofs passed. The verifier rejected both proof-body and projection mutations for each fully optimized case.

| Configuration | F65521^8 outer prover (s) | KoalaBear^4 outer prover (s) |
|---|---:|---:|
| Baseline, full Merkle rebuild | 3.100 | 2.909 |
| GFNI | 3.211 | 2.412 |
| GFNI and Merkle cap | 3.024 | 2.647 |
| Previous plus direct masked encoding | 2.932 | 2.675 |
| Previous plus fused worker NTT | 2.830 | 2.362 |
| GFNI and whole-tree caching only | 3.182 | 3.085 |

The wrapper time includes witness generation and ZK proving. Setup, the native opening, private input reading and independent verification are separate. Independent verification includes reading and decoding. Merkle timings are nested in proving. Each configuration was measured once in fixed order on a shared server. See [comparison.csv](comparison.csv) for individual observations including load, setup, peak RSS, kernel timing and verification. These observations cannot establish an isolated instruction-level speedup or predict Llama timings.

## Implementation

- `PARCOMM_GFNI=1` uses GFNI byte matrices on GHASH word axes with at least 32 prefix weights, following Flock RingSwitch. Unsupported CPUs or fields use subset sums. The baseline already has packed GHASH and parallel SHA-256.
- `PARCOMM_OUTER_TREE_CACHE_BYTES=33554432` and `PARCOMM_CUT_LOG=12` retain upper nodes on deep trees. Each queried subtree is rebuilt once. The original branch order, duplicate queries and verification layer are preserved. Dense requests and insufficient cache fall back to the full rebuild. The cap bounds retained digests only. Initial tree and working allocations are extra.
- `PARCOMM_DIRECT_FRI=1` interleaves the message and independent mask directly into both halves of the final rate-1/2 buffer. Other rates and sub-word inputs retain the original encoder.
- `PARCOMM_FUSE_NTT=1` uses the existing two-layer butterfly kernel inside independent depth-first blocks. Shared layers already used this optimization.

## Reproduction

The exact source archive is in the local, ignored directory `../build/flock-cpu-20261212-side/`. Its SHA-256 is `d98feebaf7fb81159b59fd3e012c1a5003ff56297ce0ef9ae900e741b95948c1`. The matching receipts archive and source manifest are in that directory. Run `python3 check.py ../build/flock-cpu-20261212-side` to validate the downloaded receipts and regenerate the CSV. The check validates hashes and verification records. The Rust verifier executed on the server.

To build against the current checkout, use a fresh staging directory on Linux, a cached Rust 1.97.1 toolchain, the Binius64 Git checkout at `487127b4af96f5d0c0bf2c960fcd0c706ef13b11` and dependencies from the parent Cargo.lock. The two native binaries must support hidden v4 input. The measured runner checks GFNI, AVX-512 F/BW/VBMI and VPCLMULQDQ before starting.

```sh
export RUSTUP_TOOLCHAIN=1.97.1
bash prepare.sh /tmp/parcomm-flock-trial
cd /tmp/parcomm-flock-trial
taskset -c 0-31 bash run.sh /absolute/path/to/native-bin > run.log 2>&1
```

The staging script applies the patch to a copy of the dependency and installs the measured Merkle channel in an isolated wrapper. Changes made to other project sources since the run can affect a new build. To use the measured snapshot instead, unpack the source archive in a fresh directory and run its `run.sh` with the same toolchain and native binaries.
