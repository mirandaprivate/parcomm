# M4 outer prover CPU experiment

This patch builds on the isolated [Flock CPU snapshot](../README.md) of the v7 ParComm wrapper. It keeps the verifier and wire format unchanged. The experiment measures a synthetic hidden v4 opening with two active matrices, eight slots, dimension log 9 and logical log 14. Both cases use GHASH in GF(2^128) for the outer proof, with masked additive FRI, 232 queries and rate 1/2.

## Fixed v7 build

Use [build_fixed.sh](build_fixed.sh) for the pinned CPU implementation. It installs the measured `borrow` configuration as Rust defaults in a fresh offline source tree. It keeps the original experiment, source checkout and shared Cargo dependencies unchanged. The new binary needs no tuning variables. Its proof version is selected at build time with `outer-grouped-products`.

```bash
# From flock_cpu/m4 in Linux or WSL. Choose a directory that does not exist.
bash build_fixed.sh /tmp/parcomm-m4-v7
sha256sum -c fixed.sha256
(cd /tmp/parcomm-m4-v7 && sha256sum --quiet -c fixed-source.sha256 && sha256sum -c fixed-build.sha256)
python3 -B check_fixed.py /tmp/parcomm-m4-v7 "$NATIVE_DIR" "$PREVIOUS_VERIFIER"
```

The script uses Rust 1.97.1 and the archived Flock snapshot in `../../build/flock-cpu-20261212-side/source.tar.gz`. This archive contains the offline dependencies and is outside Git. Preserve it when cleaning build outputs or pass its location as the second argument. The build checks its SHA-256 before extraction and verifies all 5,587 files after applying both patches. The final source manifest has SHA-256 `c8504f4f61dae0b20926b93590b76f40e599263458cee3f513da9ec6d14e7810`. The executable is `target/release/model_zk` in the new directory. Build on the target host because the binary uses `target-cpu=native`.

| Default in the fixed build | Value |
|---|---:|
| `PARCOMM_M4_LEVEL` | 4 |
| `PARCOMM_BORROW_SCHEDULE` | 1 |
| `PARCOMM_GFNI` | 1 when CPU support is present |
| `PARCOMM_DIRECT_FRI` | 1 |
| `PARCOMM_FUSE_NTT` | 1 |
| `PARCOMM_CUT_LOG` | 12 |
| `PARCOMM_OUTER_TREE_CACHE_BYTES` | 33554432 |

Explicit environment overrides still take precedence. Set `PARCOMM_M4_LEVEL=0 PARCOMM_BORROW_SCHEDULE=0` to reproduce the in-run `fused_prev` kernel settings. Thread count remains caller-controlled. The cache cap covers retained Merkle nodes only. Masking, proof parameters and verification are unchanged.

The local Linux binary is saved under `../../build/m4-fixed-v7/target/release/model_zk`. The same directory holds `fixed-build.sha256`, `build.log` and `check.log`. To verify the saved copy, run `sha256sum -c fixed-build.sha256` from that directory. Rebuild on the server to use its native vector width.

The compatibility check clears tuning variables, creates a fresh private opening in each field, checks kernel dispatch and removes the private bundle before invoking a prior verifier. Both proof-body and projection mutations must be rejected. The separate ablation scripts below still select every variant explicitly.

## Kernels

| Variant | M4 level | Borrow schedule | Incremental change |
|---|---:|---:|---|
| fused_prev | 0 | 0 | Prior GFNI, Merkle cap, direct masked FRI and fused NTT, with phase timing |
| raw | 1 | 0 | For a single instance the tensor weight is one. Feed its hidden words into the existing single-instance shift reduction. |
| packed | 2 | 0 | Batch folded words in packed GHASH lanes. Reduce per-worker shift rows and use wide inner products with one reduction per word. |
| stripe | 3 | 0 | Adjust the witness stripe width to the worker count. Compute the padding row index once per row. |
| sumcheck | 4 | 0 | Compute the univariate claim and Lagrange weights once. Reuse only the public fixed-basis NTT table between chips. |
| borrow | 4 | 1 | Replay the oracle schedule against the same padded constraint system without cloning its vectors. |

All variants release temporary operand columns and the folded witness after their last use. The public schedule is still computed during proving. Each wrapper receives fresh randomness. No private witness, mask, random key or challenge-dependent table is cached between proofs.

## Server results

Xeon Gold 6342, CPUs 0–31, 32 prover threads and one independent verifier thread. All 12 proofs passed verification with the previous binary. The verifier rejected the four mutations. Nine targeted tests passed. The wrapper protocol and proof size stayed the same across settings for each field.

| Variant | F65521^8 prover (s) | KoalaBear^4 prover (s) | F65521^8 M4 + links (s) | KoalaBear^4 M4 + links (s) |
|---|---:|---:|---:|---:|
| fused_prev | 2.809 | 2.619 | 1.934 | 1.838 |
| raw | 2.284 | 1.707 | 1.399 | 1.023 |
| packed | 2.397 | 2.192 | 1.635 | 1.393 |
| stripe | 2.130 | 1.760 | 1.303 | 1.069 |
| sumcheck | 2.079 | 2.165 | 1.350 | 1.406 |
| borrow | 1.705 | 1.619 | 0.972 | 0.916 |

| Final variant | Prover setup (s) | Verifier setup (s) | Proof (KiB) | Independent verifier (s) | Peak RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| F65521^8 | 4.010 | 3.483 | 1,336.27 | 1.458 | 2.178 |
| KoalaBear^4 | 3.488 | 3.191 | 1,329.50 | 1.065 | 2.300 |

The full configuration reduced outer proving time by 39.3% and 38.2% relative to the in-run fused baseline. The combined instance-fold and shift intervals fell from 531 to 40 ms and from 569 to 48 ms. Schedule replay fell from 559 to 229 ms and from 347 to 121 ms. SIMD packing and Sumcheck reuse did not consistently improve whole-proof times in the intermediate configurations. Load and fresh randomness varied across runs. The numbers do not establish a separate speedup for every kernel or predict 8B or 70B performance.

The receipts archive has SHA-256 `37a71b7388c06fa546991e2def8f059b94dcf2c7125080a38bbdf2faee4342c1`.

## Reproducing the original six-way comparison

Use a fresh Linux directory and the previous offline source archive, SHA-256 `d98feebaf7fb81159b59fd3e012c1a5003ff56297ce0ef9ae900e741b95948c1`. Specify absolute paths to the two v4 fixture binaries and to the **previous** v7 verifier binary. The runner requires the same CPU features and Linux tools as the previous experiment. Use the installed Rust 1.97.1 toolchain name on that system.

```bash
mkdir m4-work
tar -xzf "$PREVIOUS_SOURCE" -C m4-work
cp m4.patch m4manifest.sha256 run_m4.sh study_m4.py m4-work/
cd m4-work
export RUSTUP_TOOLCHAIN=1.97.1
taskset -c 0-31 bash run_m4.sh "$NATIVE_DIR" "$PREVIOUS_VERIFIER" >run.log 2>&1
```

For the fully optimized variant in the original ablation build, set `PARCOMM_M4_LEVEL=4` and `PARCOMM_BORROW_SCHEDULE=1` before starting the prover. The prior switches were `PARCOMM_GFNI=1 PARCOMM_CUT_LOG=12 PARCOMM_DIRECT_FRI=1 PARCOMM_FUSE_NTT=1 PARCOMM_OUTER_TREE_CACHE_BYTES=33554432`. Only that ablation build selects level 0 by default. The fixed build above selects level 4 and borrows the schedule.

## Measurement

One fixed-order run per variant per field on shared hardware. Each field uses one private opening throughout. Independent verification runs after that opening is released, with only the public commitment, claims and wrapper proof. The negative tests flip a proof byte and a projection byte in each final proof. The measurements cover outer witness generation and ZK proving. Circuit setup, ZK setup, native proof generation, input decoding and verification are separate. Independent verification includes input reading and decoding.

[comparison.csv](comparison.csv) preserves the individual observations. In the CSV, `m4_links_s` spans M4 and links together. The schedule and per-chip stages are subintervals of that span. `control_s` overlaps those per-chip stages. `commit_s` includes trace packing and committing. `mul_s` includes multiplication witness assembly and proving. The AND check timing includes its univariate round and rerandomization. Merkle timings overlap the prover stages. Peak RSS is measured by GNU time over the wrapper process.

The receipt checker is specific to the archived experiment. Run `python3 check_m4.py ../../build/m4-cpu-20261212-side` from this directory to recheck the archive, pinned binaries, patch, tests and public proof files. The checker never unpacks untrusted paths.

