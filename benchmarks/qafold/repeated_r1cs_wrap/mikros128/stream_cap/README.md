# Streaming Merkle commitments for the v16 outer prover

This overlay follows [fast_commit](../fast_commit/README.md). It keeps v16's
BLAKE3 transcript, binary field, circuit, masked FRI codewords and proof format.
For trees of depth at least 20 with room in the cache, the prover hashes
disjoint contiguous ranges of leaves. It saves each subtree's top layers,
releases the remaining nodes, then builds the common top from the ordered
subtree roots. Authentication still checks the recomputed subtree against
the stored digest. The cache limit applies to retained nodes. It does not
bound total RSS, live codewords or per-worker temporary buffers.

The BLAKE3 backend also processes subtrees of depth 10 and handles up to
512 parent pairs inside the worker. Set `PARCOMM_STREAM_CAP=0` to disable
the partitioned construction alone. The comparison below changes the
subtree implementation and moves `PARCOMM_CUT_LOG` from 12 to 14 together.

## Paired local check

One synthetic private native opening per field, logical capacity 2^17,
two switches, four prover threads, one independent verifier thread and a
256 MiB tree cache. Each build ran once per field, reversing the order for
KoalaBear. The other build verified each proof after removal of private inputs.
Setup is separate. Merkle time sums construction and rebuilding. See
[measurements.csv](measurements.csv) for the recorded values and hashes.

| Field | Build | Wrap s | Merkle s | Proof KiB | Peak GiB |
|---|---|---:|---:|---:|---:|
| F65521 ext8 | v16 | 4.702 | 0.759 | 763.59 | 2.922 |
| F65521 ext8 | streaming | 4.314 | 0.409 | 763.59 | 2.689 |
| KoalaBear ext4 | v16 | 5.833 | 0.787 | 764.69 | 3.066 |
| KoalaBear ext4 | streaming | 5.138 | 0.424 | 764.69 | 3.127 |

The paired checks cover the outer proof. Model timings require separate
runs with the actual 8B inputs. Cross-verification checks compatibility.
It does not establish the security of the underlying protocol.

## Reproduction

From the repository root use the pinned offline toolchain and native
BLAKE3 binaries documented in fast_commit. Set `NATIVE_BIN_DIR` to their
directory. Use a fresh temporary tree and invoke Cargo from that tree for
its vendored dependency configuration.

```bash
set -euo pipefail
s=benchmarks/qafold/repeated_r1cs_wrap
m="$PWD/$s/mikros128"
native=$(realpath "$NATIVE_BIN_DIR")
work=$(mktemp -d)
export RUSTUP_TOOLCHAIN=1.97.1 CARGO_NET_OFFLINE=true RUSTFLAGS=-Ctarget-cpu=native
export CARGO_TARGET_DIR="$work/target" RAYON_NUM_THREADS=6 CARGO_PROFILE_RELEASE_DEBUG=0
bash "$m/fast_commit/prepare.sh" "$work/tree"
cd "$work/tree"
opts=(--manifest-path "$s/Cargo.toml" --features outer-packed-guard --release --offline --locked)
cargo build "${opts[@]}" --bin model_zk
cp "$CARGO_TARGET_DIR/release/model_zk" "$work/before"
python3 -B "$m/stream_cap/prepare.py" "$work/tree"
cargo test "${opts[@]}" --lib -- --test-threads=1
cargo build "${opts[@]}" --bin model_zk
cp "$CARGO_TARGET_DIR/release/model_zk" "$work/after"
python3 -B "$m/fast_commit/smoke.py" "$work/tree" "$work/after" "$native"
python3 -B "$m/stream_cap/compare_local.py" "$work/tree" "$native" \
    "$work/before" "$work/after" "$work/paired"
```

## Server evidence

The [8B server comparison](server-20261216/comparison.md) reports both
independently verified parameter openings. Relative to active-prefix v10,
wrap time fell 26.30% for 8-bit and 21.57% for 16-bit. Total prover time
fell 10.20% and 0.44% respectively. These are single runs per configuration.

`package.py TREE NEW_OUTPUT` freezes the prepared tree and a single-use
8B driver. The driver expects the existing pinned native binaries, model
conversion scripts and vendor cache on swiftlab. It runs 8B 8-bit and
8B 16-bit serially with 64 prover threads and one independent verifier.
The archive excludes private inputs. Preserve the source archive and its
checksum alongside the server files `results.tar`, `results.sha256`,
`run.log` and `exit.status`. Run `python3 -B report_server.py RUN_DIRECTORY`
to audit the receipts. The historical active-prefix comparison uses
a v10 wrapper, so any difference there includes several implementation
and protocol changes since v10.
