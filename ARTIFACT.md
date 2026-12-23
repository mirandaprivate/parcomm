# Evaluating ParComm

The artifact tests a commitment to a collection of parameter matrices and
one multipoint opening. The main [Section 6 table](results/summary.md)
covers ParComm with Jolt/Dory and ParComm with wrapped QAFold. Model
inference is outside the experiment. Use the [implementation map](IMPLEMENTATION.md)
to locate the corresponding protocol stages.

## 1. Recompute the tables

From the repository root, run the following with Python 3.10 or newer.
The check uses only the standard library and leaves the tables unchanged.

```bash
python3 scripts/summarize.py --check
```

The check validates the measurement checksums, checkpoint manifests,
verification flags and arithmetic for four Llama workloads on each backend.
Run `python3 scripts/summarize.py` to regenerate the [seven paper tables](results/paper-tables.md),
[summary](results/summary.md) and [CSV](results/summary.csv). The tables use
the original precision of each measurement. The script reads the archived
records and does not execute a verifier. The
[reference inputs and timings](results/reference/README.md) cover the hiding
Dory run of 2026-12-19 and the QAFold v6 run of 2026-12-22. The model
profiles match across runs. The v6 runner streamed the converted inputs
without computing a digest of the complete stream. To generate new proofs
and exercise the verifiers, follow Step 2.

## 2. Verify small examples without weights

Follow the [quick start](README.md#quick-start) to install the two pinned
Rust toolchains. Run the paired example on x86-64 Linux or WSL2 with GNU
time at `/usr/bin/time`.

```bash
cargo bench --bench parcomm
```

This exercises a small generated Dory example and an F65521 QAFold opening
with registration and the outer ZK proof. To exercise KoalaBear separately,
run `cargo bench --bench qafold -- smoke16`. These inputs test the protocol
and do not measure a Llama workload. For planning, one clean WSL2 build
with eight parallel build jobs and cached Cargo downloads took about six
minutes including the paired example. Its QAFold prover peaked near 4 GiB.
Allow additional memory for compilation and several GiB for build products.
The examples use two Dory threads and four QAFold prover threads.

The command prints the private run directory. Inspect the following files
inside each backend's subdirectory.

| Check | Evidence |
|---|---|
| Completed run | `status.txt` contains `success`, `metrics.json` contains `"verified": true` |
| Dory proof and serialization round trip | `run.log` contains `verified_marker=SECTION6_E2E_VERIFIED` |
| QAFold inner verification | `native-verify.log` |
| Outer registration and opening | `public/registration.bin` and `public/opening.bin` |
| Separate verification timings | `verify-registration.log` and `verify.log` |
| Joint check against the application records | `verify-registered.log` reports `registration_verified`, `verified` and `zk` |

Keep the output directory private. The application records in the example
are local test fixtures. A deployed verifier must obtain
[authenticated statements](qafold/section6/README.md#what-a-verifier-needs-to-trust)
from the application.

## 3. Reproduce the model workloads

Obtain the checkpoints separately and follow the
[input directory conventions](README.md#benchmark-prepared-model-inputs).
The default data root is `../model-data`. To use a different disk, set
`PARCOMM_DATA` to the parent directory of the four cases once.
W8A8 uses signed bytes. BF16 preserves the original bit patterns as
signed 16-bit words.

### Checkpoint identity

The [checkpoint manifests](results/reference/checkpoints/) list the safetensors
index and all weight shards by basename. They come from the QAFold v6 run.
Set `PARCOMM_DATA` to the checkpoint parent if needed. To check the original
files before using the converter, run the following in Bash at the repo root.

```bash
(
  set -eu
  manifests="$PWD/results/reference/checkpoints"
  data="${PARCOMM_DATA:-../model-data}"
  check_model() { (cd "$data/$2" && sha256sum --check "$manifests/$1.sha256"); }
  check_model 8b8 Llama-3.1-8B-W8A8
  check_model 8b16 Llama-3.1-8B-BF16
  check_model 70b8 Llama-3.1-70B-W8A8
  check_model 70b16 Llama-3.1-70B-BF16-community
)
```

This optional check reads all selected files once. For one case, keep
only its `check_model` call. A repacked checkpoint can differ bytewise
even if tensor values agree. [Input provenance](results/reference/README.md#workload)
explains which identities the two archived runs recorded.

### Run the suite

```bash
cargo bench --bench parcomm -- all
```

This runs Dory followed by wrapped QAFold for each case, sequentially,
once per backend with 64 prover threads. Replace `all` by one case below
to run a single pair. Select `dory` or `qafold` in place of `parcomm` for
just one backend. The separate `qafold_public` target uses public metadata.

| Case | Model | Matrix slots | Logical capacity | Packed log | Terminal log | Auxiliary interleave log |
|---|---|---:|---:|---:|---:|---:|
| `8b8` | 8B 8-bit | 512 | 2^34 | 4 | 10 | 7 |
| `8b16` | 8B 16-bit | 512 | 2^34 | 4 | 11 | 7 |
| `70b8` | 70B 8-bit | 1,024 | 2^37 | 6 | 13 | 8 |
| `70b16` | 70B 16-bit | 1,024 | 2^37 | 6 | 14 | 7 |

The last three columns apply to wrapped QAFold. The large opening
has two code switches. [Dory capacities](benchmarks/dory/README.md#capacity)
bound the bucket count separately. The 8B dense BVA has logical length
2^33 within the public capacity of 2^34.

When streaming raw checkpoints, the [Dory preflight](benchmarks/dory/benches/experiment_llama70B_8bit.rs)
requires 40, 64, 320 and 320 GiB of available memory in table order.
The shared reference server had two Xeon Gold 6342 CPUs (48 physical
cores, 96 hardware threads) and 377 GiB of usable RAM. The reference
runs peaked at 40.64 GiB for 8B and 265.37 GiB for 70B.
A prepared 70B BF16 stream occupies about 132 GiB on disk.

### Check a fresh run

Use the exact `Private results` directory printed by Cargo. For a full
paired run, paste the directory at the prompt and run the checker.

```bash
read -r -p "Private results directory: " run
python3 scripts/check_run.py --all "$run"
```

Omit `--all` for a single backend, one model pair or a generated example.
The checker reads the recorded verification outcomes, stage times, proof
lengths and peak RSS. It checks the measurements against `metrics.json`
and prints the first-use table in seconds, KiB and GiB. It does not rerun
the verifiers or overwrite the reference tables. For the full suite,
`--all` also requires exactly four cases on each of Dory and wrapped
QAFold. The public-metadata benchmark uses a different measurement format.

## 4. Interpret the measurements

Each `metrics.json` reports commit, open, total prover, setup and verifier
seconds, proof KiB and peak RSS in GiB. Setup, input preparation and claim
generation are excluded from prover and verifier times.
[Reference definitions](results/reference/README.md) describe the differences
between first use and opening an already registered model.

Dory verifies the decoded proof in process. Wrapped QAFold includes native
registration and both outer proving stages. Proof size sums the two public
proof files. Verification sums two independent single-threaded checks with
reading and decoding. The additional joint check binds both proofs to the
application records and is excluded from the timing. QAFold peak RSS is
the maximum across native proving, registration wrapping and opening wrapping.

On a fresh QAFold registration, the native `total_prover_seconds` sums
commitment, certificate issuance, native registration and opening with
serialization. The full prover adds both wrapper times. When the native
demo reuses a registration, `registration_reuse_seconds` records the
separate check. The paired runner always measures a fresh registration.

The [stage commands](benchmarks/qafold_zk/README.md#local-end-to-end-check)
and the [advanced Python runner](scripts/run.py) remain available for
custom inputs or individual checks. The Python runner uses `qafold-zk`
for the wrapper and `qafold` for the public experiment.

Each reference row is one observation on a shared server. Concurrent
workloads can affect timing. Compare
the input profiles, phase accounting and verification outcomes before
interpreting timing differences. See [provenance](PROVENANCE.md) and
[licenses](LICENSES.md) for the bundled sources and model exclusions.
