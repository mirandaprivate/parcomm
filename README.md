# ParComm

ParComm commits to model parameter matrices and proves multilinear evaluation
claims. It supports Jolt/Dory over BN254 and QAFold over two small fields.

[Evaluation guide](ARTIFACT.md) · [Paper to code](IMPLEMENTATION.md) · [Paper tables](results/paper-tables.md) · [Summary](results/summary.md) · [CSV](results/summary.csv)

## Quick start

To check the published results with Python 3.10+ and its standard library,
run `python3 scripts/summarize.py --check`. This checks the three reference
records, the four checkpoint manifests and all seven [paper tables](results/paper-tables.md).
It requires no model weights. To generate fresh proofs, use the example below.

Run from the repository root on x86-64 Linux or WSL2 with Rustup, a C
toolchain, a linker and GNU time (`/usr/bin/time`). Install the pinned
toolchains once. Cargo downloads locked dependencies on the first build.

```bash
rustup toolchain install nightly-2026-03-21 --profile minimal
rustup toolchain install 1.97.1 --profile minimal
cargo bench --bench parcomm
```

With no case argument this runs small examples on Dory and QAFold,
including ZK registration, opening and independent verification. It needs
no model weights or Python. Each successful run prints `"verified": true`
and saves the measurements in a fresh private directory under `runs/`.

## Model experiments

Put the checkpoint directories under `../model-data` or set `PARCOMM_DATA`
once. Raw checkpoints use Python 3.10+ and NumPy from
[requirements.txt](requirements.txt). [Prepared inputs](#benchmark-prepared-model-inputs)
use Rust alone. For example, run both Section 6 backends on Llama-8B 8-bit with

```bash
cargo bench --bench parcomm -- 8b8
```

| Goal | Command |
|---|---|
| All four cases on both Section 6 backends | `cargo bench --bench parcomm -- all` |
| ParComm with Jolt/Dory | `cargo bench --bench dory -- 8b8` |
| ParComm with QAFold and the ZK wrapper | `cargo bench --bench qafold -- 8b8` |
| ParComm with QAFold and public metadata | `cargo bench --bench qafold_public -- 8b8` |

Replace `8b8` with `8b16`, `70b8`, `70b16` or `all`. Each model runs once
per selected backend, sequentially. The `dory` target measures ParComm.
Here Jolt supplies the Dory backend for the full hiding protocol.

See the [evaluation guide](ARTIFACT.md#3-reproduce-the-model-workloads) for
memory requirements, timing boundaries and output files. For a fresh run,
pass the directory printed by Cargo to `python3 scripts/check_run.py`.
Add `--all` to require all eight measurements from the paired model suite.

## Tests and builds

Each workspace can be tested independently. These commands use generated
inputs and require no model weights. For a quick check, run
`cargo test --locked -p batch -p parcomm-bench --lib`. The full workspace
suite can take around ten minutes, including the multilinear Brakedown
tests in `poly-commit`. The [optional Rust Hyrax benchmark](benchmarks/README.md#generated-cpu-checks)
also needs Rust 1.95 (`rustup toolchain install 1.95 --profile minimal`).
With NumPy installed, `python3 -m unittest preprocessing.test_modelconvert`
checks BF16 preservation and equality between streamed and saved BVA inputs.

```bash
# Root libraries, Dory tests and benchmark compilation
cargo test --locked --workspace
cargo bench --locked -p parcomm-dory-bench --no-run

# QAFold libraries with Section 6 enabled
for field in f65521 koalabear; do
  cargo +1.97.1 test --locked --manifest-path "qafold/$field/Cargo.toml" \
    --features section6 --lib
done

# Binius64 outer proof and opening gadgets
RUSTFLAGS="-Ctarget-cpu=native" cargo +1.97.1 test --locked --release \
  --manifest-path benchmarks/qafold_zk/Cargo.toml --workspace --lib -- --test-threads=1
```

Set `CARGO_TARGET_DIR` to put build products on a different disk. The
customized sources are in `third_party/` and `vendor/`. The outer wrapper
builds directly from the [prepared Binius64 sources](third_party/binius64/README.md).

## Benchmark prepared model inputs

The runner first looks for the case directory under `PARCOMM_DATA`
(default `../model-data`). When it is absent, the runner streams the
corresponding checkpoint through the converter.

| Case directory | Checkpoint directory | BVA file | QAFold field |
|---|---|---|---|
| `8b8` | `Llama-3.1-8B-W8A8` | `model.bva.i8` | F65521 |
| `8b16` | `Llama-3.1-8B-BF16` | `model.bva.i16` | KoalaBear |
| `70b8` | `Llama-3.1-70B-W8A8` | `model.bva.i8` | F65521 |
| `70b16` | `Llama-3.1-70B-BF16-community` | `model.bva.i16` | KoalaBear |

To identify the checkpoint files used in the reference experiments,
[verify the index and shard checksums](ARTIFACT.md#checkpoint-identity) before conversion.
The directory names are local conventions. They do not identify an upstream revision.

For a paired run place the BVA file, `model.manifest.json` (Dory) and
`description.json` (QAFold) together in the case directory. Both backends
read the same dense BVA. An incomplete case directory raises an error.
For 70B BF16 the runner also recognizes the older checkpoint name
`Llama-3.1-70B` when the listed name is absent.

The [Dory](benchmarks/dory/README.md), [QAFold](benchmarks/qafold/README.md)
and [outer proof](benchmarks/qafold_zk/README.md) guides document the
individual stages and advanced options.

## Optional checkpoint conversion

Skip this section if your data is already prepared. Obtain the weights
separately under the model license. The bundled converter uses Python 3.10+
and NumPy 2.2.6. It can run on a different machine from the prover.

```bash
(
set -e
umask 077
data="${PARCOMM_DATA:-../model-data}/8b8"
mkdir -p "$(dirname "$data")"
mkdir "$data"

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
input=(--input /data/Llama-3.1-8B-W8A8 --model-family llama-w8a8 --storage-dtype i8)
.venv/bin/python preprocessing/modelconvert.py convert "${input[@]}" \
  --output-dir "$data" --name model
.venv/bin/python preprocessing/modelconvert.py describe-json "${input[@]}" \
  > "$data/description.json"
)
```

For BF16, use `--model-family llama-bf16 --storage-dtype i16`. The
converter preserves the original BF16 bits. Copy the BVA, manifest and
description to the benchmark machine. The conversion environment stays on the preparation machine.

For automated resource logging, [scripts/run.py](scripts/run.py) uses GNU `time`
and streams the checkpoint through the converter. To regenerate the reference
tables, run `python3 scripts/summarize.py` using the standard library.

## Interpreting the reference results

The [Section 6 tables](results/summary.md) report the cost of a first
commitment and opening, followed by the cost of an opening after registration.
Both backends use 64 prover threads. Setup, input preparation and claim
generation are separate. Dory verifies its decoded proof in process.
QAFold uses independent verifier processes for registration and opening.
See the [metric definitions](results/reference/README.md) before comparing
proof sizes or verifier times.

The reference rows use the 2026-12-19 hiding Dory run and the 2026-12-22
QAFold v6 run with preprocessed wiring. The two runs used the same model
profiles on separate dates. They measure parameter commitments and
openings and exclude inference.

## Repository guide

| Path | Contents |
|---|---|
| `batch/`, `atomic_proof/`, `fs/`, `mat/`, `poly-commit/` | Jolt-backed protocol libraries |
| [Cargo runner](benchmarks/runner/src/lib.rs) | Case selection, verification and per-run measurements |
| [Dory benchmarks](benchmarks/dory/README.md) | Presets, capacity bounds, components and examples |
| [QAFold benchmarks](benchmarks/qafold/README.md) | F65521, KoalaBear and Section 6 native stages |
| [Outer ZK wrapper](benchmarks/qafold_zk/README.md) | Registration, proving and joint verification |
| [FlashProve](benchmarks/flashprove/README.md), [Rust Hyrax](benchmarks/hyrax/README.md), [zkGPT Hyrax](benchmarks/zkgpt_hyrax/README.md) | Standalone PCS baselines |
| [`results/reference/`](results/reference/README.md) | Archived measurements distributed with the repository |
| `results/local/` | Local experiment inputs, logs and archives, ignored by Git |
| [Provenance](PROVENANCE.md), [licenses](LICENSES.md), [evaluation guide](ARTIFACT.md) | Source origins, attribution and verification steps |
| [Implementation map](IMPLEMENTATION.md) | Protocol stages, verification interfaces and tests |
