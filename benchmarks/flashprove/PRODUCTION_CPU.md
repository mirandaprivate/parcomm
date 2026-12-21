# Production FlashProve PCS on CPU

This benchmark requires a full [FlashProve 0.16.0 checkout](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c)
at revision `9e2bdd8ff5bf9c62f18263d7dac189b0400b260c`. The bundled
`upstream/blocks` supports the [standalone benchmark](README.md) only.
Production layout also needs upstream `prover/` headers.

## What is ported

| Component | CPU implementation and checks |
|---|---|
| Layout | `production_layout.h` uses upstream `common/weight_layout.h` to decode dense and MoE layouts with A/S/P groups and balanced signed base-256 digits. |
| Weight table | `production_table.h` uses upstream `HfTableParams`, W-to-M coordinates and padding. It reads signed-byte intervals on demand. |
| Randomness | The anchor and leaf key schedule, `hf_mask8`, `hf_salt5` and `pad_block` are checked against upstream reference code. |
| Encoding | Parallel interval encoding is tested against direct polynomial evaluation, including positions in domains of size 2^32, 2^33 and 2^34. |
| Commitment | One global Merkle root with cached upper nodes. Tests compare roots against an independent production tree reference. |
| Keeper | The unchanged upstream `hf::HfKeeper` uses CPU `HfSeams` and memory callbacks in place of CUDA. |
| Opening | One pass over weights reconstructs all queried intervals. The keeper checks cached nodes and preserves path ordering and serialization. |
| Fold | A separate traversal computes the folded row and omega in native coordinates. |
| Parameters | The upstream `sized_table` and LIN planners consume the policy file. Production validation checks the table dimensions. |
| Anchor and leaf | The lifecycle test calls `make_key/check_key` (WF and one-time LIN), `make_entry/check_entry` (LINK), then later LIN on the verified leaf. The opening counter spans these phases. |
| Verification | The upstream LIN, FOLDEQ, proximity and Merkle verifiers use distances from the same policy. |

## Run validation

Run from the ParComm root as an ordinary Linux or WSL user with Bash,
Git, g++ and OpenMP. To use an existing clean checkout without network
access, set the variable below to its absolute path.

```bash
export FLASHPROVE_UPSTREAM=/path/to/FlashProve
bash benchmarks/flashprove/validate_production.sh
```

With `FLASHPROVE_UPSTREAM` unset, the validation script uses the ignored
`benchmarks/flashprove/production_upstream/` checkout and clones the pinned
source if that directory is absent. Both build scripts check the revision,
tracked changes and required headers. Validation prints the temporary build
directory containing executables and synthetic fixtures.

Validation covers production roots/columns, unchanged HfKeeper serialization,
fold/omega, six tensor layouts, large-domain intervals, the anchor/leaf lifecycle,
wrong-value and corrupted-proof rejection, fresh-process verification, and the
old path's 81 differential configurations. The synthetic lifecycle fixture uses
a 128-bit planner target with configured proof of work and reports
`YES_WITH_WORK` on acceptance.

## Standalone PCS executable

`production_bench` accepts the following arguments from the build directory.

```sh
./production_bench plan   POLICY MATRIX_ROWS OUTPUT_PREFIX
./production_bench prove  POLICY MATRIX_ROWS OUTPUT_PREFIX W_I8 THREADS PART KEEP
./production_bench verify POLICY MATRIX_ROWS OUTPUT_PREFIX
```

`W_I8` contains exactly `MATRIX_ROWS * 2^policy.block_log` signed bytes
in row-major order after weight layout and digit decomposition. Generate it
with [production_inputs.py](production_inputs.py) and the layout executable
from the model build. The driver uses `PART=22` and `KEEP=12` for model runs.
Use a fresh output prefix. Retain the trusted statement with the proof.

Each proof opens a single public multilinear evaluation, including a
one-time proximity test. Prover time covers commitment, evaluation, opening
and proof serialization. Setup and file writes are separate. The in-process
verifier excludes setup. The independent `verify` timer includes proof and
statement reading and decoding. The proof contains four 8-byte length fields.
Peak RSS is the Linux process high-water mark in KiB, including setup and
mapped input.

## Input conversion and scope

The converter supports dense Llama safetensors checkpoints. It uses
`production_layout_dump` to export the upstream layout for seven projection
matrices per layer, the embedding and the output head. The PCS matrix omits
norm and scale tensors. Integer I8 weights retain their values. Floating
tensors use per-tensor power-of-two scaling and nearest-even rounding with
magnitude limits of 127 at 8 bits and 32,639 at 16 bits. Most weights
occupy two digit planes and embeddings use four at both widths. The
converter records its scales and rejects unrepresentable carries.
`test_production_inputs.py` reconstructs every synthetic tensor element
and checks query/key placement, signed carries and padding.

The tests cover a standalone PCS and a synthetic anchor and leaf lifecycle
with `slots 1`. The latter uses `WfCpu` and `EngineCpu` in one process.
Their memory requirements for full 70B or 400B anchor generation remain
unmeasured. New commitments require fresh keys and counters. The port
does not persist secret seeds across sessions, calibrate activations, run
inference or create `cp_verify` inference-proof containers.

## Model runs

Use Python 3.10 or later with NumPy from [requirements.txt](../../requirements.txt)
and GNU `/usr/bin/time`. Keep the checkout from the validation step.
The model build script uses the same checkout and never downloads sources.
It builds the PCS and layout executables, runs synthetic checks and tests
the converter against a generated checkpoint. The checkpoint directory
names are listed in the [model table](README.md#run-a-model).

```bash
bench=benchmarks/flashprove
work=$(mktemp -d)
bash "$bench/build_production_models.sh" "$work/build"
python3 "$bench/run_production_models.py" --case 8B-8bit --threads 48 \
  --models /path/to/checkpoints --output "$work/results" \
  --scratch /path/to/large/new-scratch \
  --binary "$work/build/production_bench" \
  --layout-binary "$work/build/production_layout_dump"
```

Omit `--case` for all four cases, or repeat the option to select several.
Both output and scratch directories must be new. Each case runs once.
The runner writes `summary.json`, records independent verification in
each case's `verify.log` and removes its generated W matrix after both
verification steps succeed. Input conversion runs separately and is
excluded from prover time and prover RSS. Setup is separate. The native
planner targets 128 bits with zero configured proof of work. Each result
covers a standalone one-time LIN opening. The synthetic lifecycle test
checks the anchor and leaf separately.

For the inspected 70B configuration (80 layers, width 8192, 64 query heads,
8 KV heads, feed-forward width 28672, vocabulary 128256), W has 583680 rows
and 262144 columns. Allow 142.5 GiB for the matrix at either width and
another 2 GiB of scratch space. These figures describe disk space only.
