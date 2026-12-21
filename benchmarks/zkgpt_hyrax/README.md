# zkGPT Hyrax CPU benchmark

This standalone polynomial commitment benchmark uses the signed-integer
commitment kernel from [zkGPT](https://github.com/security-Anonymous/zkGPT/tree/8fcde848e96da815ce3324fa5e25f605d290402c)
and its [mcl submodule](https://github.com/herumi/mcl/tree/0ede57b846f02298bd80995533fb789f9067d86e).
The adapter uses mcl's `mcl::BN254` parameters. It opens public evaluations
without blinding or an outer ZK proof. The measurements cover the PCS only.
The [Rust Hyrax benchmark](../hyrax/README.md) uses a different construction.

## Build and test

Run from the ParComm root on Linux with Bash, Git, tar, Make, g++, the
OpenSSL and GMP development packages, and Python 3.10 or later. Supply a
local zkGPT checkout containing commit `8fcde848e96da815ce3324fa5e25f605d290402c`.
Its initialized `3rd/mcl` submodule must contain commit
`0ede57b846f02298bd80995533fb789f9067d86e`. These repositories are external
dependencies. The script exports both revisions into the experiment directory
and builds there. It does not modify either source checkout.

```bash
export ZKGPT_UPSTREAM=/path/to/zkGPT
bench=benchmarks/zkgpt_hyrax
work=$(mktemp -d)
bash "$bench/build.sh" "$work"
binary="$work/build/zkgpt_hyrax_bench"
python3 "$bench/test_adapter.py" "$binary" "$work/tests" --threads 4
```

Look for `ADAPTER_TESTS_PASSED`. The tests check the integer kernel
against generic multiscalar multiplication, signed extrema, ragged input
reconstruction, batching, independent verification and tamper rejection.
They need no model weights. To rebuild an existing workspace with
`upstream/hyrax.cpp` and `deps/mcl-<commit>/` already extracted, unset
`ZKGPT_UPSTREAM` and pass that workspace to `build.sh`.

## Model runs

Use GNU `/usr/bin/time`, procps and a Python environment with NumPy from
[requirements.txt](../../requirements.txt). Place the four Llama 3.1
safetensors checkpoints in the subdirectories named by the first column
of each entry in [cases.json](../hyrax/cases.json). Each entry also gives
the converter family, storage type, expected entry count and digest.
W8A8 supplies signed 8-bit inputs. BF16 uses raw bit patterns interpreted
as signed 16-bit integers.

```bash
python3 "$bench/run_models.py" --models /path/to/checkpoints \
  --output "$work/results" --scratch /path/to/large/scratch \
  --binary "$binary" --threads 48
```

The runner uses [modelconvert.py](../../preprocessing/modelconvert.py)
and the shared cases file by default. Use `--converter` and `--cases`
to override their paths. Allow space for one compact input at a time
(up to 141,199,687,680 bytes). Each case runs once. The runner requires a
new output directory and removes its own scratch input only after successful
verification. It writes per-case records and a combined `summary.json`.
The completion marker is `ALL_REQUESTED_CASES_VERIFIED`.

To verify a saved result without accessing the model, use its original
layout, commitments and group proofs together.

```bash
"$binary" verify "$work/results/8B-8bit/pcs" 1
```

The optional `report_results.py EXPERIMENT_DIR` processes historical
archive bundles. It requires local source and result archives, their
manifests and `cases.json`, plus a Python version with tar extraction
filters. Fresh measurements already have summaries from `run_models.py`.

## Scope and timing

The CPU driver joins its workers and assigns each worker a bucket
workspace. It calls the unchanged five-window signed `perdersen_commit`
kernel. Both input widths use one 16-bit window. Aggregate coefficients
are full-field elements, so opening time can scale differently from
commitment time.

The adapter zero-pads each row-major matrix to a power of two with an
even exponent, then groups matrices of equal padded capacity. One full
field aggregate resides in memory at a time, up to 2^30 elements. A
SHA-256 Fiat–Shamir transcript binds the layout and all matrix commitments
before deriving batching coefficients and a common evaluation point per
group. Each group uses one row projection and recursive inner-product
opening. Setup derives domain-separated generators by hashing to the curve.

| Metric | Included work |
|---|---|
| Prover | Commitment, homomorphic aggregation, projection consistency check, opening and proof serialization |
| Independent verifier | One thread, commitment and proof I/O, decoding, aggregation and opening verification |
| Proof size | Serialized values, final scalars and round messages. Row commitments and layout are separate |
| Peak RSS | Prover process high-water mark from GNU time, including setup and loading allocations |

Input conversion, matrix loading and key setup are separate from prover
time. Verifier setup is also separate. Retain the original commitments and
layout when comparing proofs across runs.
