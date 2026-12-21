# FlashProve CPU PCS benchmarks

The CPU benchmarks use FlashProve revision
`9e2bdd8ff5bf9c62f18263d7dac189b0400b260c`. Each opens one public
multilinear evaluation. They measure the commitment scheme separately
from ParComm, model inference and CUDA execution.

| Path | Inputs and dependencies |
|---|---|
| [Standalone streaming PCS](#build-and-test) | Flattened signed integers and the bundled [upstream blocks](upstream/blocks) |
| [Dense CPU reference](NATIVE_DENSE.md) | Synthetic checks and allocation estimates using the same bundled blocks |
| [Production layout on CPU](PRODUCTION_CPU.md) | Signed-byte digit planes and the full external FlashProve checkout |

## Build and test

Run from the ParComm root as an ordinary user on Linux or WSL with Bash,
g++ 13 or later and OpenMP. The synthetic tests need no model or GPU.
The commands below use only source files distributed with ParComm.

```bash
bench=benchmarks/flashprove
build=$(mktemp -d)
flags=(-std=c++17 -O3 -fopenmp -DBLK_FIELD=2 -DBLK_HASH=1
       -I "$bench/upstream/blocks" -I "$bench/cpu")
g++ "${flags[@]}" "$bench/cpu/equivalence_test.cpp" -o "$build/equivalence"
for name in native_test model_bench; do
    g++ "${flags[@]}" -DSERVING_BUILD "$bench/cpu/$name.cpp" -o "$build/$name"
done
"$build/equivalence"
"$build/native_test"
```

The equivalence test compares 81 synthetic configurations with the upstream
CPU reference. It checks encoding, root, record, folded values, Merkle
opening bytes, LIN proof bytes and verification. The native test uses
the upstream planner, accepts a valid opening and rejects both a changed
public value and a modified proof.

## Run a model

The Python runner needs GNU `/usr/bin/time`, Python 3.10 or later and
NumPy from [requirements.txt](../../requirements.txt). Supply the
safetensors checkpoint directory for the chosen case.

| Case | Directory under the checkpoint root |
|---|---|
| `8B-8bit` | `Llama-3.1-8B-W8A8` |
| `8B-16bit` | `Llama-3.1-8B-BF16` |
| `70B-8bit` | `Llama-3.1-70B-W8A8` |
| `70B-16bit` | `Llama-3.1-70B-BF16-community` |

```bash
python3 "$bench/run_models.py" --case 8B-8bit --threads 48 \
  --models /path/to/checkpoints --converter preprocessing/modelconvert.py \
  --binary "$build/model_bench" --output "$build/results" \
  --scratch /path/to/large/scratch
"$build/model_bench" verify "$build/results/8B-8bit/result"
```

Omit `--case` to run all four sequentially. The runner requires a fresh
output directory. It checks the compact input's element count and SHA-256
against the reference workload before starting the benchmark. Allow space
for one compact input plus 2 GiB, up to 141,199,687,680 input bytes for
70B at 16 bits. Each input is removed after independent verification.
Inspect `result.json` and `independent-verify.json` in each case directory.

The direct interface is
`model_bench INPUT WIDTH THREADS OUTPUT_PREFIX MATRIX_LOG [plan]`.
Width is 1 or 2 bytes, with 1–64 threads and a matrix log of 8–24
(default 20 in the runner). Use a fresh prefix and retain the trusted
statement with the proof. `model_bench verify OUTPUT_PREFIX` verifies
using these files without loading model weights.

## Input representation and metrics

The converter preserves BF16 payloads as signed 16-bit patterns and uses
signed 8-bit inputs for W8A8. The standalone benchmark embeds these
integers directly in Goldilocks and zero-pads the flattened table.
The production-layout benchmark uses a separate numeric quantization
and signed-byte decomposition.

The streaming implementation encodes intervals, hashes column segments,
caches the upper Merkle levels and reconstructs queried subtrees on demand.
It uses upstream field, hash, transcript, proximity and verifier routines.
LIN includes the one-time proximity test in each opening. The request-mask
oracle has coefficient zero in the public evaluation claim. The planner
targets 128 bits per round with no proof of work.

| Metric | Included work |
|---|---|
| Prover | Commitment including record, plus opening including evaluation and serialization |
| Independent verifier | One thread, statement and proof I/O, decoding and verification |
| Proof size | Four parts with four 8-byte framing lengths. The statement is separate |
| Peak RSS | Prover process, recorded in `resources.log` |

Setup, conversion, input preparation and proof file writes are separate
from prover time. The verifier reconstructs parameters before its timer
starts. Historical server logs remain in local archives.

