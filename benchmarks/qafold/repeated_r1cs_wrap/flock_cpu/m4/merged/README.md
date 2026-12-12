# QAFold planning for the optimized v7 wrapper

This directory keeps the earlier [frozen M4 build](../README.md) intact. The new build uses the same Flock and M4 defaults on a snapshot with QAMERGE1 support. It preserves the v4 hidden statement, the v7 grouped products, the native 100-bit query parameter and the masked GHASH128 additive FRI policy with 232 queries at rate 1/2. The parameter values alone do not establish end-to-end security.

## Select a policy

Pass `--outer-version 7 --optimize-inner` to the **prepared tree's** `run_outer.py`. This is opt-in. Before reading the private stream or creating a new commitment, the runner uses the public capacity and the Rust wire planner to compare the following options.

* The best original QAINTLV1 plan with a terminal log at most 10.
* QAMERGE1 with one or two switches. Each switch authenticates the generator and witness rows at the same sampled positions, retaining both Merkle checks. The terminal vector is sent once.

The runner minimizes the serialized **private** proof length, breaking ties by wider interleaving and then fewer switches. The chosen parameters are bound into the commitment. Keep them fixed for subsequent checks. The runner checks actual private bytes and the opening schedule, removes the private bundle and launches an independent single-threaded verifier. The outer proof, verifier cost and prover time have separate measurements.

The default width floor is `--interleave-log 7` (128 columns). Use `6` to also consider 64 columns. Narrower interleaving can increase memory for row hashes and setup. Use `--optimize-merged` to consider only merged plans, or `--merged-switches 1` or `2` to fix the switch count at the requested width. With `--optimize-inner`, an explicit `--terminal-log` restricts planning to the original wire. With no selection flag the original path remains available.

## Reproduce on Linux or WSL

Run from this directory. Use Rust 1.97.1 with the same offline dependencies as the Flock build. The preparation script checks the 5,591-file manifest. If the checkout has changed, pass the frozen archive as the second argument to `prepare.sh`. Always build on the target CPU.

```bash
store=$(realpath ../../../build/m4-merged-v7-20261213)
tree=$(mktemp -d)/v7
bash prepare.sh "$tree" "$store/source.tar.gz"
# Alternatively, use bash prepare.sh "$tree" with a fresh path and a matching checkout.
bash build.sh "$tree"
python3 -B check_plans.py "$tree"
python3 -B plan_models.py "$tree" --interleave-log 7
python3 -B plan_models.py "$tree" --interleave-log 6
native="$store/native"
wrap="$tree/benchmarks/qafold/repeated_r1cs_wrap"
python3 -B "$wrap/test_extension_plan.py" --bin "$tree/target/release/model_zk" --native-dir "$native" --logical-log 22 --threads 4
python3 -B check_merged.py "$tree" "$native" "$tree/smoke" --threads 4
```

The native inputs are the QAMERGE1-capable Linux executables `parcomm-qafold` and `parcomm-qafold-koalabear-8b`. The local build directory contains these binaries, the wrapper, the pinned wrapper source archive and SHA-256 receipts. These files are outside Git. Check `bundle.sha256` there before reusing the binaries on a compatible host. No input model is needed for these checks.

## Results and limits

[Model plans](model-plans.csv) use log capacities 34 and 37, with packed logs 4 and 6. The reference is the best original plan at 128 columns with a terminal log cap of 10. All model rows are exact serialized-length calculations from public capacities. No model-scale proofs were generated in this test.

[Local timings](local-8slot.csv) cover synthetic log-14 inputs, eight slots, four prover threads, one independent verifier thread and one run per configuration on a WSL i7-8700K with AVX2. GFNI was unavailable locally. The CPU load varied. The first four variants per field shared points. The final cross-format check used fresh private points and the same prover binary. Only the Python runner changed between the two sets. The earlier runner is saved in `records/before-cross-format-run_outer.py`. The native proof, witness and wrap time are included in total prover time. Input, claim generation and setup are recorded separately. Independent verification includes proof input and excludes setup.

| Case | Policy |
| --- | --- |
| legacy | Original wire at 128 columns, terminal log 7 |
| one, two | Fixed merged cuts at 8 columns |
| auto | Merged-only search, minimum 8 columns |
| selected | Cross-format search, minimum 8 columns |

In both fields the selected plan used 32 columns and the original wire. It reduced private bytes and hash compressions, but control shards increased from one to two. The final proof grew in both fields. Use direct measurements when selecting for outer proof size or end-to-end latency. The tests also rejected a changed switch policy, proof-body corruption and projection corruption for each field.
