# Upstream dense CPU path check

`cpu/native_dense_check.cpp` uses the unmodified upstream `IndexCpu` with
the standalone LIN planner and statement format. The allocation estimates
below apply only to this dense reference. The [production-layout CPU port](PRODUCTION_CPU.md)
streams the codeword in intervals.

The small test checks native verification and rejection of a changed
evaluation and a corrupted proof. The allocation-only planner uses the
upstream shape and `sizeof(F)` without allocating a model.

| Workload | Input table (GiB) | Stored messages (GiB) | Tail (GiB) | Codeword (GiB) | Simultaneously live arrays, lower bound (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8B, either input width | 63.937317 | 63.937500 | 0.062500 | 128 | 255.937317 |
| 70B, either input width | 1022.997070 | 1023 | 1 | 2048 | 4094.997070 |

These **allocation estimates** exclude Merkle
storage, encoder temporaries, allocation overhead and opening workspace. They
use the existing benchmark's `matrix_log=20`, field embedding and padding.
`IndexCpu` copies the input table into its message vector while allocating
the full codeword. These arrays coexist during construction.
8-bit and 16-bit source integers both become 8-byte Goldilocks field elements.

Run from the ParComm root with the [standalone build prerequisites](README.md#build-and-test).

```sh
bench=benchmarks/flashprove
build=$(mktemp -d)
g++ -std=c++17 -O3 -fopenmp -DSERVING_BUILD -DBLK_FIELD=2 -DBLK_HASH=1 \
  -I "$bench/upstream/blocks" -I "$bench/cpu" \
  "$bench/cpu/native_dense_check.cpp" -o "$build/check"
"$build/check" plan
"$build/check"
```
