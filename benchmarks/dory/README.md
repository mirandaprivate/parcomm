# Section 6 Jolt/Dory benchmarks

Use `cargo bench --bench dory` for a generated example or
`cargo bench --bench dory -- 8b8` for a Llama run. The
[runner](../../README.md#model-experiments) sets the thread count and
selects the input files. The targets below expose the individual stages.

Run these targets from the repository root. Cargo selects
`parcomm-dory-bench` and resolves Jolt directly from [the bundled crates](../../third_party/jolt/crates/).

| Target for `cargo bench --locked --bench` | Arguments after `--` |
|---|---|
| `dory_e2e` | `homogeneous` with dimensions, or a model preset |
| `dory_llama` | `--help` lists checkpoint, converter and capacity options |
| `experiment_llama8B_8bit`, `experiment_llama8B_16bit` | `--input PATH` for an 8B checkpoint |
| `experiment_llama70B_8bit`, `experiment_llama70B_16bit` | `--input PATH` for a 70B checkpoint |
| `packed_eo_bitwidth` | `8 8 --smoke` for an 8-bit vector of length 256 |
| `packed_eo_ab` | `--bucket-count 2 --bucket-log 4 --repetitions 1` |
| `field_mul` | `65536` for 65,536 BN254 multiplications per chain test |
| `short_field_mul` | `--rows-log 8 --repetitions 1` |

Examples live in `examples/`. Use `cargo run --locked -p parcomm-dory-bench
--example NAME` with `dory_experiment`, `gen_params`, `group_add_probe`,
`packed_eo` or `parcomm_e2e`. The original `experiment` example in
`poly-commit` keeps its own name.

## Capacity

Choose the public capacity before preparing the witness. The default profiles
are fixed by the benchmark workload class. Each number is an upper bound.

| Workload | Matrices | Buckets | BVA entries | Maximum side |
| --- | ---: | ---: | ---: | ---: |
| `homogeneous`, local smoke fixtures | 8 | 128 | 2^12 | 2^6 |
| Llama 8B, i8 and i16 | 512 | 8192 | 2^34 | 2^18 |
| Llama 70B, i8 and i16 | 1024 | 16384 | 2^37 | 2^18 |
| `parcomm_e2e` decreasing family | 32 | 512 | 2^34 | 2^17 |
| `parcomm_e2e` uniform family | 16384 | 262144 | 2^34 | 2^17 |

Use `--max-matrices` and `--max-buckets` to set independent count bounds.
Use `--capacity-log` and `--point-width` for the base-two logarithms of the
entry and side bounds. Unspecified bounds keep the selected profile's defaults.
The matrix-index width is computed from the public matrix bound alone.
The CLI accepts 1–16384 matrices, at least as many buckets and up to 262144,
an entry logarithm of 2–37, and a side logarithm of 1–18. These limits bound
the setup and lookup tables. An oversized input fails before proving.
`--target-log` retains its role as a check on the input's logical domain.

For a tiny converted fixture, pass `--smoke-capacity` to `dory_e2e` or
`dory_llama`. The four streaming Llama benchmarks use the smoke profile
when `--allow-noncanonical-layout` is paired with `--allow-non-64-threads`.
The `parcomm_e2e` example also uses smoke defaults for local runs with
`--allow-non-64-threads`. Explicit bounds override the smoke defaults.

The following two runs use identical public bounds and bit width.

```sh
export RAYON_NUM_THREADS=4
cargo bench --locked --bench dory_e2e -- \
  homogeneous --matrix-count 1 --rows 4 --cols 8 --allow-non-64-threads \
  --max-matrices 4 --max-buckets 32 --capacity-log 6 --point-width 3
cargo bench --locked --bench dory_e2e -- \
  homogeneous --matrix-count 2 --rows 4 --cols 4 --allow-non-64-threads \
  --max-matrices 4 --max-buckets 32 --capacity-log 6 --point-width 3
```

Shape validity is enabled by default. `--skip-shape-validity-proof` is for
timing the opening alone. The prover seeds a new cryptographic RNG from the
operating system for each run. The legacy numeric `--seed` is parsed and
ignored. `--show-private-input` opts into private diagnostics such as dimensions,
counts, file paths and sizes. Keep commands, error logs, timings and memory
samples private too. They can reveal workload information.

For library integrations, pass the agreed capacity to
`commit_opening_collection_with_capacity`. Tight-capacity helpers publish
the exact counts. Pin the expected commit statement and the authenticated
point and value commitments at the verifier. Shape validity can be proved
either inline per opening (`prove_validity_opening` /
`verify_validity_opening`) or once at commit time via
`prove_shape_registration` and `verify_commit_registration`, producing a
certified `RegisteredCommitStatement` that amortizes subsequent openings
through `prove_opening` and `verify_registered_opening`. The benchmark checks
its own serialization round trip. Equal proof lengths test only the public
encoding. They do not establish zero knowledge or authenticate an external
application.
