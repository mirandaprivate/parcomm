# Hidden Packed EO bit-width sweep

The [Rust benchmark](../dory/benches/packed_eo_bitwidth.rs) reduces an inner
product over the BN254 scalar field. The first vector uses the requested
storage width. The second is an implicit vector of multilinear equality
weights generated from a point in least-significant-bit-first order.

The benchmark uses a small fixed input to initialize the Dory transcript.
It leaves the measured input vectors uncommitted and excludes their PCS
openings. An accepted proof checks the reduction alone. Use the
[Dory end-to-end benchmark](../dory/README.md) for matrix commitments and
openings.

## Check one width

Run from the repository root on Linux or WSL2 with Rustup toolchain
`nightly-2026-03-21`. The arguments select 8-bit entries and length 2^8.

```bash
RAYON_NUM_THREADS=2 cargo bench --locked -p parcomm-dory-bench \
  --bench packed_eo_bitwidth -- 8 8 --smoke
```

Widths are `4`, `8`, `16`, `32`, `64`, `128` and `full` (field elements).
The second argument ranges from 8 to 30, capped at 16 with `--smoke`.
All runs verify a serialized proof after decoding. Look for `accepted=true`.
Smoke mode also checks the explicit equality vector, the reduced endpoints
and agreement with a dense reference proof. It tests rejection of an altered
terminal commitment, claim and point.

## Run all seven widths

```bash
work=$(mktemp -d)
python3 benchmarks/run.py packed_eo smoke --output "$work/checks"
python3 benchmarks/run.py packed_eo bench --log-n 16 --threads 4 --output "$work/timing"
```

[The runner](../run.py) exercises 42 smoke cases. Each width gets three
input patterns at length 2^16 and three special points at length 2^8.
The timed sweep runs each width once and uses GNU `/usr/bin/time` to write
a separate resource log. Choose `--log-n` explicitly on smaller machines.
The default of 30 needs about 64 GiB for the main arrays alone in the
full-field case, plus memory for the runtime and operating system.

| Log field | Scope |
| --- | --- |
| `prover_seconds` | Hidden reduction including equality row weights, excluding setup, input generation, initial claim preparation and serialization |
| `verifier_seconds` | Single-thread verification after decoding |
| `proof_size_bytes` | Serialized reduction proof |
| `peak_rss_kib` | Process high-water mark through verification, sampled before extra smoke checks |

The [arithmetic kernels](../../batch/src/bucketed_ip/bitwidth/mod.rs) and
[hidden reduction](../../batch/src/hidden_packed_eo/bitwidth.rs) are enabled
by the `bench-bitwidth` feature in the [Dory benchmark manifest](../dory/Cargo.toml).
The wider benchmark inputs leave the matrix protocol's native `i8` and
`i16` storage choices unchanged.
