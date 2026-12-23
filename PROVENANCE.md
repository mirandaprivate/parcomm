# Source and measurement provenance

## Section 6 measurements

The [measurement records](results/reference/section6/measurements.json)
cover four Llama 3.1 workloads. Each row is one run with 64 CPU prover
threads. The two backends were measured on different dates.

| Backend | Run date | Evidence |
|---|---|---|
| ParComm with Jolt/Dory | 2026-12-19 | [Dory stages](results/reference/section6/dory-breakdown.json) including the shape argument in the opening |
| ParComm with QAFold | 2026-12-22 | [QAFold v6 stages](results/reference/section6/qafold-breakdown.json) including registration, opening and the preprocessed wiring proofs |

The [measurement guide](results/reference/README.md) defines each timer
and the scope of the public evidence. The [checksums](results/reference/section6/SHA256SUMS)
cover the records used to generate the tables. Weights, raw machine logs,
application records and large proof bundles stay outside the release.
The [evaluation guide](ARTIFACT.md) explains how to generate new proofs
with synthetic inputs or separately obtained checkpoints.

## Dependency sources

- The [Jolt crates](third_party/jolt/crates/) come from the server snapshot
  with archive SHA-256
  `b26d6172875b7ac6323161817d626e485164eb03eacf219ea745a3a0fdf20c80`.
  The snapshot lacked Git metadata, so the upstream commit is unknown.
  [The batch manifest](batch/Cargo.toml) uses local paths. The
  [root lockfile](Cargo.lock) resolves `jolt-dory` 0.1.0 and `dory-pcs` 0.4.1.
- The bundled arkworks and spongefish checkouts originate from revisions
  `76bb3a4518928f1ff7f15875f940d614bb9845e6` and
  `d2d190b1329d35ac9577438d05aed4f17a57b9f9`, respectively. The workspace
  uses the customized [ark-ec](vendor/ark-ec/).
- The two [QAFold libraries](qafold/README.md) share the Section 6 relation.
  The [outer workspace](benchmarks/qafold_zk/README.md) builds the
  [prepared Binius64 crates](third_party/binius64/README.md) directly.
  Its v6 registration and opening frames are `PCS6WR06` and `PCS6WJ06`.

### blake2s_simd

The two field directories contain identical local copies of
[`blake2s_simd` 0.5.4](https://github.com/oconnor663/blake2_simd/tree/1506f4ed9d497784a938346d37aa2fc965d1b779).
The published crate records this revision in `.cargo_vcs_info.json`. Its
SHA-256 is `35b57973afefe9deca73335c5e1a03d50672f8af5e87233ae152bcf4f337d972`.
Both copies retain the packaged Cargo manifest. Local changes include
[buffered updates](qafold/f65521/vendor/blake2s_simd/PATCH.md) and
[row hashing](qafold/f65521/vendor/blake2s_simd/src/rows.rs).
See [licenses](LICENSES.md) for attribution.

## Benchmark source paths

The [component source records](benchmarks/source-origin.json) identify
the original inputs before the benchmark code was reorganized. Their hashes
describe those inputs. The following entries now have different paths.

| Original path under `benchmarks/` | Current location or replacement |
|---|---|
| `modelconvert.py` | [Checkpoint converter](preprocessing/modelconvert.py) |
| `packed_eo/packed_eo_*.inc.rs` | [Five arithmetic kernels](batch/src/bucketed_ip/bitwidth/) |
| `packed_eo/packed_eo_bitwidth_v6.rs` | [Benchmark](benchmarks/dory/benches/packed_eo_bitwidth.rs) and [hidden reduction](batch/src/hidden_packed_eo/bitwidth.rs) |
| `packed_eo/prepare.py` | The [Cargo benchmark](benchmarks/packed_eo/README.md#check-one-width) builds directly from the checked-in sources and needs no preparation script. |
