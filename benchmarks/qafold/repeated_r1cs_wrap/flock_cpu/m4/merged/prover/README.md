# v7 CPU wrapper measurements

This directory builds isolated variants of the outer prover. It leaves the measured parent v7 build, the original binaries and the verifier unchanged. Keep each BLAKE2s or BLAKE3 run with its matching native executables and proof format. The BLAKE3 label refers to the inner transcript and hash constraints. The Binius outer Merkle tree still uses its standard SHA-256 suite.

## Recommended configuration

The launcher fixes **two code switches for Llama-8B W8A8** when the public capacity matches the 8B profile, the field is F65521 with eight extension lanes, and the interleave and packing logs are 7 and 4. This applies to both the default and the previous automatic `--optimize-inner` invocation. The decision uses public configuration only. Other fields and capacities keep the original selection. Explicit `--merged-switches`, `--terminal-log` and `--optimize-merged` options take precedence.

| 8B W8A8 plan | Terminal elements | Private opening (KiB) | Queries by layer |
| --- | ---: | ---: | --- |
| One switch | 131,072 | 6,674.59 | 487, 453 |
| Two switches | 1,024 | 7,502.68 | 487, 453, 424 |

Both plans use 128 columns and a 100-bit query parameter. The second switch shortens the terminal by a factor of 128 while adding one layer of queries. The public outer proof and the private opening have different sizes.

Run `bash run_v7.sh "$base/full" [run_outer.py options]` after the BLAKE3 build below. The launcher selects the existing M4 level 4 and borrowed schedule, cut depth 12 and a 256 MiB cap budget. Pass the matching native directory, field, private inputs, output, public capacity and thread count through the usual driver options. Use `--tree-cache-mib 32` to bound retained nodes as in the previous server run. For the BLAKE2s build, use `"$base/frozen"` in place of `"$base/full"`.

[The local comparison](local.csv) uses the same opening for all four variants within each row. Times are wrapper seconds excluding setup and loading.

| BLAKE3 constraint field | Stock | Caps only | M4 and caps | M4, caps and new folds |
| --- | ---: | ---: | ---: | ---: |
| F65521 extension of degree 8 | 7.103 | 6.055 | **4.315** | 4.889 |
| KoalaBear extension of degree 4 | 8.784 | 6.973 | **5.555** | 5.686 |

The folding candidate reduced the Spartan and joint PCS interval on both inputs. Longer M4 intervals offset this difference. The launcher therefore keeps the folding candidate opt-in via `--bin "$base/full/target/release/model_zk"`. The archived BLAKE2s server build already used M4 and a 32 MiB cap budget. The stock-to-M4 changes above cannot be applied to its timings. The separate 8B server comparison below uses the frozen BLAKE2s version.

## Llama-3.1-8B W8A8 server comparison

[Verified server observations](server-8b8.csv) use the frozen BLAKE2s v7 executable from commit `cb5992b`, one run per plan, 64 CPU prover threads and one independent verifier thread. Both runs use the same signed input stream, M4 settings and 32 MiB Merkle cache. Only the switch policy changed. They ran at different times with fresh proof randomness. Prover time includes the native opening workflow and the ZK wrapper. Setup, input processing and claim generation are separate. Independent verification includes loading the public statements and proof. The benchmark covers hidden shape, points and evaluation values and excludes inference.

| Metric | One switch | Two switches |
| --- | ---: | ---: |
| Outer wrap (s) | 308.27 | 192.85 |
| Total prover (s) | 353.43 | 233.86 |
| Outer proof (KiB) | 53,327.19 | 31,976.17 |
| Independent verifier (s) | 244.46 | 187.94 |
| Peak prover RSS (GiB) | 186.45 | 137.83 |
| Prover setup (s) | 517.23 | 404.14 |
| Verifier setup (s) | 444.38 | 353.04 |

The number of extension products fell from 1,558,814 to 395,268 and modular sums from 5,560,456 to 1,485,120. The additional queries increased dot blocks from 14,776 to 24,952. Witness generation grew from 23.67 to 32.97 seconds, while ZK proving fell from 284.60 to 159.88 seconds. The M4 and joint PCS timing spans include overlapping work, so do not add them to witness generation. Only the planner and small fixtures have been checked on the BLAKE3 variant.

## What changes

* The FRI first fold combines equal-length words at their native length. When the next word is longer, it lifts the partial sum once. For a replication map L, linearity gives L(x+y) = L(x)+L(y). Original oracle indices select the weights and restore the decommitment order. For folded lengths n_i and maximum target N, the accumulation work goes from O(kN) to O(sum n_i + N) plus sorting k descriptors. Tensor folding work is unchanged.
* BaseFold binds independent index pairs in parallel. It borrows full words and keeps zero padding for sub-word data. On equal full-word supports the two round values are the high inner product and the inner product of sums. In characteristic two, low + challenge * (low + high) uses one multiplication for each overlapping entry.
* The BLAKE3 build can also use the existing M4 level 4 kernels, borrowed schedule, direct masked encoding, fused NTT and Merkle caps. A cap retains the top layers and reconstructs just the requested subtrees. Depth 12 costs 262,112 bytes per eligible tree. At 32 MiB, 128 such caps fit if no other trees consume that budget. The comparison sets a 256 MiB upper bound. This is a cap on retained nodes only.
* The folding patch does not change the number of queries, masks, randomness, Fiat–Shamir ordering, circuit, or verifier. No model inference is included.

## Build and test

Run from this directory with Bash, Rust 1.97.1 and the offline dependencies of Flock. Python needs the dependencies from the matching wrapper tree. Use fresh paths. The build saves the original binary in `prover-reference/model_zk` and the candidate in `target/release/model_zk`. It verifies both input files, applies the patch without fuzz and runs differential and protocol tests. The input manifest covers the pre-patch tree. Use `prover-source.sha256` for the patched tree.

```bash
base=$(mktemp -d)
export RAYON_NUM_THREADS=4 RUSTUP_TOOLCHAIN=1.97.1 RUSTFLAGS="-C target-cpu=native"
store=$(realpath ../../../../build/m4-merged-v7-20261213)
bash ../prepare.sh "$base/frozen" "$store/source.tar.gz"
bash build.sh "$base/frozen"
python3 -B plan_wrap.py "$base/frozen" > "$base/frozen-plans.json"
python3 -B compare.py "$base/frozen" "$store/native" \
    "$base/frozen/prover-reference/model_zk" "$base/first"
python3 -B ../check_merged.py "$base/frozen" "$store/native" "$base/check" --threads 4
```

For the BLAKE3 working tree, build matching native binaries from `qafold/f65521` and `qafold/koalabear`. The stock Flock build supplies the reference verifier. The full build applies the existing CPU and merged planner patches in a separate directory. It checks the individual patch inputs without assuming the BLAKE2s manifest describes the BLAKE3 source.

```bash
root=$(git rev-parse --show-toplevel)
export RUSTUP_TOOLCHAIN=1.97.1 RUSTFLAGS="-C target-cpu=native"
for field in f65521 koalabear; do
    cargo build --release --offline --locked --target-dir "$base/native" \
        --manifest-path "$root/qafold/$field/Cargo.toml"
done
bash ../../../prepare.sh "$base/stock"
bash build.sh "$base/stock"
bash prepare_b3.sh "$base/full"
bash build.sh "$base/full"
python3 -B ../check_plans.py "$base/full"
python3 -B plan_wrap.py "$base/full" > "$base/plans.json"
python3 -B compare.py "$base/stock" "$base/native/release" \
    "$base/stock/prover-reference/model_zk" "$base/b3"
python3 -B compare.py "$base/full" "$base/native/release" \
    "$base/stock/prover-reference/model_zk" "$base/b3-m4" --stock-tree "$base/stock"
python3 -B summarize.py "$base/first" "$base/b3" "$base/b3-m4"
```

For a prepared tree, `plan_wrap.py` checks the original byte-minimum candidates against the Rust planner, applies the launcher policy and writes the four selections without loading model weights. The bare `run_outer.py --optimize-inner` driver and the parent `../plan_models.py` still minimize private bytes. For an explicit one-switch comparison with the launcher, pass `--merged-switches 1` in place of `--optimize-inner`. Use `--tree-cache-mib 32` for the previous server memory policy.

## Isolated tests

On a four-thread local run, the mixed-length first fold (128 oracles, maximum folded log 19) took 72.95 ms before and 27.50 ms after the patch. The synthetic cap probe used 256 depth-15 trees with 232 queries each. Raising the budget from 32 to 256 MiB retained 128 and 256 caps respectively, with actual usage of 32 and 64 MiB after rounding. Rebuilt node bytes fell from 282,288,480 to 27,730,080. The opening interval fell from 273.0 to 106.2 ms. The entire transcript matched. These timings exclude full model work.

Run with no competing build. The cache probe uses a copy of the production channel in a disposable integration test to compare entire transcripts. It does not modify the channel.

```bash
src=$PWD
(
    cd "$base/frozen"
    export CARGO_TARGET_DIR="$PWD/target" RAYON_NUM_THREADS=4
    sub=benchmarks/qafold/repeated_r1cs_wrap
    opts=(--manifest-path "$sub/Cargo.toml" --features outer-grouped-products --locked --offline --release)
    cargo test "${opts[@]}" --test compare_folds -- --ignored --nocapture
    test ! -e "$sub/tests/cap_budget.rs" || exit 1
    cat "$sub/src/outer_merkle.rs" "$src/cache_probe.rs" > "$sub/tests/cap_budget.rs"
    cargo test "${opts[@]}" --test cap_budget -- cap_budget_profile --nocapture
    cargo build "${opts[@]}" --bin model_zk
)
```

## Measurement scope

[Local results](local.csv) cover a synthetic 8-slot fixture, logical log 14, dimension log 9, 128 columns and terminal log 7. Each configuration runs once on four CPU threads. The same private opening is reused only within a field and experiment. Each proof gets fresh randomness. The original single-thread verifier runs after deleting the private bundle. Both proof and projection mutations must be rejected. Setup and input loading are separate from the wrapper prover. M4 includes deferred witness work. Merkle times overlap the M4 and joint PCS intervals.

* `first` compares the frozen BLAKE2s v7 with and without the folding patch. Both have the measured M4 defaults and 32 MiB cap budget.
* `b3` uses BLAKE3 Flock. The first two variants have no retained tree nodes. The third enables caps with the folding patch.
* `b3-m4` compares stock BLAKE3, stock with caps, existing M4 optimizations with caps and finally M4 plus the folding patch with caps. Each field reverses the other field's run order. These are single observations, with no confidence intervals. Compare within each group only.
