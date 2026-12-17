# Native ParComm comparison with a padded input

These local timings measure commit plus opening, including proof serialization.
Setup, input generation, claim generation and the outer ZK proof are excluded.
The in-process verifier decodes the proof and uses a one-thread pool. Peak
RSS covers the whole example process. Each configuration ran once under WSL
on an Intel Core i7-8700K with six prover threads and AVX2.

| Input | Implementation | Commit (s) | Open (s) | Prover (s) | Verify (s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|
| i8 | Original, recompute | 2.3442 | 7.5199 | 9.8641 | 0.1110 | 656.59 |
| i8 | Optimized, recompute | 1.2240 | 4.5137 | 5.7377 | 0.1332 | 581.19 |
| i8 | Optimized, 4 MiB tree budget | 1.1661 | 4.2784 | 5.4444 | 0.0971 | 581.16 |
| i16 | Original, recompute | 4.1702 | 9.6344 | 13.8046 | 0.0633 | 1,323.48 |
| i16 | Optimized, recompute | 2.5922 | 5.7840 | 8.3763 | 0.0704 | 1,174.77 |
| i16 | Optimized, 4 MiB tree budget | 2.5650 | 4.6349 | 7.1999 | 0.0792 | 1,174.68 |

The synthetic input uses 276,824,064 signed entries in 66 of 128 columns at
capacity 2^29. All cases use two merged code switches, packed log 6 and a
fixed synthetic transcript context. Each verified one root and one native
opening. Within each field the three serialized statement and proof hashes
match. The i8 proof has 4,695,609 bytes and the i16 proof has 5,197,481 bytes.
The 4 MiB budget retained 4,194,272 bytes of digests. It gives subtrees of
16 or 32 rows, respectively, matching the subtree sizes for the 70B layout
with a 1 GiB budget. Full-model timings require separate measurements.

The original measurement used the local pre-optimization library with the
same synthetic prefix generator. The working tree already contained changes
relative to Git HEAD. [Verified records](verified.json) include run order,
setup times, measurement objects, resource summaries and SHA-256 digests.
The source digest hashes the concatenation of sha256sum lines ordered by
relative path components for the Rust files in `src` and `vendor/qafold/src`,
both manifests, the frontend lockfile and the regression example.

## Reproduce the two optimized configurations

Run from the repository root with the pinned Rust toolchain and dependencies
available locally. The positional 15 is the legacy chunk log, ignored by
the interleaved layout.

```sh
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_DEBUG=0
export RUSTFLAGS=-Ctarget-cpu=native RAYON_NUM_THREADS=6
for field in f65521 koalabear
do
    target="qafold/$field/target"
    cargo +nightly-2026-03-21 build --offline --locked --release \
        --manifest-path "qafold/$field/Cargo.toml" --target-dir "$target" \
        --example interleaved_regression
    exe="$target/release/examples/interleaved_regression"
    "$exe" 29 7 6 recompute 15 66 prefix
    "$exe" 29 7 6 cached 15 66 prefix 4
done
```

Separate small synthetic checks used the optimized frontends with the existing
v10 wrapper executable, private points and two merged switches. Both wrapped
proofs passed independent verification. These checks used logical log 14
and tested compatibility only. The timings above do not measure wrapping.
