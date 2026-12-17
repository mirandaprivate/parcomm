# Joint Shift, Spartan and BaseFold optimizations

This is a prover-only overlay on the [v16 streaming Merkle implementation](../stream_cap/README.md).
It keeps the v16 frame, BLAKE3 transcript, masking distribution, two-switch
policy used in the comparison, and independent verifier. The baseline stays
available as a separate build.

## Server measurements

The [four Llama 3.1 runs](server-20261217/comparison.md) use 64 proving
threads and an independent single-threaded verifier. Each configuration
ran once. The report separates setup from proving and verification,
and distinguishes the previous v16 comparison on 8B from the v10
comparison on all four inputs.

## Local measurements

The [paired data](measurements.csv) are from local WSL runs with synthetic
capacity 2^17, four proving threads and one verification thread. Both builds
used cut log 14, a 256 MiB tree cache and streamed masks. Each field used
one private QAFold input shared by the two provers. The first run used the
baseline first and the second reversed the order. After the private bundle
was discarded, the opposite binary verified each public proof.

| Field and build | Shift s | Spartan + joint PCS s | Wrap s | Proof KiB | Verify s | Peak GiB | Prover setup s | Verifier setup s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F65521 ext8, v16 | 1.002 | 0.814 | 4.507 | 763.59 | 2.793 | 2.690 | 4.532 | 3.781 |
| F65521 ext8, joint | 0.817 | 0.765 | 4.221 | 763.59 | 2.768 | 2.680 | 4.861 | 3.723 |
| KoalaBear ext4, v16 | 1.022 | 0.845 | 5.013 | 764.69 | 3.051 | 3.100 | 5.134 | 4.168 |
| KoalaBear ext4, joint | 0.954 | 0.745 | 4.898 | 764.69 | 3.112 | 3.103 | 5.001 | 4.174 |

The two targeted stages together took 12.85% and 9.00% less time.
The full wrapper, including witness generation and proving, took 6.35%
and 2.31% less time. Setup, native QAFold and self-verification are
excluded. Peak RSS covers the wrapper process. Each configuration ran
once. The verifier column records a cross-check by the opposite build.
These runs do not establish a change in verifier cost or predict 8B timings.

## What changed

* **Shift** fills the final packed weights directly, reuses the offsets
  within a template instance and handles crossings lane by lane. The first
  selector round skips complete packs in the known zero extension. The
  bound uses the circuit's word count and never scans private values for
  a stopping point.
* **Spartan** builds both committed wiring transposes using counts, prefix
  sums and a reverse fill that preserves key order. It packs witness words
  once, evaluates public wiring in parallel blocks, and releases the
  witness and precommit buffer before the combined opening.
* **BaseFold** computes both ordinary and masked inner products as the
  transparent is reversed. Partial words retain length-aware reductions.
  During each index round the incoming claim gives the sum of the two
  diagonal products. Computing the cheaper side determines the other
  by subtraction. The quadratic coefficient is the incoming claim plus
  the cross terms in characteristic two. Packed inputs are borrowed,
  with a zero-padded word for a partial pack. The cross terms use wide
  products and one reduction. Large periods are split into independent
  tasks. On overlapping entries a fold needs one multiply because its
  two coefficients sum to one.

## Reproduce

Use the [v16 prerequisites](../fast_commit/README.md) and a new Linux output
directory. From the repository root run

```bash
m=benchmarks/qafold/repeated_r1cs_wrap/mikros128
bash "$m/joint/run.sh" /tmp/pc-v16-joint "$NATIVE_BIN_DIR"
/tmp/pc-v16-joint/run_outer --help
```

The optional native directory supplies the merged BLAKE3 binaries for smoke
and paired tests. Omit it to build the new prover and run the offline
differential and library tests alone. For a model opening select
`--merged-switches 2` and pass the model-specific inputs and native
directory to the launcher. It uses 256 MiB for outer Merkle caching by
default. To apply the overlay manually, call `prepare.py` once on a fresh
tree already processed by `stream_cap/prepare.py`.

The direct PCS test compares round coefficients, final claims and both
folded vectors against the pinned unmodified implementation for lifted,
partial, equal-sized and absent oracles. The independent Shift and
Spartan fixtures use the wrapper's locked release dependencies. The
checks test implementation equivalence and do not prove protocol security.
