# Integer multiplication in the single packed binary wrapper

This optional prover patch follows the [shared shift keys](../shift/README.md)
stage of v10. The outer proof still runs one masked Iron Spartan reduction
and one joint masked additive FRI opening over GHASH128. The inner QAFold
opening uses BLAKE3 and two code switches. The verifier, public inputs,
Fiat–Shamir order, masking rules and proof encoding stay unchanged.

## Changes

* Construct fixed-base leaves directly in packed storage. The variable-base
  product check borrows its largest layer, which remains available for the
  64 evaluations at the final point. Release it immediately afterwards.
* Workers fold borrowed columns into the unused capacity of their half-size
  destination buffers. They initialize every slot before exposing it to
  the round evaluator. Small rounds still use the original fallback.
* Gather all twelve 16-bit limb columns in tiles of up to 4,096 rows and
  evaluate them with packed inner products. A missing row represents the
  identity. Since the equality weights sum to one, summing weighted
  deviations from one and then adding one gives the correct padded result.
* After lookup reduction, drop the index columns. For each fresh challenge,
  precompute the weighted binary embedding in 24 byte tables (96 KiB).
  Read the three original words per row and add the table entries. This
  uses linearity over the binary base field and keeps the limb order.

## Local results

The [matched experiment](measurements/summary.csv) ran once per configuration
on an i7-8700K under WSL, with four prover threads, one independent verifier
thread and a 256 MiB Merkle cache. Each field used one shared private opening
for both builds. The synthetic workload has eight public slots, a logical
capacity of 2^14 and at most 14,400 active entries. The second field ran in
reverse build order. The timings do not predict full-model server speedups.

| Inner field | Build | IntMul s | Wrap s | Prover setup s | Verify s | Verifier setup s | Wrap peak GiB | Proof KiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F65521 | Prefix | 0.859 | 4.662 | 3.768 | 2.186 | 2.804 | 2.056 | 719.22 |
| F65521 | IntMul | 0.546 | 4.317 | 3.609 | 2.302 | 2.693 | 1.819 | 719.22 |
| KoalaBear | Prefix | 1.347 | 4.956 | 3.744 | 2.464 | 4.270 | 2.896 | 720.31 |
| KoalaBear | IntMul | 0.989 | 4.618 | 3.876 | 2.382 | 3.587 | 2.397 | 720.31 |

IntMul is part of online Wrap, which includes witness generation and proving.
Setup on each side and the native QAFold run are separate. Verification
includes reading the proof. Peak RSS includes the wrapper process's setup.
The independent verifier time went up 5.3% for F65521 and down 3.3% for
KoalaBear. The verifier algorithm is unchanged.

The [isolated kernel](measurements/kernel.csv) uses 1,000,003 deterministic
word products, a global allocator and a plain transcript for exact byte
comparisons. The intermediate build still zeroed the destination before
folding. The final build reduced the kernel from 2.759 to 2.561 seconds
and peak RSS from 3.354 to 2.354 GiB. Its first reduction alone still took
0.782 seconds, up from 0.554 seconds for the original in-place reduction.
The kernel and masked wrapper exercise different workloads and channels.

## Reproduction

Use the offline dependencies of the shift benchmark, Rust 1.97.1, Python
with blake3, GNU time, and both native QAFold binaries. Supply a new directory.

```bash
bash run.sh /path/to/native/release /tmp/intmul-comparison
```

The script compares the prefix and final builds. To apply only the prover
patch to a disposable tree after the shift preparation stage, run
`python3 -B prepare.py /path/to/tree`. The optional timing probes and the
plain differential test channel are separate from the production prover.

All 18 small transcripts and the million-row transcript matched byte for byte
and verified. A separate test compares mixed borrowed, owned and split-half
columns against an explicit fold at every round for packed widths 1, 2 and 4.
The wrapper library passed 64 tests with one ignored benchmark. All four
masked proofs passed independent and opposite-build verification. Opposite
builds rejected corrupted proof bytes and altered evaluation digests.
These checks cover specific regressions and do not establish zero knowledge.

## Server comparison with the v10 prefix build

The [paired timings](measurements/server-v10-intmul-vs-prefix.csv) use the
previous verified v10 prefix run and one [new run](measurements/server-v10-intmul.csv)
per model on the same server. Each used 64 CPU prover threads, one independent
verifier thread, two code switches, a 256 MiB Merkle cache and a 340 GiB
memory limit without swap. Only the four prover source files in the patch
changed. The extra local timing probes were omitted on the server.

| Llama | Wrap before (s) | Wrap after (s) | Prover before (s) | Prover after (s) |
|---|---:|---:|---:|---:|
| 8B 8-bit | 42.59 | 31.42 | 84.22 | 83.19 |
| 8B 16-bit | 39.97 | 30.66 | 116.46 | 118.83 |
| 70B 8-bit | 79.04 | 61.04 | 456.08 | 347.76 |
| 70B 16-bit | 56.90 | 41.61 | 636.90 | 624.89 |

Online prover time includes the native proof and Wrap. It excludes setup,
input preparation, claim generation and verification. The 8B 16-bit native
phase took 11.68 s longer, offsetting the 9.31 s Wrap saving. For 70B 8-bit,
the same native executable took 90.32 s less, accounting for most of the
108.32 s total saving. Single measurements cannot isolate the source of
these native timing changes.

Input digests, capacities, public query plans, operation counts, template
counts and proof sizes matched. The number of shifted operand references
differed by −3 for 8B 16-bit and +3 for 70B 16-bit. The paired table keeps
both counters. To review those differences explicitly, use
`report_models.py BEFORE AFTER --report-shift-drift` on the archived
directories, followed by `compare_models.py BEFORE AFTER --report-shift-drift`.
Without that option, both scripts require equal reference counts.

## Historical server timings

[Native 70B breakdown](measurements/native70.csv) records the existing v7
and v10 server runs. The two versions used matching inner executables,
inputs and parameters. The native opening within the PCS rose by 86.97 s
for 8-bit and 56.66 s for 16-bit. The corresponding Packed EO increases were
0.63 s and 3.52 s. These are nested times. The wrapper starts after the native
process exits. Single runs under different load cannot establish the cause.
The local IntMul experiment leaves these historical timings unchanged.
