# Section 6 reference measurements

The [summary](../summary.md) and [CSV](../summary.csv) cover one commitment
and one multipoint opening per case. ParComm(Jolt) uses the Jolt Dory backend
measured on 2026-12-19. ParComm(QAFold) uses the Binius64 v6 wrapper with
preprocessed wiring measured on 2026-12-22. Each case ran once with 64 CPU
prover threads on a shared server. The timings reflect different loads.

## Check or regenerate the tables

Run from the repository root with Python 3.8 or later and the standard library.

```bash
python3 scripts/summarize.py --check   # Verify the records and tables without writing
python3 scripts/summarize.py           # Regenerate the Markdown and CSV summaries
```

The script checks the [checksums](section6/SHA256SUMS), case order, backend
identifiers, verification flags and phase totals across three public records.

| Record | Contents |
|---|---|
| [Measurements](section6/measurements.json) | Times, sizes, peak memory, acceptance flags and digests of the QAFold public proofs |
| [Dory breakdown](section6/dory-breakdown.json) | Public capacity, packing factor, persistent commitment bytes, component timings, opening proof bytes and cumulative peak RSS |
| [QAFold breakdown](section6/qafold-breakdown.json) | Model counts, encoding parameters, setup, wrapper timings, proof framing, wiring proofs and process memory |

The `source_sha256` fields identify the original measurement files. The
release omits server archives, input data and proof files. The script checks
the published arithmetic. The original benchmark runs performed proof
verification. The [evaluation guide](../../ARTIFACT.md) describes how to
generate and verify fresh proofs.

## Workload

Both backends used Llama 3.1 W8A8 signed weights for 8-bit runs and preserved
BF16 bit patterns for 16-bit runs. The dimension width was 18 bits. The v6
runs checked checkpoint shard hashes and the conversion configuration.
The benchmark piped the converted input to the prover and did not record
a stream digest for a bytewise comparison across backends. The benchmark
supplies the expected commitments. Model inference and external
authentication are outside its scope.

| Model | Matrix slots | Logical capacity | Dory bucket limit |
|---|---:|---:|---:|
| 8B | 512 | 2^34 | 8,192 |
| 70B | 1,024 | 2^37 | 16,384 |

The QAFold breakdown gives aggregate counts for these benchmark inputs.
`tensor_count` and `bucket_count` count the input matrices and their buckets.
`physical_entries` sums the unpadded entries across buckets. `stream_entries`
includes padding within buckets. For the paper's layout comparison,
`naive_entries` rounds each matrix dimension up to the next power of two
before summing the areas. The BVA padding percentage is
`100 * (stream_entries / physical_entries - 1)`. The public logical capacity is
`2 ** logical_log`. The counts come from the input description and are
separate from the public proof statements.

## Timing and size definitions

First-use prover time sums commitment and opening. It excludes reusable
setup, input conversion and loading, claim generation, application checks
and verifier self-checks. Verification excludes setup. One KiB is 1,024
bytes and one GiB is 1,048,576 KiB.

| Metric | ParComm(Jolt) | ParComm(QAFold) |
|---|---|---|
| Commit | Shape and parameter commitments | Native commitment, local certificate issuance, native shape registration and registration wrapper |
| Open | Multipoint opening with shape validity, excluding the separate serialization step | Native opening with serialization and opening wrapper |
| Proof | Opening proof, excluding the cached commitment statement and transport framing | Registration and opening proofs including headers, excluding public statements and inner proofs |
| Verify | In-process verification after decoding | Sum of two independent single-threaded checks including proof reads and decoding |
| Setup | Shared setup | Native setup plus registration and opening setup for both prover and verifier |
| Peak RSS | High-water mark of the benchmark process | Maximum across the native prover and the two wrapper prover processes |

In the CSV, `prover_s`, `proof_KiB` and `verifier_s` cover first use. The
`opening_` columns give the opening costs from that same run. A blank field
marks a metric that does not apply.

### Dory

The breakdown uses seconds for proving and milliseconds for verification.
Each group sums to the corresponding total. The `other` fields are residuals
after subtracting the listed components. The point conversion and TBV
evaluation times together cover joint lookup, TBV compilation and evaluation.
The verifier reports these together. The proof breakdown separates the joint
lookup bytes from the TBV bytes. The persistent commitment is reported
separately as `commitment_bytes`.

The `cumulative_peak_rss_kib` samples track the process high-water mark
through successive phases. They cannot be summed or interpreted as memory
allocated by individual components. The summary uses the final high-water mark.

### QAFold v6

Each wrapper time sums witness generation and ZK proving. Wiring proof
generation is part of ZK proving. Independent verification includes
reading and decoding, the public multilinear evaluation, and the shift
and matrix checks. The extra application check of
the registered opening passed and is excluded from the times.

The v6 verifier checks proofs of preprocessed shift and Spartan matrix
evaluations. The `wiring_proof_KiB` column totals both wiring proofs and
their trailers across registration and opening. These bytes are included
in `proof_KiB`. After registration, the opening columns give the cost for
one additional request.
