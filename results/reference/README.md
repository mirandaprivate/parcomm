# Reference measurements

| Experiment | Tables | Inputs to the summary script |
|---|---|---|
| Section 6, 2026-12-18 | [Summary](../summary.md) and [CSV](../summary.csv) | [Paired measurements](section6/measurements.json) and [checksum](section6/SHA256SUMS) |
| Historical Jolt and public-metadata QAFold | [Summary](legacy-summary.md) and [CSV](legacy-summary.csv) | Four Jolt `result_llama*bit.log` files and [QAFold records](qafold-measurements.json) |

Run either command from the repository root with Python 3.8 or later.
Only the standard library is needed.

```bash
python3 scripts/summarize.py --check   # Check both sets of tables without writing
python3 scripts/summarize.py           # Regenerate both sets of tables
```

## Section 6

Each backend ran once per case with 64 CPU prover threads. The server had
other workloads, particularly during the 70B 16-bit Jolt commitment.
The benchmark supplies the expected model and query commitments. It measures
parameter commitment and multipoint opening. Model inference and external
authentication are outside its scope.

Both backends used the same Llama 3.1 parameter bytes for each case.
The 8-bit cases used W8A8 and the 16-bit cases preserved BF16 bit patterns.
The dimension width was 18 bits.

| Model | Matrix slots | Logical capacity | Jolt bucket limit |
|---|---:|---:|---:|
| 8B | 512 | 2^34 | 8,192 |
| 70B | 1,024 | 2^37 | 16,384 |

### Timing and size definitions

The first-use prover total adds one commitment phase and one opening phase.
Proving excludes reusable setup, input conversion and loading, claim generation,
application-side commitment checks and verifier self-checks. Verification
excludes setup. For a previously registered model, use the opening columns.
Each opening time comes from the same first-use run.

| Metric | ParComm(Jolt) | ParComm(QAFold) |
|---|---|---|
| Commit | Shape and parameter commitments | Commitment, local certificate issuance, native shape registration and registration wrapper |
| Open | Multipoint opening with shape validity, excluding the separate serialization step | Native opening with serialization and opening wrapper |
| Proof | Opening proof, excluding the cached commitment statement and transport framing | Registration and opening proofs, excluding public statements and inner proofs |
| Verify | In-process verification after decoding | Two independent single-threaded checks including reads and decoding |
| Setup | Shared setup | Native setup plus registration and opening setup for prover and verifier |
| Peak RSS | Peak resident memory of the benchmark process | Maximum across the native prover and both wrapper processes |

Each QAFold wrapper time includes witness generation and outer proving.
In the CSV, `prover_s`, `proof_KiB` and `verifier_s` cover first use.
The `opening_` columns isolate one opening. Blank Jolt fields denote
separate registration or per-party setup costs that do not apply.
One KiB is 1,024 bytes and one GiB is 1,048,576 KiB.

### Evidence

The paired records retain component times, proof byte counts, peak memory
and acceptance flags. Each `input_match` records a successful comparison of
the two input stream digests. The `source_sha256` entries identify the original
timing and comparison CSVs. The release omits raw server archives, model
inputs, per-input digests and proofs.

The script checks the public record checksum, case order, input matches
and verification flags before rebuilding the tables. It reproduces the
arithmetic from the measurements. Cryptographic verification took place
during the original runs.

## Historical results

The earlier Jolt runs used the hidden relation. The script adds the commit
and opening times from their rounded final tables. The historical QAFold
measurements use the chunked layout with recomputation, public shape, point
and value, and no outer proof. Each QAFold opening includes serialization.
The script uses the independent verifier time including reads and decoding.
The later interleaved public-metadata runs do not enter either table.
