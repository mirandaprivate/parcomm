# Historical Jolt/Dory multipoint report

[report.py](report.py) checks four historical Jolt/Dory multipoint runs and
joins them with a ParComm v10 timing CSV. It reads external records. The
release omits the original server logs and executable. Running the script
does not replay any proofs.

For a runnable ParComm experiment use the [Dory benchmarks](../dory/README.md).
The vendored [Jolt safetensors example](../../third_party/jolt/crates/jolt-dory/examples/batch_llama_safetensors.rs)
uses one shared evaluation point. Its output is incompatible with the
distinct-point logs expected here.

## Inputs

From the repository root, set `JOLT_RUN` to the directory containing
`records/` and `PARCOMM_CSV` to the v10 CSV. Use Python 3.10+.

```bash
python3 benchmarks/jolt_baseline/report.py "$JOLT_RUN" "$PARCOMM_CSV"
```

For each case, supply `records/<case>.log`, `records/<case>.time` from
GNU `time -v`, and `records/original/<case>.log`. The current log must
contain the model header, phase timings, byte counts and final multipoint
summary for a 64-thread run. The original summary supplies the reference
time used to compute the change. The script writes `comparison.csv` beside
`records/` and refuses to replace an existing file.

| Case | Mode | Matrices | Max variables | ParComm field |
| --- | --- | ---: | ---: | --- |
| `8b8` | `u8b` | 224 | 26 | `f65521-ext8` |
| `8b16` | `u16b` | 226 | 29 | `koalabear-ext4` |
| `70b8` | `u8b` | 560 | 28 | `f65521-ext8` |
| `70b16` | `u16b` | 562 | 30 | `koalabear-ext4` |

The CSV needs one row per case. Required columns are `case`, `verified`
(`True`), `field`, `switches` (`2`), `native_s`, `wrap_s`, `total_prover_s`,
`proof_KiB`, `verifier_s`, `peak_RSS_GiB`, `prover_setup_s` and
`verifier_setup_s`.

## Reading the comparison

Jolt's online total adds commitment and multipoint reduction/opening.
The v10 total adds native and wrapper proving. Both exclude setup, input
loading and claim generation. Jolt verifies in process and counts proof
bytes separately from commitments. The v10 timing records use an
independent verifier and report the outer proof size.

The historical Jolt workload uses public evaluations of selected matrices.
ParComm v10 uses hidden claims and includes one-dimensional weights. Read
the ratio as a comparison of those recorded workloads. It cannot isolate
the effect of changing a single algorithm or predict timings for the
[current Section 6 wrapper](../qafold_zk/README.md).
