# Brakefold-derived QAFold refresh: verified four-case results

64 prover threads, one independent verifier thread, CPU recompute, one run per case. Public-metadata complete ParComm; not ZK or model inference. Setup, input loading and claim generation are excluded from prover/verifier. Historical comparison is the previous 64-thread DRAM implementation; concurrent loads differ.

| Case | Commit (s) | Open (s) | Prover (s) | Proof (KiB) | Verify (s) | RSS (GiB) | Prover change |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8b8-recompute | 11.99 | 20.03 | 32.02 | 8354.89 | 0.139 | 24.29 | -6.53% |
| 8b16-recompute | 13.20 | 36.24 | 49.43 | 8582.67 | 0.103 | 32.81 | -28.25% |
| 70b8-recompute | 90.26 | 228.36 | 318.61 | 10037.25 | 0.171 | 142.30 | +4.44% |
| 70b16-recompute | 153.49 | 366.82 | 520.32 | 11300.94 | 0.169 | 288.61 | -0.30% |

| Case | Prover setup (s) | Verifier setup (s) |
|---|---:|---:|
| 8b8-recompute | 8.15 | 10.08 |
| 8b16-recompute | 15.52 | 19.47 |
| 70b8-recompute | 131.07 | 164.87 |
| 70b16-recompute | 253.90 | 323.36 |

All four input hashes matched. All independent verifiers succeeded. Commitments and proofs are byte-identical to the previous DRAM records. One global root and one native opening per model.

The first runner failed before any model measurement because the old model path was removed. The model directory was located at /data/mscong1/model-data. logs/resume_models.py resumed only the unstarted cases, reusing validated binaries; initial failure evidence is retained under logs/pre-model-failure. No model case was repeated.

The frozen archive and source manifest describe the original runner; the explicit runtime recovery script records the path correction and reuse of successful preparation. The original source was not modified on the server.

The new schedule is not a uniform speedup: the server encoding-only comparison was 0.5332 -> 0.6429 s for F65521 and 0.1862 -> 0.1665 s for KoalaBear. These microbenchmarks and historical model comparisons are single measurements, not isolated causal estimates.

Old model logs: previous_results/. Raw results, proofs, commands, resource/load logs and source/binary/input/artifact hashes: evidence/. Completion stdout and PID are retained in results-once-completion.json.

Git publication retains source, compact measurement/validation logs and provenance. Generated binaries, model data, dependency mirrors, source/result archives and proof bundles remain local and are not committed. The original archived artifacts are identified by the recorded hashes.
