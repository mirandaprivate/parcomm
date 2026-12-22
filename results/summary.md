# Section 6 measurements with the QAFold v6 wrapper

Each row covers one commitment and one multipoint opening for Llama 3.1.
Each backend ran once per case on a shared CPU server with 64 prover threads.
ParComm(Jolt) uses the Dory measurements from 2026-12-19.
ParComm(QAFold) uses the v6 runs from 2026-12-22.
All eight runs passed verification. The runs took place under different loads.

## First use

Prover time includes commitment and opening. It excludes setup, model loading
and claim generation. Totals use unrounded phase times.

| Case | Backend | Commit (s) | Open (s) | Prover (s) | Proof (KiB) | Verify (s) | Peak RSS (GiB) | Setup (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8B 8-bit | ParComm(Jolt) | 49.486 | 44.023 | 93.509 | 211.108 | 0.462112 | 16.448 | 53.061 |
| 8B 8-bit | ParComm(QAFold) | 17.937 | 35.757 | 53.694 | 8,667.439 | 0.058903 | 40.638 | 299.768 |
| 8B 16-bit | ParComm(Jolt) | 120.414 | 55.790 | 176.204 | 208.687 | 0.457881 | 31.553 | 54.344 |
| 8B 16-bit | ParComm(QAFold) | 23.731 | 45.477 | 69.207 | 8,489.814 | 0.051171 | 39.608 | 381.951 |
| 70B 8-bit | ParComm(Jolt) | 425.637 | 181.230 | 606.867 | 221.147 | 0.484493 | 133.311 | 211.329 |
| 70B 8-bit | ParComm(QAFold) | 88.151 | 150.355 | 238.506 | 9,376.432 | 0.058788 | 129.034 | 1,128.168 |
| 70B 16-bit | ParComm(Jolt) | 768.446 | 255.153 | 1,023.599 | 218.726 | 0.542868 | 265.367 | 211.945 |
| 70B 16-bit | ParComm(QAFold) | 154.912 | 218.738 | 373.650 | 9,151.166 | 0.196543 | 262.090 | 1,902.608 |

ParComm(Jolt) proves shape validity during opening. Its in-process verifier
starts timing after decoding. ParComm(QAFold) registers the shape during
commitment. Its proof sizes and verification times include registration and
opening. Each single-threaded verifier includes proof reading and decoding.

## ParComm(QAFold) registration and opening

For an already registered shape, use the opening columns. They show the
opening phase of the same run.

| Case | Registration proof (KiB) | Registration verify (s) | Open (s) | Opening proof (KiB) | Opening verify (s) |
|---|---:|---:|---:|---:|---:|
| 8B 8-bit | 3,699.009 | 0.029882 | 35.757 | 4,968.431 | 0.029021 |
| 8B 16-bit | 3,567.228 | 0.021849 | 45.477 | 4,922.587 | 0.029321 |
| 70B 8-bit | 3,808.524 | 0.025222 | 150.355 | 5,567.907 | 0.033566 |
| 70B 16-bit | 3,660.415 | 0.024422 | 218.738 | 5,490.751 | 0.172121 |

The v6 wrapper proves the preprocessed shift and Spartan matrix evaluations.
The CSV reports their combined size in `wiring_proof_KiB`.
These bytes are already included in the proof totals.

[CSV](summary.csv) | [Records and definitions](reference/README.md) | [Dory breakdown](reference/section6/dory-breakdown.json) | [QAFold breakdown](reference/section6/qafold-breakdown.json)
