# Section 6 measurements

Each row covers one commitment and one multipoint opening for Llama 3.1.
Each backend ran once per case on a shared CPU server with 64 prover threads.
The two backends used matching input streams. All eight runs passed verification.

## First use

Prover time includes commitment and opening. It excludes setup, model loading
and claim generation. Totals use unrounded phase times.

| Case | Backend | Commit (s) | Open (s) | Prover (s) | Proof (KiB) | Verify (s) | Peak RSS (GiB) | Setup (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8B 8-bit | ParComm(Jolt) | 64.112 | 46.604 | 110.716 | 211.108 | 0.489 | 16.474 | 65.776 |
| 8B 8-bit | ParComm(QAFold) | 15.659 | 33.187 | 48.845 | 1,799.625 | 42.068 | 37.291 | 281.641 |
| 8B 16-bit | ParComm(Jolt) | 155.504 | 60.158 | 215.662 | 208.687 | 0.474 | 31.426 | 57.010 |
| 8B 16-bit | ParComm(QAFold) | 22.882 | 43.950 | 66.832 | 1,799.625 | 39.484 | 36.255 | 376.982 |
| 70B 8-bit | ParComm(Jolt) | 558.279 | 208.902 | 767.181 | 221.147 | 0.524 | 133.327 | 255.620 |
| 70B 8-bit | ParComm(QAFold) | 83.334 | 150.404 | 233.738 | 1,909.109 | 60.371 | 129.032 | 1,170.755 |
| 70B 16-bit | ParComm(Jolt) | 1,330.368 | 268.462 | 1,598.830 | 218.726 | 0.509 | 265.480 | 228.184 |
| 70B 16-bit | ParComm(QAFold) | 152.639 | 219.239 | 371.877 | 1,851.281 | 49.081 | 262.083 | 2,000.689 |

ParComm(Jolt) proves shape validity during opening. Its in-process verifier
starts timing after decoding. ParComm(QAFold) registers the shape during
commitment. Its proof sizes and verification times include registration and
opening. Each single-threaded verifier includes proof reading and decoding.

## ParComm(QAFold) registration and opening

For an already registered shape, use the opening columns. They show the
opening phase of the same run.

| Case | Registration proof (KiB) | Registration verify (s) | Open (s) | Opening proof (KiB) | Opening verify (s) |
|---|---:|---:|---:|---:|---:|
| 8B 8-bit | 870.156 | 11.727 | 33.187 | 929.469 | 30.340 |
| 8B 16-bit | 870.156 | 9.450 | 43.950 | 929.469 | 30.034 |
| 70B 8-bit | 928.016 | 20.206 | 150.404 | 981.094 | 40.165 |
| 70B 16-bit | 870.156 | 10.840 | 219.239 | 981.125 | 38.240 |

[CSV](summary.csv) | [Records and metric definitions](reference/README.md) | [Historical results](reference/legacy-summary.md)
