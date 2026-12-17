# Shared shift keys for the single binary wrapper

This opt-in implementation extends the [implicit templates](../implicit/README.md).
It keeps the v10 public interface, a single masked Iron Spartan reduction and
one joint masked additive FRI opening over GHASH128. It does not use Goldilocks.
The production path is unchanged.

## Prover changes

The public and hidden control segments retain all port references. Each
family of repeated operations stores one shift key table for its private
words. Instance offsets recover the original word positions and the row
positions for each type of constraint. If the layout cannot be partitioned
safely, the builder falls back to the original dense keys.

The first pass combines the witness words with the row weights. The second
pass needs the weights even for zero words. The prefix policy caches these
coefficients only for the two control segments and only when each allocation
fits in 32 MiB. All other coefficients are recomputed in the second pass.
The cache lasts for one proof. This budget is separate from the Merkle cache.
Witness buffers, operand columns and FRI still depend on the workload size.

## Local measurements

Each of the three experiments used one private QAFold opening per field shared
by both variants. Each experiment generated fresh openings. Compare within
pairs for matched inputs. Each configuration ran once per experiment
in WSL on an Intel i7-8700K with four prover threads and one verifier thread.
The synthetic matrices have dimensions 127 × 49 and 3 × 5. The inner proof
uses BLAKE3 and two code switches. The outer PCS uses 232 queries, inverse
rate 2 and a 256 MiB tree cache.

| Pair | Inner field | Key policy | Key MiB | Peak GiB | Setup s | Shift s | Wrap s | Verify s | Proof KiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [Matched](measurements/matched.csv) | F65521 | Implicit | 1034.05 | 3.027 | 5.011 | 0.583 | 4.074 | 2.038 | 719.22 |
| Matched | F65521 | Shared, prefix | 193.20 | 2.057 | 3.318 | 0.655 | 4.202 | 2.032 | 719.22 |
| Matched | KoalaBear | Implicit | 1112.85 | 3.976 | 5.736 | 0.686 | 4.900 | 2.149 | 720.31 |
| Matched | KoalaBear | Shared, prefix | 198.99 | 2.897 | 3.618 | 0.663 | 4.727 | 2.144 | 720.31 |
| [Initial](measurements/initial.csv) | F65521 | Implicit | 1034.05 | 3.018 | 5.405 | 0.613 | 4.178 | 2.131 | 719.22 |
| Initial | F65521 | Shared, cache all | 193.20 | 2.057 | 3.307 | 0.885 | 4.535 | 2.056 | 719.22 |
| Initial | KoalaBear | Implicit | 1112.85 | 4.030 | 6.042 | 0.678 | 5.026 | 2.187 | 720.31 |
| Initial | KoalaBear | Shared, cache all | 198.99 | 2.897 | 3.628 | 0.957 | 5.231 | 2.165 | 720.31 |
| [Policies](measurements/policies.csv) | F65521 | Shared, stream | 193.20 | 2.056 | 3.209 | 0.696 | 4.419 | 2.145 | 719.22 |
| Policies | F65521 | Shared, prefix | 193.20 | 2.056 | 3.251 | 0.628 | 4.268 | 2.102 | 719.22 |
| Policies | KoalaBear | Shared, stream | 198.99 | 2.894 | 3.851 | 0.692 | 5.001 | 2.176 | 720.31 |
| Policies | KoalaBear | Shared, prefix | 198.99 | 2.894 | 3.861 | 0.673 | 5.016 | 2.173 | 720.31 |

Key MiB counts shift key, range and index storage, excluding allocator slack
and dense shift tables. Peak GiB is prover process RSS including setup. Setup
is circuit and proving parameter preparation. Online Wrap includes witness
generation and proving, including Shift. It excludes setup and the native
QAFold run. Independent verification includes reading the proof and excludes
verifier setup, which is recorded separately in each CSV.

The matched comparison reduced peak RSS by 32.1% and 27.1% for F65521 and
KoalaBear respectively. Online time rose by 3.1% on F65521 and fell by
3.5% on KoalaBear. The initial experiment reduced key storage but caching every coefficient
increased online time. The bounded prefix cache reduced Shift time against
streaming in both fields. These runs do not establish an online speedup over
the original implicit implementation or predict full Llama performance.

## Reproduction and checks

Use the same offline prerequisites as the implicit comparison, Rust 1.97.1,
Python with blake3, and a directory containing both native QAFold executables.
Pass a new output directory to each invocation.

```bash
bash run.sh /path/to/native/release /tmp/shift-comparison
bash run.sh /path/to/native/release /tmp/shift-policies --policies
```

The default comparison now pairs implicit with bounded prefix directly.
The second command compares streaming with prefix. The initial cache-all
trial is historical. The final code preserves the original dense API and
selects bounded prefix by default in this experiment.

The differential check compares the G polynomial and both shift weight
vectors in 16 configurations, including zero witnesses and partial packs.
It also tests fallback for aliases. The library suite passed 64 tests with
one ignored. Each measured proof passed independent and opposite-build
verification. Opposite builds rejected corrupted proofs and altered
evaluation digests. The final verifier also [rechecked the eight proofs](measurements/verified-final.json)
from the initial and policy experiments. These tests check compatibility and
specific failure cases. They do not constitute a zero-knowledge audit.
