# Implicit templates for the single binary wrapper

This opt-in implementation retains the [v10 proof format](../single/README.md).
The prover checks one binary word relation, runs one masked Iron Spartan and
opens the five masked oracles together with additive FRI over GHASH128. The
shape, point, evaluation value and QAFold opening stay private. The wrapper
does not use Goldilocks or M4. The masking protocol and public interface are
unchanged. The tests below check compatibility and rejection of modified inputs.
A formal zero-knowledge analysis is outside the scope of these tests.

## Representation

* The control circuit and each operation template own one constraint system.
  Each instance supplies a port map and a private word offset. Constants are
  interned. The compiler preserves both shifts on a term and the dense row order.
  The prover fills the final private witness buffer directly.
* The prover evaluates operands in parallel tiles of 2,048 rows. The shift key
  builder visits template references in the same order as the dense builder.
  The verifier contracts the wiring directly from the templates using
  equality tables with at most 16 coordinates each. This avoids storing a
  128-bit address for every occurrence of a term.
* Tiling applies to column assembly. Operand columns, shift keys, the witness
  and masked FRI buffers still require memory proportional to the workload.

## Single-run comparison

[Measurements](measurements/summary.csv) cover **outer wrapping only** on
an Intel Core i7-8700K in WSL. Each field uses the same private QAFold opening
for both executables. The two input matrices are 127 × 49 and 3 × 5. Public
capacity is eight slots, dimension log 9, logical log 14 and 14,400 entries.
The inner PCS uses BLAKE3 and two code switches. The outer PCS uses 232
queries, inverse rate 2 and a 256 MiB tree cache. There are four prover threads
and one independent verifier thread. Each configuration ran once. The order
was reversed for KoalaBear.

| Inner field | v10 implementation | Wrap (s) | Verify (s) | Proof (KiB) | Prover RSS (GiB) | Verifier RSS (GiB) | Prover setup (s) | Verifier setup (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F65521 | Dense | 4.268 | 2.532 | 719.22 | 5.70 | 3.33 | 13.380 | 10.653 |
| F65521 | Implicit | 4.096 | 2.354 | 719.22 | 3.07 | 0.68 | 5.404 | 2.795 |
| KoalaBear | Dense | 5.094 | 2.566 | 720.31 | 6.80 | 3.55 | 14.751 | 11.676 |
| KoalaBear | Implicit | 5.067 | 2.281 | 720.31 | 3.86 | 0.90 | 6.563 | 3.246 |

Wrap includes witness generation and proving. Verification includes reading
the proof after the private inputs have been removed. Both exclude setup.
Peak RSS covers each full process including setup. The native binary reduction
accounts for 3.147 s and 3.998 s of the two implicit wraps. These single runs
show large reductions in preprocessing and memory. The online time differences,
especially the 0.027 s for KoalaBear, need repeated trials to establish a trend.

All four proofs also passed verification with the opposite implementation.
Each opposite verifier rejected a corrupted proof and a changed evaluation
digest with a recomputed frame. These extra checks ran after the measurements.
Proof sizes agree for a given field. Randomized proofs may differ in content.

## Model sizing

[The capacity test](measurements/sizing.csv) uses the [archived operation
counts](model_schedules.csv) from the v7 two-switch model opening schedules.
It instantiates the actual four template types with placeholder ports. It
pairs the hash calls, packs 64 sums per call after subtracting the estimated
avoidable additions, and includes products and 16-term dot blocks. It excludes
the model control circuit, witness contents, prover keys, FRI and proof generation.
The results describe operation layouts only. No model timings were measured.

The dense validator retains its limit of 2^26 words per segment. A locally
assembled implicit relation can account for up to 2^29 private words across
validated templates, subject to checked offsets, row counts and a 32-bit
reference budget. Each template, including the control circuit, must still
pass the original bounds. For example, the 70B 8-bit layout has 2,614 stored
operation rows and 247,359,019 logical rows, with over 2.45 billion logical
references. Those references still affect the prover's shift key storage.
Full-model feasibility requires checking the control circuit and peak memory.

## Reproduce

Use the [parent offline dependencies](../README.md), Rust 1.97.1, Python
with blake3, GNU time and the two native QAFold executables in one directory.
From this folder, supply a new output directory on a Linux filesystem.

```sh
bash run.sh /path/to/native/release /tmp/parcomm-implicit-new
```

The script prepares an isolated tree, builds the dense executable, applies
the template patches, builds the implicit executable and tests it. It then
measures both variants and verifies the receipts before writing summary.csv
and sizing.csv under results. The default production build remains unchanged.
