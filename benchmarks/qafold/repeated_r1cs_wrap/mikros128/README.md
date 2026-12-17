# Binary packing experiments for the BLAKE3 wrapper

The [single-reduction v10 comparison](single/README.md) measures an alternative
that aliases the operation ports and removes M4 from the proving path. Its
current private word limit restricts it to smaller inputs.
The [implicit template implementation](implicit/README.md) reuses that proof
format and reduces the memory needed for repeated constraints and wiring.
The [shared shift keys](shift/README.md) reuse one key table per operation
template and bound the cache for shared ports.
The [IntMul optimization](intmul/README.md) borrows the largest product-tree
layer and folds the lookup indices using preweighted byte tables.
The [optional v11 templates](karatsuba/README.md) reduce extension
multiplication costs. The [v12 query experiment](shared_query/README.md)
includes paired proof measurements and a separate binary circuit probe for
cross-field equality.
[v13 and v14](range_table/README.md) deduplicate range checks, pack
modular sums and reuse high windows of private bucket offsets.
The [v16 wrapper](fast_commit/README.md) uses BLAKE3 for both the outer
Merkle tree and Fiat-Shamir, streams masked FRI encoding and pairs the
canonicality checks for BLAKE3 ports. Its launcher selects v16.
Legacy entry points keep their existing formats.
No Goldilocks proof is used.

## Masked outer proof

[Wrapper measurements](measurements/wrappers.csv) use local WSL on an Intel i7-8700K,
four prover threads and one independent verifier thread, one measurement per configuration,
M4 level 4, 256 MiB tree cache and two code switches. For each field we generate one
private QAFold bundle and copy that same bundle to each wrapper. The benchmark checks
identical public statements and opening schedules. The public capacity is eight slots,
dimension log 9, logical log 14, 14,400 active entries at most. These are small fixtures.
The current runs do not measure Llama-8B or Llama-70B.

| Field | Version | Wrap s | Proof KiB | Verify s | Wrap peak GiB | Prover setup s | Verifier setup s |
|---|---|---:|---:|---:|---:|---:|---:|
| F65521 | v7 | 7.073 | 1453.73 | 2.675 | 3.80 | 8.385 | 7.698 |
| F65521 | v8 | 7.289 | 1453.73 | 2.826 | 3.72 | 8.279 | 7.574 |
| F65521 | v9 | 7.347 | 1440.11 | 3.261 | 3.74 | 8.787 | 7.745 |
| KoalaBear | v7 | 10.313 | 1662.58 | 2.720 | 4.29 | 8.659 | 7.770 |
| KoalaBear | v8 | 9.214 | 1662.58 | 2.936 | 4.31 | 8.155 | 7.467 |
| KoalaBear | v9 | 9.568 | 1656.28 | 3.027 | 4.32 | 8.342 | 7.594 |

Wrap includes witness construction and the online outer proof. The independent verifier
reads only the public commitments, claims and proof. Setup is separate for each side.
The common native proof and its preparation are excluded. The native input, shape, points
and values stay in temporary private storage. Individual timing differences include run noise.

- v7 uses the merged BLAKE3 backend, paired hashes and grouped extension products.
- v8 uses one binary 128-bit select for a canonical extension element in the shared
  terminal windows, uses a staged shift for the constrained power-of-two widths, and
  updates only the constant coefficient of an extension element when adding one.
- v9 additionally transposes modular sum ports in the circuit. Two adjacent M4
  instances of 64 independent bit lanes form a 128-lane packed column. A single carry
  uses one bitwise AND. The relation checks three canonical residues, parity of the
  quotient, every sum bit and the final carry. The raw masked words remain bound by
  the original joint projection. This is a bit-sliced M4 circuit. The complete wrapper
  still uses the masked M4, Spartan and additive FRI proof over binary fields.

The v9 F65521 sum chip took 91 ms compared with 210 ms in v8. The joint Spartan/PCS
stage took 2.485 s compared with 2.324 s, offsetting the saving. On KoalaBear the
packed sum trace grew from 512 to 778 elements per 128 operations. The v8 KoalaBear
timing also includes a decrease in unchanged hash and product chips. This single run
does not isolate the speedup of a specific circuit change.

[Sum table projections](measurements/sum_geometry.csv) use historical v7 BLAKE3
counts and the measured per-chip layouts. Only v7 is measured on the models.
The count decreases by ten product tables per slot times the dimension log times
the number of nonconstant coefficients. Rounding each trace separately does not
predict joint PCS size, memory or time.

## Native Mikros component experiment

[Component measurements](measurements/components.csv) use the sibling
`mikros_flock` at `a21b2308466414c0fb1c4c75f713e30feff6fae1`. The adapter
checks 128 simultaneous binary R1CS instances through packed Hadamard, public-matrix
Lincheck, a packed opening and F128 additive FRI. All operands and outputs are synthetic
and pinned. This proof is **non-hiding**. It must never be published as a private wrapper
or used with private model inputs. The FRI query target does not establish the security
level of the whole protocol.

Both variants already pack 128 instances. The explicit version materializes every XOR.
The optimized version substitutes internal linear forms of at most 32 terms into A and B.
It keeps publicly pinned outputs and longer forms as rows, cancels duplicate terms over
GF(2), and uses a distinct transcript domain. Timings include witness matrix application,
commitment and proving. Circuit generation, setup and serialization are separate.
Verification here is in-process on deserialized proof bytes. Configurations run in
explicit-then-inlined order in one process, so the small cases are sensitive to warm-up.

- `sum16`, `sum31` check canonical modular addition.
- `ext8`, `ext4` use the polynomial bases with X^8 = 17 and X^4 = 3, respectively.
  `dot8`, `dot4` add 16 such products before modular reduction. Integer columns retain
  all carries and check the quotient using p = 2^k − 2^d + 1.
- `blake3` checks a single 64-byte root compression per lane against the BLAKE3
  library. It does not include the complete Merkle or Fiat–Shamir transcript.

## Reproduction

Use Linux or WSL, Rust 1.97.1, the pinned Binius64 Cargo checkout and offline crates
used by the parent [preparation script](../flock_cpu/m4/merged/prover/prepare_b3.sh),
Python dependencies in the parent requirements file, GNU time, and the sibling
Mikros checkout. Supply the two native merged BLAKE3 executables from the same QAFold
revision as the wrapper. From this directory run

```bash
bash run.sh /path/to/native/release /tmp/parcomm-new-packing-run
```

The output directory must be new. The script builds each version in isolation from
the main checkout. A distinct magic header and transcript domain separate the circuits.
The runner rejects changed proofs, altered projections, a changed switch policy and
cross-version verification. To recalculate model table geometry with the archived
v7 audit, run

```bash
python3 -B sum_geometry.py ../build/b3-v7-two-four-20261213/packing-audit /tmp/parcomm-new-packing-run
```

Local public evidence, profiles, binary hashes and checksums are under
`../build/mikros128-20261214/`. The CSV files in this directory contain no private
bundle. The combined masked test run passed 53 unit tests and five integration tests,
with one existing profiling benchmark ignored. A dedicated packed-control test and
11 Mikros adapter tests passed separately. These tests check implementation behavior
and do not constitute a security proof.
