# Private-query and bridge experiments

These experiments use the BLAKE3 ParComm(QAFold) wrapper. The [v11 arithmetic
layer](../karatsuba/README.md) and the optional v12 query layer produce complete
proofs. The bridge below is a **test-only circuit**. It cannot create or verify a
production proof. No sampled extension value, query point or mask has been made
public in v11 or v12.

## Reproduce

Use a Linux environment with the locally cached dependencies for the existing
v10 build, Rust 1.97.1, Python 3.10+ with blake3, patch and GNU time. From the
repository root, set NATIVE to the directory containing the two matching
BLAKE3 executables `parcomm-qafold` and `parcomm-qafold-koalabear-8b`.
Choose an unused output directory outside the source tree.

```bash
wrap=benchmarks/qafold/repeated_r1cs_wrap
bash "$wrap/mikros128/shared_query/run.sh" "$NATIVE" /tmp/pc-wrap-example \
    "$wrap/build/intmul-four-20261216/evidence"
```

Omit the last argument to run without the archived v10 model profiles. The
script prepares a disposable build through intmul, karatsuba and shared_query.
The features `outer-single-packed`, `outer-karatsuba` and `outer-shared-query`
select versions 10, 11 and 12 respectively. Their generated CLI accepts the
matching `--outer-version`. The v12 frame starts with `PCB3V012` and binds the
new schedule to a separate domain. The production defaults are unchanged.

## Measured pairs

Local WSL, Intel i7-8700K, 4 prover threads, 1 independent verifier thread,
256 MiB outer cache and two native code switches. Each pair wraps a single
shared private opening. The two shapes are 127 × 49 and 3 × 5 in eight slots.
Both fixtures pad the same data, using different capacities and interleaving.
The second field runs versions in reverse order. Each entry is one trial.
Wrap includes witness generation and proving. Setup, loading and self-checks
are reported separately by the driver. No Llama model was used for these pairs.

| Capacity log | Field | v10 → v11 (s) | Change | v11 → v12 (s) | Change |
| ---: | --- | ---: | ---: | ---: | ---: |
| 14 | F65521^8 | 4.023 → 3.600 | −10.53% | 3.675 → 3.630 | −1.23% |
| 14 | KoalaBear^4 | 4.641 → 3.964 | −14.59% | 3.908 → 4.008 | +2.55% |
| 17 | F65521^8 | 7.335 → 6.362 | −13.26% | 6.293 → 6.305 | +0.18% |
| 17 | KoalaBear^4 | 7.347 → 7.110 | −3.23% | 7.037 → 7.113 | +1.08% |

Each column is a separate experiment. The two v11 binaries have distinct
digests after moving the window cache into the opt-in layer. Compare within
each pair. [Local measurements](measurements/local_pairs.csv) include proof
and binary digests, separate setup and verifier times, RSS and table sizes.
The harness checks independent verification, cross-version rejection,
corruption, and mutations to each of the shape, point and value digests with
the outer header recomputed. It keeps the private bundle in a temporary
directory. The archived local run is under `build/wrap-layers-20261216`.
To replay all 16 proofs without a private input or a fresh measurement, use
`python3 replay.py ARCHIVE BIN_DIR > ARCHIVE/replays.jsonl` from this directory with the three
`model-v10`, `model-v11` and `model-v12` binaries built by the script.
Re-run `report.py` with the archive and destination to include the
[replay receipts](measurements/replay.csv). All 16 archived proofs passed
on three freshly built binaries. The archived test suites reported 64, 70
and 73 passing tests for v10, v11 and v12, with one ignored in each.

## Shared prefixes in v12

For each possible column exponent j and prefix length k, build
`P[j,k] = product(1 + z[j+i], 0 <= i < k)` once. Missing coordinates are
zero. A fixed sequence of packed selectors looks up the prefix without a
witness-dependent array access. A missing interval selects the all-ones
prefix. This construction handles vanishing factors without inversion. The
two 16-term dot blocks per slot aggregate projection and padding separately.
All four intervals on each axis, including the final rounded interval, keep
their exact physical-length checks.

The [hidden-query counter](measurements/hidden_query.csv) instruments actual
dispatch for 1, 2 and 4 slots, checks the affine law and extrapolates to the
public capacities. Independently, the reporter checks the closed-form count
and the full operation deltas of both eight-slot proof fixtures. A dot counts
as 16 extension products. For m slots and a dimension bound d, the shared
table saves `(5m − d − 1)(d − 1)` products. At 1,024 slots and d = 18 the
count goes from 739,605 to 652,888. The extra selectors and power-of-two
padding of the proof tables can offset the reduction. Keep v12 experimental.

## Cross-field checks

[The probe](bridge_tests.rs) synthesizes a Binius circuit with private
canonical residues. Each of 128 public test outputs is checked against a
direct scalar computation modulo p. These synthetic outputs must stay
private in a real protocol. For an L-element vector use the Toeplitz challenge
`R[k,i] = t[L−1−i+k]`. It takes L+127 challenge bits. Each carry-save
compressor uses `maj(x,y,z) = z XOR ((x XOR z) AND (y XOR z))` on 64 lanes.
The circuit performs one final modular reduction per row.

The subset variant selects x on a one and zero otherwise. The signed variant
selects x on a zero and the w-bit complement of x on a one, with w the bit
length of p. The prime side can implement the same map as
`(1−2R)x + R(2^w−1)`. The translation cancels when comparing two vectors.
The complement replaces two ANDs per bit per input with linear XORs.

| Compiled projection, L = 4,096 | Subset AND | Signed AND | Subset private words | Signed private words |
| --- | ---: | ---: | ---: | ---: |
| F65521 | 271,457 | 140,385 | 344,153 | 235,916 |
| KoalaBear | 519,491 | 265,539 | 651,877 | 437,474 |

[Gate counts](measurements/bridge_profiles.csv) include canonicality checks,
sum transposition and modular reduction. The signed variant increases linear
constraints. Both variants use zero IMUL and 128 BMUL rows in this circuit.
The tests cover six input lengths, full carries, all lanes, invalid residues
and output corruption. Challenge expansion, commitments, salt, hashing and
the proof on the prime side are outside this probe.

For two **fixed** distinct canonical vectors, let i be the first position
where they differ modulo p. Conditional on all lower-index diagonal bits,
row k contains one fresh bit t[L−1−i+k] whose flip changes the difference by
a nonzero coefficient, or twice that coefficient for the signed variant.
Both primes are odd. Earlier collision events depend only on lower-index bits. Therefore
all 128 checks collide with probability at most 2^−128 for uniform bits,
even though the rows are correlated. This is a conditional fingerprint
bound. A composed protocol would still need two binding, hiding commitments
before deriving these bits, one canonical serialization and ordering, all
Fiat–Shamir message links in both directions, binding of the two hidden
responses to a shared fresh salted digest, and a joint simulation and
soundness analysis including adaptive transcript attempts.

## Model-scale feasibility

[Cost projections](measurements/protocol_costs.csv) use the measured v10
opening schedule. In a split that transfers all sampled rows, the top carries
128 extension symbols per query. Each of the next two stages carries 256 H
symbols and 128 W symbols. For query counts q, u, v and extension degree e,
the boundary before other transcript messages is `128 e (q + 3u + 3v)`
base-field limbs. This is 3,288,064 or 1,671,168 limbs on the two 70B
workloads. The seed for the Toeplitz matrix occupies 411,024 or 208,912
bytes. Merely storing fewer challenge bits leaves the carry work intact.
The signed counter starts with 2wL bit planes and ends with at most
`2(w + ceil(log2 L) + 1)`. Each 3:2 compressor removes one plane. That
requires over 100 million 64-lane compressors on either workload **for this
counter design**. The direct bridge cannot be treated as free.

A possible fresh-mask split would leave the private metadata, EO transcript
and hidden terminal query in the wrapper. The actual top row comprises
extension symbols. With 502 or 513 queries the public linear combination
requires 64,256 or 65,664 additional extension products in the relation.
Counting those and the v12 hidden query alone retains 56.81% or 53.42% of
the v10 product count. The unencoded mask alone is 2 or 4 GiB. Assuming the
present leaf framing, two independent binary paths, and no path sharing, the
model and mask require `q(36 + 2 + 4 log2(rows))` BLAKE3 compressions. This
gives 75,300 or 79,002 compressions before other transcript work.

A secure version needs to preserve the private EO endpoint, lane projection
and the existing order of transcript challenges. A fresh random column
must use exactly the same linear code and row map. Reshaping a scalar
polynomial through the default encoder can change the map. Bind the mask
root and the hidden evaluations before mixing. Bind the mixed root and
evaluation before sampling. Constrain the authenticated mixed rows and
point to the same public opening, then analyze consistency and hiding
over repeated queries. A single field mixing test gives at best the usual
one-over-field-size bound for a fixed false scalar relation, about 124 bits
on KoalaBear^4. No production path assumes that one-time masking alone
establishes this composed guarantee.

The measured Spartan and joint PCS timer includes non-PCS work. The commit
timer also includes work shared with other stages. The independent verifier
process checks the full statement. None of these timers alone gives the
time saved by a different outer PCS.
