# Private arithmetic and offset folding

These optional overlays follow the [v11 Karatsuba layer](../karatsuba/README.md).
They keep the same BLAKE3 inner proof, private statement, two code switches,
one Spartan proof and masked additive FRI over GHASH128 (inverse rate 2, 232 queries).
No change is made to the default build. Use a matching binary at both ends.
The production CLI in the prepared tree accepts `--outer-version 13` or
`--outer-version 14` respectively. Each version has its own header, transcript
domain and parameter suffix. The experimental v12 prefix table is disabled.

## v13 shared ranges and packed addition

After routing all templates, visit every scalar input and output of every
extension product, modular sum and dot block in public schedule order. Record
each distinct control wire once, using the control segment and index. A fixed
64-limb template checks these ranges. Repeat its final wire for unused lanes.
Constants, inputs and private words occupy disjoint offsets. This schedule
depends only on the public circuit. Equal witness values on different wires
never trigger deduplication. BLAKE3 checks its own 32-bit inputs and outputs.
The unguarded arithmetic templates must only be installed together with the
range template. Independent v11 product templates still check their own inputs.

For a canonical sum `x+y=z (mod p)`, the quotient bit equals the XOR of
the three parities. Place four 16-bit F65521 sums or two 32-bit KoalaBear
sums in one 64-bit word. Write Q for the word of quotient bits, placed at
the least significant bit of each lane. Both primes have the form
`2^h - 2^l + 1`, with (h,l) equal to (16,4) or (31,24). Hence

    Q*p = ((Q << h) - (Q << l)) XOR Q

where the subtraction is modulo 2^64. The exact nonnegative Q*(p-1) fits
in that word and has no bits in common with Q. This avoids extra carryless
multiplication rows. Compare the full 65-bit sums X+Y and Z+Q*p. KoalaBear
cannot overflow because 2p is smaller than the lane radix.

For radix B, each signed digit error e is even with |e| < 2B.
If the least significant nonzero error were present, whole-word equality
would force it to be +B or -B. After division by B its contribution is
odd while all higher errors are even. That contradicts equality. This
argument needs the final carry and all canonicality conditions.

## v14 offset windows

The [offset suffix overlay](../offset_suffix/offset_suffix.rs) also shortens
the two monomials for each hidden bucket. The four intervals per axis come
from the constrained dyadic decomposition. Areas are sorted in descending
order. Let S = 2^ell be a nonempty bucket's area, A its offset, K the
final cursor, and M the public slot count. Then

    S divides A,     0 < K - A <= 8 M S.

For a fixed row interval, the eligible column widths halve at least until
the third interval. The fourth interval rounds up and may tie the third.
The sum of widths whose tile area is at most S contributes at most 2S in
that row strip. Four strips per slot give the bound, including ties.

With g=floor(ell/4) and m=ceil((log2 M + 6)/4), the lowest g windows
contribute one. At k=4(g+m) we have K-A <= 2^k. The remaining high index
is K>>k or its predecessor. A single parity bit selects between their
precomputed monomials. Both chains are division-free, including zero
coordinates. The case K=2^L uses the predecessor for every needed suffix.
The area, end, borrow and offset selectors stay inside the circuit.
Absent tiles have offset zero and contribute the identity. When the number
of windows is at most m+1, use the original evaluation.

For L bits and n=ceil(L/4)>m+1, the net reduction in extension products is

    32 M (n - 1 - m) - 4 (L - 4m - 1).

This subtracts the two suffix chains for both points. The proof still
checks all Merkle paths, Fiat–Shamir compressions and private claim bindings.

## Reproduce

Use Linux with the same offline Rust and Python dependencies as the other
Mikros128 experiments. NATIVE holds the two matching BLAKE3 QAFold binaries.
WORK must be a new directory, outside the source checkout.

```bash
wrap=benchmarks/qafold/repeated_r1cs_wrap
PARCOMM_COUNT_MODEL_QUERIES=1 bash "$wrap/mikros128/range_table/run.sh" "$NATIVE" "$WORK" \
    "$wrap/build/intmul-four-20261216/evidence"
```

Omit the last argument to skip the model projections. Omit the environment
variable to skip recording the full 512 and 1024 slot query schedules. The optional stages
after shared_query are `range_table/prepare.py` and
`offset_suffix/prepare.py`. Both use the existing disposable-tree workflow.
Select `outer-range-table` or `outer-offset-suffix` at build time. The paired
runner fixes the outer tree cache at 256 MiB. Pin that budget explicitly
when comparing with other run scripts.

## Local measurements

WSL, i7-8700K, four CPU prover threads and one independent verifier thread.
Each row compares one run per version with the same private native proof.
The second field runs in reverse order. The public capacity uses eight
matrix slots and dimension log 9. The two fixtures have logical capacities
2^14 and 2^17. Only the second contains full dot blocks and enough windows
to make suffix reuse useful. Timing includes witness generation and proving.
Setup, inner proving and verification are separate.

| Log | Field | Version | v11 wrap (s) | New wrap (s) | Change | Proof (KiB) | New verify (s) |
|---:|---|---|---:|---:|---:|---:|---:|
| 14 | F65521 | v13 | 3.968 | 3.902 | −1.66% | 718.16 | 2.089 |
| 14 | KoalaBear | v13 | 4.168 | 4.046 | −2.92% | 719.22 | 2.196 |
| 17 | F65521 | v14 | 6.611 | 6.406 | −3.10% | 763.59 | 3.056 |
| 17 | KoalaBear | v14 | 6.943 | 6.883 | −0.87% | 764.69 | 3.270 |

Proof byte counts are unchanged within every pair. The KoalaBear verifier
at log 17 increased from 3.151 s to 3.270 s. The changes in wall time
are small relative to typical single-trial variability. The
[paired evidence](measurements/pairs.csv) reports circuit and ZK setup,
prover phases, maximum RSS, and binary and proof hashes. Each new verifier
rejected corruption and modified commitments to shape, point and value.
For each changed digest the test recomputed the outer frame binding. The
v11 verifier also rejected each new proof.

## Model-size accounting

[Direct query counts](measurements/query_counts.csv) record dispatch calls
from the actual hidden query builder, before circuit compilation. The two
fields give the same product counts at each public capacity.

| Capacity | Slots | Query products v11 | Query products v14 | Saved |
|---|---:|---:|---:|---:|
| 8B, log 34 | 512 | 353,529 | 288,061 | 65,468 (18.52%) |
| 70B, log 37 | 1,024 | 739,605 | 575,845 | 163,760 (22.14%) |

[Projected row counts](measurements/model_projections.csv) use the archived
v10 BLAKE3 profiles, compiled arithmetic templates, and direct query
dispatch counters at 128 and 256 slots. Both use the same four-window span
as 512 and 1024 slots. The count is affine in slots at fixed span and
logical log. The tests check both the formula and the equality of the
other query operation counts.

The IMUL count includes the unchanged 16-term dot blocks. Removing one
single extension product saves 9 IMUL rows for F65521 or 11 for KoalaBear.
The four projected IMUL tables retain their previous rounded sizes.
There is no model timing estimate here. A local attempt to compile the
entire 8B control circuit hit a 23 GiB virtual address limit. The standard
reproduction command avoids constructing those full model circuits.
