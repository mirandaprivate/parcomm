# Single packed v11

This optional layer reuses the v10 single Spartan reduction, implicit wiring,
shared shift keys and optimized IntMul prover. Native QAFold, all BLAKE3
compressions, the private shape, point and value checks, and the 232 queries
of the masked additive FRI remain in the proof path.

Run [the paired harness](../shared_query/README.md) for the full build order.
For v11 alone apply `prepare.py` here to a disposable tree prepared through
`../intmul/prepare.py`. Build `model_zk` with `--features outer-karatsuba` and
use `--outer-version 11` with the matching generated `run_outer.py`. The v10
feature keeps the old circuit. The new proof header is `PCB3V011`. Both the
Rust and Python implementations bind the version, domain and arithmetic
parameters to the statement. Never compare proof bytes between versions.

## Arithmetic and layout

The direct operation template uses a length-four polynomial convolution.
It combines three products of linear factors at each of two levels. Dot
products accumulate each evaluation channel before interpolation.

| Template | v10 IMUL | v11 IMUL | v10 private words | v11 private words |
| --- | ---: | ---: | ---: | ---: |
| F65521 extension, one | 16 | 9 | 137 | 133 |
| F65521 extension, 16-term dot | 256 | 144 | 1,399 | 1,099 |
| KoalaBear extension, one | 16 | 11 | 100 | 92 |
| KoalaBear extension, 16-term dot | 256 | 144 | 1,088 | 891 |

* F65521 packs two adjacent coefficients in radix 2^43. The largest input
  to IMUL is at most 4 × 65520 × (1 + 2^43), below 2^61. Sixteen products
  fit in an unsigned 128-bit sum. After folding by 17 the two outer digits
  of a bin fit in 42 bits each and the middle digit fits in 43. The last
  carry into degree eight is folded back into the constant term. Each
  residue is checked for high bits and for a carry across its 16-bit lane
  when adding 15.
* KoalaBear keeps 128-bit evaluation channels for dot products except for
  groups of four plain products, which fit into one word. A single product
  computes two crosses directly. Interpolation in the ring modulo 2^64
  recovers each integer coefficient exactly because it is at most
  4 × (p − 1)^2. Splitting at bit 31 uses 2^31 = 2^24 − 1 modulo p.
  The extra two IMULs per isolated product reduce the AND count relative to
  the nine-product variant. The predicted 70B 16-bit AND count is 133,915,468,
  just below 2^27. Changing the circuit can cross this padding boundary.
* Both templates keep the bounded quotient reconstruction and check the
  canonical output. Only the derived dyadic interval areas use carryless
  multiplication. At most one bit of each factor is set, and the sum of the
  exponents is at most 60. The true shape still uses integer multiplication.
* The additive transform caches four 256-element windows (16 KiB). The
  table is independent of the witness. Its twiddles, encoding and FRI
  folding are checked against the original domain.

In optimized v11/v12 builds, set `PARCOMM_CHECK_CONTROL=1` to additionally
run the redundant control-circuit preflight. Tests and debug builds include
it. The normal proving, transcript checks, self-verification and independent
verification remain enabled. The measured v11 change includes this choice.

[Compiled template counts](../shared_query/measurements/template_profiles.csv)
and [model projections](../shared_query/measurements/model_projection.csv)
separate operation counts from wall time. The v11 estimates change only the
repeated operation templates and the 16 derived area operations per slot.
The paired tests check the resulting five counts against both actual circuits
for each small workload. Rounding to the next power of two applies separately
to each table. The production-scale v11 estimates have no time or RSS claim.
