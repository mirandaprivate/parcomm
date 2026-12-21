# Section 6 opening with QAFold and direct Ligero

This opt-in path uses F65521^8 for signed 8-bit input and KoalaBear^4 for
signed 16-bit input. The native reduction is unblinded. Only the outer
proof and the externally agreed public statement are intended for publication.
The existing native and v16 benchmarks keep their own relations and wire formats.

## What a verifier needs to trust

The application authenticates the public capacity, field, parameters and
salted model commitments (`prior.json`), then supplies the two expected
claim commitments (`expected.json`) for each opening. In the demo,
`Model::bind_claims` derives the latter from the local claims before the
proof is generated. An application must authenticate these records through
its own channel. The prover's copy of `public.json` cannot do that.

At commit time, `Model::prove_registration` and `section6-zk register`
produce a public ZK shape-validity proof against `C_shape`. Registration
and opening use the same persistent shape tree and matching direct
RS-Ligero geometry. The tree commits to the bucket descriptors, the
ordered exact dimensions in the extension basis, and both covered
dimensions minus one in 15-bit limbs. These limbs are injective in both
prime fields. The registration transcript absorbs the sealed `C_shape` and
`max_entries` before sampling the three power-grid challenges. The
challenge-dependent witness must reconstruct the committed coverage
limbs from its checked bits. This fixes the target rectangles before
the randomized tiling check.

The registration relation checks active prefixes, inactive rows, exact
and covered dimensions (`1 <= exact <= covered <= next_power_of_two(exact)`),
dyadic alignment, multiplicities and tags via fractional LogUp, and
disjoint grid coverage. It admits any tiling satisfying the relation.
A radix-16 carry chain bounds the sum of the **unpadded** areas by
`max_entries`. A separate bit carry chain checks contiguous BVA offsets.
The last aligned tile fits within `2^logical_log`. For example, a 47 × 19
matrix uses 893 raw entries and 912 BVA positions, so it fits a raw bound
of 900 and a logical capacity of 1,024.

Use `RegisteredVerifier::new` or `verify-registered` to check the registration
proof once against the trusted model profile and shape commitment. Every
opening is then verified against that same model and its own expected claim
commitments. The standalone `verify` and `verify-batch` commands check
openings only and assume prior registration.

`Model::issue` and `Model::restore` also retain `ShapeCertificate` as a
local prover-side cache check. Online openings accept arbitrary field
evaluation coordinates (including `0` and `-1`) and enforce
`active_mat * v * xi` together with inactive-row zeroing
`(1 - active_mat) * (v + sum z^{2+h} X_h) = 0` on `C_V` and `C_X`.

The honest native encoder checks zero-filled borders. The opening proves
the projection on the full covered tiles. It does not enforce a separate
zero-padding relation. Applications requiring canonical zero padding must
enforce it when accepting the value commitment.

## Operation

1. The shape certificate stores dimensions in `dimension_log + 1` bits to
   accommodate the inclusive endpoint. Offset additions use bit carries.
   Grid powers use binary exponentiation. The bucket capacity
   `T = 16 * slots` must be smaller than the base field characteristic.
2. Bind the shape, value, point and evaluation commitments before deriving
   the matrix weights. The large opening uses Packed EO and the interleaved
   QAFold PCS with two code switches. The gathered coordinates, compacted
   coordinates and prefix products are committed after the EO challenges.
3. A fractional LogUp reduction checks the gathers. One joint degree-six
   sumcheck checks the leaf claims, compaction, prefix products and both
   totals. For `k = log2(T)`, the lookup has `k(k-1)/2` cubic rounds and
   the joint sumcheck has `k` rounds. This replaces sorting and per-slot
   TBV computation inside the outer circuit. Verification still includes
   column work and the authentication costs of both PCS openings.
4. Open the four auxiliary oracles (shape, points, values and trace) in
   one direct interleaved RS-Ligero proof. This branch has zero code
   switches and no folded commitment, recursive index or Decide proof.
   Together with the large opening this gives two native openings.
   `verify_bound` consumes fixed commitments. `verify` additionally
   encodes the plaintext claims.
5. The prepared Binius64 circuit checks the four salted BLAKE3 commitments,
   the reduction and both PCS verifiers, binding the commitment digest
   through the four public `inout` words so circuit compilation and ZK
   setup depend only on capacity and profile parameters and are reusable
   across openings (`prove-batch` / `verify-batch`). The outer proof uses
   the joint masked additive FRI backend over the binary extension field.
   Setup commits to the Shift wiring and the Spartan matrix indices.
   Both [evaluation proofs](../../benchmarks/qafold_zk/README.md#online-verification-and-setup)
   are required at verification. Public frames start with `PCS6WR06`
   (commit-time shape registration) and `PCS6WJ06` (online opening).
   Native `PCQA-S6` v3 openings,
   registration witnesses, claim data, salts, raw roots and certificates
   are private witness material.

## Direct auxiliary opening

The four trees have separate roots and a common row domain. A lane
contains K consecutive Boolean evaluations within one logical column,
treated as coefficients of a degree-below-K polynomial. The encoder
evaluates at the first 4K powers of a public subgroup generator. The
F65521 backend punctures a mixed-radix FFT and KoalaBear uses radix two.
All-zero suffix columns are implicit. The transcript binds the field,
ordered widths, domain, interleave, four roots, point and claim.

Following the [Ligero projection checks](https://docs.ligetron.com/docs/introduction/ligero-protocol/),
the prover sends two length-K projections, one using the MLE weights
and one using independent random lane weights for proximity testing.
The verifier checks the evaluation and samples up to 256 common rows
without replacement after both projections are bound. When all rows
are selected it recomputes each tree and omits the paths. A fresh
linear combination of the projections and a separate challenge for
the rows reduce the sampled RS checks to a single degree-two sumcheck.
The terminal test uses the tensor factorization of the powers of each
sample point. It needs no additional PCS. The binary circuit constrains
the same sampler, responses, authentication and terminal equality.
For a fixed disagreement set of at least one quarter of the rows,
the chance of missing every disagreement is at most (3/4)^256 when
sampling 256 rows. This conditional bound alone does not establish
security of the composed construction.

The optional `--aux-interleave-log` controls only the auxiliary tables.
It specifies the base-two logarithm of the virtual lane count after
padding the widest table. Increasing it by one halves K and doubles
the physical lanes per logical column. Setup chooses the longest
permitted K up to the logical height, capped at 8,192 for F65521
and 16,384 for KoalaBear. The same registered parameters must be
used at opening time. This format requires a fresh registration. Older caches,
registration proofs and opening frames are incompatible.

| Capacity | Field | Aux log | K | RS rows | Shape lanes | All four lanes | Private auxiliary bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| 8B 8-bit | F65521^8 | 7 | 8,192 | 32,768 | 115 | 258 | 1,811,096 |
| 8B 16-bit | KoalaBear^4 | 7 | 8,192 | 32,768 | 115 | 258 | 1,811,096 |
| 70B 8-bit | F65521^8 | 8 | 8,192 | 32,768 | 236 | 532 | 2,933,400 |
| 70B 16-bit | KoalaBear^4 | 7 | 16,384 | 65,536 | 118 | 266 | 2,138,824 |

The `direct_ligero_model_capacities` test commits and verifies synthetic
tables with the model capacities. These byte counts describe the private
`PCLIG001` witness only. Model inference and large-vector proving are
outside this test.

## Direct Cargo workflow

Use the [native targets](../../benchmarks/qafold/README.md) and
[outer proof driver](../../benchmarks/qafold_zk/README.md) to compile
the prepared Section 6 sources directly. The commands below describe
the earlier workflow for reproducing the patched source tree.

## Model inputs

Select one [capacity profile](../../benchmarks/qafold_zk/model-capacities.json)
and a dense BVA stream in the logical order expected by the field driver.
The [model commands](../../ARTIFACT.md#3-reproduce-the-model-workloads)
set the field, capacity and circuit configuration for each workload.
The example derives deterministic test points locally. An application
provides its own claims and authenticates the prior and expected statements.

Pass `--input -` for stdin. A native `--config` override must satisfy the
fixed-capacity geometry. A fresh native run includes registration. Reuse
the validated `Model` handle for subsequent openings. Native `setup_seconds`
includes `aux_setup_seconds`. Count registration once. Exclude input loading
and claim generation when adding native prover time to wrapper prover time.
The duplicate application-side commitment check (`expected_inputs_seconds`)
is reported separately.
The outer verifier time includes reading and decoding the statement and
proof. Circuit compilation and ZK setup are reported separately.
