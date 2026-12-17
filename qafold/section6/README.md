# Section 6 opening with QAFold and direct Ligero

This opt-in path uses F65521^8 for signed 8-bit input and KoalaBear^4 for
signed 16-bit input. The native reduction is unblinded. Only the outer
proof and the externally agreed public statement are intended for publication.
The existing native and v16 benchmarks keep their own relations and wire formats.

## What a verifier needs to trust

The application must authenticate the capacity, field, parameters and four
salted commitments in `public.json` independently of the opening proof.
Use `Model::prior` at registration and `Model::public_statement` with the
expected point and evaluation commitments. The CLI generates both sides
of a local experiment. Copying the prover's statement into a verifier
directory alone cannot establish who registered the inputs.

Registration requires access to private shapes. `Model::issue` builds the
canonical shape certificate and `Model::restore` rechecks an imported one.
The salted shape commitment binds the exact ordered row and column counts,
the canonical descriptors, and the digest of the private S, D, D' bit tables.
The last two columns of the shape oracle store the original dimensions
in base-p digits in the extension basis. This encoding distinguishes lengths
that differ by p. Inactive rows have two zero dimensions. The online
opening includes both columns and the descriptors under one Ligero root.
The outer circuit assumes this prior has already passed registration.
There is **no publicly verifiable ZK proof of shape validity** in this path.
A deployment where the prover can register arbitrary roots needs an
additional registration argument or a trusted registrar.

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
   the reduction and both PCS verifiers. The outer proof uses the joint
   masked additive FRI backend over the binary extension field. The public
   frame starts with `PCS6J002`. Native `PCQA-S6` v2 openings, claim data,
   salts, raw roots and the certificate are private witness material.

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
used at opening time. Version 1 caches and proofs require a new
registration for this format.

| Capacity | Field | Aux log | K | RS rows | Shape lanes | All four lanes | Private auxiliary bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| 8B 8-bit | F65521^8 | 7 | 8,192 | 32,768 | 111 | 254 | 1,794,712 |
| 8B 16-bit | KoalaBear^4 | 7 | 8,192 | 32,768 | 111 | 254 | 1,794,712 |
| 70B 8-bit | F65521^8 | 8 | 8,192 | 32,768 | 228 | 524 | 2,900,632 |
| 70B 16-bit | KoalaBear^4 | 7 | 16,384 | 65,536 | 114 | 262 | 2,122,440 |

The `direct_ligero_model_capacities` test commits and verifies synthetic
tables with the model capacities. These byte counts describe the private
`PCLIG001` witness only. Model inference and large-vector proving are
outside this test.

## Reproduce locally

From the repository root on Linux or WSL, use Rust 1.97.1, Python 3,
GNU patch, GNU time, Git and the Cargo cache for the two native crates and
`benchmarks/qafold/repeated_r1cs_wrap/Cargo.lock`. The existing v16
preparation pipeline requires the pinned Binius64 Git checkout at
`487127b4af96f5d0c0bf2c960fcd0c706ef13b11`. Builds are offline. Choose
a fresh directory outside the checkout. The scripts leave the original
wrapper sources intact.

```bash
s=benchmarks/qafold/repeated_r1cs_wrap/mikros128/section6
work=$(mktemp -d)
bash "$s/build.sh" "$work/build"
RAYON_NUM_THREADS=4 bash "$s/check.sh" "$work/build" "$work/run"
```

The check runs both fields, verifies the private native relation, and runs
independent outer verification from a directory containing only
`public.json` and `proof.bin`. It also changes the expected value commitment
and corrupts the proof body in separate negative tests.

Run the auxiliary-only checks from the repository root with the same
toolchain. No model files are needed.

```bash
for field in f65521 koalabear; do
    CARGO_TARGET_DIR="$work/build/$field" cargo test --locked --offline --release \
        --manifest-path "qafold/$field/Cargo.toml" --features section6 \
        --lib direct_ligero_model_capacities
done
```

For a model, pass a single capacity object from
[model-capacities.json](../../benchmarks/qafold/repeated_r1cs_wrap/model-capacities.json)
and a dense BVA stream in the existing logical order. Use the matching
field executable. The example derives deterministic test points locally.
The library accepts application claims. Use a fresh private output directory.

```bash
umask 077
native="$work/build/f65521/release/examples/section6"
outer="$work/build/outer/release/section6-zk"
export PARCOMM_STREAM_MASK=1 PARCOMM_STREAM_CAP=1 PARCOMM_CUT_LOG=14
export PARCOMM_OUTER_TREE_CACHE_BYTES=268435456
"$native" prove --description "$DESC" --hidden-capacity "$CAP" --input "$BVA" --output "$work/private"
RAYON_NUM_THREADS=1 "$native" verify --output "$work/private"
"$outer" prove "$work/private/public.json" "$work/private" "$work/proof.bin"
RAYON_NUM_THREADS=1 "$outer" verify "$EXPECTED_PUBLIC_JSON" "$work/proof.bin"
```

Pass `--input -` for stdin. A native `--config` override must satisfy the
fixed-capacity geometry. A fresh native run includes registration. Reuse
the validated `Model` handle for subsequent openings. Native `setup_seconds`
includes `aux_setup_seconds`. Count registration once. Exclude input loading
and claim generation when adding native prover time to wrapper prover time.
The outer verifier time includes reading and decoding the statement and
proof. Circuit compilation and ZK setup are reported separately.

## Functional measurements

[smoke.json](smoke.json) records local WSL CPU checks with four prover
threads and one independent verifier thread. Each case ran once with
two synthetic matrices (47 × 3 and 64 × 4) and a logical cover of 1,024
entries. The wider tests raise the auxiliary capacity to 512 and 1,024 slots while
keeping the small value domain. The 512-slot test uses the same claims as the previous
[recursive auxiliary opening](smoke_recursive.json). The timing comparison
is historical and system load differed. Setup includes circuit compilation
and proof-system setup, counted separately from proving and verification.

| Field | Auxiliary rows | Rows checked | Wrapper (s) | Outer proof (KiB) | Verify (s) | Prover / verifier setup (s) |
|---|---:|---|---:|---:|---:|---:|
| F65521^8 | 64 | Full | 3.49 | 720.25 | 2.22 | 3.83 / 3.05 |
| KoalaBear^4 | 64 | Full | 3.37 | 720.25 | 2.30 | 3.82 / 3.23 |
| KoalaBear^4 | 8,192 | Sampled | 10.40 | 816.64 | 6.49 | 14.40 / 12.49 |
| F65521^8 | 16,384 | Sampled | 19.56 | 870.16 | 8.66 | 18.85 / 14.84 |
| KoalaBear^4 | 16,384 | Sampled | 14.40 | 817.84 | 7.34 | 16.38 / 13.64 |

In the 512-slot check the private auxiliary opening went from 2,901,490
to 1,548,952 bytes. BLAKE3 compression calls in the wrapper went from
162,054 to 59,777. The new run used 4,916 blocks of 16 extension products
in addition to 8,072 individual extension products. Timings cover only
the wrapper and do not measure Llama workloads.
