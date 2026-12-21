# Section 6 outer proof

Run `cargo bench --bench qafold` from the repository root to exercise
the complete workflow below, including independent verification timings.
Use `cargo bench --bench qafold -- all` for [all four models](../../ARTIFACT.md#3-reproduce-the-model-workloads).

The `qa-zk` alias builds the `qafold_zk` Cargo benchmark. The benchmark
and the `section6-zk` binary share one CLI. They use the same registration,
opening and verification code and the same proof format. The default
feature is `outer-section6`.

## Local end-to-end check

Run this example from the repository root on Linux or WSL. Choose
`qa8-section6` for F65521 or `qa16-section6` for KoalaBear. Use a fresh
directory for each run. Private inputs and native proof material stay
in the private directory.

```bash
set -eu
umask 077
work=$(mktemp -d)
private="$work/inner"
export RUSTFLAGS="-Ctarget-cpu=native"
export RAYON_NUM_THREADS=4
export PARCOMM_STREAM_MASK=1 PARCOMM_STREAM_CAP=1 PARCOMM_CUT_LOG=14
export PARCOMM_OUTER_TREE_CACHE_BYTES=268435456

cargo +1.97.1 qa8-section6 -- demo --output "$private"
cargo +1.97.1 qa-zk -- register \
  "$private/registration_public.json" "$private" "$work/registration.bin"
cargo +1.97.1 qa-zk -- prove \
  "$private/public.json" "$private" "$work/opening.bin"
RAYON_NUM_THREADS=1 cargo +1.97.1 qa-zk -- verify-registered \
  "$private/prior.json" "$private/registration_public.json" \
  "$work/registration.bin" "$private/expected.json" "$work/opening.bin"
```

Check `registration_verified`, `verified` and `zk` in the final JSON.
The generated `prior.json` and `expected.json` are local test fixtures.
An application must authenticate its own prior model and expected
statement. See the [trust boundary](../../qafold/section6/README.md#what-a-verifier-needs-to-trust).
Keep setup and registration separate from per-opening measurements.

## Online verification and setup

The default `outer-section6` feature requires `preprocessed-wiring`.
Registration uses `PCS6WR06` and opening uses `PCS6WJ06`. When upgrading
from v5 or earlier, reprove both frames. A joint proof alone cannot
pass either check.

The wrapper follows the computation commitment approach in
[Spartan](https://iacr.org/archive/crypto2020/12171304/12171304.pdf#page=4).
The implementation uses LogUp*, sumcheck and additive FRI for public
indices. The joint witness proof continues to use masked additive FRI.

1. During setup each party derives the wiring commitments locally from
   the fixed circuit profile. The prover keeps the compressed Shift plan
   across proofs to avoid rebuilding the control and port tiles. The
   independent verifier discards that plan, the circuit templates and the
   Spartan matrix rows and sparse index before online verification.
2. The prover replays the joint transcript to obtain the evaluation points.
   It proves the Shift wiring value and the three Spartan evaluations for
   public, precommit and private wires. The latter are batched only after
   their values and both segment query points are fixed.
3. The verifier checks the joint proof with those deferred evaluations.
   It accepts only after checking both evaluation proofs against its own
   commitments. It never rebuilds a matrix from the proof or falls back
   to evaluating the matrices directly.

Keep a `RegisteredVerifier` alive for a fixed model. It verifies registration
once and builds its opening key on the first request. Further requests
reuse this key and bind the expected commitments on every opening.
Each new CLI process repeats preprocessing. For single-process reuse,
pass several expected records and proofs to `verify-registered`.

Set `PARCOMM_VERIFY_PROFILE=1` for `joint_verify_s`, `shift_proof_verify_s`
and `matrix_proof_verify_s`. These diagnostics are included in verification.
The standalone `verify` and `verify-registration` commands report
`independent_verifier_seconds` including input and decoding. Report
`circuit_setup_seconds` and `zk_setup_seconds` separately. Index
commitments are included in the latter.

The prover can reuse the first public BaseFold round of each Shift block
and the Spartan matrix across openings under the same key. It absorbs the
current statement before sending the fixed root. Setup puts cached messages
in bit-reversed folding order once. Each proof copies the message for
in-place folding and shares the read-only codeword and Merkle data.

Each proof computes fresh lookup weights and commitments. With one looker
per table, the same pushforward supplies the product-tree leaf check and
the LogUp* commitment. Once committed, its buffer can be folded in place
by the fractional sumcheck. All index columns open at a common point.
After the claims are bound, the prover samples the usual batching challenge
and combines their values with the verifier's powers of that challenge.
It forms the corresponding selector directly in folding order from the
column weights and the common equality tensor. This path accepts only
public, unmasked rounds. The joint witness proof uses the general masked
channel.

`PARCOMM_PUBLIC_INDEX_CACHE_BYTES` bounds the retained message, codeword
and Merkle buffers across all these public rounds per key. The default is
6 GiB on 64-bit machines, or zero when `PARCOMM_OUTER_MEMORY_BYTES` is set.
Set the cache to zero to recompute all rounds. A round that does not fit is
recomputed when proving. The verifier retains no such buffers. The budget
excludes allocator overhead, temporary workspace and the private prover.
The setup log reports `public_index_cache_bytes`, `cached_index_rounds`
and `total_index_rounds`.

### Public inputs in the online verifier

Section 6 v6 bounds the native public table to 240 constants and eight
statement words. For larger literal sets, setup compiles a fixed table of
15 nonzero values at each of the 16 nibble positions of a 64-bit word.
The prover puts each original literal in a dedicated witness slot. One
XOR equation per slot reconstructs the literal from its nonzero nibbles.
The equations and all references to those slots participate in the same
authenticated Shift relation. This trades additional setup and prover
work for a bound of 128 packed field elements in the word reduction.

The verifier recomputes transposes of public values directly in the
binary field. As soon as any input depends on a hidden value, the full
transpose gadget checks the subfield bits and reconstruction. Compilation,
witness generation and replay select the same branch by wire kind.

The [Spartan matrix proof](src/spartan_matrix.rs) binds the setup layout,
live prefix length and every live public slot in order, including zeros.
An absent upper half of an MLE contributes the factor `1 - x` on the
lower half. The online verifier neither allocates nor hashes the zero
suffix. For a prefix of length L and a segment of width W, the recursion
visits at most `ceil(L / 2^i)` nonempty subtrees of width `2^i`. Summing
over the levels gives O(L + log W) field operations and O(log W) stack
space. The prover can still materialize its dense lookup tables.

With `PARCOMM_VERIFY_PROFILE=1`, `public_replay_s` and `joint_finish_s`
are parts of `joint_verify_s`. Likewise, `matrix_observe_s` and
`public_mle_s` are parts of `matrix_proof_verify_s`. The prover also
replays the joint proof to derive claims, so its logs contain a separate
pair of replay and finish timings. Do not add substeps to their totals.

### Factoring repeated Shift rows

[The Kronecker reduction](src/kronecker.rs) handles each template family
with at least 256 instances. For each operation kind, group copies by the
residues of their **absolute** row and private word offsets. The common
period fixes both low parts even when a template crosses a power-of-two
boundary. Each group then has a sparse template and a list of placements.
For example, a term at local row 3 in a copy starting at row 126 uses
low row 1 and high row 1 for a seven-bit split. Both bits of information
matter. Constants and private words have different strides.

Ports use a separate reduction. The template identifies a port by slot.
The placement resolves its full word address and segment on every call,
including calls where different slots alias. Setup resolves the placements
of repeated families from one representative per group. The prover can
reuse the resulting port tiles as described below.

[Control tiling](src/control_tiles.rs) handles repetition inside a single
circuit. For at least 32,768 residual terms, it sorts one band of up to
128 rows at a time. The upper word bits and segment identify each tile.
The dictionary compares the complete sorted list of low addresses after
removing pairs of identical references in characteristic two. A new
pattern adds one template to the local reduction. Each occurrence adds
one placement. The implementation falls back to flat authentication if
the packed sort key exceeds 64 bits or the two tables together would
require more than half the original term count. This choice depends only
on the fixed public circuit. The online verifier never builds a dictionary.

For each of the two top-level reductions the contribution at the Shift query is

```text
sum_g T(g, low) * H(g, high)
```

Here T and H are the sparse template and placement tables. A quadratic
sumcheck reduces their product to two openings at a shared group point.
The transcript binds the split, statement, original query and claim,
subtotal and setup roots. The verifier checks both openings against its
preprocessed commitments and authenticates the residual flat contribution.
No proof-provided term count or template determines the layout.

[Port tiling](src/port_tiles.rs) factors the port placement table H once
more. Each group ID consists of a block and up to seven low slot bits.
A block fixes the template run, phase, high row at that phase and upper
slot bits. A step between calls advances every row in that block by the
same multiple of 256. Within a call, group the resolved addresses by
segment and upper word bits. Intern each complete sorted sequence of
(low slot, low six word bits) pairs. Only identical sequences share a
pattern, even when multiple slots refer to one word.

The pattern table U and occurrence table V satisfy

```text
H(segment, word, row_hi, slot_lo, block)
  = sum_p U(slot_lo, word_lo, p) * V(segment, word_hi, row_hi, block, p)
```

The prover also uses this factorization to compute the parent group
evaluations. Each worker owns an output block. It evaluates the high
coordinates once per occurrence, then accumulates the contributions of
the corresponding low slots. The pattern offset table is bounded by
32 MiB. Larger dictionaries use the original streaming computation.

Each bit belongs to exactly one factor, so the identity extends to
multilinear evaluations. A second quadratic sumcheck at the parent
placement query reduces this value to two authenticated openings.
Setup binds both tables and their layout before the first challenge.
The verifier checks the child sum against the parent placement value.
The prover still streams the original placements to compute the parent
product. Fewer authenticated terms do not eliminate this scan.

The direct placement proof remains in use for fewer than 16,384 terms,
sort keys wider than 64 bits, group spans above 2^22 or 16 times the
original group count, or when the two new tables would exceed half the
original placements. Both registration and opening require new v6
proofs. Older frames are rejected. The cutoff optimizes the number of
authenticated terms. On small circuits an extra sumcheck and a second
sparse opening can increase proof bytes and verification time even when
the prover processes fewer terms.

### Scaling and limitations

The [sparse evaluation argument](src/wiring_proof.rs) works in blocks,
initially up to `2^22` addresses. Each of at most six streams independently
increases the block size to bound its block count by four times the next
power of two of the address count's bit length. Setup and proving traverse
the factored streams. A short final block uses its own power-of-two length
and digit split. The top multiplication of the digit product tree shares
the sumcheck over the terms. Two digits need only the product sumcheck
and lookup checks. A single digit uses a linear sumcheck. The verifier
authenticates each block in order and checks their sum.

Factoring does not change the underlying constraints,
the witness proof, or the separate Spartan matrix argument. A short,
irregular template can still cost more in padding and extra proofs.
`PARCOMM_OUTER_MEMORY_BYTES` checks a lower bound per phase. It excludes
the retained prover plan and does not cap peak RSS. Set
`PARCOMM_VERIFY_PROFILE=1` to log the index commitment, factor gather,
product, lookup and final opening times for each Shift block.

After preprocessing, the matrix arguments use polylogarithmic work
in the index size at fixed security parameters, plus work linear in the
live Spartan inputs. These include transcript messages, challenges and
the public values used by the constraints. They exclude the native
literal table and the internal bits of public transposes. Setup, proof
decoding and the number of openings should be reported separately.
The bound for a matrix argument alone does not establish a single
logarithm bound for the complete verifier.

Run the focused tests with

```bash
cargo +1.97.1 test --release --locked --manifest-path benchmarks/qafold_zk/Cargo.toml \
  --lib preprocessed_wiring -- --test-threads=1
```

The optional Shift component test needs only the public statements from
one model run. It uses a deterministic point, computes a reference value
before timing the prover, and discards the circuit before the single-thread
check. It does not measure the full wrapper or model prover.

```bash
PARCOMM_SHIFT_PUBLIC=/path/to/public cargo +1.97.1 test --release --locked \
  --manifest-path benchmarks/qafold_zk/Cargo.toml --lib profile_shift_on_public_circuit \
  -- --ignored --nocapture --test-threads=1
```

## Build and provenance

```bash
cargo +1.97.1 bench --locked --manifest-path benchmarks/qafold_zk/Cargo.toml \
  --bench qafold_zk --no-run
cargo +1.97.1 build --locked --release \
  --manifest-path benchmarks/qafold_zk/Cargo.toml --bin section6-zk
```

The wrapper sources, opening gadgets and test fixtures are checked in
together. The two verifier adapters `model_collection.rs` and `model_pcs.rs`
in `opening_gadgets/raw/` originated in the historical preparation step.
Cargo now builds them directly against the [Binius64 snapshot](../../third_party/binius64/README.md).
The shape and Ligero gadgets share their layout definitions with the
[native code](../../qafold/section6/README.md).

The model driver selects the public [capacity profiles](model-capacities.json)
before loading a witness. See [the evaluation guide](../../ARTIFACT.md)
for the four cases and the application records required by the verifier.

### Inspect a public profile

To count the verifier inputs without a model witness, point
`PARCOMM_LAYOUT_PUBLIC` at the public directory containing `public.json`
and `registration_public.json`. This compiles both layouts without
proving or verifying any opening. The reported `live` count is the number
of field elements absorbed for the public vector. It includes the
`constants`, `inout` and `derived` slots. The `padded` count is the
logical domain size, and `bound` counts native literals checked through
the authenticated constraints. Report these counts separately from elapsed time.

```bash
PARCOMM_LAYOUT_PUBLIC=/path/to/public cargo +1.97.1 test --release --locked \
  --manifest-path benchmarks/qafold_zk/Cargo.toml --lib profile_public_layout \
  -- --ignored --nocapture --test-threads=1
```

### Replay a saved public joint proof

The ignored regression test accepts v6 archives
with both public statements and both proof files. It checks each frame's
length and statement digest, extracts its masked joint proof, and
regenerates the Shift and Spartan arguments using the current keys.
It also checks that each regenerated body matches the archived
bytes exactly. It discards the prover plan and matrices before checking
the entire body on a one-thread pool.
`online_s` is the in-memory check. File I/O, frame decoding, setup, and
the prover's reference evaluation and regeneration are separate.
This benchmark does not regenerate the masked joint proof or require
model weights. Older joint proofs use a different circuit and cannot be replayed.

```bash
RAYON_NUM_THREADS=10 PARCOMM_VERIFY_PROFILE=1 PARCOMM_REPLAY_PUBLIC=/path/to/archive/public \
  cargo +1.97.1 test --release --locked --manifest-path benchmarks/qafold_zk/Cargo.toml \
  --lib profile_public_replay -- --ignored --nocapture --test-threads=1
```

To compare proof bytes, set `PARCOMM_REPLAY_OUTPUT` to a fresh directory.
The two `.body` files contain test bodies bound to the archived statements.
They cannot be submitted as current-format application proofs.
