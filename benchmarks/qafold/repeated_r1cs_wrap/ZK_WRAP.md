# Batched ZK wrapping of QAFold checks

The [collection wrapper](src/collection.rs) verifies a full ParComm
opening under a previously published commitment. Use [v4](HIDDEN.md) for
private metadata. The v3 compatibility interface exposes the exact shapes,
points and evaluations. Collection tests use fresh synthetic matrices.
The archived Llama path benchmarks below cover one component only.
This experimental composition has no independent security audit.

## Choice of recursion boundary

| Approach | What the wrapper checks | Cost implication for this workload |
| --- | --- | --- |
| [Plonky3 recursion](https://plonky3.github.io/Plonky3-recursion/advanced_topics/scaling.html) | Fixed leaves, pairwise proof aggregation | Depth-first execution limits live children. A binary tree with L leaves still needs L−1 merges. |
| [Ziren, §3](https://www.zkm.io/whitepaper/ziren) | Compress shard proofs, shrink, then wrap the resulting verifier for the target application | Keeps the final wrapper independent of the initial number of shards. Compression alone does not guarantee privacy. |
| [Flock](https://opencryptology.org/2026/1329) and [Mikros](https://opencryptology.org/2026/2646) | Reuse a relation over multiple witness columns. Flock includes inter-instance I/O, and Mikros amortizes wiring across instances with algebraic packing. | Pay for one template and explicitly constrain the links. The witness still grows with batch size. |
| [SmallWood+, 2026/2880](https://opencryptology.org/2026/2880) | Wrap the verifier of a sum-check protocol, with hiding for the required witness queries | This motivates composing the algebraic verifier directly with a ZK layer. |

The implementation uses [Binius64](https://github.com/binius-zk/binius64/blob/main/ARCHITECTURE.md)
at `487127b4af96f5d0c0bf2c960fcd0c706ef13b11`. M4 evaluates one word
circuit over a wire-major witness table. Iron Spartan proves the M4
verifier's algebraic checks in GF(2^128). A masked BaseFold opening checks
both layers together. This is IOP composition. It avoids generating a
separate non-hiding M4 proof and then replaying that proof's BaseFold
authentication in another circuit.

[zk_iop.rs](src/zk_iop.rs) uses the joint ZK oracle schedule and checks
masking on the precommit, every M4 trace, each integer lookup, the
private witness and the mask oracle. It uses the upstream wrapped channels for blinding messages and
query targets, explicitly verifies the public wiring claim and rejects
trailing transcript data. The revision includes the upstream
[query-target fix](https://github.com/binius-zk/binius64/pull/2526),
[FRI change](https://github.com/binius-zk/binius64/pull/2530) and
[encoding check](https://github.com/binius-zk/binius64/pull/2541).
The security parameter for the BaseFold queries is the upstream default.
The numbers below measure correctness and cost, and do not establish a
security level for the composition.

## End-to-end v3 collection

The native CPU prover receives `--zk-precommit /absolute/path/to/model_zk`.
It commits the BVA, calls the wrapper's commit command with the native root
and publishes the field identifier, parameters, ordered shapes and a
domain-separated BLAKE3 digest of the root with a fresh 32-byte salt.
The benchmark derives points from that complete public record. A verifier
must take the entire expected public record and ordered claims from the
application. Control of the expected statement must stay with the verifier.

[model_zk](src/bin/model_zk.rs) uses the earlier v3
[collection verifier](../binary_wrap/src/model_collection.rs) and
[native opening checks](../binary_wrap/src/model_pcs.rs). The pinned
[gadget adapter](opening_gadgets/build.rs) updates witness initialization
and captures the operation ports before compiling the control circuit.
The verifier reconstructs parameters, checks the public dimensions and
canonical claims, and compiles the same relation independently. It never
loads a constraint system or a verification key from the prover.

| Stage | Enforced by the proof |
| --- | --- |
| Commitment | The secret root and salt produce the expected digest. |
| Conversion | Reconstruct the bucket layout, TBV and padding terms from the shapes, claims and Fiat–Shamir challenges. |
| Packed EO | Check the private cross terms and binary rounds, the terminal query and scaling into the interleaved PCS claim. |
| QAFold | Bind the interleaved lane projection, column EO and row sumcheck to the native root. Verify the sampled rows or complete tree, folding and terminal vector. |
| Decide | Check pending generator claims and code switches against the regenerated setup. |

The public configuration, shapes, points and evaluation values remain
visible. The opening proof does not hide information already disclosed by
those claims. Its private witness includes the native proof, secret root,
salt, EO responses and sampled values and paths. A public archive cannot be
made confidential retroactively. This relation proves parameter openings
and makes no claim about running a model on an input.

### Binding private operations

[Dispatch](opening_gadgets/dispatch.rs) builds one repeated BLAKE3
compression table and one repeated extension multiplication table. Each
compression has 35 word columns including all inputs and outputs. Each
product has three times the extension degree in columns. The multiplication
circuit range-checks canonical limbs and evaluates the product modulo the
inner prime and extension polynomial. The untrusted hints compute witness
values only. Every input and every output is copied under an equality
constraint into a hidden control column. A column with an odd call count
repeats the last call to complete its final pair. Remaining power-of-two
padding has zero projection weight.

The [control partition](src/control_shards.rs) preserves complete
constraints and remaps pairs of adjacent words when Binius wiring indices
would exceed 63 bits. It does not restart the native transcript or make
intermediate outputs public. The control compiler still builds the
control graph in memory. The prover uses on-demand NTT twiddles and releases
the control circuits before the M4 reductions.

The verifier absorbs the ordered operation geometry, the public commitment
digest and a domain-separated hash of the complete public record and
claims. After all trace commitments, it checks one linear query across
those same oracles. Adjacent 64-bit words pack into the two halves of a
binary-field element. The first two powers of a sampled x bind the digest.
Each [paired port](src/collection_projection.rs) contributes the same
power on the control side and operation side, so equal words cancel.
When two shards read the same pair, [additional powers](src/shard_links.rs)
link consecutive copies, including private intermediates. Only one copy
of a shared port receives the port weight. With D distinct powers
starting at zero, a fixed incorrect assignment passes this extra check
with probability at most (D−1)/2^128 for uniform x. This bound covers
only the link check. The pinned BaseFold query setting is 96 bits.
The native benchmark uses query_rf_bits=100. Neither parameter establishes
a security level for the composition.

The inherited circuits bound field challenge rejection to eight candidates
and index rejection to two candidates per non-power-of-two draw. Rare
valid native transcripts outside that subset fail closed. No retries are
performed. The circuit includes statement-specific constants, so changing
the claims may require recompilation and new setup. Report both the
post-setup cost and the cost including compilation for a fresh query.

### Fresh collection measurements

These are synthetic integration runs on the local i7-8700K under WSL.
Both runs use two signed matrices of sizes 127 × 49 and 3 × 5, sixteen
buckets, 6,287 entries including bucket padding, and a logical length of
8,192. Each field ran once with four prover threads and one independent
verifier thread. The process retained the original v3 parameters for this
test, with interleave log 1, packed log 4 and terminal log 6.

| Input | Prover (s) | Proof (KiB) | Independent verifier (s) | Peak RSS (GiB) | Prover setup (s) | Verifier setup (s) | Verifier with setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| i8, F65521^8 | 44.037 | 1,758.02 | 6.781 | 17.72 | 17.656 | 16.557 | 23.338 |
| i16, KoalaBear^4 | 103.153 | 1,983.81 | 6.878 | 30.55 | 27.413 | 23.882 | 30.760 |

Prover time includes native commitment, salted precommitment, serialized
native opening, witness generation and outer proving. Setup includes
circuit construction and preparation of the proving or verifying system.
Input loading, claim generation, self-verification and the final output
write are outside the prover timer. Independent verification includes
reading the public inputs and proof. Peak RSS covers the entire processes.
The i16 run incurred paging on the 31 GiB WSL host. Comparing these runs
does not isolate arithmetic width.

| Input | Opening draws / encoded rows, top first | Decide levels | BLAKE2s compressions | Extension products | Control shards |
| --- | --- | ---: | ---: | ---: | ---: |
| i8 | 420/1024, 416/512, 256/256, 128/128 | 3 | 38,910 | 26,776 | 5 |
| i16 | 425/2048, 421/1024, 417/512, 256/256, 128/128 | 4 | 70,655 | 42,128 | 6 |

The two tables pad to powers of two independently. For i16, 70,655
compressions require 131,072 hash instances with this layout. The
remaining memory cost is substantial. For these sizes the final ZK proof
is larger than the private native opening. The measurements and public
receipts are in `build/zk-collection-sharded-20261212`.

### Reproduce the collection test

From this directory, use a Linux filesystem for build outputs. Keep the
wrapper build separate from the older binary with the same executable name.

```sh
export RUSTFLAGS="-C target-cpu=native"
work=$(mktemp -d)
export CARGO_TARGET_DIR="$work/target"
for f in f65521 koalabear; do
  cargo +1.97.1 build --release --locked --manifest-path "../../../qafold/$f/Cargo.toml" --bins
done
cargo +1.97.1 build --release --locked --bin model_zk
bin="$CARGO_TARGET_DIR/release"
python3 -B run_collection_wrap.py --bin "$bin/model_zk" --native-dir "$bin" \
  --threads 4 --sampled --packed-log 4 --terminal-log 6 --out "$work/collection"
d="$work/collection/f65521-ext8"
RAYON_NUM_THREADS=1 "$bin/model_zk" verify "$d/commitment.json" "$d/claims.json" "$d/wrapped/proof.bin"
```

The driver recomputes both matrix evaluations directly and checks the
precommitment and point derivation. It deletes the temporary private
native bundle before running the independent verifier. It tests changes to
the digest, point, value and proof, removal of a claim and trailing proof
bytes. [Additional tests](src/collection_splice.rs) generate fresh proofs
after swapping complete valid hash calls, swapping valid products, or
substituting a different locally valid private pair between shards.
The original [fresh model driver](../binary_wrap/run_fresh_model_zk.py)
accepts this binary via `--model-zk`. To reproduce legacy v3 behavior
select `--public-metadata`. Model-scale capacity still needs
measurement.

## Complete single-level PCS openings

[wrap-openings](src/pcs_batch.rs) uses the native `ShortQaFoldPC`
with two message rows, two extension columns and four encoded rows.
One opening covers 32 base coefficients over F65521 or 16 over KoalaBear.
The commitments are independent. The commit command publishes a digest
of each native root and a fresh secret 32-byte salt. The prove command
checks those digests before opening at fresh random benchmark points.
The verifier must obtain the prior commitments and expected evaluations
from its application. An application needing unpredictable queries must
choose or derive the points itself.

The [gadget adapter](opening_gadgets/lib.rs) shares the earlier
[verifier equations](../binary_wrap/src/circuit.rs) while using the new
Binius dependency. Each instance checks canonical residues, the full
codeword tree, the salted root, the native transcript, the Freivalds
combination, both LiteBullet reductions and the terminal evaluation.
The scalar sampler accepts only the native attempt-zero subset and does
not retry. The hash, integer multiplication and reduction gates of one
opening are reused for all instances in the batch.

M4 commits even its inout columns as hidden words. The verifier therefore
uses [an extra query](src/binding.rs) on that same trace. It packs adjacent
instances into the two 64-bit halves of each binary-field element. For
pair i and public column k it assigns weight x^i y^k after the trace
commitment. It reconstructs the target from the independently supplied
ordered commitments, points and values. All other columns have zero
weight. An altered public word changes the polynomial even if the
prover regenerates the transcript.

| Field | Openings per proof | Wrap prover (s) | Per opening (ms) | Proof (KiB) | Verify (s) | Peak RSS (GiB) | P setup (s) | V setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F65521^8 | 4 | 1.052 | 263.1 | 578.109 | 0.518 | 1.02 | 1.430 | 1.307 |
| F65521^8 | 16 | 2.086 | 130.4 | 667.516 | 0.438 | 1.48 | 1.476 | 1.270 |
| KoalaBear^4 | 4 | 0.988 | 247.0 | 540.219 | 0.368 | 0.65 | 0.894 | 0.736 |
| KoalaBear^4 | 16 | 1.244 | 77.8 | 621.625 | 0.503 | 0.86 | 0.901 | 0.712 |

At four times the batch size, proof bytes grew 15.5% and 15.1% for the
two fields. The time per opening fell by factors of 2.02 and 3.18 in
these individual runs. The batch contains a complete witness per opening.
The v3 collection path above batches primitive operations within one verifier.

## Archived model paths

[export_paths.py](export_paths.py) checks the archive manifest and hashes,
replays the transcript through the first row selection and authenticates
the exported paths. The ZK statement is membership of secret 2,048-byte
rows at specified public positions under an expected salted root.
One fresh salt is used for each root. This commitment is created after
the archived opening, so the benchmark does not prove pre-query binding
to the archived model. Positions, depths and counts remain public.
The diagnostic raw-root mode also makes the root public.

[The path template](src/path_step.rs) checks two sequential BLAKE3 blocks
and a conditional subtree merge. The upper halves of the linked words
carry the completed left subtree until the next merge. A path occupies 48 steps including 17 leaf steps,
up to 29 parents, two steps binding the salted commitment and any required
identity steps. The last odd path is duplicated for packing. Only then
is the number of instances rounded up to a power of two. The unused
power-of-two tail has zero projection weight. Its honest identity padding
carries no semantics and must be excluded from any future interaction table.

[The path projection](src/projection.rs) commits the trace before drawing
x, y and z. For pair i, step j and digest word k it weights the input by
z^i x^j y^k and the output by z^i x^(j+1) y^k. Adjacent states cancel in
characteristic two. The verifier supplies the IV and final commitment and
the schedule's mode, direction and offset using powers 8 through 10 of y.
Each mismatch has a distinct coefficient. The two paths in a pair occupy
disjoint halves of a field element. For a fixed invalid trace the additional
polynomial identity error is at most (48 + 10 + pairs − 1) / 2^128 under
uniform independent challenges, before accounting for Fiat–Shamir and the
rest of the proof system.

| Archive | Paths | Depth | Active compressions | Wrap prover (s) | Proof (KiB) | Verify (s) | Peak RSS (GiB) | P setup (s) | V setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8B 8-bit | 482 | 24 | 40,970 | 18.022 | 749.469 | 0.411 | 10.39 | 0.655 | 0.305 |
| 8B 16-bit | 491 | 25 | 42,717 | 19.722 | 749.469 | 0.459 | 10.39 | 0.680 | 0.346 |
| 70B 8-bit | 502 | 28 | 46,686 | 20.060 | 749.469 | 0.365 | 10.39 | 0.742 | 0.293 |
| 70B 16-bit | 513 | 29 | 48,735 | 19.234 | 749.469 | 0.403 | 10.39 | 0.710 | 0.369 |

Each batch pads to 32,768 instances of the same 751-AND and 364-linear
template. All four use 17,039,360 trace elements and 524,288 padded outer
multiplication constraints. At 683 paths the step count would cross this
padding boundary. The constant proof size in these runs does not imply
constant memory or cost in general. The M4 reduction and binding query
account for 76–78% of the measured path prover time.

The collection path now binds those checks to the rest of the opening
relation. The archived membership and single-level PCS measurements
cannot be added to estimate a complete model run.

## Reproduction and validation

One local WSL CPU run per configuration on an Intel Core i7-8700K with
four Rayon prover threads and one verifier thread. The wrapper timer
includes witness construction, M4, the binding query, Iron Spartan and
the joint opening. Setup, native fixture generation, input extraction,
input file decoding, self-verification and proof writes are separate.
The independent timer includes public statement and proof I/O. Proof
sizes exclude the public statement. GNU time measures peak RSS of the
whole proving process including setup and self-verification.

Run from this directory with Rust 1.97.1, Python 3 and GNU time. The native
opening benchmark needs the adjacent `binary_wrap` gadgets and the
repository's QAFold sources. Only the paths benchmark needs the existing
local `qafold/brakefold_refresh_four_20261128/evidence` archive.

```sh
export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}"
export RAYON_NUM_THREADS=4
cargo +1.97.1 test --locked --release --all-targets
cargo +1.97.1 build --locked --release --bins
bin="$CARGO_TARGET_DIR/release"
work=$(mktemp -d)
for n in 4 16; do
  python3 -B run_opening_wrap.py --count "$n" --bin "$bin/wrap-openings" --out "$work/open-$n"
done
python3 -B run_path_wrap.py --bin "$bin/parcomm-repeated-r1cs-wrap" --out "$work/paths"
```

Each runner removes the temporary private inputs before independent
verification. Check a saved proof using just the expected public inputs
and the proof file.

```sh
export RAYON_NUM_THREADS=1
d="$work/open-16/f65521-ext8"
"$bin/wrap-openings" verify "$d/prior.json" "$d/public/evaluations.json" "$d/public/proof.bin"
d="$work/paths/70b16"
"$bin/parcomm-repeated-r1cs-wrap" verify-paths "$d/public.json" "$d/path.proof"
```

Seven negative checks per receipt cover commitment, order, omission,
proof mutation and trailing data, plus either point and value or index
and depth. Unit tests also construct fresh proofs against a substituted
public column and against locally valid hash steps spliced across paths.
The archived runs are in `build/zk-openings-20261212`,
`build/zk-openings-16-20261212` and `build/zk-paths-20261212`. These
local directories include the measured source, SHA-256 manifest, public
inputs, proofs, logs and resource reports. The final verifier also accepts
the saved proofs after extraction of the shared gadget adapter.
