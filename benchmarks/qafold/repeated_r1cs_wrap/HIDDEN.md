# ParComm private collection openings

Use `model_zk verify-outer` for the fixed-capacity statement. This implements
the private interface of the ParComm matrix-collection definition with
hash commitments inside the existing [joint M4 wrapper](ZK_WRAP.md).
The verifier receives only three files. It must obtain both expected
records from the application, including the pre-query model commitment.
Accepting an arbitrary statement selected by a prover would prove only
that a self-selected instance has a valid opening.

| Verifier input | Contents |
| --- | --- |
| `zk-commitment.json` | Version, field, public capacity and PCS configuration, parameter digest, salted native root C_a and ordered dimension commitment C_S |
| `zk-claims.json` | Fixed-length point and evaluation commitments C_X and C_V |
| Outer `proof.bin` | One masked proof of the complete opening relation |

The [private statement](opening_gadgets/hidden.rs) uses four independent
32-byte random salts. It binds metadata to the field, capacity, PCS
configuration, parameter digest and salted root. Each metadata commitment
hashes a distinct domain, a 32-byte context digest, a salt and a fixed-size
array with BLAKE3. The circuit recomputes the commitments from the same
hidden wires used in verification. Scalars are canonical 16-byte encodings.
Each axis is extended on the right with zeros. Missing slots have zero
dimensions, points and values. Dimension words are unsigned 64-bit little
endian. Rows and columns alternate by matrix in both arrays. Public digests
use fixed-length lowercase hex. The native prover and wrapper absorb both
canonical JSON records before drawing the batch challenge. The opening
transcript uses distinct v4 labels.

Choose bounds before seeing the private instance and reuse them across the
anonymity set. For split budget 4, `slots` is a power of two and the axis
bound is `2^dimension_log`. The BVA length `2^logical_log` is the smallest
power of two at least `256 * max_entries / 225`. Supported lengths are
2^10 to 2^37 subject to native interleaving limits. Identifying capacity
choices can disclose information about the model class. Public parameters
and local timing side channels are outside the hiding guarantee.

The [layout constraints](opening_gadgets/hidden_layout.rs) enforce a
nonempty prefix of positive shapes, both entry bounds, four intervals per
axis including empty slots, and stable ordering by descending bucket area.
The circuit derives the descriptor internally. No separate descriptor
or lookup commitment is transmitted. The [TBV check](opening_gadgets/hidden_query.rs)
computes the EO terminal projection on each fixed slot and subtracts all
physical rectangles from the full-domain padding projection. This retains
the native randomized zero-padding check, including the unoccupied suffix.
It is stricter than the paper's padded-matrix relation on intra-bucket
padding. The native monomial point convention is unchanged.

## Single outer proof

The [outer wrapper](src/outer.rs) proves the native v4 opening relation
directly. It reuses the [masked M4 and Iron Spartan backend](ZK_WRAP.md).
The control circuit links each private row used in folding to the row
authenticated against the hidden root. A fixed selector reuses pairs of
source wires across three repeated tables. Each BLAKE3 compression uses
one 64-byte block, the incoming state, chunk counter, length and flags.
Consecutive blocks share their chaining state even across batch boundaries.
The other tables check extension products and modular sums, including
subtraction with rearranged operands. The row limits are respectively
2^14, 2^14 and 2^16. No feature flag is required.

The default proof starts with `PCB3V001`, a 32-byte statement digest and an
eight-byte little-endian body length. Both parties absorb the digest
into the proof transcript. It binds the protocol domain, version, batch
limits and both canonical public records. The verifier derives its circuit
from those records and checks the complete masked proof. The Rust API
supports repeated verification for one statement with
`Statement::verifier()` and `OuterVerifier::verify()`.
The [outer arithmetic experiments](OUTER_ARITHMETIC.md) use separate
version tags and transcript domains for six optional circuit variants.
For projected wiring build with `--features outer-projected-wiring` and
select `--outer-version 5`. For paired hashes and grouped convolutions
use `--features outer-grouped-products` and pass `--outer-version 7` to
the runner and report checker. The
[masked additive FRI policy](src/additive_fri.rs) applies to every
outer version. The native QAFold opening remains private.

Build the three binaries as below. Run on Linux with GNU time, setting
`bin` to their directory. Choose a private temporary filesystem for
`TMPDIR`. Keep the metrics outside the publication directory.

```sh
python3 -B run_outer.py --bin "$bin/model_zk" --native-dir "$bin" \
  --field f65521-ext8 --description "$description" --input "$bva" \
  --hidden-capacity "$capacity" --threads 4 --output "$work/public" \
  > "$work/local-metrics.json"
RAYON_NUM_THREADS=1 "$bin/model_zk" verify-outer \
  "$trusted_prior" "$trusted_claims" "$work/public/proof.bin"
```

Use `--input -` for stdin or `--field koalabear-ext4` for signed
little-endian 16-bit words. Supply `--private-points` for an application
query. The native child exits before outer proving starts. The runner
deletes the private bundle before launching the independent verifier and
publishes the three files only on success. Its self-check uses the locally
generated statement. An external verifier must obtain trusted copies of
both public records through the application. For a previously prepared
private v4 bundle use `model_zk wrap-outer BUNDLE PRIOR EXPECTED PROOF`.

To exercise sampled Merkle rows, recursive Decide and tamper rejection
on two synthetic matrices in each field, use a fresh directory.

```sh
python3 -B test_outer.py --bin "$bin/model_zk" --native-dir "$bin" \
  --threads 4 --sampled --negative --out "$work/outer-test"
```

The local summary separates native and outer setup, input handling,
claim generation and independent verification. Total prover time sums
native commitment and opening, including hidden commitments, with outer
witness generation and proving. Independent verification includes public
file reads and proof decoding. Setup depends on the statement. Peak prover
RSS is the larger of the two sequential prover processes' peaks. The
batch limits bound operation tables. The control graph and joint PCS
still require memory that grows with the opening.

By default the outer prover releases each BaseFold Merkle tree after
committing it and rebuilds the tree from the same masked codeword when
needed for authentication. It checks the rebuilt root before opening.
Setting `PARCOMM_OUTER_TREE_CACHE_BYTES` keeps complete trees whose node
buffers fit in the remaining budget. The budget excludes temporary trees.
Set `PARCOMM_OUTER_TREE_PROFILE=1` for tree timings and
`PARCOMM_OUTER_CHIP_PROFILE=1` for table and wiring times on private stderr.
These settings leave the proof format unchanged. The optional environment
variable `PARCOMM_OUTER_MEMORY_BYTES` rejects a configuration if the
retained messages, masks and codewords alone exceed the byte budget.
An OS-level memory limit is still needed to bound the entire process.
For the four Llama cases use the [model driver](../binary_wrap/README.md#fresh-model-timing).

### Sampled outer proof check

These are single local CPU runs before the tree recomputation change,
on two synthetic matrices with 8,192
logical entries, four prover threads and one independent verifier thread.
Both proofs passed after the native bundle was deleted. Neither run
measures Llama weights or inference. The proof length includes the 48-byte
header. The verifier checks every row at the terminal level.

| Input | First round queries / rows | Hash / product / sum batches | Total prover (s) | Proof (KiB) | Independent verifier (s) | Peak prover RSS (GiB) | Setup P / V (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F65521, i8 | 420 / 1,024 | 3 / 2 / 2 | 34.38 | 2,150.16 | 6.956 | 12.62 | 13.54 / 15.74 |
| KoalaBear, i16 | 425 / 2,048 | 5 / 3 / 2 | 61.90 | 2,926.16 | 13.919 | 21.02 | 27.94 / 35.02 |

Each case rejected changes to all four commitments, a flipped proof bit,
truncation, trailing data, removal of the header and a forged header
recomputed for an altered value commitment. The last test exercises
verification beyond the frame check. The local receipts are under
`build/zk-outer-final-20261212/`.

## Build and reproduce the earlier hidden format

From this directory under Linux, use separate output directories for each run.
The second run changes the matrix count and dimensions within the same
public bounds. The third exercises sampled Merkle rows and recursive Decide.

```sh
export RUSTFLAGS="-C target-cpu=native"
work=$(mktemp -d)
export CARGO_TARGET_DIR="$work/target"
for f in f65521 koalabear; do
  cargo +1.97.1 build --release --locked --manifest-path "../../../qafold/$f/Cargo.toml" --bins
done
cargo +1.97.1 build --release --locked --bin model_zk
bin="$CARGO_TARGET_DIR/release"
python3 -B run_hidden_collection.py --bin "$bin/model_zk" --native-dir "$bin" \
  --threads 4 --negative --out "$work/hidden"
python3 -B run_hidden_collection.py --bin "$bin/model_zk" --native-dir "$bin" \
  --threads 4 --alternate --out "$work/alternate"
python3 -B run_hidden_collection.py --bin "$bin/model_zk" --native-dir "$bin" \
  --threads 4 --sampled --terminal-log 7 --out "$work/sampled"
d="$work/hidden/f65521-ext8"
RAYON_NUM_THREADS=1 "$bin/model_zk" verify-hidden \
  "$d/zk-commitment.json" "$d/zk-claims.json" "$d/wrapped/proof.bin"
```

## Using the native prover

Use the native prover with `--hidden-capacity CAPACITY.json` and
`--zk-precommit ABSOLUTE_PATH_TO_MODEL_ZK`. It invokes `commit-hidden`
before sampling points from private entropy. Applications can supply
private coordinates with `--private-points`. Use the native claim array
format with a zero placeholder value for each point. After computing the
values, the prover invokes `bind-hidden`, then constructs the private
opening. Run the following on the prover.

```sh
"$bin/model_zk" prove-hidden "$native" "$native/zk-commitment.json" \
  "$native/zk-claims.json" "$native/private-salt" "$out"
```

Keep the entire native directory private. In particular its `claims.json`,
`commitment.json`, `proof.bin`, salts and diagnostics contain sensitive
information. Publish only copies of the two `zk-*.json` records and the
outer `$out/proof.bin`. Previously published v3 statements remain public.
The proof attests to committed evaluations. An application requiring a
specific external query must authenticate its expected commitments.

The [model driver](../binary_wrap/run_fresh_model_zk.py) uses
`--hidden-capacities model-capacities.json` for the four model profiles.
Use the same flag for [local reporting](../binary_wrap/report_model_zk.py).
Share only the three files inside each case's `public/` subdirectory.
The 8B profiles reserve 512 slots for 291 matrices. The selected 8B bound
requires a 2^34 BVA. Reserving 2^33 active entries
and the worst-case splitting overhead exceeds the old 2^33 domain.
The implementation still builds the control graph in memory, and setup
depends on the public records. Model-scale feasibility is unverified.
The bounded rejection schedules and security qualifications in
[ZK_WRAP.md](ZK_WRAP.md) apply. This experimental composition has had no
independent security audit.

## Optional sparse wiring

The following switches apply to `prove-hidden` and `verify-hidden` only.
Build both parties with the same layout. The default keeps the original
copy constraints. To use the experimental layout for hidden collections:

```sh
cargo +1.97.1 build --release --locked --bin model_zk --features sparse-wiring
```

The [dispatcher](opening_gadgets/dispatch.rs) records source words in
the fixed order of the BLAKE3 and extension multiplication batches.
The [control partitioner](src/control_shards.rs) assigns the first port
of each nonconstant word to that word itself, then constrains repeated
uses, duplicated last lanes and constants explicitly. The map depends
only on the compiled graph. It is applied before packing adjacent 64-bit
words into GHASH128 elements. The joint relation still binds all ports
and links shared pairs across shards. A separate transcript domain
distinguishes the layout. Existing native commitments are unchanged.

This optimization removes redundant control wires. It retains the full
operation tables, the control graph and the outer PCS allocations.

### Bounding the integer multiplication workspace

Set `PARCOMM_M4_PRODUCT_LOG` at **build time** for both parties to cap the
number of extension products per M4 table. This setting applies only to
the sparse hidden layout. For example, to cap each table at 262,144 calls
on a model-scale run, build with

```sh
PARCOMM_M4_PRODUCT_LOG=18 cargo +1.97.1 build --release --locked --bin model_zk --features sparse-wiring
```

The limit is a public power of two determined by the verifier build. A
split adds the table size to the transcript. The two operation templates
are still built once. Each product batch has a separate masked M4 trace
and lookup. They share one joint opening and the same global port order.
In [the projection](src/collection_projection.rs), the exponent at the
start of a column advances by the full number of paired product calls
in that column. Each batch starts at its own offset within the column.
The final odd lane is duplicated once. Power-of-two padding has weight zero.

The prover releases temporary IntMul data after each table. More tables
increase the number of algebraic checks and may increase proof size.
Without the setting, all products use one table.

### Wrapping private query rows

Keep the native QAFold commitment unchanged. In the
[opening circuit](../binary_wrap/src/model_opening.rs) the same private
row supplies the canonical bytes for BLAKE3 authentication and the field
elements for the Freivalds inner product. The circuit derives the sample
indices from the private transcript after absorbing the next root or
terminal digest. It reconstructs the whole tree when every row is read.
The terminal vector and recursive Decide checks remain inside the proof.
The verifier gets neither raw QAFold rows nor paths, intermediate digests
or row projections. It uses the expected commitments described above.

The [outer channel](src/zk_iop.rs) checks that every trace and lookup
oracle has the ZK flag. Binius uses [random padding][pad] to hide opened
symbols and a [fresh interleaved mask][mask] for folding. The original
rows are hashed before this outer encoding. Adding a mask to a native row
before hashing would change its authenticated leaf. Publishing a masked
row would also require proving how the mask was fixed and removed.
This choice differs from [VEIL, Section 1](https://opencryptology.org/2026/683.pdf#page=5),
which protects queries in the encoding and wraps the algebraic transcript.

The optional hash limit counts BLAKE3 **compressions** across all
verification work, including Merkle paths, transcript and private
commitments. Both parties must use the same effective layout. For example,

```sh
PARCOMM_M4_HASH_LOG=14 PARCOMM_M4_PRODUCT_LOG=14 \
  cargo +1.97.1 build --release --locked --bin model_zk --features sparse-wiring
```

Each limit is a base-two logarithm between 1 and 30. An actual hash
split adds `QAHASH01` and the batch size to the outer transcript.
The [split schedule](src/binding.rs) preserves the original column
offsets. A single challenge sampled after all trace commitments binds
the public digests, control copies and repeated calls across every batch.
The [prover](src/collection.rs) expands one operation batch on demand
and drops the expanded table after the chip proof. It accounts for that
expansion in witness time. Control shards and compact ports still require
memory. The joint BaseFold opening also retains the committed messages,
masks, codewords and tree data. A batch limit alone cannot bound peak RSS.

[pad]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/iop/src/basefold/layout.rs#L5-L26
[mask]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/iop-prover/src/basefold/channel.rs#L166-L221

### Reusing one addition template

The optional `batch-additions` feature includes `sparse-wiring` and moves
the intercepted field additions and subtractions to a table of
canonical prime-field residues. An addition `x + y = z` uses the row
`(x, y, z)`. A subtraction `x - y = z` uses `(z, y, x)`. Extension
additions use one row per component. There is no operation selector in
the private witness. The verifier reconstructs the column order from
the fixed call graph and includes the table geometry in the transcript.
Internal arithmetic of the hash and multiplication templates stays in
those templates. Control logic, transcript sampling and other base-field
operations continue to use their original constraints.

For the local sampled fixture, the following build exercises multiple
product tables and one sum table together.

```sh
PARCOMM_M4_PRODUCT_LOG=14 cargo +1.97.1 build --release --locked --bin model_zk --features batch-additions
```

### Matrix routing

The optional `matrix-routing` feature includes `batch-additions`. It follows
the global witness and typed operations design of zkSMART, with fixed
public wiring for the padded verifier. A row of the logical selector
identifies one source word. Each operation gathers all its ports before
applying a single local template. For a type with n calls, p words per
call and b bits per word, the idealized bit-level factorization is
`(I_n ⊗ S) (B ⊗ I_b)`. B has n p rows, with one source per row.
The implementation uses M4 word constraints and hints checked by the
corresponding templates. No dense routing or Kronecker matrix is allocated.

The BLAKE3 template has 35 ports. Eight chaining words, sixteen message
words, a chunk counter, a block length and flags determine eight output
words. The circuit bounds the counter to 32 bits. A Merkle parent hashes
a 50-byte domain frame and two 32-byte children in blocks of 64 and 50
bytes, both with chunk counter zero. Messages longer than 1,024 bytes
add binary-tree compressions. Only the final root carries the ROOT flag.

The [selector](src/control_shards.rs) assigns a single ID to each distinct
ordered pair of source wires in first-use order. Pairing is required by
M4 packing. Different partners, swapped lanes and different wires with
equal runtime values cannot alias. The [joint check](src/shard_links.rs)
uses the transpose of the selector to add the separate challenge powers
of all reads. Cross-shard equalities use powers beyond the full logical
prefix. The verifier derives the mapping independently and uses a separate
statement domain. Both parties must build with matching features and limits.

The recorder stores ports by column. The prover expands each operation
batch from the compact prefix. Repeated chips reuse the constraint system
and shift keys. The verifier reuses a template when its padded instance
count also matches. Every chip still has a distinct trace commitment.
`PARCOMM_M4_SUM_LOG` sets the optional base-two limit for addition
batches (1 to 30). The default uses a single addition table.

```sh
PARCOMM_M4_HASH_LOG=14 PARCOMM_M4_PRODUCT_LOG=14 PARCOMM_M4_SUM_LOG=16 \
  cargo +1.97.1 build --release --locked --features matrix-routing --bin model_zk
```

## Local validation

Six fresh synthetic openings were generated on an i7-8700K under WSL with
four prover threads and one independent verifier thread. The driver checks
the signed matrix evaluations directly and deletes the private bundle
before launching the verifier. These are parameter opening tests, with no
Llama inference workload. The times below are single observations.

The first capacity has two slots, dimension bound 32, entry bound 900 and
BVA length 1,024. The two-matrix fixture uses 31 × 17 and 3 × 5. The
alternate fixture uses only a single 3 × 5 matrix. Under the same field
and capacity the two public record lengths and proof length agreed.

| Field | Prior bytes | Claim commitments bytes | Proof bytes, two matrices | Proof bytes, one matrix |
| --- | ---: | ---: | ---: | ---: |
| F65521^8 | 452 | 165 | 994,128 | 994,128 |
| KoalaBear^4 | 455 | 165 | 1,041,328 | 1,041,328 |

The sampled fixture uses two slots, dimension bound 128, entry bound 7,200
and BVA length 8,192. Both domains use interleave log 1, packed log 4 and
terminal log 7. The prover timer includes native commit, all four salted
commitments, serialized opening, wrapper witness generation and outer
proving. The independent verifier timer includes reading and decoding.
Input preparation, claim generation, process self-checks and setup are
excluded. Both setup columns include statement-specific construction.

| Input | Prover (s) | Proof (KiB) | Independent verifier (s) | Peak prover RSS (GiB) | Prover setup (s) | Verifier setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| i8 | 52.49 | 1,633.64 | 8.844 | 17.29 | 19.31 | 20.07 |
| i16 | 122.64 | 1,976.53 | 6.407 | 30.07 | 38.39 | 25.15 |

Concurrent compilation overlapped part of these measurements. The i16
wrapper incurred paging. The runs demonstrate functionality and do not
isolate the effect of field width. The local receipts are in
`build/zk-hidden-20261212`, `build/zk-hidden-20261212-alternate` and
`build/zk-hidden-20261212-sampled`. The first run includes ten negative
verifier tests per field. The [metadata tests](tests/hidden_commitments.rs)
also bypass the host's precheck and try different private openings against
the same circuit. The [layout tests](tests/hidden_layout.rs) compare the
fixed slots and offsets with the native layout and check malformed inputs.

### Local comparison of optional layouts

Using the same sampled fixture with 8,192 logical entries, the sparse
layout reduced explicit port copies from 1,939,890 to 664,393 for i8 and
from 2,901,264 to 950,171 for i16. The rounded control traces still used
4,194,304 and 10,485,760 elements, respectively. The limited product
configuration split 27,899 calls into two tables for i8 and 43,251 calls
into three tables for i16. With the addition option, one further table
handled 92,304 and 68,452 component sums, respectively.

| Input | Layout | Prover (s) | Proof (KiB) | Independent verifier (s) | Peak prover RSS (GiB) | Prover setup (s) | Verifier setup (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| i8 | Sparse | 53.12 | 1,633.64 | 7.734 | 17.21 | 14.73 | 20.73 |
| i8 | Sparse, up to 16,384 products per table | 39.62 | 1,874.72 | 5.044 | 15.76 | 13.19 | 12.56 |
| i8 | Same limit plus addition table | 49.54 | 1,888.34 | 6.271 | 15.86 | 17.25 | 15.01 |
| i16 | Sparse | 103.47 | 1,976.53 | 8.684 | 30.01 | 22.86 | 23.15 |
| i16 | Sparse, up to 16,384 products per table | 73.19 | 2,458.50 | 11.284 | 27.87 | 22.06 | 27.20 |
| i16 | Same limit plus addition table | 82.41 | 2,457.56 | 9.262 | 27.63 | 25.33 | 25.04 |

Each row is a single local run with fresh salts. The independent verifier
accepted every proof. Compilation overlapped some runs, and paging varied
between runs. Constructing the fixed wiring map counts as circuit setup.
Gathering witness words and computing challenge-dependent weights count
toward prover time. The local comparison is in
`build/zk-batched-sums-20261212/comparison.json`. These samples do not
establish memory feasibility or speedups on 8B or 70B models.

### Private query rows with both limits enabled

With `sparse-wiring`, both logs at 14 and the same 8,192-entry sampled
fixture, the i8 case used three BLAKE2s batches and two product batches.
The i16 case used five and three. Each proof passed independent
`verify-hidden` after removing the private native bundle. Both reached
a final round checking 256 of 256 rows.

| Input | First round sampled / encoded | Prover (s) | Proof (KiB) | Independent verifier (s) | Peak prover RSS (GiB) | Prover setup (s) | Verifier setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| i8 | 420 / 1,024 | 32.34 | 2,035.03 | 7.202 | 12.57 | 16.91 | 13.29 |
| i16 | 425 / 2,048 | 54.52 | 2,847.58 | 12.542 | 21.42 | 26.44 | 25.24 |

Local CPU, four prover threads, one verifier thread, one run per case.
Proving includes the native opening and wrapper. Input preparation,
claim generation and setup are separate. The independent verifier includes
reading the public inputs and proof. The local receipt is
`build/zk-outer-rows-20261212/sampled/summary.json`. The earlier
product-only runs used a different table materialization strategy.
These observations do not isolate the effect of hash batching.

### Matrix routing with all three limits

The same local 8,192-entry sampled fixture and 4/1 thread settings above
gave the following single runs with logs 14/14/16. The verifier accepted
each proof independently. Word counts include the four digest words.

| Input | Logical → stored port words | Hash / product / sum batches | Prover (s) | Proof (KiB) | Independent verifier (s) | Peak RSS (GiB) | Setup P / V (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| i8 | 2,216,806 → 1,876,604 | 3 / 2 / 2 | 31.22 | 2,150.11 | 4.856 | 12.57 | 13.43 / 12.77 |
| i16 | 3,106,624 → 2,700,672 | 5 / 3 / 2 | 51.63 | 2,926.11 | 9.556 | 20.95 | 25.73 / 22.93 |

The local receipt is `build/zk-matrix-routing-20261212/sampled/summary.json`.
The two runs used 36,293 and 68,064 BLAKE2s compressions, as before.
Fewer control words did not produce a comparable reduction in peak memory.
The previous configuration also handled additions differently.
