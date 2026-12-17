# Whole-matrix interleaved QAFold

The F65521 and KoalaBear ParComm frontends now default to protocol version 3:
one interleaved matrix for the complete padded BVA, one persistent row-Merkle
root, and one native QAFold opening with complete recursive Decide. There is
no independent chunk commitment, folded commitment, or cross-root binding
argument in this path. The old version-2 implementation remains available.

## Matrix and opening

Pack adjacent base-field values into extension-field lanes, then arrange the
whole packed table into 128 column-major columns. Apply the Boolean-to-monomial
transform independently along the row axis of each column. If the resulting
coefficient matrix is `M`, the encoded matrix is `E = G M`, using the same QA
generator for every column. One Merkle tree authenticates complete rows of `E`.
The column axis is deliberately **not** Mobius-transformed.

The wrapper retains the conjugate-evaluation argument for authenticating the
original base-field Boolean MLE. A Laurent Packed EO over the column axis
reduces its equality weights to geometric monomial weights
`(1, eta^-1, eta^-2, ...)`. The remaining row sumcheck produces the native row
point. The column coordinates are the MSB-first powers
`(eta^(-2^(column_log-1)), ..., eta^-1)`.

The native opening at this combined point is checked against the **original
global root**. It authenticates the column reduction through the native
interleaved opening, rather than by committing to a separate folded matrix.
The separate Decide path remains available. The private v10 model profile
already uses two merged code switches. Both paths use the same signed input
optimizations and keep their respective transcript formats.

## Signed input and padding

The prover stores signed i8 or i16 values up to the end of the BVA input.
It uses the slice length to skip trailing padding, zero-fills the final partial
element, and authenticates every row at the full public width. The specialized
128-column BLAKE3 path processes multiple rows with AVX2 or AVX-512 when
available. The generic path handles other layouts and unsupported CPUs.

Projection, reconstruction and the top Freivalds fold process 1,024 rows at
a time across the active columns. They accumulate signed products in i64
lanes before reduction, avoiding a full column of temporary extension values.
Packed EO generates the folded TBV weights on demand and compacts only the
active witness. Even after it reaches one element, the prover still absorbs
all remaining rounds required by the public capacity.

No prefix length is added to the proof. Execution time and memory use can
depend on the prefix and input data. This optimization assumes a local prover
whose resource use is private. See the [native comparison](../../benchmarks/qafold/active_prefix/README.md)
for the tested configurations and proof equality checks.

## Bounded storage

Commitment encodes up to eight columns per row-major batch and incrementally
hashes all rows. Butterfly ranges within a batch share worker scheduling; there
are no independent column task pools. Every WHT round still returns canonical
field elements, using SIMD conditional correction without division.
Within a worker, two WHT or Mobius rounds share four SIMD register ranges;
intermediate values are reduced after every round and remain canonical. This
reduces loads, stores and kernel dispatches without widening the representation,
changing the global matrix or retaining codewords across protocol phases.
It retains the row Merkle tree, not the complete expanded witness or encoded
matrix. Opening reconstructs coefficient columns, builds the native Freivalds
fold, and re-encodes columns to obtain authenticated queried rows. Recursive
levels reuse the existing dense native implementation at their reduced size.

`--cache-mode cached` retains only the global Merkle tree and compact input.
`--cache-mode recompute` discards that tree after commitment and rebuilds it
online before opening; this extra work is included in prover time. Both produce
identical commitments and proof bytes. No scratch codeword files are required.

For an interleaved commitment, add `--native-tree-cache-mib N` to
`--cache-mode cached` to retain only the highest complete levels that fit in
N MiB of digests. Zero releases the tree. During opening the prover re-encodes
active columns, gathers the rows in each requested subtree once, checks the
subtree root against the retained level, and appends the upper path. It
preserves the sampled row order and hashes the complete canonical row, including
all padded columns. If a subtree spans more than 256 rows or the extra row
gather would exceed 64 MiB, opening uses the streamed recomputation path.
The budget controls digests retained **between** stages. Creating the original
tree, encoding batches and constructing the proof still require workspace.

The prepared v10 `run_outer.py` defaults to 1024 MiB of native digests.
`--native-tree-cache-mib 0` selects the previous native recomputation policy.
The existing `--tree-cache-mib` controls the outer FRI prover independently.
At 128 columns, the v10 public capacities imply the following maximum row
gathers before deduplicating subtrees. These are allocation bounds.

| Model | Encoded rows | Top queries | Rows per retained node | Gather (MiB) |
|---|---:|---:|---:|---:|
| 8B 8-bit | 2^25 | 487 | 2 | 1.91 |
| 8B 16-bit | 2^26 | 496 | 4 | 3.88 |
| 70B 8-bit | 2^28 | 502 | 16 | 15.69 |
| 70B 16-bit | 2^29 | 513 | 32 | 32.07 |

`--cache-mode full-recompute` uses a complete row-major codeword workspace
during each encoding. The row-axis Mobius transform and WHT process all columns
together; a butterfly combines two row ranges without mixing columns. After
encoding, contiguous complete rows are hashed with the same canonical BLAKE3
framing, then their hashes form the single Merkle tree. The codeword is released
after row hashing, and the tree is released before commitment returns. Opening
reconstructs both, copies only its selected rows, and releases the workspace
again. This mode **retains the opening re-encoding cost**; it reduces column-wise
scheduling and incremental row-hash overhead, not the number of encoding passes.

For the 8B layout, the codeword workspace alone is 32 GiB (F65521, 8-bit) or
64 GiB (KoalaBear, 16-bit). Compact input, parameters, leaves, EO and opening
buffers are additional; these sizes are not measured Peak RSS. Use this mode
explicitly when memory permits. The existing `cached` and `recompute` modes
keep their bounded eight-column workspace. `full-recompute` requires the interleaved
layout; it does not change the statement, transcript, proof format or verifier.

At eight columns per batch, the 8B codeword work buffer is 2 GiB (F65521) or
4 GiB (KoalaBear), plus row-hash states, input and other protocol buffers. The
corresponding 70B work buffers are 32 GiB and 64 GiB. These are allocation sizes,
not measured Peak RSS. Batches reuse the same allocation.

The row-hash states and Merkle tree still consume memory proportional to the
number of encoded rows. This is not a constant-memory implementation. With 128
columns, the largest per-column table has the same number of base entries as
the former `2^30` chunk, preserving the delayed-reduction accumulator bounds.

| Model layout | Logical base entries | Columns | Packed message rows (8-bit) | Packed message rows (16-bit) | Persistent roots |
|---|---:|---:|---:|---:|---:|
| 8B | 2^33 | 128 | 2^23 | 2^24 | 1 |
| 70B | 2^37 | 128 | 2^27 | 2^28 | 1 |

These are layout dimensions, not measured model memory or timing results.
The supported full input range reaches `2^37`. Smaller interleave widths must
respect the per-column accumulator bound; invalid choices fail before setup.

## Usage and compatibility

For either frontend:

```sh
target/release/parcomm-qafold demo --output NEW_DIRECTORY --threads 4 --interleave-log 7 --cache-mode recompute
target/release/parcomm-qafold verify --output NEW_DIRECTORY --threads 1
```

Use the binary name `parcomm-qafold-koalabear-8b` for the KoalaBear frontend.
The repository runner also accepts `--interleave-log 7`, which is its default.
`--interleave-log 0 --chunk-log 30` explicitly selects the historical chunked
path. `chunk_log` is ignored by the global layout. Old JSON configurations
without `interleave_log` continue to select version 2 and preserve their
transcript encoding. New commitments use version 3 and the `QAINTLV1` opening
wire format; layout/version/parameter mismatches are rejected.

## Validation and measurement boundary

Evidence is in `validation/qafold-interleaved-20261112/` at repository root.
Both field backends test:

- Streamed and dense native commits produce the same root and byte-identical
  opening/Decide proofs, including AllRows and Partial query paths.
- Whole-matrix claims match a direct Boolean-MLE oracle, including 0/1 points.
- Cached-tree and recomputed-tree paths produce identical proofs.
- Wrong roots, points, values, transcript contexts, sources, malformed wires,
  extra roots and altered protocol versions are rejected.
- Full ParComm proofs use one root/opening and zero cross-root binding work.
- Independent CLI verifier processes accept the saved proof bundles without
  model inputs or prover caches. Existing native and frontend tests also pass.

`examples/interleaved_compare.rs` is a small `2^22`-entry comparison, with
deterministic SplitMix64-index input, four prover threads and one verifier
thread. Each layout/field configuration runs once. These are synthetic local
measurements, **not** 8B/70B server measurements. The earlier F65521 synthetic
record used a periodic input that produced identical chunks; it is retained
separately and must not be treated as a representative model comparison.

Setup and claim generation remain outside commit-plus-open prover time; verifier
setup is separate. Historical model result logs are unchanged. The global
layout's actual 8B/70B prover time, proof size and Peak RSS require new server
runs; removal of the binding argument alone does not establish faster proving.
