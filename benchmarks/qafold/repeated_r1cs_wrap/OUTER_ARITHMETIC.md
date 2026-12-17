# Reducing the cost of the private ParComm wrapper

The native statement remains the [hidden v4 opening](HIDDEN.md). Each
outer protocol below checks the same commitments, query sampling, hash
paths, field operations and padding. Binius64 represents integer operations
on 64-bit words. The [outer proof](src/zk_iop.rs) uses `Ghash128b` in
GF(2^128), masked M4, Iron Spartan and one joint PCS opening. Native
residues still require modular arithmetic. Binary field multiplication
alone would change their meaning.

| Outer version | Cargo feature | Change from the previous version |
| --- | --- | --- |
| 1 | default | Original repeated hash, extension product and modular sum tables |
| 2 | `outer-folded-products` | Fold high coefficients before reducing each output limb |
| 3 | `outer-dot-blocks` | Route 128- and 256-term inner products through 16-term blocks |
| 4 | `outer-shared-projections` | Share tensor factors across a slot's 16 rectangles and precompute offset windows |
| 5 | `outer-projected-wiring` | Include a fresh bit with each paired source, bind both projected tables to a single masked value, and bind the outer FRI policy |
| 6 | `outer-paired-operations` | Check two BLAKE3 compressions per row and verify bounded quotients for extension products and dot blocks |
| 7 | `outer-grouped-products` | Accumulate products together before extracting convolution coefficients |

Build the prover and verifier with the same version. The
[wire format](src/outer.rs) has a distinct header `PCB3V001` through
`PCB3V007` and a separate transcript domain for each outer circuit. The
digest also binds the batch limits and both expected public records.
Use the matching `--outer-version` with the Python runners and report
checker. Legacy BLAKE2s proofs require the matching historical verifier. These experimental
circuits have no independent security audit.

## Masked additive FRI

The pinned Binius64 revision `487127b4af96f5d0c0bf2c960fcd0c706ef13b11`
already implements additive FRI under its BaseFold MLE compiler. It uses a
binary Gao–Mateer subspace and an additive NTT over GF(2^128).
[The outer policy](src/additive_fri.rs) enforces the following invariants
on the schedule reconstructed by each verifier.

* Every oracle must use the hiding channel. Each committed round has 232
  fresh field pads outside the payloads. Binius reverses the commitment
  coordinates so the pad occupies the low-degree basis positions.
* Each round encodes the entire padded message and a fresh, equal-length
  blinding column. These fold together before combining oracles.
  The [prover's memory policy](src/outer_merkle.rs) rebuilds uncached
  Merkle trees from their original masked codewords without resampling.
* The rate is 1/2. The 232 queries come from the library's 96-bit FRI
  query-phase target. This parameter alone gives no end-to-end security
  estimate. The native QAFold query budget is separate.

Starting at v5, the transcript also absorbs the PCS policy tag, log inverse rate and
query count. Both prover and independent verifier record those parameters.
The runners reject mismatched receipts. Earlier transcripts keep their
original encoding. The direct PCS test opens an identical witness twice,
checks that the initial roots differ, verifies both openings and rejects
an altered evaluation.

## How v5 and later versions bind the private wiring

The public gather maps each pair of operation ports to a source pair.
The [dispatcher](opening_gadgets/dispatch.rs) samples a fresh bit for
each distinct source pair and copies the augmented words to all uses.
The top bit of the high word carries the mask. The low word also has
its high bit clear so both lanes use the same operation template.
Real limbs occupy at most 32 bits. The measured overhead therefore
depends on the padded M4 layout and need not be 1/127.

There are 128 extra zero-payload sources with distinct single-use
masks. They occupy the first powers of z. The two sides refer to the
same committed auxiliary prefix. After all traces are bound, both
parties take the first of three challenges outside GF(2^64) and reject
if none qualifies. For fixed admissible z the first 128 powers form a
binary basis. Only the joint 16-byte projection y leaves the wrapper.
The prover writes it at the start of the proof body for framing and
both transcripts absorb it after deriving z, before sampling alpha.

Let A be the auxiliary contribution, W the operation contribution, P the
source contribution after scattering through the transpose of the gather,
and D the residual of the digest and cross-shard constraints. The
[joint relation](src/zk_iop.rs) checks

    (A + W + y) + alpha (A + P + y) + alpha^2 D = 0.

The verifier recomputes the public digest target from its own statement.
For fixed z and y with a nonzero residual vector, the extra batching
error is at most 2/2^128 under a uniform alpha. The projection and the
digest and shard checks also have their own polynomial error terms.
The explicit 128-by-128 transpose and seven basis folds are a test
reference for [the four-lane Horner contraction](src/packed_projection.rs).
The prover reads the paired words directly and uses only public indices.

This adaptation links the existing M4 operation ports. It uses their
actual trace commitments for both operation checks and wiring. It
does not implement a separate Mikros commitment to a transposed table.
M4 internal wires and the remaining messages use the pinned Binius
ZK channels, precommitted message pads and Iron Spartan. The
[affine pad and terminal sumcheck routines](src/veil_pads.rs) are
separate algebraic tests. They do not implement a standalone VEIL SNARK.

## Why fewer constraints suffice

* [Coefficient folding](../binary_wrap/src/field.rs) computes the integer
  convolution in the original polynomial basis. Multiply high coefficients
  by 17 for F65521 or 3 for KoalaBear using a shift and an addition. For
  KoalaBear split each product at bit 31 and use the congruence
  `2^31 = 2^24 - 1 mod p`. For F65521 pack adjacent coefficients at
  radix 2^33 so the two middle products never carry into the next digit.
  Limit each accumulation by the worst output weight
  `1 + (degree - 1) * nonresidue`, including space for a prior residue.
  Every input is range checked. Equality to the reduced full output word
  enforces the canonical output encoding.
* [Dot blocks](opening_gadgets/field.rs) take 16 pairs of operands and
  expose one extension output to the private control circuit. Each table
  holds at most 1,024 blocks. The [binding check](src/binding.rs) links
  ordered operand and result wires to the same control witness as other
  tables. The prover's hint supplies values, and the repeated table checks
  them. Count arithmetic products as `extension_products + 16 * dot_blocks`.
  Batching removes intermediate reductions and sum rows while preserving
  all 16 multiplications.
* [Shared projections](opening_gadgets/hidden_query.rs) rely on the
  [constrained layout](opening_gadgets/hidden_layout.rs). The first
  three widths are distinct descending powers of two when present.
  Their running product of selected coordinates gives the monomial at
  the next interval start. An absent interval contributes zero. Each
  slot computes one set of column prefix products and four sets of row
  prefix products shifted by the corresponding column widths. The
  fourth interval's exact physical length still determines its padding
  correction. All slots evaluate every rectangle. Secret offsets select
  factors from four-bit windows with a circuit multiplexer, including
  the short final window. The host never indexes a table by a private
  value. These multiplexers add control work.

[projection_workload.py](projection_workload.py) counts active rows
under 128-column interleaving. For S slots, D axis bits and L logical
bits, the number of extension products removed by shared projections is

    S * (80*D + 28 + 32*(L - ceil(L/4))) - 2 * (11*floor(L/4) + 2^(L mod 4) - 1 - (L mod 4)).

The last term pays for both sets of window tables. The effect on wall
time depends on control sharding, table padding, masking and the final
joint opening. These counts exclude the prover cost of all such work.

### Paired compression and grouped arithmetic

The [paired hash](src/hash_paired.rs) uses two independent 32-bit lanes
in each word. Each payload is constrained to 32 bits after stripping the
projection mask. For each of the 35 columns the dispatcher rounds the
number of calls up to a multiple of four by repeating the last call or
the last complete pair as needed. Splitting each column in half gives
70 physical columns without reordering the flattened gather. A batch of
16,384 physical rows checks up to 32,768 compressions. The public receipt
reports the logical compression count before padding.

For each output coefficient, [the arithmetic circuit](../binary_wrap/src/field.rs)
checks the integer equality `value = p * quotient + output`. It bounds
the private quotient to 32 bits and requires canonical inputs and output.
For both primes, the reconstruction fits in 63 bits. The signed powers
of two in the prime allow a shift, subtraction and addition in place of
repeated modular folds. No quotient is disclosed.

Version 7 accumulates before unpacking. For F65521, group two limbs at
radix `2^39` and sum up to 64 products per bin using two 64-bit words.
The middle digit is at most `128 * 65520^2 < 2^39`. The two outer digits
are below `2^38`, and every partial sum is below `2^116`. For KoalaBear,
`4 * (p-1)^2 < 2^64`, so each bin can combine up to four products
before splitting at bit 31. The quotient and canonical checks are unchanged.

## Joint opening and Decide in v5

For hidden commitments, pass `--outer-version 5 --merged-switches 2` to
[run_outer.py](run_outer.py). Omit `--terminal-log` to derive it from the
capacity. A value of 1 for `--merged-switches` selects the shorter chain
for comparison. The default of 0 keeps the original wire format and
separate Decide. The legacy `--optimize-inner` option searches that
original format for the smallest native proof within the specified bounds.

The merged opening binds the first folded witness root before sampling the
top rows. Each switch jointly reduces the public generator claim and the
current witness claim using one transcript and one set of sampled indices.
Each tree still authenticates its own rows. The next root or the digest
of the terminal vector is absorbed before the switch challenge. The verifier
checks both final claims directly. Only one terminal vector is transmitted.
The private wire uses `QAMERGE1`. The hidden commitment fixes the switch
count, and the outer circuit reconstructs the same schedule. The switch
work is charged to the opening. There is no standalone Decide timer.

For a log capacity L, log interleave width C and S switches, the terminal
has log length `L - log2(lanes) - (1 + S) * C`. Each symbol is 16 bytes.
The 8-bit frontend packs eight lanes and the 16-bit frontend packs four.
The following private wire sizes in KiB use [the model capacities](model-capacities.json),
128 columns, 100 query bits and packed EO logs 4 and 6. They are calculated
from the serializer dimensions, including authenticated rows and paths.
They do not predict the published outer proof size or the prover time.

| Capacity | Terminal, 1 switch | Terminal, 2 switches | Native proof, 1 switch | Native proof, 2 switches |
| --- | ---: | ---: | ---: | ---: |
| 8B 8-bit | 2,048 | 16 | 6,674.59 | 7,502.68 |
| 8B 16-bit | 4,096 | 32 | 8,849.64 | 7,706.34 |
| 70B 8-bit | 16,384 | 128 | 21,289.78 | 8,056.81 |
| 70B 16-bit | 32,768 | 256 | 37,810.36 | 8,390.68 |

For 8B 8-bit, the extra round costs 2,860.09 KiB while the terminal
saves 2,032 KiB. For all four capacities the same two switches reduce
the terminal length by a factor of 128. A narrower interleave can reduce
row bytes but increases memory for setup and row hashes.

To reproduce the estimates, give `model_zk plan-merged` a file containing
one capacity object. The following commands use the projected v5 binary
and native directory built below.

```sh
python3 -c 'import json; print(json.dumps(json.load(open("model-capacities.json"))["70b16"]))' > "$work/cap.json"
for count in 1 2; do
  "$work/projected" plan-merged koalabear-ext4 "$work/cap.json" 6 7 "$count"
done
python3 -B test_extension_plan.py --bin "$work/projected" --native-dir "$bin" --logical-log 22
python3 -B test_outer.py --bin "$work/projected" --native-dir "$bin" \
  --outer-version 5 --merged-switches 2 --negative --out "$work/merged"
```

## Reproducing a comparison

From this directory on Linux with GNU time, use the two native binaries
from the [build instructions](HIDDEN.md#build-and-reproduce-the-earlier-hidden-format).
Set `bin` to their directory. Keep the workspace private.

```sh
set -eu
umask 077
work=$(mktemp -d)
export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR="$work/target"
export RAYON_NUM_THREADS=6
build_variant() {
  label=$1
  shift
  cargo +1.97.1 build --release --locked --bin model_zk "$@"
  cp "$CARGO_TARGET_DIR/release/model_zk" "$work/$label"
}
build_variant baseline
build_variant folded --features outer-folded-products
build_variant dots --features outer-dot-blocks
build_variant shared --features outer-shared-projections
build_variant projected --features outer-projected-wiring
build_variant paired --features outer-paired-operations
build_variant grouped --features outer-grouped-products
python3 -B profile_variants.py --baseline "$work/baseline" \
  --shared "$work/shared" --projected "$work/projected" --native-dir "$bin" \
  --out "$work/slots4" --threads 6 --logical-log 14 --slots 4 --dimension-log 9
python3 -B profile_variants.py --baseline "$work/baseline" \
  --projected "$work/projected" --paired "$work/paired" --cached "$work/paired" \
  --tree-cache-mib 512 --native-dir "$bin" --out "$work/cache4" \
  --threads 6 --logical-log 14 --slots 4 --dimension-log 9
python3 -B profile_variants.py --baseline "$work/baseline" \
  --projected "$work/projected" --paired "$work/paired" --grouped "$work/grouped" \
  --native-dir "$bin" --out "$work/slots8" --threads 6 --logical-log 14 --slots 8 --dimension-log 9
cargo +1.97.1 test --release --locked --features outer-grouped-products \
  --lib --tests -- --test-threads=1
python3 -B test_outer.py --bin "$work/grouped" --native-dir "$bin" \
  --out "$work/check" --outer-version 7 --threads 6 --sampled --negative
```

[profile_variants.py](profile_variants.py) creates one native opening
per field with two synthetic matrices, reuses it for each wrapper, then
removes private inputs before verifying each proof in a fresh process.
It checks proof headers, file hashes, rejection of bit flips and
cross-version rejection. Each case has six prover threads and one
verifier thread in this example. Outer prover time includes witness
generation and proof creation. Setup, input handling and the self-check
are separate. The M4 timing includes deferred witness generation, so
adding witness seconds to M4 would double count some work.

The `--cached` case changes only the Merkle storage policy on the paired
binary. Set `PARCOMM_OUTER_TREE_CACHE_BYTES` to give the standalone
prover a node budget. It retains complete trees or upper levels when they
fit and rebuilds missing subtrees from the same masked codewords.
The standalone binary defaults to zero. The v5 Python runner defaults to
16 MiB unless overridden by the environment or `--tree-cache-mib`.
Each proof uses fresh randomness.
The transcript equivalence test holds the masked codewords and challenges
fixed when checking the cache against the standard channel.

## Local measurements

Each row uses one run on the same private native proof within its field.
The local CPU used six prover threads and one independent verifier thread.
These synthetic inputs use four slots, dimension log 9, logical log 14 and
128 interleaved columns. All native rows were queried in this small case.
The following timings exclude setup.

| Inner field | Outer | Wrap (s) | M4 and links (s) | Spartan and joint PCS (s) | Proof (KiB) | Verify (s) | Wrap RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F65521^8 | v1 | 9.383 | 6.120 | 3.179 | 1205.94 | 1.261 | 3.51 |
| F65521^8 | v4 | 6.749 | 3.866 | 2.808 | 1398.66 | 1.878 | 2.67 |
| F65521^8 | v5 | 6.885 | 4.029 | 2.767 | 1405.95 | 1.893 | 2.77 |
| KoalaBear^4 | v1 | 9.044 | 5.564 | 3.414 | 1205.48 | 1.130 | 3.50 |
| KoalaBear^4 | v4 | 7.117 | 4.236 | 2.806 | 1391.84 | 1.197 | 2.43 |
| KoalaBear^4 | v5 | 7.766 | 4.497 | 3.166 | 1391.86 | 1.878 | 2.49 |

The v1 to v5 comparison includes all arithmetic changes. The marginal
cost of the projected wiring is the v4 to v5 difference, subject to
single-run variation. Both versions use masked additive FRI. Local
receipts are in `build/zk-dot-study-20261212/projected-comparison`.

### Tree cache comparison

The separate four-slot run under `build/zk-prover-speed-20261212/four-slots`
uses the same v6 binary in both modes. Rebuild time falls in both fields,
while total wrap time moves in opposite directions. The rebuild interval
is already included in wrap. These single runs do not isolate the effect
of host load.

| Inner field | Cache budget (MiB) | Tree rebuild (s) | Wrap (s) | Wrap RSS (GiB) |
| --- | ---: | ---: | ---: | ---: |
| F65521^8 | 0 | 1.638 | 6.534 | 2.15 |
| F65521^8 | 512 | 0.339 | 7.571 | 2.57 |
| KoalaBear^4 | 0 | 0.951 | 6.835 | 2.27 |
| KoalaBear^4 | 512 | 0.243 | 6.480 | 2.69 |

### Paired and grouped prover measurements

The eight-slot run used two synthetic matrices, dimension log 9, logical
log 14, 128 columns and no tree cache. Each field used one native opening
for all four outer versions. Setup and verification are separate from
the measured wrap time. All proofs passed independent verification after
removal of the private bundle. The grouped version rejected ten changes
to the statement or proof in each field. The three earlier verifiers
also rejected its frame. These small inputs exercise full row disclosure
inside the private native verifier. A separate v6 run tested sampled
Merkle paths and recursive Decide in both fields.

| Inner field | Version | Wrap (s) | M4 and links (s) | Spartan and joint PCS (s) | Proof (KiB) | Verify (s) | Wrap RSS (GiB) | Prover setup (s) | Verifier setup (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F65521^8 | 1 | 10.025 | 6.208 | 3.732 | 1516.078 | 1.745 | 3.938 | 3.435 | 2.931 |
| F65521^8 | 5 | 7.253 | 4.258 | 2.888 | 1413.312 | 3.337 | 2.839 | 4.492 | 3.764 |
| F65521^8 | 6 | 5.684 | 3.576 | 1.996 | 1343.594 | 4.400 | 2.209 | 4.101 | 3.881 |
| F65521^8 | 7 | 5.512 | 3.478 | 1.907 | 1336.266 | 1.670 | 2.195 | 4.040 | 3.655 |
| KoalaBear^4 | 1 | 11.255 | 7.015 | 4.162 | 1453.859 | 3.866 | 3.858 | 3.303 | 3.631 |
| KoalaBear^4 | 5 | 7.097 | 4.169 | 2.828 | 1399.188 | 3.689 | 2.525 | 3.970 | 4.492 |
| KoalaBear^4 | 6 | 5.714 | 3.503 | 2.096 | 1336.828 | 1.610 | 2.320 | 3.765 | 5.455 |
| KoalaBear^4 | 7 | 6.609 | 3.608 | 2.900 | 1329.500 | 2.981 | 2.287 | 4.125 | 5.949 |

The paired build reduced wrap time by 21.64% and 19.49% relative to v5.
Grouping further reduced the F65521 time. On KoalaBear the grouped
version spent 2.900 s in Spartan and the joint opening versus 2.096 s
for v6. Other CPU work overlapped the later KoalaBear measurements.
Single runs cannot establish a stable ordering between v6 and v7.
The measurements, binary hashes and rejection records are under
`build/zk-prover-speed-20261212/eight-slots`.

### Model operation counts

Run the following from the wrapper directory with a verified v1 model
audit and the eight-slot comparison above.

```sh
python3 -B projection_workload.py "$audit" --comparison "$work/slots8/summary.json"
```

The calculation uses the measured widths of the four operation templates,
the public model schedule and separate padding of each final batch.
The unit is one GF(2^128) trace element. The counts exclude control
shards, masks added by the PCS, codewords, trees and other working memory.
The percentages describe the change in padded operation tables only.

| Model | v5 | v6 | v7 | Reduction from v5 to v7 |
| --- | ---: | ---: | ---: | ---: |
| 8B 8-bit | 291,504,128 | 178,257,920 | 148,897,792 | 48.92% |
| 8B 16-bit | 211,812,352 | 148,897,792 | 122,683,392 | 42.08% |
| 70B 8-bit | 428,408,832 | 254,345,216 | 219,742,208 | 48.71% |
| 70B 16-bit | 306,855,936 | 227,164,160 | 175,652,864 | 42.76% |

## Server baseline for the optimization

The frozen v1 build ran once per case on 2026-12-12. The native prover
used a private v4 opening of W8A8 integers or the signed 16-bit
interpretation of the original BF16 bits. The wrapper reused the
validated native artifacts. Total prover time sums timings from those
two executions. Peak RSS is the larger of the two prover peaks. Each
wrapper had 64 prover threads. One independent verifier thread read the
two expected records and proof. All four verifications succeeded.

| Llama | Native (s) | Wrap (s) | Total prover (s) | Proof (KiB) | Verify (s) | Peak RSS (GiB) | Prover setup (s) | Verifier setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8B 8-bit | 43.83 | 495.95 | 539.78 | 57,356.88 | 185.72 | 210.70 | 335.89 | 279.15 |
| 8B 16-bit | 81.98 | 376.90 | 458.87 | 46,669.31 | 154.52 | 158.59 | 282.94 | 223.94 |
| 70B 8-bit | 271.13 | 836.90 | 1,108.02 | 98,640.72 | 310.19 | 329.61 | 863.51 | 634.86 |
| 70B 16-bit | 459.63 | 746.23 | 1,205.87 | 82,383.58 | 244.97 | 288.60 | 1,073.01 | 714.78 |

Totals use unrounded seconds. Setup includes statement-specific
compilation. Prover time excludes setup, input preparation and loading,
claim generation and the local self-check. Independent verification
includes proof reads and decoding. These are parameter-opening
measurements. No inference computation was proved.

Local evidence is under `build/zk-outer-models-20261212`. The
`local-audit.json` report records hashes, stage times and exit codes.
`wrapper-breakdown.json` separates masked M4 and wiring from Spartan
and the joint opening. Multiplication tables account for 69–74% of
the trace elements. This fraction measures table size, not elapsed time.
The static operation counts in `static-projection-counts.json` estimate
the workload after sharing. They do not measure v5 model performance.
