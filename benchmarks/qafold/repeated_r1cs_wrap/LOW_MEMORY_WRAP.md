# Low-memory ZK wrapping for ParComm v4

Research and implementation notes, 2026-12-12. The target is the
[hidden collection statement](HIDDEN.md), including the original private
shapes, points and evaluations. The application supplies the expected
model and claim commitments. Only the configured capacity, public protocol
parameters, salted commitments and one accepted outer proof may leave
the prover. The compact Merkle strategy below is a proposal.

## What failed on the server

The [four receipts](build/zk-hidden-models-20261212/measurements.json)
and [timeline](build/zk-hidden-models-20261212/timeline) refer to one run
per case of the original v4 wrapper, with 64 prover threads, a 340 GiB
cgroup ceiling and swap disabled. The native prover exited successfully
before the wrapper started in each case. Every wrapper exited with status
137 and one cgroup OOM kill. There is no accepted outer proof, independent
outer verifier time or complete ZK prover time for these runs.

| Case | Native setup (s) | Native prover (s) | Private inner proof (KiB) | Native peak RSS (GiB) | Failed wrapper peak RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8B i8 | 20.64 | 43.83 | 8,540.94 | 41.06 | 339.29 |
| 8B i16 | 38.22 | 81.98 | 8,966.49 | 50.59 | 339.30 |
| 70B i8 | 164.78 | 271.13 | 10,037.25 | 142.31 | 339.30 |
| 70B i16 | 310.33 | 459.63 | 11,300.94 | 288.60 | 339.30 |

The native timers exclude setup, input preparation and claim generation.
The failed RSS figures are censored by the limit. The logs lack an
allocation-level failure trace. Sequential execution is already in use.

## Memory model for the current binary prover

The local [M4 setup](src/zk_iop.rs#L205) reuses operation templates.
One extension multiplication template is small. A full table still
needs one value per invocation per wire, lookup data, a product check
and a contribution to the joint opening. These costs depend on the
expanded verification computation and its padding. Private proof bytes
alone give no useful RAM budget.

For a single extension product table, multiply its padded number of
instances by the number of integer multiplication constraints per
instance and round up to the next power of two. This is the integer
multiplication row count used by the pinned [M4 column builder][m4]
and [IntMul witness constructor][intmul]. Its GHASH128 field elements
occupy 16 bytes each. At construction the following buffers coexist.

| Buffers | Field elements per padded integer multiplication row |
| --- | ---: |
| Original variable-base leaves | 64 |
| Copied leaves and all layers through the variable-base root | 64 + 32 + 16 + 8 + 4 + 2 + 1 = 127 |
| Three four-limb trees including roots | 3 × (4 + 2 + 1) = 21 |
| Total for these buffers | 212 |

The [product checker][prodcheck] retains its layers and returns the
root separately. The witness keeps the original variable-base leaves
for reuse. This yields the following static payload estimates for one
fully constructed table. These figures exclude all other live state,
including power tables and the outer PCS.

| Padded product instances | Integer multiplies per instance | Padded integer rows | IntMul tree and leaf payload (GiB) |
| --- | ---: | ---: | ---: |
| Original 8B, 2^21 | 23 (i8) or 19 (i16) | 2^26 | 212 |
| Original 70B, 2^22 | 23 (i8) or 19 (i16) | 2^27 | 424 |
| Proposed cap of 2^18 | 23 or 19 | 2^23 | 26.50 |
| Alternative cap of 2^17 | 23 or 19 | 2^22 | 13.25 |

For example, 212 × 2^27 × 16 bytes equals 424 GiB. This is a capacity
calculation for reaching that stage. A process can fail earlier. The
`outer_mul` log field counts a different set of constraints in Iron
Spartan. The table uses `sizing.ext.log_instances_max` and
`sizing.ext.step_imul_max` from the original receipts.

A second cost survives the end of each chip. The [BaseFold channel][channel]
keeps messages, masks, codewords and tree handles for a joint opening.
For an illustrative round with 2^29 padded message elements, a mask
of equal length, rate 1/2, two field elements per leaf and 32-byte
digests, the message and mask occupy 8 GiB each, the [encoded
word][encode] 32 GiB and the [binary tree][tree] about 64 GiB.
A tree with 2^30 leaves has 2^31 − 1 digests. Retaining the subtree
roots at height 12 and everything above takes 2^19 − 1 digests,
about 16 MiB. This counts only cached hashes. It excludes the codeword,
the active subtree buffers and every other oracle. Actual round sizes
depend on padding and [round layout][layout]. Splitting tables can
increase their number.

## What the literature establishes

| Work | Result relevant to ParComm | Limitation |
| --- | --- | --- |
| [Block, Geren and Soni, ePrint 2026/2433, §4.3][bgs] | Algorithm 5 builds Merkle roots in a streaming pass and regenerates authentication data after queries are fixed. Theorem 4.3 gives commitment space O(log N + encoder space) under streaming encoder access. The paper also constructs ZK arguments. | The theorem is conditional on the encoder. Remark 4.4 warns of quadratic work for a naive Reed–Solomon instantiation. It gives no Binius RSS measurement. |
| [Weir, ePrint 2026/2689, §§3–4][weir] | Orders sparse accesses and streams indexing, proving, opening and final proof assembly with bounded buffers. Its RAM and external-storage paths produce the same proof bytes. | The authors explicitly exclude witness generation and zero knowledge. Their foldable-code results concern encoder components. Retain the current masking scheme. |
| [Sparrow, CCS 2024][sparrow] | Space-efficient sumcheck for repeated data-parallel circuits. The evaluation includes batched SHA-256 and multiplication trees. | Results are relative to Gemini. They give no peak for our BLAKE2s or extension multiplication tables. Cross-table links still need a proof. |
| [Hobbit, USENIX Security 2025][hobbit] | Space-efficient transparent zkSNARK combining a streaming proof system with a code-based PCS. Includes the cost of supplying streaming access. | An alternative prover design. Replacing Binius would change the outer protocol. |
| [Scribe, USENIX Security 2026][scribe] | Sequential, mutable external storage for the prover. Reports fewer than 750 MB for a 2^28-gate experiment. | The benchmark uses a different proof system and circuit. The reported memory does not cover this hidden QAFold wrapper. |
| [VEIL, ePrint 2026/683, §4.2][veil] | Protects code queries and masks interactive messages so the ZK subproof handles the algebraic checks without evaluating all cryptographic hashes. | Requires an appropriate query-hiding code and proximity analysis. Its reported 3% prover overhead is for its own 31-bit experiment and says nothing about peak RSS here. |
| [Fractal][fractal] and [RISC Zero recursion][risc] | Transparent recursive composition and a concrete segment, lift and join pattern. Depth-first scheduling can limit the number of simultaneous provers. | A new composition must authenticate all private boundaries. It adds recursive work and requires a ZK argument for the exposed transcript. |

## Suggested implementation order

1. Use the existing [bounded product path](HIDDEN.md#bounding-the-integer-multiplication-workspace).
   Start with `sparse-wiring` and `PARCOMM_M4_PRODUCT_LOG=18` in
   matching prover and verifier builds. Set this from public capacity.
   The layout is transcript-bound. Check global paired offsets, padding,
   repeated wires and last lanes. The table cap bounds transient IntMul
   work. All original tables, lookups and the joint PCS can still coexist.
   Instrument the end of graph construction, Spartan setup, each
   `prove_chip`, each commitment, the start of `finish` and every FRI round.
2. Keep the masked codeword. Replace the default Merkle channel at
   [channel creation](src/zk_iop.rs#L443) through [create_channel][compiler].
   At commit, process a bounded number of subtrees at a time, keeping their
   roots and upper nodes. At opening, group queries by subtree, recompute
   each touched subtree once, compare its root and reassemble paths in
   original order including duplicate indices. Preserve the exact leaf
   encoding, SHA-256 suite, optimal verification layer, decommitment format,
   masking randomness and Fiat–Shamir order. For small trees or deep
   verification layers, retain enough levels to send the requested layer.
   Never send a second root. The [upstream reconstruction test][test]
   exercises full reconstruction. Partial caching still needs implementation.
3. If the retained messages, masked codewords and relation weights dominate,
   stream cold buffers to private sequential scratch and regenerate public
   weights on demand. Protect private data at rest and bind reads to their
   expected round and offsets. Count scratch bytes, page cache, passes,
   traffic and latency. A tmpfs file still uses RAM. Track cgroup peak
   and events alongside RSS. If setup dominates, share identical padded
   constraint systems before changing the protocol.
4. Consider a VEIL-style protocol only after establishing that the joint
   distribution of all opened symbols is simulatable, including systematic
   symbols, repeated openings and terminal data. For a linear additive mask
   with uniform independent randomness at fixed query positions, the
   exposed secret contribution must lie in the image of the exposed mask
   matrix. This local rank test alone does not cover adaptive queries,
   transcript challenges or prior commitments. Check the [systematic QA
   generator](../binary_wrap/src/model_opening.rs#L539), proximity bounds,
   field embeddings and the private metadata relations. Publishing the
   current inner proof would reveal private data.
5. Use recursion only if latency or the working set justifies a new
   protocol. Bind every segment to the same two expected records, public
   capacity, contiguous operation range, private transcript state and
   linked wires. The final proof must enforce the initial and terminal
   states and exactly-once coverage. Use hiding commitments at segment
   boundaries. Keep intermediate proofs and intermediate openings private.

## Reproducibility and acceptance criteria

* The [local comparison](build/zk-batched-sums-20261212/comparison.json)
  uses a synthetic 8,192-entry hidden example with four prover threads and
  one independent verifier thread. A cap of 2^14 with sparse wiring reduced
  peak RSS from 17.29 to 15.76 GiB for i8 and 30.07 to 27.87 GiB for i16.
  Proof sizes increased from 1,633.64 to 1,874.72 KiB and 1,976.53 to
  2,458.50 KiB, respectively. Each proof verified independently. One
  sample per configuration, concurrent builds and varying paging preclude
  a controlled timing comparison. The proposed 2^18 cap and partial tree
  cache have no model-scale result yet.
* Compare full-tree and partial-tree proofs within the same circuit layout
  using fixed test-only randomness. Check equality of roots and proof bytes.
  Use fresh private randomness in actual proofs. Reject corrupted paths,
  changed commitments, reordered operations, missing batches and spliced
  private statements. Confirm equal public lengths for different shapes
  under a single capacity.
* Require independent acceptance of the outer proof using only the two
  expected public records and proof bytes. Report setup, conversion and
  claim generation separately. Include replay, re-encoding, I/O and
  witness construction in prover time. Report failed and incomplete runs
  separately from successful ZK results.

[bgs]: https://opencryptology.org/2026/2433.pdf#page=24
[weir]: https://opencryptology.org/2026/2689.pdf#page=4
[sparrow]: https://doi.org/10.1145/3658644.3690318
[hobbit]: https://www.usenix.org/conference/usenixsecurity25/presentation/pappas
[scribe]: https://www.usenix.org/conference/usenixsecurity26/presentation/baweja
[veil]: https://opencryptology.org/2026/683.pdf#page=25
[fractal]: https://opencryptology.org/2019/1076
[risc]: https://dev.risczero.com/api/3.0/recursion
[m4]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/m4-prover/src/prove.rs#L130-L150
[intmul]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/prover/src/protocols/intmul/witness.rs#L174-L216
[prodcheck]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/ip-prover/src/prodcheck/mod.rs#L76-L127
[channel]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/iop-prover/src/basefold/channel.rs#L47-L115
[encode]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/iop-prover/src/fri/encode.rs#L115-L188
[tree]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/hash-prover/src/binary_merkle_tree.rs#L155-L169
[layout]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/iop/src/basefold/layout.rs#L81-L97
[compiler]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/iop-prover/src/basefold/compiler.rs#L85-L118
[test]: https://github.com/binius-zk/binius64/blob/487127b4af96f5d0c0bf2c960fcd0c706ef13b11/crates/iop-prover/src/merkle_channel.rs#L373-L415
