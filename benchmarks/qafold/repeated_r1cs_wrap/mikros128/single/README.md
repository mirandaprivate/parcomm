# One binary reduction for the private ParComm opening

The opt-in `outer-single-packed` build uses proof version 10. It preserves the v4 private
opening interface and the inner QAFold BLAKE3 format. It changes how the outer argument
checks the opening. Existing v7–v9 binaries and model results stay separate.

## What changed

* The hidden control circuit fixes the order and source of each operation port.
  The compiler aliases input and output words directly, including hint outputs.
  Tail lanes repeat the final complete call with the same source indices.
  The only public words of the compiled relation are the four commitment digest
  words and four words binding the version, configuration and public statements.
  Shape, point, evaluation value and native proof stay in the private bundle.
* Each BLAKE3 template checks two compressions. A sum template transposes 64
  canonical modular additions into bit planes with a single carry calculation per plane.
  Grouped integer products constrain extension multiplication and 16-term dot blocks.
  The direct relation constrains all upper bits, including the old projection bit.
* Binius64 reduces all the word constraints together. The constraint language includes
  ZERO, AND, IMUL and BMUL. One blinded Iron Spartan proof and one joint masked
  additive FRI opening use GHASH128 over GF(2^128), 232 queries and inverse rate 2.
  The integer products are checked by the word protocol. There is no Goldilocks proof.
  The joint opening covers five masked oracles in three transcript rounds when IMUL is used.
* v7 already finishes with one Iron Spartan. v10 removes the earlier per-chip M4
  reductions and the projected wiring argument. It uses direct wire identities instead.
  This is a word-packed implementation inspired by Mikros. The separate Mikros
  component benchmark exposes intermediate evaluations and is excluded from this path.
  The implementation inherits Binius masking. The tests do not constitute a formal ZK audit.

## Same-input comparison

[Recorded measurements](measurements/summary.csv) are single local WSL trials on
an Intel i7-8700K with four prover threads, one independent verifier thread, a 256 MiB
Merkle cache and two QAFold code switches. The v7 baseline uses M4 level 4. Each field
uses one freshly generated private opening for both versions. Public capacity is eight
slots, dimension log 9, logical log 14, maximum 14,400 entries. The two synthetic
matrices have dimensions 127 by 49 and 3 by 5. These timings cover wrapping only.

| Inner field | Outer proof | Wrap s | Proof KiB | Verify s | Wrap RSS GiB | Prover setup s | Verifier setup s |
|---|---|---:|---:|---:|---:|---:|---:|
| F65521 | v7 | 7.259 | 1453.73 | 2.451 | 3.79 | 8.299 | 7.729 |
| F65521 | v10 | 4.350 | 719.22 | 2.348 | 5.61 | 12.926 | 9.881 |
| KoalaBear | v7 | 9.487 | 1662.58 | 2.490 | 4.29 | 8.018 | 7.249 |
| KoalaBear | v10 | 5.000 | 720.31 | 2.472 | 6.75 | 14.713 | 11.046 |

Wrap includes witness construction and proving. Independent verification includes
input reading and runs after removal of the private files. Setup includes circuit
compilation and argument preprocessing. Peak RSS covers the whole wrapper process.
Adding setup to online wrapping increases the measured cost for both fields.
The padded Spartan multiplication count falls from 2,097,152 to 524,288.
The variants also differ in control logic and modular addition packing. The timings
measure the combined changes. The F65521 fixture has zero full dot blocks and the
KoalaBear fixture has eight. A separate proof test joins linked BLAKE3, modular
addition, extension product and a complete F65521 dot block in one proof.

## Capacity

[Static sizing](measurements/capacity.csv) applies compiled v10 private word counts to
the recorded v7 model operation schedules. It counts hash pairs, products and dot
blocks only. Even excluding control logic and every modular addition, all four bounds
exceed Binius64's current 67,108,864-word per-segment validation limit. The implementation
materializes the repeated word constraints. Widening the sparse wiring address to 128 bits
does not change the number of private words. The default model path remains unchanged.
These figures are capacity checks. There are no v10 Llama model timings in this directory.

## Reproduction

Use Linux or WSL with the dependencies of the [parent experiments](../README.md),
including the pinned Binius64 checkout, the two native BLAKE3 executables and Python
`blake3`. Use a fresh working directory. From this directory run

```sh
bash run.sh /path/to/native/release /tmp/parcomm-single-new
```

The script applies patches to an isolated copy. It builds v7 first, installs the
v10 overlay, runs the library tests, measures each variant once and verifies the
public files. It saves the summary and SHA-256 manifest under the new directory's
`results` subdirectory. The capacity sheet additionally needs the archived v7
`packing-audit` directory. The patched `run_outer.py` also accepts
`--outer-version 10` with `--bin` pointing to the v10 binary. The v10 frame
has its own domain and magic. It contains no M4 projection prefix.
