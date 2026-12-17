# Repeated R1CS and hash-based recursion

The current native prover, opening circuits and outer statement binding use
unkeyed BLAKE3 with 32-byte digests. Rebuild both native binaries and
`model_zk` together. The Python runners require `python3 -m pip install -r requirements.txt`.
Outer proof headers start with `PCB3V`. Recreate the native bundle before
wrapping. Existing BLAKE2s measurements below use the earlier implementation.

Use [run_outer.py](run_outer.py) for a private dense BVA input in either
QAFold field. It produces a [single outer proof](HIDDEN.md#single-outer-proof)
and runs `model_zk verify-outer` after deleting the native bundle. The
verifier sees capacity bounds, protocol parameters, four commitments and
one masked proof. Exact shapes, evaluation points and values stay private.
The older `prove-hidden` and `verify-hidden` pair retains its own proof format.

The [v3 compatibility driver](run_collection_wrap.py) exposes shapes,
evaluation points and values. Keep its original `commit`, `prove` and
`verify` commands separate from the hidden protocol.

The component commands for single-level PCS openings and archived Merkle
paths remain available. The archived Llama timings cover only the path
component. All three entry points share the masked M4 and Iron Spartan
backend at Binius64 revision `487127b4`, including
[the query-target masking fix](https://github.com/binius-zk/binius64/pull/2526).

The older examples below measure synthetic circuits that recursively replay
a child proof. Their costs and public trace roots apply only to those examples.

## Repeated computation

The M4 paths compile one circuit and represent each witness column across all
instances in a separate dimension of its value table. The arithmetic circuit
checks two rank-one equations over GF(2^128). The hash circuit checks one
full 64-byte block of BLAKE3-256. The circuit graph is independent of the
number of repeated instances. Only the witness table and its proof scale with
that number. Each invocation drops the native batch table before preparing the
terminal proof.

The terminal circuit replays the batch proof, checks the BaseFold opening and
discharges the symbolic wiring evaluation. It binds the exact Merkle root
that the child verifier consumed to one expected public trace commitment.
This proves the repeated relation for the committed table. Applications with
typed public I/O or shared wires across batches also need to bind those values
and their order to the public ParComm statement.

```sh
cargo +1.97.1 test --locked --release
cargo +1.97.1 build --locked --release
bin=./target/release/parcomm-repeated-r1cs-wrap
out=$(mktemp -d)
RAYON_NUM_THREADS=4 "$bin" prove-m4 8 "$out/arith.proof" | tee "$out/arith.log"
root=$(sed -n 's/^public_trace_root=//p' "$out/arith.log")
RAYON_NUM_THREADS=1 "$bin" verify-m4 8 "$out/arith.proof" "$root"
RAYON_NUM_THREADS=4 "$bin" prove-m4-hash 4 "$out/hash.proof" 3 | tee "$out/hash.log"
root=$(sed -n 's/^public_trace_root=//p' "$out/hash.log")
RAYON_NUM_THREADS=1 "$bin" verify-m4-hash 4 "$out/hash.proof" "$root" 3
```

For these fixtures the driver obtains the publicly expected root from the
prover output. Production callers supply a separately trusted commitment.

The separate state-transition path constructs paired leaves depth-first and
checks that the left child's final digest is the right child's initial digest.
The intermediate statements have the same width as the leaf statement. Its
leaf checks 64 lane-wise F65521 operations against the same Boolean equations.
Two private packed selectors determine the operands near the modulus. A
fixed-length SHA-256 hashes the incoming state and the selectors. The committed
selectors determine every result and quotient through the arithmetic relation.
The setup retains one circuit and verifier per depth. Shape and compiler limits
can therefore bound the usable depth even if live witness counts are small.
The Booleans for KoalaBear and the bit-sliced BLAKE3 are tested as separate
components.

```sh
RAYON_NUM_THREADS=4 "$bin" prove 1 "$out/tree.proof" | tee "$out/tree.log"
end=$(sed -n 's/^expected_end=//p' "$out/tree.log")
RAYON_NUM_THREADS=1 "$bin" verify 1 "$out/tree.proof" "$end"
```

## Local measurements

One WSL run per fixture with four prover threads and one independent verifier
thread. The final proof was the only proof supplied to the independent
verifier. Each verifier rejected a changed expected statement. There was
overlapping local work, so the timings describe individual runs.

| Fixture | Prover (s) | Terminal proof (KiB) | Independent verifier (s) | Prover peak RSS (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 256 M4 arithmetic instances | 3.376 | 514.625 | 3.220 | 2.592 |
| 16 M4 BLAKE2s blocks, child inverse rate 8 | 3.466 | 514.625 | 3.922 | 2.131 |
| Two connected batches of 64 F65521 operations | 3.356 | 514.625 | 4.296 | 2.987 |

Prover times exclude setup. In the connected-batch run, prover and independent
verifier setup were 7.332 s and 5.791 s, respectively. For M4 the driver
separately reports batch setup, recursive compilation, and terminal setup.
The native M4 BLAKE2s proof for 64 blocks verified successfully. Its terminal
circuit exceeded this Binius64 revision's 63-bit wiring-address limit. The
measurements cover components of a verifier rather than a model-scale opening.

## References

- [Mikros, IACR 2026/2646](https://opencryptology.org/2026/2646) and
  [Flock, IACR 2026/1329](https://eprint.iacr.org/2026/1329) share one R1CS
  matrix across repeated instances. Flock also addresses relations across
  instances.
- [Fractal, IACR 2019/1076](https://eprint.iacr.org/2019/1076.pdf) provides
  transparent recursive R1CS proofs using commitments to IOP oracles.
- [ARC, IACR 2024/1731](https://eprint.iacr.org/2024/1731.pdf) and
  [WARP, IACR 2025/753](https://eprint.iacr.org/2025/753.pdf) study hash-based
  accumulation. Here the parent explicitly verifies the child proof.
