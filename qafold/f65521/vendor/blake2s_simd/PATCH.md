# Local incremental-update patch

Source: the pinned `blake2s_simd` 0.5.4 dependency, copied from
`dependencies/blake2s_simd-0.5.4`. Upstream repository:
https://github.com/oconnor663/blake2_simd . The package retains its upstream
MIT license declaration and original source. This is a local fork, not an
upstream release with new performance guarantees.

Only the buffered-block scheduling in `many::update_many` changes.
Previously, finishing a partially buffered block called the scalar compressor
for each state. Short updates therefore missed multi-state SIMD compression.
The patched implementation fills buffers in fixed-size stack batches and
passes completed blocks through the existing SIMD dispatcher. The final block
remains buffered until a subsequent nonempty update or finalization.

The hash algorithm, digest, keys, counters, last-node flags, byte order and
framing do not change. `State::update` and one-shot hashing remain unchanged
and serve as independent references in `tests/incremental_many.rs`.
Tests cover uneven state/input lengths, keyed and unkeyed hashing, empty
updates, SIMD boundaries, and every intermediate prefix.

The two ParComm field backends carry identical copies of this fork.
Local single-run diagnostics and build logs are in
`qafold/hash_engineering_20261112`; these are not model benchmark results.
