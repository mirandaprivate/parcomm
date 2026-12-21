# Binius64 source for the Section 6 wrapper

The pinned revision is `487127b4af96f5d0c0bf2c960fcd0c706ef13b11`.
These sources include the local changes applied by the historical
[Section 6 build](../../benchmarks/qafold/repeated_r1cs_wrap/mikros128/section6/build.sh).
The source assembly steps are `mikros128/fast_commit/prepare.sh` and the
`stream_cap`, `joint` and `section6` stages, in that order.

The snapshot keeps the resulting workspace manifest, both upstream license
files and the library crates. The unused `arith-bench` and `examples` packages
are omitted. Registry dependencies are resolved by the
[wrapper lockfile](../../benchmarks/qafold_zk/Cargo.lock).
