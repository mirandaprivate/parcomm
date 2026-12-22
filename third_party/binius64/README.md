# Binius64 source for the Section 6 wrapper

The pinned revision is `487127b4af96f5d0c0bf2c960fcd0c706ef13b11`.
This tree includes the local fast commitment, streaming, joint proof and
Section 6 changes. The [wrapper](../../benchmarks/qafold_zk/README.md)
builds these sources directly with Cargo.

The snapshot keeps the resulting workspace manifest, both upstream license
files and the library crates. The unused `arith-bench` and `examples` packages
are omitted. Registry dependencies are resolved by the
[wrapper lockfile](../../benchmarks/qafold_zk/Cargo.lock).
