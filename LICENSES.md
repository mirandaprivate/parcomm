# Attribution and licenses

## Workspace and benchmark sources

The [workspace manifest](Cargo.toml) declares `MIT/Apache-2.0` under
`[workspace.package]`. The [MIT](poly-commit/LICENSE-MIT) and
[Apache 2.0](poly-commit/LICENSE-APACHE) texts apply to packages that
declare or inherit those terms. The [mat manifest](mat/Cargo.toml), for
example, inherits the workspace license. This inventory makes no additional
license grant for code or data without a declaration.

Both copies of `poly-commit` 0.5.0 credit the arkworks contributors. The
[main library](poly-commit/Cargo.toml) carries the two texts linked above.
The [Hyrax snapshot](benchmarks/hyrax/native-poly-commit/Cargo.toml) carries
the same [MIT](benchmarks/hyrax/native-poly-commit/LICENSE-MIT) and
[Apache 2.0](benchmarks/hyrax/native-poly-commit/LICENSE-APACHE) texts.

## Bundled third-party sources

| Source | License texts and attribution |
|---|---|
| Jolt | [MIT](third_party/jolt/LICENSE-MIT) and [Apache 2.0](third_party/jolt/LICENSE-APACHE) |
| arkworks | [MIT](third_party/arkworks/LICENSE-MIT) and [Apache 2.0](third_party/arkworks/LICENSE-APACHE) |
| [Patched ark-ec](vendor/ark-ec/PATCHES.md) | [MIT](vendor/ark-ec/LICENSE-MIT) and [Apache 2.0](vendor/ark-ec/LICENSE-APACHE) |
| spongefish | [MIT](third_party/spongefish/LICENSE-MIT) and [Apache 2.0](third_party/spongefish/LICENSE-APACHE) |
| [Binius64](third_party/binius64/README.md) | [MIT](third_party/binius64/LICENSE-MIT.txt) and [Apache 2.0](third_party/binius64/LICENSE-Apache-2.0.txt) |
| QAFold | MIT notices for [F65521](qafold/f65521/vendor/qafold/LICENSE_MIT) and [KoalaBear](qafold/koalabear/vendor/qafold/LICENSE_MIT) |
| FlashProve shared blocks | [Apache 2.0](benchmarks/flashprove/upstream/LICENSE), [NOTICE](benchmarks/flashprove/upstream/NOTICE) and [third-party credits](benchmarks/flashprove/upstream/THIRD_PARTY.md) |

The [F65521](qafold/f65521/vendor/blake2s_simd/Cargo.toml) and
[KoalaBear](qafold/koalabear/vendor/blake2s_simd/Cargo.toml) copies of
`blake2s_simd` 0.5.4 retain Jack O'Connor's author credit and the
[MIT](poly-commit/LICENSE-MIT) declaration. The link gives the standard
license terms. The [source package](PROVENANCE.md#blake2s_simd) contains
no separate license file or copyright notice.

Keep upstream attribution with the corresponding sources. Model weights
must be obtained separately under the model owner's terms. This distribution
retains third-party credits and the [reference measurements](results/reference/README.md).
It excludes raw machine logs, model weights and proof bundles.
