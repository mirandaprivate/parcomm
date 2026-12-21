# QAFold benchmarks

For the full Section 6 experiment run `cargo bench --bench qafold -- 8b8`.
For the public-metadata variant run `cargo bench --bench qafold_public -- 8b8`.
Omit the case for a generated example. See the [input conventions](../../README.md#benchmark-prepared-model-inputs).

Run the Cargo aliases from the repository root. The two backends use
separate workspaces to preserve their own `mikros-qafold` sources and
lockfiles. The four targets in `benches/` call the existing CLI code.

| Field | Public metadata | Section 6 native stage |
|---|---|---|
| F65521, 8-bit | `qa8-native` | `qa8-section6` |
| KoalaBear, 16-bit | `qa16-native` | `qa16-section6` |

```bash
umask 077
work=$(mktemp -d)
for target in qa8-native qa16-native qa8-section6 qa16-section6
do
  cargo +1.97.1 "$target" -- demo --output "$work/$target"
  cargo +1.97.1 "$target" -- verify --output "$work/$target"
done
```

Keep the Section 6 output private. To produce the masked proof, follow
[the outer wrapper instructions](../qafold_zk/README.md). The native
`verify` command checks the inner proof only.

For example, the full Cargo command behind `qa8-section6` is

```bash
cargo +1.97.1 bench --locked --manifest-path qafold/f65521/Cargo.toml \
  --features section6 --bench qafold_section6_8bit -- demo --output "$work/another-demo"
```

The [outer workspace](../qafold_zk/README.md) contains its own verifier
gadgets and fixtures. The [evaluation guide](../../ARTIFACT.md) shows
how to select a model profile and verify both stages. The native demo
uses a generated statement and an unblinded opening.
