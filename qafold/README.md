# QAFold backends

| Directory | Role |
|---|---|
| [f65521](f65521/) | Signed 8-bit coefficients over F65521, extension degree 8 |
| [koalabear](koalabear/) | Signed 16-bit BF16 payloads over KoalaBear, extension degree 4 |
| [section6](section6/README.md) | Shared commitments, registration and native opening relation |
| [Native benchmarks](../benchmarks/qafold/README.md) | Cargo entry points for both fields |
| [Outer proof](../benchmarks/qafold_zk/README.md) | Masked registration and opening proofs with joint verification |

Run the [small examples](../ARTIFACT.md#2-verify-small-examples-without-weights)
from the repository root. For Section 6, keep the native proof bundle
private. The [public-metadata implementation](f65521/INTERLEAVED.md)
also supports the historical chunked layout through `--interleave-log 0`.
The [measurement guide](../results/reference/README.md) distinguishes the two
sets of reference results.
