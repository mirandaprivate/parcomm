# Optional tiled variable-base leaves

Use `python3 -B prepare.py TREE` on a disposable wrapper prepared through
`../karatsuba/prepare.py`. The existing v11 default stays unchanged.
This patch only changes the prover's variable-base exponentiation witness.
It advances 64 independent packed squaring chains in a tile, writes
contiguous runs within each of 64 bit planes and fills publicly padded
tiles with the multiplicative identity. The last live tile zero-extends
the exponent words. Selection inside each live tile remains masked and
keeps the original leaf order.

## Single-run kernel check

Run `bash run.sh PREPARED_V11_TREE NEW_DIRECTORY` with the local Rust 1.97.1
dependencies, GNU time and Python. The script copies the tree to a new
directory outside the source. It uses the existing deterministic
[integer multiplication driver](../intmul/check_intmul.rs) with its plain
test channel. Both builds prove the same word products and the candidate
must reproduce the entire reference transcript byte for byte. The check
also independently verifies each transcript.

On WSL, Intel Core i7-8700K, four Rayon threads, native release builds, the
18 checks for packed widths 1, 2, 4 and both larger checks passed. Each size
was run once, baseline first. Times include the IntMul prover and test
channel finalization. Peak RSS covers the whole test process. These are
isolated synthetic measurements, separate from the masked outer proof.

| Active rows | Padded rows | v11 seconds | Tiled seconds | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1,000,003 | 1,048,576 | 2.24964 | 2.21534 | −1.52% |
| 600,001 | 1,048,576 | 2.41344 | 2.45475 | +1.71% |

The two measured changes point in different directions. Leave the patch
optional pending profiling on the intended hardware.
[Measurements and hashes](measurements.csv) include the executable and
test transcript SHA-256 values.
