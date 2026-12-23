# From the paper to the implementation

Start at the two Section 6 drivers. Both consume the same logical ordering of
matrix entries. They have different proof formats and verification interfaces.
[ARTIFACT.md](ARTIFACT.md) gives commands for both.

| Paper operation | ParComm with Jolt/Dory | ParComm with QAFold |
|---|---|---|
| Run one commitment and opening | [Dory driver](benchmarks/dory/benches/experiment.rs) | [Native driver](qafold/section6/example.rs) and [outer driver](benchmarks/qafold_zk/src/main.rs) |
| Set public bounds | [Section6PublicCapacity](batch/src/section6_data.rs) | [Capacity profiles](benchmarks/qafold_zk/model-capacities.json) and [shape layout](qafold/section6/shape.rs) |
| Construct the bucketed value array (BVA) | [Matrix collection](batch/src/matrix_collection.rs) and [BVA](batch/src/bva.rs) | [Shared converter](preprocessing/modelconvert.py) and [model interface](qafold/section6/protocol.rs) |
| Commit and check shape | [Shape relation](batch/src/validity_shape.rs) | [Shape registration](qafold/section6/shape_validity.rs) and [registration layout](qafold/section6/reg_layout.rs) |
| Convert MLE claims to tensor basis vector (TBV) claims | [Point conversion](batch/src/validity_point.rs) and [hidden lookups](batch/src/hidden_logup.rs) | [Tables](qafold/section6/tables.rs), [reduction](qafold/section6/reduction.rs) and [lookups](qafold/section6/logup.rs) |
| Reduce the inner product and check the terminal claim | [Packed EO-LiteBullet](batch/src/hidden_packed_eo.rs) and [terminal relation](batch/src/validity_final.rs) | [F65521](qafold/f65521/src/) and [KoalaBear](qafold/koalabear/src/) field implementations |
| Open auxiliary commitments | [Claim collection](batch/src/section6_claim_collection.rs) and [final opening](batch/src/section6_final_opening.rs) | [Direct RS-Ligero](qafold/section6/aux_pcs.rs) and [geometry](qafold/section6/ligero_profile.rs) |
| Verify the statement | [Validity protocol](batch/src/validity_protocol.rs) | [Registered verifier](benchmarks/qafold_zk/src/section6_api.rs) |

Both backends open projections of the full committed dyadic tiles.
The encoder fills boundary padding with zeros. If an application requires
a canonical zero extension, it must check it when accepting the value
commitment. The opening relation alone does not certify those zeros.

## Jolt/Dory

Follow `commit_validity_collection_with_capacity`, `prove_validity_opening`
and `verify_validity_opening` in the validity protocol. The reported Dory
benchmark includes the shape proof in the opening. For reuse, the library
also exposes `prove_shape_registration` and `verify_commit_registration`.
The latter returns a registered statement for `verify_registered_opening`.

The [driver modules](benchmarks/dory/benches/experiment/) separate argument
handling, input preparation, memory monitoring and reporting. The
[integration tests](benchmarks/dory/tests/dory_benchmark.rs) check small
instances and proof component sizes.

## QAFold and the outer proof

1. The [native protocol](qafold/section6/protocol.rs) builds the model,
   proves registration, binds the query commitments and proves the opening.
   The shape tree is shared across registration and opening. The large value
   opening uses QAFold. The smaller auxiliary tables use direct RS-Ligero.
2. The outer verifier circuits check [registration](benchmarks/qafold_zk/opening_gadgets/section6_shape.rs)
   and [opening](benchmarks/qafold_zk/opening_gadgets/section6.rs). The
   [wrapper](benchmarks/qafold_zk/src/section6.rs) produces a masked proof
   for each. The unblinded inner proofs and witnesses stay private.
3. `RegisteredVerifier::new` checks registration against an application-supplied
   prior. `RegisteredVerifier::verify` checks each opening against an expected
   statement. The [trust assumptions](qafold/section6/README.md#what-a-verifier-needs-to-trust)
   explain what an application must authenticate and what padding is covered.

The [v6 verifier](benchmarks/qafold_zk/README.md#public-inputs-in-the-online-verifier)
checks the preprocessed Shift and Spartan matrix evaluations without
scanning the matrices. At fixed security the index checks are polylogarithmic
in index size. Evaluating the Spartan public input still takes linear work
in the live transcript prefix plus logarithmic work in the padded width.

The benchmarks generate their own application records for testing. Treat
execution time, memory use and local logs as private. The published capacity
is an upper bound. Synthetic verification tests exercise implementation
behavior and do not establish a general security theorem.

## Measurements

[The metric definitions](results/reference/README.md) specify which phases
enter the first-use and per-opening columns. [The table generator](scripts/summarize.py)
checks acceptance markers and measurement totals before rendering all seven
[paper tables](results/paper-tables.md). The [run checker](scripts/check_run.py)
recomputes first-use metrics from the outputs of a new Cargo run.
It leaves the release records untouched.
The [standalone comparisons](benchmarks/README.md) use separate drivers and
measurement boundaries.

## Maintaining the artifact

Keep protocol code in the libraries and workload-specific input handling
and resource reporting in the benchmarks. Document the public capacity,
private inputs and returned statement when adding a protocol entry point.
Keep vendor snapshots and prepared verifier adapters separate from format
sweeps. Recompute published tables only from the corresponding measurement
records.

Run `bash scripts/check-style.sh` from the repository root. This checks
first-party protocol and benchmark Rust code, the Python drivers, Bash
entry points and C++ adapters. The check uses rustfmt for each pinned
toolchain, Ruff, shfmt, ShellCheck and clang-format. The following versions
were used for the release checks.

```bash
rustup component add rustfmt clippy --toolchain nightly-2026-03-21
rustup component add rustfmt --toolchain 1.97.1
python3 -m pip install ruff==0.17.8 shfmt-py==4.3.0 shellcheck-py==0.11.0.1 clang-format==23.1.8
bash scripts/check-style.sh
cargo clippy --locked -p batch -p parcomm-dory-bench --all-targets
python3 scripts/summarize.py --check
```

Use a separate virtual environment for formatting tools. The
[functional tests](README.md#tests-and-builds) build and run the protocol
code independently of the style checks.

### Preparing an anonymous review copy

Review the tracked changes, including new measurement files, before
committing the release. From a clean checkout, export the committed tree
without Git history, local benchmark runs or build products. Passing the
tree object also omits the commit ID from the tar header.

```bash
set -eo pipefail
test -z "$(git status --porcelain)"
review=$(mktemp -d)
git archive --format=tar 'HEAD^{tree}' | tar -xf - -C "$review"
(cd "$review" && python3 scripts/summarize.py --check)
```

Inspect the exported files for identifying information and retain all
third-party licenses. A normal clone includes earlier commits.
