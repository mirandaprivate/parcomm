# Brakefold scheduling migration

The exact upstream working-tree files are identified in `upstream-sha256.json`;
the Git commit alone does not identify those uncommitted files.

This migration retains F65521/KoalaBear, BLAKE2s, the version-3 proof format,
bounded column batches and recomputation between commitment and opening.
It ports the high-to-low global WHT schedule and applies the diagonal while
the final first-WHT cache tile is resident. Existing field SIMD kernels are
reused; Mersenne-127 arithmetic and upstream BLAKE3 are not transplanted.
Final-tile hash callbacks and huge-page advice have not been ported.

`QAFOLD_WHT_SCHEDULE=dram` selects the unchanged previous encoder;
`local` (the default) selects the migrated encoder. Both compute the same
systematic H D H codeword. Unit tests compare against an independent scalar
oracle, including prepared/unprepared multiplication and multiple workers.

For the new path, the legacy `copy_wht` profiling bucket includes the diagonal
multiplication; `multiplication_wht` contains the second WHT. Their sum remains
the encoding time. Do not compare individual legacy bucket names as though
their boundaries were unchanged.

The four model experiments use 64 prover threads and one independent verifier
thread, one measurement each. Setup, input conversion/loading and claim
generation remain separate. These are public-metadata ParComm measurements,
not zero-knowledge or model-inference measurements. Previous results are
retained. Performance claims require the new measured results.
