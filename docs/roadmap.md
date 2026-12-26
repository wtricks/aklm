# Development roadmap

Each milestone requires review and regression checks before further changes.
Do not commit or tag until the project owner approves.

| Milestone | Scope | Status |
|---|---|---|
| M0 | Repository foundation, standards, CI, formatting, CPU reference Transformer | Completed (`main`) |
| M1 | Validation loss (`val_loss` per token), exact V2 resume, atomic periodic saves, `--save-best`, `--fork` learning-rate branches, optional byte-level BPE tokenizer and `val_bpb` (bits per predicted byte), generation `--context` limit, `aklm chat` keyword retrieval | Completed (`main`) |
| M1a | Data and resume contract hardening: reject identical train/val data (same path, byte copy, CRLF/LF copy), preserve raw-byte checksum semantics and evaluation scheduling, verify resume with validation enabled, document reproducibility and provenance limitations (no schema change) | Completed (`e83ff25` on `feature/m1a-training-reliability`) |
| M1b | Checkpoint schema compatibility and provenance: V3/V4 writers with explicit tokenizer descriptors, bounded V4 provenance record, legacy V1/V2 read compatibility, distinct-path V2→V4 migration, V4 recovery for missing legacy best checkpoints, and downgrade rejection verified against `32282e7` | Completed (`feature/m1a-training-reliability`) |
| M2 | Inference efficiency: KV cache, benchmarks, batched generation | Proposed |
| M3 | Performance backend: investigate optimized tensor kernels and GPU integration | Proposed |
| M4 | Scaling experiments: profile resource needs; expand model and data gradually | Proposed |

The CPU NumPy reference implementation remains the correctness baseline for any
optimized implementation. Avoid premature backend abstractions until actual
performance measurements justify them.
