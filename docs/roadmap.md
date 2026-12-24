# Development roadmap

Each phase should have a review and regression checks before further changes.
Do not commit or tag until the project owner approves.

| Phase | Scope | Exit condition |
|---|---|---|
| 0 | Repository and standards | Package, tests, documentation, CI, formatting config |
| 1 | CPU reference Transformer | Verified forward/backward, training, generation, weights |
| 2 | Training reliability | Held-out evaluation, metrics, exact resume, data pipeline |
| 3 | Tokenization and text data | Trainable subword tokenizer, documented dataset ingestion |
| 4 | Inference efficiency | KV cache, benchmarks, batched generation |
| 5 | Performance backend | Investigate optimized tensor kernels and GPU integration |
| 6 | Scaling experiments | Profile resource needs; expand model and data gradually |

Phases 0 and 1 are implemented in this initial checkpoint. Later phases are
proposals, not completed functionality. The reference implementation remains
the correctness baseline for optimized implementations. Avoid premature backend
abstractions until actual performance measurements justify them.
