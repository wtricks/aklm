# Architecture

## Dependency direction

The model depends on numerical primitives and configuration, not on training or
file I/O. Training and generation depend on the model. CLI owns orchestration.

## Model tensor flow

| Stage | Shape |
|---|---|
| Integer token IDs | B × T |
| Token embeddings + position embeddings | B × T × D |
| Attention Q, K, V | B × H × T × (D/H) |
| Causal attention probabilities | B × H × T × T |
| Attention output + residual | B × T × D |
| Feed-forward intermediate | B × T × F |
| Transformer block output | B × T × D |
| Final layer normalization | B × T × D |
| Vocabulary logits | B × T × V |

B=batch size, T=sequence length, D=embedding dimension, H=attention heads,
F=feed-forward dimension, V=vocabulary size.

Each block is pre-normalized:

1. Normalize input, apply masked multi-head self-attention, add residual.
2. Normalize result, apply linear → GELU → linear, add residual.

For causal attention, score(i,j) is masked to negative infinity when j > i. Softmax
therefore gives future positions zero probability.
The head dimension scales the dot product by 1/sqrt(D/H).

## Training contract

The dataset creates input windows and next-token targets offset by one position.
The model returns unnormalized logits. Mean token cross-entropy supplies the
gradient at those logits. Every trainable primitive implements its derivative
analytically, and the model propagates gradients in reverse block order.
Parameters own accumulation buffers. The trainer clears them before forward,
calls backward once, and updates with AdamW and global gradient clipping.

Training forwards cache intermediate arrays until backward. Do not mutate
inputs or model weights between the two calls. A model instance is not designed
for concurrent or interleaved training. Ordinary inference does not overwrite
its training caches. A training forward may be followed by inference before
backward, but not by another training forward.

## Reproducibility and state

All random initialization, batch sampling and generation accept deterministic
seeds. Exact cross-platform numerical results are not guaranteed across
different NumPy/BLAS implementations. Checkpoints store named arrays and the
validated model configuration, with a schema version (`1` for weights-only, `2`
for resumable training state) and without pickle. Load only trusted checkpoint
files: there is no resource-limit protection against extremely large or
intentionally malformed archives.

### Optimization-state vs. best-checkpoint reproducibility

- **Optimization-state reproducibility:** Given the same seed, normalized
  training text, batch size, architecture, optimizer settings, and NumPy/BLAS
  environment, model weights, AdamW moment buffers, optimizer step count, and
  RNG state are identical between uninterrupted and resumed runs. Validation
  evaluation does not mutate model weights, gradients, optimizer state, or RNG
  state.
- **Best-checkpoint reproducibility:** Best-checkpoint selection depends on the
  exact set of evaluated steps (`start_step`, multiples of `--eval-every`, and
  the final `--steps`) and the validation file. Because resuming always
  evaluates `start_step`, a resumed run may evaluate a step skipped by an
  uninterrupted run and select a different best checkpoint even though its final
  optimization state matches bit-for-bit.

### Checkpoint provenance and downgrade compatibility limitations (no schema change yet)

1. `data_sha256` and `validation_sha256` hash raw file bytes, whereas UTF-8
   decoding normalizes line endings (`\r\n`/`\r` → `\n`). Identical text stored
   with different line endings produces matching tokens but different checksums.
2. Identical-content rejection catches the same file path, byte-for-byte copies,
   and newline-normalized copies, but does **not** detect partial dataset overlap
   between training and validation files.
3. `fork.source_path` records the literal CLI path string, which can become
   stale after moving or renaming files (though `fork.source_sha256` pins exact
   bytes).
4. `fork` stores only the immediate parent checkpoint; multi-hop lineage
   requires retaining and inspecting intermediate checkpoints.
5. `training` metadata omits `initial_seed`, `eval_every`, `log_every`, and
   runtime versions (Python, NumPy, Git commit).
6. **Downgrade compatibility:** Older byte-only implementations of AKLM do not
   understand embedded BPE tokenizer metadata and must **not** resume BPE
   checkpoints. Schema compatibility/versioning for BPE checkpoints is
   prioritized for milestone M1b.

A future schema revision (reviewed before implementation) could add an optional
`provenance` record carrying `run_id`, `normalized_data_sha256`, `initial_seed`,
`eval_schedule`, runtime versions, and a bounded parent-lineage list.

### Neural model vs. keyword retrieval

`aklm train` and `aklm generate` operate on the causal Transformer neural
language model. `aklm chat` (`src/aklm/chat.py`) is an ordinary Python lexical
keyword-retrieval loop over a UTF-8 file: it does not run the neural model,
returns `"Potentially relevant passages"` with exact 1-indexed line numbers, and
cannot verify whether a passage actually answers the user's question.

### Evaluation metrics

- `val_loss`: mean cross-entropy (in nats) per predicted **token**.
- `val_bpb`: bits per predicted **byte** (`total_nats / (predicted_bytes * ln(2))`).

## Tests

- Causal invariance: changing future input tokens cannot affect earlier logits.
- Numerical gradient checks: central finite differences against analytical
  derivatives across each trainable parameter tensor.
- Training convergence: overfit a tiny deterministic sequence.
- Checkpoint round trip: restored logits exactly match current logits.
- Tokenizer Unicode round trip, stable loss, shifted targets, generation,
  parameter count, invalid inputs and non-finite gradients.
