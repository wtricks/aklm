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
different NumPy/BLAS implementations. Current writers produce schema V3
(`kind="weights"`) for model-only saves and schema V4 (`kind="training"`) for
resumable training checkpoints, both with an explicit tokenizer descriptor and
without pickle. Legacy V1/V2 archives remain readable for compatibility. Load
only trusted checkpoint files: there is no resource-limit protection against
extremely large or intentionally malformed archives.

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

### Checkpoint schema compatibility matrix

| Version | Archive kind | Reader behavior | Writer behavior |
|---|---|---|---|
| V1 | Legacy weights | Load for inference | Read only |
| V2 | Legacy training | Load for inference, resume (distinct `--output`), or fork | Read only |
| V3 | `weights` | Load for inference | All new model-only saves |
| V4 | `training` | Load for inference, resume (in-place allowed), or fork | All new training, periodic, final, and best saves |

In V3 and V4, `metadata["tokenizer"]` is mandatory and represents byte
(`{"type": "byte", "vocab_size": 256}`), BPE (`{"type": "bpe", "vocab_size": ..., "merges": [...], "sha256": "..."}`,
including zero-merge BPE with 256 IDs), and tokenizer-free small-vocabulary
models (`{"type": "none", "vocab_size": 1..256}`) distinctly. Tokenizer-free
archives support weight loading through `load_model()`. For tokenizer-free V4
archives, `load_training_checkpoint()` also restores training state with
`tokenizer=None`. Text generation and CLI training continuation require a usable
tokenizer. Legacy V1/V2 byte
archives without `tokenizer` remain readable; missing tokenizer metadata when
`vocab_size > 256` is rejected.

V2 resume into V4 requires a distinct `--output` path and rejects same-path,
relative, symlink, and hard-link aliases (via resolved path and
`os.path.samefile`) before any write or best-file copy. V4 in-place resume
remains supported.

### V4 bounded provenance contract

V4 archives require `metadata["provenance"]` with these exact keys (no extras
or missing fields):

| Field | Type / Nullability | Rules |
|---|---|---|
| `run_id` | non-empty `str` | UUIDv4 hex generated independently of training/sampling RNGs; retained on V4 resume, new on fresh/fork/legacy V2 resume |
| `origin` | `str` | One of `"fresh"`, `"resume"`, `"fork"`, `"legacy_resume"`, `"unknown"` |
| `prior_run_id` | `str \| null` | Non-empty if present; `null` for `fresh`, unknown legacy history, or direct API saves |
| `source_sha256` | 64-char hex `str \| null` | Immediate source archive SHA-256 hashed before any in-place write; `null` for `fresh`; required for `resume`/`fork`/`legacy_resume`. On a new fork it matches `fork.source_sha256`; on a later V4 resume of that fork it identifies the immediate resume archive and may differ from `fork.source_sha256` |
| `initial_seed` | exact `int \| null` | Initial seed when known; `null` for legacy V2 resume or direct API saves (booleans rejected) |
| `invocation_start_step` | exact `int \| null` | `1 <= start <= completed_steps` when known |
| `invocation_target_steps` | exact `int \| null` | `>= completed_steps` and `>= invocation_start_step` when known |
| `eval_enabled` | `bool \| null` | `true` / `false` for CLI runs; `null` when unknown in direct API saves |
| `eval_every` | exact `int \| null` | Positive integer iff `eval_enabled` is `true`; otherwise `null` |
| `validation_sha256` | 64-char hex `str \| null` | Raw validation-file SHA-256 iff `eval_enabled` is `true`; otherwise `null` |
| `python_version` | non-empty `str` | `platform.python_version()` |
| `numpy_version` | non-empty `str` | `numpy.__version__` |

Provenance describes **trusted** archives only: it provides no cryptographic
tamper protection and no cross-platform bit-exactness guarantee. Historical
V1/V2 BPE archives carry downgrade risk because older byte-only binaries may
silently accept them; V3/V4 archives explicitly fail schema validation in those
binaries.

### Known caveats

1. `data_sha256` and `validation_sha256` hash raw file bytes, whereas UTF-8
   decoding normalizes line endings (`\r\n`/`\r` → `\n`).
2. Identical-content rejection catches the same file path, byte-for-byte copies,
   and newline-normalized copies, but does **not** detect partial dataset overlap
   between training and validation files.
3. `fork.source_path` is a location hint; relocating checkpoints remains supported
   because `source_sha256` pins exact bytes.
4. `fork` stores only the immediate parent checkpoint (1 hop).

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
