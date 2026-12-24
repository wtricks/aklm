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
different NumPy/BLAS implementations. The checkpoint stores named arrays and
the validated model configuration, with a schema version and without pickle.
Load only trusted checkpoint files: there is no resource-limit protection
against extremely large or intentionally malformed archives.

## Tests

- Causal invariance: changing future input tokens cannot affect earlier logits.
- Numerical gradient checks: central finite differences against analytical
  derivatives across each trainable parameter tensor.
- Training convergence: overfit a tiny deterministic sequence.
- Checkpoint round trip: restored logits exactly match current logits.
- Tokenizer Unicode round trip, stable loss, shifted targets, generation,
  parameter count, invalid inputs and non-finite gradients.
