# AKLM

An experimental decoder-only Transformer language model built from scratch using Python
and NumPy. All trainable weights start from random initialization; the project does
not import pretrained weights or use PyTorch, TensorFlow, or an automatic differentiation
engine.

**Status:** v0.1.0 foundation and working CPU reference implementation.

## Quick start

Requirements: Python 3.11+ and NumPy. From the project root:

```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

Train a fresh model on the original tiny demonstration corpus:

```sh
aklm train --data examples/tiny.txt --steps 250 --output artifacts/tiny.npz
aklm generate --model artifacts/tiny.npz --prompt "The sun" --tokens 60 --temperature 0
```

The sample corpus demonstrates learning a repeated pattern, not general knowledge or
assistant capabilities. To use your own authorized UTF-8 text, pass its path to
`--data`. More commands and options are available through `aklm train --help` and
`aklm generate --help`. Pass `--context N` to `aklm generate` to cap each prediction
to the last `N` tokens (`1` through the model's context length; defaults to full context)
while still returning the full original prompt followed by the generated tokens.

Use `--validation-data` to evaluate a separate UTF-8 text file containing at least two
bytes (identical training and validation data, including identical or newline-equivalent
file copies, are rejected; partial dataset overlap is not detected). Validation runs on
the first and last steps and every `--eval-every` steps in between; the interval
defaults to `--log-every`. `loss` measures the training batch before the optimizer
update, `val_loss` measures the mean cross-entropy (in nats) per predicted token after
the update, and `val_bpb` measures bits per predicted byte.

For a fixed seed, data, settings, and NumPy/BLAS environment, **optimization state**
(weights, AdamW moments, step count, and RNG state) is reproducible across uninterrupted
and resumed runs regardless of validation/logging intervals. **Best-checkpoint selection**
depends on which steps were evaluated: because resuming also evaluates `start_step`
(the first step after the checkpoint), a resumed run may evaluate an extra step that an
uninterrupted run skipped and select a different best checkpoint while ending with
identical final optimization state.

`aklm train` saves a single version-2 checkpoint archive containing model weights,
AdamW state, completed step count, batch size, training file SHA-256 checksum, and RNG
state. `aklm generate` reads both version-1 (weights-only) and version-2 checkpoints.
Pass `--checkpoint-every N` to save atomically every `N` total steps (and always at
the final step, without duplicating the write when the final step matches `N`). Pass
`--resume PATH` with `--steps TOTAL` to continue training to a higher total step count;
training data must match the checkpoint checksum, batch size/architecture/optimizer
settings/RNG state are restored from the checkpoint, conflicting explicit overrides and
`--seed` are rejected, and logging/validation flags remain configurable. Pass
`--save-best PATH` with `--validation-data` to atomically save a resumable v2
checkpoint whenever validation loss strictly improves (ties keep the earlier file).
Fresh runs require an unused `--save-best` path; resumes with prior best metadata
verify that the existing best file matches the resume checkpoint and validation text.

To compare learning rates from the same saved state without modifying the source
checkpoint, use `--fork PATH` (mutually exclusive with `--resume`; only `--lr` may
change, and `--output` / `--save-best` must be new paths). Each fork records its
parent checkpoint SHA-256 and tracks `--save-best` independently:

```sh
aklm train --data artifacts/holmes/train.txt \
  --validation-data artifacts/holmes/validation.txt \
  --fork artifacts/holmes-wide-20k/latest.npz \
  --steps 25000 --eval-every 250 --checkpoint-every 500 \
  --output artifacts/holmes-branch-lr3e-3/latest.npz \
  --save-best artifacts/holmes-branch-lr3e-3/best.npz

aklm train --data artifacts/holmes/train.txt \
  --validation-data artifacts/holmes/validation.txt \
  --fork artifacts/holmes-wide-20k/latest.npz \
  --lr 0.001 --steps 25000 --eval-every 250 --checkpoint-every 500 \
  --output artifacts/holmes-branch-lr1e-3/latest.npz \
  --save-best artifacts/holmes-branch-lr1e-3/best.npz
```

To train an optional BPE tokenizer (keeping the byte tokenizer as default) and embed it
automatically in checkpoints for self-contained generation, resume, and fork:

```sh
aklm train-tokenizer \
  --data artifacts/holmes/train.txt \
  --vocab-size 512 \
  --output artifacts/holmes-bpe-512/tokenizer.json

aklm train --data artifacts/holmes/train.txt \
  --validation-data artifacts/holmes/validation.txt \
  --tokenizer artifacts/holmes-bpe-512/tokenizer.json \
  --steps 20000 --eval-every 250 --checkpoint-every 500 \
  --output artifacts/holmes-bpe-512/latest.npz \
  --save-best artifacts/holmes-bpe-512/best.npz
```

For a local interactive file-search loop without loading a model checkpoint:

```sh
aklm chat --data examples/chat_notes.txt
```

`aklm chat` uses ordinary Python keyword matching rather than the neural model, labels
results as "Potentially relevant passages" with exact 1-indexed line numbers, and says
when nothing meets the search threshold. Keyword matching cannot verify whether a
returned passage actually answers the question. Type `quit` or `exit` to leave.

If NumPy is already installed, no package installation is necessary to run from source
on Linux/macOS: prefix the above Python commands with `PYTHONPATH=src` and use
`python -m aklm` instead of `aklm`.

## Structure

```text
src/aklm/
  config.py           Validated architecture settings
  nn/                 Parameters, matrix primitives, normalization, loss
  model/              Attention, Transformer blocks, GPT composition
  tokenization/       UTF-8 byte tokenizer (default) and optional byte-level BPE
  training/           Datasets, evaluation metrics, AdamW optimizer, trainer
  generation.py       Autoregressive generation and sampling
  checkpoint.py       Versioned model and resumable training checkpoints
  chat.py             Local keyword-retrieval chat loop (no neural model)
  cli.py              Command-line interface and input validation
tests/                Unit, numerical-gradient, and integration tests
docs/                 Architecture and roadmap
examples/             Minimal original training corpus
.github/workflows/    Automated quality and regression checks
```

The default model has 34,816 parameters, with 2 Transformer blocks, 4 attention heads,
32-dimensional embeddings, a 32-token context, and a 256-token byte vocabulary.

## Design scope

This version has true causal self-attention, learned token/position embeddings,
pre-normalization, residual connections, GELU, cross-entropy, explicit backward
derivatives, AdamW, gradient clipping, and greedy or top-k generation. It supports
float32 and float64 for the architecture. It uses no network during training or
inference. NumPy supplies array operations, not the architecture or gradients.

CPU NumPy is intended as a readable mathematical reference, not a modern
large-scale training engine. Dense attention has quadratic context cost and
generation recomputes the context each step. Version-1 checkpoints store model weights
and configuration (with embedded tokenizer metadata when required for BPE models).
Version-2 training checkpoints additionally store AdamW state, completed step count,
batch size, raw training-file SHA-256 checksum, RNG state, and optional best-validation,
fork, and BPE tokenizer metadata for exact resume and forking. Note a downgrade
limitation: older byte-only builds must not resume BPE checkpoints.

The byte tokenizer is the default; an optional byte-level BPE tokenizer can be trained
with `aklm train-tokenizer` and embedded directly in checkpoints for self-contained
generation, resume, and fork. Both tokenizers can emit invalid UTF-8 during sampling;
decoding replaces invalid sequences. `aklm chat` is a separate pure-Python keyword
retrieval utility and does not invoke the neural language model or verify whether a
returned passage answers the question.

No license has been selected yet. See [architecture](docs/architecture.md) and
[roadmap](docs/roadmap.md).
