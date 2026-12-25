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
`aklm generate --help`.

Use `--validation-data` to evaluate a separate UTF-8 text file containing at least two
bytes. Validation runs on the first and last steps and every `--eval-every` steps in
between; the interval defaults to `--log-every`. `loss` measures the training batch
before the optimizer update, and `val_loss` measures the mean loss per predicted byte
across the validation file after the update.

If NumPy is already installed, no package installation is necessary to run from source
on Linux/macOS: prefix the above Python commands with `PYTHONPATH=src` and use
`python -m aklm` instead of `aklm`.

## Structure

```text
src/aklm/
  config.py           Validated architecture settings
  nn/                 Parameters, matrix primitives, normalization, loss
  model/              Attention, Transformer blocks, GPT composition
  tokenization/       UTF-8 byte tokenizer
  training/           Datasets, AdamW optimizer, trainer
  generation.py       Autoregressive generation and sampling
  checkpoint.py       Versioned model serialization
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
generation recomputes the context each step. The checkpoint saves model weights and
configuration, not optimizer state; training cannot yet resume exactly.
The byte tokenizer can emit invalid UTF-8 during sampling; decoding replaces invalid
sequences. The CLI supports only UTF-8 byte-token models.

No license has been selected yet. See [architecture](docs/architecture.md) and
[roadmap](docs/roadmap.md).
