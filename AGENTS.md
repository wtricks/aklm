# Development conventions

- Python 3.11+, NumPy only at runtime. No pretrained models or deep learning framework
  in the reference implementation.
- Keep tensor primitives in nn/, architecture in model/, tokenization separate,
  and optimization/data orchestration in training/.
- Use type annotations on public APIs, focused docstrings for non-obvious contracts,
  descriptive names, and explicit shapes at mathematical boundaries.
- Prefer small composable functions and classes; keep CLI concerns out of model code.
- Preserve causal masking and test any changes to gradient formulas with finite differences.
- Run: python -m unittest discover -s tests -v (with package installed or PYTHONPATH=src).
- Run: ruff check . and ruff format --check . when dev dependencies are installed.
- Never silently change checkpoint schema, tokenizer IDs, or model semantics.
- No generated checkpoints, datasets, environments, or caches in Git.
- Do not commit or tag without explicit user approval.
