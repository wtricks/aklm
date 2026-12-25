"""Autoregressive token generation with optional top-k sampling."""

import numpy as np

from aklm.model.gpt import GPT
from aklm.nn.functional import softmax


def generate(
    model: GPT,
    prompt: list[int],
    *,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int | None = None,
    seed: int = 0,
    context_length: int | None = None,
) -> list[int]:
    if not prompt:
        raise ValueError("Prompt must not be empty.")
    if max_new_tokens < 0 or not np.isfinite(temperature) or temperature < 0:
        raise ValueError("Invalid generation settings.")
    if top_k is not None and not 1 <= top_k <= model.config.vocab_size:
        raise ValueError("top_k must be between 1 and the vocabulary size.")
    if context_length is None:
        window = model.config.context_length
    elif type(context_length) is not int or not 1 <= context_length <= model.config.context_length:
        raise ValueError(
            f"context_length must be an integer between 1 and {model.config.context_length}."
        )
    else:
        window = context_length
    if any(token < 0 or token >= model.config.vocab_size for token in prompt):
        raise ValueError("Prompt token out of vocabulary.")
    rng = np.random.default_rng(seed)
    tokens = list(prompt)
    for _ in range(max_new_tokens):
        context = np.array([tokens[-window:]], dtype=np.int64)
        logits = model.forward(context)[0, -1]
        if temperature == 0:
            token = int(np.argmax(logits))
        else:
            candidates = np.arange(logits.size)
            if top_k is not None:
                candidates = np.argpartition(logits, -top_k)[-top_k:]
            selected = logits[candidates].astype(np.float64)
            probabilities = softmax((selected - selected.max()) / temperature)
            token = int(rng.choice(candidates, p=probabilities))
        tokens.append(token)
    return tokens
