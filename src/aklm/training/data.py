"""Next-token language modeling datasets."""

import numpy as np

from aklm.nn.core import Tokens


class TokenDataset:
    def __init__(self, tokens: Tokens, context_length: int):
        if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError("Expected a one-dimensional integer token array.")
        if context_length <= 0 or tokens.size <= context_length:
            raise ValueError("Dataset must contain more tokens than the context length.")
        self.tokens = tokens
        self.context_length = context_length

    def batch(self, batch_size: int, rng: np.random.Generator) -> tuple[Tokens, Tokens]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        starts = rng.integers(0, self.tokens.size - self.context_length, size=batch_size)
        indices = starts[:, None] + np.arange(self.context_length)
        return self.tokens[indices], self.tokens[indices + 1]
