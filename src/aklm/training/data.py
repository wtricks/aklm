"""Next-token language modeling datasets."""

from collections.abc import Iterator

import numpy as np

from aklm.nn.core import Tokens


class TokenDataset:
    def __init__(self, tokens: Tokens, context_length: int):
        if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError("Expected a one-dimensional integer token array.")
        if context_length <= 0 or tokens.size < 2:
            raise ValueError("Dataset must contain at least two tokens and positive context.")
        self.tokens = tokens
        self.context_length = context_length

    def batch(self, batch_size: int, rng: np.random.Generator) -> tuple[Tokens, Tokens]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.tokens.size <= self.context_length:
            raise ValueError("Dataset must contain more tokens than the context length.")
        starts = rng.integers(0, self.tokens.size - self.context_length, size=batch_size)
        indices = starts[:, None] + np.arange(self.context_length)
        return self.tokens[indices], self.tokens[indices + 1]

    def iter_batches(self, batch_size: int) -> Iterator[tuple[Tokens, Tokens]]:
        """Yield deterministic, non-overlapping batches covering every predicted token."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        total_targets = self.tokens.size - 1
        num_full = total_targets // self.context_length
        for offset in range(0, num_full, batch_size):
            batch_end = min(offset + batch_size, num_full)
            starts = np.arange(offset, batch_end) * self.context_length
            indices = starts[:, None] + np.arange(self.context_length)
            yield self.tokens[indices], self.tokens[indices + 1]
        remainder = total_targets % self.context_length
        if remainder > 0:
            start = num_full * self.context_length
            indices = np.arange(start, total_targets)[None, :]
            yield self.tokens[indices], self.tokens[indices + 1]
