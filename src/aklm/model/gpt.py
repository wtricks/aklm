"""Decoder-only Transformer language model."""

import numpy as np

from aklm.config import ModelConfig
from aklm.model.block import TransformerBlock
from aklm.nn.core import Array, Module, Tokens
from aklm.nn.layers import Embedding, LayerNorm, Linear


class GPT(Module):
    def __init__(self, config: ModelConfig, *, seed: int = 0):
        self.config = config
        rng = np.random.default_rng(seed)
        self.token_embedding = Embedding(config.vocab_size, config.embedding_dim, rng, config.dtype)
        self.position_embedding = Embedding(
            config.context_length, config.embedding_dim, rng, config.dtype
        )
        self.blocks = [TransformerBlock(config, rng) for _ in range(config.num_layers)]
        self.final_norm = LayerNorm(config.embedding_dim, config.dtype)
        self.lm_head = Linear(config.embedding_dim, config.vocab_size, rng, config.dtype)
        self._pending_shape: tuple[int, ...] | None = None

    def forward(self, tokens: Tokens, *, training: bool = False) -> Array:
        """Map integer IDs [batch, time] to logits [batch, time, vocab]."""
        if tokens.ndim != 2 or tokens.size == 0:
            raise ValueError("Expected nonempty [batch, time] tokens.")
        if not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError("Tokens must be integers.")
        if tokens.shape[1] > self.config.context_length:
            raise ValueError("Sequence exceeds context length.")
        if np.any(tokens < 0) or np.any(tokens >= self.config.vocab_size):
            raise ValueError("Token ID out of vocabulary.")
        if training and self._pending_shape is not None:
            raise RuntimeError("Complete backward before another training forward.")
        positions = np.arange(tokens.shape[1])
        values = self.token_embedding.forward(tokens, training=training)
        values = values + self.position_embedding.forward(positions, training=training)
        for block in self.blocks:
            values = block.forward(values, training=training)
        values = self.final_norm.forward(values, training=training)
        logits = self.lm_head.forward(values, training=training)
        if training:
            self._pending_shape = logits.shape
        return logits

    def backward(self, grad_logits: Array) -> None:
        if self._pending_shape is None or grad_logits.shape != self._pending_shape:
            raise ValueError("Gradient must match a pending training forward.")
        grad = self.final_norm.backward(self.lm_head.backward(grad_logits))
        for block in reversed(self.blocks):
            grad = block.backward(grad)
        self.token_embedding.backward(grad)
        self.position_embedding.backward(grad.sum(axis=0))
        self._pending_shape = None
