"""Pre-normalized Transformer block with residual connections."""

import numpy as np

from aklm.config import ModelConfig
from aklm.model.attention import CausalSelfAttention
from aklm.nn.core import Array, Module
from aklm.nn.layers import GELU, LayerNorm, Linear


class FeedForward(Module):
    def __init__(self, config: ModelConfig, rng: np.random.Generator):
        dim, hidden = config.embedding_dim, config.feedforward_dim
        self.expand = Linear(dim, hidden, rng, config.dtype)
        self.activation = GELU()
        self.contract = Linear(hidden, dim, rng, config.dtype)

    def forward(self, values: Array, *, training: bool = False) -> Array:
        values = self.expand.forward(values, training=training)
        values = self.activation.forward(values, training=training)
        return self.contract.forward(values, training=training)

    def backward(self, grad: Array) -> Array:
        return self.expand.backward(self.activation.backward(self.contract.backward(grad)))


class TransformerBlock(Module):
    def __init__(self, config: ModelConfig, rng: np.random.Generator):
        self.attention_norm = LayerNorm(config.embedding_dim, config.dtype)
        self.attention = CausalSelfAttention(config, rng)
        self.feedforward_norm = LayerNorm(config.embedding_dim, config.dtype)
        self.feedforward = FeedForward(config, rng)

    def forward(self, values: Array, *, training: bool = False) -> Array:
        normalized = self.attention_norm.forward(values, training=training)
        values = values + self.attention.forward(normalized, training=training)
        normalized = self.feedforward_norm.forward(values, training=training)
        return values + self.feedforward.forward(normalized, training=training)

    def backward(self, grad: Array) -> Array:
        grad = grad + self.feedforward_norm.backward(self.feedforward.backward(grad))
        return grad + self.attention_norm.backward(self.attention.backward(grad))
