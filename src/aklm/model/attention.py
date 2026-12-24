"""Causal multi-head self-attention."""

import numpy as np

from aklm.config import ModelConfig
from aklm.nn.core import Array, Module
from aklm.nn.functional import softmax
from aklm.nn.layers import Linear


class CausalSelfAttention(Module):
    def __init__(self, config: ModelConfig, rng: np.random.Generator):
        dim = config.embedding_dim
        self.num_heads = config.num_heads
        self.head_dim = dim // self.num_heads
        self.qkv = Linear(dim, 3 * dim, rng, config.dtype)
        self.output = Linear(dim, dim, rng, config.dtype)
        self._cache: tuple[Array, Array, Array, Array] | None = None

    def _split_heads(self, values: Array) -> Array:
        batch, length, _ = values.shape
        return values.reshape(batch, length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _merge_heads(self, values: Array) -> Array:
        batch, _, length, _ = values.shape
        return values.transpose(0, 2, 1, 3).reshape(batch, length, -1)

    def forward(self, values: Array, *, training: bool = False) -> Array:
        qkv = self.qkv.forward(values, training=training)
        query, key, value = (self._split_heads(part) for part in np.split(qkv, 3, axis=-1))
        scores = query @ key.swapaxes(-1, -2) / self.head_dim**0.5
        length = values.shape[1]
        future = np.triu(np.ones((length, length), dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)
        weights = softmax(scores)
        if training:
            self._cache = query, key, value, weights
        return self.output.forward(self._merge_heads(weights @ value), training=training)

    def backward(self, grad: Array) -> Array:
        if self._cache is None:
            raise RuntimeError("Attention backward requires a training forward.")
        (query, key, value, weights), self._cache = self._cache, None
        context_grad = self._split_heads(self.output.backward(grad))
        value_grad = weights.swapaxes(-1, -2) @ context_grad
        weights_grad = context_grad @ value.swapaxes(-1, -2)
        scores_grad = weights * (
            weights_grad - (weights_grad * weights).sum(axis=-1, keepdims=True)
        )
        scores_grad /= self.head_dim**0.5
        query_grad = scores_grad @ key
        key_grad = scores_grad.swapaxes(-1, -2) @ query
        qkv_grad = np.concatenate(
            [self._merge_heads(part) for part in (query_grad, key_grad, value_grad)], axis=-1
        )
        return self.qkv.backward(qkv_grad)
