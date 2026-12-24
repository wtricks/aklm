"""Trainable primitives and explicit reverse-mode derivatives."""

import numpy as np

from aklm.nn.core import Array, Module, Parameter, Tokens


def normal_parameter(shape: tuple[int, ...], rng: np.random.Generator, dtype: str) -> Parameter:
    return Parameter(rng.normal(0.0, 0.02, size=shape).astype(dtype))


class Linear(Module):
    def __init__(self, inputs: int, outputs: int, rng: np.random.Generator, dtype: str):
        self.weight = normal_parameter((inputs, outputs), rng, dtype)
        self.bias = Parameter(np.zeros(outputs, dtype=dtype))
        self._input: Array | None = None

    def forward(self, values: Array, *, training: bool = False) -> Array:
        if training:
            self._input = values
        return values @ self.weight.value + self.bias.value

    def backward(self, grad: Array) -> Array:
        if self._input is None:
            raise RuntimeError("Linear backward requires a training forward.")
        values, self._input = self._input, None
        flat_values = values.reshape(-1, values.shape[-1])
        flat_grad = grad.reshape(-1, grad.shape[-1])
        self.weight.grad += flat_values.T @ flat_grad
        self.bias.grad += flat_grad.sum(axis=0)
        return grad @ self.weight.value.T


class Embedding(Module):
    def __init__(self, size: int, dim: int, rng: np.random.Generator, dtype: str):
        self.weight = normal_parameter((size, dim), rng, dtype)
        self._tokens: Tokens | None = None

    def forward(self, tokens: Tokens, *, training: bool = False) -> Array:
        if training:
            self._tokens = tokens
        return self.weight.value[tokens]

    def backward(self, grad: Array) -> None:
        if self._tokens is None:
            raise RuntimeError("Embedding backward requires a training forward.")
        # Repeated token IDs must accumulate, not overwrite, gradients.
        np.add.at(self.weight.grad, self._tokens, grad)
        self._tokens = None


class LayerNorm(Module):
    def __init__(self, dim: int, dtype: str, epsilon: float = 1e-5):
        self.scale = Parameter(np.ones(dim, dtype=dtype))
        self.bias = Parameter(np.zeros(dim, dtype=dtype))
        self.epsilon = epsilon
        self._cache: tuple[Array, Array] | None = None

    def forward(self, values: Array, *, training: bool = False) -> Array:
        centered = values - values.mean(axis=-1, keepdims=True)
        inverse_std = 1 / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + self.epsilon)
        normalized = centered * inverse_std
        if training:
            self._cache = normalized, inverse_std
        return normalized * self.scale.value + self.bias.value

    def backward(self, grad: Array) -> Array:
        if self._cache is None:
            raise RuntimeError("LayerNorm backward requires a training forward.")
        (normalized, inverse_std), self._cache = self._cache, None
        axes = tuple(range(grad.ndim - 1))
        self.scale.grad += (grad * normalized).sum(axis=axes)
        self.bias.grad += grad.sum(axis=axes)
        scaled = grad * self.scale.value
        return inverse_std * (
            scaled
            - scaled.mean(axis=-1, keepdims=True)
            - normalized * (scaled * normalized).mean(axis=-1, keepdims=True)
        )


class GELU(Module):
    """Tanh approximation to GELU, with its analytical derivative."""

    def __init__(self) -> None:
        self._input: Array | None = None

    def forward(self, values: Array, *, training: bool = False) -> Array:
        if training:
            self._input = values
        return 0.5 * values * (1 + np.tanh((2 / np.pi) ** 0.5 * (values + 0.044715 * values**3)))

    def backward(self, grad: Array) -> Array:
        if self._input is None:
            raise RuntimeError("GELU backward requires a training forward.")
        values, self._input = self._input, None
        factor = (2 / np.pi) ** 0.5
        tanh = np.tanh(factor * (values + 0.044715 * values**3))
        derivative = 0.5 * (1 + tanh) + 0.5 * values * (1 - tanh**2) * factor * (
            1 + 3 * 0.044715 * values**2
        )
        return grad * derivative
