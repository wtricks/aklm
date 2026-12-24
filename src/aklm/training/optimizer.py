"""AdamW optimization and global gradient norm clipping."""

from collections.abc import Iterable

import numpy as np

from aklm.nn.core import Parameter


class AdamW:
    def __init__(
        self,
        parameters: Iterable[tuple[str, Parameter]],
        *,
        learning_rate: float = 0.001,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
    ):
        if not np.isfinite([learning_rate, weight_decay, max_grad_norm]).all():
            raise ValueError("Optimizer settings must be finite.")
        if learning_rate <= 0 or weight_decay < 0 or max_grad_norm <= 0:
            raise ValueError("Invalid optimizer settings.")
        self.parameters = list(parameters)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.steps = 0
        self._first = [np.zeros_like(p.value) for _, p in self.parameters]
        self._second = [np.zeros_like(p.value) for _, p in self.parameters]

    def step(self) -> float:
        norm = float(
            np.sqrt(sum(np.sum(p.grad.astype(np.float64) ** 2) for _, p in self.parameters))
        )
        if not np.isfinite(norm):
            raise FloatingPointError("Non-finite gradient norm; no parameters updated.")
        factor = min(1.0, self.max_grad_norm / max(norm, 1e-12))
        self.steps += 1
        for (_, parameter), first, second in zip(
            self.parameters, self._first, self._second, strict=True
        ):
            grad = parameter.grad * factor
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * grad**2
            update = (first / (1 - 0.9**self.steps)) / (
                np.sqrt(second / (1 - 0.999**self.steps)) + 1e-8
            )
            if parameter.value.ndim >= 2:
                parameter.value *= 1 - self.learning_rate * self.weight_decay
            parameter.value -= self.learning_rate * update
        return norm
