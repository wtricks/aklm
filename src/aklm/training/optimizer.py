"""AdamW optimization and global gradient norm clipping."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from aklm.nn.core import Array, Parameter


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

    def state_dict(self) -> tuple[dict[str, Any], list[Array], list[Array]]:
        """Return JSON-serializable optimizer metadata and copies of moment buffers."""
        metadata: dict[str, Any] = {
            "type": "adamw",
            "learning_rate": float(self.learning_rate),
            "weight_decay": float(self.weight_decay),
            "max_grad_norm": float(self.max_grad_norm),
            "steps": int(self.steps),
        }
        return metadata, [m.copy() for m in self._first], [v.copy() for v in self._second]

    def load_state_dict(
        self,
        metadata: Mapping[str, Any],
        first: Sequence[Array],
        second: Sequence[Array],
    ) -> None:
        """Validate and restore optimizer settings, step count, and moment buffers."""
        if metadata.get("type") != "adamw":
            raise ValueError("Unsupported optimizer type in checkpoint.")
        steps = metadata.get("steps")
        if type(steps) is not int or steps < 0:
            raise ValueError("Invalid optimizer step count in checkpoint.")
        learning_rate = metadata.get("learning_rate")
        weight_decay = metadata.get("weight_decay")
        max_grad_norm = metadata.get("max_grad_norm")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in (learning_rate, weight_decay, max_grad_norm)
        ):
            raise ValueError("Invalid optimizer settings in checkpoint.")
        if not np.isfinite([learning_rate, weight_decay, max_grad_norm]).all():
            raise ValueError("Optimizer settings in checkpoint must be finite.")
        if learning_rate <= 0 or weight_decay < 0 or max_grad_norm <= 0:
            raise ValueError("Invalid optimizer settings in checkpoint.")
        if len(first) != len(self.parameters) or len(second) != len(self.parameters):
            raise ValueError("Optimizer buffer count does not match model parameters.")
        restored_first: list[Array] = []
        restored_second: list[Array] = []
        for (name, parameter), m_buf, v_buf in zip(self.parameters, first, second, strict=True):
            for label, buf in (("m", m_buf), ("v", v_buf)):
                if buf.shape != parameter.value.shape or buf.dtype != parameter.value.dtype:
                    raise ValueError(f"Invalid optimizer {label} buffer for parameter: {name}")
                if not np.isfinite(buf).all():
                    raise ValueError(f"Non-finite optimizer {label} buffer for parameter: {name}")
                if label == "v" and np.any(buf < 0):
                    raise ValueError(f"Negative optimizer v buffer for parameter: {name}")
            restored_first.append(m_buf.copy())
            restored_second.append(v_buf.copy())
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.steps = steps
        self._first = restored_first
        self._second = restored_second
