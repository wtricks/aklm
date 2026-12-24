"""Minimal parameter and module abstractions, with explicit gradient buffers."""

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]
Tokens = NDArray[np.integer]


@dataclass(eq=False)
class Parameter:
    value: Array
    grad: Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.grad = np.zeros_like(self.value)

    def zero_grad(self) -> None:
        self.grad.fill(0)


class Module:
    """Discover parameters of child modules using stable attribute paths."""

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Parameter]]:
        for name, child in vars(self).items():
            path = f"{prefix}{name}"
            if isinstance(child, Parameter):
                yield path, child
            elif isinstance(child, Module):
                yield from child.named_parameters(f"{path}.")
            elif isinstance(child, list):
                for index, item in enumerate(child):
                    if isinstance(item, Module):
                        yield from item.named_parameters(f"{path}.{index}.")

    def zero_grad(self) -> None:
        for _, parameter in self.named_parameters():
            parameter.zero_grad()

    def parameter_count(self) -> int:
        return sum(parameter.value.size for _, parameter in self.named_parameters())
