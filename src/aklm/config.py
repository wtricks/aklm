"""Validated architecture configuration."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelConfig:
    vocab_size: int = 256
    context_length: int = 32
    embedding_dim: int = 32
    num_heads: int = 4
    num_layers: int = 2
    feedforward_dim: int = 64
    dtype: str = "float32"

    def __post_init__(self) -> None:
        dimensions = (
            self.vocab_size,
            self.context_length,
            self.embedding_dim,
            self.num_heads,
            self.num_layers,
            self.feedforward_dim,
        )
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError("Architecture dimensions must be positive integers.")
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64.")
