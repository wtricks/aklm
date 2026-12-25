"""Model evaluation helpers without gradient or optimizer side effects."""

import math
from dataclasses import dataclass

import numpy as np

from aklm.model.gpt import GPT
from aklm.nn.functional import cross_entropy
from aklm.training.data import TokenDataset


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    loss: float
    bpb: float
    predicted_bytes: int


def evaluate_metrics(
    model: GPT,
    dataset: TokenDataset,
    batch_size: int,
    *,
    token_byte_lengths: np.ndarray | None = None,
) -> EvaluationMetrics:
    """Return mean token loss, bits per predicted byte, and scored byte count."""
    total_loss = 0.0
    total_tokens = 0
    total_bytes = 0
    for inputs, targets in dataset.iter_batches(batch_size):
        logits = model.forward(inputs, training=False)
        loss, _ = cross_entropy(logits, targets)
        total_loss += loss * targets.size
        total_tokens += targets.size
        if token_byte_lengths is None:
            total_bytes += targets.size
        else:
            total_bytes += int(token_byte_lengths[targets].sum())
    mean_loss = total_loss / total_tokens
    bpb = total_loss / (total_bytes * math.log(2.0))
    return EvaluationMetrics(loss=mean_loss, bpb=bpb, predicted_bytes=total_bytes)


def evaluate_loss(model: GPT, dataset: TokenDataset, batch_size: int) -> float:
    """Return mean cross-entropy loss per predicted token across the dataset."""
    return evaluate_metrics(model, dataset, batch_size).loss


def common_prefix_byte_dataset(
    raw_bytes: bytes, prefix_length: int, context_length: int
) -> TokenDataset:
    """Build a byte dataset predicting the exact bytes after a common prefix.

    Starts at ``prefix_length - 1`` (the last byte of the prefix) so the target
    sequence equals ``raw_bytes[prefix_length:]``.
    """
    if prefix_length < 1:
        raise ValueError("prefix_length must be at least 1.")
    if len(raw_bytes) <= prefix_length:
        raise ValueError("Validation text must contain bytes after the common prefix.")
    sliced = np.frombuffer(raw_bytes, dtype=np.uint8)[prefix_length - 1 :]
    return TokenDataset(sliced, context_length)
