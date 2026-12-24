"""Numerically stable, stateless operations."""

import numpy as np

from aklm.nn.core import Array, Tokens


def softmax(values: Array, axis: int = -1) -> Array:
    shifted = values - values.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def cross_entropy(logits: Array, targets: Tokens) -> tuple[float, Array]:
    """Mean token cross-entropy and its gradient with respect to logits."""
    if logits.shape[:-1] != targets.shape or targets.size == 0:
        raise ValueError("Targets must match the non-vocabulary logits dimensions.")
    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Targets must contain integers.")
    if np.any(targets < 0) or np.any(targets >= logits.shape[-1]):
        raise ValueError("Target token out of vocabulary.")
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    shifted = flat_logits - flat_logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    sums = exp.sum(axis=-1, keepdims=True)
    rows = np.arange(flat_targets.size)
    loss = np.mean(np.log(sums[:, 0]) - shifted[rows, flat_targets])
    grad = exp / sums
    grad[rows, flat_targets] -= 1
    grad /= flat_targets.size
    return float(loss), grad.reshape(logits.shape)
