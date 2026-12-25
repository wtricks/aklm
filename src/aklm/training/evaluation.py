"""Model evaluation helpers without gradient or optimizer side effects."""

from aklm.model.gpt import GPT
from aklm.nn.functional import cross_entropy
from aklm.training.data import TokenDataset


def evaluate_loss(model: GPT, dataset: TokenDataset, batch_size: int) -> float:
    """Return mean cross-entropy loss per predicted token across the dataset."""
    total_loss = 0.0
    total_tokens = 0
    for inputs, targets in dataset.iter_batches(batch_size):
        logits = model.forward(inputs, training=False)
        loss, _ = cross_entropy(logits, targets)
        total_loss += loss * targets.size
        total_tokens += targets.size
    return total_loss / total_tokens
