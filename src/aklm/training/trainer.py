"""One explicit optimization step; independent of CLI and file I/O."""

from dataclasses import dataclass

from aklm.model.gpt import GPT
from aklm.nn.core import Tokens
from aklm.nn.functional import cross_entropy
from aklm.training.optimizer import AdamW


@dataclass(frozen=True, slots=True)
class StepResult:
    loss: float
    gradient_norm: float


class Trainer:
    def __init__(self, model: GPT, optimizer: AdamW):
        self.model = model
        self.optimizer = optimizer

    def step(self, inputs: Tokens, targets: Tokens) -> StepResult:
        self.model.zero_grad()
        # Check target shape/range before creating the training caches.
        if targets.shape != inputs.shape:
            raise ValueError("Input and target shapes must match.")
        if targets.dtype.kind not in "iu":
            raise ValueError("Targets must be integers.")
        if (targets < 0).any() or (targets >= self.model.config.vocab_size).any():
            raise ValueError("Target token out of vocabulary.")
        logits = self.model.forward(inputs, training=True)
        loss, grad = cross_entropy(logits, targets)
        self.model.backward(grad)
        return StepResult(loss, self.optimizer.step())
