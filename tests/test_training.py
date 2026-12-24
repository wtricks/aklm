"""Training, tokenization, generation, and serialization tests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from aklm.checkpoint import load_model, save_model
from aklm.config import ModelConfig
from aklm.generation import generate
from aklm.model.gpt import GPT
from aklm.nn.functional import cross_entropy
from aklm.tokenization.byte import ByteTokenizer
from aklm.training.data import TokenDataset
from aklm.training.optimizer import AdamW
from aklm.training.trainer import Trainer


def tiny_model() -> GPT:
    return GPT(
        ModelConfig(
            vocab_size=4,
            context_length=4,
            embedding_dim=8,
            num_heads=2,
            num_layers=1,
            feedforward_dim=16,
        )
    )


class TrainingTests(unittest.TestCase):
    def test_tokenizer_roundtrip(self) -> None:
        tokenizer = ByteTokenizer()
        phrase = "Hello, नमस्ते 🌍"
        self.assertEqual(tokenizer.decode(tokenizer.encode(phrase)), phrase)

    def test_next_token_batch(self) -> None:
        dataset = TokenDataset(np.arange(10), 4)
        inputs, targets = dataset.batch(5, np.random.default_rng(1))
        self.assertEqual(inputs.shape, (5, 4))
        np.testing.assert_array_equal(inputs + 1, targets)

    def test_stable_loss(self) -> None:
        logits = np.array([[[10000.0, -10000.0]]])
        loss, gradient = cross_entropy(logits, np.array([[1]]))
        self.assertEqual(loss, 20000.0)
        np.testing.assert_array_equal(gradient, [[[1, -1]]])

    def test_training_and_generation(self) -> None:
        model = tiny_model()
        inputs = np.array([[0, 1, 2, 3], [2, 3, 0, 1]])
        targets = (inputs + 1) % 4
        trainer = Trainer(model, AdamW(model.named_parameters(), learning_rate=0.015))
        initial, _ = cross_entropy(model.forward(inputs), targets)
        for _ in range(80):
            trainer.step(inputs, targets)
        final, _ = cross_entropy(model.forward(inputs), targets)
        self.assertLess(final, initial * 0.1)
        self.assertEqual(
            generate(model, [0, 1], max_new_tokens=6, temperature=0), [0, 1, 2, 3, 0, 1, 2, 3]
        )
        sampled = generate(model, [0, 1], max_new_tokens=6, top_k=2, seed=4)
        self.assertEqual(sampled, generate(model, [0, 1], max_new_tokens=6, top_k=2, seed=4))

    def test_checkpoint_roundtrip(self) -> None:
        model = tiny_model()
        tokens = np.array([[0, 1, 2]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            save_model(model, path)
            restored = load_model(path)
            self.assertEqual(model.config, restored.config)
            np.testing.assert_array_equal(model.forward(tokens), restored.forward(tokens))

    def test_optimizer_rejects_nonfinite_gradient(self) -> None:
        model = tiny_model()
        parameters = list(model.named_parameters())
        parameters[0][1].grad.fill(np.nan)
        before = parameters[0][1].value.copy()
        optimizer = AdamW(parameters)
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        np.testing.assert_array_equal(before, parameters[0][1].value)


if __name__ == "__main__":
    unittest.main()
