"""Training, tokenization, generation, and serialization tests."""

import argparse
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from aklm.checkpoint import load_model, save_model
from aklm.cli import train
from aklm.config import ModelConfig
from aklm.generation import generate
from aklm.model.gpt import GPT
from aklm.nn.functional import cross_entropy
from aklm.tokenization.byte import ByteTokenizer
from aklm.training.data import TokenDataset
from aklm.training.evaluation import evaluate_loss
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

    def test_evaluate_loss_weights_final_smaller_batch_and_remainder(self) -> None:
        model = tiny_model()
        # 14 tokens -> 13 target tokens = 3 full windows of 4 + 1 trailing token.
        # With batch_size=2: batch 1 has 8 targets, batch 2 has 4, batch 3 has 1.
        tokens = np.arange(14, dtype=np.int64) % model.config.vocab_size
        dataset = TokenDataset(tokens, context_length=4)

        manual_total = 0.0
        manual_count = 0
        for start in range(0, tokens.size - 1, 4):
            end = min(start + 4, tokens.size - 1)
            inputs = tokens[start:end][None, :]
            targets = tokens[start + 1 : end + 1][None, :]
            loss, _ = cross_entropy(model.forward(inputs), targets)
            manual_total += loss * targets.size
            manual_count += targets.size
        expected = manual_total / manual_count

        actual = evaluate_loss(model, dataset, batch_size=2)
        self.assertEqual(manual_count, 13)
        self.assertAlmostEqual(actual, expected, places=6)

    def test_evaluate_loss_preserves_weights_and_optimizer_state(self) -> None:
        model = tiny_model()
        optimizer = AdamW(model.named_parameters(), learning_rate=0.01)
        trainer = Trainer(model, optimizer)
        inputs = np.array([[0, 1, 2, 3]])
        targets = np.array([[1, 2, 3, 0]])
        trainer.step(inputs, targets)

        weights_before = {name: p.value.copy() for name, p in model.named_parameters()}
        grads_before = {name: p.grad.copy() for name, p in model.named_parameters()}
        steps_before = optimizer.steps
        first_before = [m.copy() for m in optimizer._first]
        second_before = [v.copy() for v in optimizer._second]

        dataset = TokenDataset(np.arange(11, dtype=np.int64) % model.config.vocab_size, 4)
        evaluate_loss(model, dataset, batch_size=2)

        for name, param in model.named_parameters():
            np.testing.assert_array_equal(param.value, weights_before[name])
            np.testing.assert_array_equal(param.grad, grads_before[name])
        self.assertEqual(optimizer.steps, steps_before)
        for before, after in zip(first_before, optimizer._first, strict=True):
            np.testing.assert_array_equal(after, before)
        for before, after in zip(second_before, optimizer._second, strict=True):
            np.testing.assert_array_equal(after, before)

    def test_cli_validation_preserves_final_weights_for_fixed_seed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            out_no_val = root / "no_val.npz"
            out_with_val = root / "with_val.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")
            val_path.write_text("0123456789abcdefghij", encoding="utf-8")

            base_args = {
                "steps": 4,
                "batch_size": 2,
                "context": 8,
                "dim": 8,
                "heads": 2,
                "layers": 1,
                "hidden": 16,
                "lr": 0.003,
                "seed": 7,
                "log_every": 2,
            }
            stdout_no_val = io.StringIO()
            with redirect_stdout(stdout_no_val):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=out_no_val,
                        validation_data=None,
                        eval_every=None,
                        **base_args,
                    )
                )
            stdout_with_val = io.StringIO()
            with redirect_stdout(stdout_with_val):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=out_with_val,
                        validation_data=val_path,
                        eval_every=3,
                        **base_args,
                    )
                )

            self.assertNotIn("val_loss=", stdout_no_val.getvalue())
            self.assertIn("val_loss=", stdout_with_val.getvalue())
            self.assertIn("step=    3 val_loss=", stdout_with_val.getvalue())

            model_no_val = load_model(out_no_val)
            model_with_val = load_model(out_with_val)
            for (n1, p1), (n2, p2) in zip(
                model_no_val.named_parameters(),
                model_with_val.named_parameters(),
                strict=True,
            ):
                self.assertEqual(n1, n2)
                np.testing.assert_array_equal(p1.value, p2.value)

    def test_two_byte_validation_and_one_byte_rejection(self) -> None:
        tokenizer = ByteTokenizer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            two_byte_path = root / "val_2b.txt"
            one_byte_path = root / "val_1b.txt"
            train_path = root / "train.txt"
            out_path = root / "model.npz"
            two_byte_path.write_text("hi", encoding="utf-8")
            one_byte_path.write_text("h", encoding="utf-8")
            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")

            two_tokens = np.array(
                tokenizer.encode(two_byte_path.read_text(encoding="utf-8")), dtype=np.int64
            )
            dataset = TokenDataset(two_tokens, context_length=32)
            batches = list(dataset.iter_batches(batch_size=4))
            self.assertEqual(len(batches), 1)
            inputs, targets = batches[0]
            self.assertEqual(inputs.shape, (1, 1))
            self.assertEqual(targets.shape, (1, 1))
            with self.assertRaises(ValueError):
                dataset.batch(1, np.random.default_rng(0))

            model = GPT(
                ModelConfig(
                    context_length=32,
                    embedding_dim=8,
                    num_heads=2,
                    num_layers=1,
                    feedforward_dim=16,
                ),
                seed=0,
            )
            expected_loss, _ = cross_entropy(model.forward(inputs), targets)
            self.assertAlmostEqual(
                evaluate_loss(model, dataset, batch_size=4), expected_loss, places=6
            )

            one_tokens = np.array(
                tokenizer.encode(one_byte_path.read_text(encoding="utf-8")), dtype=np.int64
            )
            with self.assertRaises(ValueError):
                TokenDataset(one_tokens, context_length=32)

            with self.assertRaises(ValueError):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=out_path,
                        validation_data=one_byte_path,
                        eval_every=None,
                        steps=1,
                        batch_size=2,
                        context=32,
                        dim=8,
                        heads=2,
                        layers=1,
                        hidden=16,
                        lr=0.003,
                        seed=0,
                        log_every=1,
                    )
                )


if __name__ == "__main__":
    unittest.main()
