"""Training, tokenization, generation, and serialization tests."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aklm.checkpoint import (
    BestValidation,
    ForkMetadata,
    load_model,
    load_model_with_tokenizer,
    load_training_checkpoint,
    save_model,
    save_training_checkpoint,
)
from aklm.cli import infer, train, train_tokenizer
from aklm.config import ModelConfig
from aklm.generation import generate
from aklm.model.gpt import GPT
from aklm.nn.functional import cross_entropy
from aklm.tokenization.bpe import BPETokenizer
from aklm.tokenization.byte import ByteTokenizer
from aklm.training.data import TokenDataset
from aklm.training.evaluation import (
    common_prefix_byte_dataset,
    evaluate_loss,
    evaluate_metrics,
)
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

    def test_resume_matches_uninterrupted_run_with_non_default_batch_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            full_path = root / "full.npz"
            resumed_path = root / "resumed.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 3, encoding="utf-8")

            model_args = {
                "context": 8,
                "dim": 8,
                "heads": 2,
                "layers": 1,
                "hidden": 16,
                "lr": 0.004,
            }
            with redirect_stdout(io.StringIO()):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=full_path,
                        validation_data=None,
                        eval_every=None,
                        resume=None,
                        checkpoint_every=None,
                        steps=100,
                        batch_size=6,
                        seed=11,
                        log_every=50,
                        **model_args,
                    )
                )
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=resumed_path,
                        validation_data=None,
                        eval_every=None,
                        resume=None,
                        checkpoint_every=None,
                        steps=40,
                        batch_size=6,
                        seed=11,
                        log_every=20,
                        **model_args,
                    )
                )
                # Omit batch_size, architecture, lr, and seed on resume.
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=resumed_path,
                        validation_data=None,
                        eval_every=None,
                        resume=resumed_path,
                        checkpoint_every=None,
                        steps=100,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                        log_every=25,
                    )
                )

            full_ckpt = load_training_checkpoint(full_path)
            resumed_ckpt = load_training_checkpoint(resumed_path)
            self.assertEqual(full_ckpt.completed_steps, 100)
            self.assertEqual(resumed_ckpt.completed_steps, 100)
            self.assertEqual(full_ckpt.batch_size, 6)
            self.assertEqual(resumed_ckpt.batch_size, 6)
            self.assertEqual(full_ckpt.optimizer.steps, 100)
            self.assertEqual(resumed_ckpt.optimizer.steps, 100)
            self.assertEqual(
                full_ckpt.rng.bit_generator.state, resumed_ckpt.rng.bit_generator.state
            )
            for (n1, p1), (n2, p2) in zip(
                full_ckpt.model.named_parameters(),
                resumed_ckpt.model.named_parameters(),
                strict=True,
            ):
                self.assertEqual(n1, n2)
                np.testing.assert_array_equal(p1.value, p2.value)
            for m1, m2 in zip(
                full_ckpt.optimizer._first, resumed_ckpt.optimizer._first, strict=True
            ):
                np.testing.assert_array_equal(m1, m2)
            for v1, v2 in zip(
                full_ckpt.optimizer._second, resumed_ckpt.optimizer._second, strict=True
            ):
                np.testing.assert_array_equal(v1, v2)

    def test_v1_and_v2_checkpoint_compatibility(self) -> None:
        model = tiny_model()
        tokens = np.array([[0, 1, 2]])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            v1_path = root / "v1.npz"
            v2_path = root / "v2.npz"
            save_model(model, v1_path)
            optimizer = AdamW(model.named_parameters(), learning_rate=0.01)
            rng = np.random.default_rng(3)
            save_training_checkpoint(
                model,
                optimizer,
                v2_path,
                completed_steps=0,
                batch_size=2,
                data_sha256="a" * 64,
                rng=rng,
            )

            restored_v1 = load_model(v1_path)
            restored_v2 = load_model(v2_path)
            np.testing.assert_array_equal(model.forward(tokens), restored_v1.forward(tokens))
            np.testing.assert_array_equal(model.forward(tokens), restored_v2.forward(tokens))
            with self.assertRaisesRegex(ValueError, "training state"):
                load_training_checkpoint(v1_path)

    def test_resume_rejects_changed_data_bad_steps_and_conflicting_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            ckpt_path = root / "ckpt.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=ckpt_path,
                        validation_data=None,
                        eval_every=None,
                        resume=None,
                        checkpoint_every=None,
                        steps=5,
                        batch_size=3,
                        context=8,
                        dim=8,
                        heads=2,
                        layers=1,
                        hidden=16,
                        lr=0.003,
                        seed=0,
                        log_every=5,
                    )
                )

            def resume_args(**overrides: object) -> argparse.Namespace:
                base: dict[str, object] = {
                    "data": train_path,
                    "output": ckpt_path,
                    "validation_data": None,
                    "eval_every": None,
                    "resume": ckpt_path,
                    "checkpoint_every": None,
                    "steps": 8,
                    "batch_size": None,
                    "context": None,
                    "dim": None,
                    "heads": None,
                    "layers": None,
                    "hidden": None,
                    "lr": None,
                    "seed": None,
                    "log_every": 5,
                }
                base.update(overrides)
                return argparse.Namespace(**base)

            with self.assertRaisesRegex(ValueError, "batch-size"):
                train(resume_args(batch_size=4))
            with self.assertRaisesRegex(ValueError, "seed"):
                train(resume_args(seed=0))
            with self.assertRaisesRegex(ValueError, "Target steps"):
                train(resume_args(steps=5))

            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2 + "!", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                train(resume_args())

    def test_checkpoint_rejects_malformed_rng_and_corrupt_optimizer_buffers(self) -> None:
        model = tiny_model()
        optimizer = AdamW(model.named_parameters())
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good_path = root / "good.npz"
            bad_rng_path = root / "bad_rng.npz"
            bad_opt_path = root / "bad_opt.npz"
            save_training_checkpoint(
                model,
                optimizer,
                good_path,
                completed_steps=0,
                batch_size=2,
                data_sha256="b" * 64,
                rng=rng,
            )

            with np.load(good_path, allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            meta = json.loads(arrays["metadata"].item())
            meta["training"]["rng_state"] = {"bit_generator": "PCG64", "state": "invalid"}
            bad_rng_arrays = dict(arrays, metadata=np.array(json.dumps(meta)))
            np.savez_compressed(bad_rng_path, **bad_rng_arrays)
            with self.assertRaisesRegex(ValueError, "RNG"):
                load_training_checkpoint(bad_rng_path)

            first_opt_key = next(k for k in arrays if k.startswith("opt.m."))
            bad_opt_arrays = dict(arrays)
            corrupt = arrays[first_opt_key].copy()
            corrupt.flat[0] = np.nan
            bad_opt_arrays[first_opt_key] = corrupt
            np.savez_compressed(bad_opt_path, **bad_opt_arrays)
            with self.assertRaisesRegex(ValueError, "Non-finite optimizer"):
                load_training_checkpoint(bad_opt_path)

    def test_negative_second_moment_rejected_without_modifying_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            ckpt_path = root / "ckpt.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=ckpt_path,
                        validation_data=None,
                        eval_every=None,
                        resume=None,
                        checkpoint_every=None,
                        steps=2,
                        batch_size=2,
                        context=8,
                        dim=8,
                        heads=2,
                        layers=1,
                        hidden=16,
                        lr=0.003,
                        seed=0,
                        log_every=2,
                    )
                )

            with np.load(ckpt_path, allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            first_v_key = next(k for k in arrays if k.startswith("opt.v."))
            bad_v = arrays[first_v_key].copy()
            bad_v.flat[0] = -1.0
            arrays[first_v_key] = bad_v
            np.savez_compressed(ckpt_path, **arrays)
            before_bytes = ckpt_path.read_bytes()

            with self.assertRaisesRegex(ValueError, "Negative optimizer v buffer"):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=ckpt_path,
                        validation_data=None,
                        eval_every=None,
                        resume=ckpt_path,
                        checkpoint_every=None,
                        steps=4,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                        log_every=2,
                    )
                )

            self.assertEqual(ckpt_path.read_bytes(), before_bytes)

    def test_out_of_range_rng_state_exits_with_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            ckpt_path = root / "ckpt.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=ckpt_path,
                        validation_data=None,
                        eval_every=None,
                        resume=None,
                        checkpoint_every=None,
                        steps=2,
                        batch_size=2,
                        context=8,
                        dim=8,
                        heads=2,
                        layers=1,
                        hidden=16,
                        lr=0.003,
                        seed=0,
                        log_every=2,
                    )
                )

            with np.load(ckpt_path, allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            meta = json.loads(arrays["metadata"].item())
            meta["training"]["rng_state"]["state"]["state"] = -1
            arrays["metadata"] = np.array(json.dumps(meta))
            np.savez_compressed(ckpt_path, **arrays)

            with self.assertRaisesRegex(ValueError, "Invalid checkpoint RNG state"):
                load_training_checkpoint(ckpt_path)

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aklm",
                    "train",
                    "--data",
                    str(train_path),
                    "--resume",
                    str(ckpt_path),
                    "--output",
                    str(ckpt_path),
                    "--steps",
                    "4",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("error: Invalid checkpoint RNG state:", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)

    def test_interrupted_periodic_save_keeps_last_valid_checkpoint_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            ckpt_path = root / "run.npz"
            full_path = root / "full.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 2, encoding="utf-8")

            base = {
                "data": train_path,
                "validation_data": None,
                "eval_every": None,
                "context": 8,
                "dim": 8,
                "heads": 2,
                "layers": 1,
                "hidden": 16,
                "lr": 0.003,
                "log_every": 3,
            }
            with redirect_stdout(io.StringIO()):
                train(
                    argparse.Namespace(
                        output=full_path,
                        resume=None,
                        checkpoint_every=None,
                        steps=6,
                        batch_size=3,
                        seed=5,
                        **base,
                    )
                )

            real_savez = np.savez_compressed
            calls = 0

            def fail_on_second_save(file: object, *args: object, **kwargs: object) -> object:
                nonlocal calls
                calls += 1
                if calls == 2:
                    file.write(b"partial-checkpoint-data")  # type: ignore[union-attr]
                    file.flush()  # type: ignore[union-attr]
                    raise OSError("Simulated write interruption")
                return real_savez(file, *args, **kwargs)

            with (
                patch("aklm.checkpoint.np.savez_compressed", side_effect=fail_on_second_save),
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(OSError, "Simulated write interruption"),
            ):
                train(
                    argparse.Namespace(
                        output=ckpt_path,
                        resume=None,
                        checkpoint_every=3,
                        steps=6,
                        batch_size=3,
                        seed=5,
                        **base,
                    )
                )

            self.assertEqual(list(root.glob("*.tmp")), [])
            saved = load_training_checkpoint(ckpt_path)
            self.assertEqual(saved.completed_steps, 3)

            with redirect_stdout(io.StringIO()):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=ckpt_path,
                        validation_data=None,
                        eval_every=None,
                        resume=ckpt_path,
                        checkpoint_every=3,
                        steps=6,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                        log_every=3,
                    )
                )

            full_ckpt = load_training_checkpoint(full_path)
            resumed_ckpt = load_training_checkpoint(ckpt_path)
            self.assertEqual(resumed_ckpt.completed_steps, 6)
            for (_, p1), (_, p2) in zip(
                full_ckpt.model.named_parameters(),
                resumed_ckpt.model.named_parameters(),
                strict=True,
            ):
                np.testing.assert_array_equal(p1.value, p2.value)
            for m1, m2 in zip(
                full_ckpt.optimizer._first, resumed_ckpt.optimizer._first, strict=True
            ):
                np.testing.assert_array_equal(m1, m2)
            for v1, v2 in zip(
                full_ckpt.optimizer._second, resumed_ckpt.optimizer._second, strict=True
            ):
                np.testing.assert_array_equal(v1, v2)

    def test_encode_array_multilingual_and_utf8_validation(self) -> None:
        tokenizer = ByteTokenizer()
        phrase = "Hello, नमस्ते, 日本語 🌍\r\n"
        encoded_list = tokenizer.encode(phrase)
        encoded_arr = tokenizer.encode_array(phrase)
        self.assertEqual(encoded_arr.dtype, np.uint8)
        np.testing.assert_array_equal(encoded_arr, np.array(encoded_list, dtype=np.uint8))
        self.assertEqual(tokenizer.decode(encoded_arr.tolist()), phrase)
        with self.assertRaises(UnicodeEncodeError):
            tokenizer.encode_array("\ud800")

    def test_encode_array_matches_int64_training_and_resumes_prechange_checkpoint(self) -> None:
        tokenizer = ByteTokenizer()
        text = "Hello, नमस्ते! The sun rises.\r\n" * 3
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            prechange_ckpt = root / "prechange.npz"
            cli_ckpt = root / "cli.npz"
            train_path.write_bytes(text.encode("utf-8"))
            raw = train_path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            normalized = text.replace("\r\n", "\n")

            config = ModelConfig(
                context_length=8,
                embedding_dim=8,
                num_heads=2,
                num_layers=1,
                feedforward_dim=16,
            )
            # Simulate a run using the pre-change int64 token array.
            ds_int64 = TokenDataset(
                np.array(tokenizer.encode(normalized), dtype=np.int64), config.context_length
            )
            model_int64 = GPT(config, seed=13)
            opt_int64 = AdamW(model_int64.named_parameters(), learning_rate=0.003)
            trainer_int64 = Trainer(model_int64, opt_int64)
            rng_int64 = np.random.default_rng(13)
            for step in range(1, 11):
                trainer_int64.step(*ds_int64.batch(3, rng_int64))
                if step == 4:
                    save_training_checkpoint(
                        model_int64,
                        opt_int64,
                        prechange_ckpt,
                        completed_steps=4,
                        batch_size=3,
                        data_sha256=sha,
                        rng=rng_int64,
                    )

            # Run fresh CLI training (uses encode_array / uint8).
            with redirect_stdout(io.StringIO()):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=cli_ckpt,
                        validation_data=None,
                        eval_every=None,
                        resume=None,
                        checkpoint_every=None,
                        steps=10,
                        batch_size=3,
                        context=8,
                        dim=8,
                        heads=2,
                        layers=1,
                        hidden=16,
                        lr=0.003,
                        seed=13,
                        log_every=10,
                    )
                )
            cli_full = load_training_checkpoint(cli_ckpt)
            for (_, p_ref), (_, p_cli) in zip(
                model_int64.named_parameters(), cli_full.model.named_parameters(), strict=True
            ):
                np.testing.assert_array_equal(p_ref.value, p_cli.value)

            # Resume the pre-change checkpoint using CLI (encode_array / uint8).
            with redirect_stdout(io.StringIO()):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=prechange_ckpt,
                        validation_data=None,
                        eval_every=None,
                        resume=prechange_ckpt,
                        checkpoint_every=None,
                        steps=10,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                        log_every=10,
                    )
                )
            resumed = load_training_checkpoint(prechange_ckpt)
            self.assertEqual(resumed.completed_steps, 10)
            self.assertEqual(resumed.rng.bit_generator.state, rng_int64.bit_generator.state)
            for (_, p_ref), (_, p_res) in zip(
                model_int64.named_parameters(), resumed.model.named_parameters(), strict=True
            ):
                np.testing.assert_array_equal(p_ref.value, p_res.value)

    def _base_save_best_args(
        self,
        train_path: Path,
        val_path: Path,
        output_path: Path,
        save_best_path: Path | None,
        **overrides: object,
    ) -> argparse.Namespace:
        args: dict[str, object] = {
            "data": train_path,
            "output": output_path,
            "validation_data": val_path,
            "eval_every": 1,
            "save_best": save_best_path,
            "resume": None,
            "checkpoint_every": 5,
            "steps": 5,
            "batch_size": 2,
            "context": 8,
            "dim": 8,
            "heads": 2,
            "layers": 1,
            "hidden": 16,
            "lr": 0.003,
            "seed": 19,
            "log_every": 5,
        }
        args.update(overrides)
        return argparse.Namespace(**args)

    def test_save_best_between_periodic_saves_ties_and_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            out_no_best = root / "no_best.npz"
            out_with_best = root / "with_best.npz"
            best_path = root / "best.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")
            val_path.write_text("0123456789abcdefghij", encoding="utf-8")

            # Steps 1..5 losses: lowest is at step 3 (between periodic saves), step 4 ties step 3.
            losses = iter([2.0, 1.5, 1.0, 1.0, 1.8])
            with (
                patch("aklm.cli.evaluate_loss", side_effect=lambda *_: next(losses)),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        out_with_best,
                        best_path,
                        checkpoint_every=5,
                        steps=5,
                    )
                )

            best_ckpt = load_training_checkpoint(best_path)
            latest_ckpt = load_training_checkpoint(out_with_best)
            self.assertEqual(best_ckpt.completed_steps, 3)
            self.assertIsNotNone(best_ckpt.best)
            assert best_ckpt.best is not None
            self.assertEqual(best_ckpt.best.step, 3)
            self.assertEqual(best_ckpt.best.val_loss, 1.0)
            self.assertEqual(latest_ckpt.completed_steps, 5)
            assert latest_ckpt.best is not None
            self.assertEqual(latest_ckpt.best.step, 3)
            self.assertEqual(latest_ckpt.best.val_loss, 1.0)

            # Same seed without --save-best must produce identical weights, optimizer, and RNG.
            with redirect_stdout(io.StringIO()):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        out_no_best,
                        None,
                        checkpoint_every=5,
                        steps=5,
                    )
                )
            no_best_ckpt = load_training_checkpoint(out_no_best)
            self.assertIsNone(no_best_ckpt.best)
            self.assertEqual(
                no_best_ckpt.rng.bit_generator.state, latest_ckpt.rng.bit_generator.state
            )
            for (_, p1), (_, p2) in zip(
                no_best_ckpt.model.named_parameters(),
                latest_ckpt.model.named_parameters(),
                strict=True,
            ):
                np.testing.assert_array_equal(p1.value, p2.value)
            for m1, m2 in zip(
                no_best_ckpt.optimizer._first, latest_ckpt.optimizer._first, strict=True
            ):
                np.testing.assert_array_equal(m1, m2)
            for v1, v2 in zip(
                no_best_ckpt.optimizer._second, latest_ckpt.optimizer._second, strict=True
            ):
                np.testing.assert_array_equal(v1, v2)

    def test_save_best_path_and_flag_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            out_path = root / "out.npz"
            best_path = root / "best.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")
            val_path.write_text("0123456789abcdefghij", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "requires --validation-data"):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        out_path,
                        best_path,
                        validation_data=None,
                        eval_every=None,
                    )
                )
            for label, bad_best in (
                ("output", out_path),
                ("data", train_path),
                ("validation-data", val_path),
            ):
                with self.subTest(collision=label), self.assertRaisesRegex(ValueError, "same file"):
                    train(self._base_save_best_args(train_path, val_path, out_path, bad_best))

            with self.assertRaisesRegex(ValueError, "same file"):
                train(self._base_save_best_args(train_path, val_path, train_path, best_path))
            with self.assertRaisesRegex(ValueError, "same file"):
                train(self._base_save_best_args(train_path, val_path, val_path, best_path))

            # Unrelated existing file at --save-best is rejected on fresh run.
            best_path.write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "already exists"):
                train(self._base_save_best_args(train_path, val_path, out_path, best_path))
            self.assertEqual(best_path.read_bytes(), b"unrelated")

    def test_save_best_interrupted_write_and_recovery_from_newer_best(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            latest_path = root / "latest.npz"
            best_path = root / "best.npz"
            recovered_best_path = root / "recovered_best.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")
            val_path.write_text("0123456789abcdefghij", encoding="utf-8")

            # Periodic save at step 2; step 3 writes a new best; step 4 periodic save fails.
            losses = iter([2.0, 1.5, 1.0, 1.2])
            real_savez = np.savez_compressed
            calls = 0

            def fail_on_fifth_save(file: object, *args: object, **kwargs: object) -> object:
                nonlocal calls
                calls += 1
                # Saves: 1=s1 best, 2=s2 best, 3=s2 periodic, 4=s3 best, 5=s4 periodic.
                if calls == 5:
                    file.write(b"partial")  # type: ignore[union-attr]
                    file.flush()  # type: ignore[union-attr]
                    raise OSError("Simulated write interruption")
                return real_savez(file, *args, **kwargs)

            with (
                patch("aklm.cli.evaluate_loss", side_effect=lambda *_: next(losses)),
                patch("aklm.checkpoint.np.savez_compressed", side_effect=fail_on_fifth_save),
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(OSError, "Simulated write interruption"),
            ):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        latest_path,
                        best_path,
                        checkpoint_every=2,
                        steps=4,
                    )
                )

            self.assertEqual(list(root.glob("*.tmp")), [])
            latest_before = latest_path.read_bytes()
            best_before = best_path.read_bytes()
            saved_best = load_training_checkpoint(best_path)
            saved_latest = load_training_checkpoint(latest_path)
            self.assertEqual(saved_latest.completed_steps, 2)
            self.assertEqual(saved_best.completed_steps, 3)

            # Resuming from the older latest checkpoint must fail and explain recovery.
            with self.assertRaisesRegex(ValueError, "different --save-best"):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        latest_path,
                        best_path,
                        resume=latest_path,
                        steps=5,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                    )
                )
            self.assertEqual(latest_path.read_bytes(), latest_before)
            self.assertEqual(best_path.read_bytes(), best_before)

            # Recover by resuming from the newer best checkpoint with a new absent --save-best.
            with (
                patch("aklm.cli.evaluate_loss", side_effect=[1.3, 1.4]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        latest_path,
                        recovered_best_path,
                        resume=best_path,
                        steps=5,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                    )
                )

            recovered = load_training_checkpoint(recovered_best_path)
            final_latest = load_training_checkpoint(latest_path)
            self.assertEqual(recovered.completed_steps, 3)
            self.assertEqual(final_latest.completed_steps, 5)
            assert final_latest.best is not None
            self.assertEqual(final_latest.best.step, 3)
            for (_, p1), (_, p2) in zip(
                saved_best.model.named_parameters(),
                recovered.model.named_parameters(),
                strict=True,
            ):
                np.testing.assert_array_equal(p1.value, p2.value)

    def test_save_best_resume_rejects_missing_unrelated_and_changed_val(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            latest_path = root / "latest.npz"
            best_path = root / "best.npz"
            missing_best = root / "missing.npz"
            unrelated_best = root / "unrelated.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")
            val_path.write_text("0123456789abcdefghij", encoding="utf-8")
            unrelated_best.write_bytes(b"unrelated-data")

            with (
                patch("aklm.cli.evaluate_loss", side_effect=[1.5, 2.0]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        latest_path,
                        best_path,
                        checkpoint_every=2,
                        steps=2,
                    )
                )
            latest_before = latest_path.read_bytes()
            best_before = best_path.read_bytes()

            def resume_ns(best_arg: Path | None) -> argparse.Namespace:
                return self._base_save_best_args(
                    train_path,
                    val_path,
                    latest_path,
                    best_arg,
                    resume=latest_path,
                    steps=4,
                    batch_size=None,
                    context=None,
                    dim=None,
                    heads=None,
                    layers=None,
                    hidden=None,
                    lr=None,
                    seed=None,
                )

            # Missing best file on resume is rejected without modifying latest.
            with self.assertRaisesRegex(ValueError, "does not exist"):
                train(resume_ns(missing_best))
            self.assertEqual(latest_path.read_bytes(), latest_before)

            # Unrelated existing file at --save-best is rejected without modifying either file.
            with self.assertRaises(ValueError):
                train(resume_ns(unrelated_best))
            self.assertEqual(latest_path.read_bytes(), latest_before)
            self.assertEqual(unrelated_best.read_bytes(), b"unrelated-data")

            # Changed validation text is rejected without modifying either file.
            val_path.write_text("0123456789abcdefghij!", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Validation data file has changed"):
                train(resume_ns(best_path))
            self.assertEqual(latest_path.read_bytes(), latest_before)
            self.assertEqual(best_path.read_bytes(), best_before)

            # Resuming without --save-best omits best metadata from new checkpoints.
            with redirect_stdout(io.StringIO()):
                train(resume_ns(None))
            self.assertIsNone(load_training_checkpoint(latest_path).best)

    def test_best_validation_metadata_validation(self) -> None:
        model = tiny_model()
        optimizer = AdamW(model.named_parameters())
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ckpt.npz"
            with self.assertRaisesRegex(ValueError, "best step"):
                save_training_checkpoint(
                    model,
                    optimizer,
                    path,
                    completed_steps=0,
                    batch_size=2,
                    data_sha256="a" * 64,
                    rng=rng,
                    best=BestValidation(val_loss=1.0, step=1, validation_sha256="b" * 64),
                )
            with self.assertRaisesRegex(ValueError, "finite"):
                save_training_checkpoint(
                    model,
                    optimizer,
                    path,
                    completed_steps=0,
                    batch_size=2,
                    data_sha256="a" * 64,
                    rng=rng,
                    best=BestValidation(val_loss=float("nan"), step=0, validation_sha256="b" * 64),
                )

    def test_newer_unrelated_best_checkpoint_rejected_without_recovery_advice(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_a = root / "train_a.txt"
            train_b = root / "train_b.txt"
            val_path = root / "val.txt"
            latest_a = root / "latest_a.npz"
            best_a = root / "best_a.npz"
            latest_b = root / "latest_b.npz"
            best_b = root / "best_b.npz"
            train_a.write_text("abcdefghijklmnopqrstuvwxyz" * 2, encoding="utf-8")
            train_b.write_text("zyxwvutsrqponmlkjihgfedcba" * 2, encoding="utf-8")
            val_path.write_text("0123456789abcdefghij", encoding="utf-8")

            # Run A: 2 steps, best loss 1.5 at step 2.
            with (
                patch("aklm.cli.evaluate_loss", side_effect=[2.0, 1.5]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    self._base_save_best_args(
                        train_a, val_path, latest_a, best_a, checkpoint_every=2, steps=2
                    )
                )
            # Run B (different training corpus): 4 steps, best loss 1.0 at step 4.
            with (
                patch("aklm.cli.evaluate_loss", side_effect=[2.0, 1.8, 1.4, 1.0]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    self._base_save_best_args(
                        train_b, val_path, latest_b, best_b, checkpoint_every=4, steps=4
                    )
                )

            latest_a_before = latest_a.read_bytes()
            best_b_before = best_b.read_bytes()

            with self.assertRaises(ValueError) as ctx:
                train(
                    self._base_save_best_args(
                        train_a,
                        val_path,
                        latest_a,
                        best_b,
                        resume=latest_a,
                        steps=5,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                    )
                )
            message = str(ctx.exception)
            self.assertIn("training checksum", message)
            self.assertNotIn("Resume from", message)
            self.assertNotIn("different --save-best", message)
            self.assertEqual(latest_a.read_bytes(), latest_a_before)
            self.assertEqual(best_b.read_bytes(), best_b_before)

    def test_fork_same_lr_matches_resume_and_branches_sample_same_batches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            src_path = root / "src.npz"
            resumed_path = root / "resumed.npz"
            fork_same_path = root / "fork_same.npz"
            fork_low_path = root / "fork_low.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 2, encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                train(
                    self._base_save_best_args(
                        train_path,
                        train_path,
                        src_path,
                        None,
                        validation_data=None,
                        eval_every=None,
                        checkpoint_every=4,
                        steps=4,
                        lr=0.003,
                        seed=23,
                    )
                )
            src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()

            def run_branch(
                *,
                resume: Path | None,
                fork: Path | None,
                output: Path,
                lr: float | None,
            ) -> list[tuple[np.ndarray, np.ndarray]]:
                batches: list[tuple[np.ndarray, np.ndarray]] = []
                orig_step = Trainer.step

                def record_step(
                    self_tr: Trainer, inputs: np.ndarray, targets: np.ndarray
                ) -> object:
                    batches.append((inputs.copy(), targets.copy()))
                    return orig_step(self_tr, inputs, targets)

                with (
                    patch.object(Trainer, "step", record_step),
                    redirect_stdout(io.StringIO()),
                ):
                    train(
                        self._base_save_best_args(
                            train_path,
                            train_path,
                            output,
                            None,
                            validation_data=None,
                            eval_every=None,
                            resume=resume,
                            fork=fork,
                            checkpoint_every=8,
                            steps=8,
                            batch_size=None,
                            context=None,
                            dim=None,
                            heads=None,
                            layers=None,
                            hidden=None,
                            lr=lr,
                            seed=None,
                        )
                    )
                return batches

            batches_resume = run_branch(resume=src_path, fork=None, output=resumed_path, lr=None)
            batches_same = run_branch(resume=None, fork=src_path, output=fork_same_path, lr=None)
            batches_low = run_branch(resume=None, fork=src_path, output=fork_low_path, lr=0.001)

            self.assertEqual(len(batches_same), 4)
            for (i1, t1), (i2, t2) in zip(batches_same, batches_low, strict=True):
                np.testing.assert_array_equal(i1, i2)
                np.testing.assert_array_equal(t1, t2)
            for (i1, t1), (i2, t2) in zip(batches_resume, batches_same, strict=True):
                np.testing.assert_array_equal(i1, i2)
                np.testing.assert_array_equal(t1, t2)

            resumed_ckpt = load_training_checkpoint(resumed_path)
            same_ckpt = load_training_checkpoint(fork_same_path)
            low_ckpt = load_training_checkpoint(fork_low_path)
            self.assertEqual(
                resumed_ckpt.rng.bit_generator.state, same_ckpt.rng.bit_generator.state
            )
            self.assertEqual(same_ckpt.rng.bit_generator.state, low_ckpt.rng.bit_generator.state)
            self.assertEqual(low_ckpt.optimizer.learning_rate, 0.001)
            self.assertIsNotNone(low_ckpt.fork)
            assert low_ckpt.fork is not None
            self.assertEqual(low_ckpt.fork.source_sha256, src_sha)
            self.assertEqual(low_ckpt.fork.source_completed_steps, 4)
            self.assertEqual(low_ckpt.fork.source_learning_rate, 0.003)
            self.assertEqual(low_ckpt.fork.learning_rate, 0.001)

            any_diff = False
            for (_, p_res), (_, p_same), (_, p_low) in zip(
                resumed_ckpt.model.named_parameters(),
                same_ckpt.model.named_parameters(),
                low_ckpt.model.named_parameters(),
                strict=True,
            ):
                np.testing.assert_array_equal(p_res.value, p_same.value)
                if not np.array_equal(p_same.value, p_low.value):
                    any_diff = True
            self.assertTrue(any_diff)

    def test_fork_validation_independent_best_and_resume_preserves_fork(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            src_path = root / "src.npz"
            src_best = root / "src_best.npz"
            branch_out = root / "branch.npz"
            branch_best = root / "branch_best.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 2, encoding="utf-8")
            val_path.write_text("0123456789abcdefghij", encoding="utf-8")

            with (
                patch("aklm.cli.evaluate_loss", side_effect=[2.0, 1.5]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        src_path,
                        src_best,
                        checkpoint_every=2,
                        steps=2,
                    )
                )
            src_before = src_path.read_bytes()
            src_best.unlink()  # Fork must not depend on the source best checkpoint.

            def fork_ns(**overrides: object) -> argparse.Namespace:
                base: dict[str, object] = {
                    "fork": src_path,
                    "checkpoint_every": 4,
                    "steps": 4,
                    "batch_size": None,
                    "context": None,
                    "dim": None,
                    "heads": None,
                    "layers": None,
                    "hidden": None,
                    "lr": 0.001,
                    "seed": None,
                }
                base.update(overrides)
                output = base.pop("output", branch_out)
                return self._base_save_best_args(
                    train_path,
                    val_path,
                    output,  # type: ignore[arg-type]
                    branch_best,
                    **base,
                )

            with self.assertRaisesRegex(ValueError, "mutually exclusive|cannot be used together"):
                train(fork_ns(resume=src_path))
            with self.assertRaisesRegex(ValueError, "seed"):
                train(fork_ns(seed=0))
            with self.assertRaisesRegex(ValueError, "batch-size"):
                train(fork_ns(batch_size=5))
            with self.assertRaisesRegex(ValueError, "Learning rate"):
                train(fork_ns(lr=0.0))
            with self.assertRaisesRegex(ValueError, "same file"):
                train(fork_ns(output=src_path))
            self.assertEqual(src_path.read_bytes(), src_before)

            with (
                patch("aklm.cli.evaluate_loss", side_effect=[3.0, 2.5]),
                redirect_stdout(io.StringIO()),
            ):
                train(fork_ns())
            self.assertEqual(src_path.read_bytes(), src_before)
            branch_ckpt = load_training_checkpoint(branch_out)
            branch_best_ckpt = load_training_checkpoint(branch_best)
            self.assertIsNotNone(branch_ckpt.fork)
            self.assertEqual(branch_ckpt.fork, branch_best_ckpt.fork)
            assert branch_best_ckpt.best is not None
            self.assertEqual(branch_best_ckpt.best.step, 4)

            # Strict resume on the forked branch preserves fork metadata on output and best.
            with (
                patch("aklm.cli.evaluate_loss", side_effect=[2.0, 2.2]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        branch_out,
                        branch_best,
                        resume=branch_out,
                        checkpoint_every=6,
                        steps=6,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                    )
                )
            resumed_out = load_training_checkpoint(branch_out)
            resumed_best = load_training_checkpoint(branch_best)
            self.assertEqual(resumed_out.fork, branch_ckpt.fork)
            self.assertEqual(resumed_best.fork, branch_ckpt.fork)

    def test_resume_rejects_newer_best_from_other_lr_branch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            src_path = root / "src.npz"
            b1_out = root / "b1.npz"
            b1_best = root / "b1_best.npz"
            b2_out = root / "b2.npz"
            b2_best = root / "b2_best.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 2, encoding="utf-8")
            val_path.write_text("0123456789abcdefghij", encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        src_path,
                        None,
                        validation_data=None,
                        eval_every=None,
                        checkpoint_every=2,
                        steps=2,
                        lr=0.003,
                    )
                )
            with (
                patch("aklm.cli.evaluate_loss", side_effect=[2.0, 1.5]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        b1_out,
                        b1_best,
                        fork=src_path,
                        checkpoint_every=4,
                        steps=4,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=0.003,
                        seed=None,
                    )
                )
            with (
                patch("aklm.cli.evaluate_loss", side_effect=[1.9, 1.8, 1.0]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        b2_out,
                        b2_best,
                        fork=src_path,
                        checkpoint_every=5,
                        steps=5,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=0.001,
                        seed=None,
                    )
                )

            b1_before = b1_out.read_bytes()
            b2_best_before = b2_best.read_bytes()
            with self.assertRaises(ValueError) as ctx:
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        b1_out,
                        b2_best,
                        resume=b1_out,
                        steps=6,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                    )
                )
            msg = str(ctx.exception)
            self.assertIn("fork metadata", msg)
            self.assertIn("optimizer settings", msg)
            self.assertNotIn("Resume from", msg)
            self.assertNotIn("different --save-best", msg)
            self.assertEqual(b1_out.read_bytes(), b1_before)
            self.assertEqual(b2_best.read_bytes(), b2_best_before)

    def test_fork_metadata_validation(self) -> None:
        model = tiny_model()
        optimizer = AdamW(model.named_parameters(), learning_rate=0.001)
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ckpt.npz"
            with self.assertRaisesRegex(ValueError, "learning_rate"):
                save_training_checkpoint(
                    model,
                    optimizer,
                    path,
                    completed_steps=0,
                    batch_size=2,
                    data_sha256="a" * 64,
                    rng=rng,
                    fork=ForkMetadata(
                        source_path="src.npz",
                        source_sha256="b" * 64,
                        source_completed_steps=0,
                        source_learning_rate=0.003,
                        learning_rate=0.002,
                    ),
                )
            with self.assertRaisesRegex(ValueError, "source_completed_steps"):
                save_training_checkpoint(
                    model,
                    optimizer,
                    path,
                    completed_steps=0,
                    batch_size=2,
                    data_sha256="a" * 64,
                    rng=rng,
                    fork=ForkMetadata(
                        source_path="src.npz",
                        source_sha256="b" * 64,
                        source_completed_steps=1,
                        source_learning_rate=0.003,
                        learning_rate=0.001,
                    ),
                )

    def test_fork_rejects_invalid_options_and_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            changed_train_path = root / "train_changed.txt"
            val_path = root / "val.txt"
            src_path = root / "src.npz"
            existing_out = root / "existing_out.npz"
            existing_best = root / "existing_best.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 2, encoding="utf-8")
            changed_train_path.write_text(
                "abcdefghijklmnopqrstuvwxyz0123456789" * 2 + "!", encoding="utf-8"
            )
            val_path.write_text("0123456789abcdefghij", encoding="utf-8")
            existing_out.write_bytes(b"keep-existing-out")
            existing_best.write_bytes(b"keep-existing-best")

            with redirect_stdout(io.StringIO()):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        src_path,
                        None,
                        validation_data=None,
                        eval_every=None,
                        checkpoint_every=2,
                        steps=2,
                        batch_size=2,
                        context=8,
                        dim=8,
                        heads=2,
                        layers=1,
                        hidden=16,
                        lr=0.003,
                        seed=29,
                    )
                )
            src_before = src_path.read_bytes()

            cases: list[tuple[str, dict[str, object], str]] = [
                ("resume_with_fork", {"resume": src_path}, "cannot be used together"),
                ("explicit_seed", {"seed": 0}, "seed"),
                ("lr_zero", {"lr": 0.0}, "Learning rate"),
                ("lr_negative", {"lr": -0.001}, "Learning rate"),
                ("lr_nan", {"lr": float("nan")}, "Learning rate"),
                ("lr_inf", {"lr": float("inf")}, "Learning rate"),
                ("conflict_batch_size", {"batch_size": 3}, "batch-size"),
                ("conflict_context", {"context": 16}, "context"),
                ("conflict_dim", {"dim": 16}, "dim"),
                ("conflict_heads", {"heads": 4}, "heads"),
                ("conflict_layers", {"layers": 2}, "layers"),
                ("conflict_hidden", {"hidden": 32}, "hidden"),
                ("changed_data", {"data": changed_train_path}, "changed"),
                ("steps_equal", {"steps": 2}, "Target steps"),
                ("steps_less", {"steps": 1}, "Target steps"),
                ("existing_output", {"output": existing_out}, "already exists"),
                ("existing_save_best", {"save_best": existing_best}, "already exists"),
                ("alias_output_fork", {"output": src_path}, "same file"),
                ("alias_best_fork", {"save_best": src_path}, "same file"),
                ("alias_output_data", {"output": train_path}, "same file"),
                ("alias_output_val", {"output": val_path}, "same file"),
                ("alias_best_data", {"save_best": train_path}, "same file"),
                ("alias_best_val", {"save_best": val_path}, "same file"),
            ]

            for index, (label, overrides, pattern) in enumerate(cases):
                fresh_out = root / f"out_{index}.npz"
                fresh_best = root / f"best_{index}.npz"
                ns_kwargs: dict[str, object] = {
                    "data": train_path,
                    "output": fresh_out,
                    "validation_data": val_path,
                    "eval_every": 1,
                    "save_best": fresh_best,
                    "resume": None,
                    "fork": src_path,
                    "checkpoint_every": 4,
                    "steps": 4,
                    "batch_size": None,
                    "context": None,
                    "dim": None,
                    "heads": None,
                    "layers": None,
                    "hidden": None,
                    "lr": 0.001,
                    "seed": None,
                    "log_every": 2,
                }
                ns_kwargs.update(overrides)
                with (
                    self.subTest(case=label),
                    self.assertRaisesRegex(ValueError, pattern),
                ):
                    train(argparse.Namespace(**ns_kwargs))
                self.assertEqual(src_path.read_bytes(), src_before)
                self.assertEqual(existing_out.read_bytes(), b"keep-existing-out")
                self.assertEqual(existing_best.read_bytes(), b"keep-existing-best")
                self.assertFalse(fresh_out.exists())
                self.assertFalse(fresh_best.exists())

            # Also test --output aliasing --save-best directly.
            alias_path = root / "alias_out_best.npz"
            with self.assertRaisesRegex(ValueError, "same file"):
                train(
                    argparse.Namespace(
                        data=train_path,
                        output=alias_path,
                        validation_data=val_path,
                        eval_every=1,
                        save_best=alias_path,
                        resume=None,
                        fork=src_path,
                        checkpoint_every=4,
                        steps=4,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=0.001,
                        seed=None,
                        log_every=2,
                    )
                )
            self.assertEqual(src_path.read_bytes(), src_before)
            self.assertFalse(alias_path.exists())

    def test_common_prefix_byte_scoring_with_multibyte_first_token_and_partial_batch(self) -> None:
        # "th" is merged first so the validation text starts with a 2-byte token.
        tok = BPETokenizer([(ord("t"), ord("h"))])
        val_text = "the quick brown fox"
        raw_bytes = val_text.encode("utf-8")
        bpe_tokens = tok.encode_array(val_text)
        byte_lengths = tok.token_byte_lengths()
        prefix_len = int(byte_lengths[int(bpe_tokens[0])])
        self.assertEqual(prefix_len, 2)

        bpe_ds = TokenDataset(bpe_tokens, context_length=4)
        byte_ds = common_prefix_byte_dataset(raw_bytes, prefix_len, context_length=4)

        bpe_model = GPT(
            ModelConfig(
                vocab_size=tok.vocab_size,
                context_length=4,
                embedding_dim=8,
                num_heads=2,
                num_layers=1,
                feedforward_dim=16,
            ),
            seed=0,
        )
        byte_model = GPT(
            ModelConfig(
                vocab_size=256,
                context_length=4,
                embedding_dim=8,
                num_heads=2,
                num_layers=1,
                feedforward_dim=16,
            ),
            seed=0,
        )

        # batch_size=3 yields a partial final batch and a trailing remainder chunk.
        bpe_metrics = evaluate_metrics(
            bpe_model, bpe_ds, batch_size=3, token_byte_lengths=byte_lengths
        )
        byte_metrics = evaluate_metrics(byte_model, byte_ds, batch_size=3)
        self.assertEqual(bpe_metrics.predicted_bytes, len(raw_bytes) - prefix_len)
        self.assertEqual(byte_metrics.predicted_bytes, len(raw_bytes) - prefix_len)
        self.assertEqual(bpe_metrics.predicted_bytes, byte_metrics.predicted_bytes)

    def test_bpe_checkpoint_api_self_contained_generation_and_mismatch_rejection(self) -> None:
        tok_a = BPETokenizer([(ord("a"), ord("b")), (ord("c"), ord("d"))])
        tok_b = BPETokenizer([(ord("a"), ord("c")), (ord("b"), ord("d"))])
        self.assertEqual(tok_a.vocab_size, tok_b.vocab_size)
        self.assertNotEqual(tok_a.sha256(), tok_b.sha256())

        config = ModelConfig(
            vocab_size=tok_a.vocab_size,
            context_length=8,
            embedding_dim=8,
            num_heads=2,
            num_layers=1,
            feedforward_dim=16,
        )
        model = GPT(config, seed=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            tok_a_path = root / "tok_a.json"
            tok_b_path = root / "tok_b.json"
            weights_path = root / "weights.npz"
            latest_path = root / "latest.npz"
            best_path = root / "best.npz"
            train_path.write_text("abcd efgh abcd efgh " * 4, encoding="utf-8")
            val_path.write_text("abcd efgh abcd efgh", encoding="utf-8")
            tok_a.save(tok_a_path)
            tok_b.save(tok_b_path)

            # Saving a non-byte model without a tokenizer must fail on both save paths.
            with self.assertRaisesRegex(ValueError, "tokenizer is required"):
                save_model(model, weights_path)
            with self.assertRaisesRegex(ValueError, "tokenizer is required"):
                save_training_checkpoint(
                    model,
                    AdamW(model.named_parameters()),
                    latest_path,
                    completed_steps=0,
                    batch_size=2,
                    data_sha256="a" * 64,
                    rng=np.random.default_rng(0),
                )

            # Weights-only save embeds the tokenizer; load_model() still returns GPT.
            save_model(model, weights_path, tokenizer=tok_a)
            loaded_model = load_model(weights_path)
            self.assertIsInstance(loaded_model, GPT)
            loaded_m2, loaded_tok = load_model_with_tokenizer(weights_path)
            self.assertIsInstance(loaded_tok, BPETokenizer)
            self.assertEqual(loaded_tok.sha256(), tok_a.sha256())
            self.assertEqual(loaded_m2.config, config)

            # Train via CLI with BPE tokenizer and remove the external tokenizer file before resume.
            with redirect_stdout(io.StringIO()):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        latest_path,
                        best_path,
                        tokenizer=tok_a_path,
                        checkpoint_every=2,
                        steps=2,
                    )
                )
            tok_a_path.unlink()

            # Resuming with embedded tokenizer works; passing tok_b (same vocab size) is rejected.
            with self.assertRaisesRegex(ValueError, "does not match checkpoint tokenizer"):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        latest_path,
                        best_path,
                        tokenizer=tok_b_path,
                        resume=latest_path,
                        steps=4,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                    )
                )
            with redirect_stdout(io.StringIO()):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        latest_path,
                        best_path,
                        tokenizer=None,
                        resume=latest_path,
                        steps=4,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                    )
                )
            resumed = load_training_checkpoint(latest_path)
            self.assertEqual(resumed.completed_steps, 4)
            self.assertIsInstance(resumed.tokenizer, BPETokenizer)
            self.assertEqual(resumed.tokenizer.sha256(), tok_a.sha256())

            # train-tokenizer CLI smoke check.
            cli_tok_path = root / "cli_tok.json"
            with redirect_stdout(io.StringIO()):
                train_tokenizer(
                    argparse.Namespace(data=train_path, vocab_size=260, output=cli_tok_path)
                )
            self.assertEqual(BPETokenizer.load(cli_tok_path).vocab_size, 260)

            # Embedded BPE metadata missing or null sha256 must be rejected.
            with np.load(weights_path, allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            for bad_case in ("missing", "null"):
                bad_path = root / f"bad_sha_{bad_case}.npz"
                meta = json.loads(arrays["metadata"].item())
                if bad_case == "missing":
                    meta["tokenizer"].pop("sha256")
                else:
                    meta["tokenizer"]["sha256"] = None
                np.savez_compressed(bad_path, **dict(arrays, metadata=np.array(json.dumps(meta))))
                with self.subTest(bad_sha=bad_case), self.assertRaisesRegex(ValueError, "checksum"):
                    load_model_with_tokenizer(bad_path)

            # Legacy model with fewer than 256 tokens is rejected by CLI generate.
            small_path = root / "small.npz"
            save_model(tiny_model(), small_path)
            with self.assertRaisesRegex(ValueError, "tokenizer-free|vocabulary"):
                infer(
                    argparse.Namespace(
                        model=small_path, prompt="a", tokens=1, temperature=0.0, top_k=None, seed=0
                    )
                )

    def test_generate_context_length_byte_bpe_limits_and_long_prompt(self) -> None:
        byte_cfg = ModelConfig(
            vocab_size=256,
            context_length=6,
            embedding_dim=8,
            num_heads=2,
            num_layers=1,
            feedforward_dim=16,
        )
        byte_model = GPT(byte_cfg, seed=5)
        byte_tok = ByteTokenizer()
        long_prompt = byte_tok.encode("abcdefghij")

        # Default matches explicit full context exactly.
        default_out = generate(
            byte_model, long_prompt, max_new_tokens=4, temperature=0.8, top_k=10, seed=3
        )
        explicit_full_out = generate(
            byte_model,
            long_prompt,
            max_new_tokens=4,
            temperature=0.8,
            top_k=10,
            seed=3,
            context_length=6,
        )
        self.assertEqual(default_out, explicit_full_out)
        self.assertEqual(default_out[: len(long_prompt)], long_prompt)

        # Invalid context_length values rejected.
        for bad in (0, -1, 7, True, False, 2.5):
            with self.subTest(context_length=bad), self.assertRaises(ValueError):
                generate(
                    byte_model,
                    long_prompt,
                    max_new_tokens=1,
                    context_length=bad,  # type: ignore[arg-type]
                )

        # Long prompt with context_length=3 feeds only the last 3 tokens on every step.
        seen_shapes: list[tuple[int, ...]] = []
        seen_first: np.ndarray | None = None
        orig_forward = byte_model.forward

        def spy_forward(tokens: np.ndarray, *, training: bool = False) -> np.ndarray:
            nonlocal seen_first
            seen_shapes.append(tokens.shape)
            if seen_first is None:
                seen_first = tokens.copy()
            return orig_forward(tokens, training=training)

        with patch.object(byte_model, "forward", spy_forward):
            short_ctx_out = generate(
                byte_model,
                long_prompt,
                max_new_tokens=3,
                temperature=0.0,
                context_length=3,
            )
        self.assertEqual(seen_shapes, [(1, 3), (1, 3), (1, 3)])
        assert seen_first is not None
        np.testing.assert_array_equal(seen_first, np.array([long_prompt[-3:]]))
        self.assertEqual(short_ctx_out[: len(long_prompt)], long_prompt)
        self.assertEqual(len(short_ctx_out), len(long_prompt) + 3)

        # BPE checkpoint round-trip through CLI infer() with --context.
        bpe_tok = BPETokenizer([(ord("a"), ord("b")), (ord("c"), ord("d"))])
        bpe_model = GPT(
            ModelConfig(
                vocab_size=bpe_tok.vocab_size,
                context_length=6,
                embedding_dim=8,
                num_heads=2,
                num_layers=1,
                feedforward_dim=16,
            ),
            seed=9,
        )
        with tempfile.TemporaryDirectory() as directory:
            bpe_path = Path(directory) / "bpe.npz"
            save_model(bpe_model, bpe_path, tokenizer=bpe_tok)
            buf = io.StringIO()
            with redirect_stdout(buf):
                infer(
                    argparse.Namespace(
                        model=bpe_path,
                        prompt="abcd",
                        tokens=3,
                        temperature=0.0,
                        top_k=None,
                        seed=0,
                        context=2,
                    )
                )
            expected = bpe_tok.decode(
                generate(
                    bpe_model,
                    bpe_tok.encode("abcd"),
                    max_new_tokens=3,
                    temperature=0.0,
                    context_length=2,
                )
            )
            self.assertEqual(buf.getvalue(), expected + "\n")

    def test_generate_context_8_matches_bpe16_reference_samples(self) -> None:
        ckpt_path = Path("artifacts/holmes-bpe16-matched/latest.npz")
        samples_path = Path("artifacts/holmes-bpe16-generation/samples.txt")
        if not ckpt_path.exists() or not samples_path.exists():
            self.skipTest("Reference BPE-16 artifacts not present.")
        model, tokenizer = load_model_with_tokenizer(ckpt_path)
        ckpt = load_training_checkpoint(ckpt_path)
        self.assertEqual(ckpt.completed_steps, 32322)
        text = samples_path.read_text(encoding="utf-8")
        first_block = text.split("\n\n")[0].splitlines()
        # Header: "seed 0 prompt Holmes said"
        header = first_block[0]
        self.assertEqual(header, "seed 0 prompt Holmes said")
        prompt_text = "Holmes said"
        ref_line = first_block[1]
        self.assertTrue(ref_line.startswith("8 "))
        ref_prefix = ref_line[2:]
        # Generate enough tokens to cover the reference sample prefix.
        prompt_ids = tokenizer.encode(prompt_text)
        out_ids = generate(
            model,
            prompt_ids,
            max_new_tokens=120,
            temperature=1.0,
            top_k=10,
            seed=0,
            context_length=8,
        )
        generated_text = tokenizer.decode(out_ids)
        self.assertTrue(generated_text.startswith(ref_prefix))

    def test_rejects_identical_training_and_validation_data_copies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            copy_path = root / "val_copy.txt"
            crlf_copy_path = root / "val_crlf_copy.txt"
            out_path = root / "out.npz"
            best_path = root / "best.npz"
            content = "abcdefghijklmnopqrstuvwxyz0123456789\n" * 2
            train_path.write_bytes(content.encode("utf-8"))
            copy_path.write_bytes(content.encode("utf-8"))
            crlf_copy_path.write_bytes(content.replace("\n", "\r\n").encode("utf-8"))

            for label, val_path in (
                ("same_path", train_path),
                ("byte_copy", copy_path),
                ("crlf_copy", crlf_copy_path),
            ):
                with (
                    self.subTest(case=label),
                    self.assertRaisesRegex(ValueError, "must differ|same file"),
                ):
                    train(
                        self._base_save_best_args(
                            train_path,
                            val_path,
                            out_path,
                            best_path,
                            checkpoint_every=2,
                            steps=2,
                        )
                    )
                self.assertFalse(out_path.exists())
                self.assertFalse(best_path.exists())

    def test_uninterrupted_vs_resumed_with_validation_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            full_out = root / "full_latest.npz"
            full_best = root / "full_best.npz"
            res_out = root / "res_latest.npz"
            res_best = root / "res_best.npz"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 3, encoding="utf-8")
            val_path.write_text("zyxwvutsrqponmlkjihgfedcba9876543210", encoding="utf-8")

            common = {
                "batch_size": 5,
                "context": 8,
                "dim": 8,
                "heads": 2,
                "layers": 1,
                "hidden": 16,
                "lr": 0.003,
                "eval_every": 3,
                "log_every": 3,
            }
            with redirect_stdout(io.StringIO()):
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        full_out,
                        full_best,
                        steps=10,
                        checkpoint_every=5,
                        seed=41,
                        **common,
                    )
                )
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        res_out,
                        res_best,
                        steps=4,
                        checkpoint_every=4,
                        seed=41,
                        **common,
                    )
                )
                train(
                    self._base_save_best_args(
                        train_path,
                        val_path,
                        res_out,
                        res_best,
                        resume=res_out,
                        steps=10,
                        checkpoint_every=5,
                        eval_every=3,
                        log_every=3,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                    )
                )

            full_ckpt = load_training_checkpoint(full_out)
            res_ckpt = load_training_checkpoint(res_out)
            self.assertEqual(full_ckpt.completed_steps, 10)
            self.assertEqual(res_ckpt.completed_steps, 10)
            self.assertEqual(full_ckpt.optimizer.steps, 10)
            self.assertEqual(res_ckpt.optimizer.steps, 10)
            self.assertEqual(full_ckpt.rng.bit_generator.state, res_ckpt.rng.bit_generator.state)
            for (_, p_full), (_, p_res) in zip(
                full_ckpt.model.named_parameters(),
                res_ckpt.model.named_parameters(),
                strict=True,
            ):
                np.testing.assert_array_equal(p_full.value, p_res.value)
            for m_full, m_res in zip(
                full_ckpt.optimizer._first, res_ckpt.optimizer._first, strict=True
            ):
                np.testing.assert_array_equal(m_full, m_res)
            for v_full, v_res in zip(
                full_ckpt.optimizer._second, res_ckpt.optimizer._second, strict=True
            ):
                np.testing.assert_array_equal(v_full, v_res)
            # Both runs tracked best checkpoints on the same validation file.
            assert full_ckpt.best is not None and res_ckpt.best is not None
            self.assertEqual(full_ckpt.best.validation_sha256, res_ckpt.best.validation_sha256)
            self.assertTrue(full_best.exists())
            self.assertTrue(res_best.exists())


if __name__ == "__main__":
    unittest.main()
