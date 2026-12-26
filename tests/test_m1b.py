"""Acceptance tests for M1b: V3/V4 checkpoint schemas, migration, provenance, and downgrade."""

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aklm.checkpoint import (
    LEGACY_SCHEMA_VERSION,
    LEGACY_TRAINING_SCHEMA_VERSION,
    SCHEMA_VERSION,
    TRAINING_SCHEMA_VERSION,
    BestValidation,
    ForkMetadata,
    Provenance,
    TrainingCheckpoint,
    load_model,
    load_model_with_tokenizer,
    load_training_checkpoint,
    save_model,
    save_training_checkpoint,
)
from aklm.cli import train
from aklm.config import ModelConfig
from aklm.generation import generate
from aklm.model.gpt import GPT
from aklm.tokenization.bpe import BPETokenizer, tokenizer_sha256
from aklm.tokenization.byte import ByteTokenizer
from aklm.training.optimizer import AdamW


def _train_args(
    data: Path,
    output: Path,
    *,
    validation_data: Path | None = None,
    save_best: Path | None = None,
    resume: Path | None = None,
    fork: Path | None = None,
    tokenizer: Path | None = None,
    steps: int = 4,
    batch_size: int | None = 2,
    context: int | None = 8,
    dim: int | None = 8,
    heads: int | None = 2,
    layers: int | None = 1,
    hidden: int | None = 16,
    lr: float | None = 0.003,
    seed: int | None = 7,
    log_every: int = 2,
    eval_every: int | None = None,
    checkpoint_every: int | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        data=data,
        output=output,
        validation_data=validation_data,
        save_best=save_best,
        resume=resume,
        fork=fork,
        tokenizer=tokenizer,
        steps=steps,
        batch_size=batch_size,
        context=context,
        dim=dim,
        heads=heads,
        layers=layers,
        hidden=hidden,
        lr=lr,
        seed=seed,
        log_every=log_every,
        eval_every=eval_every,
        checkpoint_every=checkpoint_every,
    )


def _write_legacy_v1(path: Path, model: GPT, *, tokenizer: BPETokenizer | None = None) -> None:
    payload: dict[str, object] = {"version": LEGACY_SCHEMA_VERSION, "config": asdict(model.config)}
    if tokenizer is not None:
        payload["tokenizer"] = tokenizer.to_dict()
    arrays = {name: param.value for name, param in model.named_parameters()}
    np.savez_compressed(path, metadata=np.array(json.dumps(payload)), **arrays)


def _write_legacy_v2(
    path: Path,
    model: GPT,
    optimizer: AdamW,
    *,
    completed_steps: int,
    batch_size: int,
    data_sha256: str,
    rng: np.random.Generator,
    tokenizer: BPETokenizer | None = None,
    best: BestValidation | None = None,
    fork: ForkMetadata | None = None,
) -> None:
    opt_meta, first, second = optimizer.state_dict()
    training: dict[str, object] = {
        "completed_steps": completed_steps,
        "batch_size": batch_size,
        "data_sha256": data_sha256,
        "optimizer": opt_meta,
        "rng_state": rng.bit_generator.state,
    }
    if best is not None:
        training["best"] = asdict(best)
    if fork is not None:
        training["fork"] = asdict(fork)
    payload: dict[str, object] = {
        "version": LEGACY_TRAINING_SCHEMA_VERSION,
        "config": asdict(model.config),
        "training": training,
    }
    if tokenizer is not None:
        payload["tokenizer"] = tokenizer.to_dict()
    arrays: dict[str, np.ndarray] = {}
    for (name, param), m_buf, v_buf in zip(model.named_parameters(), first, second, strict=True):
        arrays[name] = param.value
        arrays[f"opt.m.{name}"] = m_buf
        arrays[f"opt.v.{name}"] = v_buf
    np.savez_compressed(path, metadata=np.array(json.dumps(payload)), **arrays)


def _read_raw_metadata(path: Path) -> tuple[dict[str, object], set[str]]:
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(archive["metadata"].item()), set(archive.files)


class M1bCheckpointTests(unittest.TestCase):
    def test_legacy_v1_v2_compatibility_and_small_vocab(self) -> None:
        tok = BPETokenizer([(ord("a"), ord("b")), (ord("c"), ord("d"))])
        byte_cfg = ModelConfig(
            vocab_size=256, context_length=8, embedding_dim=8, num_heads=2, num_layers=1
        )
        bpe_cfg = ModelConfig(
            vocab_size=tok.vocab_size, context_length=8, embedding_dim=8, num_heads=2, num_layers=1
        )
        small_cfg = ModelConfig(
            vocab_size=4, context_length=4, embedding_dim=4, num_heads=2, num_layers=1
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            train_path.write_text("abcd abcd efgh " * 6, encoding="utf-8")
            data_sha = hashlib.sha256(train_path.read_bytes()).hexdigest()

            byte_model = GPT(byte_cfg, seed=1)
            bpe_model = GPT(bpe_cfg, seed=2)
            small_model = GPT(small_cfg, seed=3)

            v1_byte = root / "v1_byte.npz"
            v1_bpe = root / "v1_bpe.npz"
            v1_small = root / "v1_small.npz"
            _write_legacy_v1(v1_byte, byte_model)
            _write_legacy_v1(v1_bpe, bpe_model, tokenizer=tok)
            _write_legacy_v1(v1_small, small_model)

            m_byte, t_byte = load_model_with_tokenizer(v1_byte)
            self.assertIsInstance(t_byte, ByteTokenizer)
            np.testing.assert_array_equal(
                generate(m_byte, [97, 98], max_new_tokens=3, temperature=0.0),
                generate(byte_model, [97, 98], max_new_tokens=3, temperature=0.0),
            )
            m_bpe, t_bpe = load_model_with_tokenizer(v1_bpe)
            self.assertIsInstance(t_bpe, BPETokenizer)
            self.assertEqual(t_bpe.sha256(), tok.sha256())
            np.testing.assert_array_equal(
                generate(m_bpe, tok.encode("ab"), max_new_tokens=3, temperature=0.0),
                generate(bpe_model, tok.encode("ab"), max_new_tokens=3, temperature=0.0),
            )
            m_small = load_model(v1_small)
            np.testing.assert_array_equal(
                m_small.forward(np.array([[0, 1, 2]])),
                small_model.forward(np.array([[0, 1, 2]])),
            )

            # V2 byte & BPE can be resumed to distinct paths and forked into V4.
            v2_bpe = root / "v2_bpe.npz"
            v2_bytes_before = _write_legacy_v2(
                v2_bpe,
                bpe_model,
                AdamW(bpe_model.named_parameters(), learning_rate=0.003),
                completed_steps=0,
                batch_size=2,
                data_sha256=data_sha,
                rng=np.random.default_rng(11),
                tokenizer=tok,
            )
            del v2_bytes_before
            orig_v2 = v2_bpe.read_bytes()
            upgraded = root / "v4_from_v2.npz"
            forked = root / "v4_fork_from_v2.npz"
            with redirect_stdout(io.StringIO()):
                train(
                    _train_args(
                        train_path,
                        upgraded,
                        resume=v2_bpe,
                        steps=2,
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
                train(
                    _train_args(
                        train_path,
                        forked,
                        fork=v2_bpe,
                        steps=2,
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
            self.assertEqual(v2_bpe.read_bytes(), orig_v2)
            up_ckpt = load_training_checkpoint(upgraded)
            fk_ckpt = load_training_checkpoint(forked)
            self.assertEqual(up_ckpt.schema_version, TRAINING_SCHEMA_VERSION)
            self.assertEqual(fk_ckpt.schema_version, TRAINING_SCHEMA_VERSION)
            assert up_ckpt.provenance is not None and fk_ckpt.provenance is not None
            self.assertEqual(up_ckpt.provenance.origin, "legacy_resume")
            self.assertIsNone(up_ckpt.provenance.prior_run_id)
            self.assertIsNone(up_ckpt.provenance.initial_seed)
            self.assertEqual(fk_ckpt.provenance.origin, "fork")
            self.assertIsNone(fk_ckpt.provenance.prior_run_id)

    def test_v3_v4_formats_and_zero_merge_bpe_distinction(self) -> None:
        zero_bpe = BPETokenizer([])
        bpe = BPETokenizer([(ord("a"), ord("b"))])
        byte_cfg = ModelConfig(
            vocab_size=256, context_length=4, embedding_dim=4, num_heads=2, num_layers=1
        )
        bpe_cfg = ModelConfig(
            vocab_size=257, context_length=4, embedding_dim=4, num_heads=2, num_layers=1
        )
        small_cfg = ModelConfig(
            vocab_size=4, context_length=4, embedding_dim=4, num_heads=2, num_layers=1
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Byte V3
            m_byte = GPT(byte_cfg, seed=1)
            p_v3_byte = root / "v3_byte.npz"
            save_model(m_byte, p_v3_byte, tokenizer=ByteTokenizer())
            meta, _ = _read_raw_metadata(p_v3_byte)
            self.assertEqual(meta["version"], SCHEMA_VERSION)
            self.assertEqual(meta["kind"], "weights")
            self.assertEqual(meta["tokenizer"], {"type": "byte", "vocab_size": 256})
            self.assertIsInstance(load_model_with_tokenizer(p_v3_byte)[1], ByteTokenizer)

            # Zero-merge BPE V3 (distinct from byte even though vocab_size == 256)
            p_v3_zero = root / "v3_zero_bpe.npz"
            save_model(m_byte, p_v3_zero, tokenizer=zero_bpe)
            meta_z, _ = _read_raw_metadata(p_v3_zero)
            self.assertEqual(meta_z["version"], SCHEMA_VERSION)
            self.assertEqual(meta_z["kind"], "weights")
            self.assertEqual(meta_z["tokenizer"]["type"], "bpe")  # type: ignore[index]
            self.assertEqual(meta_z["tokenizer"]["merges"], [])  # type: ignore[index]
            self.assertIsInstance(load_model_with_tokenizer(p_v3_zero)[1], BPETokenizer)

            # Tokenizer-free small-vocab V3 and V4
            m_small = GPT(small_cfg, seed=2)
            p_v3_small = root / "v3_small.npz"
            save_model(m_small, p_v3_small)
            meta_s, _ = _read_raw_metadata(p_v3_small)
            self.assertEqual(meta_s["tokenizer"], {"type": "none", "vocab_size": 4})
            self.assertIsInstance(load_model(p_v3_small), GPT)
            with self.assertRaisesRegex(ValueError, "tokenizer-free"):
                load_model_with_tokenizer(p_v3_small)

            p_v4_small = root / "v4_small.npz"
            save_training_checkpoint(
                m_small,
                AdamW(m_small.named_parameters()),
                p_v4_small,
                completed_steps=0,
                batch_size=2,
                data_sha256="a" * 64,
                rng=np.random.default_rng(0),
            )
            ckpt_s = load_training_checkpoint(p_v4_small)
            self.assertEqual(ckpt_s.schema_version, TRAINING_SCHEMA_VERSION)
            self.assertIsNone(ckpt_s.tokenizer)
            assert ckpt_s.provenance is not None
            self.assertEqual(ckpt_s.provenance.origin, "unknown")
            self.assertIsNone(ckpt_s.provenance.eval_enabled)

            # BPE V4
            m_bpe = GPT(bpe_cfg, seed=3)
            p_v4_bpe = root / "v4_bpe.npz"
            save_training_checkpoint(
                m_bpe,
                AdamW(m_bpe.named_parameters()),
                p_v4_bpe,
                completed_steps=0,
                batch_size=2,
                data_sha256="b" * 64,
                rng=np.random.default_rng(1),
                tokenizer=bpe,
            )
            meta_b, keys_b = _read_raw_metadata(p_v4_bpe)
            self.assertEqual(meta_b["version"], TRAINING_SCHEMA_VERSION)
            self.assertEqual(meta_b["kind"], "training")
            param_names = {n for n, _ in m_bpe.named_parameters()}
            expected_keys = (
                {"metadata"}
                | param_names
                | {f"opt.m.{n}" for n in param_names}
                | {f"opt.v.{n}" for n in param_names}
            )
            self.assertEqual(keys_b, expected_keys)
            self.assertIsInstance(load_model_with_tokenizer(p_v4_bpe)[1], BPETokenizer)

    def test_downgrade_rejection_with_historical_32282e7_loader(self) -> None:
        verify_rev = subprocess.run(
            ["git", "cat-file", "-e", "32282e7^{commit}"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            verify_rev.returncode,
            0,
            msg=(
                "Historical commit 32282e7 is missing; CI must fetch full history (fetch-depth: 0)."
            ),
        )
        tok = BPETokenizer([(ord("a"), ord("b"))])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_src = root / "old_repo"
            old_src.mkdir()
            archive = subprocess.run(
                ["git", "archive", "32282e7", "src/aklm"],
                capture_output=True,
                check=True,
            )
            with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tf:
                tf.extractall(old_src, filter="data")

            byte_cfg = ModelConfig(
                vocab_size=256, context_length=4, embedding_dim=4, num_heads=2, num_layers=1
            )
            bpe_cfg = ModelConfig(
                vocab_size=257, context_length=4, embedding_dim=4, num_heads=2, num_layers=1
            )
            paths: dict[str, Path] = {
                "v3_byte": root / "v3_byte.npz",
                "v3_bpe": root / "v3_bpe.npz",
                "v4_byte": root / "v4_byte.npz",
                "v4_bpe": root / "v4_bpe.npz",
            }
            m_byte = GPT(byte_cfg, seed=0)
            m_bpe = GPT(bpe_cfg, seed=0)
            save_model(m_byte, paths["v3_byte"], tokenizer=ByteTokenizer())
            save_model(m_bpe, paths["v3_bpe"], tokenizer=tok)
            save_training_checkpoint(
                m_byte,
                AdamW(m_byte.named_parameters()),
                paths["v4_byte"],
                completed_steps=0,
                batch_size=2,
                data_sha256="a" * 64,
                rng=np.random.default_rng(0),
                tokenizer=ByteTokenizer(),
            )
            save_training_checkpoint(
                m_bpe,
                AdamW(m_bpe.named_parameters()),
                paths["v4_bpe"],
                completed_steps=0,
                batch_size=2,
                data_sha256="a" * 64,
                rng=np.random.default_rng(0),
                tokenizer=tok,
            )
            train_path = root / "train.txt"
            train_path.write_text("abcd abcd efgh " * 3, encoding="utf-8")
            cli_out = root / "must_not_exist.npz"

            check_script = (
                "import argparse, sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(old_src / 'src')!r})\n"
                "from aklm.checkpoint import load_model, load_training_checkpoint\n"
                "from aklm.cli import train\n"
                f"train_data = Path({str(train_path)!r})\n"
                f"out_path = Path({str(cli_out)!r})\n"
                "for t in sys.argv[1:]:\n"
                "    p = Path(t)\n"
                "    for fn in (load_model, load_training_checkpoint):\n"
                "        try:\n"
                "            fn(p)\n"
                "            sys.exit(f'UNEXPECTED ACCEPT: {fn.__name__}({t})')\n"
                "        except ValueError as e:\n"
                "            msg = str(e)\n"
                "            assert 'Unsupported checkpoint schema' in msg, f'BAD MSG: {msg}'\n"
                "    ns = argparse.Namespace(\n"
                "        data=train_data, output=out_path, validation_data=None,\n"
                "        save_best=None, eval_every=None, checkpoint_every=None,\n"
                "        resume=p,\n"
                "        steps=2, batch_size=None, context=None, dim=None, heads=None,\n"
                "        layers=None, hidden=None, lr=None, seed=None, log_every=1,\n"
                "    )\n"
                "    try:\n"
                "        train(ns)\n"
                "        sys.exit(f'UNEXPECTED CLI ACCEPT: resume({t})')\n"
                "    except ValueError as e:\n"
                "        msg = str(e)\n"
                "        assert 'Unsupported checkpoint schema' in msg, f'BAD CLI MSG: {msg}'\n"
                "    assert not out_path.exists(), f'CLI CREATED OUTPUT for resume({t})'\n"
                "print('ALL_REJECTED')\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", check_script, *(str(p) for p in paths.values())],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertIn("ALL_REJECTED", proc.stdout)
            self.assertFalse(cli_out.exists())

    def test_invalid_schema_provenance_and_weights_only_resume(self) -> None:
        cfg = ModelConfig(
            vocab_size=256, context_length=4, embedding_dim=4, num_heads=2, num_layers=1
        )
        model = GPT(cfg, seed=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            v3_path = root / "v3.npz"
            v4_path = root / "v4.npz"
            save_model(model, v3_path, tokenizer=ByteTokenizer())
            save_training_checkpoint(
                model,
                AdamW(model.named_parameters()),
                v4_path,
                completed_steps=0,
                batch_size=2,
                data_sha256="a" * 64,
                rng=np.random.default_rng(0),
                tokenizer=ByteTokenizer(),
            )
            with self.assertRaisesRegex(ValueError, "training state"):
                load_training_checkpoint(v3_path)

            with np.load(v4_path, allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            base_meta = json.loads(arrays["metadata"].item())

            bad_cases: list[tuple[str, dict[str, object]]] = []
            # Unknown version
            m = json.loads(json.dumps(base_meta))
            m["version"] = 99
            bad_cases.append(("unknown_version", m))
            # Bool version
            m = json.loads(json.dumps(base_meta))
            m["version"] = True
            bad_cases.append(("bool_version", m))
            # Wrong kind
            m = json.loads(json.dumps(base_meta))
            m["kind"] = "weights"
            bad_cases.append(("wrong_kind", m))
            # Missing provenance
            m = json.loads(json.dumps(base_meta))
            m.pop("provenance")
            bad_cases.append(("missing_provenance", m))
            # Missing tokenizer in V4
            m = json.loads(json.dumps(base_meta))
            m.pop("tokenizer")
            bad_cases.append(("missing_tokenizer", m))
            # Bool in integer field
            m = json.loads(json.dumps(base_meta))
            m["training"]["completed_steps"] = False
            bad_cases.append(("bool_steps", m))
            # Eval enabled with null eval_every
            m = json.loads(json.dumps(base_meta))
            m["provenance"]["eval_enabled"] = True
            bad_cases.append(("bad_eval_schedule", m))
            # origin="fork" without fork metadata
            m = json.loads(json.dumps(base_meta))
            m["provenance"]["origin"] = "fork"
            m["provenance"]["source_sha256"] = "b" * 64
            bad_cases.append(("fork_without_metadata", m))
            # origin="fork" with run_id == prior_run_id
            m = json.loads(json.dumps(base_meta))
            m["training"]["completed_steps"] = 2
            m["training"]["optimizer"]["steps"] = 2
            m["training"]["fork"] = {
                "source_path": "p.npz",
                "source_sha256": "b" * 64,
                "source_completed_steps": 1,
                "source_learning_rate": 0.001,
                "learning_rate": 0.001,
            }
            m["provenance"]["origin"] = "fork"
            m["provenance"]["source_sha256"] = "b" * 64
            m["provenance"]["prior_run_id"] = m["provenance"]["run_id"]
            bad_cases.append(("fork_same_run_id", m))
            # origin="fork" with mismatched source_sha256
            m = json.loads(json.dumps(m))
            m["provenance"]["prior_run_id"] = "other-parent-id"
            m["provenance"]["source_sha256"] = "c" * 64
            bad_cases.append(("fork_mismatched_source_sha", m))

            for label, bad_meta in bad_cases:
                bad_path = root / f"{label}.npz"
                np.savez_compressed(
                    bad_path, **dict(arrays, metadata=np.array(json.dumps(bad_meta)))
                )
                for loader_name, loader in (
                    ("load_model", load_model),
                    ("load_model_with_tokenizer", load_model_with_tokenizer),
                    ("load_training_checkpoint", load_training_checkpoint),
                ):
                    with (
                        self.subTest(case=label, loader=loader_name),
                        self.assertRaises(ValueError),
                    ):
                        loader(bad_path)

            # Direct save with invalid provenance preserves existing destination bytes.
            existing = root / "existing.npz"
            existing.write_bytes(b"keep-me-intact")
            with self.assertRaises(ValueError):
                save_training_checkpoint(
                    model,
                    AdamW(model.named_parameters()),
                    existing,
                    completed_steps=0,
                    batch_size=2,
                    data_sha256="a" * 64,
                    rng=np.random.default_rng(0),
                    tokenizer=ByteTokenizer(),
                    provenance=Provenance(
                        run_id="same",
                        origin="fork",
                        prior_run_id="same",
                        source_sha256="b" * 64,
                        initial_seed=0,
                        invocation_start_step=None,
                        invocation_target_steps=None,
                        eval_enabled=False,
                        eval_every=None,
                        validation_sha256=None,
                        python_version=platform.python_version(),
                        numpy_version=np.__version__,
                    ),
                )
            self.assertEqual(existing.read_bytes(), b"keep-me-intact")

    def assert_same_training_state(
        self, expected: TrainingCheckpoint, actual: TrainingCheckpoint
    ) -> None:
        self.assertEqual(actual.completed_steps, expected.completed_steps)
        self.assertEqual(actual.optimizer.steps, expected.completed_steps)
        self.assertEqual(expected.optimizer.steps, expected.completed_steps)
        self.assertEqual(actual.rng.bit_generator.state, expected.rng.bit_generator.state)
        assert expected.tokenizer is not None and actual.tokenizer is not None
        self.assertEqual(tokenizer_sha256(actual.tokenizer), tokenizer_sha256(expected.tokenizer))
        for (name, left), (other_name, right) in zip(
            expected.model.named_parameters(), actual.model.named_parameters(), strict=True
        ):
            self.assertEqual(name, other_name)
            np.testing.assert_array_equal(left.value, right.value)
        for left, right in zip(expected.optimizer._first, actual.optimizer._first, strict=True):
            np.testing.assert_array_equal(left, right)
        for left, right in zip(expected.optimizer._second, actual.optimizer._second, strict=True):
            np.testing.assert_array_equal(left, right)

    def test_exact_continuation_byte_and_bpe_with_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "train.txt"
            validation = root / "val.txt"
            data.write_text("abcd efgh abcd efgh ijkl mnop " * 3, encoding="utf-8")
            validation.write_text("qrst uvwx abcd efgh abcd", encoding="utf-8")
            tok_path = root / "tok.json"
            BPETokenizer([(97, 98), (99, 100)]).save(tok_path)
            for mode, tokenizer in (("byte", None), ("bpe", tok_path)):
                with self.subTest(mode=mode), redirect_stdout(io.StringIO()):
                    full, mid, resumed, forked = (
                        root / f"{mode}_{name}.npz" for name in ("full", "mid", "resume", "fork")
                    )
                    for output, steps in ((full, 8), (mid, 4)):
                        train(
                            _train_args(
                                data,
                                output,
                                validation_data=validation,
                                tokenizer=tokenizer,
                                steps=steps,
                                seed=17,
                                eval_every=3,
                                checkpoint_every=4,
                            )
                        )
                    source_bytes = mid.read_bytes()
                    source = load_training_checkpoint(mid)
                    for output, flag in ((resumed, "resume"), (forked, "fork")):
                        train(
                            _train_args(
                                data,
                                output,
                                validation_data=validation,
                                steps=8,
                                eval_every=3,
                                resume=mid if flag == "resume" else None,
                                fork=mid if flag == "fork" else None,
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
                    self.assertEqual(mid.read_bytes(), source_bytes)
                    reference = load_training_checkpoint(full)
                    self.assertEqual(reference.completed_steps, 8)
                    resume = load_training_checkpoint(resumed)
                    fork = load_training_checkpoint(forked)
                    for result in (resume, fork):
                        self.assert_same_training_state(reference, result)
                        assert result.provenance is not None
                        self.assertEqual(
                            result.provenance.source_sha256,
                            hashlib.sha256(source_bytes).hexdigest(),
                        )
                        self.assertEqual(result.provenance.initial_seed, 17)
                        self.assertEqual(
                            result.provenance.python_version, platform.python_version()
                        )
                        self.assertEqual(result.provenance.numpy_version, np.__version__)
                    assert source.provenance and resume.provenance and fork.provenance
                    self.assertEqual(resume.provenance.origin, "resume")
                    self.assertEqual(resume.provenance.run_id, source.provenance.run_id)
                    self.assertEqual(fork.provenance.origin, "fork")
                    self.assertNotEqual(fork.provenance.run_id, source.provenance.run_id)
                    self.assertEqual(fork.provenance.prior_run_id, source.provenance.run_id)

    def test_cli_checkpoint_failures_preserve_destinations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, validation = root / "train.txt", root / "val.txt"
            data.write_text("abcd" * 24, encoding="utf-8")
            validation.write_text("dcba" * 12, encoding="utf-8")
            source, best = root / "source.npz", root / "best.npz"
            with patch("aklm.cli.evaluate_loss", return_value=3.0), redirect_stdout(io.StringIO()):
                train(
                    _train_args(data, source, steps=1, validation_data=validation, save_best=best)
                )
            wrong_tokenizer = root / "wrong.json"
            BPETokenizer([(97, 98)]).save(wrong_tokenizer)
            weights = root / "weights.npz"
            save_model(load_model(source), weights)
            with np.load(source, allow_pickle=False) as archive:
                arrays = dict(archive)
            metadata = json.loads(arrays["metadata"].item())
            del metadata["provenance"]
            malformed = root / "malformed.npz"
            np.savez_compressed(malformed, **dict(arrays, metadata=np.array(json.dumps(metadata))))
            corrupt = root / "corrupt.npz"
            moment = next(key for key in arrays if key.startswith("opt.m."))
            np.savez_compressed(corrupt, **{**arrays, moment: arrays[moment].ravel()[:1]})
            output = root / "output.npz"
            missing_best = root / "missing_best.npz"
            for label, checkpoint, dim, tokenizer in (
                ("metadata", malformed, None, None),
                ("moment", corrupt, None, None),
                ("weights", weights, None, None),
                ("dimension", source, 16, None),
                ("tokenizer", source, None, wrong_tokenizer),
            ):
                original = checkpoint.read_bytes()
                for mode in ("resume", "fork"):
                    with self.subTest(case=label, mode=mode):
                        if mode == "resume":
                            output.write_bytes(b"existing output")
                        else:
                            output.unlink(missing_ok=True)
                        args = _train_args(
                            data,
                            output,
                            validation_data=validation,
                            save_best=missing_best,
                            resume=checkpoint if mode == "resume" else None,
                            fork=checkpoint if mode == "fork" else None,
                            tokenizer=tokenizer,
                            dim=dim,
                            batch_size=None,
                            context=None,
                            heads=None,
                            layers=None,
                            hidden=None,
                            lr=None,
                            seed=None,
                        )
                        with self.assertRaises(ValueError):
                            train(args)
                        self.assertEqual(checkpoint.read_bytes(), original)
                        self.assertFalse(missing_best.exists())
                        if mode == "resume":
                            self.assertEqual(output.read_bytes(), b"existing output")
                        else:
                            self.assertFalse(output.exists())

            # A valid best archive with a different recorded loss must fail before either write.
            metadata = json.loads(arrays["metadata"].item())
            metadata["training"]["best"]["val_loss"] = 2.0
            np.savez_compressed(best, **dict(arrays, metadata=np.array(json.dumps(metadata))))
            output.write_bytes(b"existing output")
            originals = {path: path.read_bytes() for path in (source, best, output)}
            with self.assertRaisesRegex(ValueError, "best val_loss"):
                train(
                    _train_args(
                        data,
                        output,
                        validation_data=validation,
                        save_best=best,
                        resume=source,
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
            for path, original in originals.items():
                self.assertEqual(path.read_bytes(), original)

    def test_v2_migration_same_path_rejected_relocation_and_missing_best_recovery(self) -> None:
        cfg = ModelConfig(
            vocab_size=256, context_length=8, embedding_dim=8, num_heads=2, num_layers=1
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 3, encoding="utf-8")
            val_path.write_text("zyxwvutsrqponmlkjihgfedcba9876543210", encoding="utf-8")
            data_sha = hashlib.sha256(train_path.read_bytes()).hexdigest()
            val_sha = hashlib.sha256(val_path.read_bytes()).hexdigest()

            model = GPT(cfg, seed=5)
            optimizer = AdamW(model.named_parameters(), learning_rate=0.003)
            rng = np.random.default_rng(5)
            v2_path = root / "legacy_v2.npz"
            best_meta = BestValidation(val_loss=4.5, step=0, validation_sha256=val_sha)
            _write_legacy_v2(
                v2_path,
                model,
                optimizer,
                completed_steps=0,
                batch_size=2,
                data_sha256=data_sha,
                rng=rng,
                best=best_meta,
            )
            v2_bytes = v2_path.read_bytes()
            v2_sha = hashlib.sha256(v2_bytes).hexdigest()

            # Same-path, symlink, relative, and hard-link V2 -> V4 resumes must be rejected.
            subdir = root / "sub"
            subdir.mkdir()
            relative_v2 = subdir / ".." / v2_path.name
            symlink_v2 = root / "symlink_v2.npz"
            symlink_v2.symlink_to(v2_path)
            hardlink_v2 = root / "hardlink_v2.npz"
            os.link(v2_path, hardlink_v2)
            for label, alias in (
                ("same_path", v2_path),
                ("relative", relative_v2),
                ("symlink", symlink_v2),
                ("hardlink", hardlink_v2),
            ):
                with (
                    self.subTest(alias=label),
                    self.assertRaisesRegex(ValueError, "distinct --output"),
                ):
                    train(
                        _train_args(
                            train_path,
                            alias,
                            validation_data=val_path,
                            resume=v2_path,
                            steps=2,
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
                self.assertEqual(v2_path.read_bytes(), v2_bytes)
            symlink_v2.unlink()
            hardlink_v2.unlink()

            # Relocate source V2, resume to distinct V4 path with absent --save-best.
            # Missing-best recovery must write a V4 archive (not byte-copy V2).
            moved_v2 = root / "moved_v2.npz"
            v2_path.rename(moved_v2)
            out_v4 = root / "migrated_v4.npz"
            recovered_best = root / "recovered_best_v4.npz"
            with (
                patch("aklm.cli.evaluate_loss", side_effect=[5.0, 5.1]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    _train_args(
                        train_path,
                        out_v4,
                        validation_data=val_path,
                        save_best=recovered_best,
                        resume=moved_v2,
                        steps=2,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                        eval_every=1,
                        log_every=1,
                    )
                )
            self.assertEqual(moved_v2.read_bytes(), v2_bytes)
            rec = load_training_checkpoint(recovered_best)
            legacy = load_training_checkpoint(moved_v2)
            self.assert_same_training_state(legacy, rec)
            self.assertEqual(rec.best, legacy.best)
            out = load_training_checkpoint(out_v4)
            self.assertEqual(rec.schema_version, TRAINING_SCHEMA_VERSION)
            self.assertEqual(rec.completed_steps, 0)
            assert rec.best is not None
            self.assertEqual(rec.best.step, 0)
            self.assertEqual(rec.best.val_loss, 4.5)
            assert rec.provenance is not None and out.provenance is not None
            self.assertEqual(rec.provenance.origin, "legacy_resume")
            self.assertEqual(rec.provenance.source_sha256, v2_sha)
            self.assertIsNone(rec.provenance.initial_seed)
            self.assertIsNone(rec.provenance.prior_run_id)
            self.assertIsNone(rec.provenance.eval_enabled)
            self.assertEqual(out.schema_version, TRAINING_SCHEMA_VERSION)
            self.assertEqual(out.provenance.source_sha256, v2_sha)

            # In-place V4 resume records exact SHA-256 of the prior V4 bytes.
            before_inplace_sha = hashlib.sha256(out_v4.read_bytes()).hexdigest()
            with redirect_stdout(io.StringIO()):
                train(
                    _train_args(
                        train_path,
                        out_v4,
                        resume=out_v4,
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
            after_inplace = load_training_checkpoint(out_v4)
            assert after_inplace.provenance is not None
            self.assertEqual(after_inplace.provenance.origin, "resume")
            self.assertEqual(after_inplace.provenance.source_sha256, before_inplace_sha)
            self.assertEqual(after_inplace.provenance.eval_enabled, False)
            self.assertIsNone(after_inplace.provenance.eval_every)
            self.assertIsNone(after_inplace.provenance.validation_sha256)

            # Direct Provenance validation rejects bad combinations.
            with self.assertRaisesRegex(ValueError, "null source_sha256"):
                save_training_checkpoint(
                    model,
                    AdamW(model.named_parameters()),
                    root / "bad_prov.npz",
                    completed_steps=0,
                    batch_size=2,
                    data_sha256=data_sha,
                    rng=np.random.default_rng(0),
                    tokenizer=ByteTokenizer(),
                    provenance=Provenance(
                        run_id="r1",
                        origin="fresh",
                        prior_run_id=None,
                        source_sha256="a" * 64,
                        initial_seed=0,
                        invocation_start_step=None,
                        invocation_target_steps=None,
                        eval_enabled=False,
                        eval_every=None,
                        validation_sha256=None,
                        python_version=platform.python_version(),
                        numpy_version=np.__version__,
                    ),
                )
            self.assertFalse((root / "bad_prov.npz").exists())

    def test_eval_schedule_best_selection_and_fork_resume_source_hashes(self) -> None:
        """Uninterrupted evals [1,3,6,8], split [1,3,4]+[5,6,8], fork [5,6,8]."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 3, encoding="utf-8")
            val_path.write_text("zyxwvutsrqponmlkjihgfedcba9876543210", encoding="utf-8")

            # Step 5 has the lowest loss: only split/fork evaluate step 5!
            loss_by_step = {1: 5.0, 2: 4.9, 3: 4.0, 4: 4.2, 5: 2.0, 6: 3.5, 7: 4.1, 8: 4.5}

            def make_eval_spy(evaluated: list[int]) -> object:
                def spy(model: GPT, dataset: object, batch_size: int) -> float:
                    step = model.blocks[0].attn.qkv.weight.value.size  # unused
                    del step, dataset, batch_size
                    return loss_by_step[evaluated[-1]]

                return spy

            def record_steps(target_steps: list[int]) -> object:
                counter = 0

                def _step(self_tr: object, *args: object, **kwargs: object) -> object:
                    nonlocal counter
                    counter += 1
                    target_steps.append(counter)
                    return orig_step(self_tr, *args, **kwargs)  # type: ignore[arg-type]

                return _step

            from aklm.training.trainer import Trainer

            orig_step = Trainer.step

            def run_with_schedule(fn_args: argparse.Namespace, *, offset: int) -> list[int]:
                eval_steps: list[int] = []
                cur = offset

                def _step(self_tr: Trainer, inputs: np.ndarray, targets: np.ndarray) -> object:
                    nonlocal cur
                    cur += 1
                    return orig_step(self_tr, inputs, targets)

                def _eval(*_args: object, **_kwargs: object) -> float:
                    eval_steps.append(cur)
                    return loss_by_step[cur]

                with (
                    patch.object(Trainer, "step", _step),
                    patch("aklm.cli.evaluate_loss", side_effect=_eval),
                    redirect_stdout(io.StringIO()),
                ):
                    train(fn_args)
                return eval_steps

            del make_eval_spy, record_steps

            full_out = root / "full.npz"
            full_best = root / "full_best.npz"
            mid_out = root / "mid.npz"
            mid_best = root / "mid_best.npz"
            res_out = root / "res.npz"
            res_best = root / "res_best.npz"
            fork_out = root / "fork.npz"
            fork_best = root / "fork_best.npz"

            evals_full = run_with_schedule(
                _train_args(
                    train_path,
                    full_out,
                    validation_data=val_path,
                    save_best=full_best,
                    steps=8,
                    eval_every=3,
                    log_every=3,
                    seed=19,
                ),
                offset=0,
            )
            evals_part1 = run_with_schedule(
                _train_args(
                    train_path,
                    mid_out,
                    validation_data=val_path,
                    save_best=mid_best,
                    steps=4,
                    eval_every=3,
                    log_every=3,
                    seed=19,
                ),
                offset=0,
            )
            # Copy mid -> res so res and fork both branch from the exact same checkpoint.
            res_out.write_bytes(mid_out.read_bytes())
            res_best.write_bytes(mid_best.read_bytes())
            mid_sha = hashlib.sha256(mid_out.read_bytes()).hexdigest()

            evals_part2 = run_with_schedule(
                _train_args(
                    train_path,
                    res_out,
                    validation_data=val_path,
                    save_best=res_best,
                    resume=res_out,
                    steps=8,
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
                ),
                offset=4,
            )
            evals_fork = run_with_schedule(
                _train_args(
                    train_path,
                    fork_out,
                    validation_data=val_path,
                    save_best=fork_best,
                    fork=mid_out,
                    steps=8,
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
                ),
                offset=4,
            )

            self.assertEqual(evals_full, [1, 3, 6, 8])
            self.assertEqual(evals_part1, [1, 3, 4])
            self.assertEqual(evals_part2, [5, 6, 8])
            self.assertEqual(evals_fork, [5, 6, 8])

            c_full = load_training_checkpoint(full_out)
            c_res = load_training_checkpoint(res_out)
            c_fork = load_training_checkpoint(fork_out)
            assert c_full.best is not None and c_res.best is not None and c_fork.best is not None
            self.assertEqual((c_full.best.step, c_full.best.val_loss), (6, 3.5))
            self.assertEqual((c_res.best.step, c_res.best.val_loss), (5, 2.0))
            self.assertEqual((c_fork.best.step, c_fork.best.val_loss), (5, 2.0))

            # Optimization state is still bit-exact across full, resumed, and same-LR fork.
            self.assertEqual(c_full.rng.bit_generator.state, c_res.rng.bit_generator.state)
            self.assertEqual(c_full.rng.bit_generator.state, c_fork.rng.bit_generator.state)
            for (_, pf), (_, pr), (_, pk) in zip(
                c_full.model.named_parameters(),
                c_res.model.named_parameters(),
                c_fork.model.named_parameters(),
                strict=True,
            ):
                np.testing.assert_array_equal(pf.value, pr.value)
                np.testing.assert_array_equal(pf.value, pk.value)

            # Resume the forked V4 checkpoint: provenance.source_sha256 != fork.source_sha256.
            fork_before_sha = hashlib.sha256(fork_out.read_bytes()).hexdigest()
            assert c_fork.provenance is not None and c_fork.fork is not None
            self.assertEqual(c_fork.provenance.source_sha256, mid_sha)
            self.assertEqual(c_fork.fork.source_sha256, mid_sha)
            with redirect_stdout(io.StringIO()):
                train(
                    _train_args(
                        train_path,
                        fork_out,
                        resume=fork_out,
                        steps=10,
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
            resumed_fork = load_training_checkpoint(fork_out)
            assert resumed_fork.provenance is not None and resumed_fork.fork is not None
            self.assertEqual(resumed_fork.provenance.run_id, c_fork.provenance.run_id)
            self.assertEqual(resumed_fork.provenance.prior_run_id, c_fork.provenance.prior_run_id)
            self.assertEqual(resumed_fork.provenance.origin, "resume")
            self.assertEqual(resumed_fork.provenance.source_sha256, fork_before_sha)
            self.assertEqual(resumed_fork.fork.source_sha256, mid_sha)
            self.assertNotEqual(
                resumed_fork.provenance.source_sha256, resumed_fork.fork.source_sha256
            )

    def test_legacy_v2_best_file_tie_preserves_and_improvement_upgrades_to_v4(self) -> None:
        cfg = ModelConfig(
            vocab_size=256, context_length=8, embedding_dim=8, num_heads=2, num_layers=1
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.txt"
            val_path = root / "val.txt"
            train_path.write_text("abcdefghijklmnopqrstuvwxyz0123456789" * 3, encoding="utf-8")
            val_path.write_text("zyxwvutsrqponmlkjihgfedcba9876543210", encoding="utf-8")
            data_sha = hashlib.sha256(train_path.read_bytes()).hexdigest()
            val_sha = hashlib.sha256(val_path.read_bytes()).hexdigest()

            model = GPT(cfg, seed=12)
            opt = AdamW(model.named_parameters(), learning_rate=0.003)
            rng = np.random.default_rng(12)
            best_meta = BestValidation(val_loss=3.0, step=0, validation_sha256=val_sha)
            v2_latest = root / "v2_latest.npz"
            v2_best = root / "v2_best.npz"
            _write_legacy_v2(
                v2_latest,
                model,
                opt,
                completed_steps=0,
                batch_size=2,
                data_sha256=data_sha,
                rng=rng,
                best=best_meta,
            )
            _write_legacy_v2(
                v2_best,
                model,
                opt,
                completed_steps=0,
                batch_size=2,
                data_sha256=data_sha,
                rng=rng,
                best=best_meta,
            )
            v2_best_bytes = v2_best.read_bytes()
            out_v4 = root / "out_v4.npz"

            # Tie (3.0) preserves the legacy V2 best file byte-for-byte.
            with (
                patch("aklm.cli.evaluate_loss", side_effect=[3.0, 3.5]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    _train_args(
                        train_path,
                        out_v4,
                        validation_data=val_path,
                        save_best=v2_best,
                        resume=v2_latest,
                        steps=2,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                        eval_every=1,
                        log_every=1,
                    )
                )
            self.assertEqual(v2_best.read_bytes(), v2_best_bytes)

            # Strict improvement (2.5 < 3.0) replaces it with a V4 archive.
            with (
                patch("aklm.cli.evaluate_loss", side_effect=[2.5, 2.8]),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    _train_args(
                        train_path,
                        out_v4,
                        validation_data=val_path,
                        save_best=v2_best,
                        resume=out_v4,
                        steps=4,
                        batch_size=None,
                        context=None,
                        dim=None,
                        heads=None,
                        layers=None,
                        hidden=None,
                        lr=None,
                        seed=None,
                        eval_every=1,
                        log_every=1,
                    )
                )
            upgraded_best = load_training_checkpoint(v2_best)
            self.assertEqual(upgraded_best.schema_version, TRAINING_SCHEMA_VERSION)
            assert upgraded_best.best is not None
            self.assertEqual(upgraded_best.best.val_loss, 2.5)
            self.assertEqual(upgraded_best.best.step, 3)

            # Tokenizer-free V4 source rejected by CLI resume and fork without creating output.
            small_cfg = ModelConfig(
                vocab_size=4, context_length=4, embedding_dim=4, num_heads=2, num_layers=1
            )
            small_m = GPT(small_cfg, seed=0)
            small_ckpt = root / "small_v4.npz"
            save_training_checkpoint(
                small_m,
                AdamW(small_m.named_parameters()),
                small_ckpt,
                completed_steps=0,
                batch_size=2,
                data_sha256=data_sha,
                rng=np.random.default_rng(0),
            )
            self.assertIsNone(load_training_checkpoint(small_ckpt).tokenizer)
            self.assertEqual(load_model(small_ckpt).config, small_cfg)
            with self.assertRaisesRegex(ValueError, "tokenizer-free"):
                load_model_with_tokenizer(small_ckpt)
            must_not_exist = root / "nope.npz"
            for flag in ("resume", "fork"):
                with (
                    self.subTest(flag=flag),
                    self.assertRaisesRegex(ValueError, "Tokenizer-free"),
                ):
                    train(
                        _train_args(
                            train_path,
                            must_not_exist,
                            resume=small_ckpt if flag == "resume" else None,
                            fork=small_ckpt if flag == "fork" else None,
                            steps=2,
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
                self.assertFalse(must_not_exist.exists())


if __name__ == "__main__":
    unittest.main()
