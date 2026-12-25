"""Versioned, non-pickle model and training checkpoints."""

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from aklm.config import ModelConfig
from aklm.model.gpt import GPT
from aklm.nn.core import Array, Parameter
from aklm.tokenization.bpe import BPETokenizer, Tokenizer
from aklm.tokenization.byte import ByteTokenizer
from aklm.training.optimizer import AdamW

SCHEMA_VERSION = 1
TRAINING_SCHEMA_VERSION = 2


@dataclass(frozen=True, slots=True)
class BestValidation:
    val_loss: float
    step: int
    validation_sha256: str


@dataclass(frozen=True, slots=True)
class ForkMetadata:
    source_path: str
    source_sha256: str
    source_completed_steps: int
    source_learning_rate: float
    learning_rate: float


@dataclass(frozen=True, slots=True)
class TrainingCheckpoint:
    model: GPT
    optimizer: AdamW
    completed_steps: int
    batch_size: int
    data_sha256: str
    rng: np.random.Generator
    best: BestValidation | None = None
    fork: ForkMetadata | None = None
    tokenizer: Tokenizer = field(default_factory=ByteTokenizer)


def _resolve_tokenizer_for_save(model: GPT, tokenizer: Tokenizer | None) -> Tokenizer | None:
    if tokenizer is None:
        if model.config.vocab_size > ByteTokenizer.vocab_size:
            raise ValueError("A tokenizer is required to save a model with non-byte vocabulary.")
        return ByteTokenizer() if model.config.vocab_size == ByteTokenizer.vocab_size else None
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"model vocab_size ({model.config.vocab_size})."
        )
    return tokenizer


def _load_tokenizer_from_metadata(metadata: Mapping[str, Any], config: ModelConfig) -> Tokenizer:
    raw_tokenizer = metadata.get("tokenizer")
    if raw_tokenizer is None:
        if config.vocab_size > ByteTokenizer.vocab_size:
            raise ValueError("Checkpoint is missing required tokenizer metadata.")
        return ByteTokenizer()
    if not isinstance(raw_tokenizer, dict):
        raise ValueError("Invalid tokenizer metadata in checkpoint.")
    tok_type = raw_tokenizer.get("type")
    if tok_type == "byte":
        if raw_tokenizer.get("vocab_size") != ByteTokenizer.vocab_size:
            raise ValueError("Byte tokenizer vocab_size must be 256.")
        tokenizer: Tokenizer = ByteTokenizer()
    elif tok_type == "bpe":
        tokenizer = BPETokenizer.from_dict(raw_tokenizer)
    else:
        raise ValueError(f"Unsupported tokenizer type in checkpoint: {tok_type}")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            f"Checkpoint tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"model vocab_size ({config.vocab_size})."
        )
    return tokenizer


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdefABCDEF" for ch in value)
    )


def _validate_best_validation(best: BestValidation, *, completed_steps: int) -> BestValidation:
    if isinstance(best.val_loss, bool) or not isinstance(best.val_loss, (int, float)):
        raise ValueError("Invalid best val_loss in checkpoint.")
    if not np.isfinite(best.val_loss):
        raise ValueError("Best val_loss in checkpoint must be finite.")
    if type(best.step) is not int or best.step < 0 or best.step > completed_steps:
        raise ValueError("Invalid best step in checkpoint.")
    if not _is_sha256_hex(best.validation_sha256):
        raise ValueError("Invalid best validation_sha256 in checkpoint.")
    return BestValidation(
        val_loss=float(best.val_loss),
        step=best.step,
        validation_sha256=best.validation_sha256.lower(),
    )


def _validate_fork_metadata(
    fork: ForkMetadata,
    *,
    completed_steps: int,
    optimizer_learning_rate: float,
) -> ForkMetadata:
    if not isinstance(fork.source_path, str) or not fork.source_path:
        raise ValueError("Invalid fork source_path in checkpoint.")
    if not _is_sha256_hex(fork.source_sha256):
        raise ValueError("Invalid fork source_sha256 in checkpoint.")
    if (
        type(fork.source_completed_steps) is not int
        or fork.source_completed_steps < 0
        or fork.source_completed_steps > completed_steps
    ):
        raise ValueError("Invalid fork source_completed_steps in checkpoint.")
    for label, value in (
        ("source_learning_rate", fork.source_learning_rate),
        ("learning_rate", fork.learning_rate),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid fork {label} in checkpoint.")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid fork {label} in checkpoint.")
    if float(fork.learning_rate) != float(optimizer_learning_rate):
        raise ValueError("Fork learning_rate does not match optimizer learning_rate.")
    return ForkMetadata(
        source_path=fork.source_path,
        source_sha256=fork.source_sha256.lower(),
        source_completed_steps=fork.source_completed_steps,
        source_learning_rate=float(fork.source_learning_rate),
        learning_rate=float(fork.learning_rate),
    )


def copy_file_atomically(source: Path, destination: Path) -> None:
    """Copy source to destination atomically via a temporary file in destination's directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            stream.write(source.read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, destination)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    """Write a compressed NumPy archive atomically into path's directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            tmp_path = Path(stream.name)
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _expected_archive_keys(parameters: Mapping[str, Parameter], version: int) -> set[str]:
    keys = {"metadata", *parameters}
    if version == TRAINING_SCHEMA_VERSION:
        keys.update(f"opt.m.{name}" for name in parameters)
        keys.update(f"opt.v.{name}" for name in parameters)
    return keys


def _load_model_from_archive(
    archive: Any, metadata: Mapping[str, Any], version: int
) -> tuple[GPT, dict[str, Parameter]]:
    model = GPT(ModelConfig(**metadata["config"]))
    parameters = dict(model.named_parameters())
    expected_keys = _expected_archive_keys(parameters, version)
    if set(archive.files) != expected_keys:
        raise ValueError("Checkpoint parameters do not match the architecture.")
    for name, parameter in parameters.items():
        value = archive[name]
        if value.shape != parameter.value.shape or value.dtype != parameter.value.dtype:
            raise ValueError(f"Invalid checkpoint parameter: {name}")
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite checkpoint parameter: {name}")
        parameter.value[...] = value
    return model, parameters


def _restore_rng(rng_state: Any) -> np.random.Generator:
    if not isinstance(rng_state, dict):
        raise ValueError("Invalid checkpoint RNG state.")
    bit_generator = rng_state.get("bit_generator")
    if not isinstance(bit_generator, str):
        raise ValueError("Invalid checkpoint RNG bit generator.")
    rng = np.random.default_rng()
    if rng.bit_generator.state.get("bit_generator") != bit_generator:
        raise ValueError(f"Unsupported checkpoint RNG bit generator: {bit_generator}")
    try:
        rng.bit_generator.state = rng_state
    except (TypeError, ValueError, KeyError, OverflowError) as error:
        raise ValueError(f"Invalid checkpoint RNG state: {error}") from error
    return rng


def _read_metadata(archive: Any) -> dict[str, Any]:
    if "metadata" not in archive.files:
        raise ValueError("Checkpoint is missing metadata.")
    try:
        metadata = json.loads(archive["metadata"].item())
    except (ValueError, TypeError) as error:
        raise ValueError("Checkpoint metadata is not valid JSON.") from error
    if not isinstance(metadata, dict) or "version" not in metadata or "config" not in metadata:
        raise ValueError("Checkpoint metadata is missing required fields.")
    return metadata


def save_model(model: GPT, path: Path, *, tokenizer: Tokenizer | None = None) -> None:
    """Save a v1 model-weights-only checkpoint, embedding BPE tokenizer metadata when used."""
    resolved_tokenizer = _resolve_tokenizer_for_save(model, tokenizer)
    payload: dict[str, Any] = {"version": SCHEMA_VERSION, "config": asdict(model.config)}
    if isinstance(resolved_tokenizer, BPETokenizer):
        payload["tokenizer"] = resolved_tokenizer.to_dict()
    metadata = json.dumps(payload)
    arrays = {name: parameter.value for name, parameter in model.named_parameters()}
    _atomic_save_npz(path, metadata=np.array(metadata), **arrays)


def load_model_with_tokenizer(path: Path) -> tuple[GPT, Tokenizer]:
    """Load model weights and tokenizer from either a v1 or v2 checkpoint."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = _read_metadata(archive)
        version = metadata["version"]
        if version not in {SCHEMA_VERSION, TRAINING_SCHEMA_VERSION}:
            raise ValueError("Unsupported checkpoint schema.")
        model, _ = _load_model_from_archive(archive, metadata, version)
        tokenizer = _load_tokenizer_from_metadata(metadata, model.config)
        return model, tokenizer


def load_model(path: Path) -> GPT:
    """Load model weights from either a v1 model checkpoint or a v2 training checkpoint."""
    model, _ = load_model_with_tokenizer(path)
    return model


def save_training_checkpoint(
    model: GPT,
    optimizer: AdamW,
    path: Path,
    *,
    completed_steps: int,
    batch_size: int,
    data_sha256: str,
    rng: np.random.Generator,
    best: BestValidation | None = None,
    fork: ForkMetadata | None = None,
    tokenizer: Tokenizer | None = None,
) -> None:
    """Save a v2 self-contained training checkpoint atomically."""
    if type(completed_steps) is not int or completed_steps < 0:
        raise ValueError("completed_steps must be a non-negative integer.")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if optimizer.steps != completed_steps:
        raise ValueError("Optimizer step count must match completed_steps.")
    resolved_tokenizer = _resolve_tokenizer_for_save(model, tokenizer)
    training_metadata: dict[str, Any] = {
        "completed_steps": completed_steps,
        "batch_size": batch_size,
        "data_sha256": data_sha256,
        "optimizer": None,
        "rng_state": rng.bit_generator.state,
    }
    if best is not None:
        validated_best = _validate_best_validation(best, completed_steps=completed_steps)
        training_metadata["best"] = asdict(validated_best)
    if fork is not None:
        validated_fork = _validate_fork_metadata(
            fork,
            completed_steps=completed_steps,
            optimizer_learning_rate=optimizer.learning_rate,
        )
        training_metadata["fork"] = asdict(validated_fork)
    opt_metadata, first, second = optimizer.state_dict()
    training_metadata["optimizer"] = opt_metadata
    payload: dict[str, Any] = {
        "version": TRAINING_SCHEMA_VERSION,
        "config": asdict(model.config),
        "training": training_metadata,
    }
    if isinstance(resolved_tokenizer, BPETokenizer):
        payload["tokenizer"] = resolved_tokenizer.to_dict()
    metadata = json.dumps(payload)
    arrays: dict[str, Array] = {}
    for (name, parameter), m_buf, v_buf in zip(
        model.named_parameters(), first, second, strict=True
    ):
        arrays[name] = parameter.value
        arrays[f"opt.m.{name}"] = m_buf
        arrays[f"opt.v.{name}"] = v_buf
    _atomic_save_npz(path, metadata=np.array(metadata), **arrays)


def load_training_checkpoint(path: Path) -> TrainingCheckpoint:
    """Load and validate a v2 training checkpoint for exact resume."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = _read_metadata(archive)
        version = metadata["version"]
        if version == SCHEMA_VERSION:
            raise ValueError("Checkpoint does not contain training state and cannot be resumed.")
        if version != TRAINING_SCHEMA_VERSION:
            raise ValueError("Unsupported checkpoint schema.")
        model, parameters = _load_model_from_archive(archive, metadata, version)
        tokenizer = _load_tokenizer_from_metadata(metadata, model.config)
        training = metadata.get("training")
        if not isinstance(training, dict):
            raise ValueError("Checkpoint is missing training metadata.")
        completed_steps = training.get("completed_steps")
        if type(completed_steps) is not int or completed_steps < 0:
            raise ValueError("Invalid completed_steps in checkpoint.")
        batch_size = training.get("batch_size")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Invalid batch_size in checkpoint.")
        data_sha256 = training.get("data_sha256")
        if not _is_sha256_hex(data_sha256):
            raise ValueError("Invalid training data checksum in checkpoint.")
        best: BestValidation | None = None
        if "best" in training:
            raw_best = training["best"]
            if not isinstance(raw_best, dict):
                raise ValueError("Invalid best validation metadata in checkpoint.")
            if not {"val_loss", "step", "validation_sha256"}.issubset(raw_best):
                raise ValueError("Best validation metadata is missing required fields.")
            best = _validate_best_validation(
                BestValidation(
                    val_loss=raw_best["val_loss"],
                    step=raw_best["step"],
                    validation_sha256=raw_best["validation_sha256"],
                ),
                completed_steps=completed_steps,
            )
        opt_metadata = training.get("optimizer")
        if not isinstance(opt_metadata, dict):
            raise ValueError("Checkpoint is missing optimizer metadata.")
        if opt_metadata.get("steps") != completed_steps:
            raise ValueError("Checkpoint optimizer step count does not match completed_steps.")
        rng = _restore_rng(training.get("rng_state"))
        optimizer = AdamW(model.named_parameters())
        first = [archive[f"opt.m.{name}"] for name in parameters]
        second = [archive[f"opt.v.{name}"] for name in parameters]
        optimizer.load_state_dict(opt_metadata, first, second)
        fork: ForkMetadata | None = None
        if "fork" in training:
            raw_fork = training["fork"]
            if not isinstance(raw_fork, dict):
                raise ValueError("Invalid fork metadata in checkpoint.")
            required_fork = {
                "source_path",
                "source_sha256",
                "source_completed_steps",
                "source_learning_rate",
                "learning_rate",
            }
            if not required_fork.issubset(raw_fork):
                raise ValueError("Fork metadata is missing required fields.")
            fork = _validate_fork_metadata(
                ForkMetadata(
                    source_path=raw_fork["source_path"],
                    source_sha256=raw_fork["source_sha256"],
                    source_completed_steps=raw_fork["source_completed_steps"],
                    source_learning_rate=raw_fork["source_learning_rate"],
                    learning_rate=raw_fork["learning_rate"],
                ),
                completed_steps=completed_steps,
                optimizer_learning_rate=optimizer.learning_rate,
            )
        return TrainingCheckpoint(
            model=model,
            optimizer=optimizer,
            completed_steps=completed_steps,
            batch_size=batch_size,
            data_sha256=data_sha256,
            rng=rng,
            best=best,
            fork=fork,
            tokenizer=tokenizer,
        )
