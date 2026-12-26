"""Versioned, non-pickle model and training checkpoints."""

import json
import os
import platform
import tempfile
import uuid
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

LEGACY_SCHEMA_VERSION = 1
LEGACY_TRAINING_SCHEMA_VERSION = 2
SCHEMA_VERSION = 3
TRAINING_SCHEMA_VERSION = 4

READABLE_WEIGHTS_VERSIONS = frozenset({LEGACY_SCHEMA_VERSION, SCHEMA_VERSION})
READABLE_TRAINING_VERSIONS = frozenset({LEGACY_TRAINING_SCHEMA_VERSION, TRAINING_SCHEMA_VERSION})
READABLE_VERSIONS = READABLE_WEIGHTS_VERSIONS | READABLE_TRAINING_VERSIONS

_PROVENANCE_ORIGINS = frozenset({"fresh", "resume", "fork", "legacy_resume", "unknown"})
_PROVENANCE_KEYS = frozenset(
    {
        "run_id",
        "origin",
        "prior_run_id",
        "source_sha256",
        "initial_seed",
        "invocation_start_step",
        "invocation_target_steps",
        "eval_enabled",
        "eval_every",
        "validation_sha256",
        "python_version",
        "numpy_version",
    }
)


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
class Provenance:
    """Bounded provenance record for V4 training checkpoints (trusted archives only)."""

    run_id: str
    origin: str
    prior_run_id: str | None
    source_sha256: str | None
    initial_seed: int | None
    invocation_start_step: int | None
    invocation_target_steps: int | None
    eval_enabled: bool | None
    eval_every: int | None
    validation_sha256: str | None
    python_version: str
    numpy_version: str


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
    tokenizer: Tokenizer | None = field(default_factory=ByteTokenizer)
    schema_version: int = TRAINING_SCHEMA_VERSION
    provenance: Provenance | None = None


def new_run_id() -> str:
    """Generate a unique run identifier independent of training and sampling RNGs."""
    return uuid.uuid4().hex


def default_provenance() -> Provenance:
    """Build a bounded provenance record for direct API saves lacking CLI context."""
    return Provenance(
        run_id=new_run_id(),
        origin="unknown",
        prior_run_id=None,
        source_sha256=None,
        initial_seed=None,
        invocation_start_step=None,
        invocation_target_steps=None,
        eval_enabled=None,
        eval_every=None,
        validation_sha256=None,
        python_version=platform.python_version(),
        numpy_version=np.__version__,
    )


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdefABCDEF" for ch in value)
    )


def _is_exact_int(value: Any) -> bool:
    return type(value) is int


def _resolve_tokenizer_for_save(model: GPT, tokenizer: Tokenizer | None) -> Tokenizer | None:
    if tokenizer is None:
        if model.config.vocab_size > ByteTokenizer.vocab_size:
            raise ValueError("A tokenizer is required to save a model with vocab_size > 256.")
        return ByteTokenizer() if model.config.vocab_size == ByteTokenizer.vocab_size else None
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"model vocab_size ({model.config.vocab_size})."
        )
    return tokenizer


def _encode_tokenizer_descriptor(model: GPT, tokenizer: Tokenizer | None) -> dict[str, Any]:
    """Return the explicit V3/V4 tokenizer descriptor."""
    if tokenizer is None:
        return {"type": "none", "vocab_size": model.config.vocab_size}
    if isinstance(tokenizer, BPETokenizer):
        return tokenizer.to_dict()
    return {"type": "byte", "vocab_size": ByteTokenizer.vocab_size}


def _load_tokenizer_from_metadata(
    metadata: Mapping[str, Any],
    config: ModelConfig,
    version: int,
) -> Tokenizer | None:
    raw_tokenizer = metadata.get("tokenizer")
    is_modern = version in {SCHEMA_VERSION, TRAINING_SCHEMA_VERSION}
    if raw_tokenizer is None:
        if is_modern:
            raise ValueError("Checkpoint is missing required tokenizer descriptor.")
        if config.vocab_size > ByteTokenizer.vocab_size:
            raise ValueError("Checkpoint is missing required tokenizer metadata.")
        return ByteTokenizer() if config.vocab_size == ByteTokenizer.vocab_size else None
    if not isinstance(raw_tokenizer, dict):
        raise ValueError("Invalid tokenizer metadata in checkpoint.")
    tok_type = raw_tokenizer.get("type")
    if tok_type == "byte":
        vocab_size = raw_tokenizer.get("vocab_size")
        if not _is_exact_int(vocab_size) or vocab_size != ByteTokenizer.vocab_size:
            raise ValueError("Byte tokenizer vocab_size must be 256.")
        if config.vocab_size != ByteTokenizer.vocab_size:
            raise ValueError(
                f"Checkpoint tokenizer vocab_size (256) does not match "
                f"model vocab_size ({config.vocab_size})."
            )
        return ByteTokenizer()
    if tok_type == "bpe":
        tokenizer = BPETokenizer.from_dict(raw_tokenizer)
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError(
                f"Checkpoint tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
                f"model vocab_size ({config.vocab_size})."
            )
        return tokenizer
    if tok_type == "none":
        if not is_modern:
            raise ValueError("Tokenizer type 'none' is only supported in V3/V4 checkpoints.")
        vocab_size = raw_tokenizer.get("vocab_size")
        if not _is_exact_int(vocab_size) or not 1 <= vocab_size <= ByteTokenizer.vocab_size:
            raise ValueError("Tokenizer-free vocab_size must be an integer between 1 and 256.")
        if vocab_size != config.vocab_size:
            raise ValueError(
                f"Checkpoint tokenizer vocab_size ({vocab_size}) does not match "
                f"model vocab_size ({config.vocab_size})."
            )
        return None
    raise ValueError(f"Unsupported tokenizer type in checkpoint: {tok_type}")


def _validate_best_validation(best: BestValidation, *, completed_steps: int) -> BestValidation:
    if isinstance(best.val_loss, bool) or not isinstance(best.val_loss, (int, float)):
        raise ValueError("Invalid best val_loss in checkpoint.")
    if not np.isfinite(best.val_loss):
        raise ValueError("Best val_loss in checkpoint must be finite.")
    if not _is_exact_int(best.step) or best.step < 0 or best.step > completed_steps:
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
        not _is_exact_int(fork.source_completed_steps)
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


def _validate_provenance(provenance: Provenance, *, completed_steps: int) -> Provenance:
    if not isinstance(provenance.run_id, str) or not provenance.run_id:
        raise ValueError("Invalid provenance run_id in checkpoint.")
    if not isinstance(provenance.origin, str) or provenance.origin not in _PROVENANCE_ORIGINS:
        raise ValueError("Invalid provenance origin in checkpoint.")
    if provenance.prior_run_id is not None and (
        not isinstance(provenance.prior_run_id, str) or not provenance.prior_run_id
    ):
        raise ValueError("Invalid provenance prior_run_id in checkpoint.")
    if provenance.source_sha256 is not None and not _is_sha256_hex(provenance.source_sha256):
        raise ValueError("Invalid provenance source_sha256 in checkpoint.")
    if provenance.origin == "fresh":
        if provenance.source_sha256 is not None:
            raise ValueError("Fresh provenance must have null source_sha256.")
        if provenance.prior_run_id is not None:
            raise ValueError("Fresh provenance must have null prior_run_id.")
    elif provenance.origin in {"resume", "fork", "legacy_resume"}:
        if provenance.source_sha256 is None:
            raise ValueError(f"Provenance origin '{provenance.origin}' requires source_sha256.")
    if provenance.initial_seed is not None and not _is_exact_int(provenance.initial_seed):
        raise ValueError("Invalid provenance initial_seed in checkpoint.")
    if provenance.invocation_start_step is not None and (
        not _is_exact_int(provenance.invocation_start_step)
        or provenance.invocation_start_step < 1
        or provenance.invocation_start_step > completed_steps
    ):
        raise ValueError("Invalid provenance invocation_start_step in checkpoint.")
    if provenance.invocation_target_steps is not None and (
        not _is_exact_int(provenance.invocation_target_steps)
        or provenance.invocation_target_steps < completed_steps
    ):
        raise ValueError("Invalid provenance invocation_target_steps in checkpoint.")
    if (
        provenance.invocation_start_step is not None
        and provenance.invocation_target_steps is not None
        and provenance.invocation_target_steps < provenance.invocation_start_step
    ):
        raise ValueError("Provenance invocation_target_steps must be >= invocation_start_step.")
    if provenance.eval_enabled is not None and type(provenance.eval_enabled) is not bool:
        raise ValueError("Invalid provenance eval_enabled in checkpoint.")
    if provenance.eval_enabled is True:
        if not _is_exact_int(provenance.eval_every) or provenance.eval_every <= 0:
            raise ValueError("Provenance eval_every must be a positive integer when eval_enabled.")
        if not _is_sha256_hex(provenance.validation_sha256):
            raise ValueError("Provenance validation_sha256 is required when eval_enabled.")
    else:
        if provenance.eval_every is not None:
            raise ValueError("Provenance eval_every must be null when validation is disabled.")
        if provenance.validation_sha256 is not None:
            raise ValueError(
                "Provenance validation_sha256 must be null when validation is disabled."
            )
    for label, value in (
        ("python_version", provenance.python_version),
        ("numpy_version", provenance.numpy_version),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"Invalid provenance {label} in checkpoint.")
    return Provenance(
        run_id=provenance.run_id,
        origin=provenance.origin,
        prior_run_id=provenance.prior_run_id,
        source_sha256=provenance.source_sha256.lower()
        if provenance.source_sha256 is not None
        else None,
        initial_seed=provenance.initial_seed,
        invocation_start_step=provenance.invocation_start_step,
        invocation_target_steps=provenance.invocation_target_steps,
        eval_enabled=provenance.eval_enabled,
        eval_every=provenance.eval_every,
        validation_sha256=provenance.validation_sha256.lower()
        if provenance.validation_sha256 is not None
        else None,
        python_version=provenance.python_version,
        numpy_version=provenance.numpy_version,
    )


def _validate_provenance_with_fork(
    provenance: Provenance,
    *,
    fork: ForkMetadata | None,
) -> None:
    """Validate cross-field consistency between V4 provenance and optional fork metadata."""
    if provenance.origin == "fresh":
        if fork is not None:
            raise ValueError("Fresh provenance cannot include fork metadata.")
        return
    if provenance.origin == "fork":
        if fork is None:
            raise ValueError("Provenance origin 'fork' requires fork metadata.")
        if provenance.prior_run_id is not None and provenance.prior_run_id == provenance.run_id:
            raise ValueError("Fork provenance run_id must differ from prior_run_id.")
        if provenance.source_sha256 != fork.source_sha256:
            raise ValueError("Fork provenance source_sha256 must match fork.source_sha256.")
        if (
            provenance.invocation_start_step is not None
            and provenance.invocation_start_step != fork.source_completed_steps + 1
        ):
            raise ValueError(
                "Fork provenance invocation_start_step must equal fork.source_completed_steps + 1."
            )
        return
    if provenance.origin == "resume" and fork is not None:
        if provenance.prior_run_id is not None and provenance.prior_run_id == provenance.run_id:
            raise ValueError("Forked run provenance run_id must differ from prior_run_id.")


def _load_fork_from_metadata(
    training: Mapping[str, Any],
    *,
    completed_steps: int,
    optimizer_learning_rate: float | None = None,
) -> ForkMetadata | None:
    if "fork" not in training:
        return None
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
    if optimizer_learning_rate is None:
        raw_opt = training.get("optimizer")
        if isinstance(raw_opt, dict) and not isinstance(raw_opt.get("learning_rate"), bool):
            lr_val = raw_opt.get("learning_rate")
            if isinstance(lr_val, (int, float)) and np.isfinite(lr_val) and lr_val > 0:
                optimizer_learning_rate = float(lr_val)
    if optimizer_learning_rate is None:
        optimizer_learning_rate = raw_fork["learning_rate"]
    return _validate_fork_metadata(
        ForkMetadata(
            source_path=raw_fork["source_path"],
            source_sha256=raw_fork["source_sha256"],
            source_completed_steps=raw_fork["source_completed_steps"],
            source_learning_rate=raw_fork["source_learning_rate"],
            learning_rate=raw_fork["learning_rate"],
        ),
        completed_steps=completed_steps,
        optimizer_learning_rate=optimizer_learning_rate,
    )


def _load_provenance_from_metadata(
    metadata: Mapping[str, Any], *, completed_steps: int
) -> Provenance:
    raw = metadata.get("provenance")
    if not isinstance(raw, dict):
        raise ValueError("V4 checkpoint is missing required provenance record.")
    if set(raw) != _PROVENANCE_KEYS:
        raise ValueError("Checkpoint provenance keys do not match the V4 schema.")
    return _validate_provenance(
        Provenance(
            run_id=raw["run_id"],
            origin=raw["origin"],
            prior_run_id=raw["prior_run_id"],
            source_sha256=raw["source_sha256"],
            initial_seed=raw["initial_seed"],
            invocation_start_step=raw["invocation_start_step"],
            invocation_target_steps=raw["invocation_target_steps"],
            eval_enabled=raw["eval_enabled"],
            eval_every=raw["eval_every"],
            validation_sha256=raw["validation_sha256"],
            python_version=raw["python_version"],
            numpy_version=raw["numpy_version"],
        ),
        completed_steps=completed_steps,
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
    if version in READABLE_TRAINING_VERSIONS:
        keys.update(f"opt.m.{name}" for name in parameters)
        keys.update(f"opt.v.{name}" for name in parameters)
    return keys


def _load_model_from_archive(
    archive: Any, metadata: Mapping[str, Any], version: int
) -> tuple[GPT, dict[str, Parameter]]:
    raw_config = metadata["config"]
    if not isinstance(raw_config, dict):
        raise ValueError("Checkpoint config must be a JSON object.")
    model = GPT(ModelConfig(**raw_config))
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
    version = metadata["version"]
    if not _is_exact_int(version):
        raise ValueError("Checkpoint schema version must be an integer.")
    return metadata


def _check_archive_kind(metadata: Mapping[str, Any], version: int, *, expected_kind: str) -> None:
    if version in {SCHEMA_VERSION, TRAINING_SCHEMA_VERSION}:
        kind = metadata.get("kind")
        if kind != expected_kind:
            raise ValueError(
                f"Checkpoint kind '{kind}' does not match schema version {version} "
                f"(expected '{expected_kind}')."
            )


def save_model(model: GPT, path: Path, *, tokenizer: Tokenizer | None = None) -> None:
    """Save a V3 model-weights-only checkpoint with an explicit tokenizer descriptor."""
    resolved_tokenizer = _resolve_tokenizer_for_save(model, tokenizer)
    payload: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "kind": "weights",
        "config": asdict(model.config),
        "tokenizer": _encode_tokenizer_descriptor(model, resolved_tokenizer),
    }
    metadata = json.dumps(payload)
    arrays = {name: parameter.value for name, parameter in model.named_parameters()}
    _atomic_save_npz(path, metadata=np.array(metadata), **arrays)


def _load_model_with_optional_tokenizer(path: Path) -> tuple[GPT, Tokenizer | None]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = _read_metadata(archive)
        version = metadata["version"]
        if version not in READABLE_VERSIONS:
            raise ValueError(f"Unsupported checkpoint schema version: {version}.")
        expected_kind = "weights" if version in READABLE_WEIGHTS_VERSIONS else "training"
        _check_archive_kind(metadata, version, expected_kind=expected_kind)
        if version == TRAINING_SCHEMA_VERSION:
            training = metadata.get("training")
            if not isinstance(training, dict):
                raise ValueError("Checkpoint is missing training metadata.")
            completed_steps = training.get("completed_steps")
            if not _is_exact_int(completed_steps) or completed_steps < 0:
                raise ValueError("Invalid completed_steps in checkpoint.")
            provenance = _load_provenance_from_metadata(metadata, completed_steps=completed_steps)
            fork = _load_fork_from_metadata(training, completed_steps=completed_steps)
            _validate_provenance_with_fork(provenance, fork=fork)
        model, _ = _load_model_from_archive(archive, metadata, version)
        tokenizer = _load_tokenizer_from_metadata(metadata, model.config, version)
        return model, tokenizer


def load_model_with_tokenizer(path: Path) -> tuple[GPT, Tokenizer]:
    """Load model weights and tokenizer from a V1, V2, V3, or V4 checkpoint."""
    model, tokenizer = _load_model_with_optional_tokenizer(path)
    if tokenizer is None:
        raise ValueError("Checkpoint is tokenizer-free (type='none').")
    return model, tokenizer


def load_model(path: Path) -> GPT:
    """Load model weights from a V1, V2, V3, or V4 checkpoint."""
    model, _ = _load_model_with_optional_tokenizer(path)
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
    provenance: Provenance | None = None,
) -> None:
    """Save a V4 self-contained training checkpoint atomically with required provenance."""
    if not _is_exact_int(completed_steps) or completed_steps < 0:
        raise ValueError("completed_steps must be a non-negative integer.")
    if not _is_exact_int(batch_size) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if not _is_sha256_hex(data_sha256):
        raise ValueError("data_sha256 must be a valid 64-character hex SHA-256 digest.")
    if optimizer.steps != completed_steps:
        raise ValueError("Optimizer step count must match completed_steps.")
    resolved_tokenizer = _resolve_tokenizer_for_save(model, tokenizer)
    validated_provenance = _validate_provenance(
        default_provenance() if provenance is None else provenance,
        completed_steps=completed_steps,
    )
    training_metadata: dict[str, Any] = {
        "completed_steps": completed_steps,
        "batch_size": batch_size,
        "data_sha256": data_sha256.lower(),
        "optimizer": None,
        "rng_state": rng.bit_generator.state,
    }
    if best is not None:
        validated_best = _validate_best_validation(best, completed_steps=completed_steps)
        training_metadata["best"] = asdict(validated_best)
    validated_fork: ForkMetadata | None = None
    if fork is not None:
        validated_fork = _validate_fork_metadata(
            fork,
            completed_steps=completed_steps,
            optimizer_learning_rate=optimizer.learning_rate,
        )
        training_metadata["fork"] = asdict(validated_fork)
    _validate_provenance_with_fork(validated_provenance, fork=validated_fork)
    opt_metadata, first, second = optimizer.state_dict()
    training_metadata["optimizer"] = opt_metadata
    payload: dict[str, Any] = {
        "version": TRAINING_SCHEMA_VERSION,
        "kind": "training",
        "config": asdict(model.config),
        "tokenizer": _encode_tokenizer_descriptor(model, resolved_tokenizer),
        "provenance": asdict(validated_provenance),
        "training": training_metadata,
    }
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
    """Load and validate a V2 or V4 training checkpoint for exact resume or fork."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = _read_metadata(archive)
        version = metadata["version"]
        if version in READABLE_WEIGHTS_VERSIONS:
            raise ValueError("Checkpoint does not contain training state and cannot be resumed.")
        if version not in READABLE_TRAINING_VERSIONS:
            raise ValueError(f"Unsupported checkpoint schema version: {version}.")
        _check_archive_kind(metadata, version, expected_kind="training")
        model, parameters = _load_model_from_archive(archive, metadata, version)
        tokenizer = _load_tokenizer_from_metadata(metadata, model.config, version)
        training = metadata.get("training")
        if not isinstance(training, dict):
            raise ValueError("Checkpoint is missing training metadata.")
        completed_steps = training.get("completed_steps")
        if not _is_exact_int(completed_steps) or completed_steps < 0:
            raise ValueError("Invalid completed_steps in checkpoint.")
        batch_size = training.get("batch_size")
        if not _is_exact_int(batch_size) or batch_size <= 0:
            raise ValueError("Invalid batch_size in checkpoint.")
        data_sha256 = training.get("data_sha256")
        if not _is_sha256_hex(data_sha256):
            raise ValueError("Invalid training data checksum in checkpoint.")
        provenance: Provenance | None = None
        if version == TRAINING_SCHEMA_VERSION:
            provenance = _load_provenance_from_metadata(metadata, completed_steps=completed_steps)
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
        fork = _load_fork_from_metadata(
            training,
            completed_steps=completed_steps,
            optimizer_learning_rate=optimizer.learning_rate,
        )
        if provenance is not None:
            _validate_provenance_with_fork(provenance, fork=fork)
        return TrainingCheckpoint(
            model=model,
            optimizer=optimizer,
            completed_steps=completed_steps,
            batch_size=batch_size,
            data_sha256=data_sha256.lower(),
            rng=rng,
            best=best,
            fork=fork,
            tokenizer=tokenizer,
            schema_version=version,
            provenance=provenance,
        )
