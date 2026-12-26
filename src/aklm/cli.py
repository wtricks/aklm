"""Command-line entry points for training, tokenization, and generation."""

import argparse
import hashlib
import io
import math
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np

from aklm.chat import DocumentIndex, run_chat_loop
from aklm.checkpoint import (
    LEGACY_TRAINING_SCHEMA_VERSION,
    BestValidation,
    ForkMetadata,
    Provenance,
    TrainingCheckpoint,
    copy_file_atomically,
    load_model_with_tokenizer,
    load_training_checkpoint,
    new_run_id,
    save_training_checkpoint,
)
from aklm.config import ModelConfig
from aklm.generation import generate
from aklm.model.gpt import GPT
from aklm.tokenization.bpe import BPETokenizer, Tokenizer, tokenizer_sha256
from aklm.tokenization.byte import ByteTokenizer
from aklm.training.data import TokenDataset
from aklm.training.evaluation import evaluate_loss, evaluate_metrics
from aklm.training.optimizer import AdamW
from aklm.training.trainer import Trainer


def _read_text_and_sha256(path: Path) -> tuple[str, str]:
    """Read raw file bytes once, returning (decoded_text, sha256_hex)."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", newline=None) as stream:
        return stream.read(), digest


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_resume_override(flag: str, provided: Any, expected: Any) -> None:
    if provided is not None and provided != expected:
        raise ValueError(f"--{flag} ({provided}) does not match checkpoint value ({expected}).")


def _same_path_or_file(path_a: Path, path_b: Path) -> bool:
    if path_a.resolve() == path_b.resolve():
        return True
    try:
        return path_a.exists() and path_b.exists() and os.path.samefile(path_a, path_b)
    except OSError:
        return False


def _check_no_path_alias(label_a: str, path_a: Path, label_b: str, path_b: Path) -> None:
    if _same_path_or_file(path_a, path_b):
        raise ValueError(f"--{label_a} and --{label_b} cannot refer to the same file.")


def _optimizer_settings(optimizer: AdamW) -> tuple[float, float, float]:
    return (optimizer.learning_rate, optimizer.weight_decay, optimizer.max_grad_norm)


def _optional_tokenizer_sha256(tokenizer: Tokenizer | None) -> str | None:
    return None if tokenizer is None else tokenizer_sha256(tokenizer)


def _load_and_validate_source(
    source_path: Path,
    args: argparse.Namespace,
    data_sha256: str,
    *,
    allow_lr_override: bool,
) -> TrainingCheckpoint:
    """Load a checkpoint and validate shared invariants for --resume and --fork."""
    if args.seed is not None:
        mode = "forking" if allow_lr_override else "resuming"
        raise ValueError(
            f"--seed cannot be specified when {mode}; RNG state is loaded from the checkpoint."
        )
    checkpoint = load_training_checkpoint(source_path)
    if checkpoint.tokenizer is None:
        raise ValueError("Tokenizer-free checkpoints cannot be resumed or forked via the CLI.")
    if checkpoint.data_sha256 != data_sha256:
        raise ValueError("Training data file has changed since the checkpoint was saved.")
    explicit_tokenizer: Path | None = getattr(args, "tokenizer", None)
    if explicit_tokenizer is not None:
        loaded_tok = BPETokenizer.load(explicit_tokenizer)
        if _optional_tokenizer_sha256(loaded_tok) != _optional_tokenizer_sha256(
            checkpoint.tokenizer
        ):
            raise ValueError(
                f"--tokenizer ({explicit_tokenizer}) does not match checkpoint tokenizer."
            )
    config = checkpoint.model.config
    _check_resume_override("batch-size", args.batch_size, checkpoint.batch_size)
    _check_resume_override("context", args.context, config.context_length)
    _check_resume_override("dim", args.dim, config.embedding_dim)
    _check_resume_override("heads", args.heads, config.num_heads)
    _check_resume_override("layers", args.layers, config.num_layers)
    _check_resume_override("hidden", args.hidden, config.feedforward_dim)
    if not allow_lr_override:
        _check_resume_override("lr", args.lr, checkpoint.optimizer.learning_rate)
    elif args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0):
        raise ValueError("Learning rate must be finite and positive.")
    if args.steps <= checkpoint.completed_steps:
        raise ValueError(
            f"Target steps ({args.steps}) must exceed completed steps "
            f"({checkpoint.completed_steps})."
        )
    return checkpoint


def _validate_existing_best(
    checkpoint: TrainingCheckpoint,
    resume_path: Path,
    save_best_path: Path,
    validation_sha256: str,
) -> tuple[BestValidation | None, bool]:
    """Validate prior best checkpoint state. Returns (best, should_copy_resume_to_best)."""
    recorded = checkpoint.best
    if recorded is None:
        if save_best_path.exists():
            raise ValueError(f"--save-best destination already exists: {save_best_path}")
        return None, False
    if recorded.validation_sha256 != validation_sha256:
        raise ValueError("Validation data file has changed since the best checkpoint was recorded.")
    if recorded.step == checkpoint.completed_steps and not save_best_path.exists():
        return recorded, True
    if not save_best_path.exists():
        raise ValueError(f"Best checkpoint file does not exist: {save_best_path}")
    existing_best = load_training_checkpoint(save_best_path)
    if existing_best.best is None:
        raise ValueError(f"Best checkpoint ({save_best_path}) is missing best validation metadata.")
    if existing_best.completed_steps > checkpoint.completed_steps:
        mismatches: list[str] = []
        if existing_best.best.step != existing_best.completed_steps:
            mismatches.append("best step does not equal completed step")
        if existing_best.data_sha256 != checkpoint.data_sha256:
            mismatches.append("training checksum")
        if existing_best.best.validation_sha256 != recorded.validation_sha256:
            mismatches.append("validation checksum")
        if existing_best.model.config != checkpoint.model.config:
            mismatches.append("model configuration")
        if existing_best.batch_size != checkpoint.batch_size:
            mismatches.append("batch size")
        if existing_best.fork != checkpoint.fork:
            mismatches.append("fork metadata")
        if _optional_tokenizer_sha256(existing_best.tokenizer) != _optional_tokenizer_sha256(
            checkpoint.tokenizer
        ):
            mismatches.append("tokenizer checksum")
        if _optimizer_settings(existing_best.optimizer) != _optimizer_settings(
            checkpoint.optimizer
        ):
            mismatches.append("optimizer settings")
        if not (existing_best.best.val_loss < recorded.val_loss):
            mismatches.append("best val_loss is not strictly lower than previous best")
        if mismatches:
            raise ValueError(
                f"Best checkpoint ({save_best_path}) does not match resume checkpoint: "
                + ", ".join(mismatches)
                + "."
            )
        raise ValueError(
            f"Best checkpoint ({save_best_path}, step {existing_best.completed_steps}) is newer "
            f"than resume checkpoint ({resume_path}, step {checkpoint.completed_steps}). "
            f"Resume from {save_best_path} with a different --save-best destination."
        )
    mismatches = []
    if existing_best.completed_steps != recorded.step:
        mismatches.append("completed step")
    if existing_best.best.step != recorded.step:
        mismatches.append("best step")
    if existing_best.best.val_loss != recorded.val_loss:
        mismatches.append("best val_loss")
    if existing_best.best.validation_sha256 != recorded.validation_sha256:
        mismatches.append("validation checksum")
    if existing_best.data_sha256 != checkpoint.data_sha256:
        mismatches.append("training checksum")
    if existing_best.model.config != checkpoint.model.config:
        mismatches.append("model configuration")
    if existing_best.batch_size != checkpoint.batch_size:
        mismatches.append("batch size")
    if existing_best.fork != checkpoint.fork:
        mismatches.append("fork metadata")
    if _optional_tokenizer_sha256(existing_best.tokenizer) != _optional_tokenizer_sha256(
        checkpoint.tokenizer
    ):
        mismatches.append("tokenizer checksum")
    if _optimizer_settings(existing_best.optimizer) != _optimizer_settings(checkpoint.optimizer):
        mismatches.append("optimizer settings")
    if mismatches:
        raise ValueError(
            f"Best checkpoint ({save_best_path}) does not match resume checkpoint: "
            + ", ".join(mismatches)
            + "."
        )
    return recorded, False


def train_tokenizer(args: argparse.Namespace) -> None:
    if args.vocab_size < 256:
        raise ValueError("vocab-size must be at least 256.")
    _check_no_path_alias("output", args.output, "data", args.data)
    text, _ = _read_text_and_sha256(args.data)
    tokenizer = BPETokenizer.train(text, args.vocab_size)
    tokenizer.save(args.output)
    print(
        f"Saved tokenizer: {args.output} "
        f"(vocab_size={tokenizer.vocab_size}, merges={len(tokenizer.merges)})"
    )


def train(args: argparse.Namespace) -> None:
    if args.steps <= 0 or args.log_every <= 0:
        raise ValueError("steps and log-every must be positive.")
    if args.eval_every is not None and args.eval_every <= 0:
        raise ValueError("eval-every must be positive.")
    if args.eval_every is not None and args.validation_data is None:
        raise ValueError("eval-every requires validation-data.")
    save_best_path: Path | None = getattr(args, "save_best", None)
    if save_best_path is not None and args.validation_data is None:
        raise ValueError("--save-best requires --validation-data.")
    checkpoint_every = getattr(args, "checkpoint_every", None)
    if checkpoint_every is not None and checkpoint_every <= 0:
        raise ValueError("checkpoint-every must be positive.")

    resume_path: Path | None = getattr(args, "resume", None)
    fork_path: Path | None = getattr(args, "fork", None)
    tokenizer_path: Path | None = getattr(args, "tokenizer", None)
    if resume_path is not None and fork_path is not None:
        raise ValueError("--fork and --resume cannot be used together.")

    _check_no_path_alias("output", args.output, "data", args.data)
    if args.validation_data is not None:
        _check_no_path_alias("output", args.output, "validation-data", args.validation_data)
    if tokenizer_path is not None:
        _check_no_path_alias("output", args.output, "tokenizer", tokenizer_path)
    if fork_path is not None:
        _check_no_path_alias("fork", fork_path, "output", args.output)
        _check_no_path_alias("fork", fork_path, "data", args.data)
        if args.validation_data is not None:
            _check_no_path_alias("fork", fork_path, "validation-data", args.validation_data)
    if save_best_path is not None:
        _check_no_path_alias("save-best", save_best_path, "output", args.output)
        _check_no_path_alias("save-best", save_best_path, "data", args.data)
        if args.validation_data is not None:
            _check_no_path_alias(
                "save-best", save_best_path, "validation-data", args.validation_data
            )
        if tokenizer_path is not None:
            _check_no_path_alias("save-best", save_best_path, "tokenizer", tokenizer_path)
        if resume_path is not None:
            _check_no_path_alias("save-best", save_best_path, "resume", resume_path)
        if fork_path is not None:
            _check_no_path_alias("save-best", save_best_path, "fork", fork_path)

    data, data_sha256 = _read_text_and_sha256(args.data)
    validation_text: str | None = None
    validation_sha256: str | None = None
    if args.validation_data is not None:
        validation_text, validation_sha256 = _read_text_and_sha256(args.validation_data)
        if validation_sha256 == data_sha256 or validation_text == data:
            raise ValueError("Validation data must differ from training data.")

    best_state: BestValidation | None = None
    fork_state: ForkMetadata | None = None
    copy_resume_to_best = False
    tokenizer: Tokenizer | None
    source_sha256: str | None = None
    source_schema_version: int | None = None
    prov_run_id: str
    prov_origin: str
    prov_prior_run_id: str | None
    prov_initial_seed: int | None

    if resume_path is not None:
        source_sha256 = _file_sha256(resume_path)
        checkpoint = _load_and_validate_source(
            resume_path, args, data_sha256, allow_lr_override=False
        )
        source_schema_version = checkpoint.schema_version
        if checkpoint.schema_version == LEGACY_TRAINING_SCHEMA_VERSION and _same_path_or_file(
            args.output, resume_path
        ):
            raise ValueError(
                "Resuming a legacy V2 checkpoint into V4 requires a distinct --output path "
                "to preserve the original archive."
            )
        if save_best_path is not None and validation_sha256 is not None:
            best_state, copy_resume_to_best = _validate_existing_best(
                checkpoint, resume_path, save_best_path, validation_sha256
            )
        model = checkpoint.model
        optimizer = checkpoint.optimizer
        tokenizer = checkpoint.tokenizer
        batch_size = checkpoint.batch_size
        context_length = model.config.context_length
        rng = checkpoint.rng
        fork_state = checkpoint.fork
        start_step = checkpoint.completed_steps + 1
        if checkpoint.schema_version == LEGACY_TRAINING_SCHEMA_VERSION:
            prov_run_id = new_run_id()
            prov_origin = "legacy_resume"
            prov_prior_run_id = None
            prov_initial_seed = None
        else:
            assert checkpoint.provenance is not None
            prov_run_id = checkpoint.provenance.run_id
            prov_origin = "resume"
            prov_prior_run_id = checkpoint.provenance.prior_run_id
            prov_initial_seed = checkpoint.provenance.initial_seed
    elif fork_path is not None:
        if args.output.exists():
            raise ValueError(
                f"--output destination already exists when using --fork: {args.output}"
            )
        if save_best_path is not None and save_best_path.exists():
            raise ValueError(f"--save-best destination already exists: {save_best_path}")
        source_sha256 = _file_sha256(fork_path)
        checkpoint = _load_and_validate_source(fork_path, args, data_sha256, allow_lr_override=True)
        source_schema_version = checkpoint.schema_version
        source_lr = checkpoint.optimizer.learning_rate
        new_lr = source_lr if args.lr is None else float(args.lr)
        model = checkpoint.model
        optimizer = checkpoint.optimizer
        optimizer.learning_rate = new_lr
        tokenizer = checkpoint.tokenizer
        batch_size = checkpoint.batch_size
        context_length = model.config.context_length
        rng = checkpoint.rng
        fork_state = ForkMetadata(
            source_path=str(fork_path),
            source_sha256=source_sha256,
            source_completed_steps=checkpoint.completed_steps,
            source_learning_rate=source_lr,
            learning_rate=new_lr,
        )
        start_step = checkpoint.completed_steps + 1
        prov_run_id = new_run_id()
        prov_origin = "fork"
        prov_prior_run_id = (
            checkpoint.provenance.run_id if checkpoint.provenance is not None else None
        )
        prov_initial_seed = (
            checkpoint.provenance.initial_seed if checkpoint.provenance is not None else None
        )
    else:
        if save_best_path is not None and save_best_path.exists():
            raise ValueError(f"--save-best destination already exists: {save_best_path}")
        tokenizer = ByteTokenizer() if tokenizer_path is None else BPETokenizer.load(tokenizer_path)
        batch_size = 4 if args.batch_size is None else args.batch_size
        if batch_size <= 0:
            raise ValueError("steps, batch-size and log-every must be positive.")
        context_length = 32 if args.context is None else args.context
        dim = 32 if args.dim is None else args.dim
        heads = 4 if args.heads is None else args.heads
        layers = 2 if args.layers is None else args.layers
        hidden = 64 if args.hidden is None else args.hidden
        lr = 0.003 if args.lr is None else args.lr
        seed = 0 if args.seed is None else args.seed
        config = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=context_length,
            embedding_dim=dim,
            num_heads=heads,
            num_layers=layers,
            feedforward_dim=hidden,
        )
        model = GPT(config, seed=seed)
        optimizer = AdamW(model.named_parameters(), learning_rate=lr)
        rng = np.random.default_rng(seed)
        start_step = 1
        prov_run_id = new_run_id()
        prov_origin = "fresh"
        prov_prior_run_id = None
        prov_initial_seed = seed

    dataset = TokenDataset(tokenizer.encode_array(data), context_length)
    if dataset.tokens.size <= context_length:
        raise ValueError("Training dataset must contain more tokens than the context length.")

    validation_dataset: TokenDataset | None = None
    eval_every: int | None = None
    if validation_text is not None:
        validation_dataset = TokenDataset(tokenizer.encode_array(validation_text), context_length)
        eval_every = args.log_every if args.eval_every is None else args.eval_every

    py_version = platform.python_version()
    np_version = np.__version__
    invocation_provenance = Provenance(
        run_id=prov_run_id,
        origin=prov_origin,
        prior_run_id=prov_prior_run_id,
        source_sha256=source_sha256,
        initial_seed=prov_initial_seed,
        invocation_start_step=start_step,
        invocation_target_steps=args.steps,
        eval_enabled=validation_dataset is not None,
        eval_every=eval_every,
        validation_sha256=validation_sha256,
        python_version=py_version,
        numpy_version=np_version,
    )

    if copy_resume_to_best and resume_path is not None and save_best_path is not None:
        if source_schema_version == LEGACY_TRAINING_SCHEMA_VERSION:
            recovery_provenance = Provenance(
                run_id=prov_run_id,
                origin="legacy_resume",
                prior_run_id=None,
                source_sha256=source_sha256,
                initial_seed=None,
                invocation_start_step=None,
                invocation_target_steps=None,
                eval_enabled=None,
                eval_every=None,
                validation_sha256=None,
                python_version=py_version,
                numpy_version=np_version,
            )
            save_training_checkpoint(
                model,
                optimizer,
                save_best_path,
                completed_steps=start_step - 1,
                batch_size=batch_size,
                data_sha256=data_sha256,
                rng=rng,
                best=best_state,
                fork=fork_state,
                tokenizer=tokenizer,
                provenance=recovery_provenance,
            )
        else:
            copy_file_atomically(resume_path, save_best_path)

    byte_lengths = tokenizer.token_byte_lengths() if isinstance(tokenizer, BPETokenizer) else None
    trainer = Trainer(model, optimizer)
    print(f"Trainable parameters: {model.parameter_count():,}")
    for step in range(start_step, args.steps + 1):
        inputs, targets = dataset.batch(batch_size, rng)
        result = trainer.step(inputs, targets)
        should_log = step == start_step or step % args.log_every == 0 or step == args.steps
        should_eval = (
            validation_dataset is not None
            and eval_every is not None
            and (step == start_step or step % eval_every == 0 or step == args.steps)
        )
        val_loss: float | None = None
        val_bpb: float | None = None
        if should_eval and validation_dataset is not None:
            if byte_lengths is None:
                val_loss = evaluate_loss(model, validation_dataset, batch_size)
                val_bpb = val_loss / math.log(2.0)
            else:
                metrics = evaluate_metrics(
                    model, validation_dataset, batch_size, token_byte_lengths=byte_lengths
                )
                val_loss = metrics.loss
                val_bpb = metrics.bpb
        if should_log and val_loss is not None and val_bpb is not None:
            print(
                f"step={step:5d} loss={result.loss:.4f} "
                f"val_loss={val_loss:.4f} val_bpb={val_bpb:.4f} "
                f"grad_norm={result.gradient_norm:.4f}"
            )
        elif should_log:
            print(f"step={step:5d} loss={result.loss:.4f} grad_norm={result.gradient_norm:.4f}")
        elif val_loss is not None and val_bpb is not None:
            print(f"step={step:5d} val_loss={val_loss:.4f} val_bpb={val_bpb:.4f}")
        if (
            save_best_path is not None
            and val_loss is not None
            and validation_sha256 is not None
            and (best_state is None or val_loss < best_state.val_loss)
        ):
            best_state = BestValidation(
                val_loss=float(val_loss),
                step=step,
                validation_sha256=validation_sha256,
            )
            save_training_checkpoint(
                model,
                optimizer,
                save_best_path,
                completed_steps=step,
                batch_size=batch_size,
                data_sha256=data_sha256,
                rng=rng,
                best=best_state,
                fork=fork_state,
                tokenizer=tokenizer,
                provenance=invocation_provenance,
            )
            print(f"Saved best model: {save_best_path} (step={step}, val_loss={val_loss:.4f})")
        if step == args.steps or (checkpoint_every is not None and step % checkpoint_every == 0):
            save_training_checkpoint(
                model,
                optimizer,
                args.output,
                completed_steps=step,
                batch_size=batch_size,
                data_sha256=data_sha256,
                rng=rng,
                best=best_state if save_best_path is not None else None,
                fork=fork_state,
                tokenizer=tokenizer,
                provenance=invocation_provenance,
            )
    print(f"Saved model: {args.output}")


def infer(args: argparse.Namespace) -> None:
    model, tokenizer = load_model_with_tokenizer(args.model)
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Checkpoint vocabulary size does not match tokenizer vocabulary.")
    tokens = generate(
        model,
        tokenizer.encode(args.prompt),
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        context_length=getattr(args, "context", None),
    )
    print(tokenizer.decode(tokens))


def chat(args: argparse.Namespace) -> None:
    if args.top_k <= 0:
        raise ValueError("top-k must be positive.")
    index = DocumentIndex.from_path(args.data)
    run_chat_loop(index, top_k=args.top_k)


def main() -> None:
    parser = argparse.ArgumentParser(prog="aklm")
    commands = parser.add_subparsers(dest="command", required=True)
    tok_cmd = commands.add_parser("train-tokenizer", help="Train a BPE tokenizer on UTF-8 text")
    tok_cmd.add_argument("--data", type=Path, required=True)
    tok_cmd.add_argument("--vocab-size", type=int, default=512)
    tok_cmd.add_argument("--output", type=Path, required=True)
    tok_cmd.set_defaults(handler=train_tokenizer)

    training = commands.add_parser("train", help="Train a fresh model on UTF-8 text")
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--output", type=Path, default=Path("artifacts/model.npz"))
    training.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help=(
            "Optional BPE tokenizer JSON file (defaults to byte tokenizer on fresh runs; "
            "verified against embedded checkpoint tokenizer on resume/fork)."
        ),
    )
    training.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Resume from a V2 or V4 training checkpoint with a usable tokenizer (writes V4; "
            "legacy V2 requires a distinct --output path, rejecting aliases and hard links). "
            "--steps is the target total step count, and training data must match the checksum."
        ),
    )
    training.add_argument(
        "--fork",
        type=Path,
        default=None,
        help=(
            "Fork a new V4 run from a V2 or V4 training checkpoint (mutually exclusive with "
            "--resume; only --lr may change, and --output/--save-best must be new paths)."
        ),
    )
    training.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Save a resumable checkpoint every N total steps (always saves on the final step).",
    )
    training.add_argument(
        "--save-best",
        type=Path,
        default=None,
        help=(
            "Save a resumable V4 checkpoint whenever validation loss strictly improves "
            "(requires --validation-data; keeps earlier checkpoint on ties)."
        ),
    )
    training.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Target total number of optimization steps (default: 100).",
    )
    training.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size (default: 4; loaded from checkpoint on resume/fork).",
    )
    training.add_argument(
        "--context",
        type=int,
        default=None,
        help="Context length (default: 32; loaded from checkpoint on resume/fork).",
    )
    training.add_argument(
        "--dim",
        type=int,
        default=None,
        help="Embedding dimension (default: 32; loaded from checkpoint on resume/fork).",
    )
    training.add_argument(
        "--heads",
        type=int,
        default=None,
        help="Number of attention heads (default: 4; loaded from checkpoint on resume/fork).",
    )
    training.add_argument(
        "--layers",
        type=int,
        default=None,
        help="Number of Transformer layers (default: 2; loaded from checkpoint on resume/fork).",
    )
    training.add_argument(
        "--hidden",
        type=int,
        default=None,
        help="Feed-forward hidden dimension (default: 64; loaded from checkpoint on resume/fork).",
    )
    training.add_argument(
        "--lr",
        type=float,
        default=None,
        help=(
            "AdamW learning rate (default: 0.003; loaded from checkpoint on resume; "
            "may be overridden on --fork)."
        ),
    )
    training.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for fresh runs (default: 0; disallowed when resuming or forking).",
    )
    training.add_argument("--log-every", type=int, default=25)
    training.add_argument(
        "--validation-data",
        type=Path,
        default=None,
        help="Optional UTF-8 text file for deterministic validation loss evaluation.",
    )
    training.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help=(
            "Steps between validation evaluations (defaults to --log-every when "
            "--validation-data is set; always evaluates on the first and last steps)."
        ),
    )
    training.set_defaults(handler=train)
    generation = commands.add_parser("generate", help="Generate from a saved model")
    generation.add_argument("--model", type=Path, required=True)
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--tokens", type=int, default=50)
    generation.add_argument("--temperature", type=float, default=0.8)
    generation.add_argument("--top-k", type=int, default=None)
    generation.add_argument(
        "--context",
        type=int,
        default=None,
        help=(
            "Number of trailing tokens used for each prediction "
            "(1 through model context length; default: full checkpoint context)."
        ),
    )
    generation.add_argument("--seed", type=int, default=0)
    generation.set_defaults(handler=infer)

    chat_cmd = commands.add_parser(
        "chat",
        help="Search a UTF-8 file interactively using keyword matching (no neural model)",
    )
    chat_cmd.add_argument("--data", type=Path, required=True)
    chat_cmd.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Maximum number of potentially relevant passages to return (default: 2).",
    )
    chat_cmd.set_defaults(handler=chat)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (ValueError, OSError, FloatingPointError) as error:
        parser.exit(2, f"error: {error}\n")
