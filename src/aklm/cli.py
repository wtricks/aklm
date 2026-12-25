"""Command-line entry points for training and generation."""

import argparse
import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np

from aklm.checkpoint import load_model, load_training_checkpoint, save_training_checkpoint
from aklm.config import ModelConfig
from aklm.generation import generate
from aklm.model.gpt import GPT
from aklm.tokenization.byte import ByteTokenizer
from aklm.training.data import TokenDataset
from aklm.training.evaluation import evaluate_loss
from aklm.training.optimizer import AdamW
from aklm.training.trainer import Trainer


def _read_training_file(path: Path) -> tuple[str, str]:
    """Read raw training bytes once, returning (decoded_text, sha256_hex)."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", newline=None) as stream:
        return stream.read(), digest


def _check_resume_override(flag: str, provided: Any, expected: Any) -> None:
    if provided is not None and provided != expected:
        raise ValueError(f"--{flag} ({provided}) does not match checkpoint value ({expected}).")


def train(args: argparse.Namespace) -> None:
    if args.steps <= 0 or args.log_every <= 0:
        raise ValueError("steps and log-every must be positive.")
    if args.eval_every is not None and args.eval_every <= 0:
        raise ValueError("eval-every must be positive.")
    if args.eval_every is not None and args.validation_data is None:
        raise ValueError("eval-every requires validation-data.")
    checkpoint_every = getattr(args, "checkpoint_every", None)
    if checkpoint_every is not None and checkpoint_every <= 0:
        raise ValueError("checkpoint-every must be positive.")

    tokenizer = ByteTokenizer()
    data, data_sha256 = _read_training_file(args.data)
    resume_path: Path | None = getattr(args, "resume", None)

    if resume_path is not None:
        if args.seed is not None:
            raise ValueError(
                "--seed cannot be specified when resuming; RNG state is loaded from the checkpoint."
            )
        checkpoint = load_training_checkpoint(resume_path)
        if checkpoint.data_sha256 != data_sha256:
            raise ValueError("Training data file has changed since the checkpoint was saved.")
        config = checkpoint.model.config
        _check_resume_override("batch-size", args.batch_size, checkpoint.batch_size)
        _check_resume_override("context", args.context, config.context_length)
        _check_resume_override("dim", args.dim, config.embedding_dim)
        _check_resume_override("heads", args.heads, config.num_heads)
        _check_resume_override("layers", args.layers, config.num_layers)
        _check_resume_override("hidden", args.hidden, config.feedforward_dim)
        _check_resume_override("lr", args.lr, checkpoint.optimizer.learning_rate)
        if args.steps <= checkpoint.completed_steps:
            raise ValueError(
                f"Target steps ({args.steps}) must exceed completed steps "
                f"({checkpoint.completed_steps})."
            )
        model = checkpoint.model
        optimizer = checkpoint.optimizer
        batch_size = checkpoint.batch_size
        context_length = config.context_length
        rng = checkpoint.rng
        start_step = checkpoint.completed_steps + 1
    else:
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

    dataset = TokenDataset(np.array(tokenizer.encode(data), dtype=np.int64), context_length)
    if dataset.tokens.size <= context_length:
        raise ValueError("Training dataset must contain more tokens than the context length.")

    validation_dataset: TokenDataset | None = None
    eval_every: int | None = None
    if args.validation_data is not None:
        validation_text = args.validation_data.read_text(encoding="utf-8")
        validation_dataset = TokenDataset(
            np.array(tokenizer.encode(validation_text), dtype=np.int64), context_length
        )
        eval_every = args.log_every if args.eval_every is None else args.eval_every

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
        if should_log and should_eval:
            val_loss = evaluate_loss(model, validation_dataset, batch_size)
            print(
                f"step={step:5d} loss={result.loss:.4f} "
                f"val_loss={val_loss:.4f} grad_norm={result.gradient_norm:.4f}"
            )
        elif should_log:
            print(f"step={step:5d} loss={result.loss:.4f} grad_norm={result.gradient_norm:.4f}")
        elif should_eval:
            val_loss = evaluate_loss(model, validation_dataset, batch_size)
            print(f"step={step:5d} val_loss={val_loss:.4f}")
        if step == args.steps or (checkpoint_every is not None and step % checkpoint_every == 0):
            save_training_checkpoint(
                model,
                optimizer,
                args.output,
                completed_steps=step,
                batch_size=batch_size,
                data_sha256=data_sha256,
                rng=rng,
            )
    print(f"Saved model: {args.output}")


def infer(args: argparse.Namespace) -> None:
    model = load_model(args.model)
    tokenizer = ByteTokenizer()
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("This CLI requires the byte tokenizer vocabulary.")
    tokens = generate(
        model,
        tokenizer.encode(args.prompt),
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(tokenizer.decode(tokens))


def main() -> None:
    parser = argparse.ArgumentParser(prog="aklm")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train a fresh model on UTF-8 text")
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--output", type=Path, default=Path("artifacts/model.npz"))
    training.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Resume from a v2 training checkpoint. --steps is the target total step count, "
            "and training data must match the checkpoint checksum."
        ),
    )
    training.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Save a resumable checkpoint every N total steps (always saves on the final step).",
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
        help="Training batch size (default: 4; loaded from checkpoint on resume).",
    )
    training.add_argument(
        "--context",
        type=int,
        default=None,
        help="Context length (default: 32; loaded from checkpoint on resume).",
    )
    training.add_argument(
        "--dim",
        type=int,
        default=None,
        help="Embedding dimension (default: 32; loaded from checkpoint on resume).",
    )
    training.add_argument(
        "--heads",
        type=int,
        default=None,
        help="Number of attention heads (default: 4; loaded from checkpoint on resume).",
    )
    training.add_argument(
        "--layers",
        type=int,
        default=None,
        help="Number of Transformer layers (default: 2; loaded from checkpoint on resume).",
    )
    training.add_argument(
        "--hidden",
        type=int,
        default=None,
        help="Feed-forward hidden dimension (default: 64; loaded from checkpoint on resume).",
    )
    training.add_argument(
        "--lr",
        type=float,
        default=None,
        help="AdamW learning rate (default: 0.003; loaded from checkpoint on resume).",
    )
    training.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for fresh runs (default: 0; disallowed when resuming).",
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
    generation.add_argument("--seed", type=int, default=0)
    generation.set_defaults(handler=infer)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (ValueError, OSError, FloatingPointError) as error:
        parser.exit(2, f"error: {error}\n")
