"""Command-line entry points for training and generation."""

import argparse
from pathlib import Path

import numpy as np

from aklm.checkpoint import load_model, save_model
from aklm.config import ModelConfig
from aklm.generation import generate
from aklm.model.gpt import GPT
from aklm.tokenization.byte import ByteTokenizer
from aklm.training.data import TokenDataset
from aklm.training.optimizer import AdamW
from aklm.training.trainer import Trainer


def train(args: argparse.Namespace) -> None:
    if args.steps <= 0 or args.batch_size <= 0 or args.log_every <= 0:
        raise ValueError("steps, batch-size and log-every must be positive.")
    tokenizer = ByteTokenizer()
    config = ModelConfig(
        context_length=args.context,
        embedding_dim=args.dim,
        num_heads=args.heads,
        num_layers=args.layers,
        feedforward_dim=args.hidden,
    )
    model = GPT(config, seed=args.seed)
    data = args.data.read_text(encoding="utf-8")
    dataset = TokenDataset(np.array(tokenizer.encode(data), dtype=np.int64), args.context)
    optimizer = AdamW(model.named_parameters(), learning_rate=args.lr)
    trainer = Trainer(model, optimizer)
    rng = np.random.default_rng(args.seed)
    print(f"Trainable parameters: {model.parameter_count():,}")
    for step in range(1, args.steps + 1):
        inputs, targets = dataset.batch(args.batch_size, rng)
        result = trainer.step(inputs, targets)
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"step={step:5d} loss={result.loss:.4f} grad_norm={result.gradient_norm:.4f}")
    save_model(model, args.output)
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
    training.add_argument("--steps", type=int, default=100)
    training.add_argument("--batch-size", type=int, default=4)
    training.add_argument("--context", type=int, default=32)
    training.add_argument("--dim", type=int, default=32)
    training.add_argument("--heads", type=int, default=4)
    training.add_argument("--layers", type=int, default=2)
    training.add_argument("--hidden", type=int, default=64)
    training.add_argument("--lr", type=float, default=0.003)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--log-every", type=int, default=25)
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
