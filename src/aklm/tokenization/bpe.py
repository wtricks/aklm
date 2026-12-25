"""Deterministic byte-pair encoding (BPE) tokenizer over UTF-8 bytes."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from aklm.nn.core import Tokens
from aklm.tokenization.byte import ByteTokenizer

BASE_VOCAB_SIZE = 256


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdefABCDEF" for ch in value)
    )


def _merge_pair_non_overlapping(tokens: list[int], left: int, right: int, new_id: int) -> list[int]:
    """Replace occurrences of (left, right) left-to-right without overlapping replacements."""
    merged: list[int] = []
    i = 0
    length = len(tokens)
    while i < length:
        if i + 1 < length and tokens[i] == left and tokens[i + 1] == right:
            merged.append(new_id)
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


class BPETokenizer:
    """Byte-level BPE tokenizer preserving exact UTF-8 round trips for any valid string."""

    def __init__(self, merges: Sequence[tuple[int, int]]):
        validated: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        vocab: list[bytes] = [bytes([i]) for i in range(BASE_VOCAB_SIZE)]
        for index, raw_pair in enumerate(merges):
            if not isinstance(raw_pair, (tuple, list)) or len(raw_pair) != 2:
                raise ValueError(f"Merge at index {index} must be a pair of token IDs.")
            left, right = raw_pair
            if type(left) is not int or type(right) is not int:
                raise ValueError(f"Merge at index {index} must contain integer token IDs.")
            limit = BASE_VOCAB_SIZE + index
            if left < 0 or left >= limit or right < 0 or right >= limit:
                raise ValueError(
                    f"Merge at index {index} has token ID outside "
                    f"[0, {limit - 1}]: ({left}, {right})."
                )
            pair = (left, right)
            if pair in seen:
                raise ValueError(f"Duplicate merge pair at index {index}: {pair}.")
            seen.add(pair)
            validated.append(pair)
            vocab.append(vocab[left] + vocab[right])

        self.merges: tuple[tuple[int, int], ...] = tuple(validated)
        self._ranks: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._vocab: tuple[bytes, ...] = tuple(vocab)
        self.vocab_size: int = len(self._vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int) -> BPETokenizer:
        """Train BPE merges deterministically from UTF-8 text.

        Counts adjacent token pairs, selects the most frequent pair breaking ties by
        smallest ``(left_id, right_id)``, and applies each merge left to right without
        overlapping replacements. If the corpus runs out of pairs before reaching
        ``vocab_size``, training stops early with ``256 + len(merges)`` tokens.
        """
        if type(vocab_size) is not int or vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be an integer >= {BASE_VOCAB_SIZE}.")
        tokens = list(text.encode("utf-8"))
        merges: list[tuple[int, int]] = []
        target_merges = vocab_size - BASE_VOCAB_SIZE
        for index in range(target_merges):
            if len(tokens) < 2:
                break
            counts = Counter(zip(tokens, tokens[1:], strict=False))
            if not counts:
                break
            left, right = min(counts, key=lambda pair: (-counts[pair], pair[0], pair[1]))
            merges.append((left, right))
            tokens = _merge_pair_non_overlapping(tokens, left, right, BASE_VOCAB_SIZE + index)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))
        if not self.merges or len(tokens) < 2:
            return tokens
        while len(tokens) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank = len(self.merges)
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self._ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            tokens = _merge_pair_non_overlapping(
                tokens, best_pair[0], best_pair[1], BASE_VOCAB_SIZE + best_rank
            )
        return tokens

    def encode_array(self, text: str) -> Tokens:
        tokens = self.encode(text)
        dtype = np.uint16 if self.vocab_size <= 65536 else np.int64
        return np.array(tokens, dtype=dtype)

    def decode(self, tokens: Sequence[int] | Tokens, *, errors: str = "replace") -> str:
        chunks: list[bytes] = []
        for token in tokens:
            if isinstance(token, (bool, np.bool_)) or not isinstance(token, (int, np.integer)):
                raise ValueError(f"Token ID must be an integer: {token}")
            token_id = int(token)
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"Token ID out of vocabulary: {token_id}")
            chunks.append(self._vocab[token_id])
        return b"".join(chunks).decode("utf-8", errors=errors)

    def token_byte_lengths(self) -> np.ndarray:
        """Return a 1-D int64 array mapping each token ID to its UTF-8 byte length."""
        return np.array([len(chunk) for chunk in self._vocab], dtype=np.int64)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "merges": [[left, right] for left, right in self.merges],
        }

    def sha256(self) -> str:
        raw = json.dumps(self.canonical_payload(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = self.canonical_payload()
        payload["sha256"] = self.sha256()
        return payload

    @classmethod
    def from_dict(cls, data: Any) -> BPETokenizer:
        if not isinstance(data, dict):
            raise ValueError("Invalid tokenizer metadata.")
        if data.get("type") != "bpe":
            raise ValueError("Unsupported tokenizer type.")
        merges = data.get("merges")
        if not isinstance(merges, list):
            raise ValueError("BPE tokenizer metadata must contain a merges list.")
        tokenizer = cls(merges)
        vocab_size = data.get("vocab_size")
        if type(vocab_size) is not int or vocab_size != tokenizer.vocab_size:
            raise ValueError("Tokenizer vocab_size does not match merge table.")
        expected_sha = data.get("sha256")
        if not _is_sha256_hex(expected_sha):
            raise ValueError("Invalid tokenizer sha256 checksum.")
        if expected_sha.lower() != tokenizer.sha256():
            raise ValueError("Tokenizer checksum does not match merge table.")
        return tokenizer

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, TypeError) as error:
            raise ValueError("Tokenizer file is not valid JSON.") from error
        return cls.from_dict(data)


Tokenizer = ByteTokenizer | BPETokenizer


def tokenizer_sha256(tokenizer: Tokenizer) -> str:
    """Return a stable SHA-256 checksum identifying the tokenizer."""
    if isinstance(tokenizer, BPETokenizer):
        return tokenizer.sha256()
    raw = json.dumps(
        {"type": "byte", "vocab_size": tokenizer.vocab_size},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
