"""Lossless UTF-8 byte tokenization for valid input text."""

import numpy as np

from aklm.nn.core import Tokens


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def encode_array(self, text: str) -> Tokens:
        return np.frombuffer(text.encode("utf-8"), dtype=np.uint8)

    def decode(self, tokens: list[int], *, errors: str = "replace") -> str:
        return bytes(tokens).decode("utf-8", errors=errors)
