"""Unit tests for the deterministic byte-level BPE tokenizer."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aklm.tokenization.bpe import BPETokenizer


class BPETokenizerTests(unittest.TestCase):
    def test_deterministic_training_and_tie_breaking(self) -> None:
        text = "ab cd ab cd"
        first = BPETokenizer.train(text, vocab_size=260)
        second = BPETokenizer.train(text, vocab_size=260)
        self.assertEqual(first.merges, second.merges)
        self.assertEqual(first.sha256(), second.sha256())

        # 'ab' (97, 98) and 'cd' (99, 100) tie in frequency; smallest pair wins first.
        tie_text = "cd ab"
        tie_tok = BPETokenizer.train(tie_text, vocab_size=257)
        self.assertEqual(tie_tok.merges, ((ord(" "), ord("a")),))

        # Two equal-count non-space pairs: (97, 98) beats (99, 100).
        tie_tok2 = BPETokenizer.train("cd|ab", vocab_size=257)
        self.assertEqual(tie_tok2.merges, ((ord("a"), ord("b")),))

    def test_repeated_bytes_non_overlapping_left_to_right(self) -> None:
        # "aaaa" -> merge (a, a) left-to-right gives [256, 256] (2 tokens, not overlapping).
        tok = BPETokenizer.train("aaaa", vocab_size=257)
        self.assertEqual(tok.merges, ((ord("a"), ord("a")),))
        self.assertEqual(tok.encode("aaaa"), [256, 256])
        self.assertEqual(tok.encode("aaaaa"), [256, 256, ord("a")])
        self.assertEqual(tok.decode(tok.encode("aaaaa")), "aaaaa")

    def test_short_input_stops_early_when_out_of_pairs(self) -> None:
        one_byte = BPETokenizer.train("x", vocab_size=300)
        self.assertEqual(one_byte.vocab_size, 256)
        self.assertEqual(one_byte.merges, ())

        two_bytes = BPETokenizer.train("xy", vocab_size=300)
        self.assertEqual(two_bytes.vocab_size, 257)
        self.assertEqual(two_bytes.merges, ((ord("x"), ord("y")),))

    def test_multilingual_roundtrip_unseen_text_and_encode_array(self) -> None:
        tok = BPETokenizer.train("The sun rises in the morning. " * 4, vocab_size=270)
        unseen = "Hello, नमस्ते, 日本語 🌍\r\n"
        encoded = tok.encode(unseen)
        encoded_arr = tok.encode_array(unseen)
        self.assertEqual(encoded_arr.dtype, np.uint16)
        np.testing.assert_array_equal(encoded_arr, np.array(encoded, dtype=np.uint16))
        self.assertEqual(tok.decode(encoded), unseen)
        self.assertEqual(tok.decode(encoded_arr), unseen)
        self.assertEqual(tok.token_byte_lengths().shape, (tok.vocab_size,))

        for bad_token in (True, False, np.bool_(True), -1, tok.vocab_size, 1.5, np.float32(1.0)):
            with self.subTest(bad_token=bad_token), self.assertRaises(ValueError):
                tok.decode([bad_token])  # type: ignore[list-item]

    def test_validation_rejects_duplicate_negative_and_forward_merges(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate merge"):
            BPETokenizer([(65, 66), (65, 66)])
        with self.assertRaisesRegex(ValueError, "outside"):
            BPETokenizer([(-1, 66)])
        with self.assertRaisesRegex(ValueError, "outside"):
            BPETokenizer([(65, -1)])
        with self.assertRaisesRegex(ValueError, "outside"):
            BPETokenizer([(256, 66)])
        with self.assertRaisesRegex(ValueError, "integer"):
            BPETokenizer([(True, 66)])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            BPETokenizer.train("abc", vocab_size=255)

    def test_save_load_roundtrip_and_checksum_validation(self) -> None:
        tok = BPETokenizer.train("holmes and watson " * 5, vocab_size=264)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tok.save(path)
            loaded = BPETokenizer.load(path)
            self.assertEqual(loaded.merges, tok.merges)
            self.assertEqual(loaded.sha256(), tok.sha256())

            corrupt = json.loads(path.read_text(encoding="utf-8"))
            corrupt["sha256"] = "0" * 64
            path.write_text(json.dumps(corrupt), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                BPETokenizer.load(path)

            missing_sha = json.loads(path.read_text(encoding="utf-8"))
            missing_sha.pop("sha256")
            path.write_text(json.dumps(missing_sha), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                BPETokenizer.load(path)

            null_sha = dict(missing_sha, sha256=None)
            path.write_text(json.dumps(null_sha), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                BPETokenizer.load(path)


if __name__ == "__main__":
    unittest.main()
