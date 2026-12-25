"""Unit and CLI tests for the local keyword-retrieval chat loop."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from aklm.chat import DocumentIndex

NOTES_PATH = Path("examples/chat_notes.txt")


class ChatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = DocumentIndex.from_path(NOTES_PATH)

    def test_standalone_greetings_and_greeting_prefixed_question(self) -> None:
        for greeting in ("hi", "Hello!", "good morning"):
            with self.subTest(greeting=greeting):
                response = self.index.reply(greeting)
                self.assertIn("Ask me a question about chat_notes.txt", response)
        self.assertIn("welcome", self.index.reply("thanks").lower())

        # Greeting followed by a question must answer the question, not just greet.
        prefixed = self.index.reply("Hi, where do I check in?")
        self.assertIn("Potentially relevant passages in chat_notes.txt:", prefixed)
        self.assertIn("front desk near the north door", prefixed)

    def test_saturday_closing_time_matches_inflected_wording(self) -> None:
        response = self.index.reply("When does the workshop close on Saturday?")
        self.assertIn("Potentially relevant passages in chat_notes.txt:", response)
        self.assertIn("L3-L5:", response)
        self.assertIn("4 | It closes at 6:00 PM on weekdays and 4:00 PM on Saturday.", response)

    def test_where_should_visitors_check_in(self) -> None:
        response = self.index.reply("Where should visitors check in?")
        self.assertIn("Potentially relevant passages in chat_notes.txt:", response)
        self.assertIn("L7-L8:", response)
        self.assertIn(
            "7 | Visitors should check in at the front desk near the north door.", response
        )

    def test_safety_glasses_does_not_claim_front_desk_supplies_them(self) -> None:
        response = self.index.reply("Where can I get safety glasses?")
        self.assertIn("Potentially relevant passages in chat_notes.txt:", response)
        self.assertIn("8 | Safety glasses are required inside the woodworking room.", response)
        lowered = response.lower()
        self.assertNotIn("front desk supplies", lowered)
        self.assertNotIn("get them at the front desk", lowered)
        self.assertNotIn("available at the front desk", lowered)

    def test_missing_and_unanswerable_questions(self) -> None:
        for question in (
            "What is the Wi-Fi password?",
            "Who won the football match last night?",
            "Does it have a dragon on Saturday?",
        ):
            with self.subTest(question=question):
                response = self.index.reply(question)
                self.assertIn("couldn't find a passage meeting the search threshold", response)

        self.assertIn("specific keywords", self.index.reply("what is the"))

    def test_multilingual_text_and_line_numbers(self) -> None:
        index = DocumentIndex(
            "notes.txt",
            "Title\n\nनमस्ते दुनिया\nCafé opens at 8 AM.\n",
        )
        response = index.reply("नमस्ते")
        self.assertIn("L3-L4:", response)
        self.assertIn("3 | नमस्ते दुनिया", response)

    def test_adjacent_qa_reply_included_without_duplicates(self) -> None:
        text = (
            "I am afraid, Watson, that I shall have to go, said Holmes.\n"
            "\n"
            "Go! Where to?\n"
            "\n"
            "To Dartmoor; to King's Pyland.\n"
            "\n"
            "Extra unrelated line that should not be included.\n"
        )
        index = DocumentIndex("silver_blaze_excerpt.txt", text)
        response = index.reply("Where did Holmes go?", top_k=1)
        self.assertIn("Potentially relevant passages in silver_blaze_excerpt.txt:", response)
        self.assertIn("1 | I am afraid, Watson, that I shall have to go, said Holmes.", response)
        self.assertIn("3 | Go! Where to?", response)
        self.assertIn("5 | To Dartmoor; to King's Pyland.", response)
        self.assertNotIn("Extra unrelated line", response)
        # Ensure each cited line appears only once even if top_k returns multiple passages.
        multi = index.reply("Where did Holmes go?", top_k=2)
        self.assertEqual(multi.count("3 | Go! Where to?"), 1)
        self.assertEqual(multi.count("5 | To Dartmoor; to King's Pyland."), 1)

    def test_overlapping_passages_are_deduplicated_with_accurate_citations(self) -> None:
        text = "alpha\nbravo\ncharlie\ndelta\necho\nfoxtrot\n"
        index = DocumentIndex("six_lines.txt", text)
        response = index.reply("delta", top_k=2)
        self.assertEqual(response.count("4 | delta"), 1)
        self.assertIn("L1-L4:", response)
        self.assertIn("L5-L6:", response)
        self.assertIn("5 | echo", response)
        self.assertIn("6 | foxtrot", response)

    def test_validation_rejects_empty_and_invalid_utf8(self) -> None:
        with self.assertRaises(ValueError):
            DocumentIndex("empty.txt", "   \n\n  ")
        with self.assertRaises(ValueError):
            self.index.search("workshop", top_k=0)
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.txt"
            bad.write_bytes(b"\xff\xfe")
            with self.assertRaises(UnicodeDecodeError):
                DocumentIndex.from_path(bad)

    def test_cli_chat_loop_smoke(self) -> None:
        script = (
            "hello\nWhen does the workshop close on Saturday?\nWhat is the Wi-Fi password?\nquit\n"
        )
        proc = subprocess.run(
            [sys.executable, "-m", "aklm", "chat", "--data", str(NOTES_PATH)],
            input=script,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Potentially relevant passages in chat_notes.txt:", proc.stdout)
        self.assertIn("4:00 PM on Saturday", proc.stdout)
        self.assertIn("couldn't find a passage meeting the search threshold", proc.stdout)
        self.assertIn("Goodbye!", proc.stdout)


if __name__ == "__main__":
    unittest.main()
