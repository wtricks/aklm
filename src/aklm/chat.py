"""Local, deterministic keyword retrieval chat over a UTF-8 text file."""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

_WORD_RE = re.compile(r"\w+")
_MAX_WINDOW_LINES = 4
_MAX_ADJACENT_REPLY_LINES = 2

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "get",
        "have",
        "he",
        "hey",
        "hi",
        "hello",
        "how",
        "i",
        "in",
        "is",
        "it",
        "may",
        "me",
        "my",
        "of",
        "on",
        "or",
        "should",
        "the",
        "they",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "you",
    }
)

_GREETINGS = frozenset({"hi", "hello", "hey", "good morning", "good afternoon", "good evening"})
_THANKS = frozenset({"thanks", "thank you"})
_HELP = frozenset({"help"})
_EXIT_COMMANDS = frozenset({"quit", "exit"})


@dataclass(frozen=True, slots=True)
class Passage:
    start_line: int
    end_line: int
    lines: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _normalize_token(token: str) -> str:
    """Fold common English inflectional endings so e.g. 'close' matches 'closes'/'closed'."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        base = token[:-3]
        return base + "e" if len(base) >= 3 and base.endswith("s") else base
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        if stem.endswith(("s", "r", "v", "z", "c", "g")):
            return stem + "e"
        return stem
    if token.endswith("es") and len(token) > 4:
        if token.endswith(("ses", "xes", "zes", "ches", "shes")):
            return (
                token[:-1] if token.endswith("ses") and not token.endswith("sses") else token[:-2]
            )
        return token[:-1]
    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenize(text: str) -> list[str]:
    return [
        _normalize_token(raw) for raw in _WORD_RE.findall(text.lower()) if raw not in _STOPWORDS
    ]


def _normalize_phrase(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _build_passages(lines: list[str]) -> list[Passage]:
    passages: list[Passage] = []
    block_start: int | None = None
    block_lines: list[str] = []

    def flush() -> None:
        nonlocal block_start, block_lines
        if block_start is None or not block_lines:
            block_start = None
            block_lines = []
            return
        if len(block_lines) <= _MAX_WINDOW_LINES:
            passages.append(
                Passage(
                    start_line=block_start,
                    end_line=block_start + len(block_lines) - 1,
                    lines=tuple(block_lines),
                )
            )
        else:
            step = _MAX_WINDOW_LINES - 1
            for offset in range(0, len(block_lines), step):
                chunk = block_lines[offset : offset + _MAX_WINDOW_LINES]
                if not chunk:
                    break
                start = block_start + offset
                passages.append(
                    Passage(
                        start_line=start,
                        end_line=start + len(chunk) - 1,
                        lines=tuple(chunk),
                    )
                )
                if offset + _MAX_WINDOW_LINES >= len(block_lines):
                    break
        block_start = None
        block_lines = []

    for line_no, line in enumerate(lines, start=1):
        if line.strip():
            if block_start is None:
                block_start = line_no
            block_lines.append(line)
        else:
            flush()
    flush()
    return passages


def _format_line_ranges(line_nos: list[int]) -> str:
    """Format sorted 1-indexed line numbers as compact ranges (e.g. 'L1-L4' or 'L1, L3, L5')."""
    ranges: list[str] = []
    start = end = line_nos[0]
    for line_no in line_nos[1:]:
        if line_no == end + 1:
            end = line_no
        else:
            ranges.append(f"L{start}" if start == end else f"L{start}-L{end}")
            start = end = line_no
    ranges.append(f"L{start}" if start == end else f"L{start}-L{end}")
    return ", ".join(ranges)


def _next_nonempty_line(lines: tuple[str, ...], start_line: int, max_gap: int = 1) -> int | None:
    """Return the 1-indexed line number of the next non-empty line within max_gap blank lines."""
    blanks = 0
    for line_no in range(start_line, len(lines) + 1):
        if lines[line_no - 1].strip():
            return line_no
        blanks += 1
        if blanks > max_gap:
            return None
    return None


def _adjacent_qa_lines(
    passage: Passage,
    all_lines: tuple[str, ...],
    *,
    already_shown: set[int],
) -> list[tuple[int, str]]:
    """Include a short adjacent question-and-reply exchange immediately following a passage."""
    extras: list[tuple[int, str]] = []
    q_line = _next_nonempty_line(all_lines, passage.end_line + 1, max_gap=1)
    if q_line is None or "?" not in all_lines[q_line - 1]:
        return extras
    if q_line not in already_shown:
        extras.append((q_line, all_lines[q_line - 1]))
    if len(extras) >= _MAX_ADJACENT_REPLY_LINES:
        return extras
    a_line = _next_nonempty_line(all_lines, q_line + 1, max_gap=1)
    if a_line is not None and a_line not in already_shown and a_line != q_line:
        extras.append((a_line, all_lines[a_line - 1]))
    return extras


class DocumentIndex:
    """Pure-Python lexical index over a UTF-8 text file with 1-indexed citations."""

    def __init__(self, source_name: str, text: str):
        lines = text.splitlines()
        self.source_name = source_name
        self.lines: tuple[str, ...] = tuple(lines)
        self.passages = _build_passages(lines)
        if not self.passages:
            raise ValueError("Document must contain non-empty text.")
        self._passage_terms: list[frozenset[str]] = [
            frozenset(_tokenize(passage.text)) for passage in self.passages
        ]
        doc_freq: Counter[str] = Counter()
        for terms in self._passage_terms:
            for term in terms:
                doc_freq[term] += 1
        num_docs = len(self.passages)
        self._idf: dict[str, float] = {
            term: math.log((1.0 + num_docs) / (1.0 + freq)) + 1.0 for term, freq in doc_freq.items()
        }
        self._default_idf = math.log(1.0 + num_docs) + 1.0

    @classmethod
    def from_path(cls, path: Path) -> DocumentIndex:
        if not path.is_file():
            raise ValueError(f"Data file does not exist: {path}")
        text = path.read_text(encoding="utf-8")
        return cls(path.name, text)

    def search(self, query: str, *, top_k: int = 2) -> list[Passage]:
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        query_terms = list(dict.fromkeys(_tokenize(query)))
        if not query_terms:
            return []
        total_weight = sum(self._idf.get(term, self._default_idf) for term in query_terms)
        scored: list[tuple[float, float, int, Passage]] = []
        for passage, terms in zip(self.passages, self._passage_terms, strict=True):
            matched = [term for term in query_terms if term in terms]
            if not matched:
                continue
            matched_weight = sum(self._idf.get(term, self._default_idf) for term in matched)
            coverage = matched_weight / total_weight
            if len(query_terms) >= 2 and coverage < 0.5:
                continue
            scored.append((matched_weight, coverage, -passage.start_line, passage))
        scored.sort(reverse=True, key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in scored[:top_k]]

    def format_passages(self, passages: list[Passage]) -> str:
        lines = [f"Potentially relevant passages in {self.source_name}:"]
        shown_lines: set[int] = set()
        for passage in passages:
            entries = [
                (passage.start_line + offset, text)
                for offset, text in enumerate(passage.lines)
                if (passage.start_line + offset) not in shown_lines
            ]
            if not entries:
                continue
            for line_no, _ in entries:
                shown_lines.add(line_no)
            extras = _adjacent_qa_lines(passage, self.lines, already_shown=shown_lines)
            for line_no, _ in extras:
                shown_lines.add(line_no)
            entries.extend(extras)
            entries.sort(key=lambda item: item[0])
            label = _format_line_ranges([line_no for line_no, _ in entries])
            lines.append(f"  {label}:")
            width = len(str(entries[-1][0]))
            for line_no, text in entries:
                lines.append(f"    {line_no:>{width}} | {text}")
        return "\n".join(lines)

    def reply(self, message: str, *, top_k: int = 2) -> str:
        phrase = _normalize_phrase(message)
        if not phrase:
            return ""
        if phrase in _GREETINGS:
            return (
                f"Hello! Ask me a question about {self.source_name}, "
                f'or type "quit" or "exit" to leave.'
            )
        if phrase in _THANKS:
            return "You're welcome."
        if phrase in _HELP:
            return (
                f"Ask a question using keywords from {self.source_name}. "
                'Type "quit" or "exit" to leave.'
            )
        query_terms = _tokenize(message)
        if not query_terms:
            return "Please include specific keywords from the document."
        matches = self.search(message, top_k=top_k)
        if not matches:
            return f"I couldn't find a passage meeting the search threshold in {self.source_name}."
        return self.format_passages(matches)


def run_chat_loop(
    index: DocumentIndex,
    *,
    top_k: int = 2,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Run an interactive terminal loop until quit, exit, EOF, or Ctrl-C."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    while True:
        out_stream.write("you> ")
        out_stream.flush()
        try:
            raw = in_stream.readline()
        except KeyboardInterrupt:
            out_stream.write("\nGoodbye!\n")
            out_stream.flush()
            return
        if raw == "":
            out_stream.write("\nGoodbye!\n")
            out_stream.flush()
            return
        message = raw.strip()
        if not message:
            continue
        if message.lower() in _EXIT_COMMANDS:
            out_stream.write("aklm> Goodbye!\n")
            out_stream.flush()
            return
        response = index.reply(message, top_k=top_k)
        if response:
            out_stream.write(f"aklm> {response}\n")
            out_stream.flush()
