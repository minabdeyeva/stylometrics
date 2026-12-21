"""Text preparation stage for the stylometrics pipeline.

The ``Preparator`` reads a text file (or raw text), cleans it, and splits it
into sentences.  It intentionally uses only the standard library so it can run
before any NLP model is loaded.

Design notes
------------
* "UTF-8" is an encoding, not a set of characters.  Files are decoded with a
  small list of common encodings (UTF-8 first) before any character filtering.
* Punctuation that carries meaning (sentence boundaries, dialogue, dashes,
  contractions) is preserved.  Other symbols such as ``$``, ``#`` and ``@``
  are removed.
* Sentence splitting is abbreviation- and decimal-aware.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

# Characters kept in addition to letters, digits and whitespace.
DEFAULT_KEEP_PUNCTUATION = ".,;:!?…—–-'\"“”«»()[]/"

_ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "miss",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "mt",
    "vs",
    "inc",
    "ltd",
    "co",
    "corp",
    "no",
    "nos",
    "fig",
    "figs",
    "vol",
    "vols",
    "ch",
    "chap",
    "p",
    "pp",
    "ed",
    "eds",
    "est",
    "approx",
    "dept",
    "univ",
    "assn",
    "bros",
    "dist",
    "gov",
    "sen",
    "rep",
    "gen",
    "col",
    "maj",
    "capt",
    "lt",
    "sgt",
    "rev",
    "hon",
    "pres",
    "supt",
    "det",
    "a.m",
    "p.m",
    "e.g",
    "i.e",
    "u.s",
    "u.k",
    "u.n",
    "ph.d",
    "b.a",
    "m.a",
    "d.c",
    "n.y",
    "l.a",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
}

# Matches acronyms such as U.S. / e.g. / Ph.D. (without the final dot).
_ACRONYM_RE = re.compile(r"^(?:[A-Za-z]\.){1,}[A-Za-z]?$")
_HTML_TAG_RE = re.compile(r"<[^>]{1,200}>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_CONTROL_RE = re.compile(
    r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u200b-\u200f\u202a-\u202e\ufeff]"
)
_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")
_SENTENCE_PUNCTUATION = set(".!?…")
_CLOSING_CHARS = set("\"'”’»)]")


class PreparatorError(Exception):
    """Base class for errors raised by :class:`Preparator`."""


@dataclass(slots=True)
class PreparedText:
    """The result of preparing a text.

    ``sentences`` is the list required by the next pipeline stage.  Paragraph
    and chapter metadata are optional extras useful for grouping results.
    """

    text: str
    sentences: list[str]
    paragraphs: list[int] = field(default_factory=list)
    chapters: list[str | None] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    source: str | None = None

    def __len__(self) -> int:
        return len(self.sentences)

    def __iter__(self) -> Iterator[str]:
        return iter(self.sentences)

    def __getitem__(self, index: int) -> str:
        return self.sentences[index]

    def to_dict(self) -> dict:
        """Return a JSON-serialisable representation."""
        return {
            "source": self.source,
            "text": self.text,
            "sentences": self.sentences,
            "paragraphs": self.paragraphs,
            "chapters": self.chapters,
            "stats": self.stats,
        }


class Preparator:
    """Read, clean and sentence-split a text.

    Examples
    --------
    >>> preparator = Preparator("book.txt")
    >>> result = preparator.prepare()
    >>> result.sentences[:2]
    ['First sentence.', 'Second sentence.']

    For raw text::

        result = Preparator().prepare("First sentence. Second sentence.")
        sentences = result.sentences
    """

    _PATH_SUFFIXES: ClassVar[set[str]] = {".txt", ".text", ".md"}
    _ENCODINGS = ("utf-8-sig", "utf-8", "utf-16", "cp1252", "cp1251")

    def __init__(
        self,
        source: str | Path | None = None,
        *,
        keep_punctuation: str = DEFAULT_KEEP_PUNCTUATION,
        remove_symbols: bool = True,
        drop_nonlexical: bool = True,
        detect_chapters: bool = True,
        max_sentence_chars: int = 1200,
        normalize_apostrophes: bool = True,
        space_dashes: bool = True,
    ) -> None:
        self.source = source
        self.keep_punctuation = keep_punctuation
        self.remove_symbols = remove_symbols
        self.drop_nonlexical = drop_nonlexical
        self.detect_chapters = detect_chapters
        self.max_sentence_chars = max_sentence_chars
        self.normalize_apostrophes = normalize_apostrophes
        self.space_dashes = space_dashes

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------
    def read(self, source: str | Path | None = None) -> str:
        """Read a file as text, trying common encodings.

        ``source`` defaults to the path given to the constructor.  A missing
        file raises :class:`FileNotFoundError`.
        """
        source = self.source if source is None else source
        path = self._resolve_path(source)
        if path is None:
            raise PreparatorError("No input file was provided.")
        if not path.exists():
            raise FileNotFoundError(f"Text file not found: {path}")
        if path.is_dir():
            raise IsADirectoryError(f"Expected a file, got a directory: {path}")

        data = path.read_bytes()
        # Only try UTF-16 when a BOM is present; otherwise arbitrary 8-bit
        # bytes can decode as plausible-looking UTF-16 garbage.
        encodings = list(self._ENCODINGS)
        if not data.startswith((b"\xff\xfe", b"\xfe\xff")):
            encodings.remove("utf-16")
        for encoding in encodings:
            try:
                return data.decode(encoding)
            except (UnicodeDecodeError, LookupError):
                continue
        # Last resort: never fail on a few invalid bytes.
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # Cleaning
    # ------------------------------------------------------------------
    def clean(self, text: str) -> str:
        """Normalise text and remove symbols that are not meaningful."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")

        text = unicodedata.normalize("NFC", text)
        if self.normalize_apostrophes:
            text = text.replace("’", "'").replace("‘", "'")
        if self.space_dashes:
            text = text.replace("—", " — ").replace("–", " – ")
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        text = html.unescape(text)
        text = _HTML_TAG_RE.sub(" ", text)
        text = _URL_RE.sub(" ", text)
        text = _EMAIL_RE.sub(" ", text)
        text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
        text = _CONTROL_RE.sub("", text)

        if self.remove_symbols:
            keep = set(self.keep_punctuation)
            cleaned: list[str] = []
            for char in text:
                if char.isalnum() or char.isspace() or char in keep:
                    cleaned.append(char)
                    continue
                category = unicodedata.category(char)
                # Keep combining marks (accents), turn other symbols and
                # punctuation into spaces so adjacent words do not merge.
                if category.startswith("M"):
                    cleaned.append(char)
                elif category.startswith(("S", "P")):
                    cleaned.append(" ")
            text = "".join(cleaned)

        lines: list[str] = []
        for line in text.split("\n"):
            line = _MULTISPACE_RE.sub(" ", line).strip()
            line = re.sub(r"\s+([,.;:!?])", r"\1", line)
            lines.append(line)
        text = "\n".join(lines)
        text = _MULTINEWLINE_RE.sub("\n\n", text)
        return text.strip()

    # ------------------------------------------------------------------
    # Sentence splitting
    # ------------------------------------------------------------------
    def split_sentences(self, text: str) -> list[str]:
        """Split cleaned text into sentences, respecting common abbreviations."""
        sentences: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                sentences.extend(self._split_line(line))
        return sentences

    def _split_line(self, text: str) -> list[str]:
        sentences: list[str] = []
        start = 0
        i = 0
        length = len(text)

        while i < length:
            if text[i] not in _SENTENCE_PUNCTUATION:
                i += 1
                continue

            # Include runs like "?!" or "..." and closing quotes/brackets.
            end = i + 1
            while end < length and text[end] in _SENTENCE_PUNCTUATION:
                end += 1
            while end < length and text[end] in _CLOSING_CHARS:
                end += 1

            next_char = text[end] if end < length else ""
            if next_char and not next_char.isspace():
                i = end
                continue

            segment = text[start:end].strip()
            remainder = end
            while remainder < length and text[remainder].isspace():
                remainder += 1
            next_visible = text[remainder] if remainder < length else ""

            if not segment:
                start = remainder
                i = remainder
                continue

            # A decimal point ("3.14") is not a sentence boundary.
            if text[i] == "." and i > 0 and text[i - 1].isdigit() and next_visible.isdigit():
                i = end
                continue

            # "Mr.", "Dr.", "U.S.", "J." and similar abbreviations.
            if text[i] == "." and self._is_abbreviation(segment):
                i = end
                continue

            # Ellipsis followed by lowercase text is a pause, not an ending.
            if text[i:end].strip() in {"...", "…"} and next_visible and next_visible.islower():
                i = end
                continue

            # A lowercase continuation after a period usually means the period
            # was not a sentence boundary.
            if (
                next_visible
                and next_visible.islower()
                and text[i] == "."
                and len(segment.split()) > 3
            ):
                i = end
                continue

            sentences.append(segment)
            start = remainder
            i = remainder

        tail = text[start:].strip()
        if tail:
            if len(tail) > self.max_sentence_chars:
                parts = re.split(r"(?<=[;:])\s+", tail)
                sentences.extend(part for part in parts if part)
            else:
                sentences.append(tail)
        return sentences

    @staticmethod
    def _is_abbreviation(segment: str) -> bool:
        """Return True when the final token is a known abbreviation/initial."""
        stripped = segment.rstrip(".!?…\"'”’»)]")
        match = re.search(r"([A-Za-z][A-Za-z.'’\-]*)$", stripped)
        if not match:
            return False
        raw_word = match.group(1)
        word = raw_word.lower().replace("’", "'")
        if word in _ABBREVIATIONS:
            return True
        if _ACRONYM_RE.match(word):
            return True
        return len(raw_word) == 1 and raw_word.isalpha() and raw_word.isupper()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def prepare(self, source: str | Path | None = None) -> PreparedText:
        """Read ``source`` (or use stored source) and return a PreparedText."""
        source = self.source if source is None else source
        if source is None:
            raise PreparatorError("No source text or file was provided.")
        if isinstance(source, Sequence) and not isinstance(source, str):
            raise TypeError("source must be a path, a string or None")

        path = self._resolve_path(source)
        if path is not None:
            raw = self.read(path)
            source_name = str(path)
        else:
            if not isinstance(source, str):
                raise TypeError(f"source must be str or Path, got {type(source).__name__}")
            if "\x00" in source:
                raise ValueError("source contains NUL bytes")
            raw = source
            source_name = None

        cleaned = self.clean(raw)
        sentences: list[str] = []
        paragraphs: list[int] = []
        chapters: list[str | None] = []
        chapter: str | None = None
        paragraph_id = 0

        for line in cleaned.split("\n"):
            line = line.strip()
            if not line:
                paragraph_id += 1
                continue
            if self.drop_nonlexical and not re.search(r"[^\W\d_]", line):
                continue

            if self._is_chapter_heading(line):
                chapter = line.title() if line.isupper() else line
                continue

            for sentence in self._split_line(line):
                sentence = sentence.strip()
                if not sentence:
                    continue
                if self.drop_nonlexical and not re.search(r"[^\W\d_]", sentence):
                    continue
                sentences.append(sentence)
                paragraphs.append(paragraph_id)
                chapters.append(chapter)

        stats = {
            "raw_chars": len(raw),
            "cleaned_chars": len(cleaned),
            "paragraphs": paragraph_id + 1,
            "sentences": len(sentences),
            "words": len(cleaned.split()),
        }
        return PreparedText(
            text=cleaned,
            sentences=sentences,
            paragraphs=paragraphs,
            chapters=chapters,
            stats=stats,
            source=source_name,
        )

    def sentences(self, source: str | Path | None = None) -> list[str]:
        """Convenience wrapper returning only the sentence list."""
        return self.prepare(source).sentences

    def __call__(self, source: str | Path | None = None) -> PreparedText:
        return self.prepare(source)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _resolve_path(self, source: str | Path | None) -> Path | None:
        if source is None:
            return None
        if isinstance(source, Path):
            return source
        if not isinstance(source, str):
            return None
        if not source or "\n" in source or "\r" in source or len(source) > 4096:
            return None
        path = Path(source)
        if (
            path.exists()
            or path.suffix.lower() in self._PATH_SUFFIXES
            or "/" in source
            or "\\" in source
        ):
            return path
        return None

    def _is_chapter_heading(self, line: str) -> bool:
        if not self.detect_chapters:
            return False
        words = line.split()
        return (
            0 < len(words) <= 6
            and line.upper() == line
            and any(char.isalpha() for char in line)
            and not line.endswith((".", "!", "?"))
        )
