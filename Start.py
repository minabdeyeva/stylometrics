#!/usr/bin/env python3
"""Stylometrics analyzer -- end-to-end entry point.

Pipeline:
    raw text -> Preparator -> Syntaxizer -> Semantizer -> Stylomizer -> Documentizer

Variables follow the original plan:
    raw_text, syntaxized_text, semantized_text, stylometrics_text, stylometrics_data
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stylometrics.documentizer import Documentizer  # noqa: E402
from stylometrics.logging_utils import configure_logging  # noqa: E402
from stylometrics.models import Document  # noqa: E402
from stylometrics.preparator import Preparator  # noqa: E402
from stylometrics.semantizer import Semantizer  # noqa: E402
from stylometrics.stylomizer import Stylomizer, StylomizerConfig  # noqa: E402
from stylometrics.syntaxizer import Syntaxizer  # noqa: E402

logger = logging.getLogger("stylometrics.start")

DEFAULT_INPUTS = [
    Path.home() / "Downloads" / "The Girl on the Train (Paula Hawkins).txt",
    ROOT / "data" / "input" / "The Girl on the Train (Paula Hawkins).txt",
    ROOT / "data" / "input" / "sample.txt",
]

DEMO_TEXT = """\
Her heart was a stone. The wind whispered through the trees and the house remembered
every word. Her eyes were like coals. The deafening silence filled the room.
I have told you a million times that I am starving. The White House said nothing.
A sea of faces stared back at me. It was not bad at all. She is a doctor.
It looks like rain. The loneliness was a cold weight on her chest.
"""


def find_input(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit).expanduser()
        if not path.exists():
            raise SystemExit(f"Input file not found: {path}")
        return path
    for candidate in DEFAULT_INPUTS:
        if candidate.exists():
            return candidate
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", help="Text file to analyse")
    parser.add_argument("--out", "-o", default=str(ROOT / "data" / "output"))
    parser.add_argument(
        "--limit", type=int, default=None, help="Analyse only the first N sentences"
    )
    parser.add_argument(
        "--formats", default="json,md,csv,txt,xlsx", help="Comma-separated output formats"
    )
    parser.add_argument("--experimental", action="store_true", help="Enable experimental rules")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    path = find_input(args.input)
    preparator = Preparator()

    # 1. raw text
    if path is not None:
        raw_text = preparator.read(path)
        source = str(path)
        print(f"Input: {path}")
    else:
        raw_text = DEMO_TEXT
        source = "built-in demo"
        print("Input: built-in demo text (pass --input to use a file)")

    # 2. prepare -> syntax -> semantics
    prepared = preparator.prepare(raw_text)
    limit = args.limit
    sentences = prepared.sentences[:limit] if limit is not None else prepared.sentences
    paragraphs = prepared.paragraphs[:limit] if limit is not None else prepared.paragraphs
    chapters = prepared.chapters[:limit] if limit is not None else prepared.chapters
    syntaxizer = Syntaxizer(show_progress=not args.no_progress and limit is None)
    syntaxized_text = syntaxizer.syntaxize(sentences, paragraphs=paragraphs, chapters=chapters)
    semantizer = Semantizer()
    semantized_text = semantizer.semantize(syntaxized_text)

    # 3. trope detection
    config = StylomizerConfig(include_experimental=args.experimental)
    stylomizer = Stylomizer(config=config)
    document = Document(
        sentences=semantized_text,
        source=source,
        meta={"stats": prepared.stats, "limited_to": limit},
    )
    stylometrics_text = stylomizer.analyze(document)

    # 4. export
    formats = tuple(item.strip() for item in args.formats.split(",") if item.strip())
    stylometrics_data = Documentizer().save(
        stylometrics_text, args.out, formats=formats, stem="stylometrics"
    )

    print()
    print(f"Sentences: {len(semantized_text):,}   Tokens: {document.token_count:,}")
    print(f"Matches:   {len(stylometrics_text.matches):,}   {stylometrics_text.counts}")
    print("Top matches:")
    for match in sorted(stylometrics_text.matches, key=lambda m: -m.confidence)[:15]:
        print(f"  {match.trope:<15} {match.confidence:.2f}  [{match.sentence_id}] {match.text!r}")
    print()
    for fmt, out_path in stylometrics_data.items():
        print(f"Wrote {fmt:>4}: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
