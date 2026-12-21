"""Reusable end-to-end analysis pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .models import Document, TropeReport
from .preparator import Preparator, PreparedText
from .semantizer import Semantizer
from .stylomizer import Stylomizer, StylomizerConfig
from .syntaxizer import Syntaxizer

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    prepared: PreparedText
    document: Document
    report: TropeReport


class StylometricsPipeline:
    """Load the NLP components once and reuse them across requests."""

    def __init__(
        self,
        config: StylomizerConfig | None = None,
        show_progress: bool = False,
        preparator: Preparator | None = None,
        syntaxizer: Syntaxizer | None = None,
        semantizer: Semantizer | None = None,
        stylomizer: Stylomizer | None = None,
    ) -> None:
        self.preparator = preparator or Preparator()
        self.syntaxizer = syntaxizer or Syntaxizer(show_progress=show_progress)
        self.semantizer = semantizer or Semantizer()
        self.stylomizer = stylomizer or Stylomizer(config=config or StylomizerConfig())

    def analyze_text(
        self,
        text: str,
        source_name: str = "inline",
        limit: int | None = None,
    ) -> PipelineResult:
        if limit is not None and limit < 0:
            raise ValueError("limit must be >= 0")
        try:
            prepared = self.preparator.prepare(text)
            sentences = prepared.sentences[:limit] if limit is not None else prepared.sentences
            paragraphs = prepared.paragraphs[:limit] if limit is not None else prepared.paragraphs
            chapters = prepared.chapters[:limit] if limit is not None else prepared.chapters
            parsed = self.syntaxizer.syntaxize(sentences, paragraphs=paragraphs, chapters=chapters)
            self.semantizer.semantize(parsed)
            document = Document(
                sentences=parsed,
                source=source_name,
                meta={"stats": prepared.stats, "limited_to": limit},
            )
            report = self.stylomizer.analyze(document)
        except Exception:
            logger.exception("analysis failed (source=%s, chars=%d)", source_name, len(text))
            raise
        logger.info(
            "analysis finished (source=%s, sentences=%d, matches=%d)",
            source_name,
            len(document),
            len(report.matches),
        )
        return PipelineResult(prepared=prepared, document=document, report=report)

    def analyze_file(self, path, limit: int | None = None) -> PipelineResult:
        text = self.preparator.read(path)
        return self.analyze_text(text, source_name=str(path), limit=limit)


__all__ = ["StylometricsPipeline", "PipelineResult"]
