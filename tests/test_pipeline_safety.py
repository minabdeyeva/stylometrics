from __future__ import annotations

import pytest

from stylometrics.models import TropeReport
from stylometrics.pipeline import StylometricsPipeline
from stylometrics.preparator import PreparedText

pytestmark = pytest.mark.unit


class FakePreparator:
    def prepare(self, text):
        return PreparedText(
            text=text,
            sentences=["One.", "Two."] if text.strip() else [],
            paragraphs=[0, 0] if text.strip() else [],
            chapters=[None, None] if text.strip() else [],
            stats={"sentences": 2 if text.strip() else 0},
        )


class FakeSyntaxizer:
    def __init__(self):
        self.calls = []

    def syntaxize(self, sentences, paragraphs=None, chapters=None):
        self.calls.append((list(sentences), list(paragraphs or []), list(chapters or [])))
        return list(sentences)


class FakeSemantizer:
    def semantize(self, sentences):
        return sentences


class FakeStylomizer:
    def analyze(self, document):
        return TropeReport(matches=[], meta={"sentences": len(document.sentences)})


def make_pipeline():
    syntaxizer = FakeSyntaxizer()
    pipeline = StylometricsPipeline(
        preparator=FakePreparator(),
        syntaxizer=syntaxizer,
        semantizer=FakeSemantizer(),
        stylomizer=FakeStylomizer(),
    )
    return pipeline, syntaxizer


def test_pipeline_runs_with_limit():
    pipeline, syntaxizer = make_pipeline()
    result = pipeline.analyze_text("text", limit=1)
    assert syntaxizer.calls == [(["One."], [0], [None])]
    assert result.report.matches == []


def test_pipeline_empty_text():
    pipeline, syntaxizer = make_pipeline()
    result = pipeline.analyze_text("")
    assert result.report.matches == []
    assert syntaxizer.calls == [([], [], [])]


def test_pipeline_rejects_negative_limit():
    pipeline, syntaxizer = make_pipeline()
    with pytest.raises(ValueError, match="limit must be >= 0"):
        pipeline.analyze_text("text", limit=-1)
    assert syntaxizer.calls == []
