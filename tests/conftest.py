from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stylometrics.documentizer import Documentizer
from stylometrics.models import Document
from stylometrics.preparator import Preparator
from stylometrics.semantizer import Semantizer
from stylometrics.stylomizer import Stylomizer
from stylometrics.syntaxizer import Syntaxizer


@pytest.fixture(scope="session")
def preparator() -> Preparator:
    return Preparator()


@pytest.fixture(scope="session")
def syntaxizer() -> Syntaxizer:
    return Syntaxizer()


@pytest.fixture(scope="session")
def semantizer() -> Semantizer:
    return Semantizer()


@pytest.fixture(scope="session")
def stylomizer() -> Stylomizer:
    return Stylomizer()


@pytest.fixture(scope="session")
def analyze(preparator, syntaxizer, semantizer, stylomizer):
    def _analyze(text: str):
        prepared = preparator.prepare(text)
        sentences = syntaxizer.syntaxize_document(prepared)
        semantizer.semantize(sentences)
        return stylomizer.analyze(Document(sentences=sentences))

    return _analyze


@pytest.fixture(scope="session")
def documentizer() -> Documentizer:
    return Documentizer()
