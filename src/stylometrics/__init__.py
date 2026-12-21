"""Stylometrics analyzer: rule-based trope detection pipeline."""

from .__version__ import __version__
from .documentizer import Documentizer
from .models import Document, Sentence, Token, TropeMatch, TropeReport
from .pipeline import StylometricsPipeline
from .preparator import Preparator, PreparedText
from .semantizer import Semantizer
from .stylomizer import Stylomizer, StylomizerConfig
from .syntaxizer import Syntaxizer

__all__ = [
    "__version__",
    "Preparator",
    "PreparedText",
    "Syntaxizer",
    "Semantizer",
    "Stylomizer",
    "StylomizerConfig",
    "Documentizer",
    "StylometricsPipeline",
    "Document",
    "Sentence",
    "Token",
    "TropeMatch",
    "TropeReport",
]
