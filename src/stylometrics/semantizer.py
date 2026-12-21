"""Semantic annotation with PyMUSAS (USAS) and WordNet.

PyMUSAS assigns one or more USAS semantic tags to each token.  The full ranked
list is preserved because ambiguity is real; WordNet adds a supersense,
animacy and concreteness information used by the trope rules.
"""

from __future__ import annotations

import warnings
from pathlib import Path

from .models import Sentence
from .semantics import RESOURCE_ROOT, LexicalSemantics, USASTagset, WordNetSemantics


class Semantizer:
    """Annotate tokens with USAS tags, supersenses, animacy and concreteness."""

    def __init__(
        self,
        lexicon_path: str | Path | None = None,
        mwe_path: str | Path | None = None,
        use_mwe: bool = True,
        tagset: USASTagset | None = None,
        wordnet: WordNetSemantics | None = None,
    ) -> None:
        self.lexicon_path = (
            Path(lexicon_path) if lexicon_path else RESOURCE_ROOT / "usas_lexicon_en.tsv"
        )
        self.mwe_path = Path(mwe_path) if mwe_path else RESOURCE_ROOT / "usas_mwe_en.tsv"
        self.use_mwe = use_mwe
        self.tagset = tagset or USASTagset()
        self.wordnet = wordnet or WordNetSemantics()
        self._tagger = None
        self._semantics = None

    @property
    def semantics(self) -> LexicalSemantics:
        if self._semantics is None:
            self._semantics = LexicalSemantics(self.tagset, self.wordnet)
        return self._semantics

    def _build_tagger(self):
        if not self.lexicon_path.exists():
            raise FileNotFoundError(f"USAS lexicon not found: {self.lexicon_path}")
        try:
            from pymusas.lexicon_collection import LexiconCollection, MWELexiconCollection
            from pymusas.pos_mapper import UPOS_TO_USAS_CORE
            from pymusas.rankers.lexicon_entry import ContextualRuleBasedRanker
            from pymusas.taggers.rule_based import RuleBasedTagger
            from pymusas.taggers.rules.mwe import MWERule
            from pymusas.taggers.rules.single_word import SingleWordRule
        except ImportError as exc:
            raise RuntimeError("PyMUSAS is required for semantic tagging.") from exc

        lexicon_with_pos = LexiconCollection.from_tsv(str(self.lexicon_path), include_pos=True)
        lexicon_lemma = LexiconCollection.from_tsv(str(self.lexicon_path), include_pos=False)
        rules = [SingleWordRule(lexicon_with_pos, lexicon_lemma, UPOS_TO_USAS_CORE)]
        if self.use_mwe and self.mwe_path.exists():
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*Curly Braces expressions.*")
                mwe_lexicon = MWELexiconCollection.from_tsv(str(self.mwe_path))
            rules.append(MWERule(mwe_lexicon, UPOS_TO_USAS_CORE))
        ranker = ContextualRuleBasedRanker(
            *ContextualRuleBasedRanker.get_construction_arguments(rules)
        )
        return RuleBasedTagger(
            rules,
            ranker,
            default_punctuation_tags={"PUNCT"},
            default_number_tags={"NUM"},
        )

    @property
    def tagger(self):
        if self._tagger is None:
            self._tagger = self._build_tagger()
        return self._tagger

    def semantize(self, sentences: list[Sentence]) -> list[Sentence]:
        result = list(sentences)
        for sentence in result:
            self.tag_sentence(sentence)
        return result

    def tag_sentence(self, sentence: Sentence) -> Sentence:
        if not sentence.tokens:
            return sentence
        tokens = [
            token.text if token.pos == "PROPN" else token.text.lower() for token in sentence.tokens
        ]
        lemmas = [token.lemma for token in sentence.tokens]
        pos_tags = [token.pos for token in sentence.tokens]
        tagged = self.tagger(tokens, lemmas, pos_tags)
        for token, (tags, _mwe_indexes) in zip(sentence.tokens, tagged, strict=True):
            token.semtags = list(tags)
            token.supersenses = list(self.wordnet.supersenses(token.lemma, token.pos))
            token.animacy = self.wordnet.animacy(token.lemma, token.pos)
            token.concreteness = self.wordnet.concreteness(token.lemma, token.pos)
        return sentence

    def to_lemma_dict(self, sentences: list[Sentence]) -> dict[str, list[str]]:
        """Lossy ``lemma -> unique USAS tags`` view for quick inspection."""
        index: dict[str, set[str]] = {}
        for sentence in sentences:
            for token in sentence:
                if not token.is_punct:
                    index.setdefault(token.lemma, set()).update(token.semtags)
        return {lemma: sorted(tags) for lemma, tags in index.items()}


__all__ = ["Semantizer"]
