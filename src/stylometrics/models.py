"""Core data model shared by all pipeline stages.

A trope is a property of a *span in context*, not of a single word.  These
dataclasses keep token order, dependency links, character offsets and semantic
annotations together so later rules can work on spans instead of bags of words.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_NP_DEPS = {
    "det",
    "amod",
    "compound",
    "nummod",
    "poss",
    "case",
    "quantmod",
    "neg",
    "conj",
    "cc",
    "advmod",
}
_CLAUSAL_DEPS = {"relcl", "advcl", "ccomp", "xcomp", "acl", "parataxis", "csubj"}


@dataclass
class Token:
    i: int
    text: str
    lemma: str
    pos: str
    tag: str = ""
    dep: str = ""
    head: int = -1
    morph: dict[str, str] = field(default_factory=dict)
    char_start: int = 0
    char_end: int = 0
    is_stop: bool = False
    semtags: list[str] = field(default_factory=list)
    supersenses: list[str] = field(default_factory=list)
    animacy: str = "unknown"  # person | animal | body | concrete | abstract | unknown
    concreteness: float = 0.5

    @property
    def lower(self) -> str:
        return self.text.lower()

    @property
    def is_content(self) -> bool:
        return self.pos in {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}

    @property
    def is_nominal(self) -> bool:
        return self.pos in {"NOUN", "PROPN", "PRON", "NUM"}

    @property
    def is_punct(self) -> bool:
        return self.pos == "PUNCT" or self.text in {"“", "”", "«", "»", "'", '"'}

    def to_dict(self) -> dict[str, Any]:
        return {
            "i": self.i,
            "text": self.text,
            "lemma": self.lemma,
            "pos": self.pos,
            "tag": self.tag,
            "dep": self.dep,
            "head": self.head,
            "morph": self.morph,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "semtags": self.semtags,
            "supersenses": self.supersenses,
            "animacy": self.animacy,
            "concreteness": self.concreteness,
        }


@dataclass
class Sentence:
    id: int
    text: str
    tokens: list[Token]
    paragraph: int = 0
    chapter: str | None = None

    def __post_init__(self) -> None:
        for expected, token in enumerate(self.tokens):
            if token.i != expected:
                raise ValueError(f"Sentence {self.id}: token index {token.i} != {expected}")

    def __len__(self) -> int:
        return len(self.tokens)

    def __iter__(self):
        return iter(self.tokens)

    def __getitem__(self, index: int) -> Token:
        return self.tokens[index]

    def head(self, i: int) -> Token | None:
        head = self.tokens[i].head
        if head < 0 or head == i or head >= len(self.tokens):
            return None
        return self.tokens[head]

    def children(self, i: int, dep: str | None = None) -> list[Token]:
        result = [t for t in self.tokens if t.head == i and t.i != i]
        if dep is not None:
            result = [t for t in result if t.dep == dep]
        return result

    def child(self, i: int, dep: str) -> Token | None:
        for token in self.tokens:
            if token.head == i and token.i != i and token.dep == dep:
                return token
        return None

    def subtree(self, i: int) -> list[int]:
        seen: set[int] = set()
        stack = [i]
        while stack:
            current = stack.pop()
            if current in seen or current < 0 or current >= len(self.tokens):
                continue
            seen.add(current)
            stack.extend(t.i for t in self.tokens if t.head == current and t.i != current)
        return sorted(seen)

    def np_tokens(self, i: int) -> list[int]:
        """Token ids of the noun phrase headed by token ``i``."""
        seen: set[int] = {i}
        stack = [i]
        while stack:
            current = stack.pop()
            for child in self.children(current):
                if child.i in seen or child.dep in _CLAUSAL_DEPS:
                    continue
                if child.dep in _NP_DEPS or child.dep in {"prep", "pobj"}:
                    seen.add(child.i)
                    stack.append(child.i)
        return sorted(seen)

    def span_text(self, token_ids) -> str:
        ids = [i for i in token_ids if 0 <= i < len(self.tokens)]
        if not ids:
            return ""
        start = min(self.tokens[i].char_start for i in ids)
        end = max(self.tokens[i].char_end for i in ids)
        return self.text[start:end].strip()

    def to_dict(self, include_tokens: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "text": self.text,
            "paragraph": self.paragraph,
            "chapter": self.chapter,
        }
        if include_tokens:
            data["tokens"] = [token.to_dict() for token in self.tokens]
        return data


@dataclass
class Document:
    sentences: list[Sentence]
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.sentences)

    def __iter__(self):
        return iter(self.sentences)

    @property
    def token_count(self) -> int:
        return sum(len(sentence) for sentence in self.sentences)

    def to_dict(self, include_tokens: bool = True) -> dict[str, Any]:
        return {
            "source": self.source,
            "meta": self.meta,
            "stats": {"sentences": len(self.sentences), "tokens": self.token_count},
            "sentences": [s.to_dict(include_tokens=include_tokens) for s in self.sentences],
        }


@dataclass
class TropeMatch:
    trope: str
    rule_id: str
    sentence_id: int
    token_ids: list[int]
    text: str
    head_id: int
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)
    explanation: str = ""
    sentence_text: str = ""
    char_start: int = 0
    char_end: int = 0

    def to_dict(self, include_sentence_text: bool = False) -> dict[str, Any]:
        data = {
            "trope": self.trope,
            "rule": self.rule_id,
            "sentence_id": self.sentence_id,
            "token_ids": self.token_ids,
            "text": self.text,
            "head_id": self.head_id,
            "confidence": round(float(self.confidence), 3),
            "evidence": self.evidence,
            "explanation": self.explanation,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }
        if include_sentence_text:
            data["sentence_text"] = self.sentence_text
        return data


@dataclass
class TropeReport:
    matches: list[TropeMatch]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def tropes(self) -> dict[str, list[TropeMatch]]:
        grouped: dict[str, list[TropeMatch]] = {}
        for match in self.matches:
            grouped.setdefault(match.trope, []).append(match)
        return grouped

    @property
    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for match in self.matches:
            counts[match.trope] = counts.get(match.trope, 0) + 1
        return dict(sorted(counts.items()))

    def filter(self, trope: str | None = None, min_confidence: float = 0.0) -> list[TropeMatch]:
        return sorted(
            [
                m
                for m in self.matches
                if m.confidence >= min_confidence and (trope is None or m.trope == trope)
            ],
            key=lambda m: (m.sentence_id, m.char_start, -m.confidence),
        )

    def to_dict(
        self, include_flat: bool = True, include_sentence_text: bool = False
    ) -> dict[str, Any]:
        grouped = {
            trope: [
                m.to_dict(include_sentence_text)
                for m in sorted(items, key=lambda m: (m.sentence_id, m.char_start))
            ]
            for trope, items in sorted(self.tropes.items())
        }
        data: dict[str, Any] = {
            "meta": self.meta,
            "summary": {"total_matches": len(self.matches), "by_trope": self.counts},
            "tropes": grouped,
        }
        if include_flat:
            data["matches"] = [
                m.to_dict(include_sentence_text)
                for m in sorted(self.matches, key=lambda m: (m.sentence_id, m.char_start, m.trope))
            ]
        return data


__all__ = ["Token", "Sentence", "Document", "TropeMatch", "TropeReport"]
