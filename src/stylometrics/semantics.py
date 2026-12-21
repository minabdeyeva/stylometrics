"""USAS tag arithmetic and WordNet-backed lexical semantics."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .models import Token

ROOT = Path(__file__).resolve().parent


def _find_resource_root() -> Path:
    for candidate in (Path(__file__).resolve().parent, Path.cwd()):
        resource_dir = candidate / "resources"
        if resource_dir.is_dir():
            return resource_dir
    return ROOT / "resources"


RESOURCE_ROOT = _find_resource_root()

_PERSON_PRONOUNS = {
    "i",
    "me",
    "my",
    "mine",
    "myself",
    "you",
    "your",
    "yours",
    "yourself",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "we",
    "us",
    "our",
    "ours",
    "ourselves",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
    "who",
    "whom",
    "whose",
}
_ANIMATE = {"noun.person", "noun.animal"}
_BODY = {"noun.body"}
_CONCRETE = {
    "noun.artifact",
    "noun.object",
    "noun.substance",
    "noun.food",
    "noun.plant",
    "noun.location",
    "noun.phenomenon",
    "noun.shape",
}
_ABSTRACT = {
    "noun.cognition",
    "noun.feeling",
    "noun.state",
    "noun.attribute",
    "noun.act",
    "noun.communication",
    "noun.event",
    "noun.process",
    "noun.relation",
    "noun.quantity",
    "noun.time",
    "noun.group",
    "noun.possession",
    "noun.motive",
}
_FUNCTION_POS = {"AUX", "DET", "ADP", "CCONJ", "SCONJ", "PART", "PUNCT", "INTJ", "SYM", "X"}

_POSITIVE_FALLBACK = {
    "good",
    "great",
    "love",
    "happy",
    "nice",
    "kind",
    "beautiful",
    "wonderful",
    "perfect",
    "safe",
    "hope",
    "free",
}
_NEGATIVE_FALLBACK = {
    "bad",
    "hate",
    "sad",
    "awful",
    "cruel",
    "terrible",
    "ugly",
    "wrong",
    "danger",
    "fear",
    "sick",
    "pain",
}


@dataclass(frozen=True)
class SemanticAtom:
    code: str
    sign: int = 0
    raw: str = ""

    @property
    def field(self) -> str:
        return self.code[0] if self.code else ""


_SEMTAG_RE = re.compile(r"^([A-Z][0-9]+(?:\.[0-9]+)*)([+-]*)$")


@lru_cache(maxsize=200_000)
def parse_semtags(raw_tags: tuple[str, ...]) -> tuple[SemanticAtom, ...]:
    """Split PyMUSAS compound tags such as ``Q2.1/X3.2-`` into atoms."""
    atoms: list[SemanticAtom] = []
    for raw in raw_tags:
        for part in str(raw).split("/"):
            part = part.strip()
            match = _SEMTAG_RE.match(part)
            if not match:
                continue
            code, signs = match.group(1), match.group(2)
            atoms.append(SemanticAtom(code, signs.count("+") - signs.count("-"), part))
    return tuple(atoms)


class USASTagset:
    """The 232-code USAS hierarchy loaded from ``resources/usas_tagset.json``."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else RESOURCE_ROOT / "usas_tagset.json"
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.fields: dict[str, str] = data["fields"]
        self.codes: dict[str, str] = data["codes"]
        self.parents: dict[str, str | None] = data["parents"]
        self.children: dict[str, list[str]] = data["children"]

    def __contains__(self, code: str) -> bool:
        return code in self.codes

    def name(self, code: str) -> str:
        return self.codes.get(code, "")

    def ancestors(self, code: str) -> list[str]:
        result, current, seen = [], self.parents.get(code), set()
        while current and current not in seen:
            seen.add(current)
            result.append(current)
            current = self.parents.get(current)
        return result

    def is_ancestor(self, ancestor: str, code: str) -> bool:
        return ancestor in self.ancestors(code)

    def distance(self, code_a: str, code_b: str) -> float | None:
        if not code_a or not code_b:
            return None
        if code_a == code_b:
            return 0.0
        if self.is_ancestor(code_a, code_b) or self.is_ancestor(code_b, code_a):
            return 0.2
        if code_a[0] != code_b[0]:
            return 0.8
        parent_a, parent_b = self.parents.get(code_a), self.parents.get(code_b)
        return 0.35 if parent_a is not None and parent_a == parent_b else 0.55

    def distance_many(self, atoms_a, atoms_b):
        best: float | None = None
        best_pair = None
        for atom_a in atoms_a:
            if not atom_a.code or atom_a.code[0] == "Z" or atom_a.code not in self.codes:
                continue
            for atom_b in atoms_b:
                if not atom_b.code or atom_b.code[0] == "Z" or atom_b.code not in self.codes:
                    continue
                distance = self.distance(atom_a.code, atom_b.code)
                if distance is not None and (best is None or distance < best):
                    best, best_pair = distance, (atom_a, atom_b)
        return best, best_pair


def ensure_nltk_data() -> None:
    """Make the project's downloaded NLTK data visible to NLTK."""
    import nltk

    env_path = os.environ.get("STYLOMETRICS_NLTK_DATA")
    candidates: list[Path | None] = [
        Path(env_path) if env_path else None,
        ROOT / "data" / "nltk_data",
        Path.cwd() / "data" / "nltk_data",
        Path.home() / "nltk_data",
    ]
    for candidate in candidates:
        if candidate and candidate.exists() and str(candidate) not in nltk.data.path:
            nltk.data.path.insert(0, str(candidate))


class WordNetSemantics:
    """WordNet supersenses, animacy/concreteness and antonymy helpers."""

    def __init__(self) -> None:
        ensure_nltk_data()
        from nltk.corpus import wordnet as wn

        self.wn = wn
        try:
            wn.ensure_loaded()
            wn.synsets("test")
        except LookupError as exc:
            raise RuntimeError(
                "WordNet data is missing. Download wordnet and omw-1.4 into data/nltk_data."
            ) from exc
        self._pos_map = {
            "NOUN": wn.NOUN,
            "PROPN": wn.NOUN,
            "VERB": wn.VERB,
            "ADJ": wn.ADJ,
            "ADV": wn.ADV,
        }
        self._synsets: dict[tuple[str, str], tuple[Any, ...]] = {}
        self._supersenses: dict[tuple[str, str], tuple[str, ...]] = {}
        self._antonyms: dict[tuple[str, str], bool] = {}
        self._vader = None

    def synsets(self, word: str, pos: str = "") -> tuple[Any, ...]:
        key = (word.lower(), pos)
        if key in self._synsets:
            return self._synsets[key]
        wn_pos = self._pos_map.get(pos)
        tries = [wn_pos] if wn_pos else []
        if wn_pos in (self.wn.ADJ, self.wn.ADV):
            tries.extend([self.wn.ADJ, self.wn.ADV])
        elif wn_pos == self.wn.NOUN:
            tries.append(self.wn.NOUN)
        elif wn_pos == self.wn.VERB:
            tries.append(self.wn.VERB)
        result, seen = [], set()
        for candidate_pos in tries:
            for synset in self.wn.synsets(word.lower(), pos=candidate_pos):
                if synset.name() not in seen:
                    seen.add(synset.name())
                    result.append(synset)
        if not result and not tries:
            for synset in self.wn.synsets(word.lower()):
                if synset.name() not in seen:
                    seen.add(synset.name())
                    result.append(synset)
        self._synsets[key] = tuple(result)
        return self._synsets[key]

    def supersenses(self, word: str, pos: str = "") -> tuple[str, ...]:
        key = (word.lower(), pos)
        if key in self._supersenses:
            return self._supersenses[key]
        names: list[str] = []
        for synset in self.synsets(word, pos)[:8]:
            name = synset.lexname()
            if name not in names:
                names.append(name)
        if not names and word.lower() in _PERSON_PRONOUNS:
            names.append("noun.person")
        self._supersenses[key] = tuple(names)
        return self._supersenses[key]

    @staticmethod
    def _group_of_supersense(name: str) -> str:
        if name == "noun.person":
            return "person"
        if name == "noun.animal":
            return "animal"
        if name == "noun.body":
            return "body"
        if name in _CONCRETE:
            return "concrete"
        if name in _ABSTRACT:
            return "abstract"
        return "unknown"

    def dominant_group(self, word: str, pos: str = "") -> str:
        if pos == "PRON":
            return "person" if word.lower() in _PERSON_PRONOUNS else "unknown"
        if pos in _FUNCTION_POS:
            return "unknown"
        supersenses = self.supersenses(word, pos)[:3]
        groups = [self._group_of_supersense(name) for name in supersenses]
        groups = [group for group in groups if group != "unknown"]
        if not groups:
            return "unknown"
        first = groups[0]
        if first in {"person", "animal", "body"}:
            return first
        if "body" in groups[:2]:
            return "body"
        if "person" in groups[:2]:
            return "person"
        if "animal" in groups[:2]:
            return "animal"
        return first

    def group(self, word: str, pos: str = "") -> str:
        return self.dominant_group(word, pos)

    def animacy(self, word: str, pos: str = "") -> str:
        group = self.dominant_group(word, pos)
        if group in {"person", "animal"}:
            return "animate"
        if group == "body":
            return "body"
        if group == "concrete":
            return "inanimate"
        if group == "abstract":
            return "abstract"
        return "unknown"

    def concreteness(self, word: str, pos: str = "") -> float:
        group = self.dominant_group(word, pos)
        return {"person": 1.0, "animal": 1.0, "body": 0.9, "concrete": 0.95, "abstract": 0.15}.get(
            group, 0.5
        )

    def _antonym_one_way(self, word_a: str, pos_a: str, word_b: str) -> bool:
        target = word_b.lower()
        for synset in self.synsets(word_a, pos_a):
            for lemma in synset.lemmas():
                for antonym in lemma.antonyms():
                    if antonym.name().lower().replace("_", " ") == target:
                        return True
        return False

    def is_antonym(self, word_a: str, word_b: str, pos_a: str = "", pos_b: str = "") -> bool:
        a, b = word_a.lower(), word_b.lower()
        key = tuple(sorted((a, b)))
        if key in self._antonyms:
            return self._antonyms[key]
        result = self._antonym_one_way(a, pos_a, b) or self._antonym_one_way(b, pos_b, a)
        self._antonyms[key] = result
        return result

    def _vader_lexicon(self) -> dict[str, float]:
        if self._vader is None:
            try:
                from nltk.sentiment.vader import SentimentIntensityAnalyzer

                self._vader = SentimentIntensityAnalyzer()
            except Exception:
                self._vader = False
        return self._vader.lexicon if self._vader else {}

    def polarity(self, word: str) -> float:
        word = word.lower()
        lexicon = self._vader_lexicon()
        if word in lexicon:
            return max(-1.0, min(1.0, lexicon[word] / 4.0))
        if word in _POSITIVE_FALLBACK:
            return 0.7
        if word in _NEGATIVE_FALLBACK:
            return -0.7
        return 0.0

    def verb_supersense_family(self, word: str) -> str | None:
        for name in self.supersenses(word, "VERB"):
            if name.startswith("verb."):
                return name
        return None


@dataclass
class DistanceResult:
    score: float
    usas: float | None = None
    supersense: float | None = None
    group_a: str = "unknown"
    group_b: str = "unknown"
    usas_pair: tuple[str, str] | None = None
    evidence: dict[str, Any] | None = None


_FIELD_EXPECTATIONS = {
    "E": "animate",
    "S1.2": "animate",
    "S5": "animate",
    "S7": "animate",
    "X2": "animate",
    "X5": "animate",
    "Q": "animate",
    "G2.1": "animate",
    "G2.2": "animate",
    "B1": "animate",
    "B2": "animate",
    "O4.1": "concrete",
    "O4.2": "concrete",
    "O4.3": "concrete",
    "O4.4": "concrete",
    "O4.5": "concrete",
    "O4.6": "concrete",
    "F": "concrete",
    "X3.1": "concrete",
    "X3.3": "concrete",
    "N3.2": "concrete",
    "N3.3": "concrete",
    "W": "concrete",
    "A5": "any",
    "A11": "any",
    "A13": "any",
    "A12": "any",
    "A15": "any",
    "N5.1": "any",
}


class LexicalSemantics:
    """High-level semantic questions used by the trope rules."""

    def __init__(
        self, tagset: USASTagset | None = None, wordnet: WordNetSemantics | None = None
    ) -> None:
        self.tagset = tagset or USASTagset()
        self.wordnet = wordnet or WordNetSemantics()

    def atoms(self, token: Token):
        return parse_semtags(tuple(token.semtags))

    def content_atoms(self, token: Token):
        return tuple(
            atom
            for atom in self.atoms(token)
            if atom.code and atom.code[0] != "Z" and atom.code in self.tagset
        )

    def fine_group(self, token: Token) -> str:
        group = self.wordnet.dominant_group(token.lemma, token.pos)
        if group in {"unknown", "abstract"}:
            for atom in self.content_atoms(token):
                if atom.field in {"H", "O", "F", "W"}:
                    return "concrete"
                if atom.code.startswith(("M3", "M4", "M5", "M6", "M7", "N3.", "L3")):
                    return "concrete"
        return group

    def is_animate(self, token: Token) -> bool:
        if token.pos == "PRON":
            return token.lower in _PERSON_PRONOUNS
        return self.wordnet.dominant_group(token.lemma, token.pos) in {"person", "animal"}

    def is_body_part(self, token: Token) -> bool:
        return self.wordnet.dominant_group(token.lemma, token.pos) == "body"

    def is_inanimate(self, token: Token) -> bool:
        return self.wordnet.dominant_group(token.lemma, token.pos) == "concrete"

    def is_abstract(self, token: Token) -> bool:
        return self.wordnet.dominant_group(token.lemma, token.pos) == "abstract"

    def is_human_reference(self, token: Token) -> bool:
        return self.is_animate(token) or (self.is_body_part(token) and token.text.endswith("s"))

    def _supersense_distance(self, group_a: str, group_b: str) -> float | None:
        if group_a == "unknown" or group_b == "unknown":
            return None
        if group_a == group_b:
            return 0.1 if group_a in {"person", "animal", "body"} else 0.3
        pair = {group_a, group_b}
        if pair == {"person", "animal"}:
            return 0.65
        if pair == {"person", "body"}:
            return 0.25
        if pair == {"animal", "body"}:
            return 0.45
        if pair == {"concrete", "body"}:
            return 0.6
        if pair == {"person", "concrete"}:
            return 0.8
        if pair == {"animal", "concrete"}:
            return 0.75
        if pair == {"abstract", "concrete"}:
            return 0.9
        if pair == {"abstract", "body"}:
            return 0.85
        if pair in ({"person", "abstract"}, {"animal", "abstract"}):
            return 0.7
        return 0.6

    def distance(self, token_a: Token, token_b: Token) -> DistanceResult:
        atoms_a, atoms_b = self.content_atoms(token_a), self.content_atoms(token_b)
        usas, pair = self.tagset.distance_many(atoms_a, atoms_b)
        group_a, group_b = self.fine_group(token_a), self.fine_group(token_b)
        supersense = self._supersense_distance(group_a, group_b)
        components = []
        if usas is not None:
            components.append((0.55, usas))
        if supersense is not None:
            components.append((0.45, supersense))
        score = (
            sum(weight * value for weight, value in components)
            / sum(weight for weight, _ in components)
            if components
            else 0.0
        )
        return DistanceResult(
            score=score,
            usas=usas,
            supersense=supersense,
            group_a=group_a,
            group_b=group_b,
            usas_pair=(pair[0].code, pair[1].code) if pair else None,
            evidence={
                "usas_a": [atom.code for atom in atoms_a][:4],
                "usas_b": [atom.code for atom in atoms_b][:4],
                "group_a": group_a,
                "group_b": group_b,
            },
        )

    def adjective_expectation(self, token: Token) -> tuple[str, str]:
        for atom in self.content_atoms(token):
            for prefix in sorted(_FIELD_EXPECTATIONS, key=len, reverse=True):
                if atom.code == prefix or atom.code.startswith(prefix + "."):
                    return _FIELD_EXPECTATIONS[
                        prefix
                    ], f"USAS {atom.code} ({self.tagset.name(atom.code)})"
        if token.pos == "ADJ":
            for name in self.wordnet.supersenses(token.lemma, "ADJ"):
                if name == "adj.pert":
                    return "concrete", "relational adjective"
        return "unknown", "no semantic field"

    def human_verb_score(self, token: Token, human_verbs: set[str]) -> tuple[float, str]:
        lemma = token.lemma.lower()
        if lemma in human_verbs:
            return 1.0, "curated human predicate"
        family = self.wordnet.verb_supersense_family(lemma)
        if family in {"verb.communication", "verb.cognition", "verb.emotion", "verb.social"}:
            return 0.55, f"WordNet {family}"
        return 0.0, ""

    def is_negated(self, sentence, token: Token) -> bool:
        for child in sentence.children(token.i):
            if child.dep == "neg" or child.lower in {"not", "never", "no"}:
                return True
        head = sentence.head(token.i)
        if head is not None:
            for sibling in sentence.children(head.i):
                if sibling.dep == "neg" and abs(sibling.i - token.i) <= 3:
                    return True
        for other in sentence.tokens[max(0, token.i - 3) : token.i]:
            if other.lower in {"not", "never", "no", "without"}:
                return True
        return False


__all__ = [
    "SemanticAtom",
    "parse_semtags",
    "USASTagset",
    "WordNetSemantics",
    "LexicalSemantics",
    "DistanceResult",
    "ensure_nltk_data",
    "RESOURCE_ROOT",
]
