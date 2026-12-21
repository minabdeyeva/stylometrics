"""Rule-based trope detection.

The Stylomizer consumes parsed, semantically annotated sentences and returns
``TropeMatch`` spans with confidence, the rule that fired and a short
explanation.  Rules are intentionally small, explicit tests over dependency
spans; the kept ``RULES.md`` lists them.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import yaml

from .models import Document, Sentence, Token, TropeMatch, TropeReport
from .semantics import RESOURCE_ROOT, LexicalSemantics

ROOT = __import__("pathlib").Path(__file__).resolve().parent
logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS = {
    "simile": 0.55,
    "metaphor": 0.55,
    "personification": 0.60,
    "hyperbole": 0.55,
    "oxymoron": 0.65,
    "litotes": 0.55,
    "metonymy": 0.65,
    "irony": 0.55,
}
DEFAULT_ENABLED = {
    "simile",
    "metaphor",
    "personification",
    "hyperbole",
    "oxymoron",
    "litotes",
    "metonymy",
}

_ATTRIBUTE_NOUNS = {
    "edge",
    "note",
    "hint",
    "trace",
    "touch",
    "quality",
    "air",
    "aura",
    "energy",
    "tension",
    "atmosphere",
    "mood",
    "presence",
    "look",
    "expression",
    "tone",
    "sound",
    "noise",
    "click",
    "laugh",
    "laughter",
    "smile",
    "grin",
    "sigh",
    "cry",
    "scream",
    "shout",
    "whisper",
    "voice",
    "words",
    "music",
    "melody",
    "rhythm",
    "beat",
    "gesture",
    "movement",
    "step",
    "dance",
    "busyness",
    "happiness",
    "sadness",
    "loneliness",
    "anger",
    "fear",
    "joy",
    "grief",
    "hope",
    "despair",
    "love",
    "hate",
    "desire",
    "passion",
    "emotion",
    "feeling",
    "sense",
    "curve",
    "curves",
    "figure",
    "shape",
    "body",
    "face",
    "hair",
    "skin",
    "eyes",
    "lips",
    "hands",
}
_GENERIC = {
    "thing",
    "something",
    "anything",
    "nothing",
    "one",
    "ones",
    "person",
    "people",
    "sort",
    "kind",
    "type",
    "way",
}
_PERSON_WORDS = {
    "i",
    "me",
    "my",
    "mine",
    "you",
    "your",
    "yours",
    "he",
    "him",
    "his",
    "she",
    "her",
    "hers",
    "we",
    "us",
    "our",
    "ours",
    "they",
    "them",
    "their",
    "theirs",
    "someone",
    "anyone",
    "everyone",
    "nobody",
    "person",
    "people",
    "couple",
    "couples",
    "police",
    "group",
    "team",
    "family",
    "crowd",
    "audience",
    "committee",
    "government",
    "company",
    "staff",
    "crew",
    "public",
    "man",
    "woman",
    "child",
    "children",
}
_CAUSATIVE_VERBS = {
    "wake",
    "remind",
    "surprise",
    "frighten",
    "scare",
    "annoy",
    "amuse",
    "bore",
    "interest",
    "comfort",
    "hurt",
    "please",
    "anger",
    "upset",
    "calm",
    "soothe",
    "move",
    "touch",
    "shock",
    "stun",
    "confuse",
    "convince",
    "persuade",
    "teach",
    "show",
    "tell",
    "warn",
    "alert",
}
_ANTHROPOMORPHIC_VERBS = {
    "laugh",
    "giggle",
    "chuckle",
    "smile",
    "grin",
    "frown",
    "scowl",
    "pout",
    "weep",
    "sob",
    "cry",
    "mock",
    "tease",
    "pray",
    "promise",
    "lie",
    "confess",
    "apologize",
    "forgive",
    "betray",
    "marry",
    "dance",
    "sing",
    "boast",
    "complain",
    "argue",
    "thank",
    "greet",
    "welcome",
    "seduce",
    "comfort",
    "punish",
    "reward",
    "judge",
    "obey",
    "command",
    "serve",
    "protect",
}
_SENSORY_ADJECTIVES = {
    "bitter",
    "sweet",
    "sour",
    "salty",
    "spicy",
    "hot",
    "cold",
    "warm",
    "cool",
    "icy",
    "fiery",
    "sharp",
    "soft",
    "hard",
    "rough",
    "smooth",
    "bright",
    "dark",
    "loud",
    "quiet",
    "heavy",
    "light",
}
_SENSORY_NOUNS = {
    "smell",
    "taste",
    "tang",
    "flavour",
    "flavor",
    "aroma",
    "scent",
    "pain",
    "ache",
    "sting",
    "burn",
    "chill",
    "heat",
    "cold",
    "warmth",
    "light",
    "sound",
    "noise",
    "touch",
    "texture",
    "colour",
    "color",
    "brightness",
    "darkness",
    "sight",
    "vision",
    "hearing",
    "tapping",
    "tap",
    "knock",
    "bang",
    "thud",
    "creak",
    "rustle",
    "hum",
    "buzz",
    "ring",
    "click",
}
_TIME_MEASURE = {
    "minute",
    "hour",
    "day",
    "week",
    "month",
    "year",
    "decade",
    "century",
    "second",
    "moment",
    "morning",
    "evening",
    "night",
    "summer",
    "winter",
    "spring",
    "autumn",
    "fall",
    "time",
    "age",
    "thirties",
    "forties",
    "fifties",
    "sixties",
    "seventies",
    "eighties",
    "nineties",
}
_MEASURE_NOUNS = {
    "inch",
    "foot",
    "yard",
    "mile",
    "metre",
    "meter",
    "centimetre",
    "centimeter",
    "second",
    "minute",
    "hour",
    "day",
    "week",
    "month",
    "year",
    "percent",
    "half",
    "quarter",
    "dozen",
    "hundred",
    "thousand",
}
_RELATIONAL = {
    "couple",
    "pair",
    "group",
    "team",
    "family",
    "class",
    "category",
    "community",
    "crowd",
    "audience",
    "public",
    "people",
    "person",
    "man",
    "woman",
    "child",
    "set",
    "collection",
    "kind",
    "sort",
    "type",
    "partnership",
    "relationship",
    "marriage",
    "friendship",
    "alliance",
    "beginning",
    "end",
    "start",
    "middle",
    "centre",
    "center",
    "reason",
    "name",
    "part",
    "rest",
    "point",
    "issue",
    "question",
    "answer",
    "result",
    "effect",
    "cause",
    "sign",
    "proof",
    "example",
    "case",
    "match",
}
_REPRESENTATION = {
    "picture",
    "photo",
    "photograph",
    "image",
    "shot",
    "portrait",
    "painting",
    "drawing",
    "sketch",
    "film",
    "movie",
    "video",
}
_EVALUATIVE = {
    "shit",
    "idiot",
    "fool",
    "jerk",
    "bastard",
    "bitch",
    "genius",
    "joke",
    "mess",
    "disaster",
    "failure",
    "success",
    "cipher",
}
_LITERAL_ADJECTIVES = {
    "little",
    "small",
    "big",
    "large",
    "huge",
    "tiny",
    "enormous",
    "giant",
    "narrow",
    "wide",
    "long",
    "short",
    "high",
    "low",
    "deep",
    "shallow",
    "thick",
    "thin",
    "young",
    "old",
    "new",
    "ancient",
    "modern",
    "early",
    "late",
    "first",
    "last",
    "next",
    "previous",
    "same",
    "other",
    "whole",
    "entire",
    "half",
    "double",
    "single",
    "only",
    "main",
    "former",
}
_NOMINAL_ADJECTIVES = {
    "patient",
    "student",
    "doctor",
    "police",
    "government",
    "company",
    "client",
    "customer",
    "user",
    "human",
    "male",
    "female",
    "adult",
    "public",
    "private",
}
_COLLECTIVE_SOURCES = {
    "sea",
    "ocean",
    "storm",
    "wave",
    "tide",
    "flood",
    "river",
    "stream",
    "mountain",
    "forest",
    "jungle",
    "desert",
    "crowd",
    "army",
    "wall",
}
_TARGET_NOUNS = {
    "face",
    "voice",
    "eye",
    "hand",
    "heart",
    "tear",
    "shadow",
    "memory",
    "dream",
    "secret",
    "lie",
    "truth",
    "fear",
    "anger",
    "grief",
    "joy",
    "pain",
    "hope",
    "love",
    "hate",
    "silence",
    "noise",
    "light",
    "darkness",
    "time",
    "thought",
    "idea",
    "word",
    "story",
    "work",
    "protest",
    "panic",
    "sunshine",
    "sorrow",
    "regret",
    "guilt",
    "shame",
    "pride",
    "desire",
    "longing",
    "loneliness",
    "despair",
    "anxiety",
    "fury",
    "rage",
}
_EXPLETIVES = {
    "it",
    "this",
    "that",
    "there",
    "what",
    "which",
    "something",
    "anything",
    "everything",
    "nothing",
    "all",
    "none",
    "some",
    "any",
    "each",
    "both",
    "few",
    "many",
    "most",
    "one",
}
_CLASSIFICATION = {
    "kind",
    "sort",
    "type",
    "part",
    "piece",
    "bit",
    "lot",
    "number",
    "group",
    "member",
    "example",
    "instance",
    "case",
    "form",
    "way",
    "thing",
    "one",
}
_HUMAN_PRODUCTS = {
    "decision",
    "choice",
    "idea",
    "plan",
    "thought",
    "question",
    "answer",
    "argument",
    "reason",
    "policy",
    "strategy",
    "move",
    "step",
    "approach",
    "method",
    "solution",
    "judgment",
    "opinion",
    "belief",
    "hope",
    "dream",
    "wish",
    "memory",
    "story",
    "theory",
    "rule",
    "law",
    "system",
}


def _clamp(value: float) -> float:
    return max(0.01, min(0.99, value))


def _lexeme_in(token: Token, values: set[str]) -> bool:
    return token.lemma.lower() in values or token.lower in values


def _lexeme_value(token: Token, values: dict[str, float]) -> float:
    return max(values.get(token.lemma.lower(), 0.0), values.get(token.lower, 0.0))


def _is_adjectival(token: Token) -> bool:
    return token.pos == "ADJ" or (token.pos == "VERB" and token.tag in {"VBG", "VBN"})


def _finite_verb(token: Token) -> bool:
    if token.pos not in {"VERB", "AUX"}:
        return False
    return token.morph.get("VerbForm") == "Fin" or token.tag in {"VB", "VBD", "VBP", "VBZ"}


def _subjects(sentence: Sentence, head_id: int) -> list[Token]:
    return [
        child
        for child in sentence.children(head_id)
        if child.dep in {"nsubj", "nsubjpass", "csubj"}
    ]


def _subject(sentence: Sentence, head_id: int) -> Token | None:
    found = _subjects(sentence, head_id)
    return found[0] if found else None


def _objects(sentence: Sentence, head_id: int) -> list[Token]:
    return [
        child
        for child in sentence.children(head_id)
        if child.dep in {"dobj", "obj", "iobj", "dative"}
    ]


def _object(sentence: Sentence, head_id: int) -> Token | None:
    found = _objects(sentence, head_id)
    return found[0] if found else None


def _first_person(sentence: Sentence) -> bool:
    return any(
        t.lower in {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"}
        for t in sentence
    )


def _second_person(sentence: Sentence) -> bool:
    return any(t.lower in {"you", "your", "yours", "yourself", "yourselves"} for t in sentence)


def _phrase_token_ids(sentence: Sentence, phrase: str) -> list[int]:
    words = re.findall(r"[a-z0-9']+", phrase.lower().replace("’", "'"))
    if not words:
        return []
    tokens = [t for t in sentence if t.pos != "PUNCT" and t.text not in {"-", "—", "–"}]
    lowered = [t.text.lower().replace("’", "'") for t in tokens]
    for start in range(0, len(tokens) - len(words) + 1):
        if lowered[start : start + len(words)] == words:
            return [t.i for t in tokens[start : start + len(words)]]
    return []


def _phrase_match(sentence: Sentence, phrases: list[str]) -> tuple[str, list[int]] | None:
    for phrase in phrases:
        ids = _phrase_token_ids(sentence, phrase)
        if ids:
            return phrase, ids
    return None


def _phrase_present(text: str, phrases: list[str]) -> str | None:
    normalized = re.sub(r"[^\w\s']", " ", text.lower().replace("’", "'"))
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for phrase in phrases:
        if re.search(r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)", normalized):
            return phrase
    return None


@dataclass
class Lexicons:
    simile_excluded: set[str]
    simile_figurative: set[str]
    simile_cliches: list[str]
    comparison_verbs: set[str]
    sensory_adj: set[str]
    transferred_adj: set[str]
    source_nouns: set[str]
    physical_verbs: set[str]
    light_objects: set[str]
    figurative_predicates: set[str]
    metaphor_cliches: list[str]
    human_verbs: set[str]
    human_adj: set[str]
    person_adj: set[str]
    institution_subjects: list[str]
    expressive_nouns: set[str]
    time_nouns: set[str]
    hyper_number_words: set[str]
    hyper_number_nouns: set[str]
    intensifiers: set[str]
    absolute_adj: set[str]
    extreme_adj: dict[str, float]
    embodied: set[str]
    idioms: list[str]
    quantifiers: set[str]
    oxymoron_pairs: set[frozenset[str]]
    oxymoron_single: set[str]
    litotes_phrases: list[str]
    litotes_negative: set[str]
    metonymy_institutions: list[str]
    metonomy_comm: set[str]
    metonomy_finance: set[str]
    metonomy_emotion: set[str]
    metonomy_motion: set[str]
    substance_nouns: set[str]
    consumption_verbs: set[str]
    irony_positive: set[str]
    irony_negative: list[str]


def _load_lexicons(path=None) -> Lexicons:
    from pathlib import Path

    source = Path(path) if path else RESOURCE_ROOT / "lexicons.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    get = lambda section, key: data.get(section, {}).get(key, [])  # noqa: E731
    words = lambda section, key: {str(x).lower() for x in get(section, key)}  # noqa: E731
    phrases = lambda section, key: [str(x).lower() for x in get(section, key)]  # noqa: E731
    pairs = [
        tuple(str(x).lower() for x in pair) for pair in get("oxymoron", "pairs") if len(pair) == 2
    ]
    return Lexicons(
        simile_excluded=words("simile", "excluded_objects"),
        simile_figurative=words("simile", "figurative_nouns"),
        simile_cliches=phrases("simile", "cliches"),
        comparison_verbs=words("simile", "comparison_verbs"),
        sensory_adj=words("metaphor", "sensory_adjectives"),
        transferred_adj=words("metaphor", "transferred_adjectives"),
        source_nouns=words("metaphor", "source_nouns"),
        physical_verbs=words("metaphor", "physical_verbs"),
        light_objects=words("metaphor", "light_verb_objects"),
        figurative_predicates=words("metaphor", "figurative_predicates"),
        metaphor_cliches=phrases("metaphor", "cliches"),
        human_verbs=words("personification", "human_verbs"),
        human_adj=words("personification", "human_adjectives"),
        person_adj=words("personification", "personification_adjectives"),
        institution_subjects=phrases("personification", "institution_subjects"),
        expressive_nouns=words("personification", "expressive_nouns"),
        time_nouns=words("personification", "time_nouns"),
        hyper_number_words=words("hyperbole", "number_words"),
        hyper_number_nouns=words("hyperbole", "number_nouns"),
        intensifiers=words("hyperbole", "intensifiers"),
        absolute_adj=words("hyperbole", "absolute_adjectives"),
        extreme_adj={
            str(k).lower(): float(v)
            for k, v in data.get("hyperbole", {}).get("extreme_adjectives", {}).items()
        },
        embodied=words("hyperbole", "embodied_words"),
        idioms=phrases("hyperbole", "idioms"),
        quantifiers=words("hyperbole", "quantifiers"),
        oxymoron_pairs={frozenset(pair) for pair in pairs},
        oxymoron_single=words("oxymoron", "single_words"),
        litotes_phrases=phrases("litotes", "phrases"),
        litotes_negative=words("litotes", "negative_adjectives"),
        metonymy_institutions=phrases("metonymy", "institutions"),
        metonomy_comm=words("metonymy", "communication_verbs"),
        metonomy_finance=words("metonymy", "finance_verbs"),
        metonomy_emotion=words("metonymy", "emotion_verbs"),
        metonomy_motion=words("metonymy", "motion_verbs"),
        substance_nouns=words("metonymy", "substance_nouns"),
        consumption_verbs=words("metonymy", "consumption_verbs"),
        irony_positive=words("irony", "positive_words"),
        irony_negative=phrases("irony", "negative_cues"),
    )


@dataclass
class StylomizerConfig:
    enabled_tropes: set[str] = field(default_factory=lambda: set(DEFAULT_ENABLED))
    thresholds: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    include_experimental: bool = False
    metaphor_include_personification: bool = False
    max_per_trope_per_sentence: int = 3
    dedupe_jaccard: float = 0.75
    dedupe_containment: float = 0.80

    def is_enabled(self, trope: str) -> bool:
        if trope == "irony" and not self.include_experimental:
            return False
        return trope in self.enabled_tropes

    def threshold(self, trope: str) -> float:
        return float(self.thresholds.get(trope, 0.5))


# ---------------------------------------------------------------------------
# Match construction
# ---------------------------------------------------------------------------
def _make_match(
    rule_id: str,
    trope: str,
    sentence: Sentence,
    head_id: int,
    token_ids: Iterable[int],
    confidence: float,
    evidence: dict[str, Any],
    explanation: str,
) -> TropeMatch:
    ids = sorted({i for i in token_ids if 0 <= i < len(sentence)})
    if not ids:
        ids = [head_id]
    return TropeMatch(
        trope=trope,
        rule_id=rule_id,
        sentence_id=sentence.id,
        token_ids=ids,
        text=sentence.span_text(ids),
        head_id=head_id,
        confidence=_clamp(confidence),
        evidence={k: v for k, v in evidence.items() if v is not None},
        explanation=explanation,
        sentence_text=sentence.text,
        char_start=min(sentence.tokens[i].char_start for i in ids),
        char_end=max(sentence.tokens[i].char_end for i in ids),
    )


# ---------------------------------------------------------------------------
# Simile
# ---------------------------------------------------------------------------
def _comparison_left(sentence: Sentence, marker: Token) -> Token | None:
    head = sentence.head(marker.i)
    if head is None:
        return None
    if head.pos in {"VERB", "AUX"}:
        found = _subject(sentence, head.i)
        if found is not None:
            return found
        objs = _objects(sentence, head.i)
        if objs:
            return objs[0]
        if head.dep in {"acl", "advcl", "relcl"}:
            anchor = sentence.head(head.i)
            if anchor is not None and anchor.pos in {"NOUN", "PROPN"}:
                return anchor
        return head if head.i <= 1 else None
    if head.pos == "ADJ":
        if head.dep in {"acomp", "attr"}:
            governor = sentence.head(head.i)
            if governor is not None:
                return _subject(sentence, governor.i) or governor
        if head.dep == "amod":
            return sentence.head(head.i)
        return head
    if head.pos in {"NOUN", "PROPN"}:
        return head
    return None


def _rule_simile_like(sentence, ctx):
    for marker in sentence:
        if marker.lower != "like" or marker.pos not in {"ADP", "SCONJ"} or marker.dep != "prep":
            continue
        if marker.i > 0 and sentence[marker.i - 1].lower == "such":
            continue
        if any(child.dep == "ccomp" for child in sentence.children(marker.i)):
            continue
        obj = sentence.child(marker.i, "pobj")
        if (
            obj is None
            or obj.pos not in {"NOUN", "PROPN"}
            or obj.lower in ctx.lexicons.simile_excluded
        ):
            continue
        left = _comparison_left(sentence, marker)
        if left is None:
            continue
        distance = ctx.semantics.distance(left, obj)
        confidence = 0.52 + 0.25 * distance.score
        if distance.score >= 0.55:
            confidence += 0.05
        head = sentence.head(marker.i)
        if head is not None and head.lemma.lower() in ctx.lexicons.comparison_verbs:
            confidence += 0.05
        if left.lower in {"it", "this", "that", "there"}:
            confidence -= 0.08
        previous = sentence[marker.i - 1] if marker.i > 0 else None
        if previous is not None and previous.lower in {"much", "very"}:
            confidence -= 0.20
        if left.lemma.lower() in {"number", "lot", "one", "thing"}:
            confidence -= 0.15
        if obj.lemma.lower() in ctx.lexicons.time_nouns:
            confidence -= 0.20
        if obj.lemma.lower() in ctx.lexicons.simile_figurative:
            confidence += 0.20
        cliche = _phrase_present(sentence.text, ctx.lexicons.simile_cliches)
        if cliche:
            confidence -= 0.05
        ids = sorted({marker.i, *sentence.np_tokens(obj.i)})
        yield _make_match(
            "simile.like_np",
            "simile",
            sentence,
            obj.i,
            ids,
            confidence,
            {
                "marker": marker.text,
                "left": sentence.span_text(sentence.np_tokens(left.i)),
                "right": sentence.span_text(sentence.np_tokens(obj.i)),
                "domain_distance": round(distance.score, 3),
                "groups": [distance.group_a, distance.group_b],
                "cliche": cliche,
            },
            f"'{marker.text}' compares {sentence.span_text(sentence.np_tokens(left.i))} "
            f"({distance.group_a}) with {sentence.span_text(sentence.np_tokens(obj.i))} "
            f"({distance.group_b}); domain distance {distance.score:.2f}.",
        )


def _rule_simile_as_as(sentence, ctx):
    excluded = {
        "long",
        "far",
        "soon",
        "well",
        "much",
        "many",
        "little",
        "few",
        "early",
        "late",
        "often",
        "good",
    }
    for marker in sentence:
        if marker.lower != "as" or marker.dep != "prep":
            continue
        adjective = sentence.head(marker.i)
        if adjective is None or adjective.pos != "ADJ" or adjective.lemma.lower() in excluded:
            continue
        if not any(
            child.lower == "as" and child.dep == "advmod"
            for child in sentence.children(adjective.i)
        ):
            continue
        obj = sentence.child(marker.i, "pobj")
        if obj is None or obj.pos not in {"NOUN", "PROPN"}:
            continue
        left = _comparison_left(sentence, marker) or adjective
        distance = ctx.semantics.distance(left, obj)
        confidence = 0.58 + 0.18 * distance.score + (0.04 if distance.score >= 0.55 else 0.0)
        cliche = _phrase_present(sentence.text, ctx.lexicons.simile_cliches)
        if cliche:
            confidence -= 0.04
        ids = sorted({marker.i, adjective.i, *sentence.np_tokens(obj.i)})
        yield _make_match(
            "simile.as_as",
            "simile",
            sentence,
            obj.i,
            ids,
            confidence,
            {
                "marker": "as...as",
                "adjective": adjective.lemma,
                "right": sentence.span_text(sentence.np_tokens(obj.i)),
                "domain_distance": round(distance.score, 3),
                "cliche": cliche,
            },
            f"Explicit degree comparison 'as {adjective.text} as "
            f"{sentence.span_text(sentence.np_tokens(obj.i))}' "
            f"(domain distance {distance.score:.2f}).",
        )


def _rule_simile_as_if(sentence, ctx):
    for marker in sentence:
        if marker.lower != "as" or marker.dep != "mark":
            continue
        if marker.i + 1 >= len(sentence):
            continue
        follower = sentence[marker.i + 1]
        if follower.lower not in {"if", "though"}:
            continue
        clause_head = sentence.head(marker.i)
        if clause_head is None:
            continue
        main_head = sentence.head(clause_head.i)
        if main_head is None or main_head.lemma.lower() not in {
            "look",
            "sound",
            "seem",
            "appear",
            "feel",
            "taste",
            "smell",
        }:
            continue
        left = _subject(sentence, main_head.i) or _subject(sentence, clause_head.i)
        clause_ids = sentence.subtree(clause_head.i)
        has_image = any(
            sentence.tokens[i].pos in {"NOUN", "PROPN"}
            and ctx.semantics.fine_group(sentence.tokens[i]) in {"concrete", "body"}
            for i in clause_ids
        )
        if not has_image and main_head.lemma.lower() != "look":
            continue
        ids = sorted({marker.i, follower.i, *clause_ids})
        confidence = 0.60 + (
            0.05
            if main_head.lemma.lower() in {"look", "sound", "feel", "seem", "taste", "smell"}
            else 0.0
        )
        if left is not None:
            confidence += 0.02
        yield _make_match(
            "simile.as_if",
            "simile",
            sentence,
            clause_head.i,
            ids,
            confidence,
            {
                "marker": f"{marker.text} {follower.text}",
                "left": sentence.span_text(sentence.np_tokens(left.i)) if left else None,
                "clause": sentence.span_text(clause_ids),
            },
            "Hypothetical comparison introduced by 'as if/though'; the clause presents an imagined scene.",
        )


# ---------------------------------------------------------------------------
# Metaphor
# ---------------------------------------------------------------------------
def _rule_metaphor_copular(sentence, ctx):
    for copula in sentence:
        if copula.lemma.lower() not in {"be", "seem", "become", "remain"} or copula.pos not in {
            "VERB",
            "AUX",
        }:
            continue
        subj = _subject(sentence, copula.i)
        attr = sentence.child(copula.i, "attr")
        if subj is None or attr is None:
            continue
        if subj.lower in _EXPLETIVES or attr.lower in _EXPLETIVES:
            continue
        if subj.pos not in {"NOUN", "PROPN", "PRON"} or attr.pos not in {"NOUN", "PROPN"}:
            continue
        if attr.pos == "PROPN" or attr.text.lower().endswith("'s"):
            continue
        if attr.pos == "NUM" or attr.tag == "CD":
            continue
        if attr.lemma.lower() in ctx.lexicons.expressive_nouns:
            continue
        if subj.pos == "PRON" and attr.tag == "NNS":
            continue
        if any(child.dep in {"poss", "nummod"} for child in sentence.children(attr.i)):
            continue
        if attr.lemma.lower() in _TIME_MEASURE:
            continue
        if subj.pos == "PROPN" and attr.pos == "PROPN":
            continue
        if attr.lemma.lower() in _CLASSIFICATION or subj.lemma.lower() in _CLASSIFICATION:
            continue
        if attr.lemma.lower() in _RELATIONAL or subj.lemma.lower() in _RELATIONAL:
            continue
        if attr.lemma.lower() in _REPRESENTATION or subj.lemma.lower() in _REPRESENTATION:
            continue
        if attr.lemma.lower() in _EVALUATIVE:
            continue
        if attr.dep == "conj":
            governor = sentence.head(attr.i)
            if governor is not None and governor.pos == "ADJ":
                continue
        if (
            attr.pos == "NOUN"
            and not ctx.semantics.wordnet.synsets(attr.lemma, "NOUN")
            and ctx.semantics.wordnet.synsets(attr.lemma, "ADJ")
        ):
            continue
        if any(
            child.dep == "expl" and child.lower == "there" for child in sentence.children(copula.i)
        ):
            continue
        distance = ctx.semantics.distance(subj, attr)
        figurative = attr.lemma.lower() in ctx.lexicons.figurative_predicates
        if distance.score < 0.50 and not figurative:
            continue
        if figurative:
            distance.score = max(distance.score, 0.70)
        if distance.score < 0.45:
            continue
        if distance.group_a == "concrete" and distance.group_b == "concrete" and not figurative:
            continue
        cliche = _phrase_present(sentence.text, ctx.lexicons.metaphor_cliches)
        if (
            distance.group_a == "abstract"
            and distance.group_b == "abstract"
            and distance.score < 0.60
            and not cliche
        ):
            continue
        confidence = 0.40 + 0.35 * distance.score + 0.10
        if {distance.group_a, distance.group_b} == {"abstract", "concrete"}:
            confidence += 0.05
        if cliche:
            confidence -= 0.03
        ids = sorted({*sentence.np_tokens(subj.i), *sentence.np_tokens(attr.i), copula.i})
        yield _make_match(
            "metaphor.copular",
            "metaphor",
            sentence,
            attr.i,
            ids,
            confidence,
            {
                "subject": sentence.span_text(sentence.np_tokens(subj.i)),
                "predicate": sentence.span_text(sentence.np_tokens(attr.i)),
                "groups": [distance.group_a, distance.group_b],
                "domain_distance": round(distance.score, 3),
                "usas_pair": list(distance.usas_pair) if distance.usas_pair else None,
                "figurative_predicate": figurative,
                "cliche": cliche,
            },
            f"'{sentence.span_text(sentence.np_tokens(subj.i))}' ({distance.group_a}) is equated with "
            f"'{sentence.span_text(sentence.np_tokens(attr.i))}' ({distance.group_b}); "
            f"the domains do not normally coincide (distance {distance.score:.2f}).",
        )


def _rule_metaphor_adjective_noun(sentence, ctx):
    for adjective in sentence:
        if not _is_adjectival(adjective) or adjective.dep != "amod":
            continue
        noun = sentence.head(adjective.i)
        if noun is None or noun.pos not in {"NOUN", "PROPN"} or noun.pos == "PROPN":
            continue
        if noun.lemma.lower() in _GENERIC or noun.lemma.lower() in _LITERAL_ADJECTIVES:
            continue
        if noun.lemma.lower() in ctx.lexicons.time_nouns or noun.lemma.lower() in _MEASURE_NOUNS:
            continue
        if noun.lemma.lower() in _RELATIONAL or noun.lemma.lower() in _SENSORY_NOUNS:
            continue
        if (
            noun.lemma.lower() in _HUMAN_PRODUCTS
            or noun.lemma.lower() in ctx.lexicons.expressive_nouns
        ):
            continue
        if (
            adjective.lemma.lower() in _LITERAL_ADJECTIVES
            or adjective.lemma.lower() in _NOMINAL_ADJECTIVES
        ):
            continue
        if ctx.semantics.is_negated(sentence, adjective):
            continue
        expectation, reason = ctx.semantics.adjective_expectation(adjective)
        group = ctx.semantics.fine_group(noun)
        if group != "abstract":
            continue
        sensory = _lexeme_in(adjective, ctx.lexicons.sensory_adj)
        transferred = _lexeme_in(adjective, ctx.lexicons.transferred_adj)
        if not (sensory or transferred):
            continue
        distance = ctx.semantics.distance(adjective, noun)
        if distance.score < 0.45:
            continue
        confidence = 0.50 + 0.15 + 0.20 + (0.03 if sensory else 0.0)
        ids = sorted({*sentence.np_tokens(noun.i), adjective.i})
        yield _make_match(
            "metaphor.adjective_noun",
            "metaphor",
            sentence,
            noun.i,
            ids,
            confidence,
            {
                "adjective": adjective.lemma,
                "noun": sentence.span_text(sentence.np_tokens(noun.i)),
                "expectation": expectation,
                "expectation_reason": reason,
                "noun_group": group,
                "domain_distance": round(distance.score, 3),
            },
            f"'{adjective.text}' normally modifies a {expectation} noun ({reason}), "
            f"but here it modifies the abstract '{sentence.span_text(sentence.np_tokens(noun.i))}'.",
        )


def _rule_metaphor_physical_verb(sentence, ctx):
    for verb in sentence:
        if verb.pos != "VERB" or verb.lemma.lower() not in ctx.lexicons.physical_verbs:
            continue
        obj = _object(sentence, verb.i)
        if obj is None or obj.pos not in {"NOUN", "PROPN"}:
            continue
        if ctx.semantics.fine_group(obj) != "abstract":
            continue
        if obj.lemma.lower() in ctx.lexicons.light_objects or obj.lemma.lower() in _GENERIC:
            continue
        if obj.lemma.lower() in _MEASURE_NOUNS or obj.lemma.lower() in _SENSORY_NOUNS:
            continue
        if obj.lower in _EXPLETIVES:
            continue
        confidence = 0.55 + 0.15 + 0.15
        possessive = any(child.dep == "poss" for child in sentence.children(obj.i))
        if possessive:
            confidence += 0.05
        ids = sorted({verb.i, *sentence.np_tokens(obj.i)})
        yield _make_match(
            "metaphor.physical_verb_abstract_object",
            "metaphor",
            sentence,
            verb.i,
            ids,
            confidence,
            {
                "verb": verb.lemma,
                "object": sentence.span_text(sentence.np_tokens(obj.i)),
                "object_group": "abstract",
                "possessive": possessive,
            },
            f"Physical action '{verb.lemma}' is applied to the abstract object "
            f"'{sentence.span_text(sentence.np_tokens(obj.i))}'.",
        )


def _rule_metaphor_source_of_target(sentence, ctx):
    for head in sentence:
        if head.pos not in {"NOUN", "PROPN"} or head.lemma.lower() not in ctx.lexicons.source_nouns:
            continue
        prep = sentence.child(head.i, "prep")
        if prep is None or prep.lower != "of":
            continue
        target = sentence.child(prep.i, "pobj")
        if target is None or target.pos not in {"NOUN", "PROPN", "PRON"}:
            continue
        if target.lower in _EXPLETIVES or target.lower in {
            "me",
            "you",
            "him",
            "her",
            "us",
            "them",
            "it",
            "this",
            "that",
            "these",
            "those",
        }:
            continue
        if target.pos == "PROPN" or any(
            child.dep == "nummod" for child in sentence.children(target.i)
        ):
            continue
        group = ctx.semantics.fine_group(target)
        human_source = (
            ctx.semantics.is_human_reference(target) and head.lemma.lower() in _COLLECTIVE_SOURCES
        )
        eligible = group == "abstract" or human_source or target.lemma.lower() in _TARGET_NOUNS
        if not eligible:
            continue
        distance = ctx.semantics.distance(head, target)
        if distance.score < 0.65 and not ctx.semantics.is_human_reference(target):
            continue
        confidence = 0.55 + 0.20 + 0.20
        ids = sorted({*sentence.np_tokens(head.i), *sentence.np_tokens(target.i), prep.i})
        yield _make_match(
            "metaphor.source_of_target",
            "metaphor",
            sentence,
            head.i,
            ids,
            confidence,
            {
                "source": head.lemma,
                "target": sentence.span_text(sentence.np_tokens(target.i)),
                "target_group": group,
            },
            f"Concrete source noun '{head.lemma}' is used to quantify or describe the {group} target "
            f"'{sentence.span_text(sentence.np_tokens(target.i))}'.",
        )


# ---------------------------------------------------------------------------
# Personification
# ---------------------------------------------------------------------------
def _resolve_pronoun_subject(sentence: Sentence, pronoun: Token, ctx) -> Token | None:
    if pronoun.lower not in {"they", "them", "their", "it"}:
        return None
    plural = pronoun.lower in {"they", "them", "their"}
    for candidate in reversed(sentence.tokens[: pronoun.i]):
        if pronoun.i - candidate.i > 4:
            break
        if candidate.pos not in {"NOUN", "PROPN"} or candidate.dep == "pobj":
            continue
        if plural and candidate.morph.get("Number") != "Plur":
            continue
        if not plural and candidate.morph.get("Number") == "Plur":
            continue
        if ctx.semantics.fine_group(candidate) in {"animal", "concrete"}:
            return candidate
    return None


def _is_non_personifiable(ctx, sentence: Sentence, token: Token) -> bool:
    if token.pos in {"PROPN", "PRON"} or token.lemma.lower() in _PERSON_WORDS:
        return True
    if token.supersenses and token.supersenses[0] in {"noun.person", "noun.group"}:
        return True
    np = sentence.span_text(sentence.np_tokens(token.i)).lower()
    if set(re.findall(r"[a-z']+", np)) & _PERSON_WORDS:
        return True
    for index in sentence.np_tokens(token.i):
        candidate = sentence.tokens[index]
        if (
            candidate.supersenses
            and candidate.supersenses[0] == "noun.body"
            and candidate.morph.get("Number") == "Plur"
        ):
            return True
    if token.lower in {"one", "ones"} and any(
        child.lower in {"no", "some", "every", "any"} for child in sentence.children(token.i)
    ):
        return True
    return False


def _rule_personification_verb(sentence, ctx):
    for verb in sentence:
        if verb.pos != "VERB":
            continue
        has_aux = any(child.dep in {"aux", "auxpass"} for child in sentence.children(verb.i))
        if not _finite_verb(verb) and not (verb.tag in {"VBG", "VBN"} and has_aux):
            continue
        if verb.dep in {"aux", "auxpass"} or any(
            child.dep == "auxpass" for child in sentence.children(verb.i)
        ):
            continue
        subj = _subject(sentence, verb.i)
        if subj is None or subj.dep == "nsubjpass":
            continue
        pronoun = None
        if subj.pos == "PRON":
            pronoun = subj
            subj = _resolve_pronoun_subject(sentence, subj, ctx)
            if subj is None:
                continue
        if subj.lower in {"it", "this", "that", "there", "which", "who"}:
            continue
        if _is_non_personifiable(ctx, sentence, subj):
            continue
        obj = _object(sentence, verb.i)
        if (
            obj is not None
            and verb.lemma.lower() in _CAUSATIVE_VERBS
            and ctx.semantics.is_animate(obj)
        ):
            continue
        group = ctx.semantics.fine_group(subj)
        human_score, human_reason = ctx.semantics.human_verb_score(verb, ctx.lexicons.human_verbs)
        if human_score < 0.9:
            continue
        if group == "concrete":
            pass
        elif group == "animal":
            if verb.lemma.lower() not in _ANTHROPOMORPHIC_VERBS:
                continue
        elif group == "abstract" and human_score >= 0.95:
            pass
        else:
            continue
        if group == "concrete" and any(
            _phrase_present(sentence.span_text(sentence.np_tokens(subj.i)).lower(), [p])
            for p in ctx.lexicons.institution_subjects
        ):
            if (
                verb.lemma.lower()
                in ctx.lexicons.metonomy_comm
                | ctx.lexicons.metonomy_finance
                | ctx.lexicons.metonomy_emotion
            ):
                continue
        confidence = 0.55 + 0.25 * human_score + 0.10
        confidence += 0.05 if group == "concrete" else (-0.05 if group == "animal" else 0.0)
        if obj is not None:
            confidence += 0.03
        if ctx.semantics.is_negated(sentence, verb):
            confidence -= 0.05
        ids = sorted(
            {
                *sentence.np_tokens(subj.i),
                verb.i,
                *([*sentence.np_tokens(obj.i)] if obj is not None else []),
            }
        )
        yield _make_match(
            "personification.human_verb",
            "personification",
            sentence,
            verb.i,
            ids,
            confidence,
            {
                "subject": sentence.span_text(sentence.np_tokens(subj.i)),
                "verb": verb.lemma,
                "subject_group": group,
                "predicate_source": human_reason,
                "predicate_strength": round(human_score, 2),
                "resolved_from": pronoun.text if pronoun else None,
            },
            f"Inanimate subject '{sentence.span_text(sentence.np_tokens(subj.i))}' is given the human predicate "
            f"'{verb.lemma}' ({human_reason}); this attributes agency or feeling to an object.",
        )


def _rule_personification_adjective(sentence, ctx):
    for adjective in sentence:
        if adjective.pos != "ADJ" or adjective.dep not in {"amod", "acomp", "attr"}:
            continue
        if ctx.semantics.is_negated(sentence, adjective) or _lexeme_in(
            adjective, _SENSORY_ADJECTIVES
        ):
            continue
        is_human_adj = _lexeme_in(adjective, ctx.lexicons.human_adj)
        is_person_adj = _lexeme_in(adjective, ctx.lexicons.person_adj)
        if not (is_human_adj or is_person_adj):
            continue
        if adjective.dep == "amod":
            noun = sentence.head(adjective.i)
        else:
            governor = sentence.head(adjective.i)
            noun = _subject(sentence, governor.i) if governor is not None else None
        if noun is None or noun.pos not in {"NOUN", "PROPN"} or noun.pos == "PROPN":
            continue
        group = ctx.semantics.fine_group(noun)
        if group != "concrete" or _is_non_personifiable(ctx, sentence, noun):
            continue
        if _lexeme_in(noun, ctx.lexicons.expressive_nouns) or _lexeme_in(
            noun, ctx.lexicons.time_nouns
        ):
            continue
        if (
            noun.lemma.lower() in _HUMAN_PRODUCTS
            or noun.lemma.lower() in _ATTRIBUTE_NOUNS
            or noun.lemma.lower() in _GENERIC
        ):
            continue
        expectation, reason = ctx.semantics.adjective_expectation(adjective)
        if expectation == "concrete":
            continue
        confidence = (
            0.55
            + 0.15
            + 0.10
            + (0.05 if is_human_adj else 0.0)
            + (0.03 if adjective.dep == "acomp" else 0.0)
        )
        ids = sorted({*sentence.np_tokens(noun.i), adjective.i})
        yield _make_match(
            "personification.human_adjective",
            "personification",
            sentence,
            noun.i,
            ids,
            confidence,
            {
                "adjective": adjective.lemma,
                "noun": sentence.span_text(sentence.np_tokens(noun.i)),
                "noun_group": group,
                "expectation": expectation,
                "expectation_reason": reason,
            },
            f"Human trait '{adjective.text}' is attributed to the non-human noun "
            f"'{sentence.span_text(sentence.np_tokens(noun.i))}' ({group}); {reason}.",
        )


# ---------------------------------------------------------------------------
# Hyperbole
# ---------------------------------------------------------------------------
def _rule_hyperbole_number(sentence, ctx):
    for number in sentence:
        if number.lower not in ctx.lexicons.hyper_number_words:
            continue
        noun = sentence.head(number.i)
        if noun is None or noun.lemma.lower() not in ctx.lexicons.hyper_number_nouns:
            continue
        confidence = 0.55 + 0.15 + 0.15 + (0.05 if _first_person(sentence) else 0.0)
        ids = sorted({*sentence.np_tokens(noun.i), number.i})
        yield _make_match(
            "hyperbole.number",
            "hyperbole",
            sentence,
            noun.i,
            ids,
            confidence,
            {"number": number.text, "noun": noun.lemma, "first_person": _first_person(sentence)},
            f"Exaggerated quantity '{number.text} {noun.text}' uses a literal number for an implausible amount.",
        )


def _rule_hyperbole_embodied(sentence, ctx):
    if not _first_person(sentence):
        return
    for adjective in sentence:
        if not _is_adjectival(adjective) or not _lexeme_in(adjective, ctx.lexicons.embodied):
            continue
        has_be = any(
            child.dep in {"aux", "auxpass"} and child.lemma.lower() == "be"
            for child in sentence.children(adjective.i)
        )
        if adjective.dep not in {"acomp", "ROOT"} and not has_be:
            continue
        if adjective.lemma.lower() == "die" and not any(
            child.lower == "to" for child in sentence.children(adjective.i)
        ):
            continue
        confidence = 0.70 + (
            0.05 if adjective.lower in {"starving", "freezing", "boiling"} else 0.0
        )
        yield _make_match(
            "hyperbole.embodied",
            "hyperbole",
            sentence,
            adjective.i,
            [adjective.i],
            confidence,
            {"extreme": adjective.lower, "first_person": True},
            f"First-person bodily extreme '{adjective.text}' states a literal condition hyperbolically.",
        )


def _rule_hyperbole_intensifier(sentence, ctx):
    for intensifier in sentence:
        if intensifier.lemma.lower() not in ctx.lexicons.intensifiers or intensifier.dep not in {
            "advmod",
            "amod",
        }:
            continue
        head = sentence.head(intensifier.i)
        if head is None:
            continue
        adjectival = _is_adjectival(head) or (head.pos == "ADJ")
        if not adjectival and head.pos not in {"ADJ", "ADV"}:
            continue
        absolute = _lexeme_in(head, ctx.lexicons.absolute_adj)
        extreme = _lexeme_value(head, ctx.lexicons.extreme_adj)
        if not absolute and extreme <= 0:
            continue
        confidence = 0.55 + 0.20 + 0.10 * extreme + (0.05 if absolute else 0.0)
        yield _make_match(
            "hyperbole.intensifier_absolute",
            "hyperbole",
            sentence,
            head.i,
            [intensifier.i, head.i],
            confidence,
            {
                "intensifier": intensifier.lower,
                "head": head.lemma,
                "absolute": absolute,
                "extreme_score": extreme,
            },
            f"'{intensifier.text} {head.text}' intensifies an {'absolute' if absolute else 'already extreme'} expression.",
        )


def _rule_hyperbole_extreme(sentence, ctx):
    for adjective in sentence:
        if not _is_adjectival(adjective):
            continue
        score = _lexeme_value(adjective, ctx.lexicons.extreme_adj)
        if score <= 0:
            continue
        if any(
            child.lemma.lower() in ctx.lexicons.intensifiers
            for child in sentence.children(adjective.i)
        ):
            continue
        noun = sentence.head(adjective.i) if adjective.dep == "amod" else None
        if adjective.dep in {"acomp", "attr"}:
            governor = sentence.head(adjective.i)
            noun = _subject(sentence, governor.i) if governor is not None else None
        group = ctx.semantics.fine_group(noun) if noun is not None else "unknown"
        confidence = 0.40 + 0.30 * score
        if group == "abstract":
            confidence += 0.15
        elif group == "concrete":
            confidence -= 0.25
        if _first_person(sentence):
            confidence += 0.10
        if _lexeme_in(adjective, ctx.lexicons.absolute_adj):
            confidence += 0.05
        ids = (
            sorted({*sentence.np_tokens(noun.i), adjective.i})
            if noun is not None
            else [adjective.i]
        )
        yield _make_match(
            "hyperbole.extreme_lexeme",
            "hyperbole",
            sentence,
            noun.i if noun else adjective.i,
            ids,
            confidence,
            {"adjective": adjective.lemma, "extreme_score": score, "noun_group": group},
            f"Extreme lexeme '{adjective.text}' marks an exaggerated rather than literal degree.",
        )


def _rule_hyperbole_quantifier(sentence, ctx):
    first_or_second = _first_person(sentence) or _second_person(sentence)
    for quantifier in sentence:
        if quantifier.lower not in ctx.lexicons.quantifiers or quantifier.lower in {
            "none",
            "nobody",
            "nothing",
        }:
            continue
        if quantifier.pos not in {"DET", "PRON", "ADV"}:
            continue
        if not first_or_second and quantifier.lower not in {"forever", "ever"}:
            continue
        confidence = (
            0.50
            + (0.15 if first_or_second else 0.0)
            + (0.10 if quantifier.lower in {"forever", "ever"} else 0.0)
        )
        head = sentence.head(quantifier.i)
        ids = [quantifier.i]
        if head is not None and head.is_content and head.pos in {"VERB", "ADJ", "ADV"}:
            ids.append(head.i)
        yield _make_match(
            "hyperbole.absolute_quantifier",
            "hyperbole",
            sentence,
            quantifier.i,
            ids,
            confidence,
            {"quantifier": quantifier.lower, "first_or_second_person": first_or_second},
            f"Absolute quantifier '{quantifier.text}' is used in a personal, non-literal claim.",
        )


def _rule_hyperbole_idiom(sentence, ctx):
    hit = _phrase_match(sentence, ctx.lexicons.idioms)
    if hit is None:
        return
    phrase, ids = hit
    confidence = 0.82 + 0.02 * len(phrase.split())
    yield _make_match(
        "hyperbole.idiom",
        "hyperbole",
        sentence,
        ids[0],
        ids,
        confidence,
        {"idiom": phrase, "words": len(phrase.split())},
        f"Fixed hyperbolic idiom '{phrase}' asserts an impossible or extreme state as a conventional exaggeration.",
    )


# ---------------------------------------------------------------------------
# Oxymoron
# ---------------------------------------------------------------------------
def _opposition(ctx, first: Token, second: Token) -> tuple[float, str, dict]:
    a, b = first.lemma.lower(), second.lemma.lower()
    if not a or not b or a == b:
        return 0.0, "", {}
    if first.tag in {"JJR", "RBR"} or second.tag in {"JJR", "RBR"}:
        return 0.0, "", {}
    if first.morph.get("Degree") == "Cmp" or second.morph.get("Degree") == "Cmp":
        return 0.0, "", {}
    if frozenset((a, b)) in ctx.lexicons.oxymoron_pairs:
        return 1.0, "curated_pair", {"pair": [a, b]}
    if ctx.semantics.wordnet.is_antonym(a, b, first.pos, second.pos):
        return 0.90, "wordnet_antonym", {"pair": [a, b]}
    return 0.0, "", {}


def _emit_oxymoron(sentence, ctx, rule_id, first, second, tightness, ids=None):
    strength, source, extra = _opposition(ctx, first, second)
    if strength <= 0:
        return
    if ids is None:
        ids = sorted({first.i, *sentence.np_tokens(second.i)})
    confidence = 0.30 + 0.55 * strength + tightness
    text = sentence.span_text(ids)
    yield _make_match(
        rule_id,
        "oxymoron",
        sentence,
        second.i,
        ids,
        confidence,
        {"source": source, "strength": round(strength, 3), "detail": extra},
        f"'{text}' joins two expressions whose semantic orientations conflict ({source}).",
    )


def _rule_oxymoron_amod(sentence, ctx):
    for adjective in sentence:
        if adjective.pos != "ADJ" or adjective.dep != "amod":
            continue
        noun = sentence.head(adjective.i)
        if noun is None or noun.pos not in {"NOUN", "PROPN"} or noun.lemma.lower() in _GENERIC:
            continue
        if ctx.semantics.is_negated(sentence, adjective):
            continue
        yield from _emit_oxymoron(sentence, ctx, "oxymoron.amod", adjective, noun, 0.10)


def _rule_oxymoron_pair(sentence, ctx):
    for adjective in sentence:
        if adjective.pos != "ADJ" or adjective.dep != "amod":
            continue
        other = sentence.head(adjective.i)
        if other is None or other.pos != "ADJ":
            continue
        if ctx.semantics.is_negated(sentence, adjective):
            continue
        between = sentence.tokens[min(adjective.i, other.i) + 1 : max(adjective.i, other.i)]
        if any(t.text in {",", ";", "and", "or", "but"} for t in between):
            continue
        ids = sorted({adjective.i, other.i, *sentence.np_tokens(other.i)})
        yield from _emit_oxymoron(
            sentence, ctx, "oxymoron.adjective_pair", adjective, other, 0.12, ids
        )


def _rule_oxymoron_of(sentence, ctx):
    for head in sentence:
        if head.pos not in {"NOUN", "PROPN"}:
            continue
        prep = sentence.child(head.i, "prep")
        if prep is None or prep.lower != "of":
            continue
        other = sentence.child(prep.i, "pobj")
        if other is None or other.pos not in {"NOUN", "PROPN"}:
            continue
        strength, source, extra = _opposition(ctx, head, other)
        if strength <= 0:
            continue
        confidence = 0.30 + 0.55 * strength + 0.08
        ids = sorted({*sentence.np_tokens(head.i), *sentence.np_tokens(other.i), prep.i})
        yield _make_match(
            "oxymoron.of_phrase",
            "oxymoron",
            sentence,
            head.i,
            ids,
            confidence,
            {"source": source, "strength": round(strength, 3), "detail": extra},
            f"'{sentence.span_text(ids)}' joins two expressions whose semantic orientations conflict ({source}).",
        )


def _rule_oxymoron_lexicalised(sentence, ctx):
    for token in sentence:
        if token.lemma.lower() not in ctx.lexicons.oxymoron_single:
            continue
        yield _make_match(
            "oxymoron.lexicalised",
            "oxymoron",
            sentence,
            token.i,
            [token.i],
            0.85,
            {"word": token.lemma.lower(), "source": "lexicalised"},
            f"'{token.text}' lexicalises two contradictory qualities inside one word.",
        )


# ---------------------------------------------------------------------------
# Litotes
# ---------------------------------------------------------------------------
def _litotes_target(sentence, marker):
    head = sentence.head(marker.i)
    candidates = []
    if head is not None:
        candidates.extend(c for c in sentence.children(head.i) if c.i != marker.i)
    candidates.extend(sentence.tokens[marker.i + 1 : marker.i + 3])
    for candidate in candidates:
        if candidate.pos in {"ADJ", "NOUN"} and not candidate.is_punct:
            return candidate
    if head is not None and head.pos in {"ADJ", "NOUN"}:
        return head
    return None


def _rule_litotes(sentence, ctx):
    hit = _phrase_match(sentence, ctx.lexicons.litotes_phrases)
    if hit is not None:
        phrase, ids = hit
        yield _make_match(
            "litotes.phrase",
            "litotes",
            sentence,
            ids[0],
            ids,
            0.85,
            {"phrase": phrase, "source": "curated"},
            f"Conventional litotes '{phrase}' affirms something by denying its opposite.",
        )
    for marker in sentence:
        if (
            marker.lower not in {"not", "no", "never", "without", "hardly", "barely", "scarcely"}
            and marker.dep != "neg"
        ):
            continue
        if marker.pos not in {"ADV", "PART", "DET", "ADP"}:
            continue
        target = _litotes_target(sentence, marker)
        if target is None or target.pos != "ADJ":
            continue
        polarity = ctx.semantics.wordnet.polarity(target.lemma)
        listed = _lexeme_in(target, ctx.lexicons.litotes_negative)
        if polarity > 0.15 or (not listed and polarity >= -0.15):
            continue
        confidence = 0.55 + (0.20 if listed else 0.0) + (0.10 if polarity < -0.15 else 0.0)
        if marker.lower == "without":
            confidence += 0.05
        if any(
            child.lemma.lower() in ctx.lexicons.intensifiers
            for child in sentence.children(target.i)
        ):
            confidence += 0.05
        ids = sorted({marker.i, target.i})
        yield _make_match(
            "litotes.negated_negative",
            "litotes",
            sentence,
            target.i,
            ids,
            confidence,
            {
                "negation": marker.lower,
                "target": target.lemma,
                "polarity": round(polarity, 2),
                "negative_lexeme": listed,
            },
            f"Negation '{marker.text}' denies the negative term '{target.text}', producing an understated affirmative.",
        )


# ---------------------------------------------------------------------------
# Metonymy
# ---------------------------------------------------------------------------
def _rule_metonymy_institution(sentence, ctx):
    hit = _phrase_match(sentence, ctx.lexicons.metonymy_institutions)
    if hit is None:
        return
    phrase, ids = hit
    head_id = ids[-1]
    head = sentence.token(head_id) if hasattr(sentence, "token") else sentence[head_id]
    if head.dep not in {"nsubj", "nsubjpass"}:
        return
    verb = sentence.head(head_id)
    if verb is None:
        return
    lemma = verb.lemma.lower()
    communicating = lemma in ctx.lexicons.metonomy_comm
    financial = lemma in ctx.lexicons.metonomy_finance
    emotional = lemma in ctx.lexicons.metonomy_emotion
    if not (communicating or financial or emotional):
        return
    confidence = (
        0.78 + (0.07 if communicating else 0.0) + (0.03 if len(phrase.split()) > 1 else 0.0)
    )
    span = sorted({*sentence.np_tokens(head_id)})
    yield _make_match(
        "metonymy.institution",
        "metonymy",
        sentence,
        head_id,
        span,
        confidence,
        {
            "institution": phrase,
            "verb": lemma,
            "verb_classes": [
                c
                for c, yes in (
                    ("communication", communicating),
                    ("finance", financial),
                    ("emotion", emotional),
                )
                if yes
            ],
        },
        f"'{phrase}' names a place or institution but is the agent of '{verb.lemma}'; "
        "the institution stands for the people who speak or act.",
    )


def _rule_metonymy_substance(sentence, ctx):
    for noun in sentence:
        if noun.lemma.lower() not in ctx.lexicons.substance_nouns:
            continue
        verbs = {t.lemma.lower() for t in sentence if t.pos == "VERB"}
        if not (verbs & ctx.lexicons.consumption_verbs):
            continue
        if "the " + noun.lemma.lower() not in sentence.text.lower():
            continue
        confidence = 0.72 + (0.12 if "hit" in verbs else 0.0)
        ids = sorted(sentence.np_tokens(noun.i))
        yield _make_match(
            "metonymy.substance",
            "metonymy",
            sentence,
            noun.i,
            ids,
            confidence,
            {"container": noun.lemma, "verbs": sorted(verbs)},
            f"Container noun '{noun.text}' stands for the drink it contains.",
        )


# ---------------------------------------------------------------------------
# Irony
# ---------------------------------------------------------------------------
def _rule_irony(sentence, ctx):
    text = sentence.text.lower()
    negative_cue = next((cue for cue in ctx.lexicons.irony_negative if cue in text), None)
    polarity = sum(ctx.semantics.wordnet.polarity(t.lemma) for t in sentence if t.is_content)
    for token in sentence:
        if token.lemma.lower() not in ctx.lexicons.irony_positive:
            continue
        confidence = 0.40 + (0.15 if negative_cue else 0.0)
        if any(cue in text for cue in ("but", "again", "of course", "another")):
            confidence += 0.10
        if polarity < -0.2:
            confidence += 0.10
        if not negative_cue and polarity >= -0.2:
            continue
        yield _make_match(
            "irony.evaluative_clash",
            "irony",
            sentence,
            token.i,
            [token.i],
            confidence,
            {
                "positive_word": token.lemma,
                "negative_cue": negative_cue,
                "sentence_polarity": round(polarity, 2),
                "experimental": True,
            },
            f"Positive evaluation '{token.text}' clashes with the negative situation, suggesting the opposite is meant.",
        )


# ---------------------------------------------------------------------------
# Registry and engine
# ---------------------------------------------------------------------------
RULES = [
    (
        "simile.like_np",
        "simile",
        "NP comparison introduced by 'like' ('eyes like coals').",
        False,
        _rule_simile_like,
    ),
    (
        "simile.as_as",
        "simile",
        "The 'as ADJ as NOUN' comparison construction.",
        False,
        _rule_simile_as_as,
    ),
    (
        "simile.as_if",
        "simile",
        "Hypothetical comparison with 'as if' / 'as though'.",
        False,
        _rule_simile_as_if,
    ),
    (
        "metaphor.copular",
        "metaphor",
        "Copular predication across semantic domains ('heart was a stone').",
        False,
        _rule_metaphor_copular,
    ),
    (
        "metaphor.adjective_noun",
        "metaphor",
        "A concrete/sensory adjective applied to an abstract noun.",
        False,
        _rule_metaphor_adjective_noun,
    ),
    (
        "metaphor.physical_verb_abstract_object",
        "metaphor",
        "A physical verb takes an abstract object ('swallowed his pride').",
        False,
        _rule_metaphor_physical_verb,
    ),
    (
        "metaphor.source_of_target",
        "metaphor",
        "A concrete source noun governs an abstract target ('sea of faces').",
        False,
        _rule_metaphor_source_of_target,
    ),
    (
        "personification.human_verb",
        "personification",
        "An inanimate subject governs a human-specific predicate.",
        False,
        _rule_personification_verb,
    ),
    (
        "personification.human_adjective",
        "personification",
        "A human trait or emotion is predicated of an inanimate noun.",
        False,
        _rule_personification_adjective,
    ),
    (
        "hyperbole.number",
        "hyperbole",
        "Implausibly large number + time/quantity noun ('a million times').",
        False,
        _rule_hyperbole_number,
    ),
    (
        "hyperbole.embodied",
        "hyperbole",
        "First-person bodily extreme ('I'm starving', 'I'm freezing').",
        False,
        _rule_hyperbole_embodied,
    ),
    (
        "hyperbole.intensifier_absolute",
        "hyperbole",
        "Intensifier + absolute/extreme adjective ('totally unique').",
        False,
        _rule_hyperbole_intensifier,
    ),
    (
        "hyperbole.extreme_lexeme",
        "hyperbole",
        "An extreme adjective used of an abstract/emotive subject.",
        True,
        _rule_hyperbole_extreme,
    ),
    (
        "hyperbole.absolute_quantifier",
        "hyperbole",
        "Absolute quantifier in a personal, non-literal claim ('always').",
        True,
        _rule_hyperbole_quantifier,
    ),
    (
        "hyperbole.idiom",
        "hyperbole",
        "Conventional hyperbolic idiom ('to die for', 'scared to death').",
        False,
        _rule_hyperbole_idiom,
    ),
    (
        "oxymoron.amod",
        "oxymoron",
        "Adjective + noun with contradictory meanings ('deafening silence').",
        False,
        _rule_oxymoron_amod,
    ),
    (
        "oxymoron.adjective_pair",
        "oxymoron",
        "Two linked adjectives with contradictory meanings ('bitter-sweet').",
        False,
        _rule_oxymoron_pair,
    ),
    (
        "oxymoron.of_phrase",
        "oxymoron",
        "'NOUN of NOUN' contradiction ('the sound of silence').",
        False,
        _rule_oxymoron_of,
    ),
    (
        "oxymoron.lexicalised",
        "oxymoron",
        "A lexicalised oxymoron such as 'bittersweet'.",
        False,
        _rule_oxymoron_lexicalised,
    ),
    (
        "litotes.negated_negative",
        "litotes",
        "Negation of a negative adjective/noun ('not bad').",
        False,
        _rule_litotes,
    ),
    (
        "metonymy.institution",
        "metonymy",
        "Place/institution name stands for the people who act ('the White House said').",
        False,
        _rule_metonymy_institution,
    ),
    (
        "metonymy.substance",
        "metonymy",
        "Container stands for its contents ('hit the bottle').",
        True,
        _rule_metonymy_substance,
    ),
    (
        "irony.evaluative_clash",
        "irony",
        "A positive evaluative word collides with negative context.",
        True,
        _rule_irony,
    ),
]


@dataclass
class _Context:
    semantics: LexicalSemantics
    lexicons: Lexicons


class Stylomizer:
    """Detect tropes by running declarative rules over annotated sentences."""

    def __init__(
        self,
        config: StylomizerConfig | None = None,
        semantics: LexicalSemantics | None = None,
        lexicons: Lexicons | None = None,
    ) -> None:
        self.config = config or StylomizerConfig()
        self.semantics = semantics or LexicalSemantics()
        self.lexicons = lexicons or _load_lexicons()
        self.ctx = _Context(self.semantics, self.lexicons)

    def analyze(self, data: Document | list[Sentence]) -> TropeReport:
        sentences = data.sentences if isinstance(data, Document) else list(data)
        matches: list[TropeMatch] = []
        for sentence in sentences:
            for rule_id, trope, _description, experimental, function in RULES:
                if not self.config.is_enabled(trope):
                    continue
                if experimental and not self.config.include_experimental:
                    continue
                try:
                    for match in function(sentence, self.ctx):
                        if match.confidence >= self.config.threshold(match.trope):
                            matches.append(match)
                except Exception:
                    logger.exception("rule %s failed on sentence %s", rule_id, sentence.id)
        resolved = self._resolve(matches)
        return TropeReport(
            matches=resolved,
            meta={
                "sentences": len(sentences),
                "rules": self.describe_rules(),
                "config": {
                    "enabled_tropes": sorted(self.config.enabled_tropes),
                    "thresholds": self.config.thresholds,
                    "include_experimental": self.config.include_experimental,
                },
            },
        )

    def analyze_sentence(self, sentence: Sentence) -> list[TropeMatch]:
        return self.analyze([sentence]).matches

    def describe_rules(self) -> list[dict]:
        return [
            {
                "id": rule_id,
                "trope": trope,
                "description": description,
                "experimental": experimental,
                "threshold": self.config.threshold(trope),
            }
            for rule_id, trope, description, experimental, _function in RULES
        ]

    def _resolve(self, matches: list[TropeMatch]) -> list[TropeMatch]:
        if not self.config.metaphor_include_personification:
            person_ids: dict[int, list[set[int]]] = {}
            for match in matches:
                if match.trope == "personification":
                    person_ids.setdefault(match.sentence_id, []).append(set(match.token_ids))
            matches = [
                m
                for m in matches
                if not (
                    m.trope == "metaphor"
                    and any(
                        len(set(m.token_ids) & other) / max(1, min(len(m.token_ids), len(other)))
                        >= 0.60
                        for other in person_ids.get(m.sentence_id, [])
                    )
                )
            ]
        grouped: dict[tuple[int, str], list[TropeMatch]] = {}
        for match in matches:
            grouped.setdefault((match.sentence_id, match.trope), []).append(match)
        kept: list[TropeMatch] = []
        for candidates in grouped.values():
            ordered = sorted(
                candidates, key=lambda m: (-m.confidence, -len(m.token_ids), m.char_start)
            )
            chosen: list[TropeMatch] = []
            for candidate in ordered:
                if any(self._overlaps(candidate, existing) for existing in chosen):
                    continue
                chosen.append(candidate)
                if len(chosen) >= self.config.max_per_trope_per_sentence:
                    break
            kept.extend(chosen)
        return sorted(kept, key=lambda m: (m.sentence_id, m.char_start, m.trope, m.rule_id))

    def _overlaps(self, first: TropeMatch, second: TropeMatch) -> bool:
        a, b = set(first.token_ids), set(second.token_ids)
        if a == b:
            return True
        if not a or not b:
            return False
        containment = len(a & b) / min(len(a), len(b))
        jaccard = len(a & b) / len(a | b)
        return (
            containment >= self.config.dedupe_containment or jaccard >= self.config.dedupe_jaccard
        )


__all__ = [
    "Stylomizer",
    "StylomizerConfig",
    "Lexicons",
    "DEFAULT_THRESHOLDS",
    "DEFAULT_ENABLED",
    "RULES",
]
