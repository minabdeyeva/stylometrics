from __future__ import annotations

import pytest

from stylometrics.models import Sentence, Token
from stylometrics.semantizer import Semantizer

pytestmark = pytest.mark.unit


class FakeWordNet:
    def supersenses(self, word, pos):
        return ["noun.body"]

    def animacy(self, word, pos):
        return "body"

    def concreteness(self, word, pos):
        return 0.9


class FakeTagger:
    def __call__(self, tokens, lemmas, pos):
        return [(["B1"], [(i, i + 1)]) for i, _ in enumerate(tokens)]


def make_sentence():
    tokens = [
        Token(i=0, text="Her", lemma="her", pos="PRON", dep="poss", head=1),
        Token(i=1, text="Heart", lemma="heart", pos="NOUN", dep="nsubj", head=2),
        Token(i=2, text="was", lemma="be", pos="AUX", dep="ROOT", head=2),
    ]
    return Sentence(id=0, text="Her Heart was", tokens=tokens)


def test_semantizer_uses_mocked_tagger_and_wordnet():
    semantizer = Semantizer(wordnet=FakeWordNet())
    semantizer._tagger = FakeTagger()
    sentence = make_sentence()
    semantizer.semantize([sentence])
    assert sentence.tokens[1].semtags == ["B1"]
    assert sentence.tokens[1].supersenses == ["noun.body"]
    assert sentence.tokens[1].animacy == "body"


def test_semantizer_empty_input():
    semantizer = Semantizer(wordnet=FakeWordNet())
    semantizer._tagger = FakeTagger()
    assert semantizer.semantize([]) == []
    assert semantizer.to_lemma_dict([]) == {}
