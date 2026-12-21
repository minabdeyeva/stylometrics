from __future__ import annotations

from types import SimpleNamespace

import pytest

from stylometrics.syntaxizer import Syntaxizer

pytestmark = pytest.mark.unit


class FakeMorph:
    def to_dict(self):
        return {"Number": "Sing"}


class FakeToken:
    def __init__(self, i, text, head_i):
        self.i = i
        self.text = text
        self.lemma_ = text.lower()
        self.pos_ = "NOUN"
        self.tag_ = "NN"
        self.dep_ = "ROOT" if i == head_i else "punct"
        self.head = SimpleNamespace(i=head_i)
        self.morph = FakeMorph()
        self.idx = i * 6
        self.is_stop = False


class FakeNLP:
    def __init__(self):
        self.calls = []

    def pipe(self, texts, batch_size):
        self.calls.append((list(texts), batch_size))
        for text in texts:
            yield [FakeToken(i, word, 0) for i, word in enumerate(text.split())]


def test_syntaxizer_uses_mocked_spacy(monkeypatch):
    fake_nlp = FakeNLP()
    monkeypatch.setattr("spacy.load", lambda *a, **kw: fake_nlp)
    sentences = Syntaxizer(batch_size=4).syntaxize(
        ["Hello there"], paragraphs=[1], chapters=["One"]
    )
    assert fake_nlp.calls == [(["Hello there"], 4)]
    assert sentences[0].paragraph == 1
    assert [t.text for t in sentences[0]] == ["Hello", "there"]


def test_syntaxizer_rejects_mismatched_metadata():
    with pytest.raises(ValueError, match="paragraphs length"):
        Syntaxizer().syntaxize(["One."], paragraphs=[0, 1])


def test_syntaxizer_reports_missing_model(monkeypatch):
    def missing(*a, **kw):
        raise OSError("model missing")

    monkeypatch.setattr("spacy.load", missing)
    with pytest.raises(RuntimeError, match="not installed"):
        _ = Syntaxizer().nlp
