from __future__ import annotations

from stylometrics.models import Sentence, Token


def make_sentence() -> Sentence:
    text = "The old house remembered every word."
    surfaces = ["The", "old", "house", "remembered", "every", "word", "."]
    lemmas = ["the", "old", "house", "remember", "every", "word", "."]
    pos = ["DET", "ADJ", "NOUN", "VERB", "DET", "NOUN", "PUNCT"]
    deps = ["det", "amod", "nsubj", "ROOT", "det", "dobj", "punct"]
    heads = [2, 2, 3, 3, 5, 3, 3]
    tokens = []
    offset = 0
    for i, surface in enumerate(surfaces):
        start = text.index(surface, offset)
        end = start + len(surface)
        offset = end
        tokens.append(
            Token(
                i=i,
                text=surface,
                lemma=lemmas[i],
                pos=pos[i],
                dep=deps[i],
                head=heads[i],
                char_start=start,
                char_end=end,
            )
        )
    return Sentence(id=0, text=text, tokens=tokens)


def test_children_and_head():
    sentence = make_sentence()
    assert sentence.child(3, "nsubj").text == "house"
    assert [child.text for child in sentence.children(2)] == ["The", "old"]
    assert sentence.head(3) is None
    assert sentence.head(2).text == "remembered"


def test_np_and_span_text():
    sentence = make_sentence()
    assert sentence.span_text(sentence.np_tokens(2)) == "The old house"
    assert sentence.span_text([3, 5]) == "remembered every word"


def test_serialisation_keys():
    data = make_sentence().to_dict()
    assert data["tokens"][2]["lemma"] == "house"
    assert data["text"].startswith("The old house")
