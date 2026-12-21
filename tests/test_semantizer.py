from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


def test_usas_tags_and_wordnet_enrichment(preparator, syntaxizer, semantizer):
    prepared = preparator.prepare("Her heart was a stone.")
    sentences = syntaxizer.syntaxize_document(prepared)
    semantizer.semantize(sentences)
    by_text = {token.text.lower(): token for token in sentences[0]}
    assert by_text["heart"].semtags
    assert "noun.body" in by_text["heart"].supersenses
    assert by_text["heart"].animacy == "body"
    assert by_text["stone"].concreteness >= 0.9


def test_lemma_dict_view(preparator, syntaxizer, semantizer):
    prepared = preparator.prepare("Time is money.")
    sentences = syntaxizer.syntaxize_document(prepared)
    semantizer.semantize(sentences)
    assert "time" in semantizer.to_lemma_dict(sentences)
