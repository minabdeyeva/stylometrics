from __future__ import annotations

import pytest

from stylometrics.preparator import (
    DEFAULT_KEEP_PUNCTUATION,
    Preparator,
    PreparatorError,
    PreparedText,
)


def test_clean_keeps_meaningful_punctuation_and_removes_symbols():
    cleaned = Preparator().clean("It cost $5.99 (a bargain!) #deal @home & more…")
    assert "$" not in cleaned
    assert "#" not in cleaned
    assert "@" not in cleaned
    assert "5.99" in cleaned
    assert "(a bargain!)" in cleaned
    assert "…" in cleaned


def test_clean_normalises_line_break_hyphenation_and_apostrophes():
    preparator = Preparator()
    text = "It’s a word-\nbroken line."
    cleaned = preparator.clean(text)
    assert "It's" in cleaned
    assert "wordbroken" in cleaned


def test_clean_is_idempotent():
    preparator = Preparator()
    once = preparator.clean("  Hello—world!  ")
    assert preparator.clean(once) == once


def test_split_abbreviations_and_decimals():
    sentences = Preparator().split_sentences(
        "Mr. Smith went to Washington. He met Dr. Jones at 3.14 p.m. They talked."
    )
    assert sentences[0] == "Mr. Smith went to Washington."
    assert len(sentences) == 2


def test_split_initials_and_acronyms():
    sentences = Preparator().split_sentences(
        "The U.S. Army arrived. J. K. Rowling wrote it. Then she left."
    )
    assert sentences[0] == "The U.S. Army arrived."
    assert sentences[1] == "J. K. Rowling wrote it."


def test_split_dialogue():
    sentences = Preparator().split_sentences('He said, "Wait!" Then silence. "Hello." She left.')
    assert sentences == ['He said, "Wait!"', "Then silence.", '"Hello."', "She left."]


def test_split_empty_and_no_punctuation():
    preparator = Preparator()
    assert preparator.split_sentences("") == []
    assert preparator.split_sentences("no punctuation here") == ["no punctuation here"]


def test_prepare_tracks_paragraphs_and_chapters():
    prepared = Preparator().prepare(
        "CHAPTER ONE\n\nFirst sentence. Second sentence.\n\nThird sentence."
    )
    assert prepared.sentences == [
        "First sentence.",
        "Second sentence.",
        "Third sentence.",
    ]
    assert prepared.paragraphs == [1, 1, 2]
    assert prepared.chapters[0] == "Chapter One"


def test_prepare_drops_nonlexical_lines():
    prepared = Preparator().prepare("• • •\nA real sentence.\n12345")
    assert prepared.sentences == ["A real sentence."]


def test_prepare_accepts_raw_text():
    prepared = Preparator().prepare("Her heart was a stone. The wind whispered.")
    assert prepared.sentences == ["Her heart was a stone.", "The wind whispered."]
    assert prepared.source is None


def test_prepare_accepts_path_and_reuses_stored_source(tmp_path):
    path = tmp_path / "text.txt"
    path.write_text("First sentence. Second sentence.", encoding="utf-8")
    prepared = Preparator(path).prepare()
    assert prepared.sentences == ["First sentence.", "Second sentence."]
    assert prepared.source == str(path)
    assert Preparator(path).sentences() == ["First sentence.", "Second sentence."]


def test_read_falls_back_to_cp1252(tmp_path):
    path = tmp_path / "latin.txt"
    path.write_bytes("café".encode("cp1252"))
    assert Preparator(path).read() == "café"


def test_read_handles_utf16_bom(tmp_path):
    path = tmp_path / "utf16.txt"
    path.write_bytes("hello".encode("utf-16"))
    assert Preparator(path).read() == "hello"


def test_missing_file_raises(tmp_path):
    missing = tmp_path / "missing.txt"
    with pytest.raises(FileNotFoundError):
        Preparator(missing).prepare()


def test_missing_source_raises():
    with pytest.raises(PreparatorError):
        Preparator().prepare()


def test_empty_text_returns_empty_result():
    prepared = Preparator().prepare("")
    assert prepared.sentences == []
    assert prepared.paragraphs == []
    assert prepared.stats["sentences"] == 0


def test_result_is_iterable_indexable_and_serialisable():
    prepared = Preparator().prepare("One. Two.")
    assert isinstance(prepared, PreparedText)
    assert len(prepared) == 2
    assert prepared[0] == "One."
    assert list(prepared) == ["One.", "Two."]
    data = prepared.to_dict()
    assert data["sentences"] == ["One.", "Two."]
    assert data["source"] is None


def test_call_alias_for_prepare():
    assert Preparator()("Hello.").sentences == ["Hello."]


def test_default_punctuation_contains_core_marks():
    assert all(char in DEFAULT_KEEP_PUNCTUATION for char in ".,;:!?—–-'\"«»()[]")
