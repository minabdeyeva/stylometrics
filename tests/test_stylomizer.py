from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "text,trope",
    [
        ("Her eyes were like coals.", "simile"),
        ("She was as cold as ice.", "simile"),
        ("He looked as if he had seen a ghost.", "simile"),
        ("Her heart was a stone.", "metaphor"),
        ("Time is money.", "metaphor"),
        ("He swallowed his pride.", "metaphor"),
        ("A sea of faces stared back at me.", "metaphor"),
        ("The wind whispered through the trees.", "personification"),
        ("The house remembered every word.", "personification"),
        ("The sky was angry that night.", "personification"),
        ("The silence screamed.", "personification"),
        ("I have told you a million times.", "hyperbole"),
        ("I am starving.", "hyperbole"),
        ("He was completely destroyed by the news.", "hyperbole"),
        ("The deafening silence filled the room.", "oxymoron"),
        ("It was a bitter-sweet victory.", "oxymoron"),
        ("It was a minor miracle.", "oxymoron"),
        ("It was not bad at all.", "litotes"),
        ("The White House said nothing.", "metonymy"),
        ("Wall Street crashed.", "metonymy"),
    ],
)
def test_expected_tropes(analyze, text, trope):
    report = analyze(text)
    assert trope in report.counts, (text, report.counts)


@pytest.mark.parametrize(
    "text",
    [
        "She is a doctor.",
        "It looks like rain.",
        "The train arrived at the station.",
        "They are a couple.",
        "He walked down the road.",
        "The curtains are blue.",
        "I love the rugby club.",
    ],
)
def test_literal_negatives(analyze, text):
    assert not analyze(text).matches, text
