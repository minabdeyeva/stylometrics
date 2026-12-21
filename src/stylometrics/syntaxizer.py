"""Syntactic analysis with spaCy.

The ``Syntaxizer`` turns a list of sentence strings into :class:`Sentence`
objects with token-level dependency information.  The parsed tokens are reused
by the semantic and trope-detection stages, so no stage has to re-tokenize.
"""

from __future__ import annotations

from collections.abc import Sequence

from .models import Sentence, Token
from .preparator import PreparedText


class Syntaxizer:
    """Parse sentences into dependency trees.

    Parameters
    ----------
    model:
        spaCy model name (default: ``en_core_web_sm``).
    batch_size:
        Passed to ``nlp.pipe``.
    show_progress:
        Display a tqdm progress bar for large inputs.
    """

    def __init__(
        self,
        model: str = "en_core_web_sm",
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> None:
        self.model_name = model
        self.batch_size = batch_size
        self.show_progress = show_progress
        self._nlp = None

    @property
    def nlp(self):
        if self._nlp is None:
            import spacy

            try:
                self._nlp = spacy.load(self.model_name, disable=["ner"])
            except OSError as exc:
                raise RuntimeError(
                    f"spaCy model {self.model_name!r} is not installed. "
                    f"Run: python -m spacy download {self.model_name}"
                ) from exc
        return self._nlp

    def syntaxize(
        self,
        sentences: Sequence[str],
        paragraphs: Sequence[int] | None = None,
        chapters: Sequence[str | None] | None = None,
    ) -> list[Sentence]:
        """Convert sentence strings into parsed ``Sentence`` objects."""
        sentences = list(sentences)
        if paragraphs is not None and len(paragraphs) != len(sentences):
            raise ValueError("paragraphs length must match sentences length")
        if chapters is not None and len(chapters) != len(sentences):
            raise ValueError("chapters length must match sentences length")
        if not sentences:
            return []

        iterator = sentences
        if self.show_progress and len(sentences) > 200:
            from tqdm import tqdm

            iterator = tqdm(sentences, desc="syntax", unit="sent")
        docs = list(self.nlp.pipe(iterator, batch_size=self.batch_size))
        return [
            self._make_sentence(
                sentence_id,
                text,
                doc,
                paragraphs[sentence_id] if paragraphs is not None else 0,
                chapters[sentence_id] if chapters is not None else None,
            )
            for sentence_id, (text, doc) in enumerate(zip(sentences, docs, strict=True))
        ]

    def syntaxize_document(self, prepared: PreparedText) -> list[Sentence]:
        """Parse a :class:`~preparator.PreparedText` result."""
        return self.syntaxize(
            prepared.sentences,
            paragraphs=prepared.paragraphs,
            chapters=prepared.chapters,
        )

    @staticmethod
    def _make_sentence(
        sentence_id: int,
        text: str,
        doc,
        paragraph: int,
        chapter: str | None,
    ) -> Sentence:
        tokens = []
        for token in doc:
            tokens.append(
                Token(
                    i=token.i,
                    text=token.text,
                    lemma=token.lemma_ or token.text.lower(),
                    pos=token.pos_,
                    tag=token.tag_,
                    dep=token.dep_,
                    head=token.head.i,
                    morph=token.morph.to_dict(),
                    char_start=token.idx,
                    char_end=token.idx + len(token.text),
                    is_stop=token.is_stop,
                )
            )
        return Sentence(
            id=sentence_id,
            text=text,
            tokens=tokens,
            paragraph=paragraph,
            chapter=chapter,
        )


__all__ = ["Syntaxizer"]
