"""Generator interface: turns a query + retrieved contexts into an answer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from chatbot.rag.documents import Document


class Generator(ABC):
    @abstractmethod
    def generate(
        self,
        query: str,
        contexts: Sequence[Document],
        language: str = "Hebrew",
        contacts: Sequence[str] | None = None,
    ) -> str:
        """Answer ``query`` from ``contexts``, replying in ``language``.

        ``language`` is the natural-language name of the answer language
        ("Hebrew" / "Arabic" / "English"); non-LLM heads may ignore it.
        ``contacts`` are verified-contact lines (``{{C1}} = name``) the answer may
        refer to by token; see ``chatbot.rag.contacts``. Callers pass it only when
        there are contacts, so a head without the argument still works.
        """
        raise NotImplementedError
