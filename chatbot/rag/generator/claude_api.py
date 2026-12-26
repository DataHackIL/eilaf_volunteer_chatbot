"""Claude-backed generator head (Messages API + grounded Hebrew answer).

One ``messages.create`` call per query: the retrieved passages go in as the user
message, the grounding rules as the system prompt, and Claude returns a Hebrew
answer cited back to the passages. Thinking is turned off — grounded QA over the
supplied context is light reasoning, and off is cheaper and lower-latency.

Claude is imported lazily so importing this module (and ``chatbot.rag``) never
requires the SDK or an API key — only actually calling :meth:`generate` does.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

from chatbot.rag.documents import Document
from chatbot.rag.generator._prompt import NO_CONTEXT, build_system, build_user_message
from chatbot.rag.generator.base import Generator

# Centralized so the model tier is a one-line change. Sonnet 5 matches the
# enrichment unit's tier: strong Hebrew, cheap, 1M context — plenty for a
# grounded chat answer. Bump to an Opus id here if answer quality needs it.
MODEL = "claude-sonnet-5"
_MAX_TOKENS = 1500
# The SDK default is ten minutes; a hung call would hold the conversation's lock
# that long. A grounded answer takes seconds.
_TIMEOUT_SECONDS = 60.0


class ClaudeGenerator(Generator):
    """Answer a query from its retrieved contexts using Claude.

    ``client`` is created lazily on first use. ``last_usage`` exposes the most
    recent call's token counts (for the eval app / cost read-outs); it stays
    ``None`` until the first API-backed generation.
    """

    def __init__(self, model: str = MODEL, max_tokens: int = _MAX_TOKENS):
        self.model = model
        self.max_tokens = max_tokens
        self._client = None
        self.last_usage: dict | None = None

    @property
    def _local(self) -> threading.local:
        """Per-thread slot for the last call's usage: concurrent answers share this
        object and each caller needs its own call's numbers (see ``take_usage``).
        Created on first use, so subclasses that skip ``__init__`` still work."""
        local = self.__dict__.get("_thread_local")
        if local is None:
            local = self.__dict__.setdefault("_thread_local", threading.local())
        return local

    def take_usage(self) -> dict | None:
        """The token counts of this thread's last call, once (None if it made none)."""
        usage, self._local.usage = getattr(self._local, "usage", None), None
        return usage

    def _get_client(self):
        if self._client is None:
            import anthropic  # lazy: only needed to actually call the API

            self._client = anthropic.Anthropic(timeout=_TIMEOUT_SECONDS)
        return self._client

    def _add_usage(self, usage) -> None:
        """Count a call's tokens toward this thread's turn (a turn may make two calls)."""
        prev = getattr(self._local, "usage", None) or {}
        self._local.usage = {
            "input_tokens": prev.get("input_tokens", 0) + usage.input_tokens,
            "output_tokens": prev.get("output_tokens", 0) + usage.output_tokens,
        }

    def translate(self, text: str, target: str = "Hebrew") -> str:
        """The text in ``target``, for retrieval against a corpus in that language.

        One short call (also on Bedrock, which inherits it). Raises on failure; the
        caller falls back to the original text.
        """
        response = self._get_client().messages.create(
            model=self.model,
            max_tokens=300,
            system=_TRANSLATE_SYSTEM.format(target=target),
            messages=[{"role": "user", "content": text[:1500]}],
        )
        if getattr(response, "usage", None) is not None:
            self._add_usage(response.usage)
        return next((b.text for b in response.content if b.type == "text"), "").strip()

    def generate(
        self,
        query: str,
        contexts: Sequence[Document],
        language: str = "Hebrew",
        contacts: Sequence[str] | None = None,
    ) -> str:
        # No passages retrieved → nothing to ground on; skip the API call.
        if not contexts:
            return NO_CONTEXT

        client = self._get_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            thinking={"type": "disabled"},
            system=build_system(language),
            messages=[{"role": "user", "content": build_user_message(query, contexts, contacts)}],
        )

        usage = response.usage
        self.last_usage = {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
        }
        self._add_usage(usage)
        text = next((b.text for b in response.content if b.type == "text"), "")
        if getattr(response, "stop_reason", None) == "max_tokens":
            text = _trim_cut_off(text)
        return text


_TRANSLATE_SYSTEM = (
    "Translate the user's text into {target}. Output only the translation: no quotes, no "
    "notes, no answer to the question. Keep names, numbers and legal terms exact."
)


def _trim_cut_off(text: str) -> str:
    """An answer that hit the token limit, ended at its last complete sentence.

    Cut mid-word it reads as a bug; ending on a full sentence plus an ellipsis
    reads as "there is more", which is true.
    """
    cut = max(text.rfind(m) for m in (". ", ".\n", "!\n", "?\n", "\n\n"))
    if cut > len(text) // 2:
        text = text[: cut + 1]
    return text.rstrip() + " …"
