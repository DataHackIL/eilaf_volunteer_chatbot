"""Process-global RAG pipeline, built once and reused across every message.

The e5 embedder and the on-disk embedding cache (``data/static/.embeddings/``)
are loaded a single time on first access, then every WhatsApp turn, for every
user, reuses the same warm pipeline. The corpus is never re-embedded per message; the missing
per-user "session state" (which step a user is on) lives separately in
``conversation.py`` and never touches this singleton.

The answer engine is picked by ``EILAF_GENERATOR`` (``config.GENERATOR``):
Gemini rotation — free tier, model-rotating — unless it says otherwise. The
query translator, if any, is picked by ``EILAF_TRANSLATOR``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from app.whatsapp import config
from chatbot.rag.generator import (
    BedrockGenerator,
    ClaudeGenerator,
    ContextEchoGenerator,
    Generator,
    OpenAICompatibleGenerator,
    gemini_rotation,
)
from chatbot.rag.pipeline import RAGPipeline
from chatbot.rag.contacts import ContactStore, JsonContactStore
from chatbot.rag.pipeline.pipeline import CONTACTS_PATH, DEFAULT_STATIC_DIR
from chatbot.rag.reranker import BM25Reranker
from chatbot.rag.translator import (
    GlossaryTranslator,
    LLMTranslator,
    NLLBTranslator,
    OpusMTTranslator,
    Translator,
)

# One factory per name in ``config.ENGINE_KEYS``, which lists the keys each needs.
ENGINES: dict[str, Callable[[], Generator]] = {
    "gemini": gemini_rotation,
    "claude": ClaudeGenerator,
    "bedrock": BedrockGenerator,
    "cerebras": OpenAICompatibleGenerator,
    "echo": ContextEchoGenerator,
}


def build_translator() -> Translator | None:
    """The query translator ``EILAF_TRANSLATOR`` names, or None when it's blank.

    Every translator gets the Arabic dialect glossary in front of it, read once
    from the static store (``data/static/glossary_ar.csv``). The boot check
    (``config.wiring_problems``) has already vetted the settings.
    """
    inner = _build_inner_translator()
    return GlossaryTranslator(inner) if inner is not None else None


def _build_inner_translator() -> Translator | None:
    if config.TRANSLATOR == "nllb":
        return NLLBTranslator(config.TRANSLATOR_MODEL)
    if config.TRANSLATOR == "opus":
        if config.TRANSLATOR_MODEL:
            return OpusMTTranslator({"arabic": config.TRANSLATOR_MODEL})
        return OpusMTTranslator()
    if config.TRANSLATOR == "llm":
        return LLMTranslator(
            config.TRANSLATOR_URL,
            config.TRANSLATOR_MODEL,
            api_key=config.TRANSLATOR_API_KEY or None,
        )
    return None


_current: RAGPipeline | None = None
_lock = threading.Lock()
_contacts: ContactStore | None = None


def get_contact_store() -> ContactStore | None:
    """The curated contacts dataset, or None when it is off or not built yet.

    Built once; the store itself re-reads the file whenever it changes, so a
    reviewer's edit needs no restart. A dataset that appears after boot is picked
    up too: the check repeats until the file exists.
    """
    global _contacts
    if not config.CONTACTS:
        return None
    if _contacts is None and CONTACTS_PATH.is_file():
        with _lock:
            if _contacts is None:
                _contacts = JsonContactStore(CONTACTS_PATH)
    return _contacts


def get_pipeline() -> RAGPipeline:
    """Return the shared pipeline, building it on first call.

    ``from_static_dir`` hard-codes a ``ContextEchoGenerator`` (passing
    ``generator=`` collides with it), so we swap the generator afterwards — the
    head is a plain attribute, so swapping it costs nothing.
    """
    global _current
    if _current is None:
        with _lock:
            if _current is None:
                pipeline = RAGPipeline.from_static_dir(translator=build_translator())
                pipeline.generator = ENGINES[config.GENERATOR]()
                _current = pipeline
    return _current


def reload_pipeline(static_dir: Path | str | None = None) -> RAGPipeline:
    """Re-read the corpus from disk and swap it in, without a restart.

    The new pipeline reuses the running embedder and generator (a second copy of
    the model would double the RAM on a small host) and re-embeds only what the
    on-disk cache does not already hold. It is built completely before it
    replaces the old one, so a turn in flight keeps the pipeline it started with
    and a corpus that fails to load leaves the old one serving.
    """
    global _current
    static_dir = static_dir or DEFAULT_STATIC_DIR
    old = get_pipeline()
    from chatbot.rag.documents import load_documents

    documents = load_documents(static_dir)
    if not documents:
        raise RuntimeError(
            f"no documents under {static_dir}; keeping the current corpus"
        )
    fresh = RAGPipeline(
        documents=documents,
        embedder=old.embedder,
        generator=old.generator,
        reranker=BM25Reranker(documents),
        top_k=old.top_k,
        candidate_k=old.candidate_k,
        sibling_k=old.sibling_k,
        context_weight=old.context_weight,
        anchor_weight=old.anchor_weight,
        cache_dir=Path(static_dir) / ".embeddings",
        translator=old.translator,
        original_weight=old.original_weight,
    )
    with _lock:
        _current = fresh
    return fresh
