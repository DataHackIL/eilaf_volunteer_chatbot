"""Which build produced an answer, so two test results can be compared honestly.

An answer depends on the code, the prompt, the model and the corpus; when a case a
tester saved last week reads differently today, "what changed" has to be answerable.
``stamp()`` names all four, and every saved case and rating carries it.
"""

from __future__ import annotations

import hashlib
import os
import tomllib
from functools import lru_cache
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
# The running pipeline, registered by the server once it has loaded. Not fetched
# on demand: asking for it would build it (and load the model) just to label a note.
_PIPELINE = None


def register(pipeline) -> None:
    global _PIPELINE
    _PIPELINE = pipeline


def _digest(*parts: bytes) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part)
    return h.hexdigest()[:8]


@lru_cache(maxsize=1)
def _code_hash() -> str:
    """A hash of the application and retrieval source: changes whenever the code does."""
    files = sorted(
        p
        for top in ("app", "chatbot")
        for p in (_ROOT / top).rglob("*.py")
        if p.is_file()
    )
    return _digest(
        *(p.relative_to(_ROOT).as_posix().encode() + p.read_bytes() for p in files)
    )


@lru_cache(maxsize=1)
def _version() -> str:
    try:
        return tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
            "project"
        ]["version"]
    except (OSError, KeyError, ValueError):
        return "unknown"


@lru_cache(maxsize=1)
def _prompt_hash() -> str:
    from chatbot.rag.generator._prompt import build_system

    return _digest(build_system("Hebrew").encode())


@lru_cache(maxsize=1)
def _corpus_hash(count: int, signature: str) -> str:
    return _digest(str(count).encode(), signature.encode())


def stamp(pipeline=None) -> dict:
    """The build, as a dict: version, code, prompt, model, embedder, corpus."""
    from app.whatsapp import config

    pipeline = pipeline if pipeline is not None else _PIPELINE
    generator = getattr(pipeline, "generator", None)
    documents = getattr(pipeline, "documents", None) or []
    signature = "".join(
        f"{getattr(d, 'id', '')}:{len(getattr(d, 'text', '') or '')}" for d in documents
    )
    try:
        model = getattr(generator, "model", "") or type(generator).__name__
    except RuntimeError:
        # Bedrock resolves its id lazily and raises when the region is unset; a
        # label must not take down /chat/version or the saving of a test case.
        model = f"{type(generator).__name__}(unconfigured)"
    return {
        "version": _version(),
        "build": os.environ.get("EILAF_BUILD_ID", "") or _code_hash(),
        "prompt": _prompt_hash(),
        "engine": config.GENERATOR,
        "model": model,
        "passages": len(documents),
        "corpus": _corpus_hash(len(documents), signature),
    }


def label(pipeline=None) -> str:
    """One short string for a saved record: ``0.1.0+a1b2c3d4 claude-sonnet p9f8e7d6 c5042/1a2b3c4d``."""
    s = stamp(pipeline)
    return f"{s['version']}+{s['build']} {s['model']} p{s['prompt']} c{s['passages']}/{s['corpus']}"
