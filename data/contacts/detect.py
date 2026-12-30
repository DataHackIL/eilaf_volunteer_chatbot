"""Find the corpus nodes worth asking the model about: those that carry a contact.

A cheap regex pass, so only ~1% of the corpus reaches the LLM. A node qualifies if
it has a phone number, star code or email, or a short service code right after a
contact word ("מוקד 118").
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from chatbot.rag.contacts import phone
from data.contacts.base import CandidateNode

_SHORT = re.compile(r"(?<![\d\-/.,:])1\d{2,3}(?![\d\-/%]|[.,:]\d)")
_ARABIC = re.compile(r"[؀-ۿ]")
_HEBREW = re.compile(r"[֐-׿]")


def _url(node: dict, root: dict) -> str:
    for src in node.get("source") or []:
        if isinstance(src, dict) and src.get("url"):
            return src["url"]
    return root.get("url") or ""


def language_of(url: str, text: str) -> str:
    if "/ar/" in url or "/ar_" in url:
        return "ar"
    if "/en/" in url:
        return "en"
    ar, he = len(_ARABIC.findall(text)), len(_HEBREW.findall(text))
    if ar > he:
        return "ar"
    if he == 0 and ar == 0 and re.search(r"[A-Za-z]{4,}", text):
        return "en"
    return "he"


def has_contact(text: str) -> bool:
    if phone.find_channels(text):
        return True
    return any(phone.mentions_short_code(text, m.group(0)) for m in _SHORT.finditer(phone.digits(text)))


def iter_nodes(tree: dict) -> Iterator[tuple[str, list[str], dict]]:
    """``(path, heading trail, node)`` for every text-bearing node, depth-first."""

    def walk(nodes: list, prefix: str, trail: list[str]):
        for i, node in enumerate(nodes):
            path = f"{prefix}/{i}" if prefix else str(i)
            heads = [*trail, node.get("heading") or ""] if node.get("heading") else trail
            if (node.get("text") or "").strip():
                yield path, heads, node
            yield from walk(node.get("children") or [], path, heads)

    yield from walk(tree.get("children") or [], "", [])


def candidates(static_dir: Path) -> list[CandidateNode]:
    out: list[CandidateNode] = []
    for file in sorted(Path(static_dir).glob("*.json")):
        if file.name.startswith(".") or file.name in ("freshness.json", "contacts.json"):
            continue
        try:
            tree = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(tree, dict) or "children" not in tree:
            continue
        title = tree.get("title") or ""
        for path, trail, node in iter_nodes(tree):
            text = node["text"].strip()
            if not has_contact(text):
                continue
            url = _url(node, tree)
            out.append(
                CandidateNode(
                    key=f"{file.name}#{path}",
                    file=file.name,
                    path=path,
                    url=url,
                    language=language_of(url, text),
                    breadcrumb=" › ".join(p for p in (title, *trail) if p),
                    text=text,
                )
            )
    return out
