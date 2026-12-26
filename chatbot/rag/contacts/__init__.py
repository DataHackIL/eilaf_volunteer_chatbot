"""Curated contacts: the unified who-to-contact dataset and its lookup at answer time."""

from chatbot.rag.contacts.base import ContactChannel, ContactEntity, ContactStore
from chatbot.rag.contacts.json_store import JsonContactStore
from chatbot.rag.contacts.render import Labels, render_block, render_inline

__all__ = [
    "ContactChannel",
    "ContactEntity",
    "ContactStore",
    "JsonContactStore",
    "Labels",
    "render_block",
    "render_inline",
]
