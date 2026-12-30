"""Contacts as WhatsApp text: the same layout in every answer, in the user's language.

Labels come from the caller (``app.i18n`` owns user-facing words), so this module
stays language-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass

from chatbot.rag.contacts.base import DAYS, ContactChannel, ContactEntity


@dataclass(frozen=True)
class Labels:
    kinds: dict[str, str]  # phone/whatsapp/sms/fax/email/url -> label
    days: tuple[str, ...]  # Sunday first, 7 names
    always: str  # "24/7"
    extension: str = "ext."


def hours_text(hours: dict | None, labels: Labels) -> str:
    if not hours:
        return ""
    if hours.get("always"):
        return labels.always
    parts = []
    for r in hours.get("ranges") or []:
        idx = sorted(DAYS.index(d) for d in r.get("days") or [] if d in DAYS)
        days = ""
        if idx:
            consecutive = idx == list(range(idx[0], idx[-1] + 1))
            if len(idx) > 2 and consecutive:
                days = f"{labels.days[idx[0]]}-{labels.days[idx[-1]]}"
            else:
                days = ", ".join(labels.days[i] for i in idx)
        span = f"{r['open']}-{r['close']}" if r.get("open") and r.get("close") else ""
        parts.append(" ".join(p for p in (days, span) if p))
    return "; ".join(p for p in parts if p)


def channel_line(channel: ContactChannel, labels: Labels) -> str:
    label = labels.kinds.get(channel.kind, labels.kinds.get("phone", ""))
    value = channel.display
    if channel.extension:
        value = f"{value}, {labels.extension} {channel.extension}"
    if channel.kind == "whatsapp" and channel.link:
        value = f"{value} ({channel.link})"
    line = f"{label}: {value}" if label else value
    hours = hours_text(channel.hours, labels)
    return f"{line} ({hours})" if hours else line


def render_block(entity: ContactEntity, language: str, labels: Labels) -> str:
    """The full contact: bold name, an optional note, one line per channel."""
    lines = [f"*{entity.name(language)}*"]
    if note := entity.note(language):
        lines.append(note)
    lines.extend(f"• {channel_line(c, labels)}" for c in entity.channels)
    return "\n".join(lines)


def render_inline(entity: ContactEntity, language: str) -> str:
    """Name plus the main number, for running text: "ער\"ן (1201)"."""
    primary = entity.primary()
    name = entity.name(language)
    return f"{name} ({primary.display})" if primary else name
