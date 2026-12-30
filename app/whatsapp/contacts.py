"""Who-to-contact from the curated dataset, never from the model's pen.

The flow, per answer:

1. :func:`offer` looks up the dataset entities whose numbers appear in the
   retrieved passages and gives each a token (``{{C1}}``). The prompt lists only
   tokens and names, so the model has no number to retype.
2. The model refers to a contact by its token, in the contacts section.
3. :func:`finish` swaps each token there for the dataset's card (name, note, one line
   per channel). Contact details appear in that section only: a token anywhere else
   becomes the contact's name, and its card joins the section. A token the model made
   up is dropped, and so is any other line in the section. Any known wrong name (a
   reviewer-listed alias) becomes the standard one.
4. Any sentence that gives a contact detail itself (a phone number, star code, hotline
   code or email) is removed. If it was an offered contact's, its card joins the section.
5. :func:`with_contact` adds a contact code decided on (emotional support).

So the format is the same in every answer, and a reviewer's edit to
``contacts.json`` is what the next user sees.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.i18n import TEXTS, Language
from app.whatsapp.answer import _TAG
from chatbot.rag.contacts import ContactEntity, ContactStore, Labels, phone, render_block

_TOKEN = re.compile(r"\{\{\s*C(\d+)\s*\}\}")
_LINE_TRIM = re.compile(r"^[\s•·\-–—:,*]+|[\s\-–—:,]+$")
_PREFIXES = "وفبلك"
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)


def labels(language: Language) -> Labels:
    t = TEXTS[language]
    return Labels(
        kinds={
            "phone": t.CONTACT_PHONE.value,
            "whatsapp": t.CONTACT_WHATSAPP.value,
            "sms": t.CONTACT_SMS.value,
            "fax": t.CONTACT_FAX.value,
            "email": t.CONTACT_EMAIL.value,
            "url": t.CONTACT_URL.value,
        },
        extension=t.CONTACT_EXTENSION.value,
        days=tuple(t.CONTACT_DAYS.value.split(",")),
        always=t.CONTACT_ALWAYS.value,
    )


@dataclass
class Offer:
    language: Language
    entities: list[ContactEntity]  # token n is entities[n - 1]

    def prompt_lines(self) -> list[str]:
        lang = self.language.value
        lines = []
        for i, e in enumerate(self.entities, start=1):
            note = e.note(lang)
            lines.append(f"{{{{C{i}}}}} = {e.name(lang)}" + (f" ({note})" if note else ""))
        return lines

    def entity(self, n: int) -> ContactEntity | None:
        return self.entities[n - 1] if 1 <= n <= len(self.entities) else None

    def cards(self) -> list[str]:
        """Every offered contact as rendered: evidence for the number check."""
        lab = labels(self.language)
        return [render_block(e, self.language.value, lab) for e in self.entities]


def by_id(store: ContactStore | None, ident: str) -> ContactEntity | None:
    if store is None or not ident:
        return None
    return next((e for e in store.entities() if e.id == ident), None)


def offer(
    store: ContactStore | None,
    texts: Sequence[str],
    language: Language,
    limit: int = 8,
    always: ContactEntity | None = None,
) -> Offer | None:
    """Contacts the passages mention, plus ``always`` whether they mention it or not."""
    if store is None:
        return None
    found = store.lookup(texts, limit=limit)
    if always is not None and all(e.id != always.id for e in found):
        found = [*found[: max(limit - 1, 0)], always]
    return Offer(language, found) if found else None


def _card(entity: ContactEntity, purpose: str, language: Language, lab: Labels) -> str:
    lines = render_block(entity, language.value, lab).split("\n")
    if purpose:
        lines.insert(1, purpose)
    return "\n".join(lines)


def _name(entity: ContactEntity, language: Language) -> str:
    """The name for running text, where no contact detail may appear: a name that holds
    its own number ("מוקד 1201 - ...") gives way to the organisation's."""
    for name in (entity.name(language.value), entity.parent_org):
        if name and not _details(name) and not any(c.display in name for c in entity.channels):
            return name
    return TEXTS[language].CONTACT_GENERIC.value


class _Cards:
    """The contacts section being built: each contact once, in order of mention."""

    def __init__(self, o: Offer | None):
        self.offer = o
        self.purposes: dict[str, str] = {}
        self.entities: dict[str, ContactEntity] = {}

    def add(self, entity: ContactEntity, purpose: str = "") -> None:
        self.entities.setdefault(entity.id, entity)
        self.purposes[entity.id] = self.purposes.get(entity.id) or purpose

    def read_section(self, body: str) -> None:
        """The tokens of the model's own contacts section, with what each is for. Any
        other line is its own idea of whom to contact: dropped."""
        if self.offer is None:
            return
        lines = body.split("\n")
        skip = False
        for n, line in enumerate(lines):
            if skip:
                skip = False
                continue
            tokens = list(_TOKEN.finditer(line))
            known = [e for t in tokens if (e := self.offer.entity(int(t.group(1))))]
            purpose = ""
            if len(known) == 1:
                purpose = _LINE_TRIM.sub("", _TOKEN.sub("", line))
                following = lines[n + 1].strip() if n + 1 < len(lines) else ""
                if not purpose and following and not _TOKEN.search(following):
                    # "{{C2}}" alone, its purpose on the next line: keep them together.
                    purpose, skip = _LINE_TRIM.sub("", following), True
                if _details(purpose):
                    purpose = ""
            for entity in known:
                self.add(entity, purpose)

    def render(self) -> str:
        if self.offer is None:
            return ""
        lang = self.offer.language
        lab = labels(lang)
        return "\n\n".join(_card(e, self.purposes[i], lang, lab) for i, e in self.entities.items())


def _running_text(text: str, o: Offer | None, cards: _Cards, removed: list[str]) -> str:
    """A part of the answer outside the contacts section, with no contact details left."""
    text, gone = strip_details(text)
    removed.extend(gone)
    if o is None:
        return _TOKEN.sub("", text)
    canonical = {c.canonical for _, _, _, c in phone.find_channels(" ; ".join(gone))}
    canonical.update(gone)
    for e in o.entities:
        if any(c.canonical in canonical for c in e.channels):
            cards.add(e)

    def sub(m: re.Match) -> str:
        e = o.entity(int(m.group(1)))
        if e is None:
            return ""
        cards.add(e)
        return _name(e, o.language)

    text = _TOKEN.sub(sub, text)
    return canonicalise_aliases(re.sub(r"[ \t]{2,}", " ", text), o)


def canonicalise_aliases(answer: str, o: Offer | None) -> str:
    """Wrong names a reviewer has listed, replaced with the standard one."""
    if not answer or o is None:
        return answer
    lang = o.language.value
    pairs = [(a, _name(e, o.language)) for e in o.entities for a in e.aliases.get(lang, []) if a and a != e.name(lang)]
    for alias, name in sorted(pairs, key=lambda p: len(p[0]), reverse=True):
        pattern = re.compile(rf"(?<!\w)([{_PREFIXES}]{{0,2}}?){re.escape(alias)}(?!\w)")
        answer = pattern.sub(lambda m, name=name: m.group(1) + name, answer)
    return answer


_SHORT = re.compile(r"(?<![\d\-/.,:*])1\d{2,3}(?![\d\-/%]|[.,:]\d)")
_SENTENCE = re.compile(r"(?<=[.!?؟])\s+")


def _details(sentence: str) -> list[str]:
    """Contact details in ``sentence`` (those inside a link excepted)."""
    links = [m.span() for m in _URL.finditer(sentence)]
    found = [
        raw
        for raw, start, _, _ in phone.find_channels(sentence)
        if not any(s <= start < e for s, e in links)  # part of a source link
    ]
    for m in _SHORT.finditer(phone.digits(sentence)):
        if any(s <= m.start() < e for s, e in links):
            continue
        if phone.mentions_short_code(sentence, m.group(0)):
            found.append(m.group(0))
    return found


def strip_details(text: str) -> tuple[str, list[str]]:
    """Every sentence that gives a contact detail, removed.

    A model must not hand a frightened person a phone number nobody checked, even
    one that appears in the retrieved text: it may belong to another office than
    the sentence says. Contact details reach the user only on a card.
    """
    removed: list[str] = []
    lines = []
    for line in text.split("\n"):
        kept = []
        for sentence in _SENTENCE.split(line):
            bad = _details(sentence)
            if bad:
                removed.extend(bad)
            else:
                kept.append(sentence)
        if kept or not line.strip():
            lines.append(" ".join(kept))
    return "\n".join(lines), removed


def finish_report(answer: str, o: Offer | None) -> tuple[str, list[str]]:
    """The answer with contact details on dataset cards in the contacts section and
    nowhere else, and the details removed from the rest."""
    if not answer:
        return answer, []
    cards = _Cards(o)
    removed: list[str] = []
    parts = _TAG.split(answer)
    bodies: list[tuple[str, str]] = []
    for tag, body in zip(parts[1::2], parts[2::2]):
        if tag.upper() == "CONTACTS":
            cards.read_section(body.strip("\n"))
        else:
            bodies.append((tag.upper(), _running_text(body, o, cards, removed).strip()))
    lead = _running_text(parts[0], o, cards, removed).strip()
    block = cards.render()
    if not bodies:
        # An untagged answer is all summary; it needs its tag only to carry a section.
        if not block:
            return re.sub(r"\n{3,}", "\n\n", lead), removed
        bodies, lead = [("SUMMARY", lead)], ""
    out = [lead] if lead else []
    out += [f"[[{tag}]]\n{body}" for tag, body in bodies if body]
    if block:
        out.append(f"[[CONTACTS]]\n{block}")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip(), removed


def finish(answer: str, o: Offer | None) -> str:
    return finish_report(answer, o)[0]


def card(entity: ContactEntity, language: Language) -> str:
    return render_block(entity, language.value, labels(language))


def with_contact(answer: str, entity: ContactEntity | None, language: Language) -> str:
    """``answer`` ready for its layers, with ``entity``'s card in the contacts section.

    Also keeps the section out of the first message: an answer whose summary is gone
    (removed by a check) would otherwise be shown whole, contacts included.
    """
    parts = _TAG.split(answer)
    sections = [(t.upper(), b.strip()) for t, b in zip(parts[1::2], parts[2::2])]
    if not sections and entity is None:
        return answer
    if not sections:
        sections = [("SUMMARY", parts[0].strip())]
    contacts = next((b for t, b in sections if t == "CONTACTS"), "")
    if entity is not None and f"*{entity.name(language.value)}*" not in contacts:
        contacts = f"{contacts}\n\n{card(entity, language)}".strip()
    if not contacts:
        return answer
    rest = [(t, b) for t, b in sections if t != "CONTACTS"]
    if not any(t == "SUMMARY" and b for t, b in rest):
        rest.insert(0, ("SUMMARY", TEXTS[language].CONTACTS_BELOW.value))
    return "\n".join(f"[[{t}]]\n{b}" for t, b in [*rest, ("CONTACTS", contacts)] if b)
