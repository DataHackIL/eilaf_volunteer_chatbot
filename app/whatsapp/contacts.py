"""Who-to-contact from the curated dataset, never from the model's pen.

The flow, per answer:

1. :func:`offer` looks up the dataset entities whose numbers appear in the
   retrieved passages and gives each a token (``{{C1}}``). The prompt lists only
   tokens and names, so the model has no number to retype.
2. The model refers to a contact by its token.
3. :func:`finish` swaps each token for the dataset's rendering: the full card
   (name, note, one line per channel) in the contacts section, the name and main
   number in running text. A token the model made up is dropped, and so is any
   other line in the contacts section. A raw number the model wrote anyway that
   the dataset knows is rewritten to the dataset's format, and any known wrong
   name (a reviewer-listed alias) to the standard one.
4. Any sentence still giving a contact detail the dataset doesn't know (a phone
   number, star code, hotline code or email) is removed. This holds with no
   dataset at all: then no contact detail reaches the user, rather than ones the
   model picked out of the passages unchecked.

So the format is the same in every answer, and a reviewer's edit to
``contacts.json`` is what the next user sees.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.i18n import TEXTS, Language
from app.whatsapp.answer import _TAG
from chatbot.rag.contacts import ContactEntity, ContactStore, Labels, phone, render_block, render_inline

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


def offer(store: ContactStore | None, texts: Sequence[str], language: Language, limit: int = 8) -> Offer | None:
    if store is None:
        return None
    found = store.lookup(texts, limit=limit)
    return Offer(language, found) if found else None


def _card(entity: ContactEntity, purpose: str, language: Language, lab: Labels) -> str:
    lines = render_block(entity, language.value, lab).split("\n")
    if purpose:
        lines.insert(1, purpose)
    return "\n".join(lines)


def _expand_contacts_section(body: str, o: Offer, lab: Labels) -> str:
    out: list[str] = []
    lines = body.split("\n")
    skip = False
    for n, line in enumerate(lines):
        if skip:
            skip = False
            continue
        tokens = list(_TOKEN.finditer(line))
        known = [t for t in tokens if o.entity(int(t.group(1)))]
        if len(known) == 1:
            entity = o.entity(int(known[0].group(1)))
            purpose = _LINE_TRIM.sub("", _TOKEN.sub("", line))
            following = lines[n + 1].strip() if n + 1 < len(lines) else ""
            if not purpose and following and not _TOKEN.search(following):
                # "{{C2}}" alone, its purpose on the next line: keep them together.
                purpose, skip = _LINE_TRIM.sub("", following), True
            if out and out[-1] != "":
                out.append("")
            out.append(_card(entity, purpose, o.language, lab))
            out.append("")
        # Any other line is the model's own idea of whom to contact: dropped. This
        # section holds only contacts the dataset vouches for.
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _inline(text: str, o: Offer) -> str:
    def sub(m: re.Match) -> str:
        e = o.entity(int(m.group(1)))
        return render_inline(e, o.language.value) if e else ""

    text = _TOKEN.sub(sub, text)
    return re.sub(r"[ \t]{2,}", " ", text)


def expand(answer: str, o: Offer | None) -> str:
    """Tokens filled in. The contacts section keeps only the cards code wrote, and
    goes when none are left, as it does when nothing was offered."""
    if not answer:
        return answer
    parts = _TAG.split(answer)
    if len(parts) < 3:
        return _inline(answer, o) if o else _TOKEN.sub("", answer)
    out = [_inline(parts[0], o) if o else _TOKEN.sub("", parts[0])]
    for tag, body in zip(parts[1::2], parts[2::2]):
        tag = tag.upper()
        if tag == "CONTACTS":
            cards = _expand_contacts_section(body.strip("\n"), o, labels(o.language)) if o else ""
            if cards:
                out.append(f"[[{tag}]]\n{cards}\n")
            continue
        out.append(f"[[{tag}]]")
        out.append(_inline(body, o) if o else _TOKEN.sub("", body))
    return "".join(out)


def canonicalise_numbers(answer: str, store: ContactStore | None) -> str:
    """A number the dataset knows, written the dataset's way."""
    if not answer or store is None:
        return answer
    links = [m.span() for m in _URL.finditer(answer)]
    for raw, start, end, channel in reversed(phone.find_channels(answer)):
        if any(s <= start < e for s, e in links):
            continue  # a number inside a link (wa.me/972...) is part of the link
        known = store.by_canonical(channel.canonical)
        if known is not None and raw != known.display:
            answer = answer[:start] + known.display + answer[end:]
    return answer


def canonicalise_aliases(answer: str, o: Offer | None) -> str:
    """Wrong names a reviewer has listed, replaced with the standard one."""
    if not answer or o is None:
        return answer
    lang = o.language.value
    pairs = [(a, e.name(lang)) for e in o.entities for a in e.aliases.get(lang, []) if a and a != e.name(lang)]
    for alias, name in sorted(pairs, key=lambda p: len(p[0]), reverse=True):
        pattern = re.compile(rf"(?<!\w)([{_PREFIXES}]{{0,2}}?){re.escape(alias)}(?!\w)")
        answer = pattern.sub(lambda m, name=name: m.group(1) + name, answer)
    return answer


_SHORT = re.compile(r"(?<![\d\-/.,:*])1\d{2,3}(?![\d\-/%]|[.,:]\d)")
_SENTENCE = re.compile(r"(?<=[.!?؟])\s+")


def _unlisted(sentence: str, store: ContactStore | None) -> list[str]:
    """Contact details in ``sentence`` the dataset doesn't know (links excepted)."""
    links = [m.span() for m in _URL.finditer(sentence)]
    found = []
    for raw, start, _, channel in phone.find_channels(sentence):
        if any(s <= start < e for s, e in links):
            continue  # part of a source link, not a contact detail
        if store is None or store.by_canonical(channel.canonical) is None:
            found.append(raw)
    for m in _SHORT.finditer(phone.digits(sentence)):
        code = m.group(0)
        if any(s <= m.start() < e for s, e in links):
            continue
        if phone.mentions_short_code(sentence, code) and (store is None or store.by_canonical(code) is None):
            found.append(code)
    return found


def strip_unlisted(answer: str, store: ContactStore | None) -> tuple[str, list[str]]:
    """Every sentence that gives a contact detail the dataset doesn't know, removed.

    A model must not hand a frightened person a phone number nobody checked, even
    one that appears in the retrieved text: it may belong to another office than
    the sentence says. Contact details reach the user only from the dataset, so
    this runs whether or not there is one (without one, every contact detail goes).
    """
    if not answer:
        return answer, []
    removed: list[str] = []
    lines = []
    for line in answer.split("\n"):
        kept = []
        for sentence in _SENTENCE.split(line):
            bad = _unlisted(sentence, store)
            if bad:
                removed.extend(bad)
            else:
                kept.append(sentence)
        if kept or not line.strip():
            lines.append(" ".join(kept))
    text = "\n".join(lines)
    # A section the removal emptied goes with its tag.
    text = re.sub(r"(\[\[[A-Z_ ]+\]\])\s*(?=\[\[|\Z)", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip(), removed


def finish_report(answer: str, o: Offer | None, store: ContactStore | None) -> tuple[str, list[str]]:
    """The answer with contacts from the dataset only, and the details removed."""
    answer = expand(answer, o)
    answer = canonicalise_aliases(answer, o)
    answer = canonicalise_numbers(answer, store)
    return strip_unlisted(answer, store)


def finish(answer: str, o: Offer | None, store: ContactStore | None) -> str:
    return finish_report(answer, o, store)[0]
