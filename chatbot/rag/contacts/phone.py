"""Contact channels: one canonical key and one display form per number or address.

Every contact the bot shows goes through :func:`normalise`, so a number is written
the same way in every answer, whatever the source page or the model did with it.

* ``canonical`` is the dedupe key: digits only for phones (``025017030``), the code
  with its star in front for star codes (``*8703``), lowercased for emails.
* ``display`` is what the user sees: ``02-5017030``, ``054-9292273``,
  ``1-800-363-363``, ``*8703``, ``118``.

Short service codes (``100``-``118``, ``1201``) look like any other small number in
running text (a clause, an amount), so :func:`find_channels` never picks them out of
text on its own. They are accepted only when a caller says the value is a contact
(``allow_short=True``, e.g. the extractor's own output), and
:func:`mentions_short_code` looks for a known one next to a contact word.

The corpus is Israeli only, so this is hand-rolled rather than ``phonenumbers``,
which knows nothing about star codes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_SEPARATORS = re.compile(r"[\s\-‐-―().‎‏‪-‮]")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.U)
_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)

# Text forms. Each alternative matches one number only (a space between two numbers
# never joins them), and every match is validated by ``normalise`` afterwards.
_PHONE_TEXT = re.compile(
    r"(?<![\d*+])(?:"
    r"(?:\+|00)?972[\s\-]?(?:\(0\))?[\s\-]?\d{1,2}[\s\-]?\d{3}[\s\-]?\d{4}"  # +972-2-5017030
    # Any grouping of the 7 subscriber digits, one separator at most between digits:
    # 054-9292273, 073-2800-590, 04-690-0603, 02 5017030.
    r"|0[57]\d(?:[\s\-]?\d){7}"
    r"|0[234689](?:[\s\-]?\d){7}"
    r"|1[\s\-]?(?:800|700|599|801|809)[\s\-]?\d{2,3}[\s\-]?\d{2,3}[\s\-]?\d{0,3}"  # 1-800-363-363
    r")(?![\d])"
)
_STAR_TEXT = re.compile(r"(?<![\d*])\*\s?(\d{3,5})(?!\d)|(?<![\d*])(\d{3,5})\s?\*(?![\d*])")

# After a short code: not more digits, a dash/slash/percent, or a decimal point.
_SHORT_END = r"(?![\d\-/%]|[.,:]\d)"

_PHONE_KINDS = ("phone", "whatsapp", "sms", "fax")
KINDS = (*_PHONE_KINDS, "email", "url")

# Words that, right before a short code, make it a contact: "מוקד 118", "חייגו 101".
_CONTACT_WORDS = re.compile(
    r"(?:מוקד|קו|טלפו|חייג|התקשר|חיוג|מספר|שיחת|למספר|משטרה|מד\"א|אדום|אש|"
    r"مركز|خط|هاتف|اتصل|رقم|الشرطة|إسعاف|اسعاف|"
    r"hotline|call|dial|phone|line)\w{0,3}\W{0,12}$",
    re.I,
)


# "02-5954571 שלוחה 1", "ext. 12", "تحويلة 3": the extension is kept apart from the
# number, so the number stays the dedupe key and the extension is rendered with a label.
_EXTENSION = re.compile(
    r"(?:שלוחה|שלוחות|שלוחת|ext\.?|extension|تحويلة|تحويلات|داخلي|فرعي)\s*"
    r"(\d{1,5}(?:\s*(?:או|or|أو|/|,)\s*\d{1,5})*)",
    re.I,
)


@dataclass(frozen=True)
class Channel:
    kind: str
    canonical: str
    display: str
    link: str | None = None
    extension: str = ""


def split_extension(raw: str) -> tuple[str, str]:
    """``("02-5954571", "1")`` from "02-5954571 שלוחה 1"; several become "5, 2"."""
    text = digits(raw or "")
    exts = [e for group in _EXTENSION.findall(text) for e in re.findall(r"\d{1,5}", group)]
    if not exts:
        return text, ""
    return text[: _EXTENSION.search(text).start()].strip(" ,;-–"), ", ".join(exts)


def digits(text: str) -> str:
    return (text or "").translate(_ARABIC_DIGITS)


def _phone_display(num: str) -> str | None:
    """Display form of an all-digits Israeli number, or None if it is not one."""
    if len(num) == 10 and num[:2] in ("05", "07"):
        return f"{num[:3]}-{num[3:]}"
    if len(num) == 9 and num[0] == "0" and num[1] in "234689":
        return f"{num[:2]}-{num[2:]}"
    if len(num) == 10 and num[:4] in ("1800", "1700", "1599", "1801", "1809"):
        return f"{num[0]}-{num[1:4]}-{num[4:7]}-{num[7:]}"
    return None


def _e164(num: str) -> str | None:
    return f"+972{num[1:]}" if num.startswith("0") else None


def is_short_code(num: str) -> bool:
    return bool(re.fullmatch(r"1\d{2,3}", num))


def normalise(raw: str, kind: str = "phone", allow_short: bool = False) -> Channel | None:
    """The channel ``raw`` denotes, or None when it is not a valid contact value."""
    text = digits(raw or "").strip()
    if not text:
        return None
    if kind == "email" or ("@" in text and _EMAIL.fullmatch(text)):
        m = _EMAIL.search(text)
        if not m:
            return None
        value = m.group(0).lower().rstrip(".")
        return Channel("email", value, value, f"mailto:{value}")
    if kind == "url" or _URL.match(text):
        m = _URL.search(text)
        if not m:
            return None
        value = m.group(0).rstrip(".,;")
        link = value if value.lower().startswith("http") else f"https://{value}"
        return Channel("url", value.lower().rstrip("/"), value, link)

    kind = kind if kind in _PHONE_KINDS else "phone"
    text, extension = split_extension(text)
    if extension:
        base = normalise(text, kind, allow_short)
        return Channel(base.kind, base.canonical, base.display, base.link, extension) if base else None
    compact = _SEPARATORS.sub("", text)
    star = re.fullmatch(r"\*(\d{3,5})|(\d{3,5})\*", compact)
    if star:
        code = star.group(1) or star.group(2)
        return Channel(kind, f"*{code}", f"*{code}")
    compact = re.sub(r"^(?:\+|00)?972(?:0)?(?=\d{8,9}$)", "0", compact)
    if not compact.isdigit():
        return None
    if allow_short and is_short_code(compact):
        return Channel(kind, compact, compact)
    display = _phone_display(compact)
    if display is None:
        return None
    link = None
    if kind == "whatsapp" and (e164 := _e164(compact)):
        link = f"https://wa.me/{e164[1:]}"
    return Channel(kind, compact, display, link)


def find_channels(text: str) -> list[tuple[str, int, int, Channel]]:
    """Every phone, star code and email in ``text``: ``(raw, start, end, channel)``.

    Short codes are left out on purpose (see the module doc). The kind is always
    ``phone``/``email``; what a number is used for is the extractor's call.
    """
    text = digits(text or "")
    found: list[tuple[str, int, int, Channel]] = []
    taken: list[tuple[int, int]] = []

    def add(m: re.Match, channel: Channel | None) -> None:
        if channel is None:
            return
        s, e = m.span()
        if any(s < te and ts < e for ts, te in taken):
            return
        taken.append((s, e))
        found.append((m.group(0), s, e, channel))

    for m in _EMAIL.finditer(text):
        add(m, normalise(m.group(0), "email"))
    for m in _PHONE_TEXT.finditer(text):
        add(m, normalise(m.group(0)))
    for m in _STAR_TEXT.finditer(text):
        add(m, normalise(m.group(0)))
    found.sort(key=lambda f: f[1])
    return found


def canonicals_in(text: str) -> set[str]:
    return {c.canonical for _, _, _, c in find_channels(text)}


def mentions_short_code(text: str, code: str) -> bool:
    """Whether ``text`` gives short code ``code`` as a contact ("מוקד 118")."""
    text = digits(text or "")
    for m in re.finditer(rf"(?<![\d\-/.,:]){re.escape(code)}{_SHORT_END}", text):
        if _CONTACT_WORDS.search(text[max(0, m.start() - 40): m.start()]):
            return True
    return False


def appears_in(channel: Channel, text: str) -> bool:
    """Grounding: is this channel's value written in ``text``?"""
    if channel.kind == "email":
        return channel.canonical in digits(text).lower()
    if channel.kind == "url":
        return channel.canonical.split("//")[-1] in digits(text).lower()
    if channel.extension and not all(
        re.search(rf"(?<!\d){e}(?!\d)", digits(text)) for e in channel.extension.split(", ")
    ):
        return False
    if is_short_code(channel.canonical):
        return bool(re.search(rf"(?<![\d\-/.,:]){channel.canonical}{_SHORT_END}", digits(text)))
    return channel.canonical in canonicals_in(text)
