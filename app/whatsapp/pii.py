"""Personal identifiers a person types into a question, replaced before anything is kept.

People in distress write what they have in front of them: their ID number, a phone number,
a card. None of it helps to answer a question about rights, so it is replaced with ``***``
before the text is retrieved against, sent to the model, saved in a conversation, or
stored with a test case. What is recognised, and no more:

* Israeli ID numbers (nine digits that pass the check digit, or follow "ID number" /
  "ת.ז." / "هوية"), payment card numbers (13-19 digits that pass the Luhn check), IBANs;
* phone numbers (Israeli and international), e-mail addresses;
* a name introduced as "my name is …" / "שמי …" / "קוראים לי …" / "اسمي …".

Names in running text cannot be found reliably without a model, and guessing would
remove words that are not names. So this lowers the risk and does not remove it; the
page for testers still tells them not to enter real people's details.
"""

from __future__ import annotations

import re

MASK = "***"

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]){11,30}\b")
_PHONE = re.compile(
    r"(?<![\d.])(?:\+|00)?(?:972|0)[ -]?\(?\d{1,2}\)?[ -]?\d{3}[ -]?\d{4}(?![\d])|(?<![\d.])\+\d[\d -]{8,14}\d(?!\d)"
)
_DIGITS_RUN = re.compile(r"(?<![\d.])\d(?:[ -]?\d){7,18}(?![\d])")
_ID_KEYWORD = re.compile(
    r"(?:ת\.?\s?ז\.?|תעודת\s+זהות|מספר\s+זהות|ID(?:\s+number)?|هوية|رقم\s+الهوية)\W{0,6}$",
    re.I,
)
_NAME_CUE = re.compile(
    r"((?:שמי(?:\s+הוא)?|קוראים\s+לי|اسمي|my\s+name\s+is|i\s*(?:am|'m)\s+called)\s+)(\S+(?:\s+(?!ו|و|and\b|i\b)\S+)?)",
    re.I,
)


def _luhn(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if flip:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        flip = not flip
    return total % 10 == 0


def valid_israeli_id(digits: str) -> bool:
    """The check digit of an Israeli ID number (nine digits, left-padded with zeros)."""
    if not digits.isdecimal() or not 5 <= len(digits) <= 9:
        return False
    digits = digits.zfill(9)
    total = 0
    for i, ch in enumerate(digits):
        d = int(ch) * (1 + i % 2)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def scrub(text: str | None) -> str:
    """``text`` with identifiers masked. Cheap enough to call on every message."""
    if not text:
        return text or ""
    out = _EMAIL.sub(MASK, text)
    out = _IBAN.sub(
        lambda m: MASK if m.group().upper().startswith("IL") else m.group(), out
    )
    out = _PHONE.sub(MASK, out)

    def number(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group())
        before = out_so_far[: match.start()]
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return MASK
        keyed = _ID_KEYWORD.search(before[-25:])
        # Nine digits that pass the check digit; after a keyword also eight (a leading
        # zero is often dropped) or nine that do not.
        if (len(digits) == 9 and (valid_israeli_id(digits) or keyed)) or (
            len(digits) == 8 and keyed
        ):
            return MASK
        return match.group()

    out_so_far = out
    out = _DIGITS_RUN.sub(number, out)
    out = _NAME_CUE.sub(lambda m: m.group(1) + MASK, out)
    return out
