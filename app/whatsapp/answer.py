"""Shaping an answer for a chat, and carrying a conversation's earlier turns.

Pure text functions, kept apart from the state machine so each can be tested on
its own.

* ``clean_answer`` — what the generator writes is not what a WhatsApp user should
  read: it cites passages as ``[2]`` (numbers the user never sees) and writes
  Markdown, which WhatsApp shows as literal ``**`` and ``##``.
* ``standalone_query`` / ``with_history`` — a follow-up like "and my children?"
  means nothing alone. Retrieval gets the previous question joined to it, and the
  generator gets the recent exchange, so both can tell what is being asked.
"""

from __future__ import annotations

import re

# "[2]", "[1, 3]", "[1][2]", with the space before it, so the sentence closes up.
_CITE = re.compile(r"\s*\[\d{1,2}(?:\s*[,،\-–]\s*\d{1,2})*\]")
_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*(.+?)\s*#*\s*$", re.MULTILINE)
_BULLET = re.compile(r"^(\s*)[-*+]\s+", re.MULTILINE)
_BLANKS = re.compile(r"\n{3,}")
_RULE = re.compile(r"^\s*([-*_]\s*){3,}$", re.MULTILINE)

# A very short message ("והילדים?") cannot stand alone; a longer one is a follow-up
# only when it opens with a connective ("ומה לגבי…", "and if…"). Joining every
# short question to the one before would drag an unrelated topic into retrieval
# whenever the user simply changes subject.
_FOLLOWUP_ALWAYS_WORDS = 3
_FOLLOWUP_MAX_WORDS = 8
_FOLLOWUP_CUES = (
    "גם",
    "אבל",
    "אז",
    "ואם",
    "מה לגבי",
    "ומה",
    "ואיך",
    "ולמה",
    "ומתי",
    "והאם",
    "כמה זמן",
    "كمان",
    "طيب",
    "وإذا",
    "وشو",
    "وكيف",
    "ماذا عن",
    "وماذا",
    "ومتى",
    "and",
    "also",
    "but",
    "so",
    "what about",
    "how about",
    "what if",
    "and if",
    "then",
)
_HISTORY_TURNS = 2
_HISTORY_ANSWER_CHARS = 600


def clean_answer(text: str) -> str:
    """The answer as WhatsApp renders it: no citation numbers, no Markdown syntax.

    ``**bold**`` becomes WhatsApp's ``*bold*``, a heading becomes a bold line, a
    ``-``/``*`` bullet becomes ``•``, and horizontal rules are dropped.
    """
    text = _CITE.sub("", text or "")
    text = _RULE.sub("", text)
    text = _HEADING.sub(lambda m: f"*{m.group(1).strip('*')}*", text)
    text = _BOLD.sub(lambda m: f"*{m.group(1) or m.group(2)}*", text)
    text = _BULLET.sub(r"\1• ", text)
    return _BLANKS.sub("\n\n", text).strip()


def is_followup(question: str) -> bool:
    words = question.split()
    if not words:
        return False
    if len(words) <= _FOLLOWUP_ALWAYS_WORDS:
        return True
    if len(words) > _FOLLOWUP_MAX_WORDS:
        return False
    lowered = question.strip().lower()
    if any(lowered.startswith(cue + " ") for cue in _FOLLOWUP_CUES):
        return True
    # Hebrew/Arabic attach "and" to the next word: "והילדים", "ومتى".
    return words[0][0] in "וو" and len(words[0]) > 2


def standalone_query(question: str, history: list[tuple[str, str]]) -> str:
    """The text to retrieve with: a short follow-up is joined to the question before."""
    if history and is_followup(question):
        return f"{history[-1][0]} {question}"
    return question


def with_history(question: str, history: list[tuple[str, str]], note: str) -> str:
    """The question as the generator gets it, with the recent exchange above it.

    ``note`` is the label for the earlier-conversation block (the prompt tells the
    model to use that block only to understand the question, never as a source).
    """
    recent = history[-_HISTORY_TURNS:]
    if not recent:
        return question
    lines = [note]
    for asked, answered in recent:
        lines.append(f"- {asked}")
        lines.append(f"  → {answered[:_HISTORY_ANSWER_CHARS]}")
    return "\n".join(lines) + f"\n\n{question}"


# --- sectioned answers ----------------------------------------------------------------
# The generator is asked for tagged sections (see chatbot.rag.generator._prompt). There is
# no summary: it used to say "not enough information" above sections that did hold some.
# A [[NOTE]] stands in only when there is nothing else to say.

SECTION_ORDER = ("ENTITLEMENTS", "HOW_TO_CLAIM", "CONTACTS", "CAVEATS")
# Tolerant of case and spaces ("[[ summary ]]"): a model that drifts a little should
# still be parsed, and above all its tags must never reach the user as text.
_TAG = re.compile(
    r"\[\[\s*(NOTE|SUMMARY|ENTITLEMENTS|HOW_TO_CLAIM|CONTACTS|CAVEATS)\s*\]\]", re.I
)


def parse_sections(text: str) -> dict[str, str] | None:
    """``{"ENTITLEMENTS": ..., "CONTACTS": ...}`` from a tagged answer, or None if it has
    no tags or nothing under them (the caller then shows the text as it is).

    A ``NOTE`` ("the sources don't say") is kept only when no section says what the
    person is entitled to or how to claim it: code, not the model, makes sure it never
    stands above real information. A stray ``SUMMARY`` counts as a note.
    """
    parts = _TAG.split(text or "")
    sections: dict[str, str] = {}
    for tag, body in zip(parts[1::2], parts[2::2]):
        tag, body = tag.upper(), body.strip()
        tag = "NOTE" if tag == "SUMMARY" else tag
        if body and tag not in sections:
            sections[tag] = body
    if "ENTITLEMENTS" in sections or "HOW_TO_CLAIM" in sections:
        sections.pop("NOTE", None)
    return sections or None


def plain(text: str) -> str:
    """A tagged answer as ordinary text (tags dropped), for logs, history and reruns."""
    sections = parse_sections(text)
    if sections is None:
        return _TAG.sub("", text or "").strip()
    return "\n\n".join(
        sections[k] for k in ("NOTE", *SECTION_ORDER) if k in sections
    )


def full_details(sections: dict[str, str], titles: dict[str, str]) -> str:
    """Every section but the contacts (a message of their own), titled in bold."""
    parts = [sections["NOTE"]] if "NOTE" in sections else []
    parts += [
        f"*{titles[k]}*\n{sections[k]}"
        for k in SECTION_ORDER
        if k != "CONTACTS" and k in sections
    ]
    return "\n\n".join(parts)


# --- numbers must come from the sources ------------------------------------------------
# A wrong amount, deadline or phone number is the costliest thing this bot can say to
# someone in a crisis, and it is exactly what a language model invents most fluently.
# So every figure in an answer has to appear in the passages the answer was built from
# (or in the question); a sentence with a figure that does not is removed.

_NUMBER = re.compile(r"\d+(?:[.,\-/:]\d+)*")
_SEPARATORS = re.compile(r"[.,\-/:]")
_SENTENCE_END = re.compile(r"(?<=[.!?։؟])\s+")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_THOUSANDS = re.compile(r"^\d{1,3}(?:,\d{3})+$")

# What a figure measures. "50 days" in a source must not vouch for "50 shekels" or "50
# months" in the answer, so a figure is matched together with its exact unit (shekel and
# dollar, day and year, are different units), and with what it is about: the words just
# before it in the answer must appear in the source sentence that states the figure.
_UNITS = {
    "ils": ("שקל", 'ש"ח', "ש״ח", "₪", "nis", "shekel", "שח", "شيكل", "شواكل", "شيقل"),
    "usd": ("דולר", "dollar", "usd", "$", "دولار"),
    "eur": ("אירו", "יורו", "euro", "eur", "€", "يورو"),
    "hour": ("שעה", "שעות", "hour", "ساعة", "ساعات"),
    "day": ("יום", "ימים", "day", "يوم", "أيام", "ايام"),
    "week": ("שבוע", "שבועות", "week", "أسبوع", "اسبوع", "أسابيع"),
    "month": ("חודש", "חודשים", "month", "شهر", "أشهر", "اشهر"),
    "year": ("שנה", "שנים", "שנתיים", "year", "سنة", "سنوات", "عام", "أعوام"),
    "percent": ("%", "אחוז", "percent", "بالمئة", "بالمائة", "٪"),
}
_SYMBOLS = {"₪": "ils", "$": "usd", "€": "eur"}
_WORD = r"[^\W\d_](?:[^\W\d_]|[\"'״׳])*"
_UNIT_WINDOW = re.compile(rf"^\W{{0,2}}({_WORD}|[%₪٪$€])(?:\s+({_WORD}))?", re.U)
# Words that say nothing about *which* entitlement a figure belongs to.
_NOT_TOPIC = {
    "מקבלים",
    "מקבל",
    "מקבלת",
    "ניתן",
    "ניתנת",
    "משולם",
    "משולמת",
    "יינתן",
    "תינתן",
    "זכאות",
    "מגיעה",
    "מגיעים",
    "מגיע",
    "לך",
    "לכם",
    "לו",
    "לה",
    "זכאי",
    "זכאית",
    "זכאים",
    "תקבל",
    "תקבלו",
    "יקבל",
    "של",
    "עד",
    "הוא",
    "היא",
    "הם",
    "את",
    "על",
    "עם",
    "או",
    "גם",
    "כל",
    "רק",
    "אם",
    "כי",
    "לפי",
    "בסך",
    "סך",
    "הכל",
    "בערך",
    "כ",
    "מענק",
    "סכום",
    "סיוע",
    "תשלום",
    "קצבה",
    "גובה",
    "שקל",
    "שקלים",
    "ימים",
    "יום",
    "חודשים",
    "חודש",
    "שנים",
    "שנה",
    "לתקופה",
    "בתוך",
    "תוך",
    "במשך",
    "אחוז",
    "the",
    "of",
    "up",
    "to",
    "a",
    "an",
    "is",
    "are",
    "you",
    "for",
    "in",
    "هو",
    "من",
    "إلى",
    "على",
    "في",
    "لك",
    "حتى",
}
_CONDITION = re.compile(
    r"מותנ|בתנאי|תנאי|רק אם|רק מי|רק למי|רק מי ש|בכפוף|בתוך|תוך|עד ל|לא יאוחר|לפני ש|אלא אם|למעט|פרט ל|"
    r"conditional|provided|only if|only those|unless|except|must|within|deadline|no later|before|"
    r"مشروط|بشرط|شريطة|فقط|إلا إذا|الا اذا|باستثناء|خلال|ضمن|لا يتجاوز|قبل",
    re.I,
)


def _kind(following: str, preceding: str = "") -> str | None:
    """The unit of the figure: the words right after it, or a currency symbol before it."""
    m = _UNIT_WINDOW.match(following)
    words = [w.lower() for w in (m.groups() if m else ()) if w]
    for ch in preceding.strip()[-1:]:
        if ch in _SYMBOLS:
            return _SYMBOLS[ch]
    for w in words:
        for cand in (w, w[1:]):  # Hebrew/Arabic one-letter prefixes (ב, ל, ה, ו)
            for kind, stems in _UNITS.items():
                if any(cand.startswith(st) for st in stems):
                    return kind
    return None


def _topic_words(text: str) -> set[str]:
    """Content words of ``text``: no generic words, a one-letter prefix (ב ל ה ו כ) also
    tried without it, so "לדיור" and "דיור" meet."""
    out = set()
    for w in re.findall(_WORD, text.lower()):
        if w in _NOT_TOPIC or len(w) < 3:
            continue
        out.add(w)
        if len(w) > 3 and w[0] in "בלהוכ":
            out.add(w[1:])
    return out - _NOT_TOPIC


_MONEY = {"ils", "usd", "eur"}


def _script(word: str) -> str:
    return (
        "he"
        if re.search(r"[\u0590-\u05ff]", word)
        else "ar"
        if re.search(r"[\u0600-\u06ff]", word)
        else "en"
    )


def _same_topic(about: set[str], source_words: set[str]) -> bool:
    """Some topic word is shared. If the source sentence is in another language than the
    question's words (translated retrieval), words cannot be compared: assume a match."""
    if about & source_words:
        return True
    scripts = {_script(w) for w in about}
    return not any(_script(w) in scripts for w in source_words)


def _norm(token: str) -> str:
    """Thousands commas are formatting (5,000 = 5000); dots are not (1.50 != 150);
    a dashed or slashed token (a phone number) is compared without its separators."""
    if _THOUSANDS.match(token):
        return token.replace(",", "")
    if re.search(r"[\-/:]", token) and not re.search(r"\.", token):
        return _SEPARATORS.sub("", token)
    return token


def _figures(text: str) -> dict[tuple[str, str | None], list[set[str]]]:
    """``{(figure, unit): [topic words of each sentence that states it]}``; every figure
    is also listed with unit ``None``."""
    out: dict[tuple[str, str | None], list[set[str]]] = {}
    text = (text or "").translate(_ARABIC_DIGITS)
    for sentence in _SENTENCE_END.split(text):
        words = _topic_words(_NUMBER.sub(" ", sentence))
        for m in _NUMBER.finditer(sentence):
            tok = m.group()
            kind = _kind(
                sentence[m.end() : m.end() + 40],
                sentence[max(0, m.start() - 3) : m.start()],
            )
            for variant in {tok, _norm(tok)}:
                out.setdefault((variant, None), []).append(words)
                if kind:
                    out.setdefault((variant, kind), []).append(words)
    return out


def _significant(token: str, kind: str | None = None) -> bool:
    """A figure worth checking: two digits or more, or any number with a unit (a
    deadline of "7 days" matters). Lone digits ("3 steps") are too often prose, and a
    bare check on them would remove good text."""
    return len(_SEPARATORS.sub("", token)) >= 2 or kind is not None


def _grounded(
    token: str, known: dict, kind: str | None = None, about: set[str] | None = None
) -> bool:
    """The figure (with its unit) is stated in a source sentence that shares a topic word
    with the words before it in the answer (when it has any)."""
    variants = {token, _norm(token)}
    sentences = [w for v in variants for w in known.get((v, kind), [])]
    if sentences:
        # What an *amount* is for must match; deadlines and percentages are not
        # compared by topic (a verb or a conjunction would raise false alarms).
        if kind not in _MONEY or not about:
            return True
        return any(_same_topic(about, w) for w in sentences)
    if kind:
        parts = [p for p in re.split(r"[\-/:]", token) if p]
        return len(parts) > 1 and all(_grounded(p, known, kind, about) for p in parts)
    parts = [p for p in re.split(r"[\-/:]", token) if p]  # "30-60" from "30" and "60"
    return len(parts) > 1 and all(
        not _significant(p) or _grounded(p, known) for p in parts
    )


def _why(token: str, known: dict, kind: str | None, about: set[str]) -> str:
    """Why a figure was not supported: absent / unit / topic."""
    variants = {token, _norm(token)}
    if not any((v, None) in known for v in variants):
        return "absent"
    if kind and not any((v, kind) in known for v in variants):
        return "unit"
    return "topic"


def ground_report(answer: str, sources: list[str]) -> tuple[str, list[str], list[dict]]:
    """``(answer, removed, details)``. ``details`` has one entry per figure that was not
    supported: ``figure``, the ``sentence`` it was in, and the ``reason``: ``absent``
    (no source states it), ``unit`` (a source has the number, with another unit),
    ``topic`` (a source has the amount, for something else) or ``condition`` (the
    sentence states a condition or deadline, so the whole answer was withheld)."""
    known = _figures(" ".join(sources))
    details: list[dict] = []
    dropped_condition = False

    def keep(sentence: str) -> bool:
        nonlocal dropped_condition
        text = sentence.translate(_ARABIC_DIGITS)
        bad = []
        for m in _NUMBER.finditer(text):
            tok = m.group()
            kind = _kind(
                text[m.end() : m.end() + 40], text[max(0, m.start() - 3) : m.start()]
            )
            before = " ".join(re.findall(_WORD, text[: m.start()])[-3:])
            about = _topic_words(before)
            if _significant(tok, kind) and not _grounded(tok, known, kind, about):
                bad.append(tok)
                details.append(
                    {
                        "figure": tok,
                        "sentence": sentence.strip(),
                        "reason": _why(tok, known, kind, about),
                    }
                )
        if bad and _CONDITION.search(sentence):
            dropped_condition = True
            for d in details[-len(bad) :]:
                d["reason"] = "condition"
        return not bad

    def clean(body: str) -> str:
        lines = []
        for line in body.split("\n"):
            kept = [x for x in _SENTENCE_END.split(line) if keep(x)]
            if kept or not line.strip():
                lines.append(" ".join(kept))
        return "\n".join(lines)

    pieces = _TAG.split(answer or "")
    # split() with one group alternates text, tag, text...; tags are re-emitted verbatim.
    out = []
    for i, piece in enumerate(pieces):
        out.append(f"[[{piece.upper()}]]" if i % 2 else clean(piece))
    result = "".join(out)
    removed = [d["figure"] for d in details]
    if not removed:
        return answer, [], []
    visible = _TAG.sub("", result).strip()
    if not visible or dropped_condition:
        return "", removed, details
    return re.sub(r"\n{3,}", "\n\n", result).strip(), removed, details


def ground_numbers(answer: str, sources: list[str]) -> tuple[str, list[str]]:
    """``(answer, removed)``: the answer without sentences that state a figure the
    sources do not support; ``removed`` lists those figures.

    Supported means: the same number, the same unit, in a source sentence about the same
    thing. Tags are kept, only the text between them is checked. If removal would leave
    nothing, or removes a sentence that states a condition or deadline (the entitlement
    around it would then read as unconditional), the answer is returned empty and the
    caller says it could not verify an answer instead of showing what was found unreliable.
    """
    text, removed, _ = ground_report(answer, sources)
    return text, removed


# --- retrieval in the corpus' language --------------------------------------------------
_HEBREW = re.compile(r"[֐-׿]")
_LETTER = re.compile(r"[^\W\d_]")


def needs_translation(question: str) -> bool:
    """True when a question is mostly not Hebrew, i.e. the corpus' language."""
    letters = len(_LETTER.findall(question or ""))
    if letters < 8:
        return False
    return len(_HEBREW.findall(question)) / letters < 0.2


# --- a question that names nothing ---------------------------------------------------------
# "What am I entitled to?" fits every victim and no passage in particular; answering it
# gives the generic page. One question back ("what happened?") sharpens retrieval more
# than any tuning. Only questions made entirely of function words are ambiguous: a topic
# word of any kind ("compensation", "work", "my child") means the person has said
# something to retrieve with.

_GENERIC = frozenset(
    """
    מה מי איך מתי איפה למה האם אני אתה את אנחנו שלי לי לנו אותי מגיע מגיעה מגיעים זכות זכויות זכויותיי
    זכאי זכאית זכאים זכאות רוצה רוצים צריך צריכה צריכים לדעת לקבל יש אפשר עזרה סיוע תמיכה מידע על של עם
    בבקשה תודה שלום היי הי לעזור יכול יכולה כל משהו עוד גם זה זאת נפגע נפגעת נפגעי נפגעים קורבן עבירה
    עבירות שאלה אפשר אולי רק כדי לפי לגבי בנוגע
    شو ما ماذا كيف متى وين هل أنا انا حقوقي حقوق لي إلي الي بدي أريد اريد اعرف أعرف مساعدة مساعده دعم معلومات
    عن على ضحية جريمة يحق بحق ساعدوني ساعدني مرحبا سؤال ممكن هي هو أعمل اعمل أسوي بدنا بدك ايش
    what are is my rights right i am a an the do does have can help need want to know victim of crime
    entitled me get how about please information support hi hello and for if what's i'm
    """.split()
)
_WORD = re.compile(r"[\w']+", re.UNICODE)
_HE_PREFIXES = "והלבכשמ"


def is_ambiguous(question: str) -> bool:
    """True when nothing in a short question says what happened or what it is about."""
    words = [w.lower() for w in _WORD.findall(question or "")]
    if not words or len(words) > 8:
        return False

    def generic(w: str) -> bool:
        if w in _GENERIC:
            return True
        # Hebrew glues "and / the / to / in" onto the word: "והזכויות", "לקבל".
        return (
            len(w) > 2
            and w[0] in _HE_PREFIXES
            and (
                w[1:] in _GENERIC or (len(w) > 3 and w[2:] in _GENERIC and w[1] in "הל")
            )
        )

    return all(generic(w) for w in words)
