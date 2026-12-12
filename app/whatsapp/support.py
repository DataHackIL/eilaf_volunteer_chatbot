"""Per-sentence support: which retrieved passage each sentence of an answer rests on.

A tester has to be able to see where an answer came from and whether it was made up.
This module takes the answer the model wrote (with its own ``[2]`` citation markers,
which ``clean_answer`` strips before the user sees it) and the passages it was given,
and reports for every sentence:

* the passages the model *said* it used (its markers),
* the passage that actually resembles the sentence most, and how much,
* a level: ``strong`` / ``medium`` / ``none``.

Two measures, both cheap:

* **lexical** (Hebrew answers): the share of the sentence's content words that appear
  in a passage, with Hebrew one-letter prefixes (ה ו ב ל מ כ ש) ignored. Deterministic.
* **embedding** (other languages, where the words cannot be compared with Hebrew
  sources): cosine similarity, computed by the caller and passed in.

This is an aid to a human reader, not a judge. A sentence the model added from its own
knowledge but phrased like a passage scores high; a faithful paraphrase can score low.
The thresholds below were not calibrated on real answers (that needs the real corpus and
model); ``calibrated`` says so in the report, and nothing here changes an answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

# Tags the generator wraps sections in ("[[SUMMARY]]") — structure, not sentences.
_TAG = re.compile(r"\[\[\s*[A-Z_]+\s*\]\]", re.I)
_MARKER = re.compile(r"\[(\d{1,2}(?:\s*[,،\-–]\s*\d{1,2})*)\]")
_MARKER_WITH_SPACE = re.compile(r"\s*" + _MARKER.pattern)
_LEADING_MARKERS = re.compile(r"^((?:\[\d{1,2}(?:\s*[,،\-–]\s*\d{1,2})*\]\s*)+)")
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d{1,2}[.)])\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")
_WORD = re.compile(r"\w+", re.UNICODE)
_MD = re.compile(r"[*_#`]+")

# Hebrew function words and the most common Arabic/English ones. Kept short on purpose:
# a word list this size removes the noise without hiding content words.
_STOP = frozenset(
    "של על את עם אל או גם כי אם לא כל זה זו זאת הוא היא הם הן אני אתה את אנו יש אין היה היו "
    "להיות כך אך רק עוד מאוד כמו אחר אשר מן עד בין לפי ללא אותו אותה שלו שלה "
    "في من على إلى عن مع أو هذا هذه ذلك هو هي لا ما التي الذي كان "
    "the a an of to in on for and or is are be was were that this with as by at it".split()
)
_PREFIXES = "והבלמכש"

# Share of a sentence's content words found in a passage / cosine of the sentence with a
# passage. Starting points, not calibrated (see module docstring).
LEXICAL_STRONG, LEXICAL_MEDIUM = 0.60, 0.35
EMBEDDING_STRONG, EMBEDDING_MEDIUM = 0.84, 0.78
MIN_CONTENT_WORDS = 3  # shorter than this is a heading or a stub, not a claim


def _norm(word: str) -> str:
    """A word without a Hebrew prefix letter (twice, for "ובה…"), lowercased."""
    word = word.lower()
    for _ in range(
        3
    ):  # 3 passes, so a word that loses a letter too many still matches itself
        if len(word) >= 4 and word[0] in _PREFIXES and "א" <= word[0] <= "ת":
            word = word[1:]
    return word


def content_words(text: str) -> list[str]:
    """The sentence's meaningful words, normalised, in order, without repeats."""
    seen: list[str] = []
    for raw in _WORD.findall(_MD.sub(" ", _MARKER.sub(" ", text or ""))):
        if raw.lower() in _STOP or len(raw) < 2:
            continue
        word = _norm(raw)
        if word not in _STOP and word not in seen:
            seen.append(word)
    return seen


def split_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """``[(sentence, [passage numbers the model cited]), ...]`` in reading order.

    Markers are taken off the sentence and returned beside it; a marker that follows the
    full stop belongs to the sentence before it.
    """
    merged: list[str] = []
    for line in _TAG.sub("\n", answer or "").splitlines():
        line = _BULLET.sub("", line).strip()
        for index, piece in enumerate(
            p.strip() for p in _SENTENCE_END.split(line) if p.strip()
        ):
            # "...sentence. [1, 3] Next one": the leading marker closes the sentence before it.
            lead = _LEADING_MARKERS.match(piece)
            if index and lead and merged:
                merged[-1] += " " + lead.group(1).strip()
                piece = piece[lead.end() :].strip()
            if piece:
                merged.append(piece)
    out: list[tuple[str, list[int]]] = []
    for piece in merged:
        cited: list[int] = []
        for group in _MARKER.findall(piece):
            cited += [int(n) for n in re.findall(r"\d+", group)]
        # The marker goes together with the space before it, so "...text [1]." closes up.
        out.append(
            (re.sub(r"\s+", " ", _MARKER_WITH_SPACE.sub("", piece)).strip(), cited)
        )
    return [(text, cited) for text, cited in out if text]


def _level(score: float, strong: float, medium: float) -> str:
    return "strong" if score >= strong else "medium" if score >= medium else "none"


def analyse(
    answer: str,
    passages: Sequence[str],
    *,
    hebrew: bool = True,
    similarity: Callable[[list[str], list[str]], list[list[float]]] | None = None,
) -> dict:
    """The per-sentence report for ``answer`` against ``passages`` (their texts, in order).

    ``hebrew``: the answer is in the corpus language, so words can be compared directly.
    ``similarity``: optional ``f(sentences, passages) -> matrix[sentence][passage]`` of
    cosines; used for the score when the answer is not Hebrew (and shown beside the
    lexical one when it is). Passage numbers in the report are 1-based, as in the
    model's markers.
    """
    items = split_sentences(answer)
    passage_words = [set(content_words(p)) for p in passages]
    sentences = [text for text, _ in items]
    sims: list[list[float]] | None = None
    if similarity and sentences and passages:
        try:
            sims = similarity(sentences, list(passages))
        except Exception:  # noqa: BLE001 — an aid must never break the answer path
            sims = None
    use_embedding = (not hebrew) and sims is not None
    rows: list[dict] = []
    for i, (text, cited) in enumerate(items):
        words = content_words(text)
        if len(words) < MIN_CONTENT_WORDS:
            continue
        lexical = [
            (len([w for w in words if w in pw]) / len(words)) if pw else 0.0
            for pw in passage_words
        ]
        emb = sims[i] if sims is not None else None
        scores = emb if use_embedding else lexical
        if not scores:
            continue
        best = max(range(len(scores)), key=scores.__getitem__)
        strong, medium = (
            (EMBEDDING_STRONG, EMBEDDING_MEDIUM)
            if use_embedding
            else (LEXICAL_STRONG, LEXICAL_MEDIUM)
        )
        cited_ok = [n for n in cited if 1 <= n <= len(scores)]
        cited_best = max((scores[n - 1] for n in cited_ok), default=None)
        rows.append(
            {
                "text": text,
                "cited": cited_ok,
                "best": best + 1,
                "score": round(scores[best], 3),
                "level": _level(scores[best], strong, medium),
                # What the model said vs. what the text shows: a marker whose passage
                # scores low is a citation that does not hold.
                "cited_score": None if cited_best is None else round(cited_best, 3),
                "cited_holds": None if cited_best is None else cited_best >= medium,
                "lexical": round(lexical[best], 3) if lexical else None,
                "embedding": None if emb is None else round(emb[best], 3),
            }
        )
    counts = {
        k: sum(1 for r in rows if r["level"] == k) for k in ("strong", "medium", "none")
    }
    return {
        "method": "embedding" if use_embedding else "lexical",
        "calibrated": False,
        "thresholds": {
            "strong": EMBEDDING_STRONG if use_embedding else LEXICAL_STRONG,
            "medium": EMBEDDING_MEDIUM if use_embedding else LEXICAL_MEDIUM,
        },
        "sentences": rows,
        "counts": counts,
        "uncited": sum(1 for r in rows if not r["cited"]),
    }
