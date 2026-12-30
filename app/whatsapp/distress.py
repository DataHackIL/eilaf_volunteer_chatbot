"""Does a message describe emotional distress? Plain word patterns, no model.

A yes only adds the emotional-support contact to the answer, so a false alarm costs
little and a miss is the worse error. The model is offered the same
contact on every answer and covers phrasings these patterns don't.
"""

from __future__ import annotations

import re

_PATTERNS = (
    # Hebrew. "חרד" alone is left out: it also starts "חרדי".
    r"לא (?:ישן|ישנ[הי]|נרד(?:ם|מת))(?!\w)",
    r"לא (?:מצליח|יכול|מסוגל)\w* (?:\w+ )?(?:לישון|להירדם|לתפקד|להפסיק לבכות)",
    r"חרד(?:ה|ות|תי)(?!\w)|פאניקה|סיוט|פלאשבק|טראומ|דיכאון|מדוכא|מצוקה",
    r"פחד|מפוחד|מבוהל|בוכ(?:ה|ים)(?!\w)|מתמוטט|אין לי כוח",
    r"להתאבד|אובדני|התאבדות|(?:רוצה|בא לי) למות|לפגוע בעצמי|לא רוצה לחיות",
    # Arabic, standard and Levantine
    r"(?:مش|ما|مو|لا|لم)\s+(?:\w+\s+){0,2}(?:ب?[أانيت]*نام|النوم)(?!\w)",
    r"خا[يئ]ف|خوف|مرعوب|كوابيس|كابوس|قلق|هلع|صدمة نفسية|مصدوم|اكتئاب|مكتئب|منهار|[أاب]بكي",
    r"انتحار|[أا]نتحر|بدي [أا]?موت|[أا]ؤذي (?:نفسي|حالي)",
    # English
    r"\b(?:can'?t|cannot|can not|haven'?t|not|unable to)\s+(?:\w+\s+)?(?:sleep|slept|cope|stop crying)",
    r"\b(?:anxi|panic|nightmare|flashback|trauma|depress|terrified|distress|suicid)",
    r"\b(?:scared|afraid|frightened|crying)\b|\bkill myself\b|\bhurt myself\b|\bwant to die\b",
)
_DISTRESS = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.I)


def described(text: str) -> bool:
    """True when ``text`` (Hebrew, Arabic or English) describes emotional distress."""
    return bool(_DISTRESS.search(text.replace("\u2019", "'")))
