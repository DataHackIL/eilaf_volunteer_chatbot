"""A seeded random walk through the whole conversation: whatever order people tap and type
things in, every turn must answer, with something readable and buttons Meta will accept."""

from __future__ import annotations

import random
import threading

import pytest

from app.whatsapp import config, conversation
from chatbot.rag.documents.documents import Document

DOC = Document(
    text="דמי פגיעה בשיעור 75% מהשכר. תביעה בתוך 12 חודשים.",
    source="work.json",
    id="work.json#1",
    citations=[{"text": "ביטוח לאומי", "url": "https://example.org/w"}],
)
LAYERED = (
    "[[SUMMARY]]\nזכאים לדמי פגיעה אם התביעה הוגשה בתוך 12 חודשים.\n[[ENTITLEMENTS]]\n• 75% מהשכר.\n"
    "[[HOW_TO_CLAIM]]\nמגישים תביעה.\n[[CONTACTS]]\nביטוח לאומי.\n[[CAVEATS]]\nמידע כללי."
)


class _Gen:
    def generate(self, query, contexts, language="Hebrew"):
        if "תקלה" in query:
            raise RuntimeError("down")
        if "הזיה" in query:
            return '[[SUMMARY]]\nמגיעים לך 99,999 ש"ח.'
        if "ריק" in query:
            return ""
        return LAYERED


class _Pipe:
    generator = _Gen()

    def retrieve(self, query, facts=None, context=None, **kw):
        return [DOC]


TEXTS = [
    "שלום",
    "מה מגיע לי",
    "מה מגיע לי אחרי פציעה קשה בעבודה",
    "ما هي حقوقي؟",
    "What am I entitled to after an accident?",
    "שפה",
    "התחל מחדש",
    "דיווח",
    "9",
    "😀",
    "",
    "   ",
    "הזיה מה מגיע לי",
    "תקלה כלשהי כאן",
    "ריק משהו",
    "כן",
    "25",
    "x" * 3000,
    "1",
    "2",
    "<b>hi</b>",
    "208123456 מה מגיע לי",
    "‮",
    "a\x00b שאלה על זכויות",
]
BUTTONS = [
    "lang:he",
    "lang:ar",
    "lang:en",
    "refine",
    "report:start",
    "restart",
    "help",
    "skip",
    "report:approve",
    "report:cancel",
    "clarify:violence",
    "clarify:accident",
    "clarify:hostile",
    "clarify:zzz",
    "details:1",
    "next:1",
    "more:1",
    "sources:1",
    "fb:1:up",
    "fb:1:down",
    "details:99",
    "details:²",
    "fb:x",
    "f",
    "m",
    "lang:xx",
    "",
    "x" * 200,
]


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    pipe = _Pipe()
    monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
    monkeypatch.setattr(conversation, "get_user_store", lambda: None)
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "USER_SALT", "")
    monkeypatch.setattr(config, "CLARIFY", True)
    monkeypatch.setattr(
        config, "SUPPORT_TEXT", {"he": "קו 1201", "ar": "خط 1201", "en": "Line 1201"}
    )
    conversation._SESSIONS.clear()
    yield
    conversation._SESSIONS.clear()


def _check(replies):
    assert replies
    for r in replies:
        assert r.body.strip()
        assert len(r.buttons or []) <= 3
        assert all(
            bid and title and len(title) <= 20 for bid, title in (r.buttons or [])
        )


def test_no_sequence_of_inputs_breaks_the_conversation():
    rng = random.Random(7)
    for user in range(40):
        wa = f"walker{user}"
        for _ in range(50):
            text, button = (
                (rng.choice(TEXTS), None)
                if rng.random() < 0.55
                else (None, rng.choice(BUTTONS))
            )
            if rng.random() < 0.1:
                text = button = None  # a voice note, an image
            _check(conversation.handle_message(wa, text, button))


def test_one_person_sending_many_messages_at_once_is_answered_each_time():
    errors = []

    def go(i):
        try:
            _check(
                conversation.handle_message("same-person", TEXTS[i % len(TEXTS)], None)
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(30)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
