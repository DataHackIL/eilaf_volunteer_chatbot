"""Emotional support reaches anyone who describes distress, in the contacts section only."""

from __future__ import annotations

import json

import pytest

from app.i18n import TEXTS, Language
from app.whatsapp import config, conversation, distress
from chatbot.rag.contacts import JsonContactStore
from chatbot.rag.documents import Document


@pytest.mark.parametrize(
    "text",
    [
        "ראיתי מישהו נורה ליד הבית שלי ומאז אני לא ישן",
        "אני לא מצליחה לישון מאז האירוע",
        "הבת שלי סובלת מחרדה וסיוטים",
        "אני רוצה למות",
        "من وقت الحادث ما عم نام",
        "أنا خائف ولا أستطيع النوم",
        "I saw a shooting and I can't sleep",
        "I can’t cope anymore",
        "my son has panic attacks",
    ],
)
def test_distress_is_recognised(text):
    assert distress.described(text)


@pytest.mark.parametrize(
    "text",
    [
        "איך מגישים בקשה לסיוע משפטי?",
        "אני חרדי מירושלים, מה מגיע לי?",
        "נשברה לי היד בתקיפה",
        "ما هي حقوقي في المحكمة؟",
        "How do I apply for compensation?",
    ],
)
def test_an_ordinary_question_is_not_distress(text):
    assert not distress.described(text)


class _Gen:
    def __init__(self, text):
        self.text = text

    def generate(self, query, contexts, language="Hebrew", contacts=None):
        if self.text is None:
            raise RuntimeError("quota")
        return self.text


class _Pipe:
    def __init__(self, text, found=True):
        self.generator = _Gen(text)
        self.found = found

    def retrieve(self, *args, **kw):
        return [Document(text="מידע כללי", source="s", id="s#0")] if self.found else []


@pytest.fixture
def ask(tmp_path, monkeypatch):
    path = tmp_path / "contacts.json"
    eran = {
        "id": "c-1201",
        "kind": "hotline",
        "names": {"he": 'ער"ן'},
        "channels": [{"kind": "phone", "canonical": "1201", "display": "1201"}],
    }
    path.write_text(json.dumps({"entities": [eran]}, ensure_ascii=False), "utf-8")
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "SUPPORT_CONTACT", "c-1201")
    monkeypatch.setattr(conversation, "get_user_store", lambda: None)
    monkeypatch.setattr(
        conversation, "get_contact_store", lambda: JsonContactStore(path)
    )
    conversation._SESSIONS.clear()

    def run(pipe, text):
        monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
        conversation.handle_message("d", text="שלום")
        return conversation.handle_message("d", text=text)

    yield run
    conversation._SESSIONS.clear()


T = TEXTS[Language.HEBREW]
SAD = "ראיתי מישהו נורה ליד הבית שלי ומאז אני לא ישן"


@pytest.mark.parametrize("answer", ["[[SUMMARY]]\nאין מידע על עדים.", "אין מידע על עדים."])
def test_the_card_is_in_the_section_and_the_first_message_points_to_it(ask, answer):
    replies = ask(_Pipe(answer), SAD)
    assert "1201" not in replies[0].body
    assert T.EMOTIONAL_SUPPORT.value.format(button=T.DETAILS_BUTTON.value) in replies[0].body
    button = next(b for b, title in replies[-1].buttons if title == T.DETAILS_BUTTON.value)
    details = conversation.handle_message("d", button_id=button)
    section = [r.body for r in details if "1201" in r.body]
    assert len(section) == 1 and section[0].startswith(f"*{T.SECTION_CONTACTS.value}*")


@pytest.mark.parametrize("pipe", [_Pipe("x", found=False), _Pipe(None)])
def test_with_no_answer_the_section_is_sent_on_its_own(ask, pipe):
    bodies = [r.body for r in ask(pipe, SAD)]
    assert "1201" not in bodies[0]
    assert bodies[1].startswith(f"*{T.SECTION_CONTACTS.value}*") and "1201" in bodies[1]


def test_an_ordinary_question_gets_no_support_contact(ask):
    replies = ask(_Pipe("[[SUMMARY]]\nתשובה."), "איך מגישים בקשה לסיוע משפטי במשפט פלילי?")
    assert not any("1201" in r.body for r in replies)
    assert "קשה לכם" not in replies[0].body


def test_empty_setting_turns_it_off(ask, monkeypatch):
    monkeypatch.setattr(config, "SUPPORT_CONTACT", "")
    assert not any("1201" in r.body for r in ask(_Pipe("x", found=False), SAD))
