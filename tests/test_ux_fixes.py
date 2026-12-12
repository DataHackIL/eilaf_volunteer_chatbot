"""Answer shaping, follow-up memory, error wording and the slow-reply notice."""

import time

import pytest

from app.channels import notify_if_slow
from app.i18n import TEXTS, ArabicText, EnglishText, HebrewText, Language
from app.whatsapp import answer, config, conversation
from chatbot.rag.documents.documents import Document
from chatbot.rag.generator import claude_api


class Gen:
    def __init__(self, text="answer", error=None):
        self.text, self.error, self.calls = text, error, []

    def generate(self, query, contexts, language="Hebrew"):
        self.calls.append(query)
        if self.error:
            raise self.error
        return self.text


class Pipe:
    def __init__(self, gen, empty=False):
        self.generator, self.empty, self.queries = gen, empty, []

    def retrieve(self, query, facts=None, context=None, **kw):
        self.queries.append(query)
        return (
            []
            if self.empty
            else [Document(text="t", source="s", id="s#0", citations=[])]
        )


@pytest.fixture(autouse=True)
def _no_store(monkeypatch):
    monkeypatch.setattr(conversation, "get_user_store", lambda: None)


def _ask(wa, text):
    conversation.reset(wa)
    conversation.handle_message(wa, text="שלום")
    return conversation.handle_message(wa, text=text)


def _use(monkeypatch, gen, **kw):
    pipe = Pipe(gen, **kw)
    monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
    return pipe


# --- clean_answer ---------------------------------------------------------------


def test_citation_numbers_and_markdown_are_removed():
    raw = "## זכויות\n**מגיע** לכם סיוע [1][3]. ראו [2, 4].\n- פריט\n* עוד\n---\n"
    out = answer.clean_answer(raw)
    assert "[" not in out and "**" not in out and "#" not in out
    assert "*זכויות*" in out and "*מגיע*" in out
    assert "• פריט" in out and "• עוד" in out
    assert "מגיע* לכם סיוע." in out  # the space before a removed marker closes up


def test_links_and_real_brackets_survive():
    out = answer.clean_answer("ראו https://x.org/a_b [אתר]")
    assert "https://x.org/a_b" in out and "[אתר]" in out


# --- errors and empty retrieval ---------------------------------------------------


def test_a_generator_failure_never_shows_the_raw_error(monkeypatch):
    _use(monkeypatch, Gen(error=RuntimeError("sk-ant-secret request_id=abc")))
    body = _ask("u1", "מה מגיע לי אחרי תאונה קשה?")[0].body
    assert HebrewText.GENERATOR_ERROR.value in body
    assert "sk-ant" not in body and "RuntimeError" not in body


def test_no_retrieval_answers_in_the_users_language_without_a_model_call(monkeypatch):
    gen = Gen()
    _use(monkeypatch, gen, empty=True)
    conversation.reset("u2")
    conversation.handle_message("u2", text="Hello there")
    body = conversation.handle_message("u2", text="what are my rights after an attack")[
        0
    ].body
    assert EnglishText.NO_INFO.value in body
    assert gen.calls == []


def test_support_line_is_added_only_when_configured(monkeypatch):
    _use(monkeypatch, Gen(), empty=True)
    assert "קו סיוע 123" not in _ask("u3", "שאלה ארוכה מספיק כאן")[0].body
    monkeypatch.setattr(
        config, "SUPPORT_TEXT", {"he": "קו סיוע 123", "ar": "", "en": ""}
    )
    assert "קו סיוע 123" in _ask("u3", "שאלה ארוכה מספיק כאן")[0].body
    conversation.reset("u3")
    assert "קו סיוע 123" in conversation.handle_message("u3", text="שלום")[0].body


# --- follow-ups -------------------------------------------------------------------


def test_a_short_follow_up_is_retrieved_with_the_previous_question(monkeypatch):
    gen = Gen("התשובה הראשונה")
    pipe = _use(monkeypatch, gen)
    _ask("u4", "מה הזכויות של נפגע תאונת עבודה קשה")
    conversation.handle_message("u4", text="ומה לגבי הילדים?")
    assert pipe.queries[-1] == "מה הזכויות של נפגע תאונת עבודה קשה ומה לגבי הילדים?"
    sent = gen.calls[-1]
    assert "שיחה קודמת" in sent and "התשובה הראשונה" in sent
    assert sent.rstrip().endswith("ומה לגבי הילדים?")


def test_a_long_question_stands_alone(monkeypatch):
    pipe = _use(monkeypatch, Gen())
    _ask("u5", "שאלה ראשונה על זכויות")
    long_q = "מה התנאים לקבלת מענק שיקום לנפגעי אלימות במשפחה ומתי מגישים"
    conversation.handle_message("u5", text=long_q)
    assert pipe.queries[-1] == long_q


def test_add_details_does_not_feed_the_answer_back_as_history(monkeypatch):
    gen = Gen("ישן")
    _use(monkeypatch, gen)
    _ask("u6", "מה מגיע לי אחרי פציעה")
    conversation.handle_message("u6", button_id="refine")
    conversation.handle_message("u6", text="נפצעתי בעבודה")
    assert "שיחה קודמת" not in gen.calls[-1]


def test_a_question_typed_after_add_details_is_a_new_question(monkeypatch):
    pipe = _use(monkeypatch, Gen())
    _ask("u7", "מה מגיע לי אחרי פציעה")
    conversation.handle_message("u7", button_id="refine")
    conversation.handle_message("u7", text="איפה מגישים בקשה לפיצוי כספי?")
    assert pipe.queries[-1].endswith("איפה מגישים בקשה לפיצוי כספי?")
    assert conversation._SESSIONS["u7"].context == conversation.DEFAULT_CONTEXT_ANCHOR


# --- session expiry ----------------------------------------------------------------


def test_an_expired_session_says_a_new_conversation_started(monkeypatch):
    _use(monkeypatch, Gen())
    _ask("u8", "שאלה ארוכה מספיק פה")
    conversation._SESSIONS["u8"].last_seen -= config.SESSION_TTL_SECONDS + 5
    assert (
        HebrewText.NEW_CONVERSATION.value
        in conversation.handle_message("u8", text="שלום")[0].body
    )


# --- the Claude head's cut-off answers ----------------------------------------------


def test_a_cut_off_answer_ends_on_a_full_sentence():
    text = "משפט ראשון שלם ומלא. משפט שני שלם גם הוא. משפט שלישי שנחת"
    out = claude_api._trim_cut_off(text)
    assert "שנחת" not in out
    assert out.endswith(". …")


# --- slow notice --------------------------------------------------------------------


def test_slow_notice_fires_only_when_the_work_is_slow():
    sent = []
    with notify_if_slow(sent.append, "wait", 0.05):
        time.sleep(0.2)
    assert sent == ["wait"]
    sent.clear()
    with notify_if_slow(sent.append, "wait", 0.3):
        pass
    time.sleep(0.4)
    assert sent == []


def test_slow_notice_off_at_zero_and_failures_are_swallowed():
    sent = []
    with notify_if_slow(sent.append, "wait", 0):
        time.sleep(0.05)
    assert sent == []

    def boom(_):
        raise RuntimeError

    with notify_if_slow(boom, "wait", 0.01):
        time.sleep(0.1)  # must not raise


# --- texts --------------------------------------------------------------------------


def test_every_button_title_fits_a_whatsapp_button():
    for lang in Language:
        t = TEXTS[lang]
        for name in (
            "SKIP",
            "ADD_DETAILS",
            "SHOW_SOURCES",
            "GENDER_FEMALE",
            "GENDER_MALE",
            "REPORT_APPROVE",
            "REPORT_CANCEL",
        ):
            assert len(getattr(t, name).value) <= 20, (lang, name)


def test_new_texts_exist_in_all_languages():
    for cls in (HebrewText, ArabicText, EnglishText):
        for name in ("NO_INFO", "SLOW_NOTICE", "NEW_CONVERSATION", "GENERATOR_ERROR"):
            assert getattr(cls, name).value
