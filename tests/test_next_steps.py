"""Per-message language, persisted sessions, and the retrieval eval script."""

import importlib.util
import json
from pathlib import Path

import pytest

from app.i18n import Language
from app.whatsapp import config, conversation
from app.whatsapp.sessions import SessionStore
from chatbot.rag.documents.documents import Document

_spec = importlib.util.spec_from_file_location(
    "eval_retrieval",
    Path(__file__).resolve().parents[1] / "scripts" / "eval_retrieval.py",
)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


class Gen:
    def __init__(self):
        self.languages = []

    def generate(self, query, contexts, language="Hebrew"):
        self.languages.append(language)
        return f"answer {len(self.languages)}"


class Pipe:
    def __init__(self):
        self.generator = Gen()

    def retrieve(self, query, facts=None, context=None, **kw):
        return [
            Document(
                text="t",
                source="s",
                id="s#0",
                citations=[{"text": "c", "url": "https://x.org"}],
            )
        ]


@pytest.fixture
def pipe(monkeypatch):
    p = Pipe()
    monkeypatch.setattr(conversation, "get_pipeline", lambda: p)
    monkeypatch.setattr(conversation, "get_user_store", lambda: None)
    return p


# --- language follows the message -------------------------------------------------


def test_language_follows_a_later_message(pipe):
    conversation.reset("l1")
    conversation.handle_message("l1", text="שלום")
    conversation.handle_message("l1", text="מה הזכויות שלי אחרי תאונה")
    conversation.handle_message("l1", text="ما هي حقوقي بعد حادث العنف")
    assert pipe.generator.languages == ["Hebrew", "Arabic"]


def test_short_messages_do_not_flip_the_language(pipe):
    conversation.reset("l2")
    conversation.handle_message("l2", text="שלום")
    conversation.handle_message("l2", text="מה הזכויות שלי אחרי תאונה")
    conversation.handle_message("l2", text="ok thanks")
    assert conversation._SESSIONS["l2"].language is Language.HEBREW


def test_an_explicit_choice_is_not_overridden_by_latin_text(pipe):
    conversation.reset("l3")
    conversation.handle_message("l3", text="שלום")
    conversation.handle_message("l3", button_id="lang:ar")
    conversation.handle_message("l3", text="kifak shu bidi esal 3an huquqi")
    assert conversation._SESSIONS["l3"].language is Language.ARABIC
    conversation.handle_message("l3", text="ما هي حقوقي بعد حادث العنف")
    assert conversation._SESSIONS["l3"].language is Language.ARABIC


# --- persisted sessions -------------------------------------------------------------


@pytest.fixture
def persisted(monkeypatch, tmp_path, pipe):
    store = SessionStore(tmp_path / "s.sqlite", ttl=3600)
    monkeypatch.setattr(conversation, "get_session_store", lambda: store)
    monkeypatch.setattr(config, "USER_SALT", "salt")
    monkeypatch.setattr(conversation, "get_user_store", lambda: _NoRecordStore())
    return store


class _NoRecordStore:
    def get(self, key):
        return None

    def touch(self, *a):
        pass


def test_a_restart_keeps_the_conversation(persisted, pipe):
    conversation.reset("p1")
    conversation.handle_message("p1", text="שלום")
    conversation.handle_message("p1", text="מה הזכויות של נפגע תאונת עבודה קשה")
    conversation._SESSIONS.clear()  # the process restarted
    replies = conversation.handle_message("p1", text="ומה לגבי הילדים?")
    # No welcome again: it went straight to answering, with the earlier answer as history.
    assert replies[0].body.startswith("תשובה")
    assert len(pipe.generator.languages) == 2
    assert (
        conversation._SESSIONS["p1"].history[0][0]
        == "מה הזכויות של נפגע תאונת עבודה קשה"
    )


def test_the_stored_record_has_no_phone_number_or_transcript(persisted, pipe):
    conversation.reset("972501234567")
    conversation.handle_message("972501234567", text="שלום")
    conversation.handle_message(
        "972501234567", text="מה הזכויות של נפגע תאונת עבודה קשה"
    )
    import sqlite3

    rows = (
        sqlite3.connect(persisted.path)
        .execute("SELECT key, payload FROM sessions")
        .fetchall()
    )
    assert len(rows) == 1
    key, payload = rows[0]
    assert "972501234567" not in key + payload and "transcript" not in payload


def test_restart_keyword_and_expiry_delete_the_record(persisted, pipe):
    conversation.reset("p2")
    conversation.handle_message("p2", text="שלום")
    conversation.handle_message("p2", text="מה הזכויות של נפגע תאונת עבודה קשה")
    assert persisted.purge(now=10**12) == 1
    conversation.handle_message("p2", text="התחל מחדש")
    assert persisted.purge(now=10**12) == 0  # nothing left to purge or restore


def test_a_stale_record_is_not_restored(persisted):
    persisted.save("k", {"language": "he"}, now=1000)
    assert persisted.load("k", now=1000 + 10)[0] == {"language": "he"}
    assert persisted.load("k", now=1000 + 3601) is None


def test_persistence_needs_a_salt(monkeypatch):
    monkeypatch.setattr(config, "PERSIST_SESSIONS", True)
    monkeypatch.setattr(config, "USER_SALT", "")
    assert any("EILAF_PERSIST_SESSIONS" in p for p in config.wiring_problems())


# --- retrieval eval -------------------------------------------------------------------


class EvalPipe:
    def __init__(self, ids):
        self.ids = ids

    def retrieve(self, q, **kw):
        return [
            Document(text=f"text of {i}", source=i.split("#")[0], id=i, citations=[])
            for i in self.ids
        ]


def test_eval_counts_hits_ranks_and_misses():
    gold = [
        {"question": "a", "expect": ["b.json#1"]},
        {"question": "b", "expect": ["zzz.json"]},
        {"question": "c", "expect_text": ["text of b.json#2"]},
    ]
    out = ev.evaluate(gold, EvalPipe(["a.json#0", "b.json#1", "b.json#2"]), k=3)
    ranks = {r["question"]: r["rank"] for r in out["rows"]}
    assert ranks == {"a": 2, "b": None, "c": 3}
    assert out["hit_rate"] == pytest.approx(2 / 3)
    assert out["mrr"] == pytest.approx((1 / 2 + 1 / 3) / 3)
    assert (
        ev.evaluate(gold, EvalPipe(["a.json#0", "b.json#1", "b.json#2"]), k=1)[
            "hit_rate"
        ]
        == 0
    )


def test_gold_is_built_from_approved_cases_only(tmp_path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        "\n".join(
            json.dumps(c, ensure_ascii=False)
            for c in [
                {"question": "q1", "verdict": "ok", "sources": ["s#1"]},
                {"question": "q1", "verdict": "ok", "sources": ["s#2"]},
                {"question": "q2", "verdict": "wrong", "sources": ["s#3"]},
                {"question": "q3", "verdict": "ok", "sources": []},
            ]
        ),
        encoding="utf-8",
    )
    assert ev.gold_from_cases(cases) == [{"question": "q1", "expect": ["s#1"]}]
    out = tmp_path / "gold.jsonl"
    assert ev.main(["--from-cases", str(cases), "-o", str(out)]) == 0
    assert len(ev.load_gold(out)) == 1


# --- bugs found in review ---------------------------------------------------------------


def test_followup_needs_a_cue_unless_very_short():
    from app.whatsapp import answer as a

    assert a.is_followup("ומה לגבי הילדים?")
    assert a.is_followup("והילדים?")
    assert a.is_followup("and what about my wife")
    assert not a.is_followup("מהי קצבת נכות לנפגע פעולת איבה")  # a new, short subject
    assert not a.is_followup("what is the grant for victims of hate crime")
    hist = [("שאלה קודמת", "תשובה")]
    assert (
        a.standalone_query("מהי קצבת נכות לנפגע פעולת איבה", hist)
        == "מהי קצבת נכות לנפגע פעולת איבה"
    )
    assert a.standalone_query("והילדים?", hist) == "שאלה קודמת והילדים?"


def test_citation_strip_leaves_years_alone():
    from app.whatsapp import answer as a

    assert a.clean_answer("חוק [2024] קובע [3].") == "חוק [2024] קובע."


def test_a_huge_pasted_message_is_capped(pipe):
    seen = []
    pipe.retrieve = lambda q, *a, **kw: (seen.append(q), [])[1]
    conversation.reset("c1")
    conversation.handle_message("c1", text="שלום")
    conversation.handle_message("c1", text="א" * 50000)
    assert len(seen[0]) <= conversation._MAX_QUESTION_CHARS + 10


def _meta_payload(msg_id, text="מה הזכויות שלי אחרי תאונה"):
    return {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {
                                    "from": "972500000001",
                                    "id": msg_id,
                                    "type": "text",
                                    "text": {"body": text},
                                }
                            ]
                        }
                    }
                ]
            }
        ]
    }


def test_meta_redelivery_is_answered_once_and_floods_are_dropped(monkeypatch):
    from fastapi.testclient import TestClient

    from app.channels import rate_limiter
    from app.whatsapp import server

    monkeypatch.setattr(config, "CHANNELS", ("meta",))
    monkeypatch.setattr(config, "APP_SECRET", "")
    server._SEEN.clear()
    handled = []
    monkeypatch.setattr(server, "_process", lambda *a: handled.append(a))
    client = TestClient(server.app)
    for _ in range(3):
        assert client.post("/webhook", json=_meta_payload("wamid.1")).status_code == 200
    assert len(handled) == 1
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 2)
    rate_limiter.cache_clear() if hasattr(rate_limiter, "cache_clear") else None
    for i in range(5):
        client.post("/webhook", json=_meta_payload(f"wamid.f{i}"))
    assert len(handled) <= 1 + 2


def test_a_voice_note_gets_a_text_only_notice(monkeypatch):
    from app.i18n import HebrewText
    from app.whatsapp import server

    sent = []
    monkeypatch.setattr(server, "_send", lambda to, reply: sent.append(reply.body))
    monkeypatch.setattr(server, "is_live", lambda wa: True)
    monkeypatch.setattr(
        conversation, "handle_message", lambda *a: pytest.fail("must not run")
    )
    monkeypatch.setattr(
        server, "handle_message", lambda *a: pytest.fail("must not run")
    )
    server._process("972500000002", None, None)
    assert sent == [HebrewText.TEXT_ONLY.value]


def test_a_crash_while_handling_still_answers_the_user_and_hides_the_number(
    monkeypatch, caplog
):
    from app.i18n import HebrewText
    from app.whatsapp import server

    sent = []
    monkeypatch.setattr(server, "_send", lambda to, reply: sent.append(reply.body))
    monkeypatch.setattr(
        server, "handle_message", lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with caplog.at_level("ERROR"):
        server._process("972501112233", "שאלה", None)
    assert sent == [HebrewText.GENERATOR_ERROR.value]
    assert "972501112233" not in caplog.text


def test_log_tag_is_short_and_stable():
    from app.channels import who

    assert who("972501112233") == who("972501112233") and len(who("972501112233")) == 8
    assert who("972501112233") != who("972501112244")


def test_retrieval_is_bounded(monkeypatch, pipe):
    import threading
    import time

    monkeypatch.setattr(conversation, "_RETRIEVAL_SLOTS", threading.BoundedSemaphore(1))
    active, peak = [0], [0]
    lock = threading.Lock()
    base = pipe.retrieve

    def slow(q, *a, **kw):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return base(q)

    pipe.retrieve = slow
    for i in range(4):
        conversation.reset(f"b{i}")
        conversation.handle_message(f"b{i}", text="שלום")
    threads = [
        threading.Thread(
            target=conversation.handle_message,
            args=(f"b{i}", "מה הזכויות שלי אחרי תאונה"),
        )
        for i in range(4)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert peak[0] == 1


def test_numbers_are_masked_in_messages_and_tracebacks():
    import io
    import logging

    from app.channels import RedactNumbers, redact_numbers

    assert (
        redact_numbers("To whatsapp:+972501112233 failed, code 63015")
        == "To whatsapp:[number] failed, code 63015"
    )
    assert redact_numbers("972 50-111-2233") == "[number]"
    assert redact_numbers("order 12345 on 2026-10-29") == "order 12345 on 2026-10-29"

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RedactNumbers())
    log = logging.getLogger("redact-test")
    log.addHandler(handler)
    log.propagate = False
    try:
        raise RuntimeError("400: 'To' number +972501112233 is not valid")
    except RuntimeError:
        log.exception("send failed for %s", "972501112233")
    out = stream.getvalue()
    assert "972501112233" not in out and "[number]" in out and "Traceback" in out


# --- sectioned answers --------------------------------------------------------------------

TAGGED = (
    "[[ENTITLEMENTS]]\n• קצבה חודשית [2]\n• מענק חד פעמי\n"
    "[[HOW_TO_CLAIM]]\n1. ממלאים טופס\n2. מצרפים אישורים\n"
    "[[CAVEATS]]\nהזכאות תלויה בנסיבות.\n"
)


class TaggedGen:
    def __init__(self, text=TAGGED):
        self.text = text

    def generate(self, query, contexts, language="Hebrew"):
        return self.text


def _tagged(monkeypatch, text=TAGGED):
    p = Pipe()
    p.generator = TaggedGen(text)
    monkeypatch.setattr(conversation, "get_pipeline", lambda: p)
    monkeypatch.setattr(conversation, "get_user_store", lambda: None)
    return p


def _ids(reply):
    return [b for b, _t in reply.buttons or []]


def test_parse_sections_and_fallbacks():
    from app.whatsapp import answer as a

    s = a.parse_sections(TAGGED)
    assert list(s) == ["ENTITLEMENTS", "HOW_TO_CLAIM", "CAVEATS"]
    assert a.parse_sections("תשובה רגילה בלי תגים") is None
    assert a.parse_sections("[[NOTE]]\n") is None  # a tag with nothing under it
    assert a.parse_sections("[[NOTE]]\nאין מידע") == {"NOTE": "אין מידע"}
    assert "[[" not in a.plain(TAGGED) and "קצבה חודשית" in a.plain(TAGGED)
    assert a.plain("טקסט רגיל") == "טקסט רגיל"


@pytest.mark.parametrize("tag", ["NOTE", "SUMMARY"])
def test_not_enough_information_never_stands_above_real_information(monkeypatch, tag):
    _tagged(monkeypatch, f"[[{tag}]]\nמצטער, אין מספיק מידע.\n" + TAGGED)
    conversation.reset("d0")
    conversation.handle_message("d0", text="שלום")
    replies = conversation.handle_message("d0", text="מה מגיע לי אחרי פציעה קשה בעבודה")
    assert "אין מספיק מידע" not in "".join(r.body for r in replies)
    assert "קצבה חודשית" in replies[0].body
    assert "אין מספיק מידע" not in conversation._SESSIONS["d0"].history[0][1]


def test_the_reply_holds_every_section_at_once_with_the_choices_last(monkeypatch):
    _tagged(monkeypatch)
    conversation.reset("d1")
    conversation.handle_message("d1", text="שלום")
    replies = conversation.handle_message("d1", text="מה מגיע לי אחרי פציעה קשה בעבודה")
    assert len(replies) == 3 and not replies[0].buttons
    assert _ids(replies[2]) == ["restart"]
    body = replies[0].body
    assert "[[" not in body and "[2]" not in body
    titles = ["*מה מגיע לכם*", "*איך מגישים*", "*חשוב לדעת*"]
    assert [ln for ln in body.split("\n") if ln in titles] == titles
    assert "מענק חד פעמי" in body and "ממלאים טופס" in body
    assert _ids(replies[1]) == ["refine", "sources:1", "report:start"]


def test_a_note_is_shown_when_there_is_nothing_else(monkeypatch):
    _tagged(monkeypatch, "[[NOTE]]\nלא מצאתי מידע על כך במקורות.")
    conversation.reset("d4")
    conversation.handle_message("d4", text="שלום")
    replies = conversation.handle_message("d4", text="שאלה על משהו שאין עליו מידע")
    assert "לא מצאתי מידע על כך במקורות." in replies[0].body
    assert _ids(replies[1]) == ["refine", "sources:1", "report:start"]


def test_an_untagged_answer_is_shown_as_it_is(monkeypatch):
    _tagged(monkeypatch, "תשובה רגילה ללא מבנה")
    conversation.reset("d5")
    conversation.handle_message("d5", text="שלום")
    replies = conversation.handle_message("d5", text="מה מגיע לי אחרי פציעה קשה בעבודה")
    assert len(replies) == 3 and "תשובה רגילה ללא מבנה" in replies[0].body


def test_a_tap_on_a_button_from_the_old_layout_is_harmless(monkeypatch):
    _tagged(monkeypatch)
    conversation.reset("d6")
    conversation.handle_message("d6", text="שלום")
    conversation.handle_message("d6", text="מה מגיע לי אחרי פציעה קשה בעבודה")
    for old in ("details:1", "next:1", "more:1"):
        assert conversation.handle_message("d6", button_id=old)[0].body.strip()


def test_the_start_over_button_clears_the_conversation_and_keeps_the_language(monkeypatch):
    _tagged(monkeypatch)
    conversation.reset("d9")
    conversation.handle_message("d9", text="hello")
    conversation.handle_message("d9", text="What am I entitled to after a serious injury")
    replies = conversation.handle_message("d9", button_id="restart")
    assert "Started fresh." in replies[0].body
    session = conversation._SESSIONS["d9"]
    assert session.history == [] and session.query == ""


def test_the_sources_message_repeats_the_other_choices(monkeypatch):
    _tagged(monkeypatch)
    conversation.reset("d10")
    conversation.handle_message("d10", text="שלום")
    conversation.handle_message("d10", text="מה מגיע לי אחרי פציעה קשה בעבודה")
    (reply,) = conversation.handle_message("d10", button_id="sources:1")
    assert _ids(reply) == ["refine", "report:start", "restart"]


def test_the_report_button_starts_the_same_consent_as_the_word(monkeypatch):
    _tagged(monkeypatch)
    conversation.reset("d8")
    conversation.handle_message("d8", text="שלום")
    conversation.handle_message("d8", text="מה מגיע לי אחרי פציעה קשה בעבודה")
    replies = conversation.handle_message("d8", button_id="report:start")
    assert _ids(replies[0]) == ["report:approve", "report:cancel"]


def test_followup_history_holds_the_plain_answer_not_the_tags(monkeypatch):
    _tagged(monkeypatch)
    conversation.reset("d7")
    conversation.handle_message("d7", text="שלום")
    conversation.handle_message("d7", text="מה מגיע לי אחרי פציעה קשה בעבודה")
    stored = conversation._SESSIONS["d7"].history[0][1]
    assert "[[" not in stored and "מענק חד פעמי" in stored


def test_the_prompt_asks_for_the_tagged_format():
    from app.whatsapp.answer import SECTION_ORDER
    from chatbot.rag.generator._prompt import build_system

    prompt = build_system("Hebrew")
    assert "[[SUMMARY]]" not in prompt and "[[NOTE]]" in prompt
    assert all(f"[[{k}]]" in prompt for k in SECTION_ORDER)
