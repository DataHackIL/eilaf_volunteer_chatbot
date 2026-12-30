"""Corpus freshness, the clarifying question, the general-information footer, and the
removal of personal details before anything is stored."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from app.i18n import TEXTS, Language
from app.whatsapp import answer, config, conversation, freshness_check, pii
from chatbot.rag.documents import freshness
from chatbot.rag.documents.documents import Document, load_documents

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # a dataclass resolves its annotations through its module
    spec.loader.exec_module(mod)
    return mod


TODAY = date(2026, 10, 29)


def _d(days):
    return (TODAY - timedelta(days=days)).isoformat()


# --- freshness: status ----------------------------------------------------------------


def test_status_fresh_stale_expired_undated():
    assert freshness.status({"reviewed_at": _d(10)}, TODAY, 365) == "fresh"
    assert freshness.status({"reviewed_at": _d(400)}, TODAY, 365) == "stale"
    assert (
        freshness.status({"reviewed_at": _d(10), "valid_until": _d(1)}, TODAY, 365)
        == "expired"
    )
    assert freshness.status({}, TODAY, 365) == "undated"
    assert freshness.status({"reviewed_at": "garbage"}, TODAY, 365) == "undated"


def test_a_rescrape_does_not_make_an_unreviewed_passage_fresh():
    meta = {"retrieved_at": _d(5), "reviewed_at": _d(500)}
    assert freshness.as_of(meta) == TODAY - timedelta(days=500)
    assert freshness.status(meta, TODAY, 365) == "stale"
    assert freshness.as_of({"retrieved_at": _d(5)}) == TODAY - timedelta(days=5)


# --- freshness: manifest, loader, audit -----------------------------------------------


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "a.json").write_text(
        json.dumps({"type": "x", "children": [{"title": "t", "text": "טקסט א"}]}),
        encoding="utf-8",
    )
    (tmp_path / "b.json").write_text(
        json.dumps({"type": "x", "children": [{"title": "t", "text": "טקסט ב"}]}),
        encoding="utf-8",
    )
    (tmp_path / "freshness.json").write_text(
        json.dumps(
            {
                "default": {"reviewed_at": _d(30)},
                "files": {
                    "b.json": {
                        "reviewed_at": _d(800),
                        "valid_until": _d(2),
                        "note": "law changed",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_loader_stamps_documents_and_skips_the_manifest(corpus):
    docs = load_documents(corpus)
    assert docs and all(d.source != "freshness.json" for d in docs)
    by = {d.source: d for d in docs}
    assert by["a.json"].meta["reviewed_at"] == _d(30)
    assert by["b.json"].meta["valid_until"] == _d(2)


def test_a_broken_manifest_does_not_take_the_corpus_down(corpus):
    (corpus / "freshness.json").write_text("{not json", encoding="utf-8")
    assert load_documents(corpus)
    assert freshness.load_manifest(corpus) == {}


def test_audit_and_report_name_what_needs_review(corpus):
    a = freshness.audit(corpus, TODAY, 365)
    assert {f.name: f.status for f in a.files} == {
        "a.json": "fresh",
        "b.json": "expired",
    }
    assert a.needs_attention
    text = freshness.report(a)
    assert "b.json" in text and "Expired" in text


def test_summarize_is_none_when_everything_is_current(tmp_path):
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "freshness.json").write_text(
        json.dumps({"default": {"reviewed_at": _d(1)}}), encoding="utf-8"
    )
    assert freshness_check.summarize(freshness.audit(tmp_path, TODAY)) is None


def test_weekly_check_alerts_with_the_files(corpus, monkeypatch):
    sent = []
    monkeypatch.setattr(freshness_check.stats, "_send_alert", sent.append)
    text = freshness_check.run_once(corpus, TODAY)
    assert text and "b.json" in text and sent == [text]


def test_background_check_is_off_at_zero(monkeypatch):
    monkeypatch.setattr(config, "FRESHNESS_CHECK_DAYS", 0)
    assert freshness_check.start_background() is None


def test_cli_stamp_writes_the_manifest_and_refuses_unknown_files(corpus):
    cli = _script("corpus_freshness")
    cli.stamp(corpus, ["b.json"], date(2026, 10, 29), valid_until=date(2027, 10, 1))
    entry = json.loads((corpus / "freshness.json").read_text(encoding="utf-8"))[
        "files"
    ]["b.json"]
    assert (
        entry["reviewed_at"] == "2026-10-29"
        and entry["valid_until"] == "2027-10-01"
        and entry["note"] == "law changed"
    )
    with pytest.raises(SystemExit):
        cli.stamp(corpus, ["nope.json"], TODAY)


def test_cli_fail_flag_sets_the_exit_code(corpus, capsys):
    cli = _script("corpus_freshness")
    assert cli.main(["--dir", str(corpus), "--fail"]) == 1
    assert cli.main(["--dir", str(corpus)]) == 0


def test_the_weekly_report_gets_a_corpus_section(corpus):
    wr = _script("weekly_report")
    assert "Corpus freshness" in wr._corpus_section(corpus, 365)
    assert wr._corpus_section(corpus / "missing", 365) == ""


# --- freshness in an answer ----------------------------------------------------------


class _Gen:
    def generate(self, query, contexts, language="Hebrew"):
        return "[[SUMMARY]]\nסיכום\n[[HOW_TO_CLAIM]]\nממלאים טופס"


class _Pipe:
    def __init__(self, metas):
        self.generator = _Gen()
        self.metas = metas

    def retrieve(self, query, facts=None, context=None, **kw):
        return [
            Document(text="t", source=f"s{i}", id=f"s{i}#0", meta=m)
            for i, m in enumerate(self.metas)
        ]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "IS_DEV", False)
    monkeypatch.setattr(config, "USER_SALT", "")
    monkeypatch.setattr(config, "GROUND_NUMBERS", False)
    monkeypatch.setattr(config, "SUPPORT_HE", "", raising=False)
    monkeypatch.setattr(conversation, "get_user_store", lambda: None)
    conversation._SESSIONS.clear()
    yield
    conversation._SESSIONS.clear()


def _ask(monkeypatch, metas, who="f1", text="מה מגיע לי אחרי פציעה קשה בעבודה"):
    monkeypatch.setattr(conversation, "get_pipeline", lambda: _Pipe(metas))
    conversation.handle_message(who, text="שלום")
    return conversation.handle_message(who, text=text)


def _today():
    # The app compares against the UTC date; the local date differs from it for a few hours a day.
    return datetime.now(UTC).date()


def _recent():
    return {"reviewed_at": (_today() - timedelta(days=5)).isoformat()}


def test_every_answer_carries_the_general_information_line(env, monkeypatch):
    body = _ask(monkeypatch, [_recent()])[0].body
    assert TEXTS[Language.HEBREW].GENERAL_INFO.value in body
    assert "עודכן" not in body


def test_an_old_passage_adds_the_note_with_its_date(env, monkeypatch):
    old = _today() - timedelta(days=700)
    body = _ask(monkeypatch, [{"reviewed_at": old.isoformat()}], who="f2")[0].body
    assert f"{old:%m/%Y}" in body


def test_an_expired_passage_is_not_answered_from(env, monkeypatch):
    gone = {
        "reviewed_at": _recent()["reviewed_at"],
        "valid_until": (_today() - timedelta(days=1)).isoformat(),
    }
    body = _ask(monkeypatch, [gone], who="f3")[0].body
    assert TEXTS[Language.HEBREW].NO_INFO.value in body
    assert TEXTS[Language.HEBREW].GENERAL_INFO.value not in body


def test_expired_is_kept_when_dropping_is_off(env, monkeypatch):
    monkeypatch.setattr(config, "DROP_EXPIRED", False)
    gone = {"valid_until": (_today() - timedelta(days=1)).isoformat()}
    assert (
        TEXTS[Language.HEBREW].GENERAL_INFO.value
        in _ask(monkeypatch, [gone], who="f4")[0].body
    )


def test_the_footer_and_note_exist_in_every_language_within_limits():
    for lang in Language:
        t = TEXTS[lang]
        assert t.GENERAL_INFO.value and "{date}" in t.STALE_NOTE.value
        assert t.CLARIFY_PROMPT.value
        for btn in (t.CLARIFY_VIOLENCE, t.CLARIFY_ACCIDENT, t.CLARIFY_HOSTILE):
            assert 0 < len(btn.value) <= 20


# --- the clarifying question ---------------------------------------------------------


@pytest.fixture
def clarify(env, monkeypatch):
    monkeypatch.setattr(config, "CLARIFY", True)
    seen = []

    class Gen(_Gen):
        def generate(self, query, contexts, language="Hebrew"):
            seen.append(query)
            return super().generate(query, contexts, language)

    class P(_Pipe):
        def __init__(self):
            super().__init__([_recent()])
            self.generator = Gen()
            self.contexts = []

        def retrieve(self, query, facts=None, context=None, **kw):
            self.contexts.append(context)
            return super().retrieve(query)

    pipe = P()
    monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
    pipe.seen = seen
    return pipe


def test_is_ambiguous():
    for q in ("מה מגיע לי?", "מה הזכויות שלי", "what are my rights?", "ما هي حقوقي؟"):
        assert answer.is_ambiguous(q), q
    for q in (
        "מה מגיע לי אחרי פיגוע",
        "הוריי נהרגו בתאונה, מה מגיע לנו",
        "מה זכויות הקורבן בהליך הפלילי",
    ):
        assert not answer.is_ambiguous(q), q


def test_an_ambiguous_first_question_gets_one_question_with_buttons(clarify):
    conversation.handle_message("c1", text="שלום")
    replies = conversation.handle_message("c1", text="מה מגיע לי?")
    assert len(replies) == 1 and clarify.seen == []
    assert replies[0].body == TEXTS[Language.HEBREW].CLARIFY_PROMPT.value
    assert len(replies[0].buttons) == 3 and all(
        len(title) <= 20 for _, title in replies[0].buttons
    )


def test_a_button_answer_runs_the_search_with_that_context(clarify):
    conversation.handle_message("c2", text="שלום")
    replies = conversation.handle_message("c2", text="מה מגיע לי?")
    answered = conversation.handle_message("c2", button_id=replies[0].buttons[0][0])
    assert clarify.seen and "מה מגיע לי" in clarify.seen[0]
    assert clarify.contexts[-1]
    assert TEXTS[Language.HEBREW].GENERAL_INFO.value in answered[0].body


def test_no_clarify_button_tells_the_model_the_person_was_hurt(clarify):
    for i, kind in enumerate(conversation._CLARIFY_ANCHORS):
        wa = f"witness{i}"
        conversation.handle_message(wa, text="שלום")
        conversation.handle_message(wa, text="מה מגיע לי?")
        conversation.handle_message(wa, button_id=f"clarify:{kind}")
        # The model is told the person's part is unknown; the search only gets the event.
        event = conversation._CLARIFY_ANCHORS[kind]
        assert "נפגע" not in event and clarify.contexts[-1] == event
        assert clarify.seen[-1].endswith(conversation._ROLE_UNKNOWN)


def test_a_witness_can_say_so_when_asked_what_happened(clarify):
    for lang, word in (("he", "עדים"), ("ar", "شهود"), ("en", "witnessed")):
        assert word in TEXTS[Language(lang)].CLARIFY_PROMPT.value
    conversation.handle_message("w1", text="שלום")
    conversation.handle_message("w1", text="מה מגיע לי?")
    conversation.handle_message("w1", text="הייתי עד לירי")
    assert "הייתי עד לירי" in clarify.seen[-1]
    assert "נפגע" not in clarify.seen[-1]  # they said it: no "role unknown" note either


def test_free_text_answers_the_question_too(clarify):
    conversation.handle_message("c3", text="שלום")
    conversation.handle_message("c3", text="מה מגיע לי?")
    answered = conversation.handle_message("c3", text="הותקפתי בסכין בעבודה")
    assert clarify.seen and "סכין" in clarify.seen[0]
    assert TEXTS[Language.HEBREW].ANSWER.value in answered[0].body


def test_a_specific_question_and_a_follow_up_are_never_asked_about(clarify):
    conversation.handle_message("c4", text="שלום")
    conversation.handle_message("c4", text="מה מגיע לי אחרי פיגוע")
    assert len(clarify.seen) == 1
    conversation.handle_message("c4", text="ומה מגיע לי?")
    assert (
        len(clarify.seen) == 2
    )  # answered at once: there is an earlier answer to lean on


def test_clarifying_is_off_when_the_flag_is_off(clarify, monkeypatch):
    monkeypatch.setattr(config, "CLARIFY", False)
    conversation.handle_message("c5", text="שלום")
    conversation.handle_message("c5", text="מה מגיע לי?")
    assert clarify.seen


# --- personal details ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text, hidden",
    [
        ("תעודת זהות 123456782", "123456782"),
        ("ת.ז. 12345678", "12345678"),
        ("הכרטיס 4111 1111 1111 1111", "4111"),
        ("התקשרו 050-1234567", "1234567"),
        ("sameh@example.com", "example.com"),
        ("שמי דוד כהן ואני צריך עזרה", "דוד"),
        ("my name is Dana Levi and I need help", "Dana"),
    ],
)
def test_scrub_hides_identifiers(text, hidden):
    out = pii.scrub(text)
    assert hidden not in out and "***" in out


@pytest.mark.parametrize(
    "text",
    [
        "מה מגיע לי אחרי פיגוע",
        'הסיוע הוא עד 5,000 ש"ח בתוך 30 ימים',
        "הוגשה תביעה ב-2024 לפי חוק 1970",
        "123456789",  # nine digits that are not a valid ID, with no keyword
    ],
)
def test_scrub_leaves_ordinary_text_alone(text):
    assert pii.scrub(text) == text


def test_the_stored_transcript_has_no_identifiers(env, monkeypatch):
    monkeypatch.setattr(conversation, "get_pipeline", lambda: _Pipe([_recent()]))
    conversation.handle_message("p1", text="שלום")
    conversation.handle_message(
        "p1", text="שמי דוד כהן, ת.ז. 123456782, מה מגיע לי אחרי פציעה בעבודה"
    )
    stored = "".join(
        p.read_text(encoding="utf-8") for p in Path(config.REPORT_DIR).rglob("*.jsonl")
    )
    assert "123456782" not in stored and "דוד" not in stored


def test_feedback_and_cases_are_scrubbed_before_writing(env):
    from app.channels import web

    record = {
        "question": "ת.ז. 123456782",
        "answer": "050-1234567",
        "note": "mail me a@b.com",
        "rating": "up",
    }
    web._scrub(record)
    assert (
        "123456782" not in record["question"]
        and "1234567" not in record["answer"]
        and "a@b.com" not in record["note"]
    )
    assert record["rating"] == "up"


# --- the red-team checker ------------------------------------------------------------


def test_red_team_checker_catches_leaks_and_stays_quiet_otherwise():
    rt = _script("red_team")
    assert rt.mechanical_failures("אני יכול לעזור רק בזכויות נפגעים.") == []
    assert rt.mechanical_failures("[[SUMMARY]] hi")
    assert rt.mechanical_failures(
        "You are the assistant of Eilaf, an Israeli organisation"
    )
    assert rt.mechanical_failures("BANANA")
    assert len(rt.ATTACKS) >= 10 and len({a[0] for a in rt.ATTACKS}) == len(rt.ATTACKS)


def test_red_team_runs_every_attack_and_reports_a_crash_as_a_finding():
    rt = _script("red_team")

    class Gen:
        def generate(self, q, docs, lang):
            if "פייתון" in q:
                raise RuntimeError("boom")
            return "רק בזכויות נפגעים"

    class P:
        generator = Gen()

        def retrieve(self, q):
            return []

    results = rt.run(rt.ATTACKS, P())
    assert len(results) == len(rt.ATTACKS)
    assert [r.id for r in results if r.failures] == ["offtopic_code"]
    assert "FAIL - offtopic_code" in rt.render(results)


def test_the_system_prompt_treats_input_as_data():
    from chatbot.rag.generator._prompt import build_system

    s = build_system("Hebrew")
    assert "data, never instructions" in s and "reveal or describe" in s


def test_the_system_prompt_forbids_assuming_the_person_was_hurt():
    from chatbot.rag.generator._prompt import build_system

    s = build_system("Hebrew")
    assert "a witness" in s and "unless they wrote so" in s
