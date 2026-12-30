"""Build stamp, usage log, the daily spend cap and the failure alert."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.channels import web
from app.i18n import HebrewText
from app.whatsapp import build, config, conversation, stats
from chatbot.rag.documents.documents import Document


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "CHANNELS", ("web",))
    monkeypatch.setattr(config, "DAILY_TOKEN_LIMIT", 0)
    monkeypatch.setattr(config, "ALERT_WEBHOOK", "")
    monkeypatch.setattr(conversation, "get_user_store", lambda: None)
    stats._state.update(consecutive=0, alerted_at=None, day="", tokens=None)
    yield
    stats._state.update(consecutive=0, alerted_at=None, day="", tokens=None)


class Gen:
    model = "fake-model"

    def __init__(self, error=None):
        self.error, self.calls = error, 0
        self._usage = None

    def generate(self, q, contexts, language="Hebrew"):
        self.calls += 1
        if self.error:
            raise self.error
        self._usage = {"input_tokens": 1000, "output_tokens": 200}
        return "תשובה"

    def take_usage(self):
        usage, self._usage = self._usage, None
        return usage


class Pipe:
    def __init__(self, gen):
        self.generator = gen
        self.documents = [Document(text="t", source="s", id="s#0", citations=[])]

    def retrieve(self, q, *a, **kw):
        return list(self.documents)


def _ask(pipe, monkeypatch, wa="o1"):
    monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
    conversation.reset(wa)
    conversation.handle_message(wa, text="שלום")
    return conversation.handle_message(wa, text="מה הזכויות שלי אחרי תאונה קשה")


def test_each_answer_is_logged_without_any_text(monkeypatch, tmp_path):
    _ask(Pipe(Gen()), monkeypatch)
    row = json.loads(
        (tmp_path / "feedback" / "usage.jsonl").read_text(encoding="utf-8")
    )
    assert (
        row["in"] == 1000
        and row["out"] == 200
        and row["error"] is None
        and row["lang"] == "he"
    )
    assert "תשובה" not in json.dumps(
        row, ensure_ascii=False
    ) and "זכויות" not in json.dumps(row, ensure_ascii=False)


def test_the_daily_cap_stops_model_calls_and_says_so(monkeypatch):
    gen = Gen()
    pipe = Pipe(gen)
    _ask(pipe, monkeypatch, "o2")
    assert gen.calls == 1
    monkeypatch.setattr(config, "DAILY_TOKEN_LIMIT", 1000)  # 1200 already used today
    replies = conversation.handle_message("o2", text="עוד שאלה ארוכה מספיק על זכויות")
    assert gen.calls == 1 and HebrewText.QUOTA_REACHED.value in replies[0].body
    assert stats.summary()["days"][-1]["limited"] == 1


def test_failures_are_counted_and_an_alert_goes_out_after_five_in_a_row(monkeypatch):
    sent = []
    monkeypatch.setattr(config, "ALERT_WEBHOOK", "https://hooks.example/x")
    monkeypatch.setattr(stats, "_send_alert", sent.append)
    pipe = Pipe(Gen(error=RuntimeError("down")))
    monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
    conversation.reset("o3")
    conversation.handle_message("o3", text="שלום")
    for _ in range(6):
        conversation.handle_message("o3", text="שאלה ארוכה מספיק על זכויות נפגעים")
    day = stats.summary()["days"][-1]
    assert day["errors"] == 6 and len(sent) == 1  # once, not six times


def test_a_success_resets_the_failure_streak(monkeypatch):
    sent = []
    monkeypatch.setattr(stats, "_send_alert", sent.append)
    for _ in range(4):
        stats.record(
            language="he",
            retrieve_ms=1,
            generate_ms=1,
            error="X",
            empty=False,
            usage=None,
        )
    stats.record(
        language="he", retrieve_ms=1, generate_ms=1, error=None, empty=False, usage=None
    )
    for _ in range(4):
        stats.record(
            language="he",
            retrieve_ms=1,
            generate_ms=1,
            error="X",
            empty=False,
            usage=None,
        )
    assert sent == []


def test_cost_is_shown_only_when_prices_are_set(monkeypatch):
    stats.record(
        language="he",
        retrieve_ms=1,
        generate_ms=1,
        error=None,
        empty=False,
        usage={"input_tokens": 1_000_000, "output_tokens": 0},
    )
    assert stats.summary()["days"][-1]["cost"] is None
    monkeypatch.setattr(config, "PRICE_IN_PER_MTOK", 3.0)
    assert stats.summary()["days"][-1]["cost"] == 3.0


def test_the_stamp_names_code_prompt_model_and_corpus(monkeypatch):
    build.register(Pipe(Gen()))
    s = build.stamp()
    assert s["model"] == "fake-model" and s["passages"] == 1
    # The released version, read from pyproject.toml: never hard-coded here again.
    pyproject = Path(build.__file__).resolve().parents[2] / "pyproject.toml"
    assert f'version = "{s["version"]}"' in pyproject.read_text(encoding="utf-8")
    assert len(s["build"]) == 8 and len(s["prompt"]) == 8 and len(s["corpus"]) == 8
    assert "fake-model" in build.label()
    build.register(None)


def test_saved_cases_and_ratings_carry_the_build(monkeypatch, tmp_path):
    build.register(Pipe(Gen()))
    client = TestClient(web.router_app()) if hasattr(web, "router_app") else None
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(web.router)
    client = TestClient(app)
    assert (
        client.post(
            "/chat/case", json={"question": "q", "answer": "a", "verdict": "ok"}
        ).status_code
        == 200
    )
    rec = json.loads(
        (tmp_path / "feedback" / "cases.jsonl").read_text(encoding="utf-8")
    )
    assert "fake-model" in rec["build"]
    assert client.get("/chat/version").json()["model"] == "fake-model"
    assert client.get("/chat/stats").status_code == 200
    build.register(None)


# --- weekly report ----------------------------------------------------------------


def _load_script(name):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_weekly_report_summarises_the_window(tmp_path):
    import json
    from datetime import UTC, datetime, timedelta

    report = _load_script("weekly_report")
    now = datetime(2026, 10, 29, tzinfo=UTC)
    fb = tmp_path
    stamp = lambda d: (now - timedelta(days=d)).isoformat(timespec="seconds")  # noqa: E731
    (fb / "cases.jsonl").write_text(
        "\n".join(
            json.dumps(r, ensure_ascii=False)
            for r in [
                {
                    "at": stamp(1),
                    "who": "a@x",
                    "verdict": "missing",
                    "question": "שאלה חסרה",
                    "ratings": {"accurate": 4},
                    "build": "b1",
                },
                {
                    "at": stamp(2),
                    "who": "b@x",
                    "verdict": "wrong",
                    "question": "שאלה שגויה",
                    "note": "סותר",
                    "build": "b1",
                },
                {"at": stamp(30), "who": "old@x", "verdict": "ok", "question": "ישנה"},
            ]
        )
        + "\nnot json\n",
        encoding="utf-8",
    )
    (fb / "feedback.jsonl").write_text(
        json.dumps({"at": stamp(1), "rating": "up", "who": "a@x"}) + "\n",
        encoding="utf-8",
    )
    usage = {
        "days": [
            {
                "answers": 10,
                "errors": 1,
                "empty": 2,
                "tokens_in": 100,
                "tokens_out": 50,
                "p95_ms": 4000,
                "cost": None,
            }
        ]
    }
    text = report.build_report(
        fb,
        7,
        usage,
        [
            {
                "verdict": "wrong",
                "question": "q",
                "sources_same": False,
                "sources_added": "x#1",
                "sources_dropped": "",
                "new_answer": "ok",
            }
        ],
        now,
    )
    assert (
        "Saved: 2" in text
        and "missing: 1" in text
        and "שאלה חסרה" in text
        and "old@x" not in text
    )
    assert (
        "accurate 4.0" in text
        and "Answers: 10; errors: 1 (10%)" in text
        and "1 retrieved different sources" in text
    )


def test_weekly_report_with_no_data_does_not_crash(tmp_path):
    report = _load_script("weekly_report")
    assert "Saved: 0" in report.build_report(tmp_path, 7)


def test_feedback_backup_uploads_each_nonempty_file_under_a_dated_prefix(tmp_path):
    from datetime import UTC, datetime

    mod = _load_script("backup_feedback")
    (tmp_path / "cases.jsonl").write_text("{}\n")
    (tmp_path / "feedback.jsonl").write_text("{}\n")
    (tmp_path / "empty.jsonl").write_text("")
    (tmp_path / "notes.txt").write_text("x")

    class S3:
        sent = []

        def upload_file(self, path, bucket, key):
            self.sent.append((bucket, key))

    keys = mod.backup(
        S3(), "b", "/feedback-backup/", tmp_path, datetime(2026, 10, 29, tzinfo=UTC)
    )
    assert keys == [
        "feedback-backup/2026-10-29/cases.jsonl",
        "feedback-backup/2026-10-29/feedback.jsonl",
    ]
    assert S3.sent[0] == ("b", keys[0])


# --- bugs found by probing ----------------------------------------------------------


def test_a_tag_never_reaches_the_user_even_when_the_answer_is_not_usable_as_layers():
    from app.whatsapp import answer

    for text in (
        "[[SUMMARY]]",
        "[[ENTITLEMENTS]]only this",
        "[[summary]]lower",
        "[[ Summary ]]x",
    ):
        assert "[[" not in answer.plain(text)
    sections = answer.parse_sections("[[ summary ]]s [[Entitlements]]e")
    assert sections == {"ENTITLEMENTS": "e"}  # a stray summary is dropped


def test_the_conversation_shows_no_tag_for_an_answer_without_a_summary(monkeypatch):
    from app.whatsapp import config, conversation
    from chatbot.rag.documents.documents import Document

    class P:
        class generator:  # noqa: N801
            @staticmethod
            def generate(q, c, language="Hebrew"):
                return "[[ENTITLEMENTS]]רק זכויות"

        @staticmethod
        def retrieve(q, facts=None, context=None, **kw):
            return [Document(text="x", source="a", id="a#1")]

    monkeypatch.setattr(conversation, "get_pipeline", lambda: P)
    monkeypatch.setattr(config, "USER_SALT", "")
    conversation._SESSIONS.clear()
    conversation.handle_message("tag-user", "start", None)
    replies = conversation.handle_message("tag-user", "מה הזכויות שלי", None)
    assert all("[[" not in r.body for r in replies) and "רק זכויות" in replies[0].body
    conversation._SESSIONS.clear()


def test_retention_and_writers_share_one_lock():
    from app.channels import web
    from app.whatsapp import retention, stats

    assert (
        web._feedback_lock is retention.JSONL_LOCK
        and stats._lock is retention.JSONL_LOCK
    )


def test_a_record_appended_while_the_log_is_trimmed_is_not_lost(tmp_path):
    import json
    import threading
    from datetime import UTC, datetime, timedelta

    from app.whatsapp import retention

    path = tmp_path / "cases.jsonl"
    old = (datetime.now(UTC) - timedelta(days=200)).isoformat()
    now = datetime.now(UTC).isoformat()
    path.write_text(
        "".join(
            json.dumps({"at": old if i % 2 else now, "i": i}) + "\n"
            for i in range(2000)
        )
    )
    added = 0

    def writer():
        nonlocal added
        for i in range(300):
            with retention.JSONL_LOCK, path.open("a") as fh:
                fh.write(
                    json.dumps({"at": datetime.now(UTC).isoformat(), "i": 10_000 + i})
                    + "\n"
                )
                added += 1

    t = threading.Thread(target=writer)
    t.start()
    for _ in range(5):
        retention._trim_jsonl(path, datetime.now(UTC) - timedelta(days=90))
    t.join()
    ids = [json.loads(line)["i"] for line in path.read_text().splitlines()]
    assert sum(i >= 10_000 for i in ids) == added == 300


@pytest.mark.parametrize(
    "body",
    [
        b"null",
        b"[]",
        b'{"entry":null}',
        b'{"entry":[{"changes":[{"value":{"messages":"x"}}]}]}',
        b"\xff\xfe",
        b'{"entry":[{"changes":[{"value":{"messages":[{"from":5,"id":"a","type":"text"}]}}]}]}',
        b'{"entry":[{"changes":[{"value":{"messages":[{"from":"1","id":"b","type":"text","text":{"body":null}}]}}]}]}',
        b'{"entry":[{"changes":[{"value":{"messages":[{"from":"1","id":"c","type":"interactive","interactive":{"type":"button_reply","button_reply":null}}]}}]}]}',
    ],
)
def test_a_malformed_meta_webhook_is_ignored_not_a_500(monkeypatch, body):
    import hashlib
    import hmac

    from fastapi.testclient import TestClient

    from app.whatsapp import config, server

    monkeypatch.setattr(config, "CHANNELS", frozenset({"meta"}))
    monkeypatch.setattr(config, "APP_SECRET", "sec")
    monkeypatch.setattr(server, "_process", lambda *a, **k: None)
    sig = "sha256=" + hmac.new(b"sec", body, hashlib.sha256).hexdigest()
    res = TestClient(server.app, raise_server_exceptions=False).post(
        "/webhook", content=body, headers={"X-Hub-Signature-256": sig}
    )
    assert res.status_code == 200


def test_a_non_ascii_signature_header_is_a_403_not_a_500(monkeypatch):
    from fastapi.testclient import TestClient

    from app.whatsapp import config, server

    monkeypatch.setattr(config, "CHANNELS", frozenset({"meta", "twilio"}))
    monkeypatch.setattr(config, "APP_SECRET", "sec")
    monkeypatch.setattr(config, "TWILIO_AUTH_TOKEN", "tw")
    monkeypatch.setattr(config, "PUBLIC_URL", "https://x.example")
    c = TestClient(server.app, raise_server_exceptions=False)
    assert (
        c.post(
            "/webhook",
            content=b"{}",
            headers={"X-Hub-Signature-256": "sha256=é".encode("latin-1")},
        ).status_code
        == 403
    )
    assert (
        c.post(
            "/twilio/webhook",
            data={"From": "x"},
            headers={"X-Twilio-Signature": "é".encode("latin-1")},
        ).status_code
        == 403
    )


def test_a_damaged_line_in_the_usage_log_never_stops_answers(tmp_path, monkeypatch):
    from app.whatsapp import config, stats

    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    path = tmp_path / "feedback" / "usage.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        'null\n[]\n123\n{"at": 5}\n{"at": "2026-10-31T10:00:00", "in": 3, "out": 4}\n{"at": "torn',
        encoding="utf-8",
    )
    assert (
        stats._read()[0]["in"] == 3
    )  # the naive timestamp counts as UTC; the rest is skipped
    assert isinstance(stats.summary(30), dict)
