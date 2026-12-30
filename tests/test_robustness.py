"""Concurrency, expiry, rate limits, timeouts and page hardening.

The channels share one in-process conversation store and one warm pipeline, so
what matters here is what happens when several things hit them at once, or when
the store has forgotten the user.
"""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.whatsapp import config, conversation, server
from chatbot.rag.documents.documents import Document


class _SlowPipeline:
    """Records how many answers are being worked on at once, per conversation."""

    def __init__(self, delay=0.15):
        self.delay = delay
        self.active = {}
        self.peak = {}
        self.guard = threading.Lock()
        self.generator = self

    def retrieve(self, query, facts=None, context=None, **kwargs):
        return [Document(text="t", source="a.json", id="a#0")]

    def generate(self, query, contexts, language="Hebrew"):
        with self.guard:
            self.active[query] = self.active.get(query, 0) + 1
            self.peak[query] = max(self.peak.get(query, 0), self.active[query])
        time.sleep(self.delay)
        with self.guard:
            self.active[query] -= 1
        return f"answer to {query}"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(config, "USER_SALT", "")
    monkeypatch.setattr(config, "IS_DEV", False)
    monkeypatch.setattr(config, "IS_PROD", False)
    monkeypatch.setattr(config, "CHANNELS", frozenset({"web", "twilio"}))
    conversation._SESSIONS.clear()
    yield
    conversation._SESSIONS.clear()


def _open(wa_id):
    conversation.handle_message(wa_id, "שלום")  # the welcome


def test_the_same_conversation_is_never_advanced_twice_at_once(monkeypatch):
    # A double-tapped send, or a webhook redelivered while the first is still
    # being answered, must queue rather than race on one session's state.
    pipe = _SlowPipeline()
    monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
    seen_inside = []
    real = conversation._dispatch

    def probe(wa_id, text=None, button_id=None):
        seen_inside.append(wa_id)
        n = seen_inside.count(wa_id)
        time.sleep(0.05)
        assert seen_inside.count(wa_id) == n, "another turn entered this conversation"
        return real(wa_id, text, button_id)

    monkeypatch.setattr(conversation, "_dispatch", probe)
    _open("a")
    seen_inside.clear()
    threads = [
        threading.Thread(target=conversation.handle_message, args=("a", f"q{i}"))
        for i in range(4)
    ]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert len(seen_inside) == 4 and not any(t.is_alive() for t in threads)


def test_different_conversations_do_not_wait_for_each_other(monkeypatch):
    pipe = _SlowPipeline(delay=0.4)
    monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
    ids = [f"user{i}" for i in range(6)]
    for i in ids:
        _open(i)
    started = time.monotonic()
    threads = [
        threading.Thread(target=conversation.handle_message, args=(i, f"q-{i}"))
        for i in ids
    ]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    elapsed = time.monotonic() - started
    # Six 0.4 s answers one after another would be 2.4 s.
    assert elapsed < 1.5, f"conversations were serialised ({elapsed:.2f}s)"


def test_the_lock_table_does_not_grow(monkeypatch):
    monkeypatch.setattr(conversation, "get_pipeline", lambda: _SlowPipeline(0))
    for i in range(50):
        conversation.handle_message(f"u{i}", "שלום")
    assert conversation._LOCKS == {}


def test_a_failing_turn_releases_its_lock(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("model down")

    monkeypatch.setattr(conversation, "_dispatch", boom)
    with pytest.raises(RuntimeError):
        conversation.handle_message("x", "שלום")
    assert conversation._LOCKS == {}


# --- the rate limiter ----------------------------------------------------------

from app.channels import ratelimit, twilio_channel, web  # noqa: E402


def test_the_limiter_allows_up_to_the_limit_then_says_how_long_to_wait():
    limiter = ratelimit.RateLimiter(3, window=60)
    assert [limiter.check("a", now=t) for t in (0, 1, 2)] == [0, 0, 0]
    wait = limiter.check("a", now=3)
    assert wait == pytest.approx(57)  # until the first event leaves the window


def test_the_window_slides_and_a_refused_event_does_not_count():
    limiter = ratelimit.RateLimiter(2, window=10)
    limiter.check("a", now=0)
    limiter.check("a", now=5)
    assert limiter.check("a", now=6) > 0
    assert limiter.check("a", now=7) > 0  # refusals did not extend the penalty
    assert limiter.check("a", now=10.5) == 0  # the t=0 event has aged out


def test_keys_are_independent_and_zero_disables():
    limiter = ratelimit.RateLimiter(1, window=60)
    assert limiter.check("a", now=0) == 0 and limiter.check("b", now=0) == 0
    assert limiter.check("a", now=1) > 0
    assert ratelimit.RateLimiter(0).check("a") == 0


def test_the_key_table_is_bounded():
    limiter = ratelimit.RateLimiter(5, window=10, max_keys=100)
    for i in range(1000):
        limiter.check(f"k{i}", now=float(i))
    assert len(limiter._events) <= 101


# --- web: limits, timeout, expiry, hardening ----------------------------------


@pytest.fixture
def client():
    return TestClient(server.app)


@pytest.fixture
def pipe(monkeypatch):
    p = _SlowPipeline(delay=0)
    monkeypatch.setattr(conversation, "get_pipeline", lambda: p)
    return p


def _chat(client, **payload):
    return client.post("/chat/message", json=payload)


def test_a_flood_is_answered_429_with_retry_after(client, pipe, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 3)
    codes = [_chat(client, text="שלום").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    blocked = _chat(client, text="שלום")
    assert (
        blocked.json() == {"error": "rate"} and int(blocked.headers["retry-after"]) >= 1
    )


def test_the_limit_is_per_caller_not_global(client, pipe, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 1)
    one = {"Cf-Connecting-Ip": "203.0.113.1"}
    two = {"Cf-Connecting-Ip": "203.0.113.2"}
    assert client.post("/chat/message", json={}, headers=one).status_code == 200
    assert client.post("/chat/message", json={}, headers=one).status_code == 429
    assert client.post("/chat/message", json={}, headers=two).status_code == 200


def test_an_invented_identity_header_does_not_buy_a_fresh_allowance(
    client, pipe, monkeypatch
):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 1)
    codes = [
        client.post(
            "/chat/message",
            json={},
            headers={"Cf-Access-Authenticated-User-Email": f"u{i}@example.org"},
        ).status_code
        for i in range(4)
    ]
    assert codes == [200, 429, 429, 429]


def test_the_limit_can_be_turned_off(client, pipe, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 0)
    assert all(_chat(client).status_code == 200 for _ in range(30))


def test_a_turn_that_hangs_times_out_instead_of_spinning(client, pipe, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(web, "_TURN_TIMEOUT", 0.2)
    monkeypatch.setattr(web, "handle_message", lambda *a, **k: release.wait(5) or [])
    started = time.monotonic()
    res = _chat(client)
    release.set()
    assert res.status_code == 504 and res.json()["error"] == "timeout"
    assert time.monotonic() - started < 2


def test_a_question_to_an_expired_session_is_answered_not_greeted(client, pipe):
    first = _chat(client).json()["session"]  # the page's own greeting
    conversation._SESSIONS.clear()  # a redeploy, or hours idle
    data = _chat(client, session=first, text="מה הזכויות שלי?").json()
    bodies = " ".join(r["body"] for r in data["replies"])
    assert "answer to מה הזכויות שלי?" in bodies
    # asked once, not "<question> <question>"
    assert pipe.peak and all(
        "מה הזכויות שלי? מה הזכויות שלי?" not in q for q in pipe.peak
    )


def test_the_language_is_still_read_from_that_question(client, pipe):
    data = _chat(client, text="شو هي حقوقي؟").json()
    session = conversation._SESSIONS[f"web:{data['session']}"]
    assert session.language.value == "ar"
    assert any("answer to" in r["body"] for r in data["replies"])


def test_a_live_session_is_not_reopened(client, pipe):
    sid = _chat(client).json()["session"]
    _chat(client, session=sid, text="שאלה ראשונה")
    first = conversation._SESSIONS[f"web:{sid}"]
    _chat(client, session=sid, text="שאלה שנייה")
    assert conversation._SESSIONS[f"web:{sid}"] is first
    assert [t.text for t in first.transcript if t.role == "user"].count(
        "שאלה שנייה"
    ) == 1


def test_under_dev_the_notice_is_shown_not_skipped(client, pipe, monkeypatch, tmp_path):
    # EILAF_ENV=dev saves conversations, and the welcome says so. A question must
    # not slip past that notice on its way to an answer.
    monkeypatch.setattr(config, "IS_DEV", True)
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "REPORT_BUCKET", "")
    data = _chat(client, text="שאלה").json()
    assert "answer to" not in " ".join(r["body"] for r in data["replies"])


def test_the_page_is_served_with_a_locked_down_policy(client):
    res = client.get("/chat")
    csp = res.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    assert "connect-src 'self'" in csp
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "no-referrer"
    # And the page really is self-contained: nothing for the policy to block.
    import re

    assert not re.search(
        r"""(src|href)=["']https?://""", res.text.replace("href=\"' + m", "")
    )


# --- Twilio: limit -------------------------------------------------------------


def test_a_twilio_flood_is_dropped_without_replies(client, pipe, monkeypatch):
    from urllib.parse import urlencode

    monkeypatch.setattr(config, "PUBLIC_URL", "https://bot.example.org")
    monkeypatch.setattr(config, "TWILIO_AUTH_TOKEN", "tok")
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 2)
    sent = []
    monkeypatch.setattr(twilio_channel, "send_text", lambda to, body: sent.append(body))
    twilio_channel._SEEN.clear()
    for n in range(4):
        params = {
            "From": "whatsapp:+972500000009",
            "Body": "שלום",
            "MessageSid": f"SM{n}",
        }
        sig = twilio_channel.compute_signature(
            "tok",
            "https://bot.example.org/twilio/webhook",
            {k: [v] for k, v in params.items()},
        )
        res = client.post(
            "/twilio/webhook",
            content=urlencode(params),
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "X-Twilio-Signature": sig,
            },
        )
        assert res.status_code == 200  # always acknowledged, so Twilio does not retry
    # Two messages got through (the welcome, then an answer, its choices and
    # the closing line = four sends); the other two were dropped and cost nothing.
    assert len(sent) == 4


# --- the report flow, end to end through the browser channel -------------------


def test_a_conversation_can_be_reported_from_the_browser(
    client, pipe, monkeypatch, tmp_path
):
    import json

    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "REPORT_BUCKET", "")
    from app.whatsapp import reporting

    monkeypatch.setattr(
        reporting, "get_report_store", lambda: reporting.LocalReportStore(tmp_path)
    )
    monkeypatch.setattr(
        conversation, "get_report_store", lambda: reporting.LocalReportStore(tmp_path)
    )

    sid = _chat(client).json()["session"]
    _chat(client, session=sid, text="מה הזכויות שלי?")
    consent = _chat(client, session=sid, text="דיווח").json()
    buttons = [b for r in consent["replies"] for b in r["buttons"]]
    assert {b["id"] for b in buttons} >= {"report:approve", "report:cancel"}
    # Typing "yes" is not consent; only the button is.
    assert "report:approve" in {
        b["id"]
        for r in _chat(client, session=sid, text="כן").json()["replies"]
        for b in r["buttons"]
    }
    _chat(client, session=sid, button_id="report:approve")
    _chat(client, session=sid, text="התשובה לא מדויקת")
    done = _chat(client, session=sid, text="tester@example.org").json()
    assert done["replies"] and "answer" not in done["replies"][0]["body"]

    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text(encoding="utf-8"))
    text = json.dumps(saved, ensure_ascii=False)
    assert "מה הזכויות שלי?" in text and "התשובה לא מדויקת" in text
    # The browser's session key is not part of what is stored.
    assert sid not in text and f"web:{sid}" not in text
