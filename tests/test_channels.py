"""Offline tests for the browser chat and Twilio channels.

Both drive the real conversation state machine with a fake pipeline (no model,
no LLM, no network), the way ``test_whatsapp_conversation.py`` does, so what is
under test is the channel: how a message comes in, how a reply goes out, and who
is allowed to send one.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from pathlib import Path
from urllib.parse import urlencode

import httpx
import pytest
from fastapi.testclient import TestClient

from app.channels import twilio_channel, web
from app.whatsapp import config, conversation, server
from app.whatsapp.conversation import Reply
from chatbot.rag.documents.documents import Document

PUBLIC = "https://bot.example.org"
TOKEN = "twilio-auth-token"
USER = "whatsapp:+972500000001"


class _Generator:
    def generate(self, query, contexts, language="Hebrew"):
        return f"answer[{language}] to {query}"


class _Pipeline:
    generator = _Generator()

    def retrieve(self, query, facts=None, context=None, **kwargs):
        return [Document(text="clause", source="a.json", id="a#0")]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(conversation, "get_pipeline", lambda: _Pipeline())
    monkeypatch.setattr(config, "USER_SALT", "")  # no real users database
    monkeypatch.setattr(config, "IS_DEV", False)  # nothing is saved to a store
    monkeypatch.setattr(config, "IS_PROD", False)
    monkeypatch.setattr(config, "CHANNELS", frozenset({"web", "twilio"}))
    monkeypatch.setattr(config, "PUBLIC_URL", PUBLIC)
    monkeypatch.setattr(config, "TWILIO_AUTH_TOKEN", TOKEN)
    monkeypatch.setattr(config, "TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setattr(config, "TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886")
    conversation._SESSIONS.clear()
    twilio_channel._SEEN.clear()
    twilio_channel._OFFERED.clear()
    yield
    conversation._SESSIONS.clear()


@pytest.fixture
def client():
    return TestClient(server.app)


# --- browser chat -------------------------------------------------------------


def _chat(client, **payload):
    return client.post("/chat/message", json=payload)


def test_the_chat_page_is_served(client):
    page = client.get("/chat")
    assert page.status_code == 200
    assert 'dir="rtl"' in page.text and "chat/message" in page.text
    assert page.headers["cache-control"] == "no-store"


def test_an_empty_first_message_gets_the_welcome(client):
    data = _chat(client).json()
    assert len(data["session"]) >= 16
    assert data["replies"] and data["replies"][0]["body"]


def test_a_conversation_carries_across_messages(client):
    session = _chat(client).json()["session"]
    answer = _chat(client, session=session, text="מה הזכויות שלי?").json()
    assert answer["session"] == session
    bodies = " ".join(r["body"] for r in answer["replies"])
    assert "answer[" in bodies and "מה הזכויות שלי?" in bodies
    # The follow-up offers buttons, and pressing one is understood.
    buttons = [b for r in answer["replies"] for b in r["buttons"]]
    assert buttons and {"id", "title"} <= buttons[0].keys()
    again = _chat(client, session=session, button_id=buttons[0]["id"]).json()
    assert again["replies"]


def test_sessions_are_independent(client):
    first = _chat(client).json()["session"]
    second = _chat(client).json()["session"]
    assert first != second
    _chat(client, session=first, text="שאלה")
    assert f"web:{first}" in conversation._SESSIONS
    assert f"web:{second}" in conversation._SESSIONS
    assert (
        conversation._SESSIONS[f"web:{first}"]
        is not conversation._SESSIONS[f"web:{second}"]
    )


@pytest.mark.parametrize(
    "bad", ["", "short", "has space in it 0123456789", "../../etc/passwd" * 3]
)
def test_a_malformed_session_id_is_replaced_not_used(client, bad):
    data = _chat(client, session=bad, text="שאלה").json()
    assert data["session"] != bad and web._SESSION_ID.fullmatch(data["session"])
    assert all(not key.endswith(bad) or not bad for key in conversation._SESSIONS)


def test_a_web_session_cannot_reach_a_whatsapp_one(client):
    conversation.handle_message("972500000001", "שאלה")
    # Even a browser that knows the number has no way to address its session.
    _chat(client, session="972500000001" * 2, text="x")
    assert "972500000001" in conversation._SESSIONS
    assert not any(k == "web:972500000001" for k in conversation._SESSIONS)


def test_an_oversized_message_is_refused(client):
    assert _chat(client, text="x" * 4001).status_code == 422


def test_a_failure_is_reported_without_leaking_it(client, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(web, "handle_message", boom)
    monkeypatch.setattr(web, "ask_first", boom)
    res = _chat(client, text="שאלה")
    assert res.status_code == 500
    assert "secret internals" not in res.text


def test_the_page_is_escaped_not_trusted():
    html = (Path(web.__file__).parent / "static" / "chat.html").read_text(
        encoding="utf-8"
    )
    # Bot text reaches innerHTML only through format(), which escapes first.
    # Bot text reaches innerHTML only through format(), which escapes first.
    assert "function esc(" in html and "b.innerHTML = html" in html
    assert "html = format(" in html or "html = format(paras" in html


def test_web_is_404_when_the_channel_is_off(client, monkeypatch):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"twilio"}))
    assert client.get("/chat").status_code == 404
    assert _chat(client).status_code == 404


# --- Twilio: signature --------------------------------------------------------


def _sign(params: dict[str, str], url: str = f"{PUBLIC}/twilio/webhook") -> str:
    return twilio_channel.compute_signature(
        TOKEN, url, {k: [v] for k, v in params.items()}
    )


def _post(client, params: dict[str, str], signature: str | None = None):
    return client.post(
        "/twilio/webhook",
        content=urlencode(params),
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "X-Twilio-Signature": _sign(params) if signature is None else signature,
        },
    )


def test_the_signature_matches_twilios_own_validator():
    twilio_request_validator = pytest.importorskip("twilio.request_validator")
    validator = twilio_request_validator.RequestValidator(TOKEN)
    params = {
        "From": USER,
        "Body": "שלום",
        "MessageSid": "SM1",
        "To": "whatsapp:+1",
        "Empty": "",
    }
    url = f"{PUBLIC}/twilio/webhook"
    ours = twilio_channel.compute_signature(
        TOKEN, url, {k: [v] for k, v in params.items()}
    )
    assert ours == validator.compute_signature(url, params)
    assert validator.validate(url, params, ours)


def test_the_signature_follows_the_published_algorithm():
    # Independent of both implementations above: the algorithm, written out.
    params = {"B": "2", "A": "1"}
    data = "https://x.test/hook" + "A1" + "B2"
    want = base64.b64encode(
        hmac.new(b"tok", data.encode(), hashlib.sha1).digest()
    ).decode()
    assert (
        twilio_channel.compute_signature(
            "tok", "https://x.test/hook", {k: [v] for k, v in params.items()}
        )
        == want
    )


def test_an_unsigned_or_forged_webhook_is_refused(client, monkeypatch):
    sent = []
    monkeypatch.setattr(
        twilio_channel, "send_text", lambda to, body: sent.append((to, body))
    )
    params = {"From": USER, "Body": "שלום", "MessageSid": "SM1"}
    assert _post(client, params, signature="").status_code == 403
    assert _post(client, params, signature="forged").status_code == 403
    # Signed for another URL (a different host) is a forgery too.
    other = _sign(params, url="https://evil.example/twilio/webhook")
    assert _post(client, params, signature=other).status_code == 403
    # Tampered body under a genuine signature.
    good = _sign(params)
    assert _post(client, {**params, "Body": "other"}, signature=good).status_code == 403
    assert sent == [] and not conversation._SESSIONS


def test_a_webhook_with_no_token_configured_refuses_everyone(client, monkeypatch):
    monkeypatch.setattr(config, "TWILIO_AUTH_TOKEN", "")
    params = {"From": USER, "Body": "שלום", "MessageSid": "SM1"}
    assert _post(client, params, signature="").status_code == 403
    assert (
        _post(
            client,
            params,
            signature=twilio_channel.compute_signature(
                "", f"{PUBLIC}/twilio/webhook", {k: [v] for k, v in params.items()}
            ),
        ).status_code
        == 403
    )


def test_twilio_is_404_when_the_channel_is_off(client, monkeypatch):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"web"}))
    assert (
        _post(client, {"From": USER, "Body": "x", "MessageSid": "SM1"}).status_code
        == 404
    )


# --- Twilio: conversation -----------------------------------------------------


@pytest.fixture
def outbox(monkeypatch):
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(
        twilio_channel, "send_text", lambda to, body: sent.append((to, body))
    )
    return sent


def _ask(client, text, sid):
    """One question: the first message of a chat only opens it with the welcome."""
    _post(client, {"From": USER, "Body": "שלום", "MessageSid": f"{sid}-hello"})
    return _post(client, {"From": USER, "Body": text, "MessageSid": sid})


def test_the_first_message_is_met_with_the_welcome(client, outbox):
    res = _post(client, {"From": USER, "Body": "שלום", "MessageSid": "SM0"})
    assert res.status_code == 200 and "<Response" in res.text
    assert len(outbox) == 1 and outbox[0][0] == USER
    assert "answer[" not in outbox[0][1]


def test_a_signed_question_is_answered_to_the_sender(client, outbox):
    _ask(client, "מה הזכויות שלי?", "SM1")
    assert all(to == USER for to, _ in outbox)
    assert any("answer[" in body for _, body in outbox)


def test_buttons_become_numbered_options_and_numbers_map_back(client, outbox):
    _ask(client, "שאלה", "SM1")
    last = outbox[-1][1]
    assert "1." in last and twilio_channel.CHOICE_HINT in last
    offered = twilio_channel._OFFERED[USER]
    assert offered and offered[0][0] == "refine"
    before = len(outbox)
    _post(client, {"From": USER, "Body": "1", "MessageSid": "SM2"})
    # "1" was the first button (Add details), not a question to answer.
    assert len(outbox) > before
    assert not any("answer[" in body for _, body in outbox[before:])
    assert conversation._SESSIONS[USER].step.name != "QUERY"


def test_every_option_of_a_turn_is_in_one_list_with_its_own_number(client, outbox):
    _ask(client, "שאלה", "SM1")
    ids = [bid for bid, _ in twilio_channel._OFFERED[USER]]
    assert ids[0] == "refine" and ids[-1] == "restart" and len(set(ids)) == len(ids)
    assert sum(twilio_channel.CHOICE_HINT in body for _, body in outbox[-3:]) == 1
    assert twilio_channel.map_input(USER, str(len(ids)), None) == (None, "restart")


def test_a_options_own_words_also_select_it(client, outbox):
    _ask(client, "שאלה", "SM1")
    title = twilio_channel._OFFERED[USER][0][1]
    assert twilio_channel.map_input(USER, title.upper(), None) == (None, "refine")


def test_a_number_with_nothing_offered_is_plain_text():
    assert twilio_channel.map_input(USER, "2", None) == ("2", None)
    twilio_channel._OFFERED[USER] = [("a", "A"), ("b", "B")]
    assert twilio_channel.map_input(USER, "3", None) == ("3", None)  # out of range
    assert twilio_channel.map_input(USER, "2", None) == (None, "b")


def test_a_quick_reply_payload_is_a_button():
    assert twilio_channel.map_input(USER, "Add details", "refine") == (None, "refine")


def test_a_redelivered_message_is_answered_once(client, outbox):
    _post(client, {"From": USER, "Body": "שלום", "MessageSid": "SMhello"})
    params = {"From": USER, "Body": "שאלה", "MessageSid": "SMdup"}
    _post(client, params)
    first = list(outbox)
    assert _post(client, params).status_code == 200
    assert outbox == first


def test_a_failing_conversation_does_not_break_the_ack(client, outbox, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("model down")

    monkeypatch.setattr(twilio_channel, "handle_message", boom)
    assert (
        _post(client, {"From": USER, "Body": "x", "MessageSid": "SM9"}).status_code
        == 200
    )
    # The ack is unaffected, and the user is told something went wrong rather than
    # being left in silence.
    assert len(outbox) == 1 and "השתבש" in outbox[0][1]


def test_a_message_with_no_sender_is_ignored(client, outbox):
    assert _post(client, {"Body": "x", "MessageSid": "SM9"}).status_code == 200
    assert outbox == []


# --- Twilio: outbound ---------------------------------------------------------


def test_long_text_is_split_under_twilios_limit():
    paragraph = "משפט של טקסט. " * 40  # ~560 chars
    body = "\n\n".join([paragraph] * 6)
    pieces = twilio_channel.split_body(body)
    assert len(pieces) > 1
    assert all(0 < len(p) <= twilio_channel.MAX_BODY for p in pieces)
    assert " ".join(" ".join(pieces).split()) == " ".join(body.split())


def test_an_unbroken_run_is_cut_hard_rather_than_dropped():
    pieces = twilio_channel.split_body("x" * 4000)
    assert (
        "".join(pieces) == "x" * 4000
        and max(map(len, pieces)) <= twilio_channel.MAX_BODY
    )


def test_short_and_empty_text():
    assert twilio_channel.split_body("hi") == ["hi"]
    assert twilio_channel.split_body("  \n ") == []


def test_render_without_buttons_is_the_body():
    assert twilio_channel.render(Reply("hello")) == "hello"


def test_send_text_posts_to_the_messages_api(monkeypatch):
    seen = {}

    def fake_post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return httpx.Response(201, request=httpx.Request("POST", url), json={})

    monkeypatch.setattr(twilio_channel.httpx, "post", fake_post)
    twilio_channel.send_text(USER, "hello")
    assert (
        seen["url"] == "https://api.twilio.com/2010-04-01/Accounts/ACtest/Messages.json"
    )
    assert seen["auth"] == ("ACtest", TOKEN)
    assert seen["data"] == {
        "From": "whatsapp:+14155238886",
        "To": USER,
        "Body": "hello",
    }


def test_a_twilio_error_says_why(monkeypatch):
    def fake_post(url, **kwargs):
        return httpx.Response(
            400,
            request=httpx.Request("POST", url),
            text='{"code": 63015, "message": "not joined"}',
        )

    monkeypatch.setattr(twilio_channel.httpx, "post", fake_post)
    with pytest.raises(httpx.HTTPStatusError, match="63015"):
        twilio_channel.send_text(USER, "hello")


# --- wiring -------------------------------------------------------------------


@pytest.fixture
def wired(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "GENERATOR", "echo")
    monkeypatch.setattr(config, "corpus_files", lambda: [Path("doc.json")])
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    (tmp_path / ".env").touch()
    for name in ("ACCESS_TOKEN", "PHONE_NUMBER_ID", "VERIFY_TOKEN", "APP_SECRET"):
        monkeypatch.setattr(config, name, "")


def test_a_web_only_instance_needs_no_meta_or_twilio_settings(wired, monkeypatch):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"web"}))
    assert config.wiring_problems() == []


def test_the_default_channel_is_still_meta_and_still_checked(wired, monkeypatch):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"meta"}))
    names = " ".join(config.wiring_problems())
    for setting in (
        "WHATSAPP_ACCESS_TOKEN",
        "WHATSAPP_PHONE_NUMBER_ID",
        "WHATSAPP_VERIFY_TOKEN",
    ):
        assert setting in names


def test_twilio_names_every_missing_setting(wired, monkeypatch):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"twilio"}))
    for name in (
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_WHATSAPP_FROM",
        "PUBLIC_URL",
    ):
        monkeypatch.setattr(config, name, "")
    problems = " ".join(config.wiring_problems())
    for setting in (
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_WHATSAPP_FROM",
        "EILAF_PUBLIC_URL",
    ):
        assert setting in problems
    assert "WHATSAPP_ACCESS_TOKEN" not in problems  # Meta is not on


def test_the_twilio_sender_must_be_a_whatsapp_address(wired, monkeypatch):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"twilio"}))
    monkeypatch.setattr(config, "TWILIO_WHATSAPP_FROM", "+14155238886")
    assert any("whatsapp:" in p for p in config.wiring_problems())


def test_an_unknown_channel_is_named(wired, monkeypatch):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"web", "telegram"}))
    assert any("telegram" in p for p in config.wiring_problems())


def test_prod_without_meta_does_not_demand_the_meta_app_secret(wired, monkeypatch):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"web"}))
    monkeypatch.setattr(config, "IS_PROD", True)
    monkeypatch.setattr(config, "REPORT_BUCKET", "bucket")
    monkeypatch.setattr(config, "STAFF_TOKEN", "t")
    monkeypatch.setattr(config, "STAFF_OPEN", False)
    monkeypatch.setattr(
        config, "SUPPORT_TEXT", {"he": "טלפון", "ar": "هاتف", "en": "phone"}
    )
    assert config.wiring_problems() == []


# --- feedback -----------------------------------------------------------------


def _feedback(client, **payload):
    return client.post("/chat/feedback", json=payload)


def test_feedback_is_stored_with_what_it_was_about(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    res = client.post(
        "/chat/feedback",
        headers={"Cf-Access-Authenticated-User-Email": "tester@example.org"},
        json={
            "session": "abcdef0123456789xyz",
            "rating": "down",
            "note": "חסר סכום",
            "question": "כמה מגיע?",
            "answer": "תשובה",
            "lang": "he",
        },
    )
    assert res.status_code == 200
    (line,) = (
        (tmp_path / "feedback" / "feedback.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    import json

    record = json.loads(line)
    assert record["rating"] == "down" and record["note"] == "חסר סכום"
    assert record["question"] == "כמה מגיע?" and record["answer"] == "תשובה"
    assert record["who"] == ""  # an unsigned header is not an identity
    # Enough of the session to group a tester's lines, not the key to their chat.
    assert record["session"] == "abcdef01"


def test_feedback_lines_accumulate(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    for rating in ("up", "down", "up"):
        assert _feedback(client, rating=rating).status_code == 200
    lines = (tmp_path / "feedback" / "feedback.jsonl").read_text().splitlines()
    assert len(lines) == 3


@pytest.mark.parametrize(
    "payload",
    [
        {"rating": "maybe"},
        {},
        {"rating": "up", "note": "x" * 1001},
        {"rating": "up", "answer": "x" * 20001},
    ],
)
def test_bad_feedback_is_refused(client, monkeypatch, tmp_path, payload):
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    assert _feedback(client, **payload).status_code == 422
    assert not (tmp_path / "feedback").exists()


def test_feedback_that_cannot_be_stored_is_an_error_not_a_crash(
    client, monkeypatch, tmp_path
):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    monkeypatch.setattr(config, "REPORT_DIR", str(blocker))
    assert _feedback(client, rating="up").status_code == 500


def test_feedback_is_404_when_web_is_off(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"twilio"}))
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    assert _feedback(client, rating="up").status_code == 404


def test_the_bare_hostname_opens_the_chat(client):
    res = client.get("/", follow_redirects=False)
    assert res.status_code == 307 and res.headers["location"] == "/chat"
