""" "Help from a person" → a request for a staff member to get back (EILAF_HANDOFF=1):
saved only on an explicit approval, only with a way to reach the person, never with the
channel's own id, kept out of the conversation transcript, and listed for staff only."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.channels import staff_auth
from app.whatsapp import config, conversation, handoff, retention, server
from chatbot.rag.documents.documents import Document


class _Gen:
    def generate(self, query, contexts, language="Hebrew"):
        return "תשובה פשוטה."


class _Pipe:
    def __init__(self):
        self.generator = _Gen()

    def retrieve(self, query, facts=None, context=None, **kw):
        return [Document(text="הסיוע ניתן לפי תנאים.", source="b.json", id="b.json#1")]


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    pipe = _Pipe()
    monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
    monkeypatch.setattr(conversation, "get_user_store", lambda: None)
    monkeypatch.setattr(config, "USER_SALT", "")
    monkeypatch.setattr(config, "IS_DEV", False)
    monkeypatch.setattr(config, "IS_PROD", False)
    monkeypatch.setattr(config, "CHANNELS", frozenset({"web"}))
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 0)
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "STAFF_TOKEN", "")
    monkeypatch.setattr(config, "STAFF_EMAILS", frozenset())
    monkeypatch.setattr(config, "STAFF_OPEN", False)
    monkeypatch.setattr(config, "TRUST_ACCESS_HEADER", False)
    monkeypatch.setattr(config, "CLARIFY", False)
    monkeypatch.setattr(config, "SUPPORT_TEXT", {"he": "", "ar": "", "en": ""})
    monkeypatch.setattr(config, "HANDOFF", True)
    monkeypatch.setattr(staff_auth, "login_throttle", staff_auth.LoginThrottle())
    conversation._SESSIONS.clear()
    yield tmp_path
    conversation._SESSIONS.clear()


@pytest.fixture
def client():
    return TestClient(server.app)


class Chat:
    def __init__(self, client):
        self.client = client
        self.sid = client.post("/chat/message", json={}).json()["session"]

    def send(self, **kw):
        return self.client.post(
            "/chat/message", json={"session": self.sid, **kw}
        ).json()["replies"]

    def buttons(self, replies):
        return [b["id"] for r in replies for b in (r.get("buttons") or [])]


def _requests(tmp_path):
    path = tmp_path / "help" / "requests.jsonl"
    return (
        [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )


def test_help_offers_a_call_back_only_when_the_handoff_is_on(client, monkeypatch):
    chat = Chat(client)
    replies = chat.send(button_id="help")
    assert "handoff" in chat.buttons(replies)
    assert (
        "חירום" in replies[0]["body"]
    )  # no contact line: the emergency pointer, never a made-up number
    monkeypatch.setattr(
        config, "SUPPORT_TEXT", {"he": "קו סיוע: 123", "ar": "", "en": ""}
    )
    assert "קו סיוע: 123" in chat.send(button_id="help")[0]["body"]

    monkeypatch.setattr(config, "HANDOFF", False)
    replies = chat.send(button_id="help")
    assert chat.buttons(replies) == [] and replies[0]["body"] == "קו סיוע: 123"
    # A stale "get back to me" button after the switch-off is just the help reply again.
    assert chat.buttons(chat.send(button_id="handoff")) == []


def test_the_whole_request_is_saved_with_what_the_person_gave_and_nothing_else(
    client, _env
):
    chat = Chat(client)
    chat.send(text="מה מגיע לי אחרי פציעה קשה בעבודה")
    consent = chat.send(button_id="handoff")
    assert set(chat.buttons(consent)) == {"handoff:approve", "handoff:cancel"}
    assert (
        chat.send(text="כן")[0]["body"] == consent[0]["body"]
    )  # typed text is not consent
    chat.send(button_id="handoff:approve")
    chat.send(text="אני צריכה עזרה במילוי הטופס")
    again = chat.send(
        text="תחזרו אליי מחר"
    )  # no phone, no email: asked again, with the way out
    assert chat.buttons(again) == ["handoff:cancel"] and not _requests(_env)
    done = chat.send(text="050-1234567, אחרי 16:00")
    assert "יחזור אליכם" in done[0]["body"]

    [req] = _requests(_env)
    assert req["contact"] == "050-1234567, אחרי 16:00"
    assert req["need"] == "אני צריכה עזרה במילוי הטופס"
    assert req["channel"] == "web" and req["language"] == "he"
    assert req["question"] == "מה מגיע לי אחרי פציעה קשה בעבודה"
    assert chat.sid not in json.dumps(req)  # never the channel's own id
    texts = [t["text"] for t in req["turns"]]
    assert (
        "מה מגיע לי אחרי פציעה קשה בעבודה" in texts and "כן" not in texts
    )  # the conversation, not the exchange

    # The exchange (and the contact typed in it) stays out of the conversation that goes on.
    session = conversation._SESSIONS[f"web:{chat.sid}"]
    assert not any(
        "050-1234567" in t.text or "טופס" in t.text for t in session.transcript
    )
    assert session.step is conversation.Step.QUERY and session.handoff is None


def test_cancel_at_any_point_saves_nothing(client, _env):
    for before in ([], ["handoff:approve"], ["handoff:approve", "skip"]):
        chat = Chat(client)
        chat.send(button_id="handoff")
        for b in before:
            chat.send(button_id=b)
        assert "בוטלה" in chat.send(button_id="handoff:cancel")[0]["body"]
    assert _requests(_env) == []


def test_a_storage_failure_is_said_plainly_and_leaves_the_person_in_the_flow(
    client, monkeypatch, _env
):
    def boom(**kw):
        raise OSError("disk full")

    monkeypatch.setattr(handoff, "save_request", boom)
    chat = Chat(client)
    chat.send(button_id="handoff")
    chat.send(button_id="handoff:approve")
    chat.send(button_id="skip")
    assert "נכשלה" in chat.send(text="me@example.org")[0]["body"]
    assert conversation._SESSIONS[f"web:{chat.sid}"].step is conversation.Step.QUERY


def test_staff_alone_see_and_handle_the_requests(client, monkeypatch, _env):
    chat = Chat(client)
    chat.send(button_id="handoff")
    chat.send(button_id="handoff:approve")
    chat.send(button_id="skip")
    chat.send(text="me@example.org")

    for path in ("/chat/help", "/chat/help/list"):
        assert client.get(path).status_code == 404
    assert (
        client.post(
            "/chat/help/update", json={"id": "abcd1234", "status": "closed"}
        ).status_code
        == 404
    )

    monkeypatch.setattr(config, "STAFF_OPEN", True)
    assert "בקשות לעזרה מאדם" in client.get("/chat/help").text
    data = client.get("/chat/help/list").json()
    assert data["enabled"] is True
    [req] = data["requests"]
    assert (
        req["status"] == "new"
        and req["contact"] == "me@example.org"
        and req["need"] is None
    )
    ok = client.post(
        "/chat/help/update",
        json={
            "id": req["id"],
            "status": "contacted",
            "owner": "רוויה",
            "note": "דיברנו",
        },
    )
    assert ok.json() == {"ok": True}
    client.post("/chat/help/update", json={"id": req["id"], "status": "closed"})
    [req] = client.get("/chat/help/list").json()["requests"]
    assert (req["status"], req["owner"], req["note"]) == (
        "closed",
        "רוויה",
        "דיברנו",
    )  # later fields win, earlier stay
    assert handoff.open_count() == 0
    assert (
        client.post(
            "/chat/help/update", json={"id": req["id"], "status": "lost"}
        ).status_code
        == 422
    )


def test_contacts_and_channels():
    assert handoff.looks_like_contact("050-1234567")
    assert handoff.looks_like_contact("+972 50 123 4567")
    assert handoff.looks_like_contact("כתבו לי ל-a.b@example.co.il")
    assert not handoff.looks_like_contact("מחר בבוקר")
    assert not handoff.looks_like_contact("12345")
    assert not handoff.looks_like_contact("1" * 300)
    assert handoff.channel_of("web:abc") == "web"
    assert handoff.channel_of("twilio:+972501234567") == "twilio"
    assert handoff.channel_of("972501234567") == "whatsapp"


def test_retention_trims_old_requests_and_events(_env):
    old = (datetime.now(UTC) - timedelta(days=100)).isoformat(timespec="seconds")
    folder = _env / "help"
    folder.mkdir()
    (folder / "requests.jsonl").write_text(
        json.dumps({"id": "aaaa1111", "at": old, "contact": "050-1111111"})
        + "\n"
        + json.dumps(
            {
                "id": "bbbb2222",
                "at": datetime.now(UTC).isoformat(),
                "contact": "050-2222222",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (folder / "events.jsonl").write_text(
        json.dumps({"id": "aaaa1111", "at": old, "status": "closed"}) + "\n",
        encoding="utf-8",
    )
    result = retention.purge_directory(_env, 90)
    assert result.records == 2
    assert [r["id"] for r in handoff.read_requests()] == ["bbbb2222"]
