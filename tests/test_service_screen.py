"""The service screen (/chat) is for everyone and carries no test tools; the staff screen
(/staff) and the data behind it are checked on the server; and a real browser, at phone
width and in two languages, sees one row of actions per answer."""

from __future__ import annotations

import socket
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.channels import staff_auth
from app.whatsapp import config, conversation, server
from chatbot.rag.documents.documents import Document

STAFF_ONLY_GET = [
    "/chat/cases",
    "/chat/help",
    "/chat/help/list",
    "/chat/cases.csv",
    "/chat/review",
    "/chat/stats",
    "/chat/version",
    "/staff",
]


class _Gen:
    out = "תשובה פשוטה בלי שכבות."

    def generate(self, query, contexts, language="Hebrew"):
        return self.out


class _Pipe:
    def __init__(self):
        self.generator = _Gen()

    def retrieve(self, query, facts=None, context=None, **kw):
        return [
            Document(
                text="הסיוע ניתן לפי תנאים. בתוך 30 ימים.",
                source="benefits.json",
                id="benefits.json#3",
                citations=[{"text": "מדריך הזכויות", "url": "https://example.org/g"}],
            )
        ]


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
    monkeypatch.setattr(config, "CF_ACCESS_TEAM_DOMAIN", "")
    monkeypatch.setattr(config, "CF_ACCESS_AUD", "")
    monkeypatch.setattr(config, "GROUND_NUMBERS", True)
    monkeypatch.setattr(config, "CLARIFY", False)
    monkeypatch.setattr(staff_auth, "login_throttle", staff_auth.LoginThrottle())
    monkeypatch.setattr(staff_auth, "_jwks", {"at": 0.0, "tried": 0.0, "keys": None})
    conversation._SESSIONS.clear()
    yield pipe
    conversation._SESSIONS.clear()


@pytest.fixture
def client():
    return TestClient(server.app)


def _ask(client, **headers):
    sid = client.post("/chat/message", json={}, headers=headers).json()["session"]
    return client.post(
        "/chat/message",
        json={"session": sid, "text": "מה מגיע לי אחרי פציעה קשה בעבודה"},
        headers=headers,
    ).json()


# --- who sees what ---------------------------------------------------------------------


def test_the_service_page_has_no_staff_flag_and_the_staff_page_has(client, monkeypatch):
    monkeypatch.setattr(config, "STAFF_OPEN", True)
    assert "window.__STAFF__ = false;" in client.get("/chat").text
    staff = client.get("/staff")
    assert staff.status_code == 200 and "window.__STAFF__ = true;" in staff.text


def test_nothing_configured_means_closed_everywhere(client, monkeypatch):
    for path in STAFF_ONLY_GET:
        assert client.get(path).status_code == 404, path
    assert (
        client.post("/chat/case", json={"verdict": "ok", "question": "x"}).status_code
        == 404
    )
    assert (
        client.post(
            "/chat/case/triage", json={"id": "abcdef12", "status": "closed"}
        ).status_code
        == 404
    )
    assert client.get("/chat").status_code == 200  # the service stays open
    assert _ask(client)["trace"] is None


def test_open_for_development_is_explicit_and_never_in_prod(client, monkeypatch):
    monkeypatch.setattr(config, "STAFF_OPEN", True)
    assert client.get("/staff").status_code == 200
    monkeypatch.setattr(config, "IS_PROD", True)
    assert client.get("/staff").status_code == 404
    assert any("STAFF_OPEN" in p for p in config.wiring_problems())


def test_the_secret_is_exchanged_by_post_for_a_signed_expiring_cookie(
    client, monkeypatch
):
    monkeypatch.setattr(config, "STAFF_TOKEN", "s3cret-token")
    assert (
        client.get("/staff/login?token=s3cret-token").status_code == 200
    )  # only the form: a URL opens nothing
    assert client.get("/staff").status_code == 404
    bad = client.post(
        "/staff/login",
        content="token=wrong",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Origin": "http://testserver",
        },
    )
    assert bad.status_code == 401 and client.get("/staff").status_code == 404
    res = client.post(
        "/staff/login",
        content="token=s3cret-token",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Origin": "http://testserver",
        },
        follow_redirects=False,
    )
    cookie = res.headers["set-cookie"]
    assert (
        res.status_code == 303
        and "httponly" in cookie.lower()
        and "samesite=strict" in cookie.lower()
    )
    assert (
        "s3cret-token" not in cookie
    )  # the cookie is a signed session, not the secret
    assert (
        client.get("/staff").status_code == 200
        and client.get("/chat/cases").status_code == 200
    )
    assert (
        TestClient(server.app).get("/chat/cases").status_code == 404
    )  # another browser
    assert (
        TestClient(server.app)
        .get("/chat/cases", headers={"X-Staff-Token": "s3cret-token"})
        .status_code
        == 200
    )  # scripts


def test_the_session_expires_on_the_server_and_cannot_be_forged(client, monkeypatch):
    from app.channels import staff_auth

    monkeypatch.setattr(config, "STAFF_TOKEN", "s3cret-token")
    good = staff_auth.new_session()
    assert staff_auth.session_valid(good)
    expires, sig = good.split(".")
    assert not staff_auth.session_valid(
        f"{int(expires) + 99999}.{sig}"
    )  # a later expiry with the old signature
    assert (
        not staff_auth.session_valid(f"{expires}.{'0' * 64}")
        and not staff_auth.session_valid("junk")
        and not staff_auth.session_valid(None)
    )
    real_time = time.time
    monkeypatch.setattr(
        staff_auth.time, "time", lambda: real_time() + staff_auth.SESSION_SECONDS + 5
    )
    assert not staff_auth.session_valid(good)
    monkeypatch.setattr(config, "STAFF_TOKEN", "rotated")
    monkeypatch.setattr(staff_auth.time, "time", real_time)
    assert not staff_auth.session_valid(good)  # rotating the secret ends every session


def test_an_unsigned_email_header_opens_nothing_unless_the_operator_says_the_origin_is_tunnel_only(
    client, monkeypatch
):
    monkeypatch.setattr(config, "STAFF_EMAILS", frozenset({"dana@example.org"}))
    hdr = {"Cf-Access-Authenticated-User-Email": "Dana@Example.org"}
    assert client.get("/staff", headers=hdr).status_code == 404  # a forged header
    monkeypatch.setattr(config, "TRUST_ACCESS_HEADER", True)
    assert client.get("/staff", headers=hdr).status_code == 200
    assert (
        client.get(
            "/staff",
            headers={"Cf-Access-Authenticated-User-Email": "other@example.org"},
        ).status_code
        == 404
    )


def _access_token(
    key,
    *,
    email="dana@example.org",
    aud="aud123",
    iss="https://team.cloudflareaccess.com",
    exp=300,
    kid="k1",
    alg="RS256",
):
    import jwt

    claims = {"email": email, "aud": aud, "iss": iss, "exp": int(time.time()) + exp}
    return jwt.encode(claims, key, algorithm=alg, headers={"kid": kid})


@pytest.fixture
def access(monkeypatch):
    """A Cloudflare Access team with one published key."""
    import json

    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    from app.channels import staff_auth

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update(kid="k1", alg="RS256", use="sig")
    monkeypatch.setattr(config, "STAFF_EMAILS", frozenset({"dana@example.org"}))
    monkeypatch.setattr(config, "CF_ACCESS_TEAM_DOMAIN", "team.cloudflareaccess.com")
    monkeypatch.setattr(config, "CF_ACCESS_AUD", "aud123")
    monkeypatch.setattr(staff_auth, "_fetch_jwks", lambda team: {"keys": [jwk]})
    monkeypatch.setattr(staff_auth, "_jwks", {"at": 0.0, "tried": 0.0, "keys": None})
    return key


def test_a_verified_access_token_names_the_staff_member(client, access):
    ok = {"Cf-Access-Jwt-Assertion": _access_token(access)}
    assert client.get("/staff", headers=ok).status_code == 200
    assert client.get("/chat/cases", headers=ok).status_code == 200


def test_a_forged_or_wrong_access_token_is_worth_nothing(client, access):
    from cryptography.hazmat.primitives.asymmetric import rsa

    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    bad = {
        "signed by someone else": _access_token(other),
        "another application": _access_token(access, aud="other"),
        "another team": _access_token(access, iss="https://evil.cloudflareaccess.com"),
        "expired": _access_token(access, exp=-10),
        "not on the staff list": _access_token(access, email="eve@example.org"),
        "unknown key id": _access_token(access, kid="nope"),
        "garbage": "not-a-token",
    }
    for why, token in bad.items():
        assert (
            client.get("/staff", headers={"Cf-Access-Jwt-Assertion": token}).status_code
            == 404
        ), why
    # A plain e-mail header next to a bad token still does not help.
    assert (
        client.get(
            "/staff",
            headers={
                "Cf-Access-Jwt-Assertion": bad["garbage"],
                "Cf-Access-Authenticated-User-Email": "dana@example.org",
            },
        ).status_code
        == 404
    )


def test_the_public_gets_no_trace_scores_or_channel_previews(client, monkeypatch):
    monkeypatch.setattr(config, "STAFF_TOKEN", "tok")
    public = _ask(client)
    assert public["trace"] is None and all(
        "delivery" not in r for r in public["replies"]
    )
    staff = _ask(TestClient(server.app), **{"X-Staff-Token": "tok"})
    assert staff["trace"]["passages"] and all("delivery" in r for r in staff["replies"])


def test_a_public_turn_leaves_no_trace_for_a_later_staff_read(client, monkeypatch):
    monkeypatch.setattr(config, "STAFF_TOKEN", "tok")
    _ask(client)
    assert conversation.take_trace(next(iter(conversation._SESSIONS))) is None


def test_the_users_own_feedback_stays_public(client, monkeypatch):
    monkeypatch.setattr(config, "IS_PROD", True)
    assert (
        client.post(
            "/chat/feedback", json={"rating": "up", "question": "q", "answer": "a"}
        ).status_code
        == 200
    )


def test_prod_refuses_to_boot_without_a_way_in_for_staff_or_a_contact_line(monkeypatch):
    monkeypatch.setattr(config, "IS_PROD", True)
    monkeypatch.setattr(config, "SUPPORT_TEXT", {"he": "", "ar": "", "en": ""})
    problems = " ".join(config.wiring_problems())
    assert "EILAF_STAFF" in problems and "EILAF_SUPPORT" in problems
    monkeypatch.setattr(
        config, "STAFF_EMAILS", frozenset({"a@b.org"})
    )  # emails alone, with no way to verify them
    assert "EILAF_STAFF" in " ".join(config.wiring_problems())
    monkeypatch.setattr(
        config, "TRUST_ACCESS_HEADER", True
    )  # the unsigned header proves nothing in prod
    assert "EILAF_STAFF" in " ".join(config.wiring_problems())
    monkeypatch.setattr(config, "CF_ACCESS_TEAM_DOMAIN", "team")
    monkeypatch.setattr(config, "CF_ACCESS_AUD", "aud")
    monkeypatch.setattr(
        config, "SUPPORT_TEXT", {"he": "טלפון", "ar": "", "en": ""}
    )  # one language is not enough
    assert "EILAF_SUPPORT_AR/EN" in " ".join(config.wiring_problems())
    monkeypatch.setattr(
        config, "SUPPORT_TEXT", {"he": "טלפון", "ar": "هاتف", "en": "phone"}
    )
    assert "EILAF_STAFF" not in " ".join(
        config.wiring_problems()
    ) and "EILAF_SUPPORT" not in " ".join(config.wiring_problems())


def test_a_broken_token_is_not_rescued_by_the_unsigned_header_and_prod_ignores_that_header(
    client, monkeypatch
):
    monkeypatch.setattr(config, "STAFF_EMAILS", frozenset({"dana@example.org"}))
    monkeypatch.setattr(config, "TRUST_ACCESS_HEADER", True)
    monkeypatch.setattr(config, "STAFF_OPEN", False)
    hdr = {"Cf-Access-Authenticated-User-Email": "dana@example.org"}
    assert client.get("/staff", headers=hdr).status_code == 200
    assert (
        client.get(
            "/staff", headers={**hdr, "Cf-Access-Jwt-Assertion": "garbage"}
        ).status_code
        == 404
    )
    monkeypatch.setattr(config, "IS_PROD", True)
    assert client.get("/staff", headers=hdr).status_code == 404


@pytest.mark.parametrize(
    "cookie",
    [
        "9999999999.\u05d0\u05d1\u05d2",
        "x.y",
        "9999999999",
        ".",
        "1" * 500,
        "9999999999." + "a" * 64 + "\x00",
    ],
)
def test_a_malformed_session_cookie_is_just_not_a_session(monkeypatch, cookie):
    monkeypatch.setattr(config, "STAFF_TOKEN", "tok")
    assert staff_auth.session_valid(cookie) is False


def test_login_needs_the_sites_own_form_and_logout_clears_the_cookie(
    client, monkeypatch
):
    monkeypatch.setattr(config, "STAFF_TOKEN", "tok")
    monkeypatch.setattr(config, "STAFF_OPEN", False)
    form = {"content-type": "application/x-www-form-urlencoded"}
    assert (
        client.post("/staff/login", content="token=tok", headers=form).status_code
        == 403
    )  # no Origin
    assert (
        client.post(
            "/staff/login",
            content="token=tok",
            headers={**form, "Origin": "https://evil.example"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/staff/login",
            content="token=tok",
            headers={**form, "Origin": "null", "Sec-Fetch-Site": "cross-site"},
        ).status_code
        == 403
    )
    ok = client.post(
        "/staff/login",
        content="token=tok",
        headers={**form, "Origin": "http://testserver"},
        follow_redirects=False,
    )
    assert (
        ok.status_code == 303 and staff_auth.SESSION_COOKIE in ok.headers["set-cookie"]
    )
    assert client.get("/staff").status_code == 200
    assert client.post("/staff/logout").status_code == 403
    assert (
        client.post(
            "/staff/logout", headers={"Origin": "http://testserver"}
        ).status_code
        == 200
    )
    assert client.get("/staff").status_code == 404


def test_wrong_secrets_lock_out_that_caller_only(client, monkeypatch):
    monkeypatch.setattr(config, "STAFF_TOKEN", "tok")
    monkeypatch.setattr(config, "STAFF_OPEN", False)
    monkeypatch.setattr(staff_auth, "login_throttle", staff_auth.LoginThrottle())
    h = {
        "content-type": "application/x-www-form-urlencoded",
        "Origin": "http://testserver",
    }
    bad = lambda ip: (
        client.post(
            "/staff/login", content="token=bad", headers={**h, "Cf-Connecting-Ip": ip}
        ).status_code
    )
    assert [bad("198.51.100.7") for _ in range(7)] == [401] * 5 + [429] * 2
    assert (
        client.post(
            "/staff/login",
            content="token=tok",
            headers={**h, "Cf-Connecting-Ip": "198.51.100.7"},
        ).status_code
        == 429
    )
    assert (
        client.post(
            "/staff/login",
            content="token=tok",
            headers={**h, "Cf-Connecting-Ip": "198.51.100.8"},
            follow_redirects=False,
        ).status_code
        == 303
    )  # staff elsewhere are not locked out


def test_a_forwarded_address_is_believed_only_from_a_local_proxy():
    headers = {"Cf-Connecting-Ip": "198.51.100.7"}
    assert (
        staff_auth.client_key(headers, "172.18.0.3") == "198.51.100.7"
    )  # the tunnel container
    assert staff_auth.client_key(headers, "127.0.0.1") == "198.51.100.7"
    assert (
        staff_auth.client_key(headers, "8.8.4.4") == "8.8.4.4"
    )  # a caller on the internet wrote that header
    assert (
        staff_auth.client_key({"Cf-Connecting-Ip": "not-an-ip"}, "172.18.0.3")
        == "172.18.0.3"
    )
    assert staff_auth.client_key({}, None) == "unknown"


def test_unknown_key_ids_cannot_make_the_server_fetch_keys_on_every_request(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        staff_auth, "_fetch_jwks", lambda team: calls.append(team) or {"keys": []}
    )
    monkeypatch.setattr(staff_auth, "_jwks", {"at": 0.0, "tried": 0.0, "keys": None})
    for _ in range(5):
        staff_auth._keys("team", refresh=True)
    assert len(calls) == 1


def test_help_gives_the_contact_line_or_says_plainly_there_is_none(client, monkeypatch):
    def tap():
        sid = client.post("/chat/message", json={}).json()["session"]
        return client.post(
            "/chat/message", json={"session": sid, "button_id": "help"}
        ).json()["replies"][0]["body"]

    monkeypatch.setattr(
        config, "SUPPORT_TEXT", {"he": "לעזרה מאדם: 123", "ar": "", "en": ""}
    )
    assert tap() == "לעזרה מאדם: 123"
    monkeypatch.setattr(config, "SUPPORT_TEXT", {"he": "", "ar": "", "en": ""})
    assert "לא הוגדרו" in tap()


# --- a real browser --------------------------------------------------------------------


@pytest.fixture
def live(_env, monkeypatch):
    import uvicorn

    monkeypatch.setattr(
        config, "STAFF_TOKEN", "tok"
    )  # the browser is a member of the public

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    srv = uvicorn.Server(
        uvicorn.Config(server.app, port=port, log_level="error", lifespan="off")
    )
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.1)
    yield f"http://127.0.0.1:{port}", _env
    srv.should_exit = True
    thread.join(timeout=5)


@pytest.fixture
def page(live):
    pytest.importorskip("playwright.sync_api")  # only the browser tests need it
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 390, "height": 780})
        pg = ctx.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        yield pg
        assert errors == [], (
            errors
        )  # a script error is a failed test even if the page looks fine
        browser.close()


TECH = [
    "Meta",
    "Twilio",
    "כלי בדיקה",
    "סביבת בדיקות",
    "benefits.json",
    "s#0",
    "#3",
    "צ'אטבוט מתנדבי",
]
LAYERED = "[[SUMMARY]]\nמגיעים לך סיוע בתנאים.\n[[ENTITLEMENTS]]\n• סיוע כספי.\n[[HOW_TO_CLAIM]]\nממלאים טופס."
BLOCKED = '[[SUMMARY]]\nמגיעים לך 99,999 ש"ח.'


def _ask_in_page(pg, url, text, wait_ms=2500):
    pg.goto(url + "/chat")
    pg.wait_for_selector("#input")
    pg.fill("#input", text)
    pg.keyboard.press("Enter")
    pg.wait_for_timeout(wait_ms)


def _tap(pg, name, wait_ms=1500):
    pg.get_by_role("button", name=name).last.click()
    pg.wait_for_timeout(wait_ms)


@pytest.mark.parametrize(
    "kind, output",
    [("plain", "תשובה פשוטה בלי שכבות."), ("layered", LAYERED), ("blocked", BLOCKED)],
)
def test_the_service_screen_has_no_test_tools_and_one_row_of_actions(
    page, live, kind, output
):
    url, pipe = live
    pipe.generator.out = output
    _ask_in_page(page, url, "מה מגיע לי אחרי פציעה קשה בעבודה")
    text = page.inner_text("body")
    for word in TECH:
        assert word not in text, (kind, word)
    assert page.locator(".actions").count() == 1, kind
    assert page.locator("[data-mode], #toolsBtn, #tools, #t-tag").count() == 0
    assert (
        "אין צורך להזין מספר זהות" in text
        and page.title() == "אילאף: מידע על זכויות וסיוע"
    )
    assert page.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    )
    if kind == "blocked":
        assert (
            "לא הצלחתי לאמת" in text
            and page.get_by_role("button", name="הוספת פרטים").count() >= 1
        )


def test_the_whole_reading_journey_keeps_one_row_of_actions(page, live):
    """question -> summary -> full details -> more -> sources -> feedback"""
    url, pipe = live
    pipe.generator.out = LAYERED
    _ask_in_page(page, url, "מה מגיע לי אחרי פציעה קשה בעבודה")
    assert page.locator(".actions").count() == 1
    _tap(page, "פירוט מלא")
    assert page.locator(".actions").count() == 1, (
        "opening the details must not add a second row"
    )
    assert "סיוע כספי" in page.inner_text("body") and "ממלאים טופס" in page.inner_text(
        "body"
    )
    _tap(page, "עוד אפשרויות")
    assert page.locator(".actions").count() == 1
    _tap(page, "מקורות")
    assert page.locator(".actions").count() == 1 and "מדריך הזכויות" in page.inner_text(
        "body"
    )
    page.get_by_role("button", name="מועיל", exact=True).first.click()
    page.wait_for_timeout(800)
    assert page.locator(".actions").count() == 1
    for word in TECH:
        assert word not in page.inner_text("body"), word


def test_the_next_step_path_keeps_one_row_of_actions(page, live):
    url, pipe = live
    pipe.generator.out = LAYERED
    _ask_in_page(page, url, "מה מגיע לי אחרי פציעה קשה בעבודה")
    _tap(page, "מה הצעד הבא?")
    assert page.locator(".actions").count() == 1 and "ממלאים טופס" in page.inner_text(
        "body"
    )


def test_the_service_screen_in_arabic(page, live):
    url, pipe = live
    pipe.generator.out = LAYERED
    page.goto(url + "/chat")
    page.wait_for_selector("#input")
    page.click("button[data-lang=ar]")
    page.fill("#input", "شو بحق لي بعد إصابة عمل خطيرة")
    page.keyboard.press("Enter")
    page.wait_for_timeout(2500)
    body = page.inner_text("body")
    assert (
        "لا حاجة لإدخال رقم هوية" in body
        and page.title() == "إيلاف: معلومات عن الحقوق والدعم"
    )
    assert page.locator(".actions").count() == 1
    assert page.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    )
    for word in TECH:
        assert word not in body


SIZES = """() => ({
  msg: parseFloat(getComputedStyle(document.querySelector('.msg.bot')).fontSize),
  input: parseFloat(getComputedStyle(document.querySelector('#input')).fontSize),
  send: parseFloat(getComputedStyle(document.querySelector('#send')).fontSize),
  note: parseFloat(getComputedStyle(document.querySelector('#t-note')).fontSize)})"""


def test_text_zoom_really_enlarges_text_and_nothing_is_clipped(page, live):
    url, pipe = live
    pipe.generator.out = "תשובה פשוטה בלי שכבות."
    page.goto(url + "/chat")
    page.wait_for_selector("#input")
    before = page.evaluate(SIZES)
    page.evaluate("document.documentElement.style.fontSize = '200%'")
    page.fill("#input", "מה מגיע לי אחרי פציעה קשה בעבודה")
    page.keyboard.press("Enter")
    page.wait_for_timeout(2500)
    after = page.evaluate(SIZES)
    assert before["msg"] == 16 and before["input"] == 16, before
    assert all(after[k] >= 1.9 * before[k] for k in before), (
        before,
        after,
    )  # every text scales, not just some
    assert page.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1"
    )
    box = page.locator("#send").bounding_box()
    assert (
        box and box["height"] >= after["send"]
    )  # the button is not shorter than its own text


def test_with_the_phone_keyboard_open_the_input_stays_in_view(page, live):
    url, _ = live
    page.set_viewport_size(
        {"width": 390, "height": 330}
    )  # what is left above an open keyboard
    page.goto(url + "/chat")
    page.wait_for_selector("#input")
    page.fill("#input", "שאלה ארוכה " * 30)
    box = page.locator("#input").bounding_box()
    assert box and box["y"] >= 0 and box["y"] + box["height"] <= 330, box
    send = page.locator("#send").bounding_box()
    assert send and send["y"] + send["height"] <= 330


def test_help_is_one_tap_from_the_header(page, live, monkeypatch):
    url, _ = live
    monkeypatch.setattr(
        config, "SUPPORT_TEXT", {"he": "לעזרה מאדם: 123", "ar": "", "en": ""}
    )
    page.goto(url + "/chat")
    page.wait_for_selector("#helpBtn")
    page.click("#helpBtn")
    page.wait_for_timeout(1500)
    assert "לעזרה מאדם: 123" in page.inner_text("body")


def test_the_staff_screen_keeps_the_tools_after_a_post_login(page, live):
    url, _ = live
    page.goto(url + "/staff")
    assert "Meta" not in page.inner_text("body")  # 404 page: not advertised
    page.goto(url + "/staff/login")
    page.fill("input[name=token]", "tok")
    page.click("button[type=submit]")
    page.wait_for_selector("#input")
    body = page.inner_text("body")
    assert "Meta" in body and "Twilio" in body and "כלי בדיקה" in body


@pytest.mark.parametrize("path", ["/staff/login", "/staff/logout"])
@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_cross_origin_post_cannot_change_session(client, monkeypatch, path, site):
    monkeypatch.setattr(config, "STAFF_TOKEN", "tok")
    cookie = staff_auth.new_session()
    client.cookies.set(staff_auth.SESSION_COOKIE, cookie)
    response = client.post(
        path,
        content="token=tok",
        headers={
            "Origin": "http://testserver",
            "Sec-Fetch-Site": site,
        },
        follow_redirects=False,
    )
    assert response.status_code == 403
    assert "set-cookie" not in response.headers
    assert client.get("/staff").status_code == 200


def test_logout_does_not_revoke_a_copy_of_the_stateless_cookie(client, monkeypatch):
    monkeypatch.setattr(config, "STAFF_TOKEN", "tok")
    response = client.post(
        "/staff/login",
        content="token=tok",
        headers={
            "Origin": "null",
            "Sec-Fetch-Site": "same-origin",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    cookie = client.cookies.get(staff_auth.SESSION_COOKIE)
    copied = TestClient(server.app)
    try:
        copied.cookies.set(staff_auth.SESSION_COOKIE, cookie)
        assert (
            client.post(
                "/staff/logout", headers={"Sec-Fetch-Site": "same-origin"}
            ).status_code
            == 200
        )
        assert client.get("/staff").status_code == 404
        assert copied.get("/staff").status_code == 200
        monkeypatch.setattr(config, "STAFF_TOKEN", "rotated")
        assert copied.get("/staff").status_code == 404
    finally:
        copied.close()


def test_browser_logout_returns_to_public_screen_and_removes_staff_access(page, live):
    url, _ = live
    page.goto(url + "/staff/login")
    page.fill("input[name=token]", "tok")
    page.click("button[type=submit]")
    page.wait_for_selector("#logoutBtn")
    page.click("#logoutBtn")
    page.wait_for_url(url + "/chat")
    page.wait_for_selector("#input")
    assert page.locator("#logoutBtn").count() == 0
    assert page.request.get(url + "/staff").status == 404


@pytest.mark.parametrize(
    "origin",
    [
        "http://[bad",
        "http://",
        "javascript:alert(1)",
        "null",
        "http://testserver@evil.example",
        "//testserver",
        "ftp://testserver",
    ],
)
def test_a_malformed_origin_is_refused_not_a_server_error(client, monkeypatch, origin):
    monkeypatch.setattr(config, "STAFF_TOKEN", "tok")
    for path in ("/staff/login", "/staff/logout"):
        r = client.post(
            path,
            content="token=tok",
            headers={
                "content-type": "application/x-www-form-urlencoded",
                "Origin": origin,
            },
        )
        assert r.status_code == 403


def test_the_input_limit_matches_the_servers(page, live):
    from app.channels import web

    url, _ = live
    page.goto(url + "/chat")
    page.wait_for_selector("#input")
    assert page.get_attribute("#input", "maxlength") == str(web._MAX_TEXT)


def test_a_failed_send_can_be_retried_only_while_it_is_the_latest_thing(page, live):
    url, _ = live
    page.goto(url + "/chat")
    page.wait_for_selector("#input")
    page.route(
        "**/chat/message",
        lambda r: r.fulfill(
            status=500, body='{"error":"failed"}', content_type="application/json"
        ),
    )
    page.fill("#input", "שאלה ראשונה")
    page.keyboard.press("Enter")
    page.wait_for_timeout(800)
    assert page.get_by_role("button", name="נסו שוב").count() == 1
    page.unroute("**/chat/message")
    page.fill("#input", "מה מגיע לי אחרי פציעה קשה בעבודה")
    page.keyboard.press("Enter")
    page.wait_for_timeout(2000)
    assert (
        page.get_by_role("button", name="נסו שוב").count() == 0
    )  # the old error no longer offers to resend
    assert "תשובה פשוטה בלי שכבות." in page.inner_text(
        "body"
    )  # and the answer is still there


def test_a_too_long_message_says_so_and_does_not_offer_to_send_it_again(page, live):
    url, _ = live
    page.goto(url + "/chat")
    page.wait_for_selector("#input")
    page.route(
        "**/chat/message",
        lambda r: r.fulfill(
            status=422, body='{"detail":"x"}', content_type="application/json"
        ),
    )
    page.fill("#input", "שאלה")
    page.keyboard.press("Enter")
    page.wait_for_timeout(800)
    assert "ארוכה מדי" in page.inner_text("body")
    assert page.get_by_role("button", name="נסו שוב").count() == 0
