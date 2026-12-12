"""Authentication regressions without importing the RAG stack or a browser.

Former defects, now fixed, are kept as ordinary regression tests. No external service is contacted.
"""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from starlette.datastructures import Headers

from app.channels import staff_auth as auth
from app.whatsapp import config


@pytest.fixture(autouse=True)
def isolated_auth(monkeypatch):
    for name, value in {
        "STAFF_OPEN": False,
        "IS_PROD": False,
        "TRUST_ACCESS_HEADER": False,
        "STAFF_TOKEN": "test-secret",
        "STAFF_EMAILS": frozenset({"staff@example.org"}),
        "CF_ACCESS_TEAM_DOMAIN": "team.cloudflareaccess.com",
        "CF_ACCESS_AUD": "aud",
    }.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(auth, "_jwks", {"at": 0.0, "tried": 0.0, "keys": None})
    monkeypatch.setattr(auth, "login_throttle", auth.LoginThrottle())
    # Replace only this module's clock, not Python's process-wide time.time.
    clock = SimpleNamespace(now=1_800_000_000.0)
    monkeypatch.setattr(auth, "time", SimpleNamespace(time=lambda: clock.now))
    return clock


@pytest.mark.parametrize("offset, valid", [(-0.001, True), (0, False), (0.001, False)])
def test_session_expiry_boundary(isolated_auth, offset, valid):
    cookie = auth.new_session()
    isolated_auth.now += auth.SESSION_SECONDS + offset
    assert auth.session_valid(cookie) is valid


def test_secret_rotation_revokes_session_and_script_token(monkeypatch):
    cookie = auth.new_session()
    assert auth.session_valid(cookie)
    assert auth.secret_ok("test-secret")
    monkeypatch.setattr(config, "STAFF_TOKEN", "replacement-secret")
    assert not auth.session_valid(cookie)
    assert not auth.secret_ok("test-secret")
    assert auth.session_valid(auth.new_session())


@pytest.mark.parametrize(
    "value", [None, "", ".", "x.y", "9999999999.é", "9999999999.\ud800", "9" * 201]
)
def test_malformed_cookies_fail_closed(value):
    assert auth.session_valid(value) is False


@pytest.mark.parametrize("prod", [False, True])
@pytest.mark.parametrize("assertion", [None, "broken"])
def test_unsigned_header_fallback_matrix(monkeypatch, prod, assertion):
    monkeypatch.setattr(config, "IS_PROD", prod)
    monkeypatch.setattr(config, "TRUST_ACCESS_HEADER", True)
    monkeypatch.setattr(auth, "access_email", lambda token: None)
    headers = {"Cf-Access-Authenticated-User-Email": "Staff@Example.org"}
    if assertion is not None:
        headers["Cf-Access-Jwt-Assertion"] = assertion
    assert auth.is_staff(Headers(headers), {}) is (not prod and assertion is None)


@pytest.mark.parametrize(
    "headers, allowed",
    [
        ({}, False),
        ({"Host": "example.org"}, False),
        ({"Host": "example.org", "Origin": "null"}, False),
        ({"Host": "example.org", "Origin": "https://example.org"}, True),
        ({"Host": "example.org:8443", "Origin": "https://example.org:8443"}, True),
        ({"Host": "example.org", "Origin": "https://example.org:8443"}, False),
        ({"Host": "example.org", "Origin": "https://example.org.evil.test"}, False),
        ({"Sec-Fetch-Site": "same-origin", "Origin": "null"}, True),
        (
            {
                "Sec-Fetch-Site": "cross-site",
                "Host": "example.org",
                "Origin": "https://example.org",
            },
            False,
        ),
        (
            {
                "Sec-Fetch-Site": "same-site",
                "Host": "example.org",
                "Origin": "https://example.org",
            },
            False,
        ),
        ({"Sec-Fetch-Site": "unexpected"}, False),
    ],
)
def test_csrf_origin_and_fetch_metadata_matrix(headers, allowed):
    assert auth.same_origin(Headers(headers)) is allowed


@pytest.mark.parametrize("origin", ["//example.org", "ftp://example.org"])
def test_non_web_origins_are_rejected(origin):
    assert auth.same_origin(Headers({"Host": "example.org", "Origin": origin})) is False


def test_malformed_origin_fails_closed():
    assert (
        auth.same_origin(Headers({"Host": "example.org", "Origin": "https://["}))
        is False
    )


def test_peer_limit_and_exact_window_boundary(isolated_auth):
    throttle = auth.login_throttle
    for _ in range(throttle.PER_PEER):
        assert throttle.wait("peer") == 0
        throttle.failed("peer")
    assert throttle.wait("peer") == throttle.WINDOW
    assert throttle.wait("another-peer") == 0
    isolated_auth.now += throttle.WINDOW - 0.5
    assert throttle.wait("peer") == 0.5
    isolated_auth.now += 0.5
    assert throttle.wait("peer") == 0


def test_global_limit_across_distinct_peers(isolated_auth):
    throttle = auth.login_throttle
    for index in range(throttle.TOTAL):
        assert throttle.wait(str(index)) == 0
        throttle.failed(str(index))
    assert throttle.wait("new-peer") == throttle.WINDOW
    isolated_auth.now += throttle.WINDOW
    assert throttle.wait("new-peer") == 0


def test_concurrent_failure_recording_does_not_lose_attempts():
    throttle = auth.login_throttle
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(throttle.failed, map(str, range(throttle.TOTAL))))
    assert throttle.wait("new-peer") == throttle.WINDOW


def test_jwks_failed_fetch_is_throttled_then_recovers(monkeypatch, isolated_auth):
    calls = []

    def fetch(team):
        calls.append(team)
        if len(calls) == 1:
            raise OSError("simulated outage")
        return {"keys": [{"kid": "recovered"}]}

    monkeypatch.setattr(auth, "_fetch_jwks", fetch)
    with pytest.raises(OSError):
        auth._keys("team")
    isolated_auth.now += auth._JWKS_MIN_INTERVAL - 0.001
    assert auth._keys("team", refresh=True) == {"keys": []}
    assert len(calls) == 1
    isolated_auth.now += 0.001
    assert auth._keys("team", refresh=True)["keys"][0]["kid"] == "recovered"
    assert len(calls) == 2


def test_jwks_concurrent_refreshes_make_one_request(monkeypatch):
    calls = []
    monkeypatch.setattr(
        auth,
        "_fetch_jwks",
        lambda team: calls.append(team) or {"keys": [{"kid": "k1"}]},
    )
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(lambda _: auth._keys("team", refresh=True), range(24))
        )
    assert calls == ["team"]
    assert all(result == {"keys": [{"kid": "k1"}]} for result in results)


def test_signed_rotated_key_is_accepted_after_refresh_interval(
    monkeypatch, isolated_auth
):
    import json
    import time

    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    keys = [
        rsa.generate_private_key(public_exponent=65537, key_size=2048) for _ in range(2)
    ]
    published = []
    for index, key in enumerate(keys):
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
        jwk.update(kid=f"k{index}", alg="RS256", use="sig")
        published.append(jwk)
    calls = []

    def fetch(team):
        calls.append(team)
        return {"keys": [published[min(len(calls) - 1, 1)]]}

    monkeypatch.setattr(auth, "_fetch_jwks", fetch)

    def token(index):
        return jwt.encode(
            {
                "email": "staff@example.org",
                "aud": "aud",
                "iss": "https://team.cloudflareaccess.com",
                "exp": int(time.time()) + 3600,
            },
            keys[index],
            algorithm="RS256",
            headers={"kid": f"k{index}"},
        )

    assert auth.access_email(token(0)) == "staff@example.org"
    rotated = token(1)
    for _ in range(5):
        assert auth.access_email(rotated) is None
    assert len(calls) == 1
    isolated_auth.now += auth._JWKS_MIN_INTERVAL
    assert auth.access_email(rotated) == "staff@example.org"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "origin",
    [
        "https://example.org/path",
        "https://example.org/",
        "https://example.org?x=1",
        "https://example.org#f",
        "https://u:p@example.org",
    ],
)
def test_origin_must_be_a_bare_origin(origin):
    assert auth.same_origin(Headers({"Host": "example.org", "Origin": origin})) is False


@pytest.mark.parametrize(
    "origin,allowed",
    [
        ("https://zchuyot.eilaf.org", True),
        ("http://zchuyot.eilaf.org", False),
        ("https://zchuyot.eilaf.org:8443", False),
        ("https://chatbot:8000", False),
    ],
)
def test_with_a_public_url_the_origin_must_equal_it_in_scheme_host_and_port(
    monkeypatch, origin, allowed
):
    monkeypatch.setattr(auth.config, "PUBLIC_URL", "https://zchuyot.eilaf.org")
    assert (
        auth.same_origin(Headers({"Host": "chatbot:8000", "Origin": origin})) is allowed
    )
