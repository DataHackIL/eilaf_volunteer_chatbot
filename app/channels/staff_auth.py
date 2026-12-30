"""Who is staff: the checks behind the staff screen and the data it shows.

Three ways in, all checked on the server for every request:

* a Cloudflare Access login, proven by the signed ``Cf-Access-Jwt-Assertion`` (verified
  here against the team's published keys, so a forged header from a caller who can reach
  the origin directly is worth nothing);
* the plain ``Cf-Access-Authenticated-User-Email`` header, only when the operator says
  the origin is reachable through the tunnel alone (``EILAF_TRUST_ACCESS_HEADER=1``);
* a shared secret, exchanged once for a signed session cookie that expires on the server
  (the secret itself is never put in a URL or a cookie).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import time

from app.whatsapp import config

logger = logging.getLogger("whatsapp.staff")

SESSION_COOKIE = "eilaf_staff"
SESSION_SECONDS = 8 * 3600
_JWKS_TTL = 3600
_JWKS_MIN_INTERVAL = (
    60  # a token naming an unknown key cannot make us fetch more often than this
)
_jwks: dict = {"at": 0.0, "tried": 0.0, "keys": None}
_lock = threading.Lock()


def _fetch_jwks(team_domain: str) -> dict:
    import httpx

    res = httpx.get(f"https://{team_domain}/cdn-cgi/access/certs", timeout=5.0)
    res.raise_for_status()
    return res.json()


def _keys(team_domain: str, refresh: bool = False) -> dict:
    """The team's published keys, cached. One fetch at a time, and never more than one
    per ``_JWKS_MIN_INTERVAL`` (a failed fetch counts too), however many tokens ask."""
    with _lock:
        now = time.time()
        stale = _jwks["keys"] is None or now - _jwks["at"] > _JWKS_TTL
        if (refresh or stale) and now - _jwks["tried"] >= _JWKS_MIN_INTERVAL:
            _jwks["tried"] = now
            _jwks["keys"], _jwks["at"] = _fetch_jwks(team_domain), now
        return _jwks["keys"] or {"keys": []}


def access_email(assertion: str | None) -> str | None:
    """The e-mail in a verified Cloudflare Access token, else None. Never raises."""
    team, aud = config.CF_ACCESS_TEAM_DOMAIN, config.CF_ACCESS_AUD
    if not (assertion and team and aud):
        return None
    try:
        import jwt

        header = jwt.get_unverified_header(assertion)
        for attempt in (False, True):  # a rotated key: refetch once
            keys = _keys(team, refresh=attempt).get("keys", [])
            key = next((k for k in keys if k.get("kid") == header.get("kid")), None)
            if key:
                break
        else:
            return None
        claims = jwt.decode(
            assertion,
            jwt.PyJWK(key).key,
            algorithms=["RS256"],
            audience=aud,
            issuer=f"https://{team}",
            options={"require": ["exp", "iss", "aud"]},
        )
        email = claims.get("email")
        return email.strip().lower() if isinstance(email, str) and email else None
    except Exception:  # noqa: BLE001 - any failure to prove identity means "not proven"
        logger.info("access token not accepted", exc_info=True)
        return None


def _sign(expires: int) -> str:
    return hmac.new(
        config.STAFF_TOKEN.encode(), f"staff|{expires}".encode(), hashlib.sha256
    ).hexdigest()


def new_session() -> str:
    """A cookie value that proves a login and expires by itself (checked on every request)."""
    expires = int(time.time()) + SESSION_SECONDS
    return f"{expires}.{_sign(expires)}"


def session_valid(value: str | None) -> bool:
    """Any malformed cookie is simply not a session: it never raises."""
    if not (value and config.STAFF_TOKEN) or len(value) > 200:
        return False
    try:
        expires_text, sig = value.split(".", 1)
        expires = int(expires_text)
        return expires > time.time() and hmac.compare_digest(
            sig.encode("utf-8"), _sign(expires).encode("ascii")
        )
    except Exception:  # noqa: BLE001 - non-ASCII, bad number, anything else
        return False


def secret_ok(offered: str | None) -> bool:
    try:
        return bool(
            offered
            and config.STAFF_TOKEN
            and hmac.compare_digest(
                offered.encode("utf-8"), config.STAFF_TOKEN.encode("utf-8")
            )
        )
    except Exception:  # noqa: BLE001
        return False


def client_key(headers, peer: str | None) -> str:
    """Who a request is from, for counting and limiting.

    Behind the tunnel every request's socket peer is the tunnel itself, so counting by peer
    alone would make everyone one caller. The address Cloudflare saw (``Cf-Connecting-Ip``)
    is used only when the peer is a local or private one, i.e. a proxy in front of us; from a
    public address the header is just text the caller wrote, and the peer is the key.
    """
    import ipaddress

    seen = (headers.get("Cf-Connecting-Ip") or "").strip()
    try:
        behind_proxy = peer is None or not ipaddress.ip_address(peer).is_global
    except (
        ValueError
    ):  # not an address at all (a unix socket, a test client): local by nature
        behind_proxy = True
    if seen and behind_proxy:
        try:
            return str(ipaddress.ip_address(seen))
        except ValueError:
            pass
    return peer or "unknown"


class LoginThrottle:
    """Wrong-secret attempts, counted by the socket peer (not by a header the caller can
    set) and in total. Locked out for the window once a limit is reached."""

    WINDOW = 600.0
    PER_PEER = 5
    TOTAL = 20

    def __init__(self) -> None:
        self._failures: list[tuple[float, str]] = []
        self._lock = threading.Lock()

    def _recent(self) -> list[tuple[float, str]]:
        cutoff = time.time() - self.WINDOW
        self._failures = [f for f in self._failures if f[0] > cutoff]
        return self._failures

    def wait(self, peer: str) -> float:
        """Seconds to wait before another attempt is allowed (0 if allowed now)."""
        with self._lock:
            recent = self._recent()
            mine = [t for t, p in recent if p == peer]
            over = (len(mine) >= self.PER_PEER and mine[0]) or (
                len(recent) >= self.TOTAL and recent[0][0]
            )
            return max(0.0, over + self.WINDOW - time.time()) if over else 0.0

    def failed(self, peer: str) -> None:
        with self._lock:
            self._recent().append((time.time(), peer))


login_throttle = LoginThrottle()


def verified_email(headers) -> str:
    """The e-mail of the person Cloudflare Access let in, or "" when nobody proved it.

    Only a verified token counts. A token that is present but does not verify is a forgery
    or a mistake and is never "helped" by the unsigned header beside it; that header counts
    only when no token came at all, the operator opted in, and this is not prod.
    """
    assertion = headers.get("Cf-Access-Jwt-Assertion")
    email = access_email(assertion)
    if (
        not email
        and not assertion
        and config.TRUST_ACCESS_HEADER
        and not config.IS_PROD
    ):
        email = (
            headers.get("Cf-Access-Authenticated-User-Email") or ""
        ).strip().lower() or None
    return email or ""


def is_staff(headers, cookies) -> bool:
    email = verified_email(headers)
    if email and email in config.STAFF_EMAILS:
        return True
    if session_valid(cookies.get(SESSION_COOKIE)) or secret_ok(
        headers.get("X-Staff-Token")
    ):
        return True
    # Closed unless the operator opened it on purpose, and never in prod.
    return config.STAFF_OPEN and not config.IS_PROD


def same_origin(headers) -> bool:
    """A form POST must come from this site's own page. The browser says so itself:
    ``Sec-Fetch-Site`` (which a page cannot set) is decisive when present — it also covers
    the ``Origin: null`` a no-referrer page sends. Without it, ``Origin`` must be a bare
    origin (scheme://host[:port], no path, query or fragment) equal to the configured public
    one (``EILAF_PUBLIC_URL``) or, where that is unset, naming this request's Host.
    A request carrying neither is not a browser form."""
    site = headers.get("Sec-Fetch-Site")
    if site:
        return site in ("same-origin", "none")
    origin = headers.get("Origin")
    if not origin:
        return False
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(origin)
        public = urlsplit(config.PUBLIC_URL) if config.PUBLIC_URL else None
        if (
            parts.scheme not in ("http", "https")
            or not parts.netloc
            or parts.username
            or parts.password
        ):
            return False
        if (
            parts.path
            or parts.query
            or parts.fragment
            or origin.endswith(("/", "?", "#"))
        ):
            return False
        if public and public.netloc:
            return (parts.scheme, parts.netloc.lower()) == (
                public.scheme,
                public.netloc.lower(),
            )
        host = (headers.get("Host") or "").lower()
        return bool(host) and parts.netloc.lower() == host
    except ValueError:  # e.g. "http://[bad": a malformed Origin is a refusal, not a 500
        return False
