"""Browser chat: a page at ``/chat`` and a JSON endpoint behind it.

For trying the product with the team before a WhatsApp number exists. It is the
same conversation as on WhatsApp — language detection, *Add details*, *Show
sources*, the report-a-conversation consent flow — only the transport differs:
the page POSTs what the user typed (or the button they pressed) and renders the
replies it gets back.

There is no login here. The page is meant to sit behind something that has one
(Cloudflare Access in front of the tunnel); do not expose it bare to the
internet. A conversation is keyed by a random session id the browser holds, and
prefixed ``web:`` so it can never collide with a WhatsApp id.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.channels import preview, rate_limiter, require_channel, staff_auth
from app.whatsapp import build, config, handoff, pii, retention, stats
from app.whatsapp.conversation import (
    ask_first,
    handle_message,
    is_live,
    support_report,
    take_trace,
)

logger = logging.getLogger("web")

router = APIRouter(dependencies=[Depends(require_channel("web"))])

_STATIC = Path(__file__).parent / "static"
_PAGE = _STATIC / "chat.html"
_STAFF_MARK = "window.__STAFF__ = false;"


def is_staff(request: Request) -> bool:
    """Whether the caller may see the staff screen and the data behind it. Checked on the
    server for every such request (see staff_auth): hiding a button is not access control."""
    return staff_auth.is_staff(request.headers, request.cookies)


def require_staff(request: Request) -> None:
    if not is_staff(request):
        raise HTTPException(
            status_code=404
        )  # not 403: the screen's existence is not advertised


def _page_html(staff: bool) -> str:
    html = _PAGE.read_text(encoding="utf-8")
    return html.replace(_STAFF_MARK, "window.__STAFF__ = true;", 1) if staff else html


# The id comes from the browser, so it is checked rather than trusted: anything
# that is not a plain token gets a fresh one instead of being used as a key.
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{16,64}")
_MAX_TEXT = 4000
# Retrieval plus an LLM call normally takes seconds. A call that is still going
# after this is stuck, and the page is better told so (and offered a retry) than
# left spinning. The turn keeps running in its thread; it is not killed.
_TURN_TIMEOUT = 120.0
# The page is one self-contained document, so the policy can be tight: nothing may
# load from anywhere else, and it cannot be framed by another site.
_PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
}


def _client_key(request: Request) -> str:
    """Who to count messages against: the caller's address (see ``staff_auth.client_key``).

    Never an identity header such as ``Cf-Access-Authenticated-User-Email``: on the public
    screen no Access login has been done, so the caller could invent a new one per request
    and never be limited.
    """
    return staff_auth.client_key(
        request.headers, request.client.host if request.client else None
    )


def _too_many(wait: float) -> JSONResponse:
    return JSONResponse(
        {"error": "rate"},
        status_code=429,
        headers={"Retry-After": str(max(1, round(wait)))},
    )


class Incoming(BaseModel):
    session: str | None = None
    text: str | None = Field(default=None, max_length=_MAX_TEXT)
    button_id: str | None = Field(default=None, max_length=100)


@router.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    """The bare hostname is what people are given; send it to the chat."""
    return RedirectResponse("/chat", status_code=307)


@router.get("/chat", response_class=HTMLResponse)
async def page() -> HTMLResponse:
    """The service screen: what a person asking about their rights sees, for everyone."""
    # Read per request: the file is small, and an edit shows up without a rebuild.
    return HTMLResponse(_page_html(False), headers=_PAGE_HEADERS)


@router.get(
    "/staff", response_class=HTMLResponse, dependencies=[Depends(require_staff)]
)
async def staff_page() -> HTMLResponse:
    """The same chat with the test tools: channel previews, sources of each answer,
    saving cases, the checklist. Staff only."""
    return HTMLResponse(_page_html(True), headers=_PAGE_HEADERS)


_LOGIN_FORM = """<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>כניסת צוות</title>
<style>body{font:1rem/1.5 system-ui,Arial,sans-serif;max-width:22rem;margin:3rem auto;padding:0 1rem}
input,button{font:inherit;padding:.6rem;width:100%;box-sizing:border-box;margin-top:.5rem}.err{color:#b3261e}</style></head>
<body><h1>כניסת צוות</h1>%ERR%<form method="post" action="/staff/login"><label>קוד גישה
<input type="password" name="token" autocomplete="current-password" required autofocus></label>
<button type="submit">כניסה</button></form></body></html>"""


@router.get("/staff/login", response_class=HTMLResponse, include_in_schema=False)
async def staff_login_form() -> HTMLResponse:
    if not config.STAFF_TOKEN:
        raise HTTPException(status_code=404)
    return HTMLResponse(_LOGIN_FORM.replace("%ERR%", ""), headers=_PAGE_HEADERS)


@router.post("/staff/login", include_in_schema=False)
async def staff_login(request: Request) -> Response:
    """Exchange the secret (sent in the body, never in a URL) for a signed cookie that the
    server expires. Only from this site's own form; wrong attempts are throttled by the
    caller's address (a forwarded address is believed only from a local proxy)."""
    if not config.STAFF_TOKEN:
        raise HTTPException(status_code=404)
    if not staff_auth.same_origin(request.headers):
        raise HTTPException(status_code=403)
    peer = _client_key(request)
    wait = staff_auth.login_throttle.wait(peer)
    if wait:
        return _too_many(wait)
    from urllib.parse import parse_qs

    body = (await request.body())[:2000].decode("utf-8", "replace")
    offered = (parse_qs(body).get("token") or [""])[0]
    if not staff_auth.secret_ok(offered):
        staff_auth.login_throttle.failed(peer)
        return HTMLResponse(
            _LOGIN_FORM.replace("%ERR%", '<p class="err" role="alert">הקוד שגוי.</p>'),
            status_code=401,
            headers=_PAGE_HEADERS,
        )
    res = RedirectResponse("/staff", status_code=303)
    res.set_cookie(
        staff_auth.SESSION_COOKIE,
        staff_auth.new_session(),
        httponly=True,
        samesite="strict",
        secure=config.IS_PROD,
        max_age=staff_auth.SESSION_SECONDS,
    )
    return res


@router.post("/staff/logout", include_in_schema=False)
async def staff_logout(request: Request) -> Response:
    """End this browser's staff session. The cookie is stateless, so this clears it here;
    a copy of it elsewhere lives until it expires (8 hours) or the secret is changed."""
    if not staff_auth.same_origin(request.headers):
        raise HTTPException(status_code=403)
    res = JSONResponse({"ok": True})
    res.delete_cookie(
        staff_auth.SESSION_COOKIE,
        httponly=True,
        samesite="strict",
        secure=config.IS_PROD,
    )
    return res


@router.post("/chat/message")
async def message(incoming: Incoming, request: Request) -> JSONResponse:
    wait = rate_limiter().check(f"web:{_client_key(request)}")
    if wait:
        return _too_many(wait)
    session = (
        incoming.session
        if incoming.session and _SESSION_ID.fullmatch(incoming.session)
        else uuid.uuid4().hex
    )
    text = (incoming.text or "").strip() or None
    wa_id = f"web:{session}"
    started = time.monotonic()
    try:
        # The page greets the user itself, on load, so a question that reaches a
        # conversation the server no longer has (a redeploy, or hours idle) is a
        # real question: answer it rather than reply with a second greeting.
        if text and not incoming.button_id and not is_live(wa_id):
            call = (ask_first, wa_id, text)
        else:
            call = (handle_message, wa_id, text, incoming.button_id)
        # Retrieval plus an LLM call: blocking, so off the event loop.
        replies = await asyncio.wait_for(run_in_threadpool(*call), _TURN_TIMEOUT)
    except TimeoutError:
        logger.error(
            "web chat turn still running after %.0fs (session %s…)",
            _TURN_TIMEOUT,
            session[:6],
        )
        return JSONResponse({"session": session, "error": "timeout"}, status_code=504)
    except Exception:  # noqa: BLE001 — report to the page, keep the server up
        logger.exception("web chat failed for session %s…", session[:6])
        return JSONResponse({"session": session, "error": "failed"}, status_code=500)
    logger.info("web turn %.1fs (session %s…)", time.monotonic() - started, session[:6])
    staff = await run_in_threadpool(
        is_staff, request
    )  # may fetch the team's keys: off the event loop
    trace = None
    if staff:
        trace = take_trace(wa_id)
        if trace:
            # May run the embedder (non-Hebrew answers): off the event loop.
            trace["support"] = await run_in_threadpool(support_report, trace)
    else:
        take_trace(
            wa_id
        )  # drop it: a later staff read must not find a public user's trace
    return JSONResponse(
        {
            "session": session,
            "replies": [
                {
                    "body": reply.body,
                    "buttons": [
                        {"id": bid, "title": title}
                        for bid, title in (reply.buttons or [])
                    ],
                    # How each WhatsApp channel would deliver this reply, so the
                    # page can show it as a user there would see it.
                    **({"delivery": preview.delivery(reply)} if staff else {}),
                }
                for reply in replies
            ],
            # What the answer was grounded in; present only for a turn that made one, and
            # only for staff: it holds passages, similarity scores and timings.
            "trace": trace,
        },
        headers={"Cache-Control": "no-store"},
    )


# --- feedback -------------------------------------------------------------------
# What a tester thought of an answer, with the question and answer it was about so
# the line stands on its own. This is the point of a test deployment, so it is kept:
# one JSON object per line in <EILAF_REPORT_DIR>/feedback/feedback.jsonl (bind-mounted
# from the host under compose, so it survives a redeploy). It holds what the tester
# typed — which is why the page tells them not to enter real victims' details.
_feedback_lock = retention.JSONL_LOCK  # shared with the retention trim


class Feedback(BaseModel):
    session: str | None = None
    rating: Literal["up", "down"]
    note: str = Field(default="", max_length=1000)
    question: str = Field(default="", max_length=_MAX_TEXT)
    answer: str = Field(default="", max_length=20000)
    lang: str | None = Field(default=None, max_length=5)


def _scrub(record: dict) -> None:
    """Hide ids, cards, phones, emails and introduced names in what a tester typed or
    what the bot echoed, before it is written to disk."""
    for key in ("question", "answer", "note", "expected"):
        if isinstance(record.get(key), str):
            record[key] = pii.scrub(record[key])
    g = record.get("grounding")
    if isinstance(g, dict):
        for key in ("before", "after"):
            if isinstance(g.get(key), str):
                g[key] = pii.scrub(g[key])
        for item in g.get("removed") or []:
            if isinstance(item, dict) and isinstance(item.get("sentence"), str):
                item["sentence"] = pii.scrub(item["sentence"])


def _append_feedback(record: dict) -> None:
    folder = Path(config.REPORT_DIR) / "feedback"
    folder.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with _feedback_lock, (folder / "feedback.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


@router.post("/chat/feedback")
async def feedback(item: Feedback, request: Request) -> JSONResponse:
    wait = rate_limiter().check(f"web-feedback:{_client_key(request)}")
    if wait:
        return _too_many(wait)
    record = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        # Set by Cloudflare Access after login; says who tested, not who is trusted.
        "who": staff_auth.verified_email(request.headers),
        "session": (item.session or "")[:8],
        "build": build.label(),
        **item.model_dump(exclude={"session"}),
    }
    _scrub(record)
    try:
        await run_in_threadpool(_append_feedback, record)
    except OSError:
        logger.exception("could not store feedback")
        return JSONResponse({"error": "failed"}, status_code=500)
    logger.info("feedback %s from session %s…", item.rating, record["session"])
    return JSONResponse({"ok": True})


# --- test cases ------------------------------------------------------------------
# A tester's verdict on one answer, saved so the same question can be run again after
# the corpus or the prompt changes (scripts/rerun_cases.py). Where feedback says "this
# was bad", a case says what kind of bad: the corpus has nothing (missing), the answer
# contradicts it (wrong), it asserts more than the passages support (overconfident).
# That is the difference between fixing the data and fixing the prompt.
VERDICTS = ("ok", "wrong", "missing", "overconfident", "other")


class Case(BaseModel):
    session: str | None = None
    verdict: Literal["ok", "wrong", "missing", "overconfident", "other"]
    note: str = Field(default="", max_length=1000)
    question: str = Field(min_length=1, max_length=_MAX_TEXT)
    answer: str = Field(default="", max_length=20000)
    lang: str | None = Field(default=None, max_length=5)
    # The ids of the passages the answer was grounded in (``benefits.json#3``): what a
    # rerun compares against to see whether retrieval changed.
    sources: list[str] = Field(default_factory=list, max_length=40)
    retrieve_ms: int | None = Field(default=None, ge=0, le=10_000_000)
    generate_ms: int | None = Field(default=None, ge=0, le=10_000_000)
    # 1-5 per dimension, on top of the verdict: an answer can be accurate yet too long.
    ratings: dict[Literal["accurate", "complete", "clear", "tone"], int] = Field(
        default_factory=dict
    )
    # The id of the checklist scenario this case came from (see chat.html), if any.
    scenario: str | None = Field(default=None, max_length=40)
    # What the grounding check did to this answer (before / after, each removed figure
    # and why, which checks ran): the reviewer decides from it, not from the verdict alone.
    grounding: dict | None = None
    # The guided questions. "unsure" is an answer: a reviewer who cannot tell should not
    # have to pick between right and wrong.
    checklist: dict[
        Literal["answers", "supported", "condition_missing", "next_step_clear"],
        Literal["yes", "no", "unsure"],
    ] = Field(default_factory=dict)
    # What the answer should have said, in the reviewer's words.
    expected: str = Field(default="", max_length=1000)

    @field_validator("grounding")
    @classmethod
    def _grounding_small(cls, value: dict | None) -> dict | None:
        if value is not None and len(json.dumps(value, ensure_ascii=False)) > 60_000:
            raise ValueError("grounding too large")
        return value

    @field_validator("ratings")
    @classmethod
    def _ratings_in_range(cls, value: dict) -> dict:
        if any(not 1 <= v <= 5 for v in value.values()):
            raise ValueError("ratings are 1-5")
        return value


def _cases_file() -> Path:
    return Path(config.REPORT_DIR) / "feedback" / "cases.jsonl"


def _append_case(record: dict) -> None:
    path = _cases_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with _feedback_lock, path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


@router.get("/chat/version", dependencies=[Depends(require_staff)])
async def version() -> JSONResponse:
    """The build under test: code, prompt, model and corpus (see app/whatsapp/build.py)."""
    return JSONResponse(build.stamp(), headers={"Cache-Control": "no-store"})


@router.get("/chat/stats", dependencies=[Depends(require_staff)])
async def usage_stats(days: int = 7) -> JSONResponse:
    """Answers, failures, tokens and latency per day: numbers only, no text."""
    data = await run_in_threadpool(stats.summary, max(1, min(days, 90)))
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


@router.post("/chat/case", dependencies=[Depends(require_staff)])
async def save_case(item: Case, request: Request) -> JSONResponse:
    wait = rate_limiter().check(f"web-feedback:{_client_key(request)}")
    if wait:
        return _too_many(wait)
    record = {
        "id": uuid.uuid4().hex[:10],
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "who": staff_auth.verified_email(request.headers),
        "session": (item.session or "")[:8],
        "build": build.label(),
        **item.model_dump(exclude={"session"}),
    }
    _scrub(record)
    try:
        await run_in_threadpool(_append_case, record)
    except OSError:
        logger.exception("could not store test case")
        return JSONResponse({"error": "failed"}, status_code=500)
    return JSONResponse({"ok": True, "id": record["id"]})


# --- handling findings ----------------------------------------------------------------
# A case is a finding to be handled: who owns it, how serious it is, where it stands, what
# was changed and whether the same question passed when asked again. Kept as events beside
# the cases (the case lines are never rewritten); the latest event per case wins.
STATUSES = ("new", "in_progress", "awaiting_retest", "closed")
SEVERITIES = ("low", "medium", "high")


class Triage(BaseModel):
    id: str = Field(min_length=4, max_length=20, pattern=r"^[0-9a-f]+$")
    status: Literal["new", "in_progress", "awaiting_retest", "closed"] | None = None
    severity: Literal["low", "medium", "high"] | None = None
    owner: str | None = Field(default=None, max_length=80)
    fix: str | None = Field(default=None, max_length=1000)
    retest: Literal["passed", "failed", "unsure"] | None = None


def _events_file() -> Path:
    return Path(config.REPORT_DIR) / "feedback" / "case_events.jsonl"


def _append_event(record: dict) -> None:
    path = _events_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _feedback_lock, path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_events() -> dict[str, dict]:
    """The state of each case: its events folded in order, a field set later replacing an earlier one."""
    path = _events_file()
    state: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict) and ev.get("id"):
                cur = state.setdefault(ev["id"], {})
                cur.update(
                    {
                        k: v
                        for k, v in ev.items()
                        if k in ("status", "severity", "owner", "fix", "retest")
                        and v is not None
                    }
                )
                cur["updated_at"] = ev.get("at")
    return state


@router.post("/chat/case/triage", dependencies=[Depends(require_staff)])
async def triage_case(item: Triage, request: Request) -> JSONResponse:
    wait = rate_limiter().check(f"web-feedback:{_client_key(request)}")
    if wait:
        return _too_many(wait)
    record = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "by": staff_auth.verified_email(request.headers),
        **{k: v for k, v in item.model_dump().items() if v is not None},
    }
    for key in ("fix", "owner"):
        if isinstance(record.get(key), str):
            record[key] = pii.scrub(record[key])
    try:
        await run_in_threadpool(_append_event, record)
    except OSError:
        logger.exception("could not store case event")
        return JSONResponse({"error": "failed"}, status_code=500)
    return JSONResponse({"ok": True})


_RATING_COLUMNS = ("rate_accurate", "rate_complete", "rate_clear", "rate_tone")
_CSV_COLUMNS = (
    "id",
    "at",
    "who",
    "build",
    "status",
    "severity",
    "owner",
    "verdict",
    "expected",
    "checklist",
    "question",
    "answer",
    "note",
    "sources",
    "lang",
    "retrieve_ms",
    "generate_ms",
    "scenario",
    *_RATING_COLUMNS,
)


def _safe_cell(value) -> str:
    """A spreadsheet treats a cell starting with = + - @ as a formula. These cells hold
    what testers typed and what a model wrote, so neutralise that: a leading
    apostrophe makes Excel show the text as text."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def cases_csv() -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(_CSV_COLUMNS)
    path = _cases_file()
    events = _read_events()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a torn line must not take the export down
            if not isinstance(record, dict):
                continue  # nor a line that is valid JSON but not a case ("null", "[]")
            record["sources"] = " | ".join(record.get("sources") or [])
            record["checklist"] = " ".join(
                f"{k}={v}" for k, v in (record.get("checklist") or {}).items()
            )
            record.update({"status": "new", **events.get(record.get("id") or "", {})})
            for dim in ("accurate", "complete", "clear", "tone"):
                record["rate_" + dim] = (record.get("ratings") or {}).get(dim)
            writer.writerow([_safe_cell(record.get(col)) for col in _CSV_COLUMNS])
    return out.getvalue()


def read_cases(limit: int = 500) -> list[dict]:
    """Newest first. A torn line is skipped, as in the CSV export."""
    path = _cases_file()
    out: list[dict] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and record.get("question"):
                out.append(record)
    events = _read_events()
    for record in out:
        record.update({"status": "new", **events.get(record.get("id") or "", {})})
    return out[::-1][:limit]


@router.get("/chat/cases", dependencies=[Depends(require_staff)])
async def list_cases(limit: int = 500) -> JSONResponse:
    data = await run_in_threadpool(read_cases, max(1, min(limit, 2000)))
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


@router.get(
    "/chat/review", response_class=HTMLResponse, dependencies=[Depends(require_staff)]
)
async def review_page() -> HTMLResponse:
    return HTMLResponse(
        (_STATIC / "review.html").read_text(encoding="utf-8"), headers=_PAGE_HEADERS
    )


@router.get("/chat/cases.csv", dependencies=[Depends(require_staff)])
async def export_cases() -> Response:
    body = await run_in_threadpool(cases_csv)
    return Response(
        # A BOM, so Excel opens the Hebrew and Arabic as UTF-8 rather than as mojibake.
        "\ufeff" + body,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="eilaf-test-cases.csv"',
            "Cache-Control": "no-store",
        },
    )


# --- requests for a person to get back ------------------------------------------------
# What a person asked for under "Help from a person" (EILAF_HANDOFF=1): who to reach and
# how, what they need, and the conversation they approved sharing. Staff only, like the
# cases; handling is kept as events beside the requests (see app/whatsapp/handoff.py).


class HelpUpdate(BaseModel):
    id: str = Field(min_length=4, max_length=20, pattern=r"^[0-9a-f]+$")
    status: Literal["new", "contacted", "closed"] | None = None
    owner: str | None = Field(default=None, max_length=80)
    note: str | None = Field(default=None, max_length=1000)


@router.get(
    "/chat/help", response_class=HTMLResponse, dependencies=[Depends(require_staff)]
)
async def help_page() -> HTMLResponse:
    return HTMLResponse(
        (_STATIC / "help.html").read_text(encoding="utf-8"), headers=_PAGE_HEADERS
    )


@router.get("/chat/help/list", dependencies=[Depends(require_staff)])
async def help_list(limit: int = 500) -> JSONResponse:
    data = await run_in_threadpool(handoff.read_requests, max(1, min(limit, 2000)))
    return JSONResponse(
        {"enabled": config.HANDOFF, "requests": data},
        headers={"Cache-Control": "no-store"},
    )


@router.post("/chat/help/update", dependencies=[Depends(require_staff)])
async def help_update(item: HelpUpdate, request: Request) -> JSONResponse:
    wait = rate_limiter().check(f"web-feedback:{_client_key(request)}")
    if wait:
        return _too_many(wait)
    record = {
        "by": staff_auth.verified_email(request.headers),
        **{k: v for k, v in item.model_dump().items() if v is not None},
    }
    try:
        await run_in_threadpool(handoff.add_event, record)
    except OSError:
        logger.exception("could not store help-request event")
        return JSONResponse({"error": "failed"}, status_code=500)
    return JSONResponse({"ok": True})
