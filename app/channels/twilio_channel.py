"""WhatsApp through Twilio: an inbound webhook and an outbound REST sender.

The same conversation as the Meta channel, over Twilio's WhatsApp API:

* **In**  — Twilio POSTs a form to ``/twilio/webhook`` for every message. We check
  the ``X-Twilio-Signature`` HMAC, map the message to ``(text, button_id)`` and
  answer ``200`` at once. Retrieval plus an LLM call routinely outlasts Twilio's
  15-second webhook timeout, so the reply is not put in the HTTP response.
* **Out** — the reply goes through the Messages REST API, in a background task.

**Buttons.** WhatsApp reply buttons through Twilio need a pre-created Content
Template per message, and every answer here is different text. So a reply that
carries buttons is sent as numbered options instead, and the user answers with
the number (or the option's own words); both map back to the same button id the
state machine already understands. A tap from a real quick-reply template, which
Twilio delivers as ``ButtonPayload``, is honoured too, so a template-based
setup keeps working.

**Limits.** Twilio caps a message body at 1600 characters, so long answers are
split on paragraph boundaries. Outside the sandbox, a business-initiated message
more than 24 hours after the user's last one needs an approved template; this
bot only ever replies, so the window is always open when it sends.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from urllib.parse import parse_qs

import httpx
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Request,
    Response,
)

from app.channels import notify_if_slow, rate_limiter, require_channel, who
from app.whatsapp import config
from app.whatsapp.client import split_text
from app.whatsapp.conversation import (
    Reply,
    error_notice,
    handle_message,
    is_live,
    slow_notice,
    text_only_notice,
)

logger = logging.getLogger("twilio")

router = APIRouter(dependencies=[Depends(require_channel("twilio"))])

_API = "https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
_TIMEOUT = 30.0
# Twilio rejects bodies over 1600 characters; stay under it with margin.
MAX_BODY = 1500
# Shown under numbered options. Trilingual for the same reason the language
# prompt is: at this point the user's language may still be a guess.
CHOICE_HINT = "↩️ השיבו במספר · أجيبوا برقم · Reply with a number"

# Retries and duplicates: Twilio re-sends a webhook it believes failed. A message
# id seen recently is acknowledged and dropped rather than answered twice.
_SEEN: OrderedDict[str, None] = OrderedDict()
_SEEN_MAX = 2000

# The options last offered to each sender, so "2" can mean the second one. Bounded
# like the sessions it mirrors; an entry the conversation has outlived is stale
# but harmless — a number with nothing offered is just text.
_OFFERED: OrderedDict[str, list[tuple[str, str]]] = OrderedDict()
_OFFERED_MAX = 5000


# --- signature ----------------------------------------------------------------


def compute_signature(
    auth_token: str, url: str, params: Mapping[str, Sequence[str]]
) -> str:
    """Twilio's request signature: base64(HMAC-SHA1(token, url + sorted params)).

    The URL is the full one Twilio called. Each parameter contributes its name and
    value, parameters ordered by name and repeated values by value. This is
    Twilio's published algorithm; ``tests/test_twilio_channel.py`` checks it
    against Twilio's own ``RequestValidator``.
    """
    data = url
    for name in sorted(params):
        for value in sorted(set(params[name])):
            data += name + value
    digest = hmac.new(auth_token.encode(), data.encode(), hashlib.sha1).digest()
    return base64.b64encode(digest).decode()


def _callback_url(request: Request) -> str:
    """The exact URL Twilio signed: the configured public origin + path + query."""
    url = config.PUBLIC_URL + request.url.path
    if request.url.query:
        url += "?" + request.url.query
    return url


def _verify_signature(request: Request, params: Mapping[str, Sequence[str]]) -> None:
    """Reject anything Twilio did not sign. Mandatory: there is no open mode.

    Unlike the Meta channel this has no skip-if-unconfigured path: the channel
    cannot be switched on without ``TWILIO_AUTH_TOKEN`` (the boot check), and a
    webhook that answers anyone drives the pipeline and sends WhatsApp messages
    at our expense.
    """
    token = config.TWILIO_AUTH_TOKEN
    given = request.headers.get("X-Twilio-Signature", "")
    expected = compute_signature(token, _callback_url(request), params) if token else ""
    if not token or not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="bad signature")


# --- inbound ------------------------------------------------------------------


def _first(params: Mapping[str, Sequence[str]], name: str) -> str | None:
    values = params.get(name)
    return values[0] if values else None


def map_input(
    sender: str, text: str | None, payload: str | None
) -> tuple[str | None, str | None]:
    """Turn what the user sent into ``(text, button_id)`` for the state machine.

    A quick-reply payload is a button already. Otherwise a typed number or the
    exact words of an option we last offered is that option; anything else is
    ordinary text.
    """
    if payload:
        return None, payload
    typed = (text or "").strip()
    offered = _OFFERED.get(sender)
    if offered and typed:
        if typed.isdecimal() and 1 <= int(typed) <= len(offered):
            return None, offered[int(typed) - 1][0]
        for button_id, title in offered:
            if typed.casefold() == title.strip().casefold():
                return None, button_id
    return (typed or None), None


@router.post("/twilio/webhook")
async def receive(request: Request, background: BackgroundTasks) -> Response:
    raw = await request.body()
    params = parse_qs(raw.decode("utf-8", "replace"), keep_blank_values=True)
    _verify_signature(request, params)

    sid = _first(params, "MessageSid")
    sender = _first(params, "From")  # "whatsapp:+9725…"
    if not sender:
        return _ack()
    if sid:
        if sid in _SEEN:
            logger.info("duplicate delivery of %s ignored", sid)
            return _ack()
        _SEEN[sid] = None
        while len(_SEEN) > _SEEN_MAX:
            _SEEN.popitem(last=False)

    wait = rate_limiter().check(f"twilio:{sender}")
    if wait:
        # Dropped, not answered: a reply would itself be a billable message.
        logger.warning(
            "rate limit: dropping a message from %s (retry in %.0fs)", who(sender), wait
        )
        return _ack()

    text, button_id = map_input(
        sender, _first(params, "Body"), _first(params, "ButtonPayload")
    )
    background.add_task(_process, sender, text, button_id)
    return _ack()


def _ack() -> Response:
    # An empty TwiML document: acknowledged, nothing to say in the HTTP response.
    return Response(
        content="<Response></Response>", media_type="text/xml", status_code=200
    )


def _process(sender: str, text: str | None, button_id: str | None) -> None:
    """Advance the conversation and send the reply/-ies (runs off the request)."""
    try:
        if text is None and button_id is None and is_live(sender):
            _send(sender, text_only_notice(sender))  # media with no words
            return
        with notify_if_slow(
            lambda notice: send_text(sender, notice),
            slow_notice(sender),
            config.SLOW_NOTICE_SECONDS,
        ):
            replies = handle_message(sender, text, button_id)
        for reply in one_list(replies):
            _send(sender, reply)
    except Exception:  # noqa: BLE001 — background task: log, don't crash the worker
        logger.exception("failed handling message from %s", who(sender))
        try:
            _send(sender, error_notice(sender))  # never leave the user in silence
        except Exception:  # noqa: BLE001
            logger.warning("could not send the error notice", exc_info=True)


# --- outbound -----------------------------------------------------------------


def one_list(replies: Sequence[Reply]) -> list[Reply]:
    """A turn's replies with all their options under the last one.

    The options are numbered text here, and only the last list offered can be answered
    by number: two lists in one turn would make "1" mean two things.
    """
    options = [option for reply in replies for option in reply.buttons or []]
    if not options:
        return list(replies)
    return [Reply(r.body) for r in replies[:-1]] + [
        Reply(replies[-1].body, buttons=options)
    ]


def render(reply: Reply) -> str:
    """A reply as one plain-text body: the text, then numbered options if any."""
    if not reply.buttons:
        return reply.body
    options = "\n".join(
        f"{n}. {title}" for n, (_id, title) in enumerate(reply.buttons, start=1)
    )
    return f"{reply.body}\n\n{options}\n{CHOICE_HINT}"


def split_body(body: str, limit: int = MAX_BODY) -> list[str]:
    """Cut ``body`` into pieces of at most ``limit`` characters (see client.split_text)."""
    return split_text(body, limit)


def _send(sender: str, reply: Reply) -> None:
    if reply.buttons:
        _OFFERED[sender] = list(reply.buttons)
        _OFFERED.move_to_end(sender)
        while len(_OFFERED) > _OFFERED_MAX:
            _OFFERED.popitem(last=False)
    else:
        _OFFERED.pop(sender, None)
    for piece in split_body(render(reply)):
        send_text(sender, piece)


def send_text(to: str, body: str) -> None:
    """Send one WhatsApp message through the Messages API."""
    resp = httpx.post(
        _API.format(sid=config.TWILIO_ACCOUNT_SID),
        auth=(config.TWILIO_ACCOUNT_SID, config.TWILIO_AUTH_TOKEN),
        data={"From": config.TWILIO_WHATSAPP_FROM, "To": to, "Body": body},
        timeout=_TIMEOUT,
    )
    if resp.is_error:
        # Twilio says why in the body (an unjoined sandbox number is 63015, a
        # closed 24h window 63016); a bare status line would hide it.
        raise httpx.HTTPStatusError(
            f"{resp.status_code} from Twilio: {resp.text[:500]}",
            request=resp.request,
            response=resp,
        )
