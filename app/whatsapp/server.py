"""FastAPI server for the chatbot's front-ends.

The WhatsApp Cloud API webhook lives here (below); the browser chat and the
Twilio WhatsApp webhook are in ``app/channels`` and mounted on the same app.
``EILAF_CHANNELS`` (default ``meta``) says which of them are live.

The Meta channel:

Two endpoints on ``/webhook``:

* ``GET``  — Meta's one-time verification handshake (echo ``hub.challenge``).
* ``POST`` — inbound messages. We validate the ``X-Hub-Signature-256`` HMAC,
  pull the text / tapped-button out of the payload, and hand it to the
  conversation state machine. The (blocking) retrieval + generation runs in a
  background task so we return ``200`` to Meta immediately — Meta retries on a
  slow/failed response, which would otherwise double-process a turn.

  Only what the user actually sent gets that far: WhatsApp also delivers events
  nobody typed (see ``_UNPROMPTED_TYPES``), and answering one means greeting a
  user who never said hello.

Run with ``python -m app.whatsapp.server`` (uvicorn, single worker so the warm
pipeline is loaded once and shared).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from app.channels import (
    install_log_redaction,
    notify_if_slow,
    rate_limiter,
    require_channel,
    twilio_channel,
    web,
    who,
)
from app.whatsapp import admin, build, client, config, freshness_check, retention
from app.whatsapp.conversation import (
    Reply,
    error_notice,
    handle_message,
    is_live,
    slow_notice,
    text_only_notice,
)
from app.whatsapp.pipeline_singleton import get_pipeline
from app.whatsapp.reporting import install_log_handler

# uvicorn configures its own loggers but leaves the ROOT logger bare, so records
# from this one propagate to a handler-less root: anything below WARNING is
# dropped and never reaches `docker compose logs`. That silently hid the boot
# check's "token ok, expires in N days" line — the half of the check that tells
# you it ran at all. basicConfig is a no-op when handlers already exist, so this
# defers to any real logging config rather than fighting it.
logging.basicConfig(
    level=os.environ.get("EILAF_LOG_LEVEL", "INFO"),
    format="%(levelname)s:     %(name)s: %(message)s",
)
logger = logging.getLogger("whatsapp")
# httpx logs every request URL at INFO, and the boot check's debug_token call
# carries the access token and the app secret in its query string — so at INFO
# both land in the log, which EILAF_ENV=dev also uploads to the store. Its
# failures still surface: they are raised to the caller, not logged here.
logging.getLogger("httpx").setLevel(logging.WARNING)

# Under EILAF_ENV=dev only, a second handler copies the log to the store, so it
# outlives the container that `--force-recreate` replaces. Installed here rather
# than in the lifespan so the boot check's own lines are captured too. Returns
# None in every other mode, and `logging.shutdown` flushes it on the way out.
_log_handler = install_log_handler()
install_log_redaction()  # after the store handler exists, so it is covered too


# Warn this far ahead of the access token's expiry. The dashboard's tokens last
# 24h and an exchanged one 60 days, so a week is enough notice to rotate without
# crying wolf on every boot.
_TOKEN_WARN_SECONDS = 7 * 24 * 3600


def _check_access_token() -> None:
    """Report the access token's health at boot; refuse to serve on a dead one.

    An expired token fails *asymmetrically*: Meta keeps delivering webhooks and
    still shows a healthy callback URL, so the bot receives everything and
    answers nothing. That is invisible without watching the logs, which nobody
    does on an unattended host — hence a check at the one moment someone is
    likely to be looking, and a hard stop under EILAF_ENV=prod.
    """
    status = client.check_token()
    if status.usable is None:
        # Unknown, not broken — a Graph API blip must not keep the bot down.
        logger.warning("access token not verified: %s", status.detail)
        return
    if not status.usable:
        message = f"WHATSAPP_ACCESS_TOKEN was rejected by Meta — {status.detail}"
        if config.IS_PROD:
            raise RuntimeError(message + " (refusing to start: replies would fail)")
        logger.error("%s — replies WILL fail", message)
        return

    left = status.seconds_left
    if left is None:
        logger.info("access token ok (expiry unknown; set WHATSAPP_APP_ID to see it)")
    elif left <= 0:
        logger.error("access token expired %d days ago", -left // 86400)
    elif left < _TOKEN_WARN_SECONDS:
        logger.warning("access token expires in %d days — rotate it", left // 86400)
    else:
        logger.info("access token ok, expires in %d days", left // 86400)


def _log_wiring() -> None:
    """One screen at boot saying what this instance is wired to.

    The settings are scattered over .env, compose and their defaults; this is
    the one place they are all visible, at the moment someone is watching.
    """
    store = (
        config.REPORT_BUCKET and f"s3://{config.REPORT_BUCKET}/{config.REPORT_PREFIX}"
    )
    logger.info(
        "wired up:\n"
        "  mode            %s\n"
        "  answer engine   %s (EILAF_GENERATOR)\n"
        "  corpus          %d files, %d passages\n"
        "  reports         %s\n"
        "  retention       %s\n"
        "  returning users %s\n"
        "  Meta webhook    callback URL = <public URL>/webhook, verify token = "
        "WHATSAPP_VERIFY_TOKEN (with compose: docker compose logs tunnel)\n"
        "  channels        %s (EILAF_CHANNELS)",
        config.ENV or "local (EILAF_ENV unset)",
        config.GENERATOR,
        len(config.corpus_files()),
        len(getattr(get_pipeline(), "documents", None) or []),
        store or config.REPORT_DIR,
        (
            f"{config.RETENTION_DAYS} days (local files; an S3 bucket needs the lifecycle rule)"
            if config.RETENTION_DAYS > 0
            else "off (EILAF_RETENTION_DAYS=0)"
        ),
        "on" if config.USER_SALT else "off (EILAF_USER_SALT unset)",
        ", ".join(sorted(config.CHANNELS)),
    )


def _check_bedrock(generator) -> None:
    """One real 1-token call at boot, so a missing grant shows in seconds, not on the
    first user's message. Refuses to start under EILAF_ENV=prod on a definite
    configuration/permission failure; a throttle or network blip only warns."""
    try:
        logger.info("bedrock ok: %s", generator.check())
    except RuntimeError as exc:
        text = str(exc)
        transient = "throttled" in text or "unclassified" in text
        if config.IS_PROD and not transient:
            raise RuntimeError(
                f"{text} (refusing to start: every answer would fail)"
            ) from exc
        logger.error("%s - answers WILL fail until this is fixed", text)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # First, and before anything slow: a missing setting is named in a second
    # rather than after a minute of model loading, and every gap at once.
    config.check_wiring()
    if config.IS_DEV:
        # Say it plainly at boot: this mode keeps every conversation, and the
        # only thing telling users is a notice in the welcome message.
        logger.warning(
            "EILAF_ENV=dev — every conversation and this log are being saved to %s",
            config.REPORT_BUCKET or config.REPORT_DIR,
        )
        if not config.REPORT_BUCKET:
            logger.warning(
                "no EILAF_REPORT_BUCKET set: saving to %s. Under compose that "
                "path is bind-mounted from the host, so it survives a recreate "
                "— but it is one box's disk, not S3, and nothing backs it up",
                config.REPORT_DIR,
            )
    # Before the slow model load, so a dead credential is reported in seconds
    # rather than after a minute of warming a pipeline that cannot reply.
    if "meta" in config.CHANNELS:
        await run_in_threadpool(_check_access_token)
    # Load the e5 model + embedding cache once at boot (in a thread so the event
    # loop isn't blocked), not lazily on the first user's message.
    pipeline = await run_in_threadpool(get_pipeline)
    build.register(pipeline)
    if config.GENERATOR == "bedrock":
        await run_in_threadpool(_check_bedrock, pipeline.generator)
    _log_wiring()
    retention_stop = retention.start_background()
    freshness_stop = freshness_check.start_background()
    yield
    if retention_stop is not None:
        retention_stop.set()
    if freshness_stop is not None:
        freshness_stop.set()
    # Uploads the tail of the log that no later record would have pushed out.
    if _log_handler is not None:
        await run_in_threadpool(_log_handler.flush)


app = FastAPI(title="Eilaf chatbot", lifespan=lifespan)
# Each router answers 404 unless its channel is listed in EILAF_CHANNELS.
app.include_router(admin.router)
app.include_router(web.router)
app.include_router(twilio_channel.router)


@app.get("/healthz", include_in_schema=False)
async def healthz() -> dict[str, str]:
    """Liveness for the tunnel / compose healthchecks. Says nothing about config."""
    return {"status": "ok"}


_SEEN: OrderedDict[str, None] = OrderedDict()
_SEEN_MAX = 2000


@app.get("/webhook", dependencies=[Depends(require_channel("meta"))])
async def verify(request: Request) -> Response:
    """Meta webhook verification: echo the challenge when the token matches."""
    params = request.query_params
    expected = config.require("WHATSAPP_VERIFY_TOKEN", config.VERIFY_TOKEN)
    if (
        params.get("hub.mode") == "subscribe"
        and params.get("hub.verify_token") == expected
    ):
        return Response(
            content=params.get("hub.challenge", ""), media_type="text/plain"
        )
    raise HTTPException(status_code=403, detail="verification failed")


@app.post("/webhook", dependencies=[Depends(require_channel("meta"))])
async def receive(request: Request, background: BackgroundTasks) -> Response:
    raw = await request.body()
    _verify_signature(request, raw)
    try:
        data = json.loads(raw or b"{}")
    except (
        ValueError
    ):  # includes bad UTF-8; a signed body that is not JSON is not retryable
        logger.warning("webhook body is not JSON (%d bytes); ignored", len(raw))
        return Response(status_code=200)
    for message in _iter_messages(data):
        wa_id = message.get("from")
        if not wa_id or not isinstance(wa_id, str):
            continue
        message_id = message.get("id")
        if message_id:
            # Meta re-sends a webhook it thinks failed; answer each message once.
            if message_id in _SEEN:
                logger.info("duplicate delivery of %s ignored", message_id)
                continue
            _SEEN[message_id] = None
            while len(_SEEN) > _SEEN_MAX:
                _SEEN.popitem(last=False)
        wait = rate_limiter().check(f"meta:{wa_id}")
        if wait:
            # Dropped, not answered: a reply is itself a billable message.
            logger.warning(
                "rate limit: dropping a message from %s (retry in %.0fs)",
                who(wa_id),
                wait,
            )
            continue
        text, button_id = _extract(message)
        background.add_task(_process, wa_id, text, button_id, message_id)
    return Response(status_code=200)


def _verify_signature(request: Request, raw: bytes) -> None:
    """Validate the App-Secret HMAC on the raw body (skipped if unconfigured).

    Leaving ``WHATSAPP_APP_SECRET`` unset disables the check — convenient for
    local/offline testing. Production cannot reach this state: ``EILAF_ENV=prod``
    makes the secret mandatory at boot (``config.wiring_problems``), so the
    container refuses to start rather than serve an open webhook.
    """
    secret = config.APP_SECRET
    if not secret:
        return
    sig = request.headers.get("X-Hub-Signature-256", "")
    expected = "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="bad signature")


# Inbound ``messages[].type`` values that are not the user saying anything to
# us. They arrive in the same array as a typed question, but carry no text and
# no tapped button — so handing one to the state machine is indistinguishable
# from a silent first contact, and the bot greets someone who never said hello.
#
# ``request_welcome`` is the one that bites. WhatsApp emits it when the user
# merely *opens* the chat thread while no conversation is live, which — once a
# session has expired — is every few hours, unprompted. (It is Meta's
# conversational-components welcome trigger, and can also be switched off in
# WhatsApp Manager; the bot should not depend on a dashboard toggle for this.)
# ``system`` is a number-change notice and ``reaction`` is a tap on an old
# message: neither is a question, and neither is worth a welcome either.
_UNPROMPTED_TYPES = frozenset({"request_welcome", "system", "reaction"})


def _iter_messages(data: dict) -> Iterator[dict]:
    """Yield each message the user actually sent.

    Status/delivery callbacks never reach here — they are not in ``messages``
    at all — and the unprompted event types above are dropped, so the welcome
    is a reply to the user and never an opening move of our own.
    """

    # Shape-checked at every level: the body is signed by Meta, but a new event type
    # or a field turned null must cost one ignored event, not a 500 that Meta retries.
    def items(value, key):
        found = value.get(key) if isinstance(value, dict) else None
        return (
            [x for x in found if isinstance(x, dict)] if isinstance(found, list) else []
        )

    def obj(value, key):
        found = value.get(key) if isinstance(value, dict) else None
        return found if isinstance(found, dict) else {}

    for entry in items(data, "entry"):
        for change in items(entry, "changes"):
            for message in items(obj(change, "value"), "messages"):
                mtype = message.get("type", "")
                if mtype in _UNPROMPTED_TYPES:
                    # Logged rather than dropped in silence: this line is the
                    # only record that the event arrived at all, and it names
                    # the type to look for if something keeps emitting one.
                    logger.info("ignoring %r: the user sent nothing", mtype)
                    continue
                yield message


def _extract(message: dict) -> tuple[str | None, str | None]:
    """Pull ``(text, button_id)`` from a message; both None for unsupported types."""
    mtype = message.get("type")

    def field(value, key):
        found = value.get(key) if isinstance(value, dict) else None
        return found

    if mtype == "text":
        body = field(field(message, "text"), "body")
        return (body if isinstance(body, str) else None), None
    if mtype == "interactive":
        interactive = field(message, "interactive")
        if field(interactive, "type") == "button_reply":
            button = field(field(interactive, "button_reply"), "id")
            return None, (button if isinstance(button, str) else None)
    # A voice note, a photo, a location: the user did send something, so it is
    # answered (with the welcome, or a re-prompt for the step they are on) —
    # we just have nothing to read. Logged because a type showing up here
    # regularly is a hint that it belongs in _UNPROMPTED_TYPES instead.
    logger.info("message type %r carries no text or button", mtype)
    return None, None


def _process(
    wa_id: str, text: str | None, button_id: str | None, message_id: str | None = None
) -> None:
    """Advance the conversation and send the reply/-ies (runs off the request)."""
    if message_id:
        _show_typing(message_id)
    try:
        if text is None and button_id is None and is_live(wa_id):
            # A voice note, image or location mid-conversation: say what we read. As a
            # first contact it still gets the welcome, which invites a question anyway.
            _send(wa_id, text_only_notice(wa_id))
            return
        with notify_if_slow(
            lambda notice: client.send_text(wa_id, notice),
            slow_notice(wa_id),
            config.SLOW_NOTICE_SECONDS,
        ):
            replies = handle_message(wa_id, text, button_id)
        for reply in replies:
            _send(wa_id, reply)
    except Exception:  # noqa: BLE001 — background task: log, don't crash the worker
        logger.exception("failed handling message from %s", who(wa_id))
        try:
            _send(wa_id, error_notice(wa_id))  # never leave the user in silence
        except Exception:  # noqa: BLE001
            logger.warning("could not send the error notice", exc_info=True)


def _show_typing(message_id: str) -> None:
    """Show "typing…" while the answer is worked out; never blocks the reply.

    Answering a question means retrieval plus an LLM call, which can take long
    enough that a silent chat looks like a dead bot. The indicator is cosmetic,
    so a failure to show it is logged and the reply goes ahead regardless.
    """
    try:
        client.show_typing(message_id)
    except Exception:  # noqa: BLE001 — cosmetic; the answer matters more
        logger.warning("could not show the typing indicator", exc_info=True)


def _send(wa_id: str, reply: Reply) -> None:
    client.send_reply(wa_id, reply.body, reply.buttons or ())


def main() -> None:
    import uvicorn

    uvicorn.run("app.whatsapp.server:app", host="0.0.0.0", port=8000, workers=1)


if __name__ == "__main__":
    main()
