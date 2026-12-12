"""Front-ends other than Meta's WhatsApp Cloud API.

Every channel drives the same conversation state machine,
:func:`app.whatsapp.conversation.handle_message`, so a question gets the same
answer wherever it is asked. A channel only decides how a message arrives and
how the replies go back out:

* :mod:`app.channels.web`            a chat page in the browser (``/chat``)
* :mod:`app.channels.twilio_channel` WhatsApp through Twilio (``/twilio/webhook``)

Which ones are live is ``EILAF_CHANNELS`` (see ``app/whatsapp/config.py``).
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import threading

from fastapi import HTTPException

from app.channels.ratelimit import RateLimiter
from app.whatsapp import config


def require_channel(name: str):
    """A FastAPI dependency: 404 unless ``name`` is in ``EILAF_CHANNELS``.

    Checked per request rather than at import, so a channel that is switched off
    does not exist as far as the outside world can tell (404, not 403), and a
    test can flip it without reloading the app.
    """

    def _check() -> None:
        if name not in config.CHANNELS:
            raise HTTPException(status_code=404, detail="not found")

    return _check


_limiter: RateLimiter | None = None


def rate_limiter() -> RateLimiter:
    """The one limiter every channel shares, sized by ``EILAF_RATE_LIMIT_PER_MINUTE``.

    Rebuilt only when the configured limit changes, so a user's recent messages
    are remembered across calls.
    """
    global _limiter
    if _limiter is None or _limiter.limit != config.RATE_LIMIT_PER_MINUTE:
        _limiter = RateLimiter(config.RATE_LIMIT_PER_MINUTE)
    return _limiter


@contextlib.contextmanager
def notify_if_slow(send, notice: str, delay: float):
    """Call ``send(notice)`` if the block is still running after ``delay`` seconds.

    A reply that needs retrieval plus a model call can take ten seconds or more,
    and on a channel with no typing indicator that looks like a dead bot. The
    notice is cancelled the moment the block finishes, and never sent after it:
    the lock closes the gap between "finished" and "timer fired".
    """
    if delay <= 0:
        yield
        return
    lock = threading.Lock()
    done = False

    def fire() -> None:
        with lock:
            if done:
                return
            try:
                send(notice)
            except Exception:  # noqa: BLE001 — a courtesy; never break the reply
                logging.getLogger("channels").warning(
                    "slow notice failed", exc_info=True
                )

    timer = threading.Timer(delay, fire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        with lock:
            done = True
        timer.cancel()


def who(identity: str) -> str:
    """A short, non-reversible tag for log lines, in place of a phone number.

    Logs are shipped to storage and read by people; a number there contradicts what
    users are told ("your phone number is not saved"). Eight hex digits of a hash
    are enough to tell conversations apart while many numbers share each tag, so
    the tag does not identify anyone.
    """
    return hashlib.sha256(identity.encode()).hexdigest()[:8]


_PHONE = re.compile(r"(?<![\w.])(?!\d{4}-\d{2}-\d{2})\+?\d[\d\s-]{7,16}\d(?![\w.])")


def redact_numbers(text: str) -> str:
    """Mask anything shaped like a phone number (a run of 9-18 digits)."""
    return _PHONE.sub("[number]", text)


class RedactNumbers(logging.Filter):
    """Keep phone numbers out of log lines, including exception messages.

    A failed send quotes the provider's own error, which can name the recipient
    (Twilio: "The 'To' number whatsapp:+972… is not valid"), and a traceback is
    formatted after the record is made. So the message is rendered here and the
    traceback text is pre-built and masked, rather than trusting every call site.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_numbers(record.getMessage())
        record.args = ()
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact_numbers(record.exc_text)
        return True


def install_log_redaction() -> None:
    """Attach the filter to every handler the root logger has."""
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, RedactNumbers) for f in handler.filters):
            handler.addFilter(RedactNumbers())
