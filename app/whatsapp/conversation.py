"""Per-user conversation state machine for the WhatsApp front-end.

WhatsApp carries no session of its own, so we keep per-user state (keyed by the
sender's WhatsApp id, ``wa_id``) and run each user through a multi-turn dialog:

    question → answer (language auto-detected; event details optional, on request)

A question is answered on the turn it arrives. The old forced follow-ups —
violent-event description, gender, age — are gone from the default path: the
corpus carries almost no age/gender/locality tags, so ``SoftMetadataFilter`` did
nothing with two of the three answers, and they only delayed the answer. They
remain behind ``WHATSAPP_COLLECT_FACTS=1`` for the day an enrichment pass
populates those tags. The event description *does* move retrieval (it replaces
``DEFAULT_CONTEXT_ANCHOR`` in the anchor blend), so it survives as an opt-in:
every answer offers an **Add details** button which re-runs the same question
against whatever the user then describes. The answer's sources are not appended
to it; a **Show sources** button beside Add details sends them on request.

Language is **not** a step. Asking "which language?" costs a whole turn before
the user can say anything useful, and their opening message already answers it —
its script identifies he/ar/en (see :mod:`app.language`). So the first message is
used twice: as the language sample, and as the start of the question, which it is
prepended to so nothing the user typed is thrown away. When detection has no
signal we fall back to :data:`DEFAULT_LANGUAGE`; a wrong guess (Arabic typed in
Latin letters is the realistic case) is corrected with the reply buttons on the
opening message, or by typing "language" at any point.

Each optional step offers a **Skip** button; the collected answers become the
``facts`` dict the pipeline's metadata filter reads, then
we call the shared pipeline and reply in the user's language.

A conversation ends in one of three ways: the user types a restart keyword
(one phrase per language — ``restart`` / ``התחל מחדש`` / ``من البداية`` — named
in the welcome message, matched exactly, acted on at once, no confirmation), it goes idle for ``config.SESSION_TTL_SECONDS``
(default 3h), or the process restarts. The TTL is also the only bound on
``_SESSIONS``: nothing else ever removes an entry, so without it the dict grows
once per wa_id for the life of the process.

Typing a report phrase (``report`` / ``דיווח`` / ``تبليغ``, also named in the
welcome) offers to keep the conversation: the user is told that approving means
we store a copy long-term, and only an explicit button tap — never typed text —
sends it. A reason and contact details are then each offered with a Skip button.
What is stored is the conversation as it stood when the phrase arrived, and it
carries no ``wa_id``: that is the user's phone number, and the consent message
says it is not saved. See :mod:`app.whatsapp.reporting`.

Under ``EILAF_ENV=dev`` that consent step is skipped, because the conversation
is kept from the first turn regardless: the welcome leads with a notice saying
so, in the user's language, and every turn re-saves the conversation to the
store. This is a test-deployment mode — outside it nothing is kept without the
Approve tap.

A session is forgotten on expiry or restart, but the user need not be: when
``EILAF_USER_SALT`` is set, a pseudonymous record (see :mod:`app.whatsapp.users`)
remembers that they have written before and in which language. A returning user
gets a short "welcome back" in that language instead of the full welcome; the
language their message is written in still wins when it has a signal.

State is in-memory (``_SESSIONS``); it is per-process and resets on restart,
which is fine for the single-process interim deployment. Swapping it for SQLite
later is a localized change. ``handle_message`` is synchronous and may call the
(blocking) pipeline — the server runs it in a threadpool.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import Enum, auto
from pathlib import Path

from app.i18n import TEXTS, Language
from app.language import detect_language
from app.whatsapp import answer as answer_text
from app.whatsapp import config, distress, handoff, pii, retention, stats, support, votes
from app.whatsapp import contacts as contact_text
from app.whatsapp.pipeline_singleton import get_contact_store, get_pipeline
from app.whatsapp.reporting import build_report, get_report_store
from app.whatsapp.sessions import get_session_store
from app.whatsapp.users import get_user_store, user_key
from chatbot.rag.documents import format_citation, freshness
from chatbot.rag.pipeline.pipeline import DEFAULT_CONTEXT_ANCHOR

logger = logging.getLogger("whatsapp.conversation")

# Button ids (echoed back by WhatsApp as interactive ``button_reply.id``).
_SKIP = "skip"
_REFINE = "refine"
_HELP = "help"  # the page's Help button: where to reach a person
_HANDOFF = "handoff"  # under it: ask a staff member to get back (EILAF_HANDOFF=1)
_HANDOFF_APPROVE = "handoff:approve"
_HANDOFF_CANCEL = "handoff:cancel"
_SOURCES_PREFIX = "sources:"
_DETAILS_PREFIX = "details:"
_NEXT_PREFIX = "next:"
_MORE_PREFIX = "more:"
_VOTE_PREFIX = "fb:"
_CLARIFY_PREFIX = "clarify:"
# What each clarify button adds to the question and to retrieval: Hebrew, because the
# corpus is. Each names the event, never the person's part in it: the model reads this,
# and "נפגע ..." would tell it that a witness who tapped the button was hurt.
_CLARIFY_ANCHORS = {
    "violence": "אירוע אלימות או תקיפה",
    "accident": "תאונה או פציעה",
    "hostile": "פיגוע או פעולת איבה",
}
# Told to the model (not to the search) with a clarify button's answer: a button says
# what happened, not whether it happened to the person who tapped it.
_ROLE_UNKNOWN = "(לא נמסר אם השואל/ת נפגע/ה, היה/תה עד/ה או שואל/ת עבור אדם אחר)"
_LANG_PREFIX = "lang:"
_GENDER_PREFIX = "gender:"
_REPORT_APPROVE = "report:approve"
_REPORT_CANCEL = "report:cancel"

# Used when the opening message carries no script signal (digits, emoji, or a
# non-text message such as a voice note).
DEFAULT_LANGUAGE = Language.HEBREW

# Shown when the user asks for the menu explicitly, so it stays trilingual —
# whatever language we guessed may be the one they cannot read.
LANGUAGE_PROMPT = "בחרו שפה · اختاروا اللغة · Choose a language"

# Typing one of these re-opens the language menu, at any step. Matched exactly
# (after strip/lower) so a real question mentioning "language" is never eaten.
_LANGUAGE_KEYWORDS = frozenset(
    {
        "שפה",
        "שינוי שפה",
        "החלפת שפה",
        "לשנות שפה",
        "لغة",
        "اللغة",
        "تغيير اللغة",
        "language",
        "change language",
        "lang",
        "/lang",
    }
)


# Exactly one phrase per language, and the welcome message names it. Matched
# exactly (after strip/lower), so a real question containing "restart" is still
# a question. A restart is destructive with no undo, so the list is deliberately
# short and explicit rather than a set of synonyms someone could hit by accident.
_RESTART_KEYWORDS = frozenset(
    {
        "restart",
        "התחל מחדש",
        "من البداية",
    }
)


# Same shape as the restart phrases, and named the same way in the welcome
# message: one exact phrase per language, matched after strip/lower, so a
# question *about* reporting is still a question. Unlike a restart this is not
# destructive — it opens a consent message and nothing is stored until the user
# taps Approve — so a stray match costs one tappable message, not a lost
# conversation.
_REPORT_KEYWORDS = frozenset(
    {
        "report",
        "דיווח",
        "تبليغ",
    }
)


class Step(Enum):
    WELCOME = auto()  # first contact: detect the language
    QUERY = auto()  # the steady state — a message is a question, answered at once
    CLARIFY = (
        auto()
    )  # one question back when the question named nothing ("what happened?")
    REFINE = auto()  # opt-in: the user tapped "Add details" after an answer
    # The report exchange: consent, then two optional questions.
    REPORT_CONSENT = auto()
    REPORT_REASON = auto()
    REPORT_CONTACT = auto()
    # Asking a person to get back: consent, what they need (optional), how to reach them.
    HANDOFF_CONSENT = auto()
    HANDOFF_NEED = auto()
    HANDOFF_CONTACT = auto()
    # Reached only under ``config.COLLECT_FACTS``.
    EVENT = auto()
    GENDER = auto()
    AGE = auto()


@dataclass(frozen=True)
class Turn:
    """One message in either direction, as it would appear in a report."""

    role: str  # "user" or "bot"
    text: str
    button_id: str | None = None
    # Wall-clock UTC, as it will be read. ``Session.last_seen`` is monotonic and
    # measures elapsed time; it is not a date and cannot be rendered as one.
    # Nothing does arithmetic on this, so it is stored in its final form.
    at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )


@dataclass
class ReportDraft:
    """A report being assembled, from the trigger until it is saved or dropped.

    ``turns`` is a snapshot taken when the report phrase arrived, so the consent
    exchange that follows — and anything the user says afterwards — is not in
    what gets stored. That keeps the file equal to the conversation the user was
    looking at when they decided to report it, which is what they approved.
    """

    turns: list[Turn]
    reason: str | None = None
    contact: str | None = None


@dataclass
class HandoffDraft:
    """A help request being assembled. ``turns`` is snapshotted when it starts, like a
    report's, so the request exchange itself (and the contact typed in it) is not part
    of the conversation it carries."""

    turns: list[Turn]
    channel: str
    need: str | None = None


@dataclass
class Session:
    # Monotonic, not wall-clock: only elapsed time matters here, and monotonic
    # cannot jump backwards on an NTP correction and strand a live session.
    last_seen: float = field(default_factory=time.monotonic)
    step: Step = Step.WELCOME
    language: Language = DEFAULT_LANGUAGE
    # Identity for the dev-mode autosave, fixed for the life of the session so
    # every save of this conversation lands on the same path and overwrites the
    # last. Unused (and unwritten) outside dev mode.
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    # The opening message, held until the question arrives and prepended to it.
    pending_query: str = ""
    query: str = ""
    # The latest question as typed, without the opening greeting ``query`` absorbs.
    asked: str = ""
    context: str = DEFAULT_CONTEXT_ANCHOR
    facts: dict = field(default_factory=dict)
    # Every turn so far, kept only in memory and only for the life of the
    # session: without it there is nothing for a report to contain. It leaves
    # the process only if the user asks for that explicitly and approves.
    transcript: list[Turn] = field(default_factory=list)
    report: ReportDraft | None = None
    handoff: HandoffDraft | None = None
    # Each answer's formatted sources, keyed by the number its "Show sources"
    # button carries. Keyed per answer because a button stays tappable in the
    # chat history: a tap on an older answer must show *its* sources, not the
    # latest one's. Bounded by ``_MAX_SOURCES``, oldest dropped first.
    sources: dict[int, str] = field(default_factory=dict)
    answers: int = 0
    # Each answer's detail messages (the sections behind "Full details"), keyed like
    # ``sources`` and bounded the same way.
    details: dict[int, list[str]] = field(default_factory=dict)
    # "What's my next step": the how-to section alone, per answer. And what a vote on
    # that answer records (kept in memory only; see ``votes``), plus the answers voted on.
    steps: dict[int, list[str]] = field(default_factory=dict)
    vote_meta: dict[int, dict] = field(default_factory=dict)
    voted: set[int] = field(default_factory=set)
    # Set when this session replaced one that expired, so the welcome says so.
    after_expiry: bool = False
    # True once the user chose a language (button or keyword): it then holds unless
    # they switch again, and is not overridden by guessing from a Latin-script message.
    language_explicit: bool = False
    # (question, cleaned answer) of recent exchanges, so a follow-up can be understood.
    history: list[tuple[str, str]] = field(default_factory=list)
    # Returning-user recognition (all inert when it is off). ``user_key`` is the
    # pseudonymous key, never the wa_id; ``returning`` says a record existed
    # when the session began; ``stored_language`` is what the record now holds,
    # None until this session has written it.
    user_key: str | None = None
    returning: bool = False
    stored_language: Language | None = None
    # How the latest answer was produced, for a tester looking behind it (see
    # ``take_trace``). Process memory only, never saved or reported.
    trace: dict | None = None


@dataclass
class Reply:
    """One outbound message: plain text, or text + interactive reply buttons."""

    body: str
    buttons: list[tuple[str, str]] | None = None  # (id, title); None → plain text


# In-memory per-user state. Process-global, resets on restart.
_SESSIONS: dict[str, Session] = {}

# Sweeping every message would be O(len(_SESSIONS)) per turn for no benefit —
# a user's own stale session is caught by the per-user check in handle_message
# regardless. This sweep exists only to stop the dict growing without bound, so
# running it occasionally is enough.
_SWEEP_INTERVAL_SECONDS = 60.0
_last_sweep: float = 0.0

# Oldest turns are dropped past this. A session lives up to SESSION_TTL_SECONDS
# (3h by default) and nothing else bounds the transcript, so a long or abusive
# conversation would otherwise grow a process-global list without limit. A
# report of a conversation this long is already far more than anyone will read.
_MAX_TURNS = 200

# Answers whose sources stay retrievable. A tap on an older one gets an
# "unavailable" note instead; nobody scrolls back further than this to ask.
_MAX_SOURCES = 20
_MAX_QUESTION_CHARS = 1500
# Retrieval is CPU-bound (it embeds the question), and the server runs on a small
# instance: unbounded, a burst of users makes every one of them slow. Excess
# questions wait their turn instead.
_RETRIEVAL_SLOTS = threading.BoundedSemaphore(config.MAX_CONCURRENT_ANSWERS)
# Exchanges kept for follow-ups (the generator sees the last two of them).
_HISTORY_KEEP = 4
# Label of the earlier-conversation block in the generator's input; the system
# prompt names it, so the two must agree (see chatbot.rag.generator._prompt).
_HISTORY_NOTE = "שיחה קודמת (להבנת השאלה בלבד):"


def _is_expired(session: Session, now: float) -> bool:
    return now - session.last_seen >= config.SESSION_TTL_SECONDS


def _sweep(now: float) -> None:
    """Drop every session idle past the TTL. Throttled; safe to call often."""
    global _last_sweep
    if now - _last_sweep < _SWEEP_INTERVAL_SECONDS:
        return
    _last_sweep = now
    for wa_id in [k for k, s in _SESSIONS.items() if _is_expired(s, now)]:
        del _SESSIONS[wa_id]
    store = get_session_store()
    if store is not None:
        try:
            store.purge()
        except Exception:  # noqa: BLE001
            logger.warning("session purge failed", exc_info=True)


def reset(wa_id: str) -> None:
    """Drop a user's state (e.g. for tests or an explicit restart)."""
    _SESSIONS.pop(wa_id, None)


# One lock per conversation, held for the whole turn. A turn is not atomic — it
# reads the session, runs retrieval and an LLM call that takes seconds, then writes
# the session back — so two messages for the same conversation arriving together (a
# double-tapped send, a webhook redelivered while the first is still being answered,
# the browser retrying) would interleave and corrupt its step and transcript. Other
# conversations are untouched. The table holds only conversations with a turn in
# flight (an entry is dropped when its last holder leaves), so it cannot grow.
_LOCKS: dict[str, list] = {}  # wa_id -> [lock, holders]
_LOCKS_GUARD = threading.Lock()


class _Serialized:
    def __init__(self, wa_id: str) -> None:
        self.wa_id = wa_id

    def __enter__(self) -> None:
        with _LOCKS_GUARD:
            entry = _LOCKS.setdefault(self.wa_id, [threading.Lock(), 0])
            entry[1] += 1
        entry[0].acquire()

    def __exit__(self, *exc) -> None:
        with _LOCKS_GUARD:
            entry = _LOCKS[self.wa_id]
            entry[0].release()
            entry[1] -= 1
            if entry[1] == 0:
                del _LOCKS[self.wa_id]


def take_trace(wa_id: str) -> dict | None:
    """How ``wa_id``'s latest answer was produced, once; ``None`` if it was not.

    The retrieved passages (what the answer was grounded in), the retrieval and
    generation times, and a generator failure if there was one. For the tester view
    of the browser chat; cleared on read so a turn that produced no answer (a button
    tap, a language switch) does not show the previous answer's trace again.
    """
    session = _SESSIONS.get(wa_id)
    if session is None:
        return None
    trace, session.trace = session.trace, None
    return trace


def _embedding_similarity(
    sentences: list[str], passages: list[str]
) -> list[list[float]]:
    """Cosine of each sentence with each passage, by the pipeline's own embedder."""
    import numpy as np

    embedder = get_pipeline().embedder
    q = np.asarray(embedder.encode_queries(sentences), dtype="float32")
    p = np.asarray(embedder.encode_documents(passages), dtype="float32")
    q /= np.linalg.norm(q, axis=1, keepdims=True).clip(1e-9)
    p /= np.linalg.norm(p, axis=1, keepdims=True).clip(1e-9)
    return (q @ p.T).tolist()


def support_report(trace: dict | None) -> dict | None:
    """Per-sentence support for ``trace``'s answer (staff only); removes the raw input.

    Hebrew answers are compared word for word with the Hebrew passages (instant). Any
    other language goes through the embedder, which runs here, in the staff request,
    never on a resident's turn.
    """
    if not trace:
        return None
    data = trace.pop("support_input", None)
    if not data or not data.get("passages"):
        return None
    try:
        return support.analyse(
            data["answer"],
            data["passages"],
            hebrew=data["hebrew"],
            similarity=None if data["hebrew"] else _embedding_similarity,
        )
    except Exception:  # noqa: BLE001 — a tester aid must not break the reply
        logger.exception("per-sentence support failed")
        return None


def slow_notice(wa_id: str) -> str:
    """The "checking…" message, in the language this conversation is using."""
    session = _SESSIONS.get(wa_id)
    return TEXTS[session.language if session else DEFAULT_LANGUAGE].SLOW_NOTICE.value


def text_only_notice(wa_id: str) -> Reply:
    """The answer to a voice note, image or location: the bot reads text only."""
    session = _SESSIONS.get(wa_id)
    language = session.language if session else DEFAULT_LANGUAGE
    return Reply(TEXTS[language].TEXT_ONLY.value)


def error_notice(wa_id: str) -> Reply:
    """What to say when handling a message blew up, so the user is not left in silence."""
    session = _SESSIONS.get(wa_id)
    language = session.language if session else DEFAULT_LANGUAGE
    body = TEXTS[language].GENERATOR_ERROR.value
    if _support(language):
        body += f"\n\n{_support(language)}"
    return Reply(body)


def is_live(wa_id: str) -> bool:
    """Whether ``wa_id`` has a conversation that has not expired.

    A channel that already greeted the user (the browser page does, on load) uses
    this to tell "mid-conversation" from "the server has forgotten them".
    """
    session = _SESSIONS.get(wa_id)
    return session is not None and not _is_expired(session, time.monotonic())


def ask_first(wa_id: str, text: str) -> list[Reply]:
    """Open a conversation whose first message is already a question.

    A WhatsApp user's first message opens the chat with the welcome and the question
    has to be sent again. For a channel that greeted the user itself, and whose
    server-side session has since expired (a redeploy, or hours idle), that would
    mean answering a real question with a greeting. This runs the opening turn for
    its side effects — the language is read from ``text`` — and then answers the
    question, so the user gets the answer.

    Under ``EILAF_ENV=dev`` the welcome carries the notice that conversations are
    saved, and it must be *shown* before anything is recorded, so the normal flow is
    used there and the user sees it.
    """
    if config.IS_DEV:
        return handle_message(wa_id, text)
    with _Serialized(wa_id):
        _dispatch(
            wa_id, None, None
        )  # creates the session (restoring a returning user's)
        session = _SESSIONS.get(wa_id)
        if session is not None:
            session.language = detect_language(text) or session.language
        return _handle_message(wa_id, text)


def handle_message(
    wa_id: str, text: str | None = None, button_id: str | None = None
) -> list[Reply]:
    """Advance ``wa_id``'s conversation by one message; return the reply/-ies.

    Turns for the same conversation run one at a time (see ``_Serialized``).
    """
    with _Serialized(wa_id):
        return _handle_message(wa_id, text, button_id)


def _handle_message(
    wa_id: str, text: str | None = None, button_id: str | None = None
) -> list[Reply]:
    """The turn itself, under the conversation's lock.

    Exactly one of ``text`` (a typed message) or ``button_id`` (a tapped
    interactive reply) is normally set. Unrecognised input at a step simply
    re-prompts that step.

    This is a thin recording wrapper around :func:`_dispatch`. Keeping the
    transcript here — in one place, rather than in each step handler — is what
    stops it drifting as steps are added, and it captures typed text, button
    taps and every reply alike.

    Two rules keep the report exchange out of the transcript, and both matter:

    * Turns are recorded *after* the dispatch, so a handler running inside it
      sees the conversation as it stood before this message. That is what
      ``_start_report`` snapshots, and it is why the trigger phrase is not in
      the stored file.
    * The exchange itself is not recorded at all. The transcript is meant to be
      the *conversation*; the consent turns are machinery. Were they recorded,
      a second report in the same session would carry the first one's reason
      and contact details as if the user had said them to us.
    """
    existing = _SESSIONS.get(wa_id)
    before = existing.step if existing is not None else None

    replies = _dispatch(wa_id, text, button_id)

    # A restart replaces the session and an expiry can delete one, so re-read it
    # rather than holding a reference across the dispatch. The identity check
    # keeps a *replaced* session from inheriting the old one's step: coming back
    # after the TTL expired mid-report is a new conversation, and its first turn
    # is ordinary.
    session = _SESSIONS.get(wa_id)
    if session is None:
        return replies
    _remember(session)
    _persist(session)
    was_reporting = session is existing and _is_private_step(before)
    if not (was_reporting or _is_private_step(session.step)):
        _record(session, Turn("user", pii.scrub((text or "").strip()), button_id))
        for reply in replies:
            _record(session, Turn("bot", reply.body))
        _autosave(session)
    return replies


def _autosave(session: Session) -> None:
    """In dev mode only, keep the store's copy of this conversation current.

    Re-saved after every turn rather than flushed when the conversation ends:
    ``report_id`` and ``created_at`` are fixed for the session, so each save
    overwrites the same object. That costs one PutObject per turn — nothing
    beside the retrieval and generation the same turn just did — and in exchange
    a conversation is captured even when the process is killed mid-session,
    which an end-of-conversation flush cannot promise.

    A failure here is never the user's problem: dev capture is for us, so it is
    logged and swallowed rather than surfaced or retried.
    """
    if not config.IS_DEV or not session.transcript:
        return
    try:
        get_report_store().save(
            build_report(
                kind="chats",
                language=session.language.value,
                turns=[asdict(turn) for turn in session.transcript],
                report_id=session.session_id,
                created_at=session.started_at,
            )
        )
    except Exception:  # noqa: BLE001 — dev capture must never break a conversation
        logger.warning(
            "dev autosave failed for session %s", session.session_id, exc_info=True
        )


def _new_session(wa_id: str) -> Session:
    """A fresh session, seeded from the user's record if they have one."""
    session = Session()
    store = get_user_store()
    if store is None:
        return session
    session.user_key = user_key(wa_id, config.USER_SALT)
    try:
        record = store.get(session.user_key)
    except Exception:  # noqa: BLE001 — recognition is a nicety, never a blocker
        logger.warning("user lookup failed", exc_info=True)
        return session
    if record is not None:
        session.returning = True
        try:
            session.language = Language(record.language)
        except ValueError:  # a language since removed; keep the default
            pass
    return session


def _remember(session: Session) -> None:
    """Write the user's record once per session, and again on a language change.

    Not before the language is settled: on the welcome step it is still only a
    guess from the record, and nothing the user said has confirmed it.
    """
    if session.user_key is None or session.step is Step.WELCOME:
        return
    if session.stored_language is session.language:
        return
    try:
        get_user_store().touch(
            session.user_key,
            session.language.value,
            datetime.now(UTC).date().isoformat(),
        )
    except Exception:  # noqa: BLE001 — as above
        logger.warning("user record write failed", exc_info=True)
        return
    session.stored_language = session.language


_PERSISTED_STEPS = (Step.QUERY, Step.REFINE)


def _persist(session: Session) -> None:
    """Write the session's working state, when persistence is on and there is some."""
    store = get_session_store()
    if store is None or session.user_key is None:
        return
    try:
        # Nothing worth a restart's memory until a question has been asked (a fresh
        # or just-restarted session would only store its language).
        if session.step not in _PERSISTED_STEPS or not (
            session.query or session.history
        ):
            return
        store.save(
            session.user_key,
            {
                "language": session.language.value,
                "explicit": session.language_explicit,
                "step": session.step.name,
                "query": session.query,
                "asked": session.asked,
                "history": session.history,
                "sources": {str(k): v for k, v in session.sources.items()},
                "details": {str(k): v for k, v in session.details.items()},
                "answers": session.answers,
            },
        )
    except Exception:  # noqa: BLE001 — persistence is a nicety, never a blocker
        logger.warning("session save failed", exc_info=True)


def _restore(session: Session) -> bool:
    """Bring back a persisted session after a restart. True if one was restored."""
    store = get_session_store()
    if store is None or session.user_key is None:
        return False
    try:
        found = store.load(session.user_key)
        if found is None:
            return False
        data, idle = found
        session.language = Language(data["language"])
        session.language_explicit = bool(data.get("explicit"))
        session.step = Step[data["step"]]
        session.query = data.get("query", "")
        session.asked = data.get("asked", "")
        session.history = [tuple(h) for h in data.get("history", [])]
        session.sources = {int(k): v for k, v in data.get("sources", {}).items()}
        session.details = {int(k): v for k, v in data.get("details", {}).items()}
        session.answers = int(data.get("answers", 0))
        session.last_seen = time.monotonic() - idle
        return True
    except Exception:  # noqa: BLE001 — a bad record is a fresh start, not an error
        logger.warning("session restore failed", exc_info=True)
        return False


def _forget(session: Session | None) -> None:
    store = get_session_store()
    if store is not None and session is not None and session.user_key:
        try:
            store.delete(session.user_key)
        except Exception:  # noqa: BLE001
            logger.warning("session delete failed", exc_info=True)


def _is_report_step(step: Step | None) -> bool:
    return step in (Step.REPORT_CONSENT, Step.REPORT_REASON, Step.REPORT_CONTACT)


def _is_handoff_step(step: Step | None) -> bool:
    return step in (Step.HANDOFF_CONSENT, Step.HANDOFF_NEED, Step.HANDOFF_CONTACT)


def _is_private_step(step: Step | None) -> bool:
    """A consent exchange: kept out of the transcript (see ``_handle_message``)."""
    return _is_report_step(step) or _is_handoff_step(step)


def _record(session: Session, turn: Turn) -> None:
    session.transcript.append(turn)
    if len(session.transcript) > _MAX_TURNS:
        del session.transcript[: len(session.transcript) - _MAX_TURNS]


def _dispatch(
    wa_id: str, text: str | None = None, button_id: str | None = None
) -> list[Reply]:
    now = time.monotonic()
    _sweep(now)

    # A conversation that has been idle past the TTL is not resumed: the next
    # message starts a new one. Someone coming back hours later is asking a
    # fresh question, and silently answering it against stale context (a prior
    # query, a described event) is worse than starting over.
    session = _SESSIONS.get(wa_id)
    if session is not None and _is_expired(session, now):
        del _SESSIONS[wa_id]
        session = None
        expired = True
    else:
        expired = False
    if session is None:
        session = _SESSIONS[wa_id] = _new_session(wa_id)
        if not _restore(session):
            session.after_expiry = expired
    session.last_seen = now

    # Restart is handled ahead of the step dispatch, like language below, so it
    # works from any step. An exact keyword match restarts immediately: there is
    # no confirmation and no attempt to infer the intent from free text, because
    # a wrong guess either wipes a conversation nobody asked to end or adds a
    # round-trip to every user who typed the word deliberately.
    if text and text.strip().lower() in _RESTART_KEYWORDS:
        return _restart(wa_id, session)

    # Reporting is handled here for the same reason, and deliberately keeps the
    # restart check ahead of it: someone who wants out mid-report gets out.
    if text and text.strip().lower() in _REPORT_KEYWORDS:
        return _start_report(session, text)

    # Language changes are handled ahead of the step dispatch: a WhatsApp button
    # stays tappable in the chat history, so ``lang:`` can arrive many turns
    # after the message that offered it, and the keyword deliberately works
    # anywhere. Neither loses the user's place in the flow.
    if button_id and button_id.startswith(_LANG_PREFIX):
        return _switch_language(session, button_id[len(_LANG_PREFIX) :])
    if text and text.strip().lower() in _LANGUAGE_KEYWORDS:
        return [Reply(LANGUAGE_PROMPT, buttons=_language_buttons())]

    # "Add details" travels the same way, and needs a question to refine: a tap
    # on an answer this process no longer remembers (a restart wiped the
    # session) falls through to asking for one rather than answering nothing.
    if button_id == _REFINE and session.query:
        session.step = Step.REFINE
        return _reprompt(session)

    # Help works from any step and leaves it alone: the contact line, or, if none is set
    # up, a plain statement of that (never an invented number).
    if button_id == _HELP:
        return [_help_reply(session)]
    # Asking for a person to get back starts from that reply, and from any step. With the
    # handoff switched off (or a stale button after it was), it is just the help reply.
    if button_id == _HANDOFF:
        return (
            _start_handoff(wa_id, session) if config.HANDOFF else [_help_reply(session)]
        )

    # "Show sources" likewise works from any step and leaves the step alone.
    if button_id and button_id.startswith(_SOURCES_PREFIX):
        return _show_sources(session, button_id[len(_SOURCES_PREFIX) :])
    if button_id and button_id.startswith(_DETAILS_PREFIX):
        return _show_details(session, button_id[len(_DETAILS_PREFIX) :])
    if button_id and button_id.startswith(_NEXT_PREFIX):
        return _show_next_steps(session, button_id[len(_NEXT_PREFIX) :])
    if button_id and button_id.startswith(_MORE_PREFIX):
        return _show_more(session, button_id[len(_MORE_PREFIX) :])
    if button_id and button_id.startswith(_VOTE_PREFIX):
        return _vote(session, button_id[len(_VOTE_PREFIX) :])

    if session.step is Step.WELCOME:
        return _handle_welcome(session, text)
    if session.step is Step.QUERY:
        return _handle_query(session, text)
    if session.step is Step.REFINE:
        return _handle_refine(session, text)
    if session.step is Step.CLARIFY:
        return _handle_clarify(session, text, button_id)
    # A report step with no draft behind it has nothing to collect into, and
    # would fail deep inside a background task (i.e. as silence for the user).
    # Nothing reaches this today; it costs one comparison to keep it that way.
    if _is_report_step(session.step) and session.report is None:
        session.step = Step.QUERY
        return _reprompt(session)
    if _is_handoff_step(session.step) and session.handoff is None:
        session.step = Step.QUERY
        return _reprompt(session)
    if session.step is Step.HANDOFF_CONSENT:
        return _handle_handoff_consent(session, button_id)
    if session.step is Step.HANDOFF_NEED:
        return _handle_handoff_need(session, text, button_id)
    if session.step is Step.HANDOFF_CONTACT:
        return _handle_handoff_contact(session, text, button_id)
    if session.step is Step.REPORT_CONSENT:
        return _handle_report_consent(session, button_id)
    if session.step is Step.REPORT_REASON:
        return _handle_report_reason(session, text, button_id)
    if session.step is Step.REPORT_CONTACT:
        return _handle_report_contact(session, text, button_id)
    if session.step is Step.EVENT:
        return _handle_event(session, text, button_id)
    if session.step is Step.GENDER:
        return _handle_gender(session, button_id)
    if session.step is Step.AGE:
        return _handle_age(session, text, button_id)
    raise AssertionError(f"unhandled step {session.step}")  # pragma: no cover


def _dev_notice(language: Language) -> str:
    """The "this conversation is saved" notice, with how long it is kept."""
    t = TEXTS[language]
    notice = t.DEV_NOTICE.value
    if config.RETENTION_DAYS > 0:
        notice += " " + t.RETENTION_NOTICE.value.format(days=config.RETENTION_DAYS)
    return notice


def _support(language: Language) -> str:
    """The organisation's "where to get human help" line, or '' when not configured."""
    return config.SUPPORT_TEXT.get(language.value, "").strip()


def _help_reply(session: Session) -> Reply:
    """The Help button: the contact line (or a plain statement that there is none, never
    an invented number), and, with the handoff on, the offer to have someone get back."""
    t = TEXTS[session.language]
    line = _support(session.language)
    if not config.HANDOFF:
        return Reply(line or t.HELP_NONE.value)
    body = f"{t.HANDOFF_OFFER.value}\n\n{line or t.HANDOFF_EMERGENCY.value}"
    return Reply(body, buttons=[(_HANDOFF, t.HANDOFF_BUTTON.value)])


def _start_handoff(wa_id: str, session: Session) -> list[Reply]:
    """Snapshot the conversation and explain what approving would share."""
    session.report = None  # one consent exchange at a time
    session.handoff = HandoffDraft(
        turns=list(session.transcript), channel=handoff.channel_of(wa_id)
    )
    session.step = Step.HANDOFF_CONSENT
    return _reprompt(session)


def _handle_handoff_consent(session: Session, button_id: str | None) -> list[Reply]:
    """Only the button approves, as for a report: typed text is not consent."""
    if button_id == _HANDOFF_CANCEL:
        return _cancel_handoff(session)
    if button_id != _HANDOFF_APPROVE:
        return _reprompt(session)
    session.step = Step.HANDOFF_NEED
    return _reprompt(session)


def _handle_handoff_need(
    session: Session, text: str | None, button_id: str | None
) -> list[Reply]:
    if button_id == _HANDOFF_CANCEL:
        return _cancel_handoff(session)
    if button_id != _SKIP and text and text.strip():
        session.handoff.need = text.strip()
    session.step = Step.HANDOFF_CONTACT
    return _reprompt(session)


def _handle_handoff_contact(
    session: Session, text: str | None, button_id: str | None
) -> list[Reply]:
    """A request nobody can answer is a promise we cannot keep: no contact, no request.
    Anything without a phone number or an email is asked again, with the way out."""
    t = TEXTS[session.language]
    if button_id == _HANDOFF_CANCEL:
        return _cancel_handoff(session)
    if not handoff.looks_like_contact((text or "").strip()):
        return [
            Reply(
                t.HANDOFF_CONTACT_INVALID.value,
                buttons=[(_HANDOFF_CANCEL, t.REPORT_CANCEL.value)],
            )
        ]
    return _save_handoff(session, text.strip())


def _cancel_handoff(session: Session) -> list[Reply]:
    session.handoff = None
    session.step = Step.QUERY
    return [Reply(TEXTS[session.language].HANDOFF_CANCELLED.value)]


def _save_handoff(session: Session, contact: str) -> list[Reply]:
    """Write the approved request and say plainly whether it was written. Like a report,
    the draft is cleared first, so a failure leaves the person in the normal flow."""
    t = TEXTS[session.language]
    draft = session.handoff
    session.handoff = None
    session.step = Step.QUERY
    try:
        handoff.save_request(
            channel=draft.channel,
            language=session.language.value,
            contact=contact,
            # What they need is scrubbed like the conversation; the contact is theirs on purpose.
            need=pii.scrub(draft.need) if draft.need else None,
            question=pii.scrub(session.asked) if session.asked else None,
            turns=[asdict(turn) for turn in draft.turns],
        )
    except Exception:  # noqa: BLE001 — any storage failure is the person's to hear
        logger.exception("failed saving a help request")
        return [Reply(t.HANDOFF_FAILED.value)]
    return [Reply(t.HANDOFF_DONE.value)]


def _handle_welcome(session: Session, text: str | None) -> list[Reply]:
    """First contact: guess the language, keep the message, ask the question.

    ``session.language`` is the default, or a returning user's last language;
    the message's own script, when it has one, overrides either.
    """
    session.language = detect_language(text) or session.language
    session.step = Step.QUERY
    t = TEXTS[session.language]
    if _is_clear_question(text) and not config.IS_DEV and not session.returning:
        # The person opened with a real question: answer it rather than greeting them and
        # making them type it again. One short line says which language this is, with the
        # buttons to change it. (Not under dev, where the saved-conversations notice has
        # to be shown first; not for a returning user, who has been welcomed.)
        session.pending_query = ""
        note = t.OPENING_NOTE.value
        if session.after_expiry:
            note = f"{t.NEW_CONVERSATION.value}\n\n{note}"
        return [Reply(note, buttons=_switch_buttons(session.language))] + _handle_query(
            session, text
        )
    session.pending_query = pii.scrub((text or "").strip())

    # The dev notice goes first, before anything else has been said: under
    # EILAF_ENV=dev the conversation is saved from this turn onward, so telling
    # the user afterwards would be telling them too late.
    parts = [_dev_notice(session.language)] if config.IS_DEV else []
    if session.after_expiry:
        parts.append(t.NEW_CONVERSATION.value)
    if session.returning:
        # They have read the full welcome before; get them to the question.
        parts += [t.WELCOME_BACK.value, t.QUERY_PROMPT.value]
        return [Reply("\n\n".join(parts), buttons=_switch_buttons(session.language))]
    parts += _welcome_parts(session)
    return [Reply("\n\n".join(parts), buttons=_switch_buttons(session.language))]


def _welcome_parts(session: Session) -> list[str]:
    """The full first message: who we are, what to ask, and how to change language, restart,
    report, and reach a person. In the user's language, whichever way they got there."""
    t = TEXTS[session.language]
    parts = [
        t.WELCOME.value,
        t.QUERY_PROMPT.value,
        t.CHANGE_LANGUAGE.value,
        t.RESTART_HINT.value,
        t.REPORT_HINT.value,
    ]
    if _support(session.language):
        parts.append(_support(session.language))
    return parts


_GREETINGS = frozenset(
    {
        "שלום",
        "היי",
        "הי",
        "אהלן",
        "בוקר",
        "ערב",
        "צהריים",
        "hi",
        "hello",
        "hey",
        "good",
        "مرحبا",
        "مرحباً",
        "اهلا",
        "أهلا",
        "اهلين",
        "سلام",
        "صباح",
        "مساء",
    }
)
_OPENING_MIN_LETTERS = 15
_OPENING_MIN_WORDS = 4


def _is_clear_question(text: str | None) -> bool:
    """A first message that is plainly a question, not a hello: enough words and letters,
    and not a greeting followed by chat ("hi, how are you today"). When in doubt it is
    not one: the cost of a wrong "no" is retyping the question, of a wrong "yes" an
    answer to "hello"."""
    words = (text or "").split()
    if (
        len(words) < _OPENING_MIN_WORDS
        or sum(ch.isalpha() for ch in text) < _OPENING_MIN_LETTERS
    ):
        return False
    first = words[0].strip(",.!?:;\"'").lower()
    if first in _GREETINGS and "?" not in text and "؟" not in text:
        return False
    return detect_language(text) is not None


def _switch_language(session: Session, code: str) -> list[Reply]:
    """Adopt the tapped language and re-ask the current step in it."""
    try:
        session.language = Language(code)
    except ValueError:  # pragma: no cover — ids are ours, but never trust input
        return _reprompt(session)
    session.language_explicit = True
    if session.step is Step.WELCOME:
        # Reached only when the very first message was the keyword itself, so
        # there is no question to collect yet — just move on to asking for one.
        session.step = Step.QUERY
    replies = _reprompt(session)
    if (
        session.step is Step.QUERY
        and not session.query
        and not session.answers
        and not session.returning
    ):
        # Someone who could not read the first message taps their language: they have not
        # yet seen how to restart, report or reach a person, so they get all of it in
        # the language they chose, not just the question.
        parts = [_dev_notice(session.language)] if config.IS_DEV else []
        return [
            Reply(
                "\n\n".join(parts + _welcome_parts(session)),
                buttons=_switch_buttons(session.language),
            )
        ]
    # Correcting the language is the realistic case for someone who could not
    # read the welcome — which in dev mode is where the notice was. Repeat it in
    # the language they just chose, while there is still nothing recorded but
    # hellos. Once they have asked something they have seen it and moved on.
    if config.IS_DEV and not session.query and replies:
        t = TEXTS[session.language]
        replies[0] = Reply(
            f"{_dev_notice(session.language)}\n\n{replies[0].body}",
            buttons=replies[0].buttons,
        )
    return replies


def _restart(wa_id: str, session: Session) -> list[Reply]:
    """Drop the conversation and start a new one, keeping the language.

    The language is carried across deliberately: it was detected or chosen, not
    part of what the user asked to clear, and a confirmation the user cannot
    read is a poor way to begin.
    """
    language = session.language
    _forget(session)
    reset(wa_id)
    fresh = _SESSIONS[wa_id] = Session()
    fresh.language = language
    # Same person: keep the key, and that the record already holds this language.
    fresh.user_key = session.user_key
    fresh.returning = session.returning
    fresh.stored_language = session.stored_language
    fresh.step = Step.QUERY  # language is known; nothing to detect
    t = TEXTS[language]
    return [Reply(f"{t.RESTART_DONE.value}\n\n{t.QUERY_PROMPT.value}")]


def _language_buttons() -> list[tuple[str, str]]:
    """All three languages, for the explicitly-requested menu."""
    return [(f"{_LANG_PREFIX}{lang.value}", lang.native_name) for lang in Language]


def _switch_buttons(current: Language) -> list[tuple[str, str]]:
    """The two languages the user is *not* in, to correct a wrong guess."""
    return [
        (f"{_LANG_PREFIX}{lang.value}", lang.native_name)
        for lang in Language
        if lang is not current
    ]


# Letters needed before a message is trusted to name its language: a short reply
# ("ok", "שלום") says too little to override what the user is already using.
_AUTO_LANGUAGE_MIN_LETTERS = 12


def _follow_message_language(session: Session, text: str | None) -> None:
    """Answer in the language the user is now writing in.

    Only the first message used to be looked at, so someone who opened in Hebrew
    and then wrote in Arabic kept getting Hebrew. A Latin-script message does not
    override a language the user picked themselves: Arabic typed in Latin letters
    reads as English, and the explicit choice is the better evidence.
    """
    if not text or sum(c.isalpha() for c in text) < _AUTO_LANGUAGE_MIN_LETTERS:
        return
    detected = detect_language(text)
    if detected is None or detected is session.language:
        return
    if detected is Language.ENGLISH and session.language_explicit:
        return
    session.language = detected


def _handle_query(session: Session, text: str | None) -> list[Reply]:
    _follow_message_language(session, text)
    # A cap, not a rule: no real question needs more, and a pasted document would
    # otherwise go whole into retrieval and the model, at the owner's cost.
    new_text = pii.scrub((text or "").strip()[:_MAX_QUESTION_CHARS])
    if not any(ch.isalpha() for ch in new_text):
        # Nothing to ask: an empty message, a lone number, an emoji, or an ID number the
        # scrub already blanked. Not sent on to retrieval and a paid model call.
        # Keep ``pending_query``: on its own, an opening "hi" is not a question.
        return _reprompt(session)
    session.asked = new_text
    session.query = " ".join(p for p in (session.pending_query, new_text) if p)
    session.pending_query = ""  # consumed; later questions stand alone
    if not config.COLLECT_FACTS:
        if (
            config.CLARIFY
            and not session.history
            and session.answers == 0
            and answer_text.is_ambiguous(session.query)
        ):
            session.step = Step.CLARIFY
            return [_clarify_reply(session)]
        return _run_pipeline(session)
    session.step = Step.EVENT
    return _reprompt(session)


def _clarify_reply(session: Session) -> Reply:
    t = TEXTS[session.language]
    return Reply(
        t.CLARIFY_PROMPT.value,
        buttons=[
            (f"{_CLARIFY_PREFIX}violence", t.CLARIFY_VIOLENCE.value),
            (f"{_CLARIFY_PREFIX}accident", t.CLARIFY_ACCIDENT.value),
            (f"{_CLARIFY_PREFIX}hostile", t.CLARIFY_HOSTILE.value),
        ],
    )


def _handle_clarify(
    session: Session, text: str | None, button_id: str | None
) -> list[Reply]:
    """The answer to "what happened?": a button, or the person's own words. Either way
    it is added to the question and the answer is made; nothing else is asked."""
    if button_id and button_id.startswith(_CLARIFY_PREFIX):
        anchor = _CLARIFY_ANCHORS.get(button_id[len(_CLARIFY_PREFIX) :])
        if anchor is None:
            return _reprompt(session)
        session.context = anchor
        session.query = f"{session.query} {anchor}"
    else:
        said = pii.scrub((text or "").strip()[:_MAX_QUESTION_CHARS])
        if not said:
            return _reprompt(session)
        _follow_message_language(session, said)
        session.context = said
        session.query = f"{session.query} {said}"
    session.step = Step.QUERY
    return _run_pipeline(session)


def _log_grounding(
    session: Session, before: str, after: str, figures: list[str], sources: list[str]
) -> None:
    """Observation mode: keep what the check would have changed, for a person to classify
    (a false removal, or a real catch). Texts are scrubbed like every stored text."""
    row = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "lang": session.language.value,
        "question": pii.scrub(session.query),
        "figures": figures,
        "before": pii.scrub(before),
        "after": pii.scrub(after) or None,
        "sources": [pii.scrub(x)[:600] for x in sources[:6]],
    }
    try:
        path = Path(config.REPORT_DIR) / "grounding.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with retention.JSONL_LOCK, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("could not write grounding observation", exc_info=True)


def _with_details(session: Session) -> str:
    """The question plus the event details the person added, so the model sees what the
    retrieval was steered by (not only the search)."""
    if session.context in _CLARIFY_ANCHORS.values():
        return f"{session.query}\n{_ROLE_UNKNOWN}"
    if (
        session.context
        and session.context != DEFAULT_CONTEXT_ANCHOR
        and session.context not in session.query
    ):
        return f"{session.query}\n({t_details(session)}: {session.context})"
    return session.query


def t_details(session: Session) -> str:
    return {"he": "פרטים שנמסרו", "ar": "تفاصيل أضافها المستخدم"}.get(
        session.language.value, "Details the user added"
    )


def _handle_refine(session: Session, text: str | None) -> list[Reply]:
    """Re-answer the question we already have, against a described event."""
    if not text or not text.strip():
        return _reprompt(session)
    _follow_message_language(session, text)
    # Someone who types a question here is asking a new one, not describing the
    # event: treating it as context would answer the old question again.
    if text.strip().endswith(("?", "؟")):
        session.step = Step.QUERY
        return _handle_query(session, text)
    session.context = pii.scrub(text.strip())
    return _run_pipeline(session)


def _start_report(session: Session, text: str | None) -> list[Reply]:
    """Snapshot the conversation and explain what approving would mean."""
    if session.step is Step.WELCOME:
        # The trigger phrase is itself language-specific, so it doubles as the
        # language sample the opening message would otherwise have been. Without
        # this, someone whose first message is "report" reads the consent text —
        # the one message that most needs to be understood — in the default
        # language rather than theirs.
        session.language = detect_language(text) or session.language
    session.handoff = None  # one consent exchange at a time
    session.report = ReportDraft(turns=list(session.transcript))
    session.step = Step.REPORT_CONSENT
    return _reprompt(session)


def _handle_report_consent(session: Session, button_id: str | None) -> list[Reply]:
    """Only the button approves. Typed text re-asks; it is not consent.

    Reading a typed "yes" (or anything else) as approval would mean guessing at
    consent for permanent storage, and the guess is wrong precisely for the user
    who did not follow the message. The button is unambiguous, so it is the only
    way through.
    """
    if button_id == _REPORT_CANCEL:
        return _cancel_report(session)
    if button_id != _REPORT_APPROVE:
        return _reprompt(session)
    session.step = Step.REPORT_REASON
    return _reprompt(session)


def _handle_report_reason(
    session: Session, text: str | None, button_id: str | None
) -> list[Reply]:
    if button_id != _SKIP and text and text.strip():
        session.report.reason = text.strip()
    session.step = Step.REPORT_CONTACT
    return _reprompt(session)


def _handle_report_contact(
    session: Session, text: str | None, button_id: str | None
) -> list[Reply]:
    if button_id != _SKIP and text and text.strip():
        session.report.contact = text.strip()
    return _save_report(session)


def _cancel_report(session: Session) -> list[Reply]:
    session.report = None
    session.step = Step.QUERY
    return [Reply(TEXTS[session.language].REPORT_CANCELLED.value)]


def _save_report(session: Session) -> list[Reply]:
    """Write the approved snapshot, and say plainly whether it was written.

    The draft is cleared and the step reset *before* the write, so a failure
    leaves the user back in the normal flow rather than stuck in a report they
    cannot finish. Note what the document does not contain: the ``wa_id``. On
    WhatsApp that is the user's phone number, and the consent message promises
    it is not saved — the only contact here is the one they typed themselves.
    """
    t = TEXTS[session.language]
    draft = session.report
    session.report = None
    session.step = Step.QUERY

    report = build_report(
        language=session.language.value,
        turns=[asdict(turn) for turn in draft.turns],
        # What they say about the conversation is scrubbed like the conversation itself; the
        # contact line is theirs on purpose, and is the one place a number or address belongs.
        reason=pii.scrub(draft.reason) if draft.reason else draft.reason,
        contact=draft.contact,
    )
    try:
        location = get_report_store().save(report)
    except Exception:  # noqa: BLE001 — any storage failure is the user's to hear
        logger.exception("failed saving report %s", report["report_id"])
        return [Reply(t.REPORT_FAILED.value)]
    logger.info("saved report to %s", location)
    return [Reply(t.REPORT_DONE.value)]


def _handle_event(
    session: Session, text: str | None, button_id: str | None
) -> list[Reply]:
    # Skip keeps the default domain anchor; typed text overrides it.
    if button_id != _SKIP and text and text.strip():
        session.context = text.strip()
    session.step = Step.GENDER
    return _reprompt(session)


def _handle_gender(session: Session, button_id: str | None) -> list[Reply]:
    if button_id and button_id.startswith(_GENDER_PREFIX):
        session.facts["gender"] = button_id[len(_GENDER_PREFIX) :]  # "f" / "m"
    elif button_id != _SKIP:
        # Typed text instead of tapping a button → re-offer the choices.
        return _reprompt(session)
    session.step = Step.AGE
    return _reprompt(session)


def _handle_age(
    session: Session, text: str | None, button_id: str | None
) -> list[Reply]:
    t = TEXTS[session.language]
    if button_id != _SKIP:
        raw = (text or "").strip()
        if not raw.isdecimal() or not (0 <= int(raw) <= 120):
            return [Reply(t.INVALID_AGE.value, buttons=[(_SKIP, t.SKIP.value)])]
        session.facts["age"] = int(raw)
    return _run_pipeline(session)


def _reprompt(session: Session) -> list[Reply]:
    """The prompt for the step we are now on, in the session's language.

    One place per step, so advancing a step and re-asking it after a language
    switch cannot drift apart.
    """
    t = TEXTS[session.language]
    if session.step is Step.REFINE:
        return [Reply(t.EXPAND_PROMPT.value)]
    if session.step is Step.CLARIFY:
        return [_clarify_reply(session)]
    if session.step is Step.REPORT_CONSENT:
        return [
            Reply(
                t.REPORT_CONSENT.value,
                buttons=[
                    (_REPORT_APPROVE, t.REPORT_APPROVE.value),
                    (_REPORT_CANCEL, t.REPORT_CANCEL.value),
                ],
            )
        ]
    if session.step is Step.REPORT_REASON:
        return [Reply(t.REPORT_REASON_PROMPT.value, buttons=[(_SKIP, t.SKIP.value)])]
    if session.step is Step.HANDOFF_CONSENT:
        return [
            Reply(
                t.HANDOFF_CONSENT.value,
                buttons=[
                    (_HANDOFF_APPROVE, t.REPORT_APPROVE.value),
                    (_HANDOFF_CANCEL, t.REPORT_CANCEL.value),
                ],
            )
        ]
    if session.step is Step.HANDOFF_NEED:
        return [
            Reply(
                t.HANDOFF_NEED_PROMPT.value,
                buttons=[
                    (_SKIP, t.SKIP.value),
                    (_HANDOFF_CANCEL, t.REPORT_CANCEL.value),
                ],
            )
        ]
    if session.step is Step.HANDOFF_CONTACT:
        return [
            Reply(
                t.HANDOFF_CONTACT_PROMPT.value,
                buttons=[(_HANDOFF_CANCEL, t.REPORT_CANCEL.value)],
            )
        ]
    if session.step is Step.REPORT_CONTACT:
        return [Reply(t.REPORT_CONTACT_PROMPT.value, buttons=[(_SKIP, t.SKIP.value)])]
    if session.step is Step.EVENT:
        return [Reply(t.CONTEXT_PROMPT.value, buttons=[(_SKIP, t.SKIP.value)])]
    if session.step is Step.GENDER:
        return [
            Reply(
                t.GENDER.value,
                buttons=[
                    (f"{_GENDER_PREFIX}f", t.GENDER_FEMALE.value),
                    (f"{_GENDER_PREFIX}m", t.GENDER_MALE.value),
                    (_SKIP, t.SKIP.value),
                ],
            )
        ]
    if session.step is Step.AGE:
        return [Reply(t.AGE.value, buttons=[(_SKIP, t.SKIP.value)])]
    return [Reply(t.QUERY_PROMPT.value)]  # Step.QUERY


def _translate_for_retrieval(pipeline, question: str, query: str) -> str:
    """``query`` with a Hebrew rendering of the question added, when that is switched on
    and the question is not Hebrew. The original stays in: names and quoted terms
    retrieve better as written. Any failure leaves the query as it was."""
    if getattr(pipeline, "translator", None) is not None:
        return query  # the pipeline's own translator (EILAF_TRANSLATOR) handles it in retrieve()
    translate = getattr(pipeline.generator, "translate", None)
    if not (
        config.TRANSLATE_QUERIES
        and translate
        and answer_text.needs_translation(question)
    ):
        return query
    try:
        hebrew = translate(question, "Hebrew")
    except Exception:  # noqa: BLE001 — retrieval proceeds on the original text
        logger.warning("query translation failed", exc_info=True)
        return query
    return f"{hebrew}\n{query}" if hebrew else query


def _run_pipeline(session: Session) -> list[Reply]:
    """Retrieve + generate, then reset to accept another question."""
    t = TEXTS[session.language]
    pipeline = get_pipeline()
    # Earlier exchanges, minus the one being re-answered ("Add details" asks the
    # same question again, and must not be given its own old answer as history).
    history = [h for h in session.history if h[0] != session.asked]
    started = time.monotonic()
    query = answer_text.standalone_query(session.query, history)
    language = session.language.prompt_name
    translated = _translate_for_retrieval(pipeline, session.query, query)
    with _RETRIEVAL_SLOTS:
        scored = getattr(pipeline, "retrieve_scored", None)
        if scored is not None:
            contexts, best = scored(
                translated,
                session.facts or None,
                context=session.context,
                language=language,
            )
        else:
            contexts, best = (
                pipeline.retrieve(
                    translated,
                    session.facts or None,
                    context=session.context,
                    language=language,
                ),
                None,
            )
    expired = []
    stale_since = None
    if contexts and config.DROP_EXPIRED:
        today = datetime.now(UTC).date()
        expired = [
            d
            for d in contexts
            if freshness.status(d.meta, today, config.STALE_DAYS) == "expired"
        ]
        if expired:
            logger.warning(
                "not answering from expired passages: %s",
                sorted({d.source for d in expired}),
            )
            contexts = [d for d in contexts if d not in expired]
    if contexts:
        today = datetime.now(UTC).date()
        dated = [
            freshness.as_of(d.meta)
            for d in contexts
            if freshness.status(d.meta, today, config.STALE_DAYS) == "stale"
        ]
        stale_since = min(dated) if dated else None
    too_far = (
        bool(contexts)
        and config.MIN_SIMILARITY > 0
        and best is not None
        and best < config.MIN_SIMILARITY
    )
    if too_far:
        logger.info(
            "best match %.3f is below EILAF_MIN_SIMILARITY; answering 'no information'",
            best,
        )
        contexts = []
    retrieved = time.monotonic()
    # Retrieval already succeeded; a generator key/quota error still lets us show
    # the sources.
    failed = None
    offered: contact_text.Offer | None = None
    contact_store = get_contact_store()
    support_contact = contact_text.by_id(contact_store, config.SUPPORT_CONTACT)
    if contact_store is not None and config.SUPPORT_CONTACT and support_contact is None:
        logger.warning("EILAF_SUPPORT_CONTACT=%s is not in the contacts dataset", config.SUPPORT_CONTACT)
    limited = bool(contexts) and stats.over_daily_limit()
    if limited:
        # The day's spend cap: no model call, and the user is told when to come back.
        answer = t.QUOTA_REACHED.value
    elif not contexts:
        # Nothing to ground on: say so in the user's language, without a model call.
        answer = t.NO_INFO.value
    else:
        # Contacts the passages mention, offered to the model as tokens: code writes
        # their names and numbers afterwards (app/whatsapp/contacts.py).
        offered = contact_text.offer(
            contact_store,
            [d.text or "" for d in contexts],
            session.language,
            config.CONTACTS_MAX,
            always=support_contact,
        )
        try:
            answer = pipeline.generator.generate(
                answer_text.with_history(
                    _with_details(session), history, _HISTORY_NOTE
                ),
                contexts,
                session.language.prompt_name,
                **({"contacts": offered.prompt_lines()} if offered else {}),
            )
        except Exception as exc:  # noqa: BLE001 — any SDK/quota error becomes a plain message
            failed = f"{type(exc).__name__}: {exc}"
            logger.warning("answer generation failed: %s", failed)
            answer = t.GENERATOR_ERROR.value
    answer_raw = answer  # with the model's own [n] markers, which clean_answer strips
    answer = answer_text.clean_answer(answer)
    contacts_removed: list[str] = []
    if contexts and not failed and not limited:
        # Contact details come from the dataset only: anything else is removed.
        answer, contacts_removed = contact_text.finish_report(answer, offered)
        if contacts_removed:
            logger.warning("contact details outside the contacts section, sentences removed: %s", contacts_removed)
    ungrounded: list[str] = []
    unverified = False
    grounding: dict | None = None
    shown_contexts = list(
        contexts
    )  # what the trace shows, even if the answer is withheld
    if contexts and not failed and not limited and config.GROUND_NUMBERS:
        sources = [d.text or "" for d in contexts]
        sources += [
            str(c) for d in contexts for c in (getattr(d, "citations", None) or [])
        ]
        # The contact cards code wrote in: extraction already checked them against the corpus.
        sources += offered.cards() if offered else []
        # What the user typed is not evidence: an amount they suggested must not vouch
        # for the same amount in the answer.
        checked, ungrounded, grounding_details = answer_text.ground_report(
            answer, sources
        )
        grounding = {
            "mode": config.GROUND_MODE,
            "before": answer,
            "after": checked,
            "removed": grounding_details,
            "withheld": not checked.strip() and bool(ungrounded),
            # The corpus is Hebrew. In another language the topic of an amount cannot be
            # compared word for word, so that one check is skipped (the others run).
            "answer_language": session.language.value,
            "source_language": "he",
            "checks_run": ["figure", "unit", "condition"]
            + (["topic"] if session.language is Language.HEBREW else []),
            "checks_skipped": [] if session.language is Language.HEBREW else ["topic"],
        }
        if ungrounded:
            logger.warning(
                "figures not in the sources, sentences removed: %s", ungrounded
            )
            if config.GROUND_MODE == "observe":
                _log_grounding(session, answer, checked, ungrounded, sources)
            else:
                answer = checked
        if config.GROUND_MODE != "observe" and not answer.strip():
            # Sources were found, but nothing in the answer could be verified against
            # them: say that, which is not the same as "no information" (stats keep the
            # two apart).
            unverified = True
            contexts = []
            answer = t.NOT_VERIFIED.value
    usage = getattr(pipeline.generator, "take_usage", lambda: None)()
    done = time.monotonic()
    stats.record(
        language=session.language.value,
        retrieve_ms=round((retrieved - started) * 1000),
        generate_ms=round((done - retrieved) * 1000),
        error=failed,
        empty=not contexts and not unverified,
        usage=usage,
        limited=limited,
        unverified=unverified,
    )
    session.trace = {
        "query": session.query,
        "context": session.context,
        "facts": dict(session.facts),
        "retrieve_ms": round((retrieved - started) * 1000),
        "generate_ms": round((time.monotonic() - retrieved) * 1000),
        "generator_error": failed,
        "usage": usage,
        "history_used": [q for q, _a in history[-2:]],
        "best_similarity": None if best is None else round(best, 4),
        "below_similarity": too_far,
        "retrieval_query": translated if translated != query else None,
        "ungrounded_figures": ungrounded,
        "grounding": grounding,
        "contacts_offered": [e.id for e in offered.entities] if offered else [],
        "contacts_removed": contacts_removed,
        "expired_dropped": sorted({d.id for d in expired}) if expired else [],
        "stale_since": stale_since.isoformat() if stale_since else None,
        # Input for ``support_report`` (staff only; popped there). The full passage texts:
        # the "passages" below are cut for display and would hide support past the cut.
        "support_input": (
            {
                "answer": answer_raw,
                "passages": [doc.text or "" for doc in shown_contexts],
                "hebrew": session.language is Language.HEBREW,
            }
            if shown_contexts and not failed and not limited
            else None
        ),
        "passages": [
            {
                "id": getattr(doc, "id", ""),
                "source": getattr(doc, "source", ""),
                "text": (doc.text or "")[:600],
                "citations": [
                    format_citation(c) for c in (getattr(doc, "citations", None) or [])
                ],
            }
            for doc in shown_contexts
        ],
    }

    # Someone who describes distress gets the emotional-support contact whatever the
    # search and the model came up with. Added after the checks, so that it cannot make
    # an answer they emptied look like an answer.
    support_due = (
        support_contact
        if distress.described(f"{session.query} {session.context}")
        else None
    )
    if contexts and not failed and not limited:
        answer = contact_text.with_contact(answer, support_due, session.language)
    sections = (
        answer_text.parse_sections(answer)
        if (contexts and not failed and not limited)
        else None
    )
    shown = (
        sections["SUMMARY"] if sections else answer_text.plain(answer)
    )  # never show a stray tag
    # "Answer:" heads an answer. An apology, a "could not verify" or "no information" is not
    # one, and reading "Answer: something went wrong" is odd.
    answered = bool(contexts) and not failed and not limited
    body = (
        f"{t.ANSWER.value}:\n{shown or t.NO_ANSWER.value}"
        if answered
        else (shown or t.NO_ANSWER.value)
    )
    if answered and support_due:
        # Contact details stay in the contacts section; this only says where they are.
        body += "\n\n" + t.EMOTIONAL_SUPPORT.value.format(button=t.DETAILS_BUTTON.value)
    if (failed or not contexts) and _support(session.language):
        body += f"\n\n{_support(session.language)}"
    elif contexts and not failed and not limited:
        # Answered from sources: say when the oldest was last confirmed if that is long
        # ago, and always that this is information and not advice, and where to confirm.
        if stale_since is not None:
            body += "\n\n" + t.STALE_NOTE.value.format(date=f"{stale_since:%m/%Y}")
        body += f"\n\n_{t.GENERAL_INFO.value}_"
        if _support(session.language):
            body += f"\n{_support(session.language)}"
    if not failed and contexts and answer and not limited:
        session.history = [h for h in session.history if h[0] != session.asked]
        session.history.append(
            (session.asked or session.query, answer_text.plain(answer))
        )
        del session.history[:-_HISTORY_KEEP]

    # Layers: the summary now, the rest on request. Sources stay behind a button
    # too: a citation list under every answer buries the answer itself.
    session.answers += 1
    n = session.answers
    buttons: list[tuple[str, str]] = []
    session.vote_meta[n] = {
        "lang": session.language.value,
        "sources": [(d.id or d.source or "") for d in contexts][:40],
        "best_similarity": None if best is None else round(best, 4),
        "ungrounded": len(ungrounded),
        "question": session.asked,
    }
    session.vote_meta.pop(n - _MAX_SOURCES, None)
    # Sources of an answer that was never produced (the model failed) would be a list of
    # passages nobody read for the user.
    sources = _format_sources(contexts) if not failed else ""
    if sources:
        session.sources[n] = sources
        session.sources.pop(n - _MAX_SOURCES, None)
    layers: list[tuple[str, str]] = []
    if sections:
        titles = {
            "ENTITLEMENTS": t.SECTION_ENTITLEMENTS.value,
            "HOW_TO_CLAIM": t.SECTION_HOW_TO_CLAIM.value,
            "CONTACTS": t.SECTION_CONTACTS.value,
            "CAVEATS": t.SECTION_CAVEATS.value,
        }
        detail = answer_text.detail_messages(sections, titles)
        if detail:
            session.details[n] = detail
            session.details.pop(n - _MAX_SOURCES, None)
            layers.append((f"{_DETAILS_PREFIX}{n}", t.DETAILS_BUTTON.value))
        if sections.get("HOW_TO_CLAIM"):
            session.steps[n] = answer_text.detail_messages(
                {"HOW_TO_CLAIM": sections["HOW_TO_CLAIM"]}, titles
            )
            session.steps.pop(n - _MAX_SOURCES, None)
            layers.append((f"{_NEXT_PREFIX}{n}", t.NEXT_STEP_BUTTON.value))
    if layers:
        # Meta allows three buttons: the layers the answer has, then everything else
        # (add details, sources) one tap further. Rating comes at the end of the
        # reading (after the details or the steps), not in front of it.
        buttons = layers + [(f"{_MORE_PREFIX}{n}", t.MORE_BUTTON.value)]
    else:
        buttons.append((_REFINE, t.ADD_DETAILS.value))
        if sources:
            buttons.append((f"{_SOURCES_PREFIX}{n}", t.SHOW_SOURCES.value))

    # Keep the language, clear the rest, and go back to accepting a question.
    # ``query`` deliberately survives: "Add details" re-answers *this* question.
    # A stale one is harmless — ``_handle_query`` overwrites it.
    session.step = Step.QUERY
    session.context = DEFAULT_CONTEXT_ANCHOR
    session.facts = {}
    if sections:
        # One message: the summary with the choices under it.
        return [Reply(body, buttons=buttons)]
    replies = [Reply(body)]
    if support_due and not answered:
        # No answer means no contacts section to hold it: send the section on its own.
        support_card = contact_text.card(support_due, session.language)
        replies.append(Reply(f"*{t.SECTION_CONTACTS.value}*\n{support_card}"))
    return [*replies, Reply(t.ASK_ANOTHER.value, buttons=buttons)]


def _after_reading(session: Session, key: str) -> list[tuple[str, str]]:
    """The buttons under the last message of a layer: rate it (once), or more options."""
    t = TEXTS[session.language]
    buttons: list[tuple[str, str]] = []
    if (
        key.isdecimal()
        and int(key) in session.vote_meta
        and int(key) not in session.voted
    ):
        buttons += [
            (f"{_VOTE_PREFIX}{key}:up", t.HELPED_BUTTON.value),
            (f"{_VOTE_PREFIX}{key}:down", t.NOT_HELPED_BUTTON.value),
        ]
    return buttons + [(f"{_MORE_PREFIX}{key}", t.MORE_BUTTON.value)]


def _layer(
    session: Session, messages: list[str] | None, key: str, unavailable: str
) -> list[Reply]:
    if not messages:
        return [Reply(unavailable)]
    replies = [Reply(m) for m in messages]
    replies[-1] = Reply(messages[-1], buttons=_after_reading(session, key))
    return replies


def _show_details(session: Session, key: str) -> list[Reply]:
    """The sections behind "Full details", one message each; choices on the last."""
    t = TEXTS[session.language]
    return _layer(
        session,
        session.details.get(int(key)) if key.isdecimal() else None,
        key,
        t.DETAILS_UNAVAILABLE.value,
    )


def _show_next_steps(session: Session, key: str) -> list[Reply]:
    """Just the how-to-claim section: what to do, in order."""
    t = TEXTS[session.language]
    return _layer(
        session,
        session.steps.get(int(key)) if key.isdecimal() else None,
        key,
        t.NEXT_STEP_UNAVAILABLE.value,
    )


def _show_more(session: Session, key: str) -> list[Reply]:
    """The less-used choices: add details, show sources."""
    t = TEXTS[session.language]
    buttons = [(_REFINE, t.ADD_DETAILS.value)]
    if key.isdecimal() and int(key) in session.sources:
        buttons.append((f"{_SOURCES_PREFIX}{key}", t.SHOW_SOURCES.value))
    return [Reply(t.MORE_PROMPT.value, buttons=buttons)]


def _vote(session: Session, rest: str) -> list[Reply]:
    """``<answer number>:<up|down>``: record it once per answer, then thank."""
    t = TEXTS[session.language]
    key, _, rating = rest.partition(":")
    if not key.isdecimal() or rating not in ("up", "down"):
        return [Reply(t.FEEDBACK_THANKS.value)]
    n = int(key)
    meta = session.vote_meta.get(n)
    if meta is not None and n not in session.voted:
        session.voted.add(n)
        votes.record(rating == "up", meta)
    if rating == "down":
        return [Reply(t.FEEDBACK_SORRY.value, buttons=[(_REFINE, t.ADD_DETAILS.value)])]
    return [Reply(t.FEEDBACK_THANKS.value)]


def _show_sources(session: Session, key: str) -> list[Reply]:
    """The sources of the answer whose button was tapped, if still held.

    Gone after a restart, an expiry, or ``_MAX_SOURCES`` newer answers; then
    say so rather than show another answer's sources or nothing at all.
    """
    t = TEXTS[session.language]
    sources = session.sources.get(int(key)) if key.isdecimal() else None
    if sources is None:
        return [Reply(t.SOURCES_UNAVAILABLE.value)]
    return [Reply(f"{t.SOURCES.value}:\n{sources}")]


def _format_sources(contexts: Sequence) -> str:
    """Compact, de-duplicated bullet list of the retrieved passages' citations.

    Citations, not corpus file names: a file name means nothing to the user,
    while a citation names a page or law they can look up. Passages without
    citations add nothing, so the list is empty when none of them has one.
    """
    seen: list[str] = []
    for doc in contexts:
        for line in map(format_citation, doc.citations):
            if line and line not in seen:
                seen.append(line)
    return "\n".join(f"• {line}" for line in seen)
