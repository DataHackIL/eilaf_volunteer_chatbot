"""Runtime configuration for the WhatsApp Cloud API front-end.

Every value comes from an environment variable, loaded from the repo-root
``.env`` (explicit path, so it resolves however the server is launched).
Secrets are **never** hard-coded here or baked into the Docker image — they are
injected at run time via ``--env-file .env``. Every variable is listed, with
where to get it, in the repo-root ``.env.example``; :func:`check_wiring` runs at
boot and names whatever is missing.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Repo root is …/app/whatsapp/config.py → parents[2]. Explicit path so it
# resolves the same however the server is launched (uvicorn, docker, tests).
# Under docker compose there is no file here — env_file injects the variables.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_FILE)

# Graph API version pinned so a Meta-side default bump can't silently change
# behaviour; override via env if you need a newer one.
GRAPH_API_VERSION = os.environ.get("GRAPH_API_VERSION", "v21.0")

ACCESS_TOKEN = os.environ.get("WHATSAPP_ACCESS_TOKEN", "")
PHONE_NUMBER_ID = os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "")
VERIFY_TOKEN = os.environ.get("WHATSAPP_VERIFY_TOKEN", "")
APP_SECRET = os.environ.get("WHATSAPP_APP_SECRET", "")
# Optional. Only used to build the app access token (``<id>|<secret>``) that
# ``debug_token`` needs to report *when* the access token expires. Without it
# the boot check can still tell whether the token works, just not for how long.
APP_ID = os.environ.get("WHATSAPP_APP_ID", "")

# --- channels ----------------------------------------------------------------
# Which front-ends this instance serves, comma-separated. All of them drive the
# same conversation state machine (``conversation.handle_message``); they differ
# only in how a message arrives and how a reply is delivered.
#
#   meta     WhatsApp Cloud API (webhook at /webhook). The original channel, and
#            the default so an existing deployment behaves exactly as before.
#   twilio   WhatsApp through Twilio (webhook at /twilio/webhook).
#   web      A chat page in the browser (/chat), for testing the product with
#            the team before any WhatsApp number exists.
#
# Only a channel that is listed is checked at boot, so a web-only test instance
# needs no Meta credentials at all.
KNOWN_CHANNELS = ("meta", "twilio", "web")
CHANNELS = frozenset(
    c.strip()
    for c in os.environ.get("EILAF_CHANNELS", "meta").lower().split(",")
    if c.strip()
)

# Twilio WhatsApp. The auth token doubles as the webhook signing key, so it is a
# secret and is mandatory whenever the channel is on (see ``wiring_problems``).
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN", "")
# The sending number, e.g. "whatsapp:+14155238886" (the Twilio sandbox number).
TWILIO_WHATSAPP_FROM = os.environ.get("TWILIO_WHATSAPP_FROM", "")
# The https origin Twilio posts to, e.g. https://bot.example.org. Twilio signs the
# exact URL it called; behind a tunnel or proxy the server only sees an internal
# http:// one, so the public one has to be stated.
PUBLIC_URL = os.environ.get("EILAF_PUBLIC_URL", "").strip().rstrip("/")

# Messages per minute one user may send, on the browser and Twilio channels. Each
# message is an LLM call, so this is the cap on what a stuck client or a script can
# spend. 0 turns it off.
RATE_LIMIT_PER_MINUTE = int(os.environ.get("EILAF_RATE_LIMIT_PER_MINUTE", 20))

# Which deployment this is. Three values:
#
#   ""      (default) local/offline runs. Nothing is tightened, nothing is kept.
#   "prod"  reachable from the internet. Tightens the checks below.
#   "dev"   a test deployment. Every conversation and the service's own logs are
#           saved to the store, and the welcome message says so, in the user's
#           language, before they have typed anything. NOT for real traffic:
#           people reach this bot after a violent event, and a notice is only
#           informed consent if whoever set EILAF_ENV meant it to be read.
#
# Normalised, so EILAF_ENV=DEV and EILAF_ENV=Prod behave as written rather than
# silently landing back on the permissive default.
ENV = os.environ.get("EILAF_ENV", "").strip().lower()
IS_PROD = ENV == "prod"
IS_DEV = ENV == "dev"

# How long a conversation survives without a message before it is dropped and
# the next message starts fresh. Sessions are in-memory and never shrink on
# their own, so this is both a UX choice (a question hours later is a new
# conversation, not a continuation) and the only bound on _SESSIONS growth.
# A reply that takes longer than this gets a short "checking…" message first, so a
# silent chat does not look like a dead bot (0 turns it off).
SLOW_NOTICE_SECONDS = float(os.environ.get("EILAF_SLOW_NOTICE_SECONDS", 8))
# Optional, per language: a line pointing to human help (a hotline, an e-mail).
# Added to the welcome and to every reply that has no answer. Left empty it adds
# nothing: the numbers are the organisation's to supply, not the code's.
SUPPORT_TEXT = {
    "he": os.environ.get("EILAF_SUPPORT_HE", ""),
    "ar": os.environ.get("EILAF_SUPPORT_AR", ""),
    "en": os.environ.get("EILAF_SUPPORT_EN", ""),
}
# "Help from a person" also offers to have a staff member get back to the person:
# with their approval it saves what they need and how to reach them for the staff's
# list (/chat/help). Off by default: turn it on only once someone watches that list,
# or the bot promises a call-back nobody makes.
HANDOFF = os.environ.get("EILAF_HANDOFF", "") == "1"
# Questions retrieved at the same time; the rest wait. Retrieval is CPU-bound.
MAX_CONCURRENT_ANSWERS = max(1, int(os.environ.get("EILAF_MAX_CONCURRENT_ANSWERS", 2)))
SESSION_TTL_SECONDS = int(os.environ.get("EILAF_SESSION_TTL", 3 * 60 * 60))

# Restores the old fact-collecting flow (event → gender → age before answering).
# Off by default: the corpus carries almost no age/gender/locality tags, so
# ``SoftMetadataFilter`` does nothing with the answers and the three turns only
# delay the answer. Turn it on once an enrichment pass populates those tags.
COLLECT_FACTS = os.environ.get("WHATSAPP_COLLECT_FACTS", "") == "1"

# Refuse to answer from matches that are all far from the question: when the best
# passage's similarity is below this, the user gets "no information" and the support
# text instead of a guess. 0 = off. Cosine scores depend on the embedder, so calibrate
# it on real questions (scripts/eval_retrieval.py prints the score of right and wrong
# matches); with e5 a start of 0.75-0.80 is typical.
MIN_SIMILARITY = float(os.environ.get("EILAF_MIN_SIMILARITY", 0))
# Remove sentences whose figures (amounts, dates, phone numbers) appear in none of the
# retrieved passages. On by default; "0" turns it off.
GROUND_NUMBERS = os.environ.get("EILAF_GROUND_NUMBERS", "1") != "0"
# "observe": answer unchanged, but what enforcing would have removed is written to
# <report dir>/grounding.jsonl for a person to classify (calibration period).
GROUND_MODE = os.environ.get("EILAF_GROUND_MODE", "enforce").strip().lower()
# Contacts come from the curated dataset (data/static/contacts.json, built by
# ``python -m data.contacts``): the model refers to a contact by token and code writes
# its name and numbers. On by default; "0" turns it off. A missing file is the same as off.
# Off does NOT let the model write contacts itself: contact details reach the user only
# from the dataset, so with it off (or missing) answers carry no phone numbers at all.
CONTACTS = os.environ.get("EILAF_CONTACTS", "1") != "0"
# At most this many contacts are offered to the model per answer.
CONTACTS_MAX = int(os.environ.get("EILAF_CONTACTS_MAX", 8))
# The dataset id of the emotional-support line: offered to the model on every answer, and
# put in the contacts section by code when the person describes distress. Empty = off.
SUPPORT_CONTACT = os.environ.get("EILAF_SUPPORT_CONTACT", "c-1201").strip()
# Translate a non-Hebrew question to Hebrew for retrieval (one short extra model call,
# Claude/Bedrock engines only). Off until scripts/eval_retrieval.py --translate shows
# it helps on your corpus.
TRANSLATE_QUERIES = os.environ.get("EILAF_TRANSLATE_QUERIES", "") == "1"

# How current the corpus is (chatbot/rag/documents/freshness.py). A passage whose
# source was last confirmed longer ago than this makes the answer say so; one past its
# ``valid_until`` is not answered from (set EILAF_DROP_EXPIRED=0 to keep it). The weekly
# check in the server lists what needs a review and posts it to EILAF_ALERT_WEBHOOK.
STALE_DAYS = int(os.environ.get("EILAF_STALE_DAYS", 365))
DROP_EXPIRED = os.environ.get("EILAF_DROP_EXPIRED", "1") != "0"
FRESHNESS_CHECK_DAYS = int(
    os.environ.get("EILAF_FRESHNESS_CHECK_DAYS", 7)
)  # 0 = no check
# Ask "what happened?" (three buttons) before answering a question that names nothing,
# like "what am I entitled to?". "0" turns it off.
CLARIFY = os.environ.get("EILAF_CLARIFY", "1") != "0"

# --- answer engine -----------------------------------------------------------
# Which head phrases the answer from the retrieved passages, and the variables
# it cannot work without (any one of them, where there are several). The heads
# themselves are built in ``pipeline_singleton``; this is plain data so the boot
# check can name a missing key without importing the model stack.
ENGINE_KEYS: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "claude": ("ANTHROPIC_API_KEY",),
    # Same model as "claude", on the project's AWS account: no key, but a region
    # (credentials come from the instance role / AWS_PROFILE).
    "bedrock": ("EILAF_BEDROCK_REGION",),
    "cerebras": ("CEREBRAS_API_KEY",),
    # Returns the retrieved passages verbatim. For trying the wiring before any
    # LLM key exists.
    "echo": (),
}
GENERATOR = os.environ.get("EILAF_GENERATOR", "").strip().lower() or "gemini"

# --- query translation -------------------------------------------------------
# The corpus is Hebrew, so a question in Arabic or English is also retrieved in
# Hebrew translation and the two rankings are fused (see RAGPipeline). Blank
# leaves translation off. Built in ``pipeline_singleton``:
#   nllb  local NLLB-200 on CTranslate2; MODEL is the converted model directory
#   opus  local Helsinki-NLP opus-mt; MODEL optionally overrides the Arabic model
#   llm   a chat model behind an OpenAI-compatible URL (a local Ollama or
#         llama-server, or a hosted one); MODEL is the model name
TRANSLATORS = ("nllb", "opus", "llm")
TRANSLATOR = os.environ.get("EILAF_TRANSLATOR", "").strip().lower()
TRANSLATOR_MODEL = os.environ.get("EILAF_TRANSLATOR_MODEL", "").strip()
TRANSLATOR_URL = os.environ.get("EILAF_TRANSLATOR_URL", "").strip()
TRANSLATOR_API_KEY = os.environ.get("EILAF_TRANSLATOR_API_KEY", "")

# --- reported conversations --------------------------------------------------
# Where a conversation goes once the user has read the consent message and
# tapped Approve. With a bucket set we write to S3; without one, to a local
# directory (dev machines and tests only — see the production guard below).
# No AWS key lives here or in .env: on EC2 boto3 takes the instance role.
REPORT_BUCKET = os.environ.get("EILAF_REPORT_BUCKET", "")
REPORT_PREFIX = os.environ.get("EILAF_REPORT_PREFIX", "conversations/")
# SET THIS. Measured on the box 2026-09-16: left empty, boto3 inside the
# container resolved us-east-1, not the instance's own region — botocore does
# not consult instance metadata for the region by default, and S3 falls back to
# us-east-1 when nothing else says otherwise. The credentials still come from
# the instance role; only the region is wrong, which fails against a bucket
# anywhere else as a confusing PermanentRedirect or AuthorizationHeaderMalformed.
REPORT_REGION = os.environ.get("EILAF_REPORT_REGION", "")
REPORT_DIR = os.environ.get("EILAF_REPORT_DIR", "") or str(
    Path(__file__).resolve().parents[2] / "data" / "reports"
)
# Spend controls. DAILY_TOKEN_LIMIT stops answering for the rest of the UTC day once
# that many tokens (in + out) have been used; 0 = no cap. The prices (per million
# tokens, your currency) only feed the stats page — left 0, it shows tokens alone.
DAILY_TOKEN_LIMIT = int(os.environ.get("EILAF_DAILY_TOKEN_LIMIT", 0))
PRICE_IN_PER_MTOK = float(os.environ.get("EILAF_PRICE_IN_PER_MTOK", 0))
PRICE_OUT_PER_MTOK = float(os.environ.get("EILAF_PRICE_OUT_PER_MTOK", 0))
# An incoming-webhook URL (Slack, Teams) told when answers keep failing. Optional.
ALERT_WEBHOOK = os.environ.get("EILAF_ALERT_WEBHOOK", "")
# Guards POST /admin/reload-corpus (re-read the corpus without a restart). Empty
# leaves the endpoint off (404). It is a secret: send it in X-Admin-Token.
ADMIN_TOKEN = os.environ.get("EILAF_ADMIN_TOKEN", "")
# Who may open the staff screen (/staff) and the data behind it (answer traces, test
# cases, statistics). The service screen (/chat) is for everyone. Closed unless one of:
#  - EILAF_STAFF_TOKEN: a shared secret, exchanged once at /staff/login (POST) for a
#    signed cookie that expires after 8 hours;
#  - EILAF_STAFF_EMAILS plus EILAF_CF_ACCESS_TEAM_DOMAIN and EILAF_CF_ACCESS_AUD: the
#    Cloudflare Access login, verified from its signed token;
#  - EILAF_STAFF_EMAILS plus EILAF_TRUST_ACCESS_HEADER=1: the unsigned e-mail header, outside
#    prod only (it cannot prove who sent it; a bad signed token next to it is never accepted);
#  - EILAF_STAFF_OPEN=1: open to everyone, for a developer's machine (refused in prod).
STAFF_TOKEN = os.environ.get("EILAF_STAFF_TOKEN", "")
STAFF_EMAILS = frozenset(
    e.strip().lower()
    for e in os.environ.get("EILAF_STAFF_EMAILS", "").split(",")
    if e.strip()
)
CF_ACCESS_TEAM_DOMAIN = (
    os.environ.get("EILAF_CF_ACCESS_TEAM_DOMAIN", "")
    .strip()
    .removeprefix("https://")
    .strip("/")
)
CF_ACCESS_AUD = os.environ.get("EILAF_CF_ACCESS_AUD", "").strip()
TRUST_ACCESS_HEADER = os.environ.get("EILAF_TRUST_ACCESS_HEADER", "0") == "1"
STAFF_OPEN = os.environ.get("EILAF_STAFF_OPEN", "0") == "1"
# Everything the server keeps (conversations, reports, logs, tester feedback) is
# deleted at most this many days after it was created; 0 turns the purge off. See
# app/whatsapp/retention.py. An S3 store is pruned by a lifecycle rule instead.
RETENTION_DAYS = int(os.environ.get("EILAF_RETENTION_DAYS", 90))
# Keep the tester-curated test cases (they feed the evaluation set) past the
# retention window. Off: cases are deleted like everything else.
RETENTION_KEEP_CASES = os.environ.get("EILAF_RETENTION_KEEP_CASES", "") == "1"
# Where dev-mode log chunks go, under the same prefix as the conversations they
# explain — so one bucket prefix, and one IAM statement, covers everything.
LOG_PREFIX = os.environ.get("EILAF_LOG_PREFIX", "logs")


# --- returning users ---------------------------------------------------------
# Recognising someone who has written before (see ``app/whatsapp/users``). The
# salt keys each record by HMAC(salt, wa_id) rather than by the phone number;
# it is a secret, and empty turns the feature off. Rotating it forgets everyone.
USER_SALT = os.environ.get("EILAF_USER_SALT", "")
# Keep each conversation's working state on disk (see app/whatsapp/sessions.py) so
# a restart does not make the bot forget it. Off by default: it stores what users
# asked for up to SESSION_TTL. Needs USER_SALT, which keys it.
PERSIST_SESSIONS = os.environ.get("EILAF_PERSIST_SESSIONS", "") == "1"
SESSION_DB = os.environ.get("EILAF_SESSION_DB", "") or str(
    Path(__file__).resolve().parents[2] / "data" / "users" / "sessions.sqlite"
)
USER_DB = os.environ.get("EILAF_USER_DB", "") or str(
    Path(__file__).resolve().parents[2] / "data" / "users" / "users.sqlite"
)


def require(name: str, value: str) -> str:
    """Return ``value`` or raise if it's empty — a clear miss-config message."""
    if not value:
        raise RuntimeError(
            f"{name} is not set — add it to .env (.env.example says where to get it)"
        )
    return value


# Where each required setting comes from, for the boot check's message. The
# full story for every variable is in .env.example; this is enough to act on.
_REQUIRED_WHERE = {
    "WHATSAPP_ACCESS_TOKEN": (
        "Meta app dashboard > WhatsApp > API Setup > access token "
        "(a system-user token for anything that must outlive 24h)"
    ),
    "WHATSAPP_PHONE_NUMBER_ID": "Meta app dashboard > WhatsApp > API Setup > Phone number ID",
    "WHATSAPP_VERIFY_TOKEN": (
        "any string you invent; paste the same one into Meta's webhook config"
    ),
}


def corpus_files() -> list[Path]:
    """The documents the pipeline would load, without loading them."""
    # Imported here: the pipeline module pulls in the model stack, which a
    # config import must not.
    from chatbot.rag.pipeline.pipeline import DEFAULT_STATIC_DIR

    return [
        path
        for pattern in ("*.json", "*.docx", "*.pdf", "*.txt")
        for path in Path(DEFAULT_STATIC_DIR).glob(pattern)
    ]


def _translator_problems() -> list[str]:
    """What stops the configured query translator from loading, if anything."""
    if not TRANSLATOR:
        return []
    if TRANSLATOR not in TRANSLATORS:
        return [
            f"EILAF_TRANSLATOR={TRANSLATOR!r} is not a translator — use one of "
            + ", ".join(TRANSLATORS)
            + ", or leave it blank"
        ]
    if TRANSLATOR == "nllb":
        if not TRANSLATOR_MODEL:
            return [
                "EILAF_TRANSLATOR_MODEL is not set, and EILAF_TRANSLATOR=nllb — "
                "point it at the converted CTranslate2 model directory"
            ]
        if not Path(TRANSLATOR_MODEL).is_dir():
            return [
                f"EILAF_TRANSLATOR_MODEL={TRANSLATOR_MODEL!r} is not a directory "
                "(EILAF_TRANSLATOR=nllb needs the converted model on disk)"
            ]
    if TRANSLATOR == "llm" and not (TRANSLATOR_URL and TRANSLATOR_MODEL):
        return [
            "EILAF_TRANSLATOR=llm needs both EILAF_TRANSLATOR_URL and "
            "EILAF_TRANSLATOR_MODEL"
        ]
    return []


def wiring_problems() -> list[str]:
    """Everything that stops the bot from answering, each with its fix.

    All of it is checked, not just the first miss, so one boot names every gap
    instead of one per restart.
    """
    problems: list[str] = []
    unknown = sorted(set(CHANNELS) - set(KNOWN_CHANNELS))
    if unknown or not CHANNELS:
        problems.append(
            f"EILAF_CHANNELS={','.join(sorted(CHANNELS)) or '(empty)'!r} names no "
            f"usable channel ({', '.join(unknown) or 'none given'}) — use any of "
            + ", ".join(KNOWN_CHANNELS)
        )
    if PERSIST_SESSIONS and not USER_SALT:
        problems.append(
            "EILAF_PERSIST_SESSIONS=1 needs EILAF_USER_SALT — the stored sessions "
            "are keyed by the salted hash, never by the phone number"
        )
    if "meta" in CHANNELS:
        values = {
            "WHATSAPP_ACCESS_TOKEN": ACCESS_TOKEN,
            "WHATSAPP_PHONE_NUMBER_ID": PHONE_NUMBER_ID,
            "WHATSAPP_VERIFY_TOKEN": VERIFY_TOKEN,
        }
        problems += [
            f"{name} is not set — {_REQUIRED_WHERE[name]}"
            for name, value in values.items()
            if not value
        ]
    if "twilio" in CHANNELS:
        twilio_values = {
            "TWILIO_ACCOUNT_SID": (
                TWILIO_ACCOUNT_SID,
                "Twilio Console > Account info > Account SID",
            ),
            "TWILIO_AUTH_TOKEN": (
                TWILIO_AUTH_TOKEN,
                "Twilio Console > Account info > Auth token (also signs webhooks)",
            ),
            "TWILIO_WHATSAPP_FROM": (
                TWILIO_WHATSAPP_FROM,
                "the sending number as whatsapp:+E164, e.g. the sandbox number",
            ),
            "EILAF_PUBLIC_URL": (
                PUBLIC_URL,
                "the https origin Twilio calls, e.g. https://bot.example.org "
                "(needed to verify Twilio's signature behind a tunnel)",
            ),
        }
        problems += [
            f"{name} is not set, and the twilio channel is on — {where}"
            for name, (value, where) in twilio_values.items()
            if not value
        ]
        if TWILIO_WHATSAPP_FROM and not TWILIO_WHATSAPP_FROM.startswith("whatsapp:"):
            problems.append(
                "TWILIO_WHATSAPP_FROM must start with 'whatsapp:' "
                f"(got {TWILIO_WHATSAPP_FROM!r})"
            )
    if GENERATOR not in ENGINE_KEYS:
        problems.append(
            f"EILAF_GENERATOR={GENERATOR!r} is not an engine — use one of "
            + ", ".join(ENGINE_KEYS)
        )
    else:
        keys = ENGINE_KEYS[GENERATOR]
        if keys and not any(os.environ.get(key, "") for key in keys):
            problems.append(
                f"{keys[0]} is not set, and the answer engine is {GENERATOR!r} "
                "(EILAF_GENERATOR) — set the key, or pick another engine"
            )
    problems.extend(_translator_problems())
    if IS_PROD:
        if STAFF_OPEN:
            problems.append(
                "EILAF_STAFF_OPEN=1 is for a developer's machine; unset it when EILAF_ENV=prod"
            )
        if "web" in CHANNELS:
            email_login = bool(STAFF_EMAILS) and bool(
                CF_ACCESS_TEAM_DOMAIN and CF_ACCESS_AUD
            )  # the unsigned header does not count in prod
            if not (STAFF_TOKEN or email_login):
                problems.append(
                    "no way in to the staff screen is configured, and EILAF_ENV=prod — set EILAF_STAFF_TOKEN, or "
                    "EILAF_STAFF_EMAILS with EILAF_CF_ACCESS_TEAM_DOMAIN and EILAF_CF_ACCESS_AUD "
                    "(EILAF_TRUST_ACCESS_HEADER is ignored in prod: the header cannot prove who sent it)"
                )
            missing = [
                lang
                for lang in ("he", "ar", "en")
                if not SUPPORT_TEXT.get(lang, "").strip()
            ]
            if missing:
                problems.append(
                    f"EILAF_SUPPORT_{'/'.join(m.upper() for m in missing)} is empty, and EILAF_ENV=prod — the screen "
                    "offers every language, and a person who cannot be answered has nowhere to turn: give the "
                    "contact line for human help in each"
                )
        # ``server._verify_signature`` skips the App-Secret HMAC when the secret
        # is empty: convenient offline, an *open webhook* on a public host —
        # anyone who finds the URL could drive the pipeline and send messages as
        # us. A botched secret refresh must crash-loop visibly (compose restarts
        # it) rather than serve traffic unauthenticated.
        if "meta" in CHANNELS and not APP_SECRET:
            problems.append(
                "WHATSAPP_APP_SECRET is not set, and EILAF_ENV=prod — Meta app "
                "dashboard > App settings > Basic > App secret"
            )
        # Without a bucket the report store falls back to a directory *inside
        # the container*, which every `docker compose up --force-recreate`
        # deletes — losing reports the user was told we had kept, while the
        # save itself reports success.
        if not REPORT_BUCKET:
            problems.append(
                "EILAF_REPORT_BUCKET is not set, and EILAF_ENV=prod — reports "
                "would land inside the container and die with it"
            )
    if not corpus_files():
        from chatbot.rag.pipeline.pipeline import DEFAULT_STATIC_DIR

        problems.append(
            f"the corpus is empty ({DEFAULT_STATIC_DIR} has no documents), so "
            "every answer would be blank — run ./scripts/curate_data.sh, or set "
            "EILAF_CORPUS_S3_URI to pull it at boot"
        )
    # Inside a container there is never a file here (compose injects the values,
    # and itself refuses to start without the repo-root .env), so the hint
    # would only mislead there.
    if problems and not ENV_FILE.exists() and not Path("/.dockerenv").exists():
        problems.append(
            f"no .env at {ENV_FILE} — copy .env.example to .env and fill it in"
        )
    return problems


def check_wiring() -> None:
    """Refuse to boot on a gap :func:`wiring_problems` finds, listing them all."""
    problems = wiring_problems()
    if problems:
        raise RuntimeError("the bot is not wired up:\n  - " + "\n  - ".join(problems))


def graph_url() -> str:
    """The Cloud API send-message endpoint for the configured phone number."""
    pid = require("WHATSAPP_PHONE_NUMBER_ID", PHONE_NUMBER_ID)
    return f"https://graph.facebook.com/{GRAPH_API_VERSION}/{pid}/messages"
