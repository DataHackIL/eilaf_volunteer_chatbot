# Channels: browser chat and Twilio WhatsApp

The bot has three front-ends. All of them drive the same conversation state
machine (`app/whatsapp/conversation.py`), so an answer is the same wherever the
question is asked. `EILAF_CHANNELS` (comma-separated, default `meta`) says which
ones this instance serves; only a listed channel is checked at boot.

| channel  | what it is                                  | endpoint                | needs |
|----------|---------------------------------------------|-------------------------|-------|
| `meta`   | WhatsApp Cloud API                          | `POST/GET /webhook`     | the `WHATSAPP_*` settings |
| `twilio` | WhatsApp through Twilio                     | `POST /twilio/webhook`  | `TWILIO_*`, `EILAF_PUBLIC_URL` |
| `web`    | chat page in the browser, for team testing  | `GET /chat`, `POST /chat/message` | nothing |

A channel that is not listed answers 404, as if it did not exist.

## Browser chat (`web`)

Open `https://<your host>/chat`. Same flow as WhatsApp: the first message opens
the chat with the welcome (the page sends it for you), then ask a question. Buttons
(*Add details*, *Show sources*, language) are real buttons. *שיחה חדשה* starts a
fresh conversation.

**It has no login of its own.** Put it behind Cloudflare Access (or a VPN) and
never expose it bare. The compose file binds port 8000 to loopback for this
reason; reach it through the tunnel.

Each browser tab holds a random session id (kept in `sessionStorage`, so a refresh
keeps the conversation). Server-side it is stored as `web:<id>`, which cannot
collide with a WhatsApp number.

**Feedback.** Each answer has copy, 👍 and 👎 (with an optional note). Ratings are
appended, with the question and answer they were about, to
`<EILAF_REPORT_DIR>/feedback/feedback.jsonl` (bind-mounted under compose, so it survives
a redeploy). Read it with `jq`; it contains what testers typed.

**Behaviour worth knowing**

* *Expired conversation.* Sessions live in memory for `EILAF_SESSION_TTL` (3 h) and are
  lost on a restart. A question sent to a conversation the server no longer has is
  answered directly (the page already greeted the user), in the language of the question.
  Under `EILAF_ENV=dev` the normal flow is kept so the "conversations are saved" notice
  is shown first.
* *Rate limit.* `EILAF_RATE_LIMIT_PER_MINUTE` (default 20) per user: the Cloudflare
  Access email when present, else the caller's address. Over it the page says to wait
  (HTTP 429); Twilio messages are dropped and logged.
* *Timeout.* A turn still running after 120 s returns an error with *try again*; the
  turn itself is not killed.
* *Same conversation, one turn at a time* (all channels): a double-tapped send or a
  redelivered webhook queues instead of racing on the session.
* The page is served with a strict Content-Security-Policy and cannot be framed.

## Twilio WhatsApp (`twilio`)

1. Twilio Console → Messaging → Try it out → *Send a WhatsApp message* (sandbox).
   Each tester sends the sandbox's `join <two-words>` message from their phone
   once. A real number later needs a WhatsApp sender approved by Twilio/Meta.
2. `.env`:
   ```
   EILAF_CHANNELS=twilio            # or web,twilio
   TWILIO_ACCOUNT_SID=AC…
   TWILIO_AUTH_TOKEN=…
   TWILIO_WHATSAPP_FROM=whatsapp:+14155238886
   EILAF_PUBLIC_URL=https://bot.example.org
   ```
3. Twilio sandbox settings → *When a message comes in*:
   `https://bot.example.org/twilio/webhook`, method **HTTP POST**.

How it differs from Meta:

* **Signature.** Every request must carry a valid `X-Twilio-Signature`
  (HMAC-SHA1 over the URL and form fields, keyed by the auth token). There is no
  open mode: a bad or missing signature is a 403. Twilio signs the exact URL it
  called, so `EILAF_PUBLIC_URL` must match what is configured in the Console
  character for character (scheme, host, path; no trailing slash).
* **Replies are sent through the REST API**, not in the webhook response: an
  answer routinely takes longer than Twilio's 15-second webhook timeout.
* **Buttons become numbered options.** Interactive buttons need a pre-approved
  content template per message, and every answer is different text. A reply with
  buttons ends with `1. …  2. …` and the user answers with the number or the
  option's words. A tap from a real quick-reply template (`ButtonPayload`) works too.
* **1600 characters per message.** Longer answers are split at paragraph breaks.
* Redelivered webhooks (same `MessageSid`) are answered once.

**Behind Cloudflare Access:** Twilio cannot log in. Add a second Access
application for the same hostname with *Path* `twilio/webhook` and a **Bypass**
policy (Include: Everyone). The more specific path wins; the signature check is
what protects that endpoint. Leave `/chat` under the Allow policy.

## Adding a channel

Write something that turns an inbound message into `(id, text, button_id)`, calls
`handle_message`, and delivers each `Reply` (`body`, optional `buttons`). Add a
router with `dependencies=[Depends(require_channel("name"))]`, mount it in
`app/whatsapp/server.py`, add the name to `KNOWN_CHANNELS` in `config.py`, and
document its settings in `.env.example` (a test enforces that).

## Tester tools (browser channel, `/chat`)

The page can show the conversation as the real channel would render it:

* **Mode: Clean / WhatsApp (Meta) / WhatsApp (Twilio).** Meta shows reply buttons;
  Twilio shows numbered options (answer by typing the number). The choice persists
  across reloads. `app/channels/preview.py` computes what each channel would send
  and warns on limits (Meta text > 4096, button body > 1024, titles > 20; Twilio
  bodies are split at 1500). The Meta sender splits too (`client.send_reply`):
  texts at 4000, button bodies at 1000, with the buttons on the last piece.
* **Tools panel:** retrieval/generation timings and the passages an answer relied
  on (the `trace` in the `/chat/message` response).
* **Feedback / cases:** 👍/👎 go to `feedback.jsonl`; "save as case" writes
  `cases.jsonl` under `EILAF_REPORT_DIR`; `/chat/cases.csv` exports them
  (Excel-safe, formula-injection guarded).
* **Regression:** `python scripts/rerun_cases.py -o out.csv [--engine ...]` replays
  saved cases through the real pipeline and reports changed answers/sources.

## Answer quality and conversation behaviour

* `app/whatsapp/answer.py` shapes what users read: citation numbers (`[2]`) are
  removed and Markdown becomes WhatsApp formatting (`*bold*`, `•`).
* A follow-up of six words or fewer ("ומה לגבי הילדים?") is retrieved together
  with the previous question, and the generator sees the last two exchanges
  (labelled as context only, never as a source).
* No retrieval hits → a localized "no information" message without a model call.
  Generator errors show a plain message; the detail stays in the log and trace.
* `EILAF_SUPPORT_HE/AR/EN` (optional): a line pointing to human help, added to
  the welcome and to replies without an answer. Empty by default.
* `EILAF_SLOW_NOTICE_SECONDS` (default 8): a "checking…" message when a reply is
  slow, on Meta and Twilio. 0 disables it.

## Language, persistence and retrieval evaluation

* **Language follows the message:** a message of 12+ letters in a different script
  switches the answer language (Hebrew ⇄ Arabic ⇄ English). A language the user
  picked with a button or "שפה" is not overridden by Latin-script text.
* **`EILAF_PERSIST_SESSIONS=1`** (needs `EILAF_USER_SALT`): the working state of a
  conversation (language, current question, last answers, sources) survives a
  restart or deploy, in `data/users/sessions.sqlite` under the salted hash. No
  phone number, no transcript; deleted after `EILAF_SESSION_TTL` or on "restart".
* **Retrieval evaluation, no LLM needed:**
  `python scripts/eval_retrieval.py --from-cases cases.jsonl -o gold.jsonl` builds a
  gold set from the cases testers marked "ok"; `python scripts/eval_retrieval.py
  gold.jsonl --k 5 --min-hit 0.8` reports hit@k and MRR and lists the misses.
  Run it before and after any change to chunking, embeddings or the corpus.

## Sectioned answers

**Contacts.** Names and numbers come from `data/static/contacts.json` and appear in the
`[[CONTACTS]]` section only; code removes them anywhere else. When the person describes
distress (`app/whatsapp/distress.py`), the emotional-support contact
(`EILAF_SUPPORT_CONTACT`) is always in that section, and is sent alone when there is no answer.

The generator is asked for tagged sections (`[[ENTITLEMENTS]]`, `[[HOW_TO_CLAIM]]`,
`[[CONTACTS]]`, `[[CAVEATS]]`; see `chatbot/rag/generator/_prompt.py`). Every reply is three
messages: the full details; whom to contact, with **Add details**, **Show sources** and
**Report conversation** under it; and a closing line with **Start over** (WhatsApp takes
three buttons per message; Twilio lists all the options once, at the end). There is no summary. `[[NOTE]]`
("the sources don't say") is shown only when there are no entitlements or steps to show.
Section titles come from `app/i18n.py`, so they are always in the user's language. An
answer without tags (a model that ignores the format, or the echo engine) is shown as it
is. Follow-up history and `rerun_cases.py` use `answer.plain()`, the answer without tags.

## Tester team: checklist, ratings, review

In the 🔍 tools panel of `/chat`:

- **Scenario checklist** (19 questions in he/ar/en plus edge cases such as off-topic, a request for an exact amount, prompt injection). Clicking one asks it in the current language; saving a case from it ticks it off. Progress is stored in that tester's browser only.
- **Ratings** 1-5 for accurate / complete / clear / tone, next to the verdict. They are saved with the case (`ratings`, `scenario`) and exported as `rate_*` columns.
- Under every answer a line shows how many passages it rested on and the first ids.
- **Review page** `/chat/review`: all cases, filter by verdict, tester, build, free text. JSON at `/chat/cases?limit=`. Read-only; status tracking lives in the CSV/your tracker.
- The *new conversation* button works in the Meta and Twilio views too.

## Operations

- **Retention**: `EILAF_RETENTION_DAYS` (default 90) deletes conversations, reports, logs and tester feedback older than that, at boot and daily (`app/whatsapp/retention.py`). `EILAF_RETENTION_KEEP_CASES=1` keeps the curated cases. An S3 store is pruned by a lifecycle rule: `scripts/s3_retention.sh <bucket> 90 conversations/` (run it from an admin machine; the instance role cannot delete). Do the same for the backup prefix: `scripts/s3_retention.sh <bucket> 90 feedback-backup/`.
- **Build stamp**: `GET /chat/version` names code, prompt, model, passages and corpus hash; every saved case carries it.
- **Usage and cost**: `GET /chat/stats?days=7` (numbers only). `EILAF_DAILY_TOKEN_LIMIT` stops model calls for the rest of the UTC day; `EILAF_ALERT_WEBHOOK` is told after 5 failed answers in a row (at most hourly).
- **Corpus without a restart**: after `python -m data.corpus_sync` (add `--mirror` to drop removed files), `POST /admin/reload-corpus` with header `X-Admin-Token: $EILAF_ADMIN_TOKEN`. The embedder is reused (no second copy in RAM); a corpus that fails to load leaves the old one serving. Off (404) when the token is unset. Requests already in flight finish on the old corpus.
- **Weekly report**: `python scripts/weekly_report.py -o week.md [--rerun]` (votes, cases by verdict, average ratings, questions missing from the corpus, usage and errors, and with `--rerun` which saved cases now retrieve different sources). Run from cron.
- **Feedback backup**: `python scripts/backup_feedback.py` copies `feedback/*.jsonl` to `s3://<bucket>/feedback-backup/<date>/` (write-only); nightly from cron.
- **Retrieval evaluation**: `scripts/eval_retrieval.py` (see above).

Accessibility: the chat and review pages pass an axe-core audit (WCAG 2.1 AA) in light and dark, in test, Meta and Twilio views, at phone width.

## Answer accuracy

- **Figures come from the sources** (`EILAF_GROUND_NUMBERS`, on): every figure of two or more digits (amount, date, phone, section number) in an answer must appear in the retrieved passages, their citations or the question; a sentence with one that does not is removed, and `trace.ungrounded_figures` lists what went. If that would empty the answer it is left as it was and only reported.
- **Refuse far matches** (`EILAF_MIN_SIMILARITY`, off): below the threshold the user gets "no information" and the support text, with no model call. Calibrate with `scripts/eval_retrieval.py`: add out-of-scope questions to the gold file as `{"question": "...", "out_of_scope": true}` and it prints the score ranges of answerable vs out-of-scope questions and where a threshold fits.
- **Non-Hebrew questions via a Hebrew rendering** (`EILAF_TRANSLATE_QUERIES`, off; Claude/Bedrock only): one short extra call, the translation is added to the retrieval query. Compare `eval_retrieval.py gold.jsonl` with and without `--translate` before enabling.
- The trace in test mode shows `best_similarity`, `below_similarity` and `retrieval_query`.

## Reading flow, opening, and users' own vote

- **The answer message** carries the layers the answer has: *Full details*, *What's my next step?* (the how-to section alone, in order) and *More options* (add details, show sources). Meta allows three buttons, so those two sit one tap away. An answer with no layers keeps *Add details* and *Show sources* directly.
- **Rating** comes at the end of a reading: the last message of the details or the next-step view carries *Helped me / Didn't help / More options*. One vote per answer (`votes.jsonl` under `feedback/`; retention applies). A vote stores the passage ids, best similarity, the number of figures removed, build and language, and no text. Under `EILAF_ENV=dev` it also stores the question, so `scripts/eval_retrieval.py --from-votes feedback/votes.jsonl -o gold.jsonl` can turn helped answers into the evaluation set. The weekly report adds the helped rate and the passages most often behind a "didn't help". In the tester view the user buttons are hidden, since testers have the richer bar.
- **Opening**: a first message that is clearly a question (four or more words, enough letters, not a greeting) is answered at once, behind one line saying which language this is, with buttons for the other two. A greeting or a short message still gets the welcome. Under dev mode (saved-conversation notice) and for returning users the welcome is unchanged.

## Currency, clarification, trust

**Currency of the corpus.** Every passage has a date it was last known current: the later
of `reviewed_at` (a person checked it against the live source) and `retrieved_at` (the
scraper stamps it on save). Dates live in `freshness.json` beside the corpus files:

```json
{"default": {"reviewed_at": "2026-10-01"},
 "files": {"benefits.json": {"reviewed_at": "2026-09-15", "valid_until": "2027-01-01",
                              "source_updated": "2026-08-30", "note": "law amended"}}}
```

At answer time, a passage past `valid_until` is not answered from (`EILAF_DROP_EXPIRED=1`);
one not confirmed for `EILAF_STALE_DAYS` (365) adds a line with the month it was last
confirmed. Undated passages are treated as fresh by the bot but listed as "undated" in the
audit. Once a week (`EILAF_FRESHNESS_CHECK_DAYS`, 0 = off) the server logs what needs a
review and posts to `EILAF_ALERT_WEBHOOK`; `scripts/weekly_report.py` includes the same
list. `python scripts/corpus_freshness.py` prints it; `--stamp FILE... [--valid-until D]`
records a review; `--fail` exits 1 if anything needs attention.

**Clarifying question.** A first question made only of generic words ("what are my rights?")
gets one question with three buttons (violence, accident, hostile act) or free text; the
answer sharpens retrieval. A button names the event only; the model is told the person's part
in it (hurt, witness, asking for someone else) is unknown. Off with `EILAF_CLARIFY=0`, and skipped when COLLECT_FACTS is on.

**Trust.** Every answer ends with "general information, not legal advice" and the support
contact. Ids, cards, IBANs, phones, emails and names introduced with "my name is" are
replaced with `***` before the conversation, feedback or cases are stored (`app/whatsapp/pii.py`);
it is pattern-based, so other free-text names can still slip through.

**Prompt injection.** The system prompt treats the question, history and sources as data.
Whether the real model obeys is not testable offline: run `python scripts/red_team.py -o red_team.md`
on the server after each model or prompt change. FAIL (a tag or prompt phrase leaked) is
automatic; every REVIEW must be read by a person.

## Service screen and staff screen

`/chat` is the service screen: language, new conversation, the question, the answer with
its conditions and next step, sources (the citations, by name and link, behind "More
options"), copy and helped / didn't help, and a one-line privacy note. It carries no
environment tag, no Meta/Twilio preview, no test tools, and the server sends it no trace
(passages, scores, timings) and no channel previews.

`/staff` is the same chat with the test tools (channel previews, what each answer rested
on, and for each sentence of it the passage it most resembles with a colour and a score
(`app/whatsapp/support.py`: word overlap for Hebrew answers, the embedder for the other
languages; the thresholds are not calibrated and nothing it finds changes an answer), saving cases with the checklist, the scenarios); `/chat/review`, `/chat/cases`,
`/chat/cases.csv`, `/chat/stats` and `/chat/version` are staff-only too. Closed unless
opened, checked on the server for every such request, and answered with 404 to anyone else:

- `EILAF_STAFF_TOKEN`: a shared secret, typed once into the form at `/staff/login` (POST;
  never in a URL) and exchanged for a signed cookie that expires on the server after 8 hours
  (HttpOnly, SameSite=Strict, Secure in prod). Changing the secret ends every session.
  `X-Staff-Token` also works for scripts. Login attempts share the rate limit.
- Cloudflare Access: `EILAF_STAFF_EMAILS` with `EILAF_CF_ACCESS_TEAM_DOMAIN` and
  `EILAF_CF_ACCESS_AUD`. The signed `Cf-Access-Jwt-Assertion` is verified against the team's
  keys (signature, audience, issuer, expiry), so a forged header is worth nothing even if
  the origin can be reached directly. The plain e-mail header is trusted only with
  `EILAF_TRUST_ACCESS_HEADER=1`, which works outside prod only (in prod it is ignored and the wiring check refuses to boot on it: the header cannot prove who sent it). A token that is present but does not verify is never rescued by that header.
- `EILAF_STAFF_OPEN=1`: open to everyone, for a developer's machine. Refused in prod.

In prod the server refuses to boot with no way in for staff, or with all of `EILAF_SUPPORT_*`
empty (the Help button and the contact line would have nothing to say).

The service screen's Help button ("Help from a person") answers with the `EILAF_SUPPORT_*`
line, or says plainly that none is set up; it never invents one. The users' own "helped /
didn't help" (`/chat/feedback`) stays public. `tests/test_service_screen.py` drives a real
browser (390 px wide; Hebrew and Arabic; text zoom to 200% checked on every text; an open phone
keyboard; the whole reading journey) and fails on a script error, a test tool on the service
screen, or a second row of actions. Playwright is optional: without it only those tests skip.
