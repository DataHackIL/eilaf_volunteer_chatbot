# WhatsApp chatbot — setup & run guide

This is the WhatsApp front-end for the Eilaf RAG pipeline. It runs a webhook
server that answers users as a multi-turn WhatsApp chat:

> question → answer (language auto-detected; event details optional, on request)

The language is guessed from the script of the user's first message (Hebrew,
Arabic, or English; Hebrew when there is no signal), so there is no language menu
to get through — the opening message is kept and prepended to the question. A
wrong guess is corrected with the two buttons on the welcome message, or by
typing `שפה` / `لغة` / `language` at any point.

A question is answered on the turn it arrives. Every answer carries an **Add
details** button: tapping it asks for a few words about the event and re-answers
the same question with that as the retrieval anchor. Setting
`WHATSAPP_COLLECT_FACTS=1` restores the older flow, which asked for the event
description, gender and age *before* answering — off by default because the
corpus carries almost no age/gender/locality tags, so those answers changed
nothing and only delayed the reply.

This guide takes you from a Meta developer account to a working bot on your own
machine, exposed to Meta through a tunnel. No paid hosting required.

---

## 0. How it fits together (read this first)

Your server never talks to the user's phone directly — everything goes through
Meta, in **two directions**:

```
  ① inbound   user's WhatsApp → Meta servers → HTTP POST → YOUR server (webhook)
  ② outbound  YOUR server → HTTP POST (Cloud API) → Meta servers → user's WhatsApp
```

Outbound (②) is a normal call from your machine and needs nothing special.
Inbound (①) is the catch: Meta must **call into your machine**, but a laptop on
home/office wifi has no public address. A **tunnel** (Cloudflare) gives your
local server a public HTTPS URL so Meta can reach it. The Cloud API is
webhook-only — there is no "poll for new messages" alternative.

---

## 1. Create the Meta app and get the credentials

You need four values, all injected via the repo-root `.env` (never committed):

| `.env` key                   | What it is                                  |
|------------------------------|---------------------------------------------|
| `WHATSAPP_ACCESS_TOKEN`      | The API token (the "API key")               |
| `WHATSAPP_PHONE_NUMBER_ID`   | The sending phone number's id               |
| `WHATSAPP_VERIFY_TOKEN`      | A string **you invent** (webhook handshake) |
| `WHATSAPP_APP_SECRET`        | App Secret (validates incoming webhooks)    |
| `WHATSAPP_APP_ID`            | App ID — *optional*, see below              |
| `WHATSAPP_COLLECT_FACTS`     | `1` restores the pre-answer fact questions  |

`WHATSAPP_APP_ID` is not a secret and nothing needs it to run. Set it and the
boot-time check and `scripts/deploy.sh` can report **how long the access token
has left** (it is the `<id>|<secret>` app access token that Meta's `debug_token`
requires); leave it unset and they can still tell you whether the token works,
just not for how long.

### 1.1 Create the app
1. Go to <https://developers.facebook.com> → **My Apps** → **Create App**.
2. Choose app type **Business**. Name it, finish creation.
3. On the app dashboard, find **WhatsApp** and click **Set up**. This creates a
   test **WhatsApp Business Account**, a **test phone number**, and a temporary
   access token.

### 1.2 Phone Number ID + a first token
On **WhatsApp → API Setup** (or *Getting Started*):
- Copy **Phone number ID** → `WHATSAPP_PHONE_NUMBER_ID`.
- Copy the **Temporary access token** (valid ~24h) → `WHATSAPP_ACCESS_TOKEN`.
  Fine for first tests; §1.4 makes it long-lived.

### 1.3 App Secret
**App → Settings → Basic → App Secret → Show** → `WHATSAPP_APP_SECRET`.
Used to validate the `X-Hub-Signature-256` header so only Meta can post to your
webhook.

### 1.4 A long-lived access token (do this once the temp token expires)
The temp token dies in 24h. For something that keeps working:
1. **business.facebook.com → Business Settings → Users → System Users**.
2. **Add** a system user (role *Admin* or *Employee*).
3. **Add Assets** → assign your app with full control.
4. **Generate new token** → pick the app → select scopes
   **`whatsapp_business_messaging`** and **`whatsapp_business_management`** →
   generate. Copy it → `WHATSAPP_ACCESS_TOKEN`. (System-user tokens can be made
   non-expiring.)

### 1.5 Add a test recipient
In **test mode you can only message numbers you register.** On
**WhatsApp → API Setup**, under *To*, **Add recipient phone number** and confirm
the code sent to that phone. Use that phone to chat with the bot.

> Going public (messaging anyone) later requires adding a **real** business
> phone number and completing Meta **business verification** — out of scope for
> this interim setup.

### 1.6 Fill in `.env`
From the repo root:

```bash
cp .env.example .env
```

and fill in its **REQUIRED** block: the values from 1.2–1.3, a verify token you
make up, and a `GEMINI_API_KEY`. Every other setting is listed there too, with
what it does and where to get it. The server checks the required ones at boot
and names every missing one, so a gap fails loudly instead of answering nothing.

---

## 2. Start the server + tunnel (Docker, one command)

From the repo root:

```bash
cd app/whatsapp
docker compose up --build
```

This starts two containers:
- **chatbot** — the webhook server on port 8000 (loads the e5 model on first
  boot into a cache volume; later boots are fast).
- **tunnel** — a Cloudflare tunnel giving a public HTTPS URL.

Grab the public URL from the tunnel logs:

```bash
docker compose logs tunnel | grep trycloudflare
# → https://something-random.trycloudflare.com
```

> **Notes**
> - The **first** boot downloads the e5 weights (needs network, slower); after
>   that they're cached in the `hf-cache` volume.
> - Your machine and the stack must stay running to receive messages.
> - The free `trycloudflare.com` URL **changes each run**. For a URL that
>   survives restarts (register the webhook once), create a **named tunnel** in
>   the Cloudflare dashboard and put its token in `.env` as `TUNNEL_TOKEN` — see
>   "Getting a stable public URL" below.

### Rebuilding the corpus at boot (`SKIP_DATA_CURATION`)

The container's entrypoint can rebuild the corpus — scrape → enrich → embed, via
`scripts/curate_data.sh` — *before* uvicorn binds, so the webhook is never up
while answering from a corpus that is still being written. It is **off by
default** (`SKIP_DATA_CURATION=1` in `docker-compose.yml`): curation writes to
the bind-mounted `data/static/`, and an image built before a chunking or
embedder change would rewrite the host's corpus and embedding cache with its own
older idea of them. Turn it on deliberately, on a freshly built image:

```bash
SKIP_DATA_CURATION=0 docker compose up --build
```

Set it in the **shell**, as above (or in `app/whatsapp/.env`, which compose
interpolates) — not in the repo-root `.env`, which the `environment:` block
overrides.

Expect a long first boot: the enrichment pass is unbudgeted by default, so cap
it with `ENRICH_LIMIT=500` and run it again later — nothing is lost between
runs. `ENRICH_PROVIDER` (default `gemini`) and the `CURATE_*` variables from the
README's curation table all pass straight through. A failed stage is logged
loudly and the server starts anyway on the existing corpus; `CURATE_STRICT=1`
makes it fatal instead.

`EILAF_STATIC_DIR` moves the whole store off `/app/data/static` (an EC2 volume,
or S3 via a mount) — see the README section of the same name.

### Pulling the corpus from S3 at boot (`EILAF_CORPUS_S3_URI`)

The corpus is kept in S3 under `s3://eilaf-dev-chatbot-logs/model/data/`
(`raw/`, `enriched/`, `.embeddings/`). Set this in the repo-root `.env` and the
entrypoint pulls it into the store before curation and before the server:

```bash
EILAF_CORPUS_S3_URI=s3://eilaf-dev-chatbot-logs/model/data/
```

It is a **no-op when the copy on disk already matches**: files are compared by
content (size, then the S3 ETag), not by timestamp. It only downloads by default — a local
file the bucket lacks is kept. Set `EILAF_CORPUS_MIRROR=1` to make the copy match
the bucket exactly (a document removed from S3 is deleted here at boot; the
`.embeddings/` cache is never touched, and a mirror that would delete more than
half the files refuses unless run with `--force`). The corpus is loaded once at
boot, so after an update restart the chatbot container. A failed pull is logged and the server starts on
the corpus as mounted. The region falls back to `EILAF_REPORT_REGION`
(`EILAF_CORPUS_REGION` overrides it); the instance role needs `s3:GetObject` on
`model/*` and `s3:ListBucket` on the bucket.

With it set, `scripts/deploy.sh` stops rsyncing `data/static` — S3 is the
source of truth, so push corpus changes there from the dev machine:

```bash
AWS_PROFILE=eilaf aws s3 sync data/static s3://eilaf-dev-chatbot-logs/model/data/ \
  --exclude "__init__.py" --exclude "*__pycache__*" --region eu-north-1
```

Boot-time curation (`SKIP_DATA_CURATION=0`) runs *after* the pull and does not
upload what it builds; sync that back by hand if it should outlive the box.

### Deployment mode (`EILAF_ENV`)

Three values: unset (local/offline, nothing tightened and nothing kept), `prod`,
and `dev`. The value is normalised, so `DEV` and `Prod` work as written.

#### Production mode (`EILAF_ENV=prod`)

`WHATSAPP_APP_SECRET` is what stops anyone but Meta posting to your webhook, and
the check is *skipped* when the secret is empty — fine offline, an open webhook
on a public host. Set `EILAF_ENV=prod` on anything internet-reachable and the
secret becomes mandatory: the server refuses to boot without it, before it
serves anything, so a missing or botched secret crash-loops the container
visibly instead of quietly serving unauthenticated traffic.

```bash
EILAF_ENV=prod docker compose up -d
```

Leave it unset locally — nothing changes and the offline flow keeps working.

`EILAF_ENV=prod` also makes `EILAF_REPORT_BUCKET` mandatory — see the next
section for why.

> Rotating the secret takes a container **recreate**, not a restart:
> `config.py` reads the environment once at import, and `docker compose restart`
> reuses the old container's environment. Use
> `docker compose up -d --force-recreate chatbot`.

#### Dev mode (`EILAF_ENV=dev`)

The test deployment. Two things happen that happen nowhere else:

* **Every conversation is saved**, with no report phrase and no Approve button,
  to `chats/` in the store. It is re-saved after each turn onto the same path,
  so the copy is current even if the process is killed mid-conversation, and a
  conversation leaves at most one object behind.
* **The service's own log is saved**, in chunks, to `logs/`. Container logs
  otherwise go with the container on the next `--force-recreate`.

The user is told, first thing, before they have typed anything — the welcome
message leads with a notice in their language saying the conversation is kept.
Tapping a language button repeats it in the language they chose, since not
being able to read the welcome is the usual reason to tap one.

```bash
EILAF_ENV=dev docker compose up -d --force-recreate   # locally
./scripts/deploy.sh --env dev 16.171.9.191            # on the box
```

`deploy.sh` defaults to `--env prod`; `--env dev` prints what it is about to do
and pauses before starting. It also excludes `data/reports/` from its rsync,
which uses `--delete-after` — without that exclusion a deploy would delete every
conversation captured on the host, since none of them has a local counterpart.

Two warnings, and they are not boilerplate:

> **This is not a mode to point real traffic at.** People reach this bot after a
> violent event. A notice is only informed consent if whoever set `EILAF_ENV`
> intended it to be read — outside dev mode, nothing is kept without the report
> flow's explicit Approve.

> **The logs are not redacted.** `server` logs the sender's `wa_id` — their
> phone number — when a turn fails, so unlike the conversation documents, which
> never contain it, `logs/` can. That is the trade dev mode makes; `chats/` and
> `reports/` stay clean either way.

Without `EILAF_REPORT_BUCKET` this still works and writes to `data/reports/`,
which is bind-mounted on the host — so the capture survives a deploy and can be
pulled off with `scp`/`rsync`. That is the stopgap until the bucket is wired up,
not the destination.

### Reported conversations (`EILAF_REPORT_BUCKET`)

A user can ask us to keep their conversation: they type the report phrase
(`report` / `דיווח` / `تبليغ`, named in the welcome message), read what that
means, and tap **Approve**. Only then is a JSON snapshot written — with an
optional reason and optional contact details, each offered with a Skip button.

What is stored is the conversation as it stood when the phrase arrived. It
carries **no `wa_id`**: on WhatsApp that is the user's phone number, and the
consent message promises it is not saved. The only contact in the file is the
one the user typed themselves.

| Variable | Default | What it does |
|---|---|---|
| `EILAF_REPORT_BUCKET` | *(empty)* | S3 bucket. Empty → the local store below. **Mandatory under `EILAF_ENV=prod`.** |
| `EILAF_REPORT_PREFIX` | `conversations/` | Key prefix inside the bucket. |
| `EILAF_REPORT_REGION` | *(empty)* | **Set it.** Empty does *not* mean "use the instance's region" — boto3 lands on `us-east-1`. See below. |
| `EILAF_REPORT_DIR` | `data/reports` | Local fallback directory. Dev and tests only. |
| `EILAF_LOG_PREFIX` | `logs` | Folder for dev-mode log chunks, under the prefix above. |

Everything sits under one prefix, in three folders — so one IAM statement
covers the lot:

```
conversations/reports/YYYY/MM/DD/<epoch>-<id>.json   reported conversations
conversations/chats/YYYY/MM/DD/<epoch>-<id>.json     every conversation (dev mode only)
conversations/logs/YYYY/MM/DD/<run>-<nnnnn>.log      the service log (dev mode only)
```

The bucket in use is **`eilaf-dev-chatbot-logs`** (`eu-north-1`, the same region
as the EC2 instance). Set the region explicitly anyway:

```bash
EILAF_REPORT_BUCKET=eilaf-dev-chatbot-logs
```

> `EILAF_REPORT_REGION` is **not** optional on the instance, despite the bucket
> and the box sharing a region. Measured on the box 2026-09-16: with it empty,
> boto3 inside the container resolved **`us-east-1`**. botocore does not consult
> instance metadata for the region by default, and S3 falls back to `us-east-1`
> when nothing else supplies one. Credentials still resolve from the instance
> role — it is only the region that is wrong, and against a bucket in another
> region that surfaces as `PermanentRedirect` or `AuthorizationHeaderMalformed`,
> neither of which points at the real cause.

**Nothing needs to be set up to run locally.** With no bucket, reports are
written to `data/reports/YYYY/MM/DD/` (gitignored) and the whole flow works
offline. The bucket only becomes necessary on a deployed host — and the compose
default is deliberately empty, so a dev run never uploads by accident.

Why it is mandatory in prod: without one, the fallback writes *inside the
container*, which the next `docker compose up --force-recreate` deletes. The
save reports success, the user is told their report was kept, and it is gone —
so the server refuses to boot instead, like the app secret.

**Bucket checklist** — worth confirming on `eilaf-dev-chatbot-logs`, since these
are conversations with victims of violence:

1. Block all public access, and leave default SSE-S3 encryption on. A lifecycle
   rule expiring objects after your retention period is worth adding now rather
   than once there are thousands.
2. Give the EC2 instance role exactly one permission, scoped to the prefix:

   ```json
   {
     "Version": "2012-10-17",
     "Statement": [{
       "Effect": "Allow",
       "Action": "s3:PutObject",
       "Resource": "arn:aws:s3:::eilaf-dev-chatbot-logs/conversations/*"
     }]
   }
   ```

   Write-only on purpose: the bot never needs to read a report back, so a
   compromised instance cannot enumerate what it has already sent. No AWS key
   goes in `.env` — boto3 takes the role from instance metadata.
3. Set `EILAF_REPORT_BUCKET` and recreate the container
   (`docker compose up -d --force-recreate chatbot` — `config.py` reads the
   environment once at import, so a plain `restart` keeps the old value).

### Returning users (`EILAF_USER_SALT`)

Off by default. With it set, the bot remembers that a number has written before,
and in which language. A returning user gets a short "welcome back" in that
language instead of the full welcome. Generate the salt once and keep it:

```bash
echo "EILAF_USER_SALT=$(python3 -c 'import secrets; print(secrets.token_hex(32))')" >> .env
```

Records are rows in a SQLite file, `data/users/users.sqlite` on the host
(bind-mounted, and kept out of `deploy.sh`'s rsync). Each row is keyed by
`HMAC-SHA256(salt, wa_id)`, never by the number itself, and holds only the
language and the first and last day seen. The salt is a secret: anyone holding
it can check whether a given number has written to the bot. Changing it makes
the bot forget everyone.

### Bedrock (the `bedrock` answer engine)

The Bedrock head generates answers with the same Claude model as the `claude`
engine, but on this AWS account — so it needs **no API key**, only the instance
role plus a region. Select it with `EILAF_GENERATOR=bedrock` in `.env`. Three
separate things gate it, and all three are easy to mistake for each other:

**1. Model access** — Bedrock console → *Model access* → enable the Anthropic
models. Per-account **and per-region**, and entirely separate from IAM: without
it `InvokeModel` fails under any policy.

**2. Discovery permissions**, to find out which models and inference-profile ids
the account is actually served. Neither action supports resource-level scoping,
so `"Resource": "*"` is correct here:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    { "Effect": "Allow",
      "Action": ["bedrock:ListFoundationModels", "bedrock:GetFoundationModel",
                 "bedrock:ListInferenceProfiles", "bedrock:GetInferenceProfile"],
      "Resource": "*" },
    { "Effect": "Allow",
      "Action": ["pricing:DescribeServices", "pricing:GetProducts"],
      "Resource": "*" }
  ]
}
```

Then read the authoritative ids — do not guess them:

```bash
aws bedrock list-inference-profiles --region <region> --output table
aws bedrock list-foundation-models --region <region> \
  --by-provider anthropic --by-inference-type ON_DEMAND --output table
```

**3. Invoke permissions** on the instance role (and on whatever principal you
use locally). Two ARN shapes bite here:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
    "Resource": [
      "arn:aws:bedrock:eu-north-1:<ACCOUNT_ID>:inference-profile/eu.anthropic.<MODEL>",
      "arn:aws:bedrock:eu-north-1::foundation-model/anthropic.<MODEL>",
      "arn:aws:bedrock:eu-central-1::foundation-model/anthropic.<MODEL>",
      "arn:aws:bedrock:eu-west-1::foundation-model/anthropic.<MODEL>",
      "arn:aws:bedrock:eu-west-3::foundation-model/anthropic.<MODEL>"
    ]
  }]
}
```

- `foundation-model` ARNs carry **no account id** — note the double colon; they
  are AWS-owned. `inference-profile` ARNs **do** carry it. Swapping the two is
  the usual cause of a policy that reads correctly and denies everything.
- A **cross-region inference profile** (`eu.anthropic.…`) needs invoke on the
  profile *and* on the underlying foundation model in **every region the profile
  routes to** — hence four regions for one EU profile. Omit them and the denial
  names a region that appears nowhere in your configuration.

Keep `<ACCOUNT_ID>` as a placeholder in this file: the repo is public, and unlike
the S3 ARNs above, these carry the account id.

**Region.** Set `EILAF_BEDROCK_REGION` (e.g. `eu-north-1`). It is independent of
`EILAF_REPORT_REGION` — the bucket and the model need not live together, and
`eu-north-1` has thinner Claude coverage than Frankfurt or Ireland, so the
listing above may point you elsewhere. There is deliberately **no default**:
botocore would silently fall back to `us-east-1`, which for conversations with
victims of violence means generating answers outside the EU while the config
says otherwise. Unset, the engine raises on first use and the others keep working.

**Containers need the metadata hop limit raised.** The app runs in Docker, so its
requests to the instance metadata service (where the role's credentials come from)
cross one extra network hop, and IMDSv2's default limit of 1 drops them: the symptom
is "Unable to locate credentials" although the role is attached. Once, per instance:

```bash
aws ec2 modify-instance-metadata-options --instance-id <ID> \
  --http-put-response-hop-limit 2 --http-tokens required --region <region>
```

**Check it from the box**, before and after any change to the role or the region:

```bash
docker compose exec chatbot python -m chatbot.rag.generator.bedrock
# region: eu-north-1 / model: eu.anthropic.claude-sonnet-5 / OK: Bedrock answered a 1-token request
```

On failure it says which of the usual causes it looks like (IAM or model access,
wrong model id for the region, throttling, no credentials). The server runs the
same one-token call at boot when `EILAF_GENERATOR=bedrock`: under `EILAF_ENV=prod`
a permission or model-id failure stops the start (a throttle only warns), so a
missing grant shows up in seconds rather than on the first user's message. The
derived id (`eu.anthropic.claude-sonnet-5`) is a default, not a promise: pin the
real one from `list-inference-profiles` in `EILAF_BEDROCK_MODEL`. Token counts,
the daily cap and cost estimates (`EILAF_PRICE_*_PER_MTOK`, use Bedrock's prices)
work the same as with the direct API. Calls time out after 60 s.

**Enrichment uses the same grant.** `python -m data.enrich --provider bedrock`
annotates the corpus with the same region, model id and IAM permissions as the
answer engine. Pin a cheaper model for it by prefixing that one run with
`EILAF_BEDROCK_MODEL=…`. Bedrock has no Batches API, so it sends one request per
segment. Run it on the box from a checkout of the repo:

```bash
python -m data.enrich --provider bedrock --dry-run          # what would be sent
python -m data.enrich --provider bedrock --limit 5          # first real calls: check the token read-out
python -m data.enrich --provider bedrock --checkpoint 200 --workers 8
```

`--checkpoint` rewrites each enriched file every 200 segments, so a crash late in
a 6k-segment law keeps what was already paid for. An access or model-id error
stops the run on its first call rather than deferring every segment.

### Getting a stable public URL (the tunnel problem)

The default quick tunnel hands you a random `trycloudflare.com` hostname that
changes **every time the tunnel container restarts** — including an unattended
reboot. This is the single most disruptive thing about the current setup: the
new URL is never registered with Meta, so the bot keeps receiving nothing while
the dashboard still reports a healthy webhook. It happened three times in one
day during the first live run.

**A named Cloudflare tunnel needs a domain.** The stable hostname comes from a
DNS zone you control (`bot.example.org`), so this only works once you or Eilaf
have a domain added to Cloudflare. With one:

1. Cloudflare dashboard → **Zero Trust → Networks → Tunnels → Create a tunnel**
2. Choose **Cloudflared**, name it, copy the **token**
3. Add a **Public hostname**: your subdomain → `http://chatbot:8000`
4. Put the token in the repo-root `.env` and recreate the tunnel:

```bash
TUNNEL_TOKEN=<token>                     # in .env
docker compose up -d --force-recreate tunnel
```

With a token the tunnel runs as that named tunnel; blank, it falls back to a
quick tunnel (see `app/whatsapp/tunnel.yml`). Register `https://<your
hostname>/webhook` with Meta once — it no longer changes. This needs a domain on
Cloudflare, not a paid plan.

**Without a domain**, a named tunnel cannot help, and the options are:

| Option | Stable hostname | Notes |
|---|---|---|
| Register a domain | `bot.yourdomain.org` | ~$10/yr; also unlocks the direct-HTTPS route below |
| ngrok | `<name>.ngrok-free.app` | free tier includes one static domain |
| Tailscale Funnel | `<host>.<tailnet>.ts.net` | free, valid cert, no domain needed |

**Or skip tunnels entirely.** Once the bot lives on EC2 with an Elastic IP and
you have a domain, point an A record at it and terminate TLS on the box (Caddy
with Let's Encrypt, DNS-01 so only 443 is open). Meta requires HTTPS with a
CA-signed certificate, so a bare IP is never enough — but note that a domain is
the prerequisite for *both* paths. If you are going to need one anyway, the
direct route removes a moving part rather than stabilising it.

### When the access token dies (it fails silently)

An expired or under-scoped access token is the nastiest failure mode here,
because nothing looks broken: Meta keeps delivering webhooks, the dashboard
still shows a healthy callback URL, the container stays up — and every reply
fails. You find out from a user, not a log.

Two checks make it loud:

- **At boot** — `server.py` probes the token before loading the model. It logs
  the days remaining, warns under a week, and under `EILAF_ENV=prod` *refuses to
  start* on a token Meta rejects. A network failure counts as "unknown", not
  "dead": a Graph API blip must not keep the bot down.
- **At deploy** — `scripts/deploy.sh` pre-flights the same probe and refuses to
  ship a token that cannot send. `--no-token-check` skips it for offline work.

The dashboard only ever issues 24-hour tokens. Exchange one for 60 days:

```bash
source .env
curl -s "https://graph.facebook.com/v21.0/oauth/access_token?grant_type=fb_exchange_token&client_id=$WHATSAPP_APP_ID&client_secret=$WHATSAPP_APP_SECRET&fb_exchange_token=<24H_TOKEN>"
```

> **Regenerate the token after changing app↔WABA wiring.** Meta snapshots which
> assets a token may write to when it is issued, so a token minted before you
> ran `POST /<waba-id>/subscribed_apps` keeps *reading* fine while every send
> fails with `(#131005) Access denied`. Eliminate that before chasing
> permissions or allow-lists.

### Deploying to a remote host (`scripts/deploy.sh`)

Everything above runs the stack on the machine you are sitting at.
`scripts/deploy.sh` does the same thing on an EC2 box over SSH:

```bash
./scripts/deploy.sh --bootstrap -i ~/.aws/eilaf-chatbot.pem 16.171.9.191   # first time
./scripts/deploy.sh -i ~/.aws/eilaf-chatbot.pem 16.171.9.191               # every time after
```

It pre-flights locally (all four `WHATSAPP_*` keys present, corpus non-empty),
rsyncs the working tree, brings the stack up with `EILAF_ENV=prod`, and prints
the tunnel URL for the Meta webhook config. `--help` lists the rest
(`-u ec2-user` for Amazon Linux, `--no-build`, `--skip-corpus`).

Two things it exists to get right:

- **`data/static/` is not in git.** `.gitignore` excludes the corpus `.json`
  files and `.embeddings/`, so a `git clone` on the instance yields a bot that
  answers from nothing. The script rsyncs the store (~47 MB) alongside the code
  — including the embedding cache, without which the first query re-encodes the
  whole corpus on the instance's CPU.
- **Code ships by rsync, not `git pull`.** The instance needs no GitHub
  credentials, and what runs is exactly your working tree — which also means a
  dirty tree deploys dirty. The script warns and continues.

> **Sizing.** The retrieval core loads `multilingual-e5-large`, whose weights
> are a single 2.1 GB file, so the steady-state footprint is ~3 GB. A 1 GB
> `t3.micro` cannot load the model at all; `t3.medium` (4 GB) is the realistic
> floor, with 30 GB of disk for the image, weights and corpus.

### Running without Docker (alternative)
```bash
python -m app.whatsapp.server          # uvicorn on :8000
cloudflared tunnel --url http://localhost:8000   # separate terminal
```

---

## 3. Register the webhook with Meta

1. **App → WhatsApp → Configuration → Webhook → Edit**.
2. **Callback URL**: your public URL + `/webhook`
   (e.g. `https://something-random.trycloudflare.com/webhook`).
3. **Verify token**: the exact string you put in `WHATSAPP_VERIFY_TOKEN`.
4. Click **Verify and save**. Meta calls `GET /webhook`; the server echoes the
   challenge and the save succeeds.
5. Under **Webhook fields**, **Subscribe** to **`messages`**.

---

## 4. Smoke test

1. **Verification (no Meta needed):**
   ```bash
   curl "http://localhost:8000/webhook?hub.mode=subscribe&hub.verify_token=$WHATSAPP_VERIFY_TOKEN&hub.challenge=123"
   # → 123
   ```
2. **Round trip:** from your registered test phone, send any message to the test
   number. You should get the **language menu** (עברית / العربية / English).
3. Tap a language, type a question, then Skip or fill each detail. You should get
   an answer in the language you chose, plus the sources, then a prompt to ask
   another question.
4. If generation fails (e.g. Gemini free-tier daily quota), you'll see an error
   message but the flow keeps working — retry later or switch the generator in
   `app/whatsapp/pipeline_singleton.py`.

---

## Troubleshooting

- **"Verify and save" fails** — `WHATSAPP_VERIFY_TOKEN` in `.env` must exactly
  match the dashboard value; the tunnel must be up and the URL must end in
  `/webhook`.
- **Messages don't arrive** — confirm you **subscribed to `messages`**, the
  container is running, and the tunnel URL in the dashboard is current (it
  changes on restart unless you use a named tunnel).
- **`WHATSAPP_* is not set`** — the container isn't seeing `.env`; ensure it
  exists at the repo root (compose reads `../../.env`).
- **403 on POST** — signature mismatch: `WHATSAPP_APP_SECRET` is wrong. Leaving
  it unset disables the check (dev only) — see *Production mode* below.
- **Container exits with `WHATSAPP_APP_SECRET is not set`** — working as
  intended: `EILAF_ENV=prod` is set and the secret didn't reach the container.
  Fix the secret rather than clearing `EILAF_ENV`.
- **Sender not a test recipient** — in test mode add the number under
  *API Setup → recipient phone number* first.

## Operations added for the test period

Retention (`EILAF_RETENTION_DAYS`, S3 lifecycle via `scripts/s3_retention.sh`), the spend cap and failure alert, `POST /admin/reload-corpus` (`EILAF_ADMIN_TOKEN`), `scripts/weekly_report.py` and `scripts/backup_feedback.py` are described in `app/channels/README.md` under *Operations*. Cloudflare Access must keep covering `/admin/*`, `/chat/*` and `/chat/review`; only `/webhook` and `/twilio/webhook` bypass it.

## Corpus currency, clarification and red team (new)

- `EILAF_STALE_DAYS`, `EILAF_DROP_EXPIRED`, `EILAF_FRESHNESS_CHECK_DAYS`, `EILAF_CLARIFY` are in `.env.example`.
- Create `freshness.json` next to the corpus (format in `app/channels/README.md`), then
  `python scripts/corpus_freshness.py` to see what is undated, and `--stamp` after each review.
- After the first deploy run `python scripts/red_team.py -o red_team.md` against the real model and read every REVIEW.
