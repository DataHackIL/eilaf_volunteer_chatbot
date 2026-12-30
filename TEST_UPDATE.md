# staff-auth2 test update

Only tests and this report were changed; application code and dependencies are unchanged.

## Changes

- Added tests/test_staff_auth.py: 35 parameterized cases, importing the actual authentication module without the RAG stack or browser dependency.
- Covered exact session expiry, secret rotation, malformed cookies, production/development unsigned-header fallback, Fetch Metadata and Origin handling, per-peer/global throttle limits and window reset, concurrent failure recording, JWKS failure/recovery, concurrent refresh, and real RSA-signed key rotation against a simulated JWKS service.
- Updated tests/test_service_screen.py to reset the login throttle and every JWKS cache field per test. The Access fixture now replaces the full cache, including `tried`; previously its partial reset could suppress the next test's first fetch.
- Added 5 API cases for rejected cross-origin login/logout and copied-cookie behavior after logout/secret rotation, plus a browser logout regression.

## Executed here

Python 3.12, targeted local dependencies; not the project's locked production environment:

```sh
python -m pytest -q -p no:cacheprovider \
  tests/test_staff_auth.py tests/test_documents.py \
  tests/test_chunk_splitting.py tests/test_language_detection.py \
  tests/test_track_filter.py tests/test_env_example.py
```

Result: **82 passed, 3 xfailed** (32 new passing auth cases + 50 existing passing cases).


The three strict xfails represent observed defects, not skipped verification:

1. `Origin: //example.org` is accepted for `Host: example.org`.
2. `Origin: ftp://example.org` is accepted for the same host.
3. `Origin: https://[` raises ValueError instead of returning False.

These exercise the fallback when Sec-Fetch-Site is absent. They demonstrate input-validation defects; they do not establish a browser-exploitable CSRF attack. Application fixes are outside this test-only change. `strict=True` makes an unexpected pass fail until the marker is removed following a fix.

To reproduce the failures without expected-failure handling:

```sh
python -m pytest -q tests/test_staff_auth.py --runxfail \
  -k 'non_web_origins or malformed_origin'
```

Observed: **3 failed, 32 deselected**.

## Not executed here

Collecting tests/test_service_screen.py is blocked by the missing sentence_transformers dependency imported by the RAG pipeline. The 5 new API cases and 1 new browser case have therefore NOT been executed. No fake RAG imports were installed to claim that these passed. Run that module in the project's complete environment with Playwright and Chromium installed.

The full suite, live Cloudflare, live language model and physical-phone keyboard were not validated. The user's previously reported 575 passes are not independently confirmed. The concurrent throttle test checks preservation of failure records, not atomic admission across the separate wait()/failed() calls, distributed workers, or trusted-proxy configuration.

## Follow-up

All three xfail defects (scheme-less origin, non-HTTP scheme, malformed Origin) were fixed in `same_origin`; markers removed. Full suite: 623 passed, 3 skipped.

Same_origin now also requires a bare origin and, when EILAF_PUBLIC_URL is set, an exact scheme/host/port match to it.

## End-to-end pass (2026-10-31)

Fixes from a full journey run (browser, Meta and Twilio webhooks, random walk): see the delivery notes. Full suite: 655 passed, 3 skipped.
