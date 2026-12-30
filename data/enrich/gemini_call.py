"""One Gemini request with the free tier's quota handling: rotate, back off, drop dead models.

Shared by every bulk job that talks to Gemini's free API (segment enrichment,
contact extraction). Each free-tier model has its own per-day quota, so a 429 or
503 moves on to the next model in the rotation (sticky: later requests start on
the model that last worked). Only when every model refuses in one pass does it
back off and try the whole rotation again. A 404 means Google retired the name, so
it leaves the rotation for the rest of the run. Any other error defers the request
(``None``) rather than raising, so a bulk run keeps going and retries it next time.

``google-genai`` is imported lazily: importing this module needs neither the SDK
nor a key.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

# Primary first. Google retires these faster than this repo gets touched: re-check
# against ``client.models.list()`` if a run starts reporting dropped models.
ROTATION_MODELS = (
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
)
MAX_RETRIES = 5
BACKOFF_SECONDS = 20
# Worth trying another model for: the quota is per model, and an overloaded tier
# usually has a healthy sibling.
ROTATE_CODES = (429, 503)
# Per request. A big structured reply takes a minute or two; a stalled one never ends.
TIMEOUT_SECONDS = 180


class GeminiRotation:
    def __init__(
        self,
        models: Sequence[str] = ROTATION_MODELS,
        max_retries: int = MAX_RETRIES,
        backoff_seconds: float = BACKOFF_SECONDS,
        label: str = "gemini",
        timeout_seconds: float = TIMEOUT_SECONDS,
    ):
        self.timeout_seconds = timeout_seconds
        self.models = list(models)
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.label = label
        self._idx = 0
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from google import genai  # lazy: only needed to actually call the API
            from google.genai import types

            # Reads GEMINI_API_KEY / GOOGLE_API_KEY from the environment. Without a
            # timeout one stalled connection hangs a bulk run forever.
            self._client = genai.Client(http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)))
        return self._client

    def _drop(self, model: str) -> None:
        self.models.remove(model)
        self._idx = 0
        print(f"  {self.label}: {model} is no longer served; dropped from the rotation")
        if not self.models:
            raise RuntimeError(
                f"{self.label}: no usable models left in the rotation. Update "
                "ROTATION_MODELS in data/enrich/gemini_call.py against client.models.list()."
            )

    def generate(self, contents, config):
        """The response, or None when the request is deferred to a later run."""
        from google.genai import errors

        client = self.client
        for cycle in range(self.max_retries):
            for _ in range(len(self.models)):  # try each model before backing off
                model = self.models[self._idx]
                try:
                    return client.models.generate_content(model=model, contents=contents, config=config)
                except errors.APIError as exc:
                    code = getattr(exc, "code", None)
                    if code == 404:
                        self._drop(model)
                        continue
                    if code not in ROTATE_CODES:
                        print(f"  {self.label}: request failed ({exc}); deferred")
                        return None
                    self._idx = (self._idx + 1) % len(self.models)
                except Exception as exc:  # noqa: BLE001 - a timeout or dropped connection
                    # Transport trouble, not a verdict on the request: try the next model.
                    print(f"  {self.label}: {model} transport error ({type(exc).__name__}); rotating")
                    self._idx = (self._idx + 1) % len(self.models)
            if cycle < self.max_retries - 1:
                wait = self.backoff_seconds * (cycle + 1)
                print(f"  {self.label}: all {len(self.models)} models exhausted, waiting {wait}s")
                time.sleep(wait)
        return None
