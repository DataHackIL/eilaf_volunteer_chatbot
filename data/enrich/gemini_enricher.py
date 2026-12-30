"""Gemini-backed segment enricher (free-tier Generate Content + structured outputs).

A drop-in mirror of :class:`~data.enrich.claude_enricher.ClaudeSegmentEnricher`
that targets Google AI Studio's *free* API. It does the same job — age/gender
group tags per segment — with the same strict JSON schema so every result
validates against :class:`SegmentAnnotation`.

The one structural difference: the free tier has no Batches API, so segments are
sent one request at a time, sequentially. Each free-tier model has its own
per-day quota, so a 429 rotates to the next model (and only backs off when every
model is rate-limited at once), keeping a bulk run going past a single model's
daily cap. ``google-genai`` is imported lazily so the rest of ``data.enrich``
stays usable without the SDK or a key.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import get_args

from data.enrich.base import SegmentAnnotation, SegmentEnricher, Track

# Reuse the exact prompt from the Claude enricher so both back-ends classify
# against one spec; only the transport differs.
from data.enrich.claude_enricher import _SYSTEM

# The rotation, backoff and dead-model handling live in ``gemini_call`` so every
# Gemini bulk job (this one, contact extraction) shares the same quota logic.
from data.enrich.gemini_call import MAX_RETRIES as _MAX_RETRIES
from data.enrich.gemini_call import ROTATION_MODELS, GeminiRotation

MODEL = ROTATION_MODELS[0]


def _annotation_schema():
    """Strict response schema mirroring :data:`claude_enricher._ANNOTATION_SCHEMA`.

    Built lazily inside the function so importing this module never imports the
    SDK. Nullable tags (``None`` == unconstrained) map to ``nullable=True``;
    ``useful`` is deliberately absent — usefulness comes from the rule pass, not
    the model.
    """
    from google.genai import types

    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "min_age": types.Schema(type=types.Type.INTEGER, nullable=True),
            "max_age": types.Schema(type=types.Type.INTEGER, nullable=True),
            "gender": types.Schema(
                type=types.Type.STRING, enum=["m", "f"], nullable=True
            ),
            "track": types.Schema(
                type=types.Type.STRING, enum=list(get_args(Track)), nullable=True
            ),
            "useful": types.Schema(type=types.Type.BOOLEAN),
        },
        required=["min_age", "max_age", "gender", "track", "useful"],
    )


class GeminiSegmentEnricher(SegmentEnricher):
    """Annotate segments with Gemini's free API, one request per segment.

    ``models`` is a fall-over rotation: a 429 advances to the next model (each
    has its own per-day quota), so a bulk run isn't stalled by one model's daily
    cap. ``client`` is created lazily on first use so importing this module (and
    the rest of ``data.enrich``) never requires the SDK or credentials. Interface
    is identical to :class:`ClaudeSegmentEnricher`, so it's a drop-in swap.
    """

    def __init__(
        self, models: Sequence[str] = ROTATION_MODELS, max_retries: int = _MAX_RETRIES
    ):
        self._rotation = GeminiRotation(models, max_retries=max_retries, label="gemini")
        self._config = None
        self.last_usage: dict | None = None

    @property
    def models(self) -> list[str]:
        return self._rotation.models

    def _get_config(self):
        if self._config is None:
            from google.genai import types

            self._config = types.GenerateContentConfig(
                system_instruction=_SYSTEM,
                response_mime_type="application/json",
                response_schema=_annotation_schema(),
                temperature=0.0,  # deterministic bulk classification
            )
        return self._config

    def _annotate_one(self, segment: str) -> tuple[SegmentAnnotation, int, int]:
        """Annotate a single segment: ``(annotation, input_tokens, output_tokens)``.

        A deferred request (every model refused, or an error rotating can't fix)
        marks the segment *not annotated* (``ok=False``), so a later run asks again
        rather than recording a guess as the final answer.
        """
        response = self._rotation.generate(segment, self._get_config())
        if response is None:
            return SegmentAnnotation(ok=False), 0, 0
        usage = response.usage_metadata
        in_tok = getattr(usage, "prompt_token_count", 0) or 0
        out_tok = getattr(usage, "candidates_token_count", 0) or 0
        return self._parse_text(response.text), in_tok, out_tok

    def enrich(self, segments: Sequence[str]) -> list[SegmentAnnotation]:
        segments = list(segments)
        if not segments:
            return []

        annotations: list[SegmentAnnotation] = []
        input_tokens = output_tokens = 0
        for segment in segments:
            annotation, in_tok, out_tok = self._annotate_one(segment)
            annotations.append(annotation)
            input_tokens += in_tok
            output_tokens += out_tok

        # Exposed for programmatic access + printed for a quick cost read-out.
        n = len(segments)
        self.last_usage = {
            "calls": n,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        print(
            f"gemini_enricher: {n} calls, "
            f"{input_tokens} input + {output_tokens} output tokens "
            f"(avg {input_tokens / n:.0f} in / {output_tokens / n:.0f} out per call)"
        )
        return annotations

    @staticmethod
    def _parse_text(text: str | None) -> SegmentAnnotation:
        # A blocked/empty/malformed reply is a failed attempt, not a verdict:
        # defer it (``ok=False``) so a later run asks again.
        if not text:
            return SegmentAnnotation(ok=False)
        try:
            return SegmentAnnotation.model_validate_json(text)
        except (ValueError, json.JSONDecodeError):
            return SegmentAnnotation(ok=False)
