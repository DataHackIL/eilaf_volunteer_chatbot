"""Claude via Amazon Bedrock — same prompt and transport, AWS-native credentials.

Identical to :class:`ClaudeGenerator` in every respect that shapes the answer: the
grounding system prompt, the numbered-passage user message and the citation rules
all come from ``_prompt``, so an answer from this head is comparable to one from
the direct-API head. Only two things differ, and both are about *where* the call
goes rather than what it says:

* **Credentials.** Nothing is read from ``.env``. ``AnthropicBedrockMantle`` is
  constructed with a region and nothing else, so botocore's own chain resolves
  the EC2 instance role from instance metadata — the same mechanism the report
  store already relies on (``app/whatsapp/reporting/s3_store.py``). No long-lived
  key reaches the box for answer generation.
* **Model id.** Bedrock namespaces Anthropic models under ``anthropic.`` and
  serves the current ones through *cross-region inference profiles*, whose ids
  additionally carry a geography prefix (``eu.``/``us.``). The derivation below is
  a convenience default; the authoritative id for a region comes from
  ``aws bedrock list-inference-profiles`` and can be pinned via
  ``EILAF_BEDROCK_MODEL``.

Both the SDK import and the region/model resolution are lazy, so constructing
this head costs nothing and needs no AWS at all — a caller that builds every
generator up front must not fail because Bedrock happens to be unconfigured.
"""

from __future__ import annotations

import os

# Same unit, shared deliberately: the model tier and output cap stay a one-line
# change in claude_api.py rather than drifting between the two Claude heads.
from chatbot.rag.generator.claude_api import (
    _MAX_TOKENS,
    _TIMEOUT_SECONDS,
    MODEL,
    ClaudeGenerator,
)

REGION_ENV = "EILAF_BEDROCK_REGION"
MODEL_ENV = "EILAF_BEDROCK_MODEL"

# Geography prefixes for the cross-region inference profiles, keyed by the first
# segment of the AWS region name. Deliberately not a catch-all: deriving a
# plausible-looking profile id for a geography we have never checked produces an
# AccessDenied naming regions nobody configured, which is a miserable thing to
# debug. Unmapped geographies must name the id explicitly instead.
_GEO_BY_REGION_PREFIX = {"eu": "eu", "us": "us"}


# Module-level rather than on the head so the enrichment unit's Bedrock back-end
# (data/enrich/bedrock_enricher.py) resolves region and model by the same rules.
def resolve_region(override: str | None = None) -> str:
    """The Bedrock region: ``override``, else ``EILAF_BEDROCK_REGION``.

    Raises rather than letting botocore fall back to ``us-east-1``: the
    fallback is silent, and these are conversations with victims of
    violence, so a deployment that believes it is EU-only must fail loudly
    instead of quietly generating answers across the Atlantic. The report
    store learned this the hard way — see ``app/whatsapp/config.py``.
    """
    region = override or os.environ.get(REGION_ENV, "").strip()
    if not region:
        raise RuntimeError(
            f"{REGION_ENV} is not set, so the Bedrock region is unknown. "
            "Set it explicitly (e.g. eu-north-1) — it is deliberately not "
            "defaulted, because botocore would silently fall back to "
            "us-east-1 and move conversations out of the EU."
        )
    return region


def resolve_model_id(
    override: str | None = None,
    region: str | None = None,
    base_model: str = MODEL,
) -> str:
    """The Bedrock model id: ``override``, else ``EILAF_BEDROCK_MODEL``, else derived.

    ``region`` is a region *override*, resolved only when the id has to be
    derived — a pinned id needs no region, so it must not demand one.

    The derivation (``eu-north-1`` -> ``eu.anthropic.claude-sonnet-5``) is a
    default, not a guarantee: confirm against
    ``aws bedrock list-inference-profiles --region <region>`` and pin
    ``EILAF_BEDROCK_MODEL`` if the account is served a different id.
    """
    pinned = override or os.environ.get(MODEL_ENV, "").strip()
    if pinned:
        return pinned
    region = resolve_region(region)
    geo = _GEO_BY_REGION_PREFIX.get(region.split("-", 1)[0])
    if geo is None:
        raise RuntimeError(
            f"No inference-profile geography is mapped for region {region!r}. "
            f"Set {MODEL_ENV} to the id from "
            f"`aws bedrock list-inference-profiles --region {region}`."
        )
    return f"{geo}.anthropic.{base_model}"


class BedrockGenerator(ClaudeGenerator):
    """Answer a query from its retrieved contexts using Claude on Bedrock.

    ``region`` and ``model`` override the ``EILAF_BEDROCK_REGION`` /
    ``EILAF_BEDROCK_MODEL`` environment variables. Neither is resolved until the
    first generation, so an unconfigured instance is inert rather than broken.
    """

    def __init__(
        self,
        region: str | None = None,
        model: str | None = None,
        max_tokens: int = _MAX_TOKENS,
    ):
        # Note: ClaudeGenerator.__init__ is deliberately not called. It would
        # eagerly assign self.model, and here the id depends on a region we
        # refuse to resolve this early.
        self._region_override = region
        self._model_override = model
        self._region: str | None = None
        self._model: str | None = None
        self.max_tokens = max_tokens
        self._client = None
        self.last_usage: dict | None = None

    @property
    def region(self) -> str:
        """The Bedrock region, resolved on first access (see :func:`resolve_region`)."""
        if self._region is None:
            self._region = resolve_region(self._region_override)
        return self._region

    @property
    def model(self) -> str:
        """The Bedrock model id, resolved on first access."""
        if self._model is None:
            self._model = resolve_model_id(self._model_override, self._region_override)
        return self._model

    def _get_client(self):
        if self._client is None:
            # Lazy: importing this module must not require the AWS SDK extra.
            from anthropic import AnthropicBedrockMantle

            # Credentials are deliberately omitted so botocore resolves the
            # instance role (or the caller's AWS_PROFILE in local dev).
            self._client = AnthropicBedrockMantle(
                aws_region=self.region, timeout=_TIMEOUT_SECONDS
            )
        return self._client

    def check(self) -> str:
        """Make one tiny real call; return the model id on success.

        For the boot check and ``python -m chatbot.rag.generator.bedrock``. Raises
        with a message that names the likely cause, since the raw errors
        (AccessDenied naming a region nobody configured, a bare 404) do not.
        """
        try:
            self._get_client().messages.create(
                model=self.model,
                max_tokens=1,
                messages=[{"role": "user", "content": "ok"}],
            )
        except RuntimeError:
            raise  # region / model-id configuration, already worded
        except Exception as exc:  # noqa: BLE001 — classified below, re-raised
            raise RuntimeError(explain_error(exc, self.model, self.region)) from exc
        return self.model


def explain_error(exc: Exception, model: str, region: str) -> str:
    """Say what a Bedrock failure usually means, then quote the raw error."""
    status = getattr(exc, "status_code", None)
    text = str(exc)
    low = text.lower()
    if status in (401, 403) or "accessdenied" in low or "not authorized" in low:
        hint = (
            "IAM or model access: the instance role needs bedrock:InvokeModel on the inference "
            "profile AND on the foundation model in every region it routes to, and the model must "
            "be enabled under Bedrock > Model access in this region (see SETUP.md, Bedrock)"
        )
    elif (
        status == 404
        or "validationexception" in low
        or "model identifier" in low
        or "not found" in low
    ):
        hint = (
            f"model id {model!r} is not served in {region}: list the real ids with "
            f"`aws bedrock list-inference-profiles --region {region}` and pin {MODEL_ENV}"
        )
    elif status == 429 or "throttl" in low:
        hint = "throttled: the account's Bedrock quota for this model is too low for the load"
    elif "credentials" in low or "nocredentials" in low or "unable to locate" in low:
        hint = (
            "no AWS credentials: on EC2 attach the instance role; from Docker the metadata "
            "service needs HttpPutResponseHopLimit=2 (SETUP.md, Bedrock)"
        )
    else:
        hint = "unclassified"
    return f"Bedrock call failed ({type(exc).__name__}): {hint}. Raw: {text[:300]}"


def _main() -> int:
    """``python -m chatbot.rag.generator.bedrock``: is Bedrock usable from this box?"""
    import sys

    try:
        region = resolve_region()
        print(f"region: {region}")
        gen = BedrockGenerator()
        print(f"model:  {gen.model}")
        gen.check()
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("OK: Bedrock answered a 1-token request")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
