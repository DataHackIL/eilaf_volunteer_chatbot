"""Gemini (free tier) back-ends for contact extraction and name standardisation.

Both send *batches* (about ten nodes, or 25 names, per request): the free tier
allows only a few dozen requests per model per day, and the whole corpus then
fits in roughly fifteen requests. Quota handling is the shared
:class:`~data.enrich.gemini_call.GeminiRotation`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from data.contacts.base import (
    BatchEntities,
    CandidateNode,
    ContactExtractor,
    ExtractedEntity,
    NameTranslator,
    TranslatedEntity,
    TranslationBatch,
)
from data.enrich.gemini_call import ROTATION_MODELS, GeminiRotation

# Directory pages list dozens of offices; with the model's thinking on top, a batch
# can need well over 32k tokens. A reply cut short fails to parse and is retried split.
_MAX_OUTPUT_TOKENS = 65536

EXTRACT_SYSTEM = """\
You extract contact details from passages of Israeli government and NGO pages about
the rights of victims of violent events. The passages are in Hebrew or Arabic.

For each passage (identified by its "key"), list every entity a member of the public
can contact: an organisation, a hotline, an office or branch, or a person's role.
For each entity give:
- name: the entity's name exactly as the passage writes it, in the passage's
  language, complete enough to stand on its own (e.g. "קופת חולים כללית - תמיכה נפשית",
  not just "תמיכה נפשית"; use the heading trail for context). Never translate it.
- kind: org | hotline | office | role.
- People: NEVER output a person's name. Describe the person by role and
  organisation instead, in the passage's language, e.g.
  "ממונה מחוזית לנפגעי עבירות המתה, מחוז תל אביב, הסיוע המשפטי"; kind = role.
- parent_org: the organisation it belongs to, as written, or "".
- region: the district / city it serves, as written, or "".
- notes: very short facts about the service in the passage's language, such as
  free of charge, anonymous, 24/7, who it is for; "" if none.
- channels: each phone number, WhatsApp number, SMS number, fax, email or web
  address given for it. value = copied character for character from the passage
  (keep dashes, stars and spaces as written). Never invent, complete or fix a value.
  kind: phone | whatsapp | sms | fax | email | url ("ווטסאפ"/"واتساب" means whatsapp,
  "הודעת טקסט"/"SMS" means sms).
  hours: when the passage gives opening hours for this channel, set ranges with
  days (sun..sat) and 24-hour open/close times ("08:00"); always=true only when it
  says 24/7 or 24 hours a day; otherwise always=false and ranges=[].
  languages: ISO codes of languages this line serves, when the passage says so
  (e.g. ["ar"]); otherwise [].

Skip numbers that are not contact channels: amounts, percentages, dates, years,
section and form numbers, case numbers. A short code (100, 101, 118, 1201, *8703,
5486*) is a channel when the passage gives it as a number to call.
Return one item per passage key, with entities=[] when it has no contact.
"""

TRANSLATE_SYSTEM = """\
You standardise the names of Israeli organisations, hotlines and offices that help
victims of violent events, so a chatbot can name them in Hebrew, Arabic and English.

For each entity you get the names already known (in some languages) and its notes.
For each of he, ar, en return:
- name: the name the organisation itself, or the Israeli government, uses in that
  language. If a name is already given for that language, return it unchanged
  with status "official" and confidence 1.
- status:
  * "official": the established name in that language (e.g. המוסד לביטוח לאומי ->
    مؤسسة التأمين الوطني / National Insurance Institute).
  * "descriptive": a faithful translation of a descriptive name (e.g. "מוקד
    המידע של משרד הרווחה" -> "مركز المعلومات التابع لوزارة الرفاه").
  * "transliteration": you could only spell the Hebrew sounds in the other script.
  * "no_direct_translation": the name is an acronym or brand with no established
    rendering in that language (e.g. ער"ן, מנ"ע, אל"י). Return name "".
- confidence: 0..1, how sure you are this is the form a native speaker working
  with these services would recognise.
Translate the whole name; never leave part of it untranslated, and never spell a
Hebrew common word in Arabic letters. A Hebrew word used as a brand name, with no
established form in the other language (e.g. מרכז "משאבים", עמותת "טנא", "רקפת"),
makes the whole name "no_direct_translation"; do not write a mixed
translated-and-transliterated name. Place names, hospitals and health funds keep
the form an Arabic or English speaker in Israel uses (بئر السبع, رمبام, كلاليت). For a role, keep the
role, district and organisation; never add a person's name.
Also return notes_he, notes_ar, notes_en: the notes in each language, short; "" if
there are none.
"""


def _parse(model, text: str | None):
    if not text:
        return None
    try:
        return model.model_validate_json(text)
    except (ValueError, json.JSONDecodeError):
        return None


class GeminiContactExtractor(ContactExtractor):
    def __init__(self, models: Sequence[str] = ROTATION_MODELS):
        self._rotation = GeminiRotation(models, label="gemini-contacts", timeout_seconds=300)
        self._config = None
        self.calls = 0
        self.tokens = [0, 0]

    def _get_config(self, system: str, schema):
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.0,
            max_output_tokens=_MAX_OUTPUT_TOKENS,
        )

    def _call(self, payload: list[dict], system: str, schema):
        response = self._rotation.generate(
            json.dumps(payload, ensure_ascii=False), self._get_config(system, schema)
        )
        self.calls += 1
        if response is None:
            return None
        usage = response.usage_metadata
        self.tokens[0] += getattr(usage, "prompt_token_count", 0) or 0
        self.tokens[1] += getattr(usage, "candidates_token_count", 0) or 0
        return _parse(schema, response.text)

    def extract(self, nodes: Sequence[CandidateNode]) -> dict[str, list[ExtractedEntity]]:
        """One request for the batch; if its reply is unusable (cut short, malformed),
        the batch is split in two and each half retried, down to single passages."""
        got = self._extract_once(nodes)
        missing = [n for n in nodes if n.key not in got]
        if missing and len(nodes) > 1:
            print(f"  gemini-contacts: {len(missing)}/{len(nodes)} passages missing from the reply; retrying split", flush=True)
            half = len(missing) // 2 or 1
            for part in (missing[:half], missing[half:]):
                if part:
                    got.update(self.extract(part))
        return got

    def _extract_once(self, nodes: Sequence[CandidateNode]) -> dict[str, list[ExtractedEntity]]:
        payload = [
            {"key": n.key, "language": n.language, "headings": n.breadcrumb, "text": n.text}
            for n in nodes
        ]
        result = self._call(payload, EXTRACT_SYSTEM, BatchEntities)
        if result is None:
            return {}
        wanted = {n.key for n in nodes}
        return {item.key: item.entities for item in result.nodes if item.key in wanted}


class GeminiNameTranslator(NameTranslator):
    def __init__(self, extractor: GeminiContactExtractor | None = None):
        # Shares the extractor's rotation, so a model dropped there stays dropped.
        self._ex = extractor or GeminiContactExtractor()

    def translate(self, items: Sequence[dict]) -> dict[str, TranslatedEntity]:
        """Like extraction: an unusable reply is retried in halves, down to one name."""
        items = list(items)
        result = self._ex._call(items, TRANSLATE_SYSTEM, TranslationBatch)
        wanted = {i["id"] for i in items}
        got = {e.id: e for e in result.entities if e.id in wanted} if result else {}
        missing = [i for i in items if i["id"] not in got]
        if missing and len(items) > 1:
            print(f"  gemini-contacts: {len(missing)}/{len(items)} names missing from the reply; retrying split", flush=True)
            half = len(missing) // 2 or 1
            for part in (missing[:half], missing[half:]):
                if part:
                    got.update(self.translate(part))
        return got
