"""Shapes for contact extraction: what the model returns, and the extractor interface.

The model's output is deliberately raw: values *as written* in the source, in the
source's language. Normalising numbers, checking them against the text, merging
mentions and choosing names are all code (``merge.py``, ``translate.py``), so a
model mistake can drop a contact but never invent or reformat one.

The pydantic models double as Gemini response schemas, so they avoid Optional and
defaults: an absent value is an empty string or an empty list.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

Day = Literal["sun", "mon", "tue", "wed", "thu", "fri", "sat"]
ChannelKind = Literal["phone", "whatsapp", "sms", "fax", "email", "url"]
EntityKind = Literal["org", "hotline", "office", "role"]


class HourRange(BaseModel):
    days: list[Day]
    open: str  # "08:00"
    close: str  # "16:30"


class Hours(BaseModel):
    always: bool  # 24/7
    ranges: list[HourRange]


class ExtractedChannel(BaseModel):
    kind: ChannelKind
    value: str  # verbatim from the source text
    hours: Hours
    languages: list[str]  # languages served on this line, e.g. ["ar"]


class ExtractedEntity(BaseModel):
    name: str  # as the source writes it; a person only by role, never by name
    kind: EntityKind
    parent_org: str
    region: str
    notes: str  # e.g. "free, anonymous"; source language
    channels: list[ExtractedChannel]


class NodeEntities(BaseModel):
    key: str
    entities: list[ExtractedEntity]


class BatchEntities(BaseModel):
    nodes: list[NodeEntities]


@dataclass
class CandidateNode:
    key: str  # "<file>#<path>", stable while the corpus file is unchanged
    file: str
    path: str
    url: str
    language: str  # "he" | "ar" | "en", from the URL or the script
    breadcrumb: str  # title › headings, for context
    text: str


class ContactExtractor(ABC):
    @abstractmethod
    def extract(self, nodes: Sequence[CandidateNode]) -> dict[str, list[ExtractedEntity]]:
        """Entities per node key. A node missing from the result was deferred."""


# --- name standardisation -------------------------------------------------------------

Status = Literal["official", "descriptive", "transliteration", "no_direct_translation"]


class NameOut(BaseModel):
    name: str
    status: Status
    confidence: float  # 0..1


class TranslatedEntity(BaseModel):
    id: str
    he: NameOut
    ar: NameOut
    en: NameOut
    notes_he: str
    notes_ar: str
    notes_en: str


class TranslationBatch(BaseModel):
    entities: list[TranslatedEntity]


class NameTranslator(ABC):
    @abstractmethod
    def translate(self, items: Sequence[dict]) -> dict[str, TranslatedEntity]:
        """Per entity id. Missing ids were deferred."""
