"""The curated contacts dataset: who a user can turn to, in one format and three languages.

``data/contacts`` extracts the dataset from the corpus once; this unit reads it at
answer time. The bot never lets the model write a contact's name or number: the
prompt offers contacts as tokens (``{{C1}}``) and code fills them in from here, so
an edit to ``contacts.json`` reaches the next answer unchanged.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field

LANGUAGES = ("he", "ar", "en")
DAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")


@dataclass
class ContactChannel:
    kind: str  # phone | whatsapp | sms | fax | email | url
    canonical: str
    display: str
    link: str | None = None
    extension: str = ""  # "1", or "5, 2" for a menu path
    # {"always": bool, "ranges": [{"days": ["sun", ...], "open": "08:00", "close": "16:30"}]}
    hours: dict | None = None
    languages: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> ContactChannel:
        return cls(
            kind=d.get("kind", "phone"),
            canonical=d["canonical"],
            display=d.get("display") or d["canonical"],
            link=d.get("link"),
            extension=d.get("extension") or "",
            hours=d.get("hours"),
            languages=list(d.get("languages") or []),
        )


@dataclass
class ContactEntity:
    id: str
    kind: str  # org | hotline | office | role
    names: dict[str, str]
    channels: list[ContactChannel]
    name_src: dict[str, str] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, list[str]] = field(default_factory=dict)
    parent_org: str = ""
    region: str = ""
    sources: list[dict] = field(default_factory=list)
    reviewed: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> ContactEntity:
        return cls(
            id=d["id"],
            kind=d.get("kind", "org"),
            names={k: v for k, v in (d.get("names") or {}).items() if v},
            channels=[ContactChannel.from_dict(c) for c in d.get("channels") or []],
            name_src=dict(d.get("name_src") or {}),
            notes={k: v for k, v in (d.get("notes") or {}).items() if v},
            aliases={k: [a for a in v if a] for k, v in (d.get("aliases") or {}).items()},
            parent_org=d.get("parent_org") or "",
            region=d.get("region") or "",
            sources=list(d.get("sources") or []),
            reviewed=bool(d.get("reviewed")),
        )

    def name(self, language: str) -> str:
        """The standard name in ``language`` ("he"/"ar"/"en"), else the Hebrew one."""
        return self.names.get(language) or self.names.get("he") or next(iter(self.names.values()), "")

    def note(self, language: str) -> str:
        return self.notes.get(language) or ""

    def primary(self) -> ContactChannel | None:
        order = {"phone": 0, "whatsapp": 1, "sms": 2, "email": 3, "url": 4, "fax": 5}
        return min(self.channels, key=lambda c: order.get(c.kind, 9), default=None)


class ContactStore(ABC):
    """Looks up the contacts a set of retrieved passages mentions."""

    @abstractmethod
    def entities(self) -> list[ContactEntity]: ...

    @abstractmethod
    def lookup(self, texts: Iterable[str], limit: int | None = None) -> list[ContactEntity]:
        """Entities whose channels appear in ``texts``, in order of first appearance."""

    @abstractmethod
    def by_canonical(self, canonical: str) -> ContactChannel | None:
        """The dataset's channel for a canonical value, from any entity."""
