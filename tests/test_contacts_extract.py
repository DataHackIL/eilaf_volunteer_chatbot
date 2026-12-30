"""Contact extraction: grounding, the he/ar merge, stable ids, names, and the review loop."""

from __future__ import annotations

import csv
import json

from data.contacts import merge, review, translate
from data.contacts.base import (
    CandidateNode,
    ExtractedChannel,
    ExtractedEntity,
    Hours,
    NameOut,
    NameTranslator,
    TranslatedEntity,
)

NO_HOURS = Hours(always=False, ranges=[])


def node(key, text, language="he"):
    return CandidateNode(key=key, file=key.split("#")[0], path="0", url=f"https://x/{language}/p", language=language,
                         breadcrumb="", text=text)


def entity(name, *values, kind="office", hours=NO_HOURS):
    return ExtractedEntity(
        name=name, kind=kind, parent_org="", region="", notes="",
        channels=[ExtractedChannel(kind="email" if "@" in v else "phone", value=v, hours=hours, languages=[]) for v in values],
    )


HE = node("he.json#0", "מחוז תל אביב - עורכת הדין פלונית 073-3923670 SiyuaVictimsTLV@justice.gov.il")
AR = node("ar.json#0", "لواء تل أبيب – المحامية فلانة 073-3923670 SiyuaVictimsTLV@justice.gov.il", "ar")


def test_invented_channel_is_dropped():
    report = merge.MergeReport()
    mentions = merge.ground(HE, [entity("ממונה מחוזית, מחוז תל אביב", "073-3923670", "073-0000000")], report)
    assert [c["display"] for c in mentions[0].channels] == ["073-3923670"]
    assert report.dropped_channels == [("he.json#0", "phone", "073-0000000")]


def test_entity_with_nothing_grounded_is_dropped():
    report = merge.MergeReport()
    assert merge.ground(HE, [entity("משהו", "02-9999999")], report) == []
    assert report.dropped_entities == 1


def test_invented_hours_are_dropped_but_the_channel_stays():
    from data.contacts.base import HourRange

    hours = Hours(always=False, ranges=[HourRange(days=["sun"], open="08:00", close="16:00")])
    report = merge.MergeReport()
    mentions = merge.ground(HE, [entity("ממונה", "073-3923670", hours=hours)], report)
    assert mentions[0].channels[0]["hours"] is None and report.dropped_hours == 1


def test_hebrew_and_arabic_pages_merge_into_one_entity_with_corpus_names():
    report = merge.MergeReport()
    mentions = merge.ground(HE, [entity("ממונה מחוזית, מחוז תל אביב", "073-3923670", "SiyuaVictimsTLV@justice.gov.il", kind="role")], report)
    mentions += merge.ground(AR, [entity("المفوضة عن لواء تل أبيب", "073-3923670", kind="role")], report)
    [e] = merge.merge(mentions)
    assert e["id"] == "c-0733923670"
    assert e["names"] == {"he": "ממונה מחוזית, מחוז תל אביב", "ar": "المفوضة عن لواء تل أبيب"}
    assert e["name_src"] == {"he": "corpus", "ar": "corpus"}
    assert len(e["sources"]) == 2


def test_id_is_reused_when_a_new_channel_would_change_it():
    report = merge.MergeReport()
    mentions = merge.ground(HE, [entity("ממונה", "073-3923670")], report)
    [e] = merge.merge(mentions, existing_ids={"0733923670": "c-old"})
    assert e["id"] == "c-old"


class FakeTranslator(NameTranslator):
    def __init__(self, ar_status="official", ar_name="مركز", confidence=0.9):
        self.ar = NameOut(name=ar_name, status=ar_status, confidence=confidence)
        self.calls = 0

    def translate(self, items):
        self.calls += 1
        en = NameOut(name="Centre", status="official", confidence=0.9)
        return {
            i["id"]: TranslatedEntity(id=i["id"], he=NameOut(name=i["known_names"].get("he", ""), status="official", confidence=1),
                                      ar=self.ar, en=en, notes_he="", notes_ar="", notes_en="")
            for i in items
        }


def _one(name="מרכז"):
    return {"id": "c-1", "kind": "org", "names": {"he": name}, "name_src": {"he": "corpus"}, "confidence": {"he": 1.0},
            "notes": {}, "channels": [], "sources": []}


def test_llm_translation_is_used_when_confident():
    e = _one()
    translate.resolve([e], FakeTranslator(), {}, {})
    assert (e["names"]["ar"], e["name_src"]["ar"]) == ("مركز", "llm")


def test_no_direct_translation_keeps_the_hebrew_name():
    e = _one('ער"ן')
    translate.resolve([e], FakeTranslator("no_direct_translation", ""), {}, {})
    assert (e["names"]["ar"], e["name_src"]["ar"]) == ('ער"ן', "hebrew_kept")


def test_transliteration_and_low_confidence_keep_the_hebrew_name():
    e, f = _one('ער"ן'), _one("מנ\"ע")
    translate.resolve([e], FakeTranslator("transliteration", "عيران"), {}, {})
    translate.resolve([f], FakeTranslator("official", "مناع", confidence=0.3), {}, {})
    assert e["names"]["ar"] == 'ער"ן' and f["names"]["ar"] == 'מנ"ע'


def test_glossary_beats_the_model_and_the_cache_avoids_a_second_call():
    e = _one("מרכז חוסן")
    cache, t = {}, FakeTranslator()
    translate.resolve([e], t, {"מרכז חוסן": "مركز الصمود"}, cache)
    assert (e["names"]["ar"], e["name_src"]["ar"]) == ("مركز الصمود", "glossary")
    translate.resolve([_one("מרכז חוסן")], t, {}, cache)
    assert t.calls == 1


def _dataset():
    e = _one()
    translate.resolve([e], FakeTranslator(), {}, {})
    e.update(channels=[{"kind": "phone", "canonical": "025017030", "display": "02-5017030", "hours": None}],
             sources=[{"file": "f", "node": "0", "url": "https://x", "language": "he"}], aliases={}, reviewed=False)
    return [e]


def test_review_sheet_round_trip_marks_edits_manual(tmp_path):
    entities = _dataset()
    sheet = tmp_path / "review.csv"
    review.export(entities, sheet)
    assert sheet.read_bytes().startswith(b"\xef\xbb\xbf")  # BOM, for Excel
    rows = list(csv.reader(sheet.open(encoding="utf-8-sig")))
    header = [h.split(" / ")[0] for h in rows[0]]
    row = dict(zip(header, rows[1]))
    row["name_ar"], row["aliases_ar"], row["reviewed"] = "مركز المساعدة", "مركز مساعده; المركز", "نعم"
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(rows[0])
        w.writerow([row[h] for h in header])
    review.apply(entities, sheet)
    e = entities[0]
    assert (e["names"]["ar"], e["name_src"]["ar"], e["reviewed"]) == ("مركز المساعدة", "manual", True)
    assert e["aliases"]["ar"] == ["مركز مساعده", "المركز"]


def test_rerun_never_overwrites_reviewed_or_manual_work():
    old = _dataset()
    old[0]["names"]["ar"], old[0]["name_src"]["ar"], old[0]["reviewed"] = "مركز المساعدة", "manual", True
    fresh = json.loads(json.dumps(old))
    fresh[0]["names"]["ar"], fresh[0]["name_src"]["ar"], fresh[0]["reviewed"] = "شيء آخر", "llm", False
    fresh[0]["channels"].append({"kind": "phone", "canonical": "026666666", "display": "02-6666666"})
    kept, notices = merge.preserve(fresh, old)
    assert kept[0]["names"]["ar"] == "مركز المساعدة" and kept[0]["reviewed"]
    assert "02-6666666" in notices[0]

    old[0]["reviewed"] = False  # manual name on an unreviewed row is kept too
    kept, _ = merge.preserve(json.loads(json.dumps(fresh)), old)
    assert kept[0]["names"]["ar"] == "مركز المساعدة"


def test_a_lost_translation_is_pending_not_hebrew_kept():
    class Silent(NameTranslator):
        def translate(self, items):
            return {}

    e = _one("מרכז")
    translate.resolve([e], Silent(), {}, {})
    assert e["name_src"]["ar"] == "pending" and "ar" not in e["names"]


def test_same_switchboard_different_extensions_stay_separate_entities():
    text = "מוקד: 02-5954571 שלוחה 1 לנוער, שלוחה 2 למבוגרים"
    n = node("x.json#0", text)
    report = merge.MergeReport()
    mentions = merge.ground(n, [entity("קו נוער", "02-5954571 שלוחה 1"), entity("קו מבוגרים", "02-5954571 שלוחה 2")], report)
    ids = sorted(e["id"] for e in merge.merge(mentions))
    assert ids == ["c-025954571-x1", "c-025954571-x2"]


def test_a_sister_line_listed_second_does_not_merge_two_hotlines():
    text = 'ער"ן 1201 / 3201* למצוקות עולים. קו לזקן 3201*'
    n = node("x.json#0", text)
    report = merge.MergeReport()
    mentions = merge.ground(n, [entity('ער"ן', "1201", "3201*", kind="hotline"), entity("קו לזקן", "3201*", kind="hotline")], report)
    names = sorted(e["names"]["he"] for e in merge.merge(mentions))
    assert names == ['ער"ן', "קו לזקן"]


def test_spellings_of_one_name_count_together():
    # Three ER"N spellings outvote two of the other name, though no one spelling does.
    assert merge._pick(['ער"ן', "ער״ן", "ער״ן", "קו לזקן", "קו לזקן"]) in ('ער"ן', "ער״ן")
    assert merge._pick(['ער"ן', 'ער״ן', "קו לזקן"]) in ('ער"ן', "ער״ן")


def test_a_transliterated_acronym_keeps_the_hebrew_name():
    e = _one('אל"י - האגודה להגנת הילד')
    translate.resolve([e], FakeTranslator("official", "إيلي - الجمعية لحماية الطفل", 0.9), {}, {})
    assert (e["names"]["ar"], e["name_src"]["ar"]) == ('אל"י - האגודה להגנת הילד', "hebrew_kept")


def test_a_half_hebrew_arabic_name_keeps_the_hebrew_name():
    e = _one("מאוחדת מזכרת בתיה")
    translate.resolve([e], FakeTranslator("descriptive", "كلاليت מזכרת בתיה", 0.8), {}, {})
    assert e["name_src"]["ar"] == "hebrew_kept"


def test_url_ids_are_slugs():
    assert merge.entity_id([{"kind": "url", "canonical": "https://www.hamaniot.org/"}]) == "c-hamaniot.org"
