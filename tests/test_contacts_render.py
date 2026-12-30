"""Contacts at answer time: lookup, tokens filled in by code, edits picked up live."""

from __future__ import annotations

import json
import os

import pytest

from app.i18n import Language
from app.whatsapp import contacts as ct
from chatbot.rag.contacts import JsonContactStore

DATA = [
    {
        "id": "c-1201",
        "kind": "hotline",
        "names": {"he": 'ער"ן - עזרה ראשונה נפשית', "ar": 'ער"ן', "en": "ERAN"},
        "notes": {"he": "אנונימי וללא עלות", "ar": "مجهول ومجاني"},
        "aliases": {"ar": ["عيران"]},
        "channels": [{"kind": "phone", "canonical": "1201", "display": "1201", "hours": {"always": True, "ranges": []}}],
    },
    {
        "id": "c-025017030",
        "kind": "office",
        "names": {"he": 'מנ"ע', "ar": "منظومة معلومات المتضررين"},
        "channels": [
            {"kind": "phone", "canonical": "025017030", "display": "02-5017030",
             "hours": {"always": False, "ranges": [{"days": ["sun", "mon", "tue", "wed", "thu"], "open": "08:00", "close": "16:30"}]}},
            {"kind": "whatsapp", "canonical": "0549299973", "display": "054-9299973", "link": "https://wa.me/972549299973"},
        ],
    },
]
PASSAGES = ["מענה אנושי: 02-5017030 בימי א'-ה'", "הקו החם הטלפוני: 1201"]


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "contacts.json"
    path.write_text(json.dumps({"entities": DATA}, ensure_ascii=False), encoding="utf-8")
    return JsonContactStore(path)


def test_lookup_finds_entities_by_their_numbers_in_order(store):
    assert [e.id for e in store.lookup(PASSAGES)] == ["c-025017030", "c-1201"]
    assert store.lookup(["סעיף 1201 לחוק"]) == []  # a bare short code is not a contact


def test_prompt_lists_tokens_and_names_but_no_numbers(store):
    offer = ct.offer(store, PASSAGES, Language.ARABIC)
    lines = offer.prompt_lines()
    assert lines[0] == "{{C1}} = منظومة معلومات المتضررين"
    assert lines[1] == '{{C2}} = ער"ן (مجهول ومجاني)'
    assert not any(ch.isdigit() for line in lines for ch in line.split("=", 1)[1])


def test_tokens_become_cards_in_contacts_and_a_bare_name_elsewhere(store):
    offer = ct.offer(store, PASSAGES, Language.HEBREW)
    answer = "[[SUMMARY]]\nפנו ל-{{C2}}.\n[[CONTACTS]]\n• {{C1}} - מידע על התיק\n{{C7}}"
    out = ct.finish(answer, offer)
    summary, contacts = out.split("[[CONTACTS]]")
    assert 'פנו ל-ער"ן - עזרה ראשונה נפשית.' in summary and "1201" not in summary
    assert "1201" in contacts  # named in the summary, so its card joins the section
    assert "*מנ\"ע*\nמידע על התיק\n• טלפון: 02-5017030 (א'-ה' 08:00-16:30)" in out
    assert "• ווטסאפ: 054-9299973 (https://wa.me/972549299973)" in out
    assert "{{" not in out  # the invented C7 is gone


def test_arabic_answer_uses_the_arabic_labels_and_kept_hebrew_name(store):
    offer = ct.offer(store, PASSAGES, Language.ARABIC)
    out = ct.finish("[[SUMMARY]]\nاتصلوا بـ {{C2}}\n[[CONTACTS]]\n{{C2}}", offer)
    assert 'اتصلوا بـ ער"ן\n' in out
    assert out.count("1201") == 1  # one card, and no number in the summary
    assert "• هاتف: 1201 (24/7)" in out


def test_a_known_number_outside_the_section_moves_to_a_card(store):
    offer = ct.offer(store, PASSAGES, Language.HEBREW)
    out, removed = ct.finish_report("[[SUMMARY]]\nמגיע לכם סיוע. התקשרו ל-025017030.", offer)
    summary, contacts = out.split("[[CONTACTS]]")
    assert summary.strip() == "[[SUMMARY]]\nמגיע לכם סיוע." and removed
    assert "02-5017030" in contacts


def test_an_untagged_answer_keeps_its_contacts_in_a_section_too(store):
    offer = ct.offer(store, PASSAGES, Language.HEBREW)
    out = ct.finish("פנו ל-{{C1}}.", offer)
    assert out.startswith('[[SUMMARY]]\nפנו ל-מנ"ע.\n[[CONTACTS]]\n*מנ"ע*')


def test_a_name_that_holds_its_number_is_not_used_in_running_text(tmp_path):
    entity = {**DATA[0], "names": {"he": 'מוקד 1201 - ער"ן'}, "parent_org": 'ער"ן'}
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"entities": [entity]}, ensure_ascii=False), encoding="utf-8")
    offer = ct.offer(JsonContactStore(path), PASSAGES, Language.HEBREW)
    summary = ct.finish("[[SUMMARY]]\nפנו ל-{{C1}}.", offer).split("[[CONTACTS]]")[0]
    assert 'פנו ל-ער"ן.' in summary and "1201" not in summary


def test_the_support_contact_is_offered_when_no_passage_mentions_it(store):
    eran = ct.by_id(store, "c-1201")
    assert [e.id for e in ct.offer(store, [], Language.HEBREW, always=eran).entities] == ["c-1201"]
    both = ct.offer(store, PASSAGES, Language.HEBREW, always=eran)
    assert [e.id for e in both.entities] == ["c-025017030", "c-1201"]  # not twice
    assert [e.id for e in ct.offer(store, PASSAGES[:1], Language.HEBREW, limit=1, always=eran).entities] == ["c-1201"]


def test_with_contact_adds_the_card_once_and_makes_the_section(store):
    eran = ct.by_id(store, "c-1201")
    out = ct.with_contact("[[SUMMARY]]\nס\n[[CAVEATS]]\nכ", eran, Language.HEBREW)
    assert out.count("[[CONTACTS]]") == 1 and out.count("1201") == 1 and "[[CAVEATS]]\nכ" in out
    assert ct.with_contact(out, eran, Language.HEBREW).count("1201") == 1
    assert ct.with_contact("טקסט", None, Language.HEBREW) == "טקסט"


def test_reviewer_alias_is_replaced_with_the_standard_name(store):
    offer = ct.offer(store, PASSAGES, Language.ARABIC)
    out = ct.finish("[[SUMMARY]]\nاتصلوا بعيران الآن", offer)
    assert 'اتصلوا بער"ן الآن' in out


def test_cards_are_evidence_for_the_number_check(store):
    from app.whatsapp.answer import ground_report

    offer = ct.offer(store, PASSAGES, Language.HEBREW)
    answer = ct.finish("[[SUMMARY]]\nפנו ל-{{C1}}.", offer)
    checked, ungrounded, _ = ground_report(answer, offer.cards())
    assert ungrounded == [] and "02-5017030" in checked


def test_an_edit_reaches_the_next_render_without_a_restart(store):
    data = json.loads(store.path.read_text(encoding="utf-8"))
    data["entities"][0]["names"]["ar"] = "عران - إسعاف نفسي أولي"
    store.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.utime(store.path, (1, 1))  # a new mtime even on a coarse clock
    offer = ct.offer(store, PASSAGES, Language.ARABIC)
    assert "{{C2}} = عران - إسعاف نفسي أولي" in offer.prompt_lines()[1]


def test_a_broken_file_keeps_the_previous_dataset(store):
    store.path.write_text("{not json", encoding="utf-8")
    os.utime(store.path, (2, 2))
    assert len(store.entities()) == 2


def test_contact_labels_carry_no_emoji():
    from app.i18n import TEXTS

    for lang in Language:
        labels = ct.labels(lang)
        assert len(labels.days) == 7
        assert all(ord(ch) < 0x2190 or 0x0590 <= ord(ch) <= 0x06FF for v in labels.kinds.values() for ch in v)
        assert TEXTS[lang].CONTACT_PHONE.value


def test_extension_is_rendered_with_the_language_label(tmp_path):
    from chatbot.rag.contacts import ContactEntity, render_block

    e = ContactEntity.from_dict({"id": "c-x", "kind": "office", "names": {"he": "מוקד"},
                                 "channels": [{"kind": "phone", "canonical": "025954571", "display": "02-5954571", "extension": "1"}]})
    assert render_block(e, "ar", ct.labels(Language.ARABIC)).endswith("• هاتف: 02-5954571, تحويلة 1")


def test_a_purpose_on_the_line_after_the_token_stays_with_its_card(store):
    offer = ct.offer(store, PASSAGES, Language.HEBREW)
    out = ct.finish("[[SUMMARY]]\nס\n[[CONTACTS]]\n{{C1}}\nלמידע על התיק.\n[[CAVEATS]]\nכ", offer)
    assert '*מנ"ע*\nלמידע על התיק.\n• טלפון' in out


# --- dataset-only: the model never hands out a contact detail of its own -------------

def test_without_a_dataset_no_contact_detail_survives():
    answer = "[[SUMMARY]]\nמגיע לכם מענק של 5,000 ₪. התקשרו ל-02-5017030 לפרטים.\n[[CONTACTS]]\nמנ\"ע 02-5017030\n[[CAVEATS]]\nעד 30 יום."
    out, removed = ct.finish_report(answer, None)
    assert "02-5017030" not in out and removed
    assert "[[CONTACTS]]" not in out  # nothing vouched for, so no section
    assert "5,000 ₪" in out and "עד 30 יום." in out  # amounts and deadlines are not contacts


def test_unknown_number_goes_even_when_the_dataset_exists(store):
    offer = ct.offer(store, PASSAGES, Language.HEBREW)
    out, removed = ct.finish_report("[[SUMMARY]]\nפנו ל-{{C1}}. או חייגו *9999 עכשיו.", offer)
    assert "02-5017030" not in out.split("[[CONTACTS]]")[0]
    assert "02-5017030" in out and "*9999" not in out and removed == ["*9999"]


def test_contacts_section_keeps_only_cards(store):
    offer = ct.offer(store, PASSAGES, Language.HEBREW)
    out = ct.finish("[[SUMMARY]]\nס\n[[CONTACTS]]\n{{C1}} - מידע\nסניף ביטוח לאומי הקרוב\n[[CAVEATS]]\nכ", offer)
    assert "סניף ביטוח לאומי" not in out and '*מנ"ע*' in out


def test_unknown_hotline_short_code_is_removed_known_one_becomes_a_card(store):
    offer = ct.offer(store, PASSAGES, Language.HEBREW)
    out, removed = ct.finish_report("מידע. לתמיכה התקשרו למוקד 1299. או לקו 1201.", offer)
    assert "1299" not in out and "1201" in out.split("[[CONTACTS]]")[1]
    assert removed == ["1299", "1201"]


def test_a_source_link_is_not_a_contact():
    out, removed = ct.finish_report("מידע נוסף באתר https://www.gov.il/he/pages/972525555555 [2].", None)
    assert removed == [] and "https://www.gov.il" in out
