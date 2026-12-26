"""Contact channels: every format seen in the corpus normalises to one display form."""

from __future__ import annotations

import pytest

from chatbot.rag.contacts import phone


@pytest.mark.parametrize(
    "raw, display",
    [
        ("02-5017030", "02-5017030"),
        ("02 5017030", "02-5017030"),
        ("04-690-0603", "04-6900603"),
        ("073-3929591", "073-3929591"),
        ("054-929-2273", "054-9292273"),
        ("+972-2-5017030", "02-5017030"),
        ("1-800-363-363", "1-800-363-363"),
        ("1800363363", "1-800-363-363"),
        ("*8703", "*8703"),
        ("5486*", "*5486"),
        ("* 6935", "*6935"),
        ("٠٧٣-٣٩٢٩٥٩١", "073-3929591"),
    ],
)
def test_display_forms(raw, display):
    channel = phone.normalise(raw)
    assert channel is not None and channel.display == display


@pytest.mark.parametrize("text", ["8,261 ש\"ח", "2026-01-01", "01.01.2026", "סעיף 172 לחוק", "20:00- 07:00", "28%"])
def test_not_contacts(text):
    assert phone.find_channels(text) == []


def test_short_codes_only_on_request_and_next_to_a_contact_word():
    assert phone.normalise("118") is None
    assert phone.normalise("118", allow_short=True).display == "118"
    assert phone.mentions_short_code("המוקד הטלפוני שמספרו 118 (שיחת חינם)", "118")
    assert phone.mentions_short_code("משטרה - 100", "100")
    assert not phone.mentions_short_code("לפי סעיף 118 לחוק", "118")


def test_two_numbers_separated_by_a_space_stay_two():
    found = phone.find_channels("073-3928868 073-3929591 staff@justice.gov.il")
    assert [c.display for *_, c in found] == ["073-3928868", "073-3929591", "staff@justice.gov.il"]


def test_whatsapp_gets_a_link():
    channel = phone.normalise("054-9299973", "whatsapp")
    assert channel.link == "https://wa.me/972549299973"


def test_appears_in_is_the_grounding_check():
    text = "השירות ניתן דרך מספר הטלפון 5486* ולאחריו"
    assert phone.appears_in(phone.normalise("*5486"), text)
    assert not phone.appears_in(phone.normalise("*5487"), text)
    assert phone.appears_in(phone.normalise("118", allow_short=True), "לקו שמספרו 118.")


def test_extension_is_kept_apart_from_the_number():
    channel = phone.normalise("02-6551551 שלוחה 2646 או 2630")
    assert (channel.display, channel.extension) == ("02-6551551", "2646, 2630")
    assert phone.normalise("*6690 שלוחה 4").canonical == "*6690"


def test_unusual_digit_grouping_is_still_one_number():
    assert [c.display for *_, c in phone.find_channels("073-2800-590 | 073-2800-591")] == ["073-2800590", "073-2800591"]


def test_an_extension_must_be_in_the_text_too():
    text = "02-5954571 שלוחה 1"
    assert phone.appears_in(phone.normalise("02-5954571 שלוחה 1"), text)
    assert not phone.appears_in(phone.normalise("02-5954571 שלוחה 7"), text)
