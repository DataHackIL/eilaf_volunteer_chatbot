"""Per-sentence support: which passage each sentence of an answer rests on."""

from __future__ import annotations

import pytest

from app.whatsapp import support

PASSAGES = [
    "נפגע עבירה זכאי לקבל מידע על התקדמות ההליך הפלילי ועל שחרור החשוד ממעצר.",
    "מענק לשיקום נפגעי עבירה מוענק בהתאם לצורך, בתנאי שהוגשה בקשה בתוך שנה.",
    "שעות הפעילות של המרכז הן בימים ראשון עד חמישי בין תשע לחמש.",
]


def test_sentences_come_without_tags_bullets_or_markers():
    answer = "[[SUMMARY]]\nזכאי לקבל מידע על ההליך הפלילי [1]. אפשר להגיש בקשה בתוך שנה [2].\n- שורה בתבליט ארוכה מספיק כאן"
    got = support.split_sentences(answer)
    assert [(s, c) for s, c in got] == [
        ("זכאי לקבל מידע על ההליך הפלילי.", [1]),
        ("אפשר להגיש בקשה בתוך שנה.", [2]),
        ("שורה בתבליט ארוכה מספיק כאן", []),
    ]


def test_a_marker_after_the_full_stop_belongs_to_the_sentence_before():
    got = support.split_sentences(
        "זכאי לקבל מידע על ההליך הפלילי. [1, 3] אפשר להגיש בקשה."
    )
    assert got[0] == ("זכאי לקבל מידע על ההליך הפלילי.", [1, 3])
    assert got[1][1] == []


def test_hebrew_prefixes_do_not_hide_a_match():
    # "והשירותים" in the answer, "שירותים" in the source: the same word.
    assert support.content_words("והשירותים") == support.content_words("שירותים")
    assert support.content_words("בהליך") == support.content_words("הליך")


def test_a_sentence_taken_from_a_passage_is_supported_and_points_at_it():
    rows = support.analyse(
        "הנפגע זכאי לקבל מידע על התקדמות ההליך הפלילי [1].", PASSAGES
    )["sentences"]
    assert (
        rows[0]["level"] == "strong"
        and rows[0]["best"] == 1
        and rows[0]["cited"] == [1]
    )
    assert rows[0]["cited_holds"] is True


def test_an_invented_sentence_has_no_support():
    rep = support.analyse(
        "הנפגע מקבל מדינה רכב חדש ודירה בחינם בכל עיר בארץ.", PASSAGES
    )
    assert rep["sentences"][0]["level"] == "none" and rep["counts"]["none"] == 1


def test_a_citation_that_does_not_hold_is_called_out():
    # The sentence matches passage 1, but the model pointed at passage 3.
    row = support.analyse(
        "הנפגע זכאי לקבל מידע על התקדמות ההליך הפלילי [3].", PASSAGES
    )["sentences"][0]
    assert row["best"] == 1 and row["cited"] == [3] and row["cited_holds"] is False


def test_a_citation_to_a_passage_that_does_not_exist_is_dropped():
    row = support.analyse(
        "הנפגע זכאי לקבל מידע על התקדמות ההליך הפלילי [9].", PASSAGES
    )["sentences"][0]
    assert row["cited"] == [] and row["cited_holds"] is None


def test_headings_and_stubs_are_not_claims():
    rep = support.analyse(
        "[[SUMMARY]]\nתשובה:\nכן.\nהנפגע זכאי לקבל מידע על התקדמות ההליך הפלילי.",
        PASSAGES,
    )
    assert len(rep["sentences"]) == 1


def test_a_sentence_without_a_marker_is_counted_as_uncited():
    rep = support.analyse("הנפגע זכאי לקבל מידע על התקדמות ההליך הפלילי.", PASSAGES)
    assert rep["uncited"] == 1


def test_other_languages_are_scored_by_the_embedder_not_by_words():
    def sim(sentences, passages):
        return [[0.2, 0.9, 0.1] for _ in sentences]  # sentence i vs passage j

    rep = support.analyse(
        "The victim may apply for a grant within one year [2].",
        PASSAGES,
        hebrew=False,
        similarity=sim,
    )
    row = rep["sentences"][0]
    assert (
        rep["method"] == "embedding" and row["best"] == 2 and row["level"] == "strong"
    )
    assert row["embedding"] == 0.9 and row["cited_holds"] is True


def test_a_failing_embedder_never_breaks_the_report():
    def boom(sentences, passages):
        raise RuntimeError("model not loaded")

    rep = support.analyse(
        "The victim may apply for a grant within one year.",
        PASSAGES,
        hebrew=False,
        similarity=boom,
    )
    assert rep["method"] == "lexical" and rep["sentences"]  # falls back, does not raise


def test_the_report_says_its_thresholds_are_not_calibrated():
    assert (
        support.analyse("הנפגע זכאי לקבל מידע על ההליך הפלילי.", PASSAGES)["calibrated"]
        is False
    )


@pytest.mark.parametrize("answer", ["", "   ", "[[SUMMARY]]"])
def test_an_empty_answer_gives_an_empty_report(answer):
    rep = support.analyse(answer, PASSAGES)
    assert rep["sentences"] == [] and rep["counts"] == {
        "strong": 0,
        "medium": 0,
        "none": 0,
    }
