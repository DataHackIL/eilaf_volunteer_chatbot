"""The reading flow: layers, the next-step button, the helped / didn't-help vote, and an
opening message that is already a question."""

from __future__ import annotations

import json

import pytest

from app.i18n import TEXTS, Language
from app.whatsapp import config, conversation, retention, votes
from tests.test_next_steps import (  # noqa: F401  (helpers)
    TAGGED,
    TaggedGen,
    _ids,
    _tagged,
)

Q = "מה מגיע לי אחרי פציעה קשה בעבודה"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "IS_DEV", False)
    monkeypatch.setattr(config, "USER_SALT", "")
    monkeypatch.setattr(config, "GROUND_NUMBERS", False)
    conversation._SESSIONS.clear()
    yield
    conversation._SESSIONS.clear()


def _answered(monkeypatch, who="u1"):
    _tagged(monkeypatch)
    conversation.handle_message(who, text="שלום")
    return conversation.handle_message(who, text=Q)


def _votes():
    p = votes.path()
    return (
        [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        if p.exists()
        else []
    )


# --- layers -------------------------------------------------------------------------


def test_next_step_sends_only_the_how_to_section_then_asks_for_a_rating(monkeypatch):
    _answered(monkeypatch)
    replies = conversation.handle_message("u1", button_id="next:1")
    assert [r.body.split("\n")[0] for r in replies] == ["*איך מגישים*"]
    assert "ממלאים טופס" in replies[0].body and "קצבה" not in replies[0].body
    assert _ids(replies[-1]) == ["fb:1:up", "fb:1:down", "more:1"]


def test_more_offers_add_details_and_sources(monkeypatch):
    _answered(monkeypatch)
    assert _ids(conversation.handle_message("u1", button_id="more:1")[0]) == [
        "refine",
        "sources:1",
    ]
    assert _ids(conversation.handle_message("u1", button_id="more:99")[0]) == ["refine"]


def test_an_answer_without_a_how_to_section_has_no_next_button(monkeypatch):
    _tagged(monkeypatch, "[[SUMMARY]]\nסיכום\n[[CAVEATS]]\nהערה")
    conversation.handle_message("u2", text="שלום")
    replies = conversation.handle_message("u2", text=Q)
    assert _ids(replies[0]) == ["details:1", "more:1"]
    assert (
        conversation.handle_message("u2", button_id="next:1")[0].body
        == TEXTS[Language.HEBREW].NEXT_STEP_UNAVAILABLE.value
    )


def test_a_stale_next_or_garbage_button_is_harmless(monkeypatch):
    _answered(monkeypatch)
    for b in ("next:77", "next:x", "more:", "fb:", "fb:x:up", "fb:1:sideways", "fb:1"):
        assert conversation.handle_message("u1", button_id=b)


def test_every_new_button_fits_the_channel_limit_in_every_language():
    for lang in Language:
        t = TEXTS[lang]
        for name in (
            "NEXT_STEP_BUTTON",
            "MORE_BUTTON",
            "HELPED_BUTTON",
            "NOT_HELPED_BUTTON",
            "DETAILS_BUTTON",
        ):
            assert len(getattr(t, name).value) <= 20, (lang, name)


# --- the vote -------------------------------------------------------------------------


def test_a_vote_records_ids_and_scores_but_no_text_outside_dev(monkeypatch):
    _answered(monkeypatch)
    reply = conversation.handle_message("u1", button_id="fb:1:up")
    assert reply[0].body == TEXTS[Language.HEBREW].FEEDBACK_THANKS.value
    (row,) = _votes()
    assert (
        row["helpful"] is True
        and row["lang"] == "he"
        and "question" not in row
        and "at" in row
    )
    assert Q not in json.dumps(row, ensure_ascii=False)


def test_in_dev_the_question_is_kept_so_a_helped_answer_can_join_the_eval_set(
    monkeypatch,
):
    monkeypatch.setattr(config, "IS_DEV", True)
    _tagged(monkeypatch)
    conversation.handle_message("u3", text="שלום")
    conversation.handle_message("u3", text=Q)
    conversation.handle_message("u3", button_id="fb:1:up")
    assert _votes()[0]["question"] == Q


def test_one_vote_per_answer_and_not_helped_offers_to_add_details(monkeypatch):
    _answered(monkeypatch)
    down = conversation.handle_message("u1", button_id="fb:1:down")
    assert _ids(down[0]) == ["refine"]
    conversation.handle_message(
        "u1", button_id="fb:1:up"
    )  # a second tap on the same answer
    assert [v["helpful"] for v in _votes()] == [False]
    # Having voted, the next reading no longer asks again.
    assert _ids(conversation.handle_message("u1", button_id="next:1")[-1]) == ["more:1"]


def test_a_vote_on_an_answer_the_bot_no_longer_holds_is_thanked_and_not_stored(
    monkeypatch,
):
    _answered(monkeypatch)
    conversation.handle_message("u1", button_id="fb:42:up")
    assert _votes() == []


def test_votes_are_trimmed_by_retention_like_the_other_feedback(monkeypatch, tmp_path):
    from datetime import UTC, datetime, timedelta

    p = votes.path()
    p.parent.mkdir(parents=True)
    old = (datetime.now(UTC) - timedelta(days=200)).isoformat()
    p.write_text(json.dumps({"at": old, "helpful": True}) + "\n")
    assert retention.purge_directory(tmp_path, 90).records == 1


# --- the opening ----------------------------------------------------------------------


def test_a_first_message_that_is_a_question_is_answered_at_once(monkeypatch):
    _tagged(monkeypatch)
    replies = conversation.handle_message("o1", text=Q)
    assert len(replies) == 2
    assert replies[0].body == TEXTS[Language.HEBREW].OPENING_NOTE.value
    assert _ids(replies[0]) == ["lang:ar", "lang:en"]
    assert "קצבה חודשית" in replies[1].body and _ids(replies[1])[0] == "details:1"


def test_the_opening_answer_is_in_the_language_of_the_question(monkeypatch):
    _tagged(monkeypatch)
    replies = conversation.handle_message(
        "o2", text="What am I entitled to after a serious injury at work"
    )
    assert (
        replies[0].body == TEXTS[Language.ENGLISH].OPENING_NOTE.value
        and len(replies) == 2
    )


@pytest.mark.parametrize(
    "text",
    [
        "שלום",
        "היי מה קורה",
        "hello there my friend how are you",
        "שלום מה שלומך היום",
        "מה?",
        "ok",
    ],
)
def test_a_greeting_or_a_short_message_still_gets_the_welcome(monkeypatch, text):
    _tagged(monkeypatch)
    replies = conversation.handle_message("o3", text=text)
    assert len(replies) == 1 and all(i.startswith("lang:") for i in _ids(replies[0]))
    assert conversation._SESSIONS["o3"].answers == 0


def test_under_dev_the_welcome_with_the_notice_comes_first(monkeypatch):
    monkeypatch.setattr(config, "IS_DEV", True)
    _tagged(monkeypatch)
    replies = conversation.handle_message("o4", text=Q)
    assert len(replies) == 1 and conversation._SESSIONS["o4"].answers == 0


def test_ask_first_makes_exactly_one_model_call(monkeypatch):
    p = _tagged(monkeypatch)
    calls = []
    inner = p.generator.generate
    p.generator.generate = lambda *a, **k: calls.append(1) or inner(*a, **k)
    replies = conversation.ask_first("o5", Q)
    assert len(calls) == 1 and "קצבה חודשית" in replies[0].body
    assert conversation._SESSIONS["o5"].answers == 1


def test_after_the_opening_answer_the_conversation_continues_normally(monkeypatch):
    _tagged(monkeypatch)
    conversation.handle_message("o6", text=Q)
    again = conversation.handle_message("o6", text="ומה לגבי הילדים שלי")
    assert len(again) == 1 and conversation._SESSIONS["o6"].answers == 2


# --- reports and the eval set ---------------------------------------------------------


def test_helped_votes_with_a_question_become_gold_and_the_weekly_report_counts_votes(
    tmp_path,
):
    import importlib.util
    from datetime import UTC, datetime
    from pathlib import Path

    def load(name):
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    now = datetime.now(UTC).isoformat()
    rows = [
        {
            "at": now,
            "helpful": True,
            "question": "שאלה א",
            "sources": ["a.json#1", ""],
            "best_similarity": 0.9,
        },
        {
            "at": now,
            "helpful": True,
            "question": "שאלה א",
            "sources": ["a.json#1"],
        },  # duplicate question
        {
            "at": now,
            "helpful": False,
            "question": "שאלה ב",
            "sources": ["b.json#2"],
            "best_similarity": 0.7,
        },
        {"at": now, "helpful": True, "sources": ["c.json#3"]},  # no question stored
    ]
    path = tmp_path / "votes.jsonl"
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\ngarbage\n",
        encoding="utf-8",
    )
    gold = load("eval_retrieval").gold_from_votes(path)
    assert gold == [{"question": "שאלה א", "expect": ["a.json#1"]}]
    text = load("weekly_report").build_report(tmp_path, 7)
    assert "4 votes, 75% helped" in text and "b.json#2 (1)" in text
