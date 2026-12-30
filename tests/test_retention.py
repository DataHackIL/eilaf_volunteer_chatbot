"""Saved data is deleted once it is older than the retention window — and only then."""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.i18n import EnglishText, HebrewText
from app.whatsapp import config, conversation, retention
from app.whatsapp.retention import purge_directory
from app.whatsapp.sessions import SessionStore
from app.whatsapp.users import SQLiteUserStore

NOW = datetime(2026, 10, 29, 12, 0, tzinfo=UTC)


def _put(root: Path, rel: str, text: str = "{}") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _day(days_ago: int) -> str:
    return (NOW - timedelta(days=days_ago)).strftime("%Y/%m/%d")


def test_old_conversations_go_and_recent_ones_stay(tmp_path):
    old = _put(tmp_path, f"chats/{_day(91)}/1-a.json")
    edge = _put(tmp_path, f"chats/{_day(89)}/2-b.json")
    new = _put(tmp_path, f"reports/{_day(1)}/3-c.json")
    logs = _put(tmp_path, f"logs/{_day(120)}/x.log")
    result = purge_directory(tmp_path, 90, NOW)
    assert sorted(result.files) == sorted(
        [f"chats/{_day(91)}/1-a.json", f"logs/{_day(120)}/x.log"]
    )
    assert not old.exists() and not logs.exists() and edge.exists() and new.exists()
    assert not (
        tmp_path / "chats" / _day(91)
    ).exists()  # the emptied date folders went too


def test_a_file_without_a_dated_path_is_judged_by_its_mtime(tmp_path):
    f = _put(tmp_path, "misc/notes.txt")
    os.utime(f, ((NOW - timedelta(days=200)).timestamp(),) * 2)
    g = _put(tmp_path, "misc/fresh.txt")
    os.utime(g, ((NOW - timedelta(days=2)).timestamp(),) * 2)
    purge_directory(tmp_path, 90, NOW)
    assert not f.exists() and g.exists()


def _line(days_ago, **extra):
    return json.dumps({"at": (NOW - timedelta(days=days_ago)).isoformat(), **extra})


def test_jsonl_files_are_trimmed_record_by_record(tmp_path):
    path = _put(
        tmp_path,
        "feedback/feedback.jsonl",
        "\n".join(
            [_line(100, q="old"), _line(10, q="new"), "not json", _line(95, q="old2")]
        )
        + "\n",
    )
    result = purge_directory(tmp_path, 90, NOW)
    assert result.records == 2
    kept = path.read_text(encoding="utf-8").splitlines()
    assert len(kept) == 2 and '"new"' in kept[0] and kept[1] == "not json"


def test_a_jsonl_with_only_old_records_is_removed(tmp_path):
    path = _put(tmp_path, "feedback/cases.jsonl", _line(200) + "\n")
    purge_directory(tmp_path, 90, NOW)
    assert not path.exists()


def test_cases_can_be_kept_past_the_window(tmp_path):
    cases = _put(tmp_path, "feedback/cases.jsonl", _line(200) + "\n")
    fb = _put(tmp_path, "feedback/feedback.jsonl", _line(200) + "\n")
    purge_directory(tmp_path, 90, NOW, keep_cases=True)
    assert cases.exists() and not fb.exists()


def test_zero_days_or_a_missing_directory_deletes_nothing(tmp_path):
    f = _put(tmp_path, f"chats/{_day(500)}/a.json")
    assert not purge_directory(tmp_path, 0, NOW)
    assert f.exists()
    assert not purge_directory(tmp_path / "nope", 90, NOW)


def test_it_never_leaves_the_directory_it_was_given(tmp_path):
    outside = _put(tmp_path, "outside/keep.txt")
    os.utime(outside, ((NOW - timedelta(days=999)).timestamp(),) * 2)
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(tmp_path / "outside", target_is_directory=True)
    purge_directory(root, 90, NOW)
    assert outside.exists()


def test_user_records_and_sessions_are_pruned(tmp_path):
    users = SQLiteUserStore(tmp_path / "u.sqlite")
    users.touch("old", "he", (NOW - timedelta(days=200)).date().isoformat())
    users.touch("new", "he", datetime.now(UTC).date().isoformat())
    assert users.purge_older_than(90) == 1 and users.get("new") and not users.get("old")
    sessions = SessionStore(tmp_path / "s.sqlite", ttl=3600)
    sessions.save("a", {"x": 1}, now=1000)
    assert sessions.purge_older_than(90) == 1


def test_run_once_uses_the_configured_window(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "RETENTION_DAYS", 30)
    monkeypatch.setattr(config, "RETENTION_KEEP_CASES", False)
    monkeypatch.setattr(retention, "datetime", datetime)  # real clock
    stale = _put(tmp_path, "chats/2000/01/01/old.json")
    fresh = _put(tmp_path, f"chats/{datetime.now(UTC):%Y/%m/%d}/new.json")
    assert retention.run_once().files == ["chats/2000/01/01/old.json"]
    assert not stale.exists() and fresh.exists()


def test_the_background_purge_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "RETENTION_DAYS", 0)
    assert retention.start_background() is None


def test_the_notice_says_how_long_conversations_are_kept(monkeypatch):
    monkeypatch.setattr(config, "RETENTION_DAYS", 90)
    notice = conversation._dev_notice(conversation.Language.ENGLISH)
    assert notice.startswith(EnglishText.DEV_NOTICE.value) and "90 days" in notice
    assert "90" in conversation._dev_notice(conversation.Language.HEBREW)
    monkeypatch.setattr(config, "RETENTION_DAYS", 0)
    assert (
        conversation._dev_notice(conversation.Language.HEBREW)
        == HebrewText.DEV_NOTICE.value
    )


def test_the_grounding_log_at_the_top_level_is_trimmed_by_record_not_kept_while_it_is_written_to(
    tmp_path,
):
    old = {"at": (NOW - timedelta(days=100)).isoformat(), "question": "ישן"}
    new = {"at": (NOW - timedelta(days=2)).isoformat(), "question": "חדש"}
    path = _put(
        tmp_path,
        "grounding.jsonl",
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (old, new)) + "\n",
    )
    result = purge_directory(tmp_path, 90, now=NOW)
    assert result.records == 1
    assert "ישן" not in path.read_text(encoding="utf-8") and "חדש" in path.read_text(
        encoding="utf-8"
    )
