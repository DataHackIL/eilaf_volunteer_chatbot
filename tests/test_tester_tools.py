"""The tester's view: delivery previews, answer traces, saved cases, reruns."""

from __future__ import annotations

import csv
import importlib.util
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.channels import preview, twilio_channel, web
from app.whatsapp import config, conversation, server
from app.whatsapp.conversation import Reply
from chatbot.rag.documents.documents import Document

_spec = importlib.util.spec_from_file_location(
    "rerun_cases", Path(__file__).resolve().parents[1] / "scripts" / "rerun_cases.py"
)
rerun_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rerun_cases)


class _Gen:
    fail = False

    def generate(self, query, contexts, language="Hebrew"):
        if self.fail:
            raise RuntimeError("quota exceeded")
        return f"answer to {query}"


class _Pipe:
    def __init__(self):
        self.generator = _Gen()

    def retrieve(self, query, facts=None, context=None, **kwargs):
        return [
            Document(
                text="סעיף ראשון " * 100,
                source="benefits.json",
                id="benefits.json#3",
                citations=[{"text": "מדריך", "url": "https://example.org/g"}],
            ),
            Document(text="סעיף שני", source="law.json", id="law.json#1"),
        ]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    pipe = _Pipe()
    monkeypatch.setattr(conversation, "get_pipeline", lambda: pipe)
    monkeypatch.setattr(config, "USER_SALT", "")
    monkeypatch.setattr(config, "IS_DEV", False)
    monkeypatch.setattr(config, "IS_PROD", False)
    monkeypatch.setattr(config, "CHANNELS", frozenset({"web"}))
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 0)
    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    conversation._SESSIONS.clear()
    yield pipe
    conversation._SESSIONS.clear()


@pytest.fixture
def client():
    return TestClient(server.app)


def _ask(client, text="מה הזכויות שלי?"):
    sid = client.post("/chat/message", json={}).json()["session"]
    return sid, client.post("/chat/message", json={"session": sid, "text": text}).json()


# --- trace ---------------------------------------------------------------------


def test_an_answer_carries_its_trace(client):
    _sid, data = _ask(client)
    trace = data["trace"]
    assert trace["query"] == "מה הזכויות שלי?"
    assert [p["source"] for p in trace["passages"]] == ["benefits.json", "law.json"]
    assert trace["passages"][0]["citations"] == ["מדריך (https://example.org/g)"]
    assert len(trace["passages"][0]["text"]) <= 600
    assert trace["retrieve_ms"] >= 0 and trace["generate_ms"] >= 0
    assert trace["generator_error"] is None


def test_the_trace_says_which_passage_each_sentence_rests_on(client, _isolated):
    # Passage 1 is "סעיף ראשון" repeated (2 of the first sentence's 3 words); the second sentence is nowhere in the sources.
    _isolated.generator.generate = lambda *a, **k: (
        "[[SUMMARY]]סעיף ראשון בהחלט [1]. הנפגע מקבל רכב חדש ודירה בחינם בכל עיר [2]."
    )
    _sid, data = _ask(client)
    support = data["trace"]["support"]
    first, second = support["sentences"]
    assert first["level"] == "strong" and first["best"] == 1 and first["cited"] == [1]
    assert second["level"] == "none" and second["cited"] == [2]
    assert support["counts"]["none"] == 1 and support["method"] == "lexical"
    assert (
        "support_input" not in data["trace"]
    )  # the raw input is for the server, not the page


def test_the_public_never_gets_the_support_report(client, monkeypatch):
    monkeypatch.setattr(config, "STAFF_OPEN", False)
    monkeypatch.setattr(config, "STAFF_TOKEN", "x" * 24)
    assert _ask(client)[1]["trace"] is None


def test_a_turn_that_made_no_answer_has_no_trace(client):
    sid, _ = _ask(client)
    greeting = client.post("/chat/message", json={}).json()
    assert greeting["trace"] is None
    # nor does a button tap that re-asks, and the earlier trace is not repeated
    again = client.post(
        "/chat/message", json={"session": sid, "button_id": "refine"}
    ).json()
    assert again["trace"] is None


def test_the_trace_is_given_once(client):
    sid, _ = _ask(client)
    assert conversation.take_trace(f"web:{sid}") is None


def test_a_generator_failure_is_visible_to_the_tester(client, _isolated):
    _isolated.generator.fail = True
    _sid, data = _ask(client)
    assert "RuntimeError: quota exceeded" in data["trace"]["generator_error"]
    assert data["trace"]["passages"]  # retrieval still worked


# --- delivery preview ----------------------------------------------------------


def test_a_reply_is_previewed_as_each_channel_would_send_it():
    reply = Reply(
        "ממליץ לבדוק", buttons=[("refine", "הוספת פרטים"), ("sources:1", "הצגת מקורות")]
    )
    shown = preview.delivery(reply)
    assert shown["meta"]["buttons"] == [
        {"id": "refine", "title": "הוספת פרטים"},
        {"id": "sources:1", "title": "הצגת מקורות"},
    ]
    # Twilio's side is the channel's own rendering, not a copy of it.
    assert shown["twilio"]["pieces"] == twilio_channel.split_body(
        twilio_channel.render(reply)
    )
    assert "1. הוספת פרטים" in shown["twilio"]["pieces"][0]


def test_meta_preview_shows_the_split_the_sender_makes():
    long_text = Reply("א " * 3000)
    assert len(preview.meta(long_text)["pieces"]) > 1
    assert any("messages" in w for w in preview.meta(long_text)["warnings"])
    assert preview.meta(Reply("א" * 4000))["warnings"] == []
    heavy = Reply("א " * 600, buttons=[("a", "x")])
    assert len(preview.meta(heavy)["pieces"]) > 1
    assert preview.meta(Reply("א" * 1000, buttons=[("a", "x")]))["warnings"] == []


def test_meta_sender_splits_to_stay_inside_cloud_api_limits(monkeypatch):
    from app.whatsapp import client

    sent = []
    monkeypatch.setattr(
        client, "send_text", lambda to, body: sent.append(("text", body))
    )
    monkeypatch.setattr(
        client, "send_buttons", lambda to, body, b: sent.append(("buttons", body))
    )
    client.send_reply("1", "שלום " * 2000, [("a", "כן")])
    assert all(len(b) <= 1024 for _k, b in sent)
    assert [k for k, _ in sent][-1] == "buttons" and [k for k, _ in sent].count(
        "buttons"
    ) == 1
    sent.clear()
    client.send_reply("1", "שלום " * 2000)
    assert all(k == "text" and len(b) <= 4096 for k, b in sent) and len(sent) > 1
    sent.clear()
    client.send_reply("1", "קצר", [("a", "כן")])
    assert sent == [("buttons", "קצר")]


def test_meta_buttons_are_limited_and_truncated_like_the_sender_does():
    reply = Reply(
        "שלום", buttons=[(str(i), "כותרת ארוכה מאוד מאוד מאוד") for i in range(5)]
    )
    sent = preview.meta(reply)
    assert len(sent["buttons"]) == 3 and all(
        len(b["title"]) <= 20 for b in sent["buttons"]
    )
    assert len(sent["warnings"]) == 2


def test_twilio_splits_a_long_answer_into_numbered_pieces():
    pieces = preview.twilio(Reply("משפט. " * 600))["pieces"]
    assert len(pieces) > 1 and all(len(p) <= twilio_channel.MAX_BODY for p in pieces)


def test_the_web_response_carries_the_previews(client):
    _sid, data = _ask(client)
    assert all({"meta", "twilio"} <= r["delivery"].keys() for r in data["replies"])


# --- saved cases ---------------------------------------------------------------


def _case(client, **over):
    payload = {
        "verdict": "wrong",
        "question": "כמה מגיע?",
        "answer": "אלף",
        "note": "הסכום לא מופיע",
        "sources": ["benefits.json#3"],
        "retrieve_ms": 120,
        "generate_ms": 900,
        "lang": "he",
        **over,
    }
    return client.post(
        "/chat/case",
        json=payload,
        headers={"Cf-Access-Authenticated-User-Email": "tester@example.org"},
    )


def test_a_case_is_saved_and_exported_for_excel(client, tmp_path, monkeypatch):
    monkeypatch.setattr(
        config, "TRUST_ACCESS_HEADER", True
    )  # a developer machine: the header is believed
    assert _case(client).status_code == 200
    assert _case(client, verdict="ok", question="שאלה שנייה").status_code == 200
    res = client.get("/chat/cases.csv")
    assert res.status_code == 200 and "attachment" in res.headers["content-disposition"]
    assert res.content.startswith("﻿".encode())  # Excel reads it as UTF-8
    rows = list(csv.DictReader(io.StringIO(res.content.decode("utf-8-sig"))))
    assert [r["verdict"] for r in rows] == ["wrong", "ok"]
    assert rows[0]["question"] == "כמה מגיע?" and rows[0]["who"] == "tester@example.org"
    assert rows[0]["sources"] == "benefits.json#3" and rows[0]["retrieve_ms"] == "120"


def test_an_export_with_no_cases_is_just_the_header(client):
    rows = list(
        csv.reader(
            io.StringIO(client.get("/chat/cases.csv").content.decode("utf-8-sig"))
        )
    )
    assert len(rows) == 1 and rows[0][0] == "id"


@pytest.mark.parametrize(
    "cell", ['=HYPERLINK("http://evil")', "+1+1", "-2", "@SUM(A1)"]
)
def test_text_that_would_be_a_spreadsheet_formula_is_neutralised(client, cell):
    _case(client, question=cell, note=cell, answer=cell)
    rows = list(
        csv.DictReader(
            io.StringIO(client.get("/chat/cases.csv").content.decode("utf-8-sig"))
        )
    )
    assert all(rows[0][c].startswith("'") for c in ("question", "note", "answer"))


def test_a_torn_line_does_not_take_the_export_down(client, tmp_path):
    _case(client)
    with web._cases_file().open("a", encoding="utf-8") as fh:
        fh.write('{"verdict": "ok", "quest\n')
    assert client.get("/chat/cases.csv").status_code == 200


@pytest.mark.parametrize(
    "bad",
    [
        {"verdict": "great"},
        {"question": ""},
        {"note": "x" * 1001},
        {"sources": ["s"] * 41},
        {"retrieve_ms": -1},
    ],
)
def test_a_malformed_case_is_refused(client, bad):
    assert _case(client, **bad).status_code == 422
    assert not web._cases_file().exists()


def test_cases_share_the_feedback_rate_limit(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 2)
    assert [_case(client).status_code for _ in range(3)] == [200, 200, 429]


def test_cases_are_404_when_web_is_off(client, monkeypatch):
    monkeypatch.setattr(config, "CHANNELS", frozenset({"twilio"}))
    assert _case(client).status_code == 404
    assert client.get("/chat/cases.csv").status_code == 404


def test_ratings_and_scenario_are_saved_and_exported(client):
    assert (
        _case(client, ratings={"accurate": 4, "tone": 2}, scenario="s3").status_code
        == 200
    )
    row = list(
        csv.DictReader(
            io.StringIO(client.get("/chat/cases.csv").content.decode("utf-8-sig"))
        )
    )[0]
    assert (
        row["rate_accurate"] == "4"
        and row["rate_tone"] == "2"
        and row["rate_complete"] == ""
        and row["scenario"] == "s3"
    )


@pytest.mark.parametrize("bad", [{"accurate": 6}, {"accurate": 0}, {"colour": 3}])
def test_a_rating_outside_one_to_five_is_refused(client, bad):
    assert _case(client, ratings=bad).status_code == 422


def test_cases_are_listed_newest_first_for_the_review_page(client):
    _case(client, question="ראשונה")
    _case(client, question="שנייה")
    with web._cases_file().open("a", encoding="utf-8") as fh:
        fh.write("not json\n")
    data = client.get("/chat/cases").json()
    assert [c["question"] for c in data] == ["שנייה", "ראשונה"]
    assert client.get("/chat/cases?limit=1").json()[0]["question"] == "שנייה"
    page = client.get("/chat/review")
    assert page.status_code == 200 and "סקירת מקרי בדיקה" in page.text
    assert "script-src 'unsafe-inline'" in page.headers["content-security-policy"]


# --- rerun ----------------------------------------------------------------------


class _Rerun:
    def __init__(self, ids, answer="answer to {q}"):
        self.ids, self.answer, self.generator = ids, answer, self

    def retrieve(self, query, *a, **k):
        return [Document(text="t", source=i.split("#")[0], id=i) for i in self.ids]

    def generate(self, query, contexts, language="Hebrew"):
        return self.answer.format(q=query)


def _saved(question, answer, sources, verdict="ok"):
    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "verdict": verdict,
    }


def test_a_rerun_flags_changed_sources_and_answers():
    cases = [
        _saved("same", "answer to same", ["a.json#1"], "ok"),
        _saved("moved", "old text entirely", ["a.json#1", "b.json#2"], "wrong"),
    ]
    rows = {r["question"]: r for r in rerun_cases.rerun(cases, _Rerun(["a.json#1"]))}
    assert (
        rows["same"]["sources_same"] is True
        and rows["same"]["answer_similarity"] == 1.0
    )
    assert (
        rows["moved"]["sources_same"] is False
        and rows["moved"]["sources_dropped"] == "b.json#2"
    )
    assert rows["moved"]["answer_similarity"] < 0.5


def test_sources_a_new_corpus_adds_are_reported():
    (row,) = rerun_cases.rerun(
        [_saved("q", "answer to q", ["a.json#1"])], _Rerun(["a.json#1", "c.json#9"])
    )
    assert row["sources_added"] == "c.json#9" and not row["sources_same"]


def test_what_a_person_should_read_first_comes_first():
    cases = [
        _saved("fine", "answer to fine", ["a.json#1"], "ok"),
        _saved("bad", "x", ["a.json#1"], "wrong"),
    ]
    rows = rerun_cases.rerun(cases, _Rerun(["a.json#1"]))
    assert [r["question"] for r in rows] == ["bad", "fine"]


def test_one_failing_case_does_not_stop_the_run():
    class Boom(_Rerun):
        def retrieve(self, query, *a, **k):
            if query == "boom":
                raise RuntimeError("index offline")
            return super().retrieve(query)

    rows = rerun_cases.rerun(
        [_saved("boom", "", []), _saved("fine", "answer to fine", ["a.json#1"])],
        Boom(["a.json#1"]),
    )
    by_q = {r["question"]: r for r in rows}
    assert (
        "index offline" in by_q["boom"]["new_answer"]
        and by_q["fine"]["new_answer"] == "answer to fine"
    )


def test_load_cases_skips_junk(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"question": "a"}\n\nnot json\n{"verdict": "ok"}\n{"question": "b"}\n',
        encoding="utf-8",
    )
    assert [c["question"] for c in rerun_cases.load_cases(path)] == ["a", "b"]


def test_the_rerun_csv_is_formula_safe():
    out = io.StringIO()
    rerun_cases.write_csv(
        rerun_cases.rerun([_saved("=1+1", "=2", [])], _Rerun([], answer="=cmd")), out
    )
    body = list(csv.reader(io.StringIO(out.getvalue())))[1]
    assert all(not c.startswith("=") for c in body)


# --- the case screen: grounding before/after, guided checks, handling -------------------

GROUNDING = {
    "mode": "enforce",
    "before": 'מגיע 99999 ש"ח. ת.ז. 123456782',
    "after": "",
    "removed": [{"figure": "99999", "sentence": 'מגיע 99999 ש"ח', "reason": "absent"}],
    "withheld": True,
    "answer_language": "ar",
    "source_language": "he",
    "checks_run": ["figure", "unit", "condition"],
    "checks_skipped": ["topic"],
}


def test_a_case_keeps_the_grounding_the_checks_and_what_should_have_been_said(client):
    res = _case(
        client,
        grounding=GROUNDING,
        checklist={"answers": "yes", "supported": "unsure"},
        expected="אין לציין סכום",
    )
    assert res.status_code == 200 and res.json()["id"]
    case = client.get("/chat/cases").json()[0]
    assert case["id"] == res.json()["id"] and case["status"] == "new"
    assert case["grounding"]["removed"][0]["reason"] == "absent" and case["grounding"][
        "checks_skipped"
    ] == ["topic"]
    assert (
        case["checklist"] == {"answers": "yes", "supported": "unsure"}
        and case["expected"] == "אין לציין סכום"
    )
    assert "123456782" not in case["grounding"]["before"]  # scrubbed like the answer


def test_a_checklist_answer_outside_yes_no_unsure_is_refused(client):
    assert _case(client, checklist={"answers": "maybe"}).status_code == 422
    assert _case(client, checklist={"other": "yes"}).status_code == 422


def test_handling_a_finding_is_tracked_without_rewriting_the_case(client, tmp_path):
    cid = _case(client).json()["id"]
    assert (
        client.post(
            "/chat/case/triage",
            json={
                "id": cid,
                "status": "in_progress",
                "severity": "high",
                "owner": "דנה",
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/chat/case/triage",
            json={"id": cid, "status": "awaiting_retest", "fix": "תוקן הפרומפט"},
        ).status_code
        == 200
    )
    case = client.get("/chat/cases").json()[0]
    assert (
        case["status"] == "awaiting_retest"
        and case["severity"] == "high"
        and case["owner"] == "דנה"
        and case["fix"] == "תוקן הפרומפט"
    )
    assert (
        client.post(
            "/chat/case/triage",
            json={"id": cid, "retest": "passed", "status": "closed"},
        ).status_code
        == 200
    )
    case = client.get("/chat/cases").json()[0]
    assert case["status"] == "closed" and case["retest"] == "passed"
    rows = list(
        csv.DictReader(
            io.StringIO(client.get("/chat/cases.csv").content.decode("utf-8-sig"))
        )
    )
    assert rows[0]["status"] == "closed" and rows[0]["owner"] == "דנה"


def test_a_bad_triage_is_refused(client):
    assert (
        client.post(
            "/chat/case/triage", json={"id": "zz", "status": "closed"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/chat/case/triage", json={"id": "abcdef12", "status": "done"}
        ).status_code
        == 422
    )


def test_the_grounding_report_says_why_each_figure_went():
    from app.whatsapp import answer

    src = ["בקשה בתוך 30 ימים. מענק לטיפול רפואי 5000 שקלים."]
    _, _, d = answer.ground_report('הסכום 777 ש"ח.', src)
    assert d[0]["reason"] == "absent"
    _, _, d = answer.ground_report("עד 30 שקלים.", src)
    assert d[0]["reason"] == "unit"
    _, _, d = answer.ground_report("מענק לדיור 5000 שקלים.", src)
    assert d[0]["reason"] == "topic"
    out, _, d = answer.ground_report("מגיע מענק. מותנה בהגשה בתוך 77 ימים.", src)
    assert out == "" and d[0]["reason"] == "condition"


def test_the_trace_shows_the_grounding_and_keeps_the_sources_when_the_answer_is_withheld(
    monkeypatch, tmp_path
):
    from app.whatsapp import conversation as c
    from chatbot.rag.documents.documents import Document

    class G:
        def generate(self, q, ctx, lang="Hebrew"):
            return '[[SUMMARY]]\nמגיעים לך 99,999 ש"ח.'

    class P:
        generator = G()

        def retrieve(self, q, facts=None, context=None, **kw):
            return [Document(text="הסיוע ניתן לפי תנאים.", source="s", id="s#0")]

    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "GROUND_NUMBERS", True)
    monkeypatch.setattr(config, "GROUND_MODE", "enforce")
    monkeypatch.setattr(config, "CLARIFY", False)
    monkeypatch.setattr(c, "get_pipeline", lambda: P())
    monkeypatch.setattr(c, "get_user_store", lambda: None)
    c._SESSIONS.clear()
    c.handle_message("tr1", text="שלום")
    c.handle_message("tr1", text="מה מגיע לי אחרי פציעה קשה בעבודה")
    trace = c.take_trace("tr1")
    g = trace["grounding"]
    assert (
        g["withheld"]
        and g["removed"][0]["figure"] == "99,999"
        and "99,999" in g["before"]
        and g["after"] == ""
    )
    assert g["checks_skipped"] == [] and "topic" in g["checks_run"]
    assert [p["id"] for p in trace["passages"]] == ["s#0"]


def test_lines_that_are_json_but_not_cases_do_not_break_the_export_or_the_list(
    client, tmp_path
):
    assert _case(client).status_code == 200
    path = web._cases_file()
    path.write_text(
        path.read_text(encoding="utf-8") + 'null\n[]\n123\n"x"\n', encoding="utf-8"
    )
    assert client.get("/chat/cases.csv").status_code == 200
    assert (
        client.get("/chat/cases").status_code == 200
        and len(client.get("/chat/cases").json()) == 1
    )
