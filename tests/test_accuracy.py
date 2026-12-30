"""Accuracy guards: figures must come from the sources, far matches are refused, and
a non-Hebrew question can be retrieved through its Hebrew translation."""

from __future__ import annotations

import numpy as np
import pytest

from app.i18n import TEXTS, Language
from app.whatsapp import answer, config, conversation
from chatbot.rag.documents.documents import Document
from chatbot.rag.pipeline import RAGPipeline

SRC = [
    'הסיוע הוא עד 5,000 ש"ח. לפרטים התקשרו ל-1-800-123-456. התביעה תוגש בתוך 30 ימים.'
]


def test_a_figure_from_the_sources_is_kept():
    text = 'הסיוע הוא עד 5000 ש"ח. התקשרו ל-1800123456.'
    assert answer.ground_numbers(text, SRC) == (text, [])


def test_an_invented_figure_removes_only_its_sentence():
    text = 'הסיוע הוא עד 5,000 ש"ח. הסכום הנוסף הוא 12,000 ש"ח. פנו אלינו.'
    out, removed = answer.ground_numbers(text, SRC)
    assert out == 'הסיוע הוא עד 5,000 ש"ח. פנו אלינו.' and removed == ["12,000"]


def test_a_range_is_grounded_by_its_parts_and_single_digits_are_ignored():
    out, removed = answer.ground_numbers("יש להגיש בתוך 30-30 ימים, ב-3 שלבים.", SRC)
    assert removed == [] and "3 שלבים" in out


def test_arabic_digits_are_compared_as_digits():
    out, removed = answer.ground_numbers("المبلغ ٥٠٠٠ شيكل", ["until 5000 NIS"])
    assert removed == []


def test_tags_survive_and_each_section_is_checked():
    text = '[[SUMMARY]]סיכום 5,000\n[[ENTITLEMENTS]]זכות של 99,999 ש"ח\nעוד שורה\n[[CAVEATS]]תנאי'
    out, removed = answer.ground_numbers(text, SRC)
    assert (
        removed == ["99,999"]
        and out.count("[[") == 3
        and "99,999" not in out
        and "עוד שורה" in out
    )
    assert answer.parse_sections(out)["SUMMARY"] == "סיכום 5,000"


def test_if_everything_would_go_nothing_unsupported_is_shown():
    out, removed = answer.ground_numbers('הסכום 77,777 ש"ח.', SRC)
    assert out == "" and removed == ["77,777"]


def test_a_figure_needs_the_same_unit_in_the_source():
    src = ['יש להגיש בקשה בתוך 50 ימים. הסיוע עד 5,000 ש"ח, תוספת 30 אחוז.']
    assert answer.ground_numbers("בתוך 50 ימים", src)[1] == []
    assert answer.ground_numbers("גובה המענק 50 שקלים", src)[1] == ["50"]
    assert answer.ground_numbers("עד 5000 שקלים ועוד 30%", src)[1] == []
    assert answer.ground_numbers("עד 5000 ימים", src)[1] == ["5000"]


def test_a_decimal_is_not_the_same_figure_without_its_point():
    assert answer.ground_numbers('השכר 150 ש"ח', ['השכר 1.50 ש"ח'])[1] == ["150"]
    assert answer.ground_numbers('השכר 1,500 ש"ח', ['השכר 1500 ש"ח'])[1] == []


def test_a_one_digit_deadline_or_amount_is_checked_but_a_count_is_not():
    assert answer.ground_numbers("בתוך 7 ימים. יש 3 שלבים.", ["בתוך 30 ימים"])[1] == [
        "7"
    ]


def test_a_figure_only_the_user_wrote_is_not_grounded(monkeypatch, tmp_path):
    from app.whatsapp import conversation as c

    class G:
        def generate(self, q, ctx, lang="Hebrew"):
            return '[[SUMMARY]]\nמגיעים לך 99,999 ש"ח.'

    class P:
        generator = G()

        def retrieve(self, q, facts=None, context=None, **kw):
            return [Document(text="הסיוע ניתן לפי תנאים.", source="s", id="s#0")]

    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "GROUND_NUMBERS", True)
    monkeypatch.setattr(config, "CLARIFY", False)
    monkeypatch.setattr(c, "get_pipeline", lambda: P())
    monkeypatch.setattr(c, "get_user_store", lambda: None)
    c._SESSIONS.clear()
    c.handle_message("g1", text="שלום")
    body = c.handle_message(
        "g1", text='האם מגיעים לי 99,999 ש"ח אחרי פציעה קשה בעבודה?'
    )[0].body
    assert "99,999" not in body  # the unsupported answer is withheld
    assert TEXTS[Language.HEBREW].NOT_VERIFIED.value in body


def test_details_added_by_the_person_reach_the_model(monkeypatch, tmp_path):
    from app.whatsapp import conversation as c

    seen = []

    class G:
        def generate(self, q, ctx, lang="Hebrew"):
            seen.append(q)
            return "[[SUMMARY]]\nתשובה"

    class P:
        generator = G()

        def retrieve(self, q, facts=None, context=None, **kw):
            return [Document(text="טקסט", source="s", id="s#0")]

    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "CLARIFY", False)
    monkeypatch.setattr(c, "get_pipeline", lambda: P())
    monkeypatch.setattr(c, "get_user_store", lambda: None)
    c._SESSIONS.clear()
    c.handle_message("g2", text="שלום")
    c.handle_message("g2", text="מה הזכויות שלי אחרי פציעה קשה בעבודה")
    c.handle_message("g2", button_id="refine")
    c.handle_message("g2", text="הילד שלי בן 12 ונפצע")
    assert "בן 12" in seen[-1]


@pytest.mark.parametrize(
    "q,expected",
    [
        ("What are my rights as a crime victim?", True),
        ("ما هي حقوقي كضحية جريمة", True),
        ("מה הזכויות שלי?", False),
        ("מה זה restitution", False),
        ("hi", False),
    ],
)
def test_which_questions_get_translated(q, expected):
    assert answer.needs_translation(q) is expected


# --- through the conversation ---------------------------------------------------------


class _Emb:
    fingerprint = "t"

    def encode_documents(self, texts):
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)

    def encode_queries(self, qs):
        return np.array(
            [[0.6, 0.8]] * len(qs), dtype=np.float32
        )  # cosine 0.6 with the corpus


class _Gen:
    def __init__(self, text):
        self.text, self.calls, self.translated = text, 0, []

    def generate(self, q, c, language="Hebrew"):
        self.calls += 1
        return self.text

    def translate(self, text, target="Hebrew"):
        self.translated.append(text)
        return "מה הזכויות שלי"


def _pipeline(gen):
    p = RAGPipeline(
        [Document(text='הסיוע עד 5,000 ש"ח', source="a.json", id="a#1")],
        _Emb(),
        gen,
        reranker=None,
    )
    return p


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(config, "USER_SALT", "")
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0)
    monkeypatch.setattr(config, "TRANSLATE_QUERIES", False)
    monkeypatch.setattr(config, "GROUND_NUMBERS", True)
    conversation._SESSIONS.clear()

    def go(gen, text="מה הזכויות שלי", who="acc"):
        monkeypatch.setattr(conversation, "get_pipeline", lambda: _pipeline(gen))
        conversation.handle_message(who, None, None)
        conversation.handle_message(who, None, "lang:he")
        reps = conversation.handle_message(who, text, None)
        return reps, conversation.take_trace(who)

    yield go
    conversation._SESSIONS.clear()


def test_the_bot_drops_a_made_up_amount(run):
    reps, trace = run(_Gen('[[SUMMARY]]הסיוע עד 5,000 ש"ח. בנוסף 40,000 ש"ח.'))
    assert "40,000" not in reps[0].body and "5,000" in reps[0].body
    assert trace["ungrounded_figures"] == ["40,000"]


def test_grounding_can_be_switched_off(run, monkeypatch):
    monkeypatch.setattr(config, "GROUND_NUMBERS", False)
    reps, _ = run(_Gen('[[SUMMARY]]בנוסף 40,000 ש"ח.'), who="acc2")
    assert "40,000" in reps[0].body


def test_a_far_match_gets_no_information_and_no_model_call(run, monkeypatch):
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.8)
    gen = _Gen("[[SUMMARY]]x")
    reps, trace = run(gen, who="acc3")
    assert (
        gen.calls == 0
        and trace["below_similarity"] is True
        and trace["best_similarity"] == pytest.approx(0.6, abs=0.01)
    )


def test_a_near_match_is_answered(run, monkeypatch):
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.5)
    gen = _Gen("[[SUMMARY]]ok")
    run(gen, who="acc4")
    assert gen.calls == 1


def test_a_foreign_question_is_translated_only_when_enabled(run, monkeypatch):
    gen = _Gen("[[SUMMARY]]ok")
    run(gen, "What are my rights as a victim?", who="acc5")
    assert gen.translated == []
    monkeypatch.setattr(config, "TRANSLATE_QUERIES", True)
    gen = _Gen("[[SUMMARY]]ok")
    _, trace = run(gen, "What are my rights as a victim?", who="acc6")
    assert gen.translated == ["What are my rights as a victim?"] and trace[
        "retrieval_query"
    ].startswith("מה הזכויות שלי")


def test_a_failing_translation_does_not_break_the_answer(run, monkeypatch):
    monkeypatch.setattr(config, "TRANSLATE_QUERIES", True)
    gen = _Gen("[[SUMMARY]]ok")
    gen.translate = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down"))
    reps, trace = run(gen, "What are my rights as a victim?", who="acc7")
    assert "ok" in reps[0].body and trace["retrieval_query"] is None


def test_units_are_exact():
    g = answer.ground_numbers
    assert g("בתוך 7 שנים", ["בתוך 7 ימים"])[1] == ["7"]
    assert g("בתוך 7 ימים", ["בתוך 7 ימים"])[1] == []
    assert g("עד 50 שקלים", ["עד 50 דולר"])[1] == ["50"]
    assert g("עד 50 דולר", ["עד 50 דולר"])[1] == []


def test_an_amount_must_be_about_the_same_thing():
    src = ["מענק לטיפול רפואי 5000 שקלים"]
    assert answer.ground_numbers("מענק לדיור 5000 שקלים", src)[1] == ["5000"]
    assert answer.ground_numbers('מענק לטיפול רפואי עד 5,000 ש"ח', src)[1] == []
    assert (
        answer.ground_numbers("מגיע לך מענק של 5000 שקלים", src)[1] == []
    )  # nothing specific claimed


def test_losing_a_condition_withholds_the_whole_answer():
    src = ["מענק לטיפול רפואי 5000 שקלים. יש להגיש בתוך 30 ימים."]
    out, removed = answer.ground_numbers(
        "מגיע לך מענק. הזכאות מותנית בהגשה בתוך 77 ימים.", src
    )
    assert out == "" and removed == ["77"]
    out, removed = answer.ground_numbers(
        "מגיע לך מענק. הוא ניתן לטיפול רפואי. יש עוד 99 מסמכים.", src
    )
    assert (
        removed == ["99"] and "מענק" in out
    )  # not a condition: only that sentence goes


def _unsupported(monkeypatch, tmp_path, mode):
    from app.whatsapp import conversation as c

    class G:
        def generate(self, q, ctx, lang="Hebrew"):
            return '[[SUMMARY]]\nמגיעים לך 99,999 ש"ח.'

    class P:
        generator = G()

        def retrieve(self, q, facts=None, context=None, **kw):
            return [Document(text="הסיוע ניתן לפי תנאים.", source="s", id="s#0")]

    monkeypatch.setattr(config, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "GROUND_NUMBERS", True)
    monkeypatch.setattr(config, "GROUND_MODE", mode)
    monkeypatch.setattr(config, "CLARIFY", False)
    monkeypatch.setattr(c, "get_pipeline", lambda: P())
    monkeypatch.setattr(c, "get_user_store", lambda: None)
    c._SESSIONS.clear()
    c.handle_message("m1", text="שלום")
    return c.handle_message("m1", text="מה מגיע לי אחרי פציעה קשה בעבודה")[0].body


def test_unverified_is_said_as_such_and_counted_apart_from_no_results(
    monkeypatch, tmp_path
):
    from app.whatsapp import stats

    body = _unsupported(monkeypatch, tmp_path, "enforce")
    assert TEXTS[Language.HEBREW].NOT_VERIFIED.value in body and "99,999" not in body
    import json

    row = json.loads(stats._file().read_text(encoding="utf-8").splitlines()[-1])
    assert row["unverified"] is True and row["empty"] is False


def test_observe_mode_keeps_the_answer_and_logs_what_would_change(
    monkeypatch, tmp_path
):
    import json

    body = _unsupported(monkeypatch, tmp_path, "observe")
    assert "99,999" in body
    rows = [
        json.loads(x)
        for x in (tmp_path / "grounding.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert (
        rows[0]["figures"] == ["99,999"]
        and rows[0]["after"] is None
        and "99,999" in rows[0]["before"]
    )


def test_more_condition_phrasings_withhold_the_answer():
    src = ["מענק לטיפול רפואי 5000 שקלים"]
    for sentence in (
        "רק למי שהגיש בקשה עד 77 ימים.",
        "לא יאוחר מ-77 ימים מהאירוע.",
        "בתנאי שחלפו 77 ימים.",
        "الحق مشروط بتقديم الطلب خلال 77 يوما.",
    ):
        out, removed = answer.ground_numbers("מגיע לך מענק. " + sentence, src)
        assert out == "" and removed, sentence


# --- contacts come from the dataset only ---------------------------------------------

def _contact_pipeline(gen):
    doc = Document(text="מוקד הסיוע עד 5,000 ש\"ח. מענה אנושי: 02-5017030", source="a.json", id="a#1")
    return RAGPipeline([doc], _Emb(), gen, reranker=None)


class _ContactGen(_Gen):
    def generate(self, q, c, language="Hebrew", contacts=None):
        self.calls += 1
        self.contacts = contacts
        return self.text


def test_a_number_from_the_sources_is_not_shown_without_the_dataset(run, monkeypatch):
    gen = _ContactGen("[[SUMMARY]]הסיוע עד 5,000 ש\"ח. התקשרו ל-02-5017030.")
    monkeypatch.setattr(conversation, "get_pipeline", lambda: _contact_pipeline(gen))
    conversation.handle_message("ct1", None, None)
    conversation.handle_message("ct1", None, "lang:he")
    body = conversation.handle_message("ct1", "מה הזכויות שלי", None)[0].body
    trace = conversation.take_trace("ct1")
    assert "02-5017030" not in body and "5,000" in body
    assert trace["contacts_removed"] == ["02-5017030"] and gen.contacts is None


def test_a_dataset_contact_reaches_the_user_as_its_card(run, monkeypatch, tmp_path):
    import json

    from chatbot.rag.contacts import JsonContactStore

    path = tmp_path / "contacts.json"
    path.write_text(json.dumps({"entities": [{"id": "c-025017030", "kind": "office", "names": {"he": 'מנ"ע'},
                                               "channels": [{"kind": "phone", "canonical": "025017030", "display": "02-5017030"}]}]},
                               ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(conversation, "get_contact_store", lambda: JsonContactStore(path))
    gen = _ContactGen("[[SUMMARY]]הסיוע עד 5,000 ש\"ח. פנו ל-{{C1}}.")
    monkeypatch.setattr(conversation, "get_pipeline", lambda: _contact_pipeline(gen))
    conversation.handle_message("ct2", None, None)
    conversation.handle_message("ct2", None, "lang:he")
    replies = conversation.handle_message("ct2", "מה הזכויות שלי", None)
    body = replies[0].body
    assert 'פנו ל-מנ"ע.' in body and "02-5017030" not in body
    details = conversation.handle_message("ct2", None, replies[-1].buttons[0][0])
    contacts = [r.body for r in details if "02-5017030" in r.body]
    assert len(contacts) == 1 and '*מנ"ע*' in contacts[0]
    assert gen.contacts == ['{{C1}} = מנ"ע']
