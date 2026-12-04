"""The qualifying block line and the cannot-be-graded status as citable facts.

get_block_structure returns the block-mean heart-rate line in force on the
day asked about (``hr_ceiling_for_qualifying``), and, when the stored line
history is invalid, ``block_line: "invalid"`` with the qualified figures
null. Before these facts existed the ask path published neither, so an
answer to "what heart rate do I need to stay under for a block to count"
said the records hold no ceiling, and an ungradable day's longest block was
narrated as a qualified one. Values below are invented.
"""
from __future__ import annotations

from health_advisor import chat, fact_template, llm, steering

LINE_FIELD = "hr_ceiling_for_qualifying"
LINE_METRIC = "block_qualify_hr_max"
STATUS_KEY = "status:blocks_cannot_be_graded"
STATUS_SENTENCE = (
    "Your blocks can't be graded right now: the stored qualifying heart-rate "
    "line needs correcting, so no block is judged as qualifying or not. Their "
    "lengths are still measured.")


def _graded(day, line, *, sequence, longest=14.0, qualified=12.5):
    return {"sequence": sequence, "tool_name": "get_block_structure",
            "result_elided": False,
            "result": {
                "day": day, "excluded_count": 0,
                "sessions": [{"workout_type": "running", "duration_min": 40.0,
                              "longest_block_min": longest,
                              "qualified_block_min": qualified,
                              "qualified_is_longest": False,
                              "avg_hr_session": 141.2, "reps": []}],
                "longest_block_min": longest,
                "qualified_block_min": qualified,
                "qualified_is_longest": False,
                LINE_FIELD: line}}


def _ungradable(day, *, sequence, longest=20.0, qualified=None):
    """The shape get_block_structure returns when the history is invalid."""
    return {"sequence": sequence, "tool_name": "get_block_structure",
            "result_elided": False,
            "result": {
                "day": day, "excluded_count": 0,
                "sessions": [{"workout_type": "running", "duration_min": 45.0,
                              "longest_block_min": longest,
                              "qualified_block_min": None,
                              "qualified_is_longest": None,
                              "avg_hr_session": 150.4, "reps": [],
                              "block_line": "invalid",
                              "note": "blocks cannot be graded"}],
                "longest_block_min": longest,
                "qualified_block_min": qualified,
                "qualified_is_longest": None,
                "block_line": "invalid",
                "note": "blocks cannot be graded"}}


def _line_key(period):
    return fact_template.fact_key(LINE_METRIC, period, LINE_FIELD)


def _label_key(period):
    return fact_template.fact_key(LINE_METRIC, period, "period_label")


def _line_facts(facts):
    return {key: fact for key, fact in facts.items()
            if fact.get("field") == LINE_FIELD}


# --- the line ---------------------------------------------------------------

def test_a_line_that_moved_publishes_one_fact_per_line_dated_from_its_first_day():
    ledger = [_graded("2026-09-07", 150, sequence=1),
              _graded("2026-09-09", 150, sequence=2),
              _graded("2026-09-14", 155, sequence=3)]
    facts = fact_template.build_workout_facts(ledger)

    lines = _line_facts(facts)
    assert {key: fact["value"] for key, fact in lines.items()} == {
        _line_key("2026-09-07:2026-09-09"): 150,
        _line_key("2026-09-14"): 155,
    }
    assert facts[_label_key("2026-09-07:2026-09-09")]["display"] == (
        "from Mon Sep 7 to Wed Sep 9")
    assert facts[_label_key("2026-09-14")]["display"] == "Mon Sep 14"
    for fact in lines.values():
        assert fact["unit"] == "bpm"
        assert "qualifying heart-rate line" in fact["label"]


def test_a_day_two_calls_disagree_on_publishes_no_line_and_splits_the_run():
    ledger = [_graded("2026-09-07", 150, sequence=1),
              _graded("2026-09-08", 150, sequence=2),
              _graded("2026-09-08", 158, sequence=3),
              _graded("2026-09-09", 150, sequence=4)]
    lines = _line_facts(fact_template.build_workout_facts(ledger))
    assert sorted(lines) == sorted([_line_key("2026-09-07"),
                                    _line_key("2026-09-09")])


def test_the_line_renders_through_a_template():
    ledger = [_graded("2026-09-07", 150, sequence=1)]
    facts = fact_template.build_workout_facts(ledger)
    template = ("A block counts when its mean heart rate stays at or below "
                "{%s} (the line on {%s})." % (_line_key("2026-09-07"),
                                              _label_key("2026-09-07")))
    assert not fact_template.template_refused(template, facts)
    rendered = fact_template.interpolate_template(template, facts)
    assert rendered is not None
    assert "150" in rendered
    assert "Mon Sep 7" in rendered


# --- blocks that cannot be graded ------------------------------------------

def test_ungradable_blocks_publish_the_status_and_no_qualified_figure():
    ledger = [_ungradable("2026-09-07", sequence=1)]
    workout = fact_template.build_workout_facts(ledger)
    status = fact_template.build_block_line_status_facts(ledger)

    assert status == {STATUS_KEY: {"key": STATUS_KEY,
                                   "display": STATUS_SENTENCE,
                                   "value": "blocks_cannot_be_graded"}}
    assert fact_template.is_status_fact(STATUS_KEY, status[STATUS_KEY])
    assert not [f for f in workout.values()
                if f.get("field") in ("qualified_block_min", LINE_FIELD)]
    longest = [f for f in workout.values()
               if f.get("field") == "longest_block_min"]
    assert len(longest) == 1 and longest[0]["value"] == 20.0
    assert "longest continuous block, not a qualified one" in (
        longest[0]["label"])


def test_an_ungradable_day_never_publishes_a_qualified_figure_it_carries():
    ledger = [_ungradable("2026-09-07", sequence=1, qualified=18.0)]
    workout = fact_template.build_workout_facts(ledger)
    assert not [f for f in workout.values()
                if f.get("field") == "qualified_block_min"]


def test_a_graded_day_publishes_no_status_and_keeps_its_qualified_figure():
    ledger = [_graded("2026-09-07", 150, sequence=1)]
    assert fact_template.build_block_line_status_facts(ledger) == {}
    qualified = [f for f in fact_template.build_workout_facts(ledger).values()
                 if f.get("field") == "qualified_block_min"]
    assert [f["value"] for f in qualified] == [12.5]
    assert "label" not in qualified[0]


def test_a_template_citing_a_qualified_length_beside_the_status_is_refused():
    ledger = [_ungradable("2026-09-07", sequence=1)]
    facts = {**fact_template.build_workout_facts(ledger),
             **fact_template.build_block_line_status_facts(ledger)}
    qualified_key = fact_template.workout_fact_key(
        "2026-09-07|running", "qualified_block_min")
    template = "Your longest qualified block was {%s}. {%s}" % (
        qualified_key, STATUS_KEY)
    assert fact_template.template_refused(template, facts)
    assert fact_template.interpolate_template(template, facts) is None
    status_only = "{%s}" % STATUS_KEY
    assert fact_template.interpolate_template(status_only, facts) == (
        STATUS_SENTENCE)


def test_status_sentence_and_guidance_are_registered():
    facts = fact_template.build_block_line_status_facts(
        [_ungradable("2026-09-07", sequence=1)])
    guidance = fact_template.block_line_status_guidance(facts)
    assert guidance in fact_template.STEERING_TEXTS
    assert "{%s}" % STATUS_KEY in guidance
    assert not any(ch.isdigit() for ch in STATUS_SENTENCE)
    assert "get_" not in STATUS_SENTENCE
    assert steering.leak(STATUS_SENTENCE) is None
    assert fact_template.block_line_status_guidance({}) == ""


# --- end to end, model stubbed ---------------------------------------------

AS_OF = "2026-09-15"


def _ask(monkeypatch, vault, conn, ledger, question, reply):
    from tests.conftest import seed_metric
    seed_metric(conn, "step_count", "2026-07-01", [8000.0] * 60)
    monkeypatch.setenv("HA_ASK_FACT_TEMPLATE", "1")
    prompts = []
    monkeypatch.setattr(chat, "_read_ledger", lambda path: ledger)
    monkeypatch.setattr(llm, "tool_schemas", lambda *a, **k: [])
    replies = iter(["acknowledged", reply])
    monkeypatch.setattr(
        llm, "tool_loop",
        lambda prompt, **k: prompts.append(prompt) or next(replies))
    return chat.answer_question(vault, question, as_of=AS_OF,
                                capture=[]), prompts


def test_end_to_end_the_line_answers_what_heart_rate_to_stay_under(
        monkeypatch, vault, conn):
    ledger = [_graded("2026-09-07", 150, sequence=1),
              _graded("2026-09-14", 155, sequence=2)]
    reply = ("Since {%s} a block counts when its mean heart rate stays at or "
             "below {%s}." % (_label_key("2026-09-14"),
                              _line_key("2026-09-14")))
    out, prompts = _ask(
        monkeypatch, vault, conn, ledger,
        "What heart rate do I need to stay under for a block to count?",
        reply)
    assert _line_key("2026-09-07") in prompts[-1]
    assert _line_key("2026-09-14") in prompts[-1]
    assert out["mode"] == "narration"
    assert out["verification"]["cause"] == "ok"
    assert "155" in out["text"]
    assert "Mon Sep 14" in out["text"]


def test_end_to_end_ungradable_blocks_narrate_the_status(
        monkeypatch, vault, conn):
    ledger = [_ungradable("2026-09-07", sequence=1)]
    out, prompts = _ask(monkeypatch, vault, conn, ledger,
                        "Which of my blocks qualified this week?",
                        "{%s}" % STATUS_KEY)
    assert "BLOCK GRADING STATUS" in prompts[-1]
    assert STATUS_KEY in prompts[-1]
    assert "qualified_block_min" not in prompts[-1].split("USER QUESTION")[-1]
    assert out["mode"] == "narration"
    assert out["verification"]["cause"] == "ok"
    assert STATUS_SENTENCE in out["text"]
