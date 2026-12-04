"""A true figure under a false role is refused, and a week's total is
published with its own display.

Two answers measured on a live smoke run: "a daily average of 6,597 steps
... for a total of 6,597 steps" (the week's total was 26,387), and "above
19 minutes' threshold ... 12 minutes were spent above 12 min's threshold"
(minutes-above-a-threshold facts narrated as the thresholds). Every figure
matched a published fact, so value grounding passed both.

Two causes, two mechanisms:

* A weekly row carries ONE ``presentation`` leaf, the rendering of its
  ``mean``, and the fact builder paired it with the row's ``total`` as well,
  so even a correctly cited total rendered as the average
  (``_renders_another_field``).
* ``scan_template`` read values, never the role words around them; it now
  refuses a placeholder governed by "total"/"threshold" words its fact does
  not carry (``role_mismatches``), so the repair turn runs.

Every expected display below is a literal, never recomputed from the code
under test.
"""
from __future__ import annotations

import pytest

from health_advisor import chat, fact_template, llm

_PERIOD = "2026-11-09:2026-11-15"


def _weekly_steps_ledger():
    """A get_weekly_series result: one partial week of four days whose daily
    mean is 6,596.75 steps and whose total is 26,387."""
    return [{
        "sequence": 1, "tool_name": "get_weekly_series", "arguments": {},
        "result": {
            "metric": "step_count", "start": "2026-11-09",
            "end": "2026-11-12", "count": 1, "status": "verified",
            "weeks": [{
                "week_start": "2026-11-09", "period": _PERIOD,
                "partial": True, "mean": 6596.75, "agg": "sum",
                "n_days": 4, "unit": "count",
                "verification_status": "verified", "total": 26387.0,
                "presentation": {"metric": "step_count", "period": _PERIOD,
                                 "field": "presentation", "value": "6,597"},
            }],
        },
    }]


_MEAN = fact_template.fact_key("step_count", _PERIOD, "mean")
_TOTAL = fact_template.fact_key("step_count", _PERIOD, "total")

_HR_BASE = "hr_zones/2026-11-12/workout/Running/07:00"
_ABOVE_LOW = "pub:" + _HR_BASE + "/above/150/minutes"
_ABOVE_HIGH = "pub:" + _HR_BASE + "/above/160/minutes"


def _hr_zone_ledger():
    """A get_hr_zones-shaped result whose declared facts are the minutes
    spent above two thresholds (the thresholds themselves are not facts)."""
    scope = "during the Running workout starting 07:00 on Thu Nov 12"
    return [{
        "sequence": 1, "tool_name": "get_hr_zones", "arguments": {},
        "result": {
            "day": "2026-11-12",
            "windows": [{"source": "workout", "label": "Running",
                         "start_time_local": "07:00",
                         "above": [{"threshold": 150, "minutes": 19},
                                   {"threshold": 160, "minutes": 12}]}],
            "publishable_facts": [
                {"id": _HR_BASE + "/above/150/minutes", "value": 19,
                 "unit": "min",
                 "restates": "$.result.windows[0].above[0].minutes",
                 "label": f"Minutes with heart rate above 150 bpm {scope}"},
                {"id": _HR_BASE + "/above/160/minutes", "value": 12,
                 "unit": "min",
                 "restates": "$.result.windows[0].above[1].minutes",
                 "label": f"Minutes with heart rate above 160 bpm {scope}"},
            ],
        },
    }]


def _weekly_facts():
    return fact_template.build_fact_set(_weekly_steps_ledger())


def _hr_facts():
    return fact_template.build_declared_facts(_hr_zone_ledger())


# --- the week's total is published with its own display -------------------

def test_a_weekly_rows_total_is_not_displayed_as_its_mean():
    facts = _weekly_facts()

    assert facts[_MEAN]["display"] == "6,597"
    assert facts[_TOTAL]["display"] == "26,387"
    assert fact_template.interpolate_template(
        "A daily average of {" + _MEAN + "} steps, for a total of {"
        + _TOTAL + "} steps.", facts) == (
        "A daily average of 6,597 steps, for a total of 26,387 steps.")


def test_a_hand_written_presentation_of_the_only_field_still_pairs():
    """The sibling check keeps a display no field renders (fixtures write
    "50 m" for 50.1 minutes) when nothing else in the row renders to it."""
    ledger = [{"sequence": 1, "tool_name": "synthetic_metric",
               "arguments": {},
               "result": {"metric": "jog_minutes", "unit": "min",
                          "period": "2026-08-17", "mean": 50.1,
                          "presentation": {"metric": "jog_minutes",
                                           "period": "2026-08-17",
                                           "field": "presentation",
                                           "value": "50 m"}}}]
    key = fact_template.fact_key("jog_minutes", "2026-08-17", "mean")

    assert fact_template.build_fact_set(ledger)[key]["display"] == "50 m"


# --- the scan: the two measured answers and their honest neighbours -------

_MEASURED_TOTAL = ("You logged a daily average of {" + _MEAN + "} steps "
                   "this week, for a total of {" + _MEAN + "} steps.")
_MEASURED_THRESHOLD = ("Your Thursday run stayed above {" + _ABOVE_LOW
                       + "}'s threshold, and {" + _ABOVE_HIGH + "} were "
                       "spent above {" + _ABOVE_HIGH + "}'s threshold.")


@pytest.mark.parametrize("template,role,word", [
    (_MEASURED_TOTAL, "total", "total"),
    ("You walked {" + _MEAN + "} steps in total.", "total", "in total"),
    ("Steps summed to {" + _MEAN + "}.", "total", "summed"),
], ids=["measured-for-a-total-of", "in-total-after", "summed-before"])
def test_an_average_cited_as_a_total_is_refused(template, role, word):
    scan = fact_template.scan_template(template, _weekly_facts())

    assert scan["ok"] is False
    assert scan["reason"] == fact_template.ROLE_WORD_REASON
    assert scan["role_mismatches"] == [
        {"key": _MEAN, "role": role, "word": word}]
    assert fact_template.template_refused(template, _weekly_facts())


@pytest.mark.parametrize("template", [
    "You logged a daily average of {" + _MEAN + "} steps this week.",
    "You logged a total of {" + _TOTAL + "} steps.",
    "A daily average of {" + _MEAN + "} steps, for a total of {"
    + _TOTAL + "} steps.",
    "Your total steps averaged {" + _MEAN + "} a day.",
    "You walked {" + _MEAN + "} steps a day in total.",
], ids=["average-alone", "true-total", "both-under-their-own-roles",
        "average-word-nearer-than-total", "a-day-before-in-total"])
def test_a_figure_under_its_own_role_passes(template):
    scan = fact_template.scan_template(template, _weekly_facts())

    assert scan["ok"] is True, scan["reason"]
    assert scan["role_mismatches"] == []


def test_minutes_above_a_threshold_cited_as_the_threshold_are_refused():
    scan = fact_template.scan_template(_MEASURED_THRESHOLD, _hr_facts())

    assert scan["ok"] is False
    assert scan["reason"] == fact_template.ROLE_WORD_REASON
    assert scan["role_mismatches"] == [
        {"key": _ABOVE_LOW, "role": "threshold", "word": "threshold"},
        {"key": _ABOVE_HIGH, "role": "threshold", "word": "threshold"},
    ]


@pytest.mark.parametrize("template", [
    "You spent {" + _ABOVE_LOW + "} above the lower threshold.",
    "You spent {" + _ABOVE_HIGH + "} above the cap.",
], ids=["above-the-lower-threshold", "above-the-cap"])
def test_minutes_spent_above_a_threshold_pass(template):
    scan = fact_template.scan_template(template, _hr_facts())

    assert scan["ok"] is True, scan["reason"]


def test_a_true_threshold_fact_passes_under_the_threshold_role():
    facts = {"pub:blocks/2026-11-12/hr_ceiling": {
        "key": "pub:blocks/2026-11-12/hr_ceiling",
        "label": "Heart-rate ceiling for a qualifying block",
        "value": 150, "unit": "bpm", "display": "150 bpm"}}

    scan = fact_template.scan_template(
        "The run stayed under the {pub:blocks/2026-11-12/hr_ceiling} cap.",
        facts)

    assert scan["ok"] is True, scan["reason"]


# --- stubbed model, through the ask path: refused, then repaired ----------

def _ask(monkeypatch, vault, ledger, question, templates):
    replies = iter(["acknowledged", *templates])
    prompts: list[str] = []
    monkeypatch.setenv("HA_ASK_FACT_TEMPLATE", "1")
    monkeypatch.setattr(chat, "_read_ledger", lambda path: ledger)
    monkeypatch.setattr(llm, "tool_schemas", lambda *a, **k: [])
    monkeypatch.setattr(
        llm, "tool_loop",
        lambda prompt, **k: prompts.append(prompt) or next(replies))
    capture: list = []
    result = chat.answer_question(vault, question, as_of="2026-11-13",
                                  capture=capture)
    return result, capture, prompts


def test_the_measured_total_answer_is_refused_and_repaired(monkeypatch, vault):
    repaired = ("You logged a daily average of {" + _MEAN + "} steps this "
                "week, for a total of {" + _TOTAL + "} steps.")
    result, capture, prompts = _ask(
        monkeypatch, vault, _weekly_steps_ledger(), "How did my week go?",
        [_MEASURED_TOTAL, repaired])

    assert capture[0]["verification"]["reason"] == \
        fact_template.ROLE_WORD_REASON
    assert "cited as a total ('total')" in prompts[-1]
    assert result["mode"] == "narration"
    assert result["text"] == (
        "You logged a daily average of 6,597 steps this week, for a total "
        "of 26,387 steps.")


def test_the_measured_total_answer_never_reaches_the_user(monkeypatch, vault):
    result, _capture, _prompts = _ask(
        monkeypatch, vault, _weekly_steps_ledger(), "How did my week go?",
        [_MEASURED_TOTAL, _MEASURED_TOTAL])

    assert result["mode"] == "fallback"
    assert "total of 6,597" not in result["text"]


def test_the_measured_threshold_answer_is_refused_and_repaired(
        monkeypatch, vault):
    repaired = ("Your Thursday run spent {" + _ABOVE_LOW + "} above the "
                "lower threshold and {" + _ABOVE_HIGH + "} above the "
                "higher one.")
    result, capture, _prompts = _ask(
        monkeypatch, vault, _hr_zone_ledger(), "How was my Thursday run?",
        [_MEASURED_THRESHOLD, repaired])

    assert capture[0]["verification"]["reason"] == \
        fact_template.ROLE_WORD_REASON
    assert result["mode"] == "narration"
    assert "threshold" in result["text"]
    assert "'s threshold" not in result["text"]
