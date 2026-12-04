"""Host template checks: a host's judgement over a narration template.

A host can publish a fact the engine cannot judge in prose (a counted week
with a missed session) and needs to refuse a template that contradicts it
("you kept to the plan"). ``register_template_check`` installs that check;
a refusal goes to the ordinary repair turn with the host's reason, and a
check that raises refuses. Every value below is invented.
"""
from __future__ import annotations

import pytest

from health_advisor import chat, fact_template as ft, llm

DECLARED = ft.DECLARED_FACTS_RESULT_KEY
QUESTION = "How did my week go?"
MISSED_ID = "plan/week/2026-04-06/missed"
LINE_ID = "plan/week/2026-04-06/summary"
LINE = "2 of 3 planned sessions done. Missed: Friday, April 10."
ENTRIES = [
    {"id": MISSED_ID, "label": "Planned sessions missed", "value": 1,
     "unit": "sessions"},
    {"id": LINE_ID, "label": "The week's adherence line", "value": LINE},
]
LINE_SLOT = "{%s}" % ft.declared_fact_key(LINE_ID)
REASON = "the week had a missed session: do not call it on plan"


def _record(entries):
    return {"sequence": 1, "tool_name": "any_host_tool",
            "result": {DECLARED: list(entries)}, "result_elided": False}


FACTS = ft.build_declared_facts([_record(ENTRIES)])


def toy_check(template, facts):
    missed = facts.get(ft.declared_fact_key(MISSED_ID), {}).get("value")
    if missed and "on plan" in template.lower():
        return REASON
    return ""


@pytest.fixture(autouse=True)
def clean():
    ft.register_template_check(None)
    yield
    ft.register_template_check(None)


def _scan(template, facts=FACTS):
    return ft.scan_template(template, facts, question=QUESTION,
                            unbacked_numbers=True)


def test_without_a_check_the_scan_is_unchanged():
    before = _scan("You were on plan. " + LINE_SLOT)
    ft.register_template_check(toy_check)
    ft.register_template_check(None)
    assert _scan("You were on plan. " + LINE_SLOT) == before
    assert before["ok"] and "host_refusal" not in before


def test_a_check_refuses_with_its_reason():
    ft.register_template_check(toy_check)
    scan = _scan("You were on plan. " + LINE_SLOT)
    assert not scan["ok"]
    assert scan["reason"] == REASON and scan["host_refusal"] == REASON


def test_an_admitted_template_scans_exactly_as_without_the_check():
    template = "Here is the week. " + LINE_SLOT
    before = _scan(template)
    ft.register_template_check(toy_check)
    assert _scan(template) == before


def test_registering_twice_is_idempotent():
    ft.register_template_check(toy_check)
    ft.register_template_check(toy_check)
    assert ft._template_checks == [toy_check]


def test_a_check_that_raises_refuses():
    def broken(template, facts):
        raise RuntimeError("host defect")
    ft.register_template_check(broken)
    scan = _scan("Here is the week. " + LINE_SLOT)
    assert not scan["ok"]
    assert scan["reason"] == ft.HOST_CHECK_FAILED_REASON


def test_an_earlier_gate_reason_keeps_its_name():
    ft.register_template_check(toy_check)
    scan = _scan("You were on plan for 3 days. " + LINE_SLOT)
    assert not scan["ok"]
    assert scan["reason"] == "digit outside placeholder"
    assert scan["host_refusal"] == REASON


def _run(monkeypatch, vault, tmp_path, responses):
    it = iter(responses)
    prompts = []

    def fake_loop(prompt, *args, **kwargs):
        prompts.append(prompt)
        return next(it)

    monkeypatch.setattr(chat, "_read_ledger", lambda path: [_record(ENTRIES)])
    monkeypatch.setattr(llm, "tool_loop", fake_loop)
    result = chat._answer_fact_template(
        vault, QUESTION, "gather", [], str(tmp_path / "ledger.jsonl"),
        as_of="2026-04-12")
    return result, prompts


def test_refused_then_repaired_through_the_ask_path(vault, tmp_path, monkeypatch):
    ft.register_template_check(toy_check)
    bad = "You stayed on plan all week. " + LINE_SLOT
    good = "Here is how the week went. " + LINE_SLOT
    result, prompts = _run(monkeypatch, vault, tmp_path, ["ack", bad, good])
    assert len(prompts) == 3
    assert REASON in prompts[2]
    assert result["mode"] == "narration", result["verification"]
    assert result["text"] == "Here is how the week went. " + LINE


def test_refused_twice_falls_back(vault, tmp_path, monkeypatch):
    ft.register_template_check(toy_check)
    bad = "You stayed on plan all week. " + LINE_SLOT
    result, _ = _run(monkeypatch, vault, tmp_path, ["ack", bad, bad])
    assert result["mode"] == "fallback"
    assert "on plan" not in result["text"]


def test_without_the_check_the_bad_template_is_narrated(vault, tmp_path,
                                                         monkeypatch):
    bad = "You stayed on plan all week. " + LINE_SLOT
    result, prompts = _run(monkeypatch, vault, tmp_path, ["ack", bad])
    assert result["mode"] == "narration"
    assert len(prompts) == 2
