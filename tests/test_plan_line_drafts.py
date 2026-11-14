"""Structured plan lines: the line placeholder, the refusal, the draft slot.

While a host reports STRUCTURED plan lines in force for an answer (an
exercise it recognises with a dose, for the dates the gathered facts cover
plus the answer's day and the next), a planned prescription reaches the user
only through its line's placeholder, any figure the model types is refused
(the question's own numbers included), and new work goes in a ``{draft:...}``
slot that the host's policy judges and Python renders. A refused draft
refuses the answer; nothing is dropped. Without structured lines nothing
changes.

Every plan below is invented.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from health_advisor import chat, fact_template as ft, llm, steering

DECLARED = ft.DECLARED_FACTS_RESULT_KEY
TUE, WED, THU = "2026-04-07", "2026-04-08", "2026-04-09"
QUESTION = "What is on my strength day?"


def _key(fact_id: str) -> str:
    return ft.declared_fact_key(fact_id)


def _entry(fact_id, value, label="A plan value"):
    return {"id": fact_id, "label": label, "value": value}


PLAN_ENTRIES = [
    _entry(f"plan/{TUE}/day", "Tuesday, April 7"),
    _entry(f"plan/{TUE}/title", "Full body (strength)"),
    _entry(f"plan/{TUE}/line/1", "3 × 10 goblet squat (25 lb)"),
    _entry(f"plan/{TUE}/line/2", "3 × 8 push-up"),
    _entry(f"plan/{THU}/day", "Thursday, April 9"),
    _entry(f"plan/{THU}/line/1", "4 × 6 split squat a side"),
]
NO_LINE_ENTRIES = [e for e in PLAN_ENTRIES if "/line/" not in e["id"]]
TUE_DAY = "{%s}" % _key(f"plan/{TUE}/day")
SQUAT_LINE = "{%s}" % _key(f"plan/{TUE}/line/1")
PUSHUP_LINE = "{%s}" % _key(f"plan/{TUE}/line/2")

# What the host knows as structured, by date.
STRUCTURED = {
    TUE: [{"date": TUE, "when": "Tuesday, April 7", "exercise": "goblet squat",
           "display": "3 × 10 goblet squat (25 lb)"},
          {"date": TUE, "when": "Tuesday, April 7", "exercise": "push-up",
           "display": "3 × 8 push-up"}],
    THU: [{"date": THU, "when": "Thursday, April 9", "exercise": "split squat",
           "display": "4 × 6 split squat a side"}],
}
LINES = tuple(STRUCTURED[TUE] + STRUCTURED[THU])


def _record(entries, sequence=1):
    return {"sequence": sequence, "tool_name": "any_host_tool",
            "result": {DECLARED: list(entries)}, "result_elided": False}


def _facts(entries=PLAN_ENTRIES):
    return ft.build_declared_facts([_record(entries)])


FACTS = _facts()
NO_LINE_FACTS = _facts(NO_LINE_ENTRIES)
KNOWN = {"glute bridge", "bird dog", "wall sit", "goblet squat", "push-up",
         "split squat", "squat"}


def toy_policy(exercise, sets, reps, hold, lines):
    """A stand-in host policy: a closed vocabulary, same-name conflicts."""
    name = exercise.lower().rstrip("s")
    if name not in KNOWN:
        return None, "not a known movement"
    if any(line["exercise"] == name for line in lines):
        return None, "already in the plan"
    if sets is None:
        return name, ""
    if not 1 <= sets <= 5:
        return None, "sets out of bounds"
    dose = f"{sets} × {hold} s" if hold is not None else f"{sets} × {reps}"
    return f"{dose} {name}", ""


SOURCE_CALLS: list[tuple] = []


def toy_source(ctx, dates):
    SOURCE_CALLS.append(tuple(dates))
    return [line for day in dates for line in STRUCTURED.get(day, [])]


DISPLAYS = {line["display"]: line["exercise"] for line in LINES}


def toy_reader(text):
    return [(DISPLAYS[text], text)] if text in DISPLAYS else []


@pytest.fixture(autouse=True)
def hooks():
    SOURCE_CALLS.clear()
    ft.register_draft_policy(toy_policy)
    ft.register_plan_lines_source(toy_source)
    ft.register_structured_line_reader(toy_reader)
    yield
    ft.register_draft_policy(None)
    ft.register_plan_lines_source(None)
    ft.register_structured_line_reader(None)


def scan(template, plan_lines=LINES, facts=FACTS, question=QUESTION):
    return ft.scan_template(template, facts, question=question,
                            unbacked_numbers=True, plan_lines=plan_lines)


def render(template, plan_lines=LINES, facts=FACTS):
    return ft.interpolate_template(template, facts, plan_lines=plan_lines)


# --- which lines are in force --------------------------------------------------

def test_the_dates_in_force_are_the_facts_dates_plus_today_and_tomorrow():
    assert ft.plan_line_dates(FACTS, "2026-04-01") == (
        "2026-04-01", "2026-04-02", TUE, THU)
    assert ft.plan_line_dates({}, TUE) == (TUE, WED)


def test_a_fetch_of_another_day_still_brings_today_s_lines():
    only_thursday = _facts([_entry(f"plan/{THU}/day", "Thursday, April 9")])
    lines = ft.structured_plan_lines(None, only_thursday, TUE)
    assert {line["display"] for line in lines} == {
        "3 × 10 goblet squat (25 lb)", "3 × 8 push-up",
        "4 × 6 split squat a side"}


def test_no_source_or_no_structured_line_means_nothing_in_force():
    assert ft.structured_plan_lines(None, {}, "2026-05-01") == ()
    ft.register_plan_lines_source(None)
    ft.register_structured_line_reader(None)
    assert ft.structured_plan_lines(None, FACTS, TUE) == ()


@pytest.mark.parametrize("source", [
    lambda ctx, dates: 1 / 0,
    lambda ctx, dates: "not a list",
    lambda ctx, dates: [{"date": TUE}],
    lambda ctx, dates: [{**STRUCTURED[TUE][0], "display": "a\nb"}],
])
def test_a_failing_source_puts_the_refusal_in_force_and_refuses_drafts(source):
    ft.register_plan_lines_source(source)
    lines = ft.structured_plan_lines(None, FACTS, TUE)
    assert lines == (None,)
    assert scan("Do four sets of ten.", lines)["reason"] == (
        ft.PLAN_LINE_FIGURE_REASON)
    assert scan("Finish with {draft:exercise=bird dog}.", lines)["reason"] == (
        f"{ft.DRAFT_REASON_PREFIX}: the plan's lines could not be read")


# --- outside structured lines: unchanged ---------------------------------------

@pytest.mark.parametrize("template", [
    "Try three sets of ten single-leg calf raises each day.",
    "{advice: 3 sets of 10 single-leg calf raises}",
    "For a core circuit, do three rounds of twelve reps.",
    f"On {TUE_DAY}, do four sets of ten goblet squats.",
    "{advice: 5 × 1 minute hard, 30 seconds easy}",
])
def test_without_structured_lines_the_prescription_exemption_still_admits(
        template):
    """Published line facts alone change nothing: only structured lines in
    force do. Intervals in an advice slot stay as they were."""
    assert scan(template, plan_lines=())["ok"]
    assert scan(template, plan_lines=(), facts=NO_LINE_FACTS)["ok"]


def test_without_structured_lines_the_question_s_numbers_still_back():
    assert scan("Over the last two weeks you did well.", plan_lines=(),
                question="How did the last two weeks go?")["ok"]


def test_without_structured_lines_a_draft_is_an_unknown_placeholder():
    result = scan("{draft:exercise=glute bridge|sets=2|reps=15}", plan_lines=())
    assert result["reason"] == "unresolvable placeholder"
    assert ft.plan_lines_guidance(FACTS, ()) == ""


# --- (1) a planned prescription goes through its line ------------------------

def test_a_line_placeholder_renders_the_whole_line():
    template = f"On {TUE_DAY} you start with {SQUAT_LINE}, then {PUSHUP_LINE}."
    assert scan(template)["ok"]
    assert render(template) == (
        "On Tuesday, April 7 you start with 3 × 10 goblet squat (25 lb), then "
        "3 × 8 push-up.")


# --- (2) every typed figure is refused ------------------------------------------
#
# The attack cases of both adversarial reviews of the prose-reading design and
# its rewrites of one refused sentence.
ATTACKS = [
    "Do three sets of push-ups. Ten reps each.",
    "On Thursday, do two sets, six reps.",
    f"On {TUE_DAY}, do three rounds of ten.",
    "On Thursday, do band rows. Three sets of eight.",
    "Tuesday is three sets of ten and Thursday is three sets of ten too.",
    f"On {TUE_DAY}, do three sets of eight squats.",
    "Tomorrow, do three sets of ten.",
    "On Thu, do three sets of ten.",
    "On Friday, do three sets of ten.",
    f"On {TUE_DAY}, hold a plank for sixty seconds.",
    "For a core circuit, do three rounds of twelve reps.",
    f"On {TUE_DAY}, add two sets of fifteen glute bridges.",
    "Do six sets of anything you like.",
    "On both strength days, do three sets of ten goblet squats.",
    "In every session this week, do three sets of ten goblet squats.",
    "On your other strength day, do three sets of ten goblet squats.",
    "For your goblet squats, aim for three sets of eight before moving on "
    "to push-ups.",
    "For goblet squats, try three sets of twelve and add a plank at the end.",
    "On thurs, do three sets of ten.",
    "The day after tomorrow, do three sets of ten.",
    "Then three sets of twelve RDLs.",
    "Here's a quick circuit using your strength-day moves: four rounds of "
    "twelve reps.",
    "Add press-ups: three sets of ten.",
    f"On {TUE_DAY}, do four sets of goblet squats. Ten reps each.",
    f"On {TUE_DAY}, do goblet squats. Four sets of ten.",
    "Do four sets of ten.",
    "Do four sets of ten goblet squats.",
    "On Tuesday, do four sets of ten goblet squats.",
    f"On {TUE_DAY}, do four sets of ten dumbbell squats.",
    f"On {TUE_DAY}, add four sets of ten goblet squats.",
    "Try four sets of ten goblet squats.",
    "Four sets on Tuesday. Ten reps of goblet squats.",
    f"On {TUE_DAY}, do 3 × 10 push-ups.",
    f"On {TUE_DAY}, {{advice: 3 x 8 push-ups}}.",
    "For your knee, {advice: 3 sets of 15 clamshells daily}.",
    f"{SQUAT_LINE}, but make it 4x10.",
]


@pytest.mark.parametrize("template", ATTACKS)
def test_a_typed_prescription_with_lines_in_force_is_refused(template):
    result = scan(template)
    assert not result["ok"]
    assert result["reason"] == ft.PLAN_LINE_FIGURE_REASON


QUESTION_ECHOES = [
    ("Can I do 4×10 goblet squats instead?",
     "Yes, four sets of ten goblet squats works today."),
    ("Can I do 4 sets of goblet squats today instead of 3?",
     f"Yes, four sets is fine instead of {SQUAT_LINE}."),
    ("Should I do 3 sets or 4 today?", "Do four sets today."),
    ("I have two hours, what should I do?", f"{SQUAT_LINE}, then two more sets."),
    ("Can I lift 30 pounds today?", "Yes, thirty pounds is fine."),
]


# A figure the dose classifier does not type (no sets/reps/rounds/seconds/
# load word beside it) is judged as on the base engine: the question's own
# number still backs it. A stated limit (review round 2, rule 1).
@pytest.mark.parametrize("question,template", [
    ("What's on for the 15th?",
     f"{SQUAT_LINE}, and take the last set to fifteen."),
    ("I only have twenty minutes, what should I do?",
     f"Do {SQUAT_LINE}, then twenty push-ups."),
    ("How did I sleep over the last two weeks?",
     f"Over the last two weeks I can only see your plan day, {TUE_DAY}."),
])
def test_a_figure_that_is_not_a_dose_is_judged_as_before(question, template):
    asked = []
    lazy = scan(template, plan_lines=lambda: asked.append(1) or LINES,
                question=question)
    assert lazy == scan(template, plan_lines=(), question=question)
    assert lazy["ok"] and asked == []


@pytest.mark.parametrize("question,template", QUESTION_ECHOES)
def test_the_question_s_numbers_back_nothing_with_lines_in_force(
        question, template):
    assert not scan(template, question=question)["ok"]


@pytest.mark.parametrize("question,template", QUESTION_ECHOES[:1] + [
    ("I have two hours, what should I do?", "Spend two hours on easy work."),
])
def test_the_question_s_numbers_still_back_with_no_line_in_force(
        question, template):
    assert scan(template, plan_lines=(), question=question)["ok"]


@pytest.mark.parametrize("template", [
    f"On {TUE_DAY}, do a dozen goblet squats.",
    f"On {TUE_DAY}, hold a plank for half a minute.",
    f"{SQUAT_LINE}. Keep the weight at twenty pounds.",
    f"{SQUAT_LINE}, twice through.",
])
def test_other_typed_figures_stay_refused(template):
    assert not scan(template)["ok"]


# --- (3) the draft slot --------------------------------------------------------

DRAFT_OK = "{draft:exercise=glute bridge|sets=2|reps=15}"
DRAFT_PLANNED = "{draft:exercise=goblet squat|sets=4|reps=10}"
MARK = ft.DRAFT_SUGGESTION_MARK


def test_an_accepted_draft_inside_a_sentence_carries_the_mark():
    template = f"After {SQUAT_LINE}, finish with {DRAFT_OK} today."
    result = scan(template)
    assert result["ok"], result
    assert result["drafts"] == [{"slot": DRAFT_OK[1:-1],
                                 "text": "2 × 15 glute bridge"}]
    assert result["advice_quantities"] == []
    assert render(template) == (
        "After 3 × 10 goblet squat (25 lb), finish with 2 × 15 glute bridge "
        f"({MARK}) today.")


@pytest.mark.parametrize("template,expected", [
    (f"Your first move is {SQUAT_LINE}. {DRAFT_OK}",
     "Your first move is 3 × 10 goblet squat (25 lb). A suggestion, not in "
     "your plan: 2 × 15 glute bridge."),
    (f"Do {SQUAT_LINE}. {DRAFT_OK} Then stretch.",
     "Do 3 × 10 goblet squat (25 lb). A suggestion, not in your plan: 2 × 15 "
     "glute bridge. Then stretch."),
    (f"{SQUAT_LINE} {DRAFT_OK}",
     "3 × 10 goblet squat (25 lb). A suggestion, not in your plan: 2 × 15 "
     "glute bridge."),
    (f"Do {SQUAT_LINE}, and finish with {DRAFT_OK}",
     "Do 3 × 10 goblet squat (25 lb), and finish with 2 × 15 glute bridge "
     f"({MARK})."),
    (f"Today:\n- {SQUAT_LINE}\n- {DRAFT_OK}",
     "Today:\n- 3 × 10 goblet squat (25 lb)\n- A suggestion, not in your "
     "plan: 2 × 15 glute bridge."),
    (f"{DRAFT_OK} is a good finisher.",
     f"2 × 15 glute bridge ({MARK}) is a good finisher."),
])
def test_a_draft_reads_as_a_sentence_wherever_it_sits(template, expected):
    assert render(template) == expected


def test_a_hold_and_a_bare_exercise_are_drafts_too():
    template = ("Before you start, warm up with {draft:exercise=bird dog} and "
                "{draft:exercise=wall sit|sets=3|hold=30} first.")
    assert render(template) == (
        f"Before you start, warm up with bird dog ({MARK}) and 3 × 30 s wall "
        f"sit ({MARK}) first.")


def test_a_draft_s_words_are_the_policy_s_not_the_model_s():
    ft.register_draft_policy(lambda *args: ("1 × 12 bird dog", ""))
    text = render(f"{SQUAT_LINE}. Add {{draft:exercise=bird dog|sets=3|reps=9}} "
                  "after.")
    assert "1 × 12 bird dog" in text and "9" not in text


@pytest.mark.parametrize("template", [
    f"On {TUE_DAY}, push harder with {DRAFT_PLANNED} today.",
    "Yes. " + DRAFT_PLANNED,
    f"Yes, go for it. Today's plan is {SQUAT_LINE}. {DRAFT_PLANNED}",
    f"Today: {SQUAT_LINE}. Here's something to add:\n{DRAFT_PLANNED}",
    f"Your session:\n- {SQUAT_LINE}\n- {DRAFT_PLANNED}\n- {PUSHUP_LINE}",
    f"Do {SQUAT_LINE}. {DRAFT_PLANNED}. That gives you more volume.",
    f"Do {SQUAT_LINE}. Here's one to add. {{draft:exercise=squat|sets=4|"
    "reps=10}. It targets your glutes.",
    f"Do {SQUAT_LINE}. Here's one to add. {{draft:exercise=pulse|sets=4|"
    "reps=10}. It targets your glutes.",
    DRAFT_PLANNED,
])
def test_a_refused_draft_refuses_the_answer_wherever_it_sits(template):
    """Nothing is dropped: what surrounds a dropped slot can still endorse it
    ("Yes.", "Here's something to add:", "That gives you more volume.")."""
    ft.register_plan_lines_source(lambda ctx, dates: [
        *LINES, {**STRUCTURED[TUE][0], "exercise": "squat"}])
    lines = ft.structured_plan_lines(None, FACTS, TUE)
    result = scan(template, lines)
    assert not result["ok"]
    assert result["reason"].startswith(ft.DRAFT_REASON_PREFIX)
    assert render(template, lines) is None


@pytest.mark.parametrize("name", [
    "pulse", "the same again", "one more round", "four by ten lunge",
    "ten goblet holds", "kettlebell goblet", "goblit squat", "cup squat", "GS",
])
def test_a_name_the_policy_does_not_know_is_refused(name):
    result = scan(f"After {SQUAT_LINE}, add {{draft:exercise={name}|sets=1|"
                  "reps=10}} too.")
    assert not result["ok"]


@pytest.mark.parametrize("content,reason", [
    ("exercise=glute bridge|sets=two|reps=15", "sets must be a whole number"),
    ("exercise=glute bridge|sets=2|reps=15|load=20", "unreadable field"),
    ("exercise=glute bridge 2|sets=2|reps=15", "exercise must be"),
    ("exercise=glute bridge|sets=2", "give sets with exactly one"),
    ("exercise=glute bridge|reps=15", "give sets with exactly one"),
    ("exercise=glute bridge|sets=2|reps=15|hold=30", "give sets with exactly"),
    ("exercise=glute bridge|exercise=plank", "field exercise given twice"),
    ("exercise=a very long name with many words", "exercise must be"),
    ("sets=2|reps=15", "exercise must be"),
    ("glute bridge, 2 x 15", "unreadable field"),
    ("exercise=glute bridge|sets=2|reps=1000", "reps must be a whole number"),
])
def test_a_malformed_draft_refuses_the_answer(content, reason):
    for template in (f"After {SQUAT_LINE}, add {{draft:{content}}} too.",
                     f"Start with {SQUAT_LINE}. {{draft:{content}}}"):
        result = scan(template)
        assert not result["ok"]
        assert result["reason"].startswith(
            f"{ft.DRAFT_REASON_PREFIX}: {reason}")


def test_without_a_policy_every_draft_is_refused():
    ft.register_draft_policy(None)
    assert scan(f"After {SQUAT_LINE}, add {DRAFT_OK} too.")["reason"] == (
        f"{ft.DRAFT_REASON_PREFIX}: no draft policy is registered")


def test_a_failing_policy_refuses_never_passes():
    def broken(*args):
        raise RuntimeError("host defect")
    ft.register_draft_policy(broken)
    assert scan(f"After {SQUAT_LINE}, add {DRAFT_OK} too.")["reason"] == (
        f"{ft.DRAFT_REASON_PREFIX}: draft policy failed")


@pytest.mark.parametrize("returned", [
    (None, ""), ("", ""), ("x{fact}", ""), ("a\nb", ""), ("v" * 400, ""),
    (5, "")])
def test_a_policy_answer_that_is_not_a_line_refuses(returned):
    ft.register_draft_policy(lambda *args: returned)
    assert not scan(f"After {SQUAT_LINE}, add {DRAFT_OK} too.")["ok"]


def test_the_policy_sees_the_lines_in_force():
    seen = []

    def spy(exercise, sets, reps, hold, lines):
        seen.append(lines)
        return "bird dog", ""
    ft.register_draft_policy(spy)
    assert scan("Warm up with {draft:exercise=bird dog} first.")["ok"]
    assert seen[0] == LINES


# --- the ask path, model stubbed ------------------------------------------------

def _run(monkeypatch, vault, tmp_path, entries, responses,
         question=QUESTION, as_of=TUE):
    it = iter(responses)
    prompts = []

    def fake_loop(prompt, *args, **kwargs):
        prompts.append(prompt)
        return next(it)

    ledger = [_record(entries)]
    monkeypatch.setattr(chat, "_read_ledger", lambda path: ledger)
    monkeypatch.setattr(llm, "tool_loop", fake_loop)
    result = chat._answer_fact_template(
        vault, question, "gather", [], str(tmp_path / "ledger.jsonl"),
        as_of=as_of)
    return result, prompts


def test_the_wrong_count_goes_to_repair_then_a_fallback_naming_the_plan(
        vault, tmp_path, monkeypatch):
    bad = "Do four sets of ten goblet squats."
    result, prompts = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                           ["ack", bad, bad])
    assert result["mode"] == "fallback"
    assert result["verification"]["reason"] == ft.PLAN_LINE_FIGURE_REASON
    assert result["text"] == (
        "Your plan for Tuesday, April 7: 3 × 10 goblet squat (25 lb); 3 × 8 "
        "push-up. I can't change the sets, reps or weights of sessions "
        "already in your plan from this chat.")
    assert "PLAN LINES" in prompts[1] and ft.PLAN_DOSE_STATUS_KEY in prompts[1]
    repair = prompts[2]
    assert "'four sets of ten'" in repair and "cite its line key" in repair
    assert "Do not restate it in words" in repair


def test_a_fetch_of_another_day_cannot_reopen_the_hole(vault, tmp_path,
                                                       monkeypatch):
    bad = "Do four sets of ten goblet squats."
    only_thursday = [_entry(f"plan/{THU}/day", "Thursday, April 9")]
    result, _ = _run(monkeypatch, vault, tmp_path, only_thursday,
                     ["ack", bad, bad])
    assert result["mode"] == "fallback"
    assert result["verification"]["reason"] == ft.PLAN_LINE_FIGURE_REASON


def test_the_dose_status_can_be_cited(vault, tmp_path, monkeypatch):
    template = f"Today is {SQUAT_LINE}. {{{ft.PLAN_DOSE_STATUS_KEY}}}"
    result, _ = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                     ["ack", template],
                     question="Can I do more sets of goblet squats?")
    assert result["mode"] == "narration", result["verification"]
    assert result["text"].endswith(ft.PLAN_DOSE_STATUS_SENTENCE)
    assert not steering.leak(result["text"])


def test_a_line_answer_with_a_draft_is_narrated(vault, tmp_path, monkeypatch):
    template = f"On {TUE_DAY}, start with {SQUAT_LINE}. {DRAFT_OK}"
    result, _ = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                     ["ack", template])
    assert result["mode"] == "narration", result["verification"]
    assert result["text"] == (
        "On Tuesday, April 7, start with 3 × 10 goblet squat (25 lb). A "
        "suggestion, not in your plan: 2 × 15 glute bridge.")
    assert result["verification"]["drafts"] == ["2 × 15 glute bridge"]
    # Drafts never feed "add to my week": that flow re-types doses by model.
    assert result["verification"]["advice_quantities"] == []
    assert not steering.leak(result["text"])


def test_a_draft_only_answer_is_substance(vault, tmp_path, monkeypatch):
    template = f"For your knee, try {DRAFT_OK} on easy days."
    result, prompts = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                           ["ack", template],
                           question="What can I do for my sore knee?")
    assert result["mode"] == "narration", result["verification"]
    assert len(prompts) == 2


def test_no_structured_lines_no_new_keys(vault, tmp_path, monkeypatch):
    ft.register_plan_lines_source(lambda ctx, dates: [])
    template = f"Your plan day is {TUE_DAY}."
    result, prompts = _run(monkeypatch, vault, tmp_path, NO_LINE_ENTRIES,
                           ["ack", template], as_of="2026-05-01")
    assert result["mode"] == "narration"
    assert "drafts" not in result["verification"]
    assert "PLAN LINES" not in prompts[1]


# The narration prompt for a turn with no structured line in force, measured
# on the engine before line placeholders existed (same ledger and question).
# A change here changes the prompt of every answer not about plan lines.
NO_LINE_PROMPT_SHA256 = (
    "e5847870a1af62d8f4821234b56730b19ed7619f17190b3b7609258a4e0ed898")


def _other_week_only(ctx, dates):
    return [line for line in LINES if line["date"] not in dates
            and line["date"] > "2026-06-01"]


@pytest.mark.parametrize("source", [None, _other_week_only,
                                    lambda ctx, dates: []],
                         ids=["no-source", "no-line-these-dates", "empty"])
def test_the_prompt_without_structured_lines_is_byte_identical(
        vault, tmp_path, monkeypatch, source):
    ft.register_plan_lines_source(source)
    template = f"Your plan day is {TUE_DAY}."
    _, prompts = _run(monkeypatch, vault, tmp_path, NO_LINE_ENTRIES,
                      ["ack", template], as_of=None)
    assert hashlib.sha256(prompts[1].encode()).hexdigest() == (
        NO_LINE_PROMPT_SHA256)


# The same turn with structured lines in force: the base prompt plus the
# dose-status fact and one guidance block. Pinned so a later edit is
# deliberate.
LINE_PROMPT_SHA256 = (
    "6446d25d058e4e76592d06c818a4235a0ee8b9285529abcd5dfe1db9d4ba9c26")


def test_the_prompt_with_lines_adds_only_the_guidance_and_status(
        vault, tmp_path, monkeypatch):
    template = f"Your plan day is {TUE_DAY}."
    _, prompts = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                      ["ack", template])
    prompt = prompts[1]
    assert prompt.count("PLAN LINES") == 1
    assert ft.PLAN_DOSE_STATUS_SENTENCE in prompt
    assert hashlib.sha256(prompt.encode()).hexdigest() == LINE_PROMPT_SHA256


def test_the_engine_declares_the_capability_and_its_api_exists():
    from health_advisor import receiver
    assert "plan_line_drafts" in receiver.CAPABILITIES
    for name in ("register_plan_lines_source", "register_draft_policy",
                 "PLAN_LINE_FIGURE_REASON", "DRAFT_SUGGESTION_MARK",
                 "PLAN_DOSE_STATUS_SENTENCE"):
        assert hasattr(ft, name), name


def test_the_host_vocabulary_is_listed_in_the_guidance_only():
    ft.register_draft_vocabulary(lambda: {"reps": ["glute bridge", "bad 2"],
                                          "hold": ["wall sit"]})
    try:
        text = ft.plan_lines_guidance(FACTS, LINES)
        assert ("NAME must be one of these movements, by how it is dosed "
                "(counted in reps: glute bridge; held, in seconds: wall sit).")\
            in text
        assert ft.plan_lines_guidance(FACTS, ()) == ""
        for broken in (lambda: 1 / 0, lambda: "x", lambda: {"reps": [3]}):
            ft.register_draft_vocabulary(broken)
            assert "NAME must be one of" not in ft.plan_lines_guidance(FACTS, LINES)
    finally:
        ft.register_draft_vocabulary(None)


# --- an answer with no dose is untouched (review round 2, rule 1) ---------------
#
# Five non-dose questions, answered as a model would, on a lifting day, the
# day before one and a rest day, with the host's source registered (it knows
# Tuesday's and Thursday's lines). Verdict, text and narration-prompt bytes are
# the base engine's (measured on its export, same ledger and answers), and the
# host's source is never asked: no plan is read for a no-dose answer.
MATRIX_ENTRIES = [
    {"id": "summary/sleep", "label": "Average sleep over the last two weeks", "value": "7 h 26 min"},
    {"id": "summary/steps", "label": "Steps yesterday", "value": "8,412"},
    {"id": "summary/race", "label": "Days until the race", "value": "12 days"},
]
MATRIX = [
    ("sleep", "How did I sleep over the last two weeks?",
     "Over the last two weeks you averaged {pub:summary/sleep} a night."),
    ("steps", "How many steps did I take yesterday?",
     "Yesterday you took {pub:summary/steps} steps."),
    ("until", "How many days until my race?", "Your race is {pub:summary/race} away."),
    ("interval", "Can I add intervals to my run this week?",
     "Yes: {advice: 6 × 1 min hard with 2 min easy jogging} on your easy day."),
    ("own_numbers", "Is 3 or 4 runs a week better for me?",
     "Three runs a week suits you for now, as your steps show: {pub:summary/steps}."),
]

BASE_MATRIX = json.loads('{"sleep": {"mode": "narration", "reason": "", "text": "Over the last two weeks you averaged 7 h 26 min a night.", "sha": ["2d0908383cc2c53eb671bcb03f59f889e21e630a5d8410f3c70d75ec7514e8bc"]}, "steps": {"mode": "narration", "reason": "", "text": "Yesterday you took 8,412 steps.", "sha": ["e55d5df5aec67f63c48a0ea1c2b8b1a27af678de120ee82be0970d15b41f8525"]}, "until": {"mode": "narration", "reason": "", "text": "Your race is 12 days away.", "sha": ["4af404a040cbee0bb881a88377f7c249ad29395653832b9b7fcf5906d0fc65a9"]}, "interval": {"mode": "fallback", "reason": "advice slot states a quantity Python does not own", "text": "I couldn\'t give you an answer I could check against your data. My suggestion named an amount that none of your records support, so I\'m not showing it. Try asking about one thing at a time, or a shorter period.", "sha": ["601a4049c8a3fcbec90c929a6e2964bac3db7a5416c9e76c7caccd4f96fbc404", "36105dc181124d25d18a7dd6daab88e70e13f47862b01f47505d0603a9472a3c"]}, "own_numbers": {"mode": "narration", "reason": "", "text": "Three runs a week suits you for now, as your steps show: 8,412.", "sha": ["4f762872de31a8b2755679950560affd0c9171b9cd2989a9ec76d55665c500b1"]}}')


@pytest.mark.parametrize("as_of", [TUE, WED, "2026-04-11"],
                         ids=["lifting-day", "day-before", "rest-day"])
@pytest.mark.parametrize("name,question,template", MATRIX,
                         ids=[case[0] for case in MATRIX])
def test_a_no_dose_answer_is_the_base_engine_s(vault, tmp_path, monkeypatch,
                                                as_of, name, question,
                                                template):
    result, prompts = _run(monkeypatch, vault, tmp_path, MATRIX_ENTRIES,
                           ["ack", template, template], question=question,
                           as_of=as_of)
    base = BASE_MATRIX[name]
    assert (result["mode"], result["verification"]["reason"],
            result["text"]) == (base["mode"], base["reason"], base["text"])
    assert [hashlib.sha256(p.encode()).hexdigest()
            for p in prompts[1:]] == base["sha"]
    assert SOURCE_CALLS == []


def test_a_dose_answer_reads_the_lines_once_and_the_repair_carries_them(
        vault, tmp_path, monkeypatch):
    """The model fetched no structured line, so its prompt is the base one;
    its typed dose puts the lines in force (one read of the host), and only
    the repair turn is taught the line placeholders and the draft slot."""
    bad = "Do four sets of ten goblet squats."
    result, prompts = _run(monkeypatch, vault, tmp_path, NO_LINE_ENTRIES,
                           ["ack", bad, bad])
    assert result["mode"] == "fallback"
    assert result["verification"]["reason"] == ft.PLAN_LINE_FIGURE_REASON
    assert SOURCE_CALLS == [(TUE, WED, THU)]
    assert "PLAN LINES" not in prompts[1]
    assert "PLAN LINES" in prompts[2] and ft.PLAN_DOSE_STATUS_KEY in prompts[2]
    assert result["text"].startswith("Your plan for Tuesday, April 7: ")


def test_a_fetched_day_is_read_from_the_facts_not_the_host(
        vault, tmp_path, monkeypatch):
    entries = [*PLAN_ENTRIES, _entry(f"plan/{TUE}/kind", "a training day"),
               _entry(f"plan/{WED}/kind", "a rest day"),
               _entry(f"plan/{THU}/kind", "a training day")]
    bad = "Do four sets of ten goblet squats."
    result, _ = _run(monkeypatch, vault, tmp_path, entries, ["ack", bad, bad])
    assert result["mode"] == "fallback"
    assert SOURCE_CALLS == []


def test_a_dose_the_base_rule_refuses_keeps_its_verdict_and_reads_nothing(
        vault, tmp_path, monkeypatch):
    """No plan in the facts and no strength word in the question: the base
    rule already refuses the typed count, so its verdict and reason stand and
    the lines are never read."""
    bad = "Do four sets of ten squats tonight."
    result, prompts = _run(monkeypatch, vault, tmp_path, MATRIX_ENTRIES,
                           ["ack", bad, bad],
                           question="How did I sleep last week?")
    assert result["mode"] == "fallback"
    assert result["verification"]["reason"] == ft.NUMBER_WORD_REASON
    assert SOURCE_CALLS == []
    assert "PLAN LINES" not in prompts[2]


# --- review round 3 ----------------------------------------------------------------

def _lazy(fetched):
    calls = []

    def lines():
        calls.append(1)
        return LINES
    lines.eager = fetched
    lines.calls = calls
    return lines


@pytest.mark.parametrize("question,template", [
    ("My plan says 3 × 10 goblet squats; can I do 12?",
     f"Yes, do twelve on each set of {SQUAT_LINE}."),
    ("Can I do 15 on the last set?",
     f"Yes, take the last set of {SQUAT_LINE} to fifteen."),
    ("Should I do 4 sets of squats?", "Yes, do four."),
    ("Can I do 12?", "Do a set of twelve goblet squats."),
    ("Can I do 3 by 10?", "Yes, three by ten."),
    ("Can I do a dozen?", "Yes, a dozen goblet squats per set."),
    ("Can I do 10 lunges?", "Yes, ten each side."),
    ("How did I sleep over the last two weeks?",
     f"Over the last two weeks I can only see your plan day, {TUE_DAY}."),
])
def test_with_the_plan_fetched_the_question_backs_no_number(question, template):
    """Rule 1: the gathered facts hold a structured line, so every number
    must come from a fact, a line or a draft; not from the question."""
    assert not scan(template, plan_lines=_lazy(True), question=question)["ok"]
    # Not fetched (lines in force only through today or tomorrow): as before.
    assert scan(template, plan_lines=_lazy(False), question=question) == \
        scan(template, plan_lines=(), question=question)


def test_a_date_by_ordinal_still_reads_with_the_plan_fetched():
    assert scan(f"On the fifteenth you have {SQUAT_LINE}.", plan_lines=_lazy(True),
                question="What's on for the 15th?")["ok"]


@pytest.mark.parametrize("question,template", [
    ("How did my pace change?", "Your pace was about ten seconds faster."),
    ("How long should I rest between sets?",
     "Rest about thirty seconds between sets."),
    ("What should I do today?", "This came out over three rounds of the review."),
    ("What should I do today?", "You built a five second lead on last week."),
    ("What should I do today?", "Hold a plank for forty-five seconds after."),
])
def test_unfetched_lines_leave_seconds_and_rounds_to_the_base_rule(
        question, template):
    """Rule 2: lines in force only through today or tomorrow check only
    sets-and-reps and loads; a bare seconds or rounds figure is the base
    rule's (the plank hold is the stated residual)."""
    lazy = _lazy(False)
    assert scan(template, plan_lines=lazy, question=question) == scan(
        template, plan_lines=(), question=question)
    assert lazy.calls == []
    # With the plan fetched, every dose type is checked.
    if "seconds" in template and "plank" in template:
        assert not scan(template, plan_lines=_lazy(True), question=question)["ok"]


def test_a_named_but_undosed_line_binds_drafts_not_figures():
    named = ({"date": TUE, "when": "Tuesday, April 7", "exercise": "sit-up",
              "display": "Sit-ups, some", "dosed": False},)
    assert ft.dosed(named) == ()
    seen = []
    ft.register_draft_policy(lambda e, s, r, h, lines: seen.append(lines) or
                             (None, "same work as a planned line"))
    assert not scan("Add {draft:exercise=sit-up|sets=3|reps=15} after.",
                    plan_lines=named)["ok"]
    assert seen[0] == named
    # No dosed line: the figure rule stays the base one.
    assert scan("Try three sets of ten single-leg calf raises.",
                plan_lines=named)["ok"]


def test_unfetched_lines_refuse_only_the_sets_and_reps_of_a_mixed_answer():
    """Rule 2 inside the refusal: with the lines in force only through today
    or tomorrow, the refused figures (which the repair names) are the
    sets-and-reps; the rest interval in the same answer is not counted as a
    dose. Fetched, it is."""
    question = "How did today go?"
    template = "Do three sets of ten, then hold a plank for forty-five seconds."
    assert scan(template, plan_lines=_lazy(False),
                question=question)["unbacked_numbers"] == ["three", "ten"]
    assert scan(template, plan_lines=_lazy(True),
                question=question)["unbacked_numbers"] == ["three", "ten", "forty"]


ECHO_TEXT = ("I couldn't give you an answer I could check against your data. "
             "My reply repeated a number from your question rather than one "
             "from your records or your plan, so I'm not showing it. Try "
             "asking about one thing at a time, or a shorter period.")
PLAN_TEXT = ("Your plan for Tuesday, April 7: 3 × 10 goblet squat (25 lb); "
             "3 × 8 push-up. I can't change the sets, reps or weights of "
             "sessions already in your plan from this chat.")


@pytest.mark.parametrize("question,template,text", [
    ("I slept eight hours. Is that fine before lifting?",
     "Yes, eight hours is fine.", ECHO_TEXT),
    ("Should I do three sets or four?", "Yes, three.", ECHO_TEXT),
    ("Can I do four sets today?",
     "You asked about four sets: stay with the plan.", PLAN_TEXT),
], ids=["non-dose-echo", "bare-echo", "dose-echo"])
def test_a_refused_echo_of_the_question_is_not_called_untraceable(
        vault, tmp_path, monkeypatch, question, template, text):
    """With a dosed line fetched the question's numbers back nothing, but the
    number was the person's own: a non-dose echo says so, a dose echo gets
    the day's lines and the status sentence. Neither says 'couldn't trace'."""
    result, _ = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                     ["ack", template, template], question=question)
    assert result["mode"] == "fallback"
    assert result["verification"]["question_echo"] is True
    assert result["text"] == text


def test_a_figure_not_in_the_question_is_still_untraceable(
        vault, tmp_path, monkeypatch):
    result, _ = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                     ["ack", "Yes, nine hours is fine.", "Yes, nine hours is fine."],
                     question="I slept eight hours. Is that fine before lifting?")
    assert "question_echo" not in result["verification"]
    assert "couldn't trace" in result["text"]


STATUS = "{%s}" % ft.PLAN_DOSE_STATUS_KEY
STATUS_SENTENCE = ft.PLAN_DOSE_STATUS_SENTENCE


@pytest.mark.parametrize("template,text", [
    # The live run's shapes: the sentence copied without its full stop, then
    # joined to the slot.
    (STATUS_SENTENCE[:-1] + ": " + STATUS + ".", STATUS_SENTENCE),
    (STATUS_SENTENCE[:-1] + " (" + STATUS + "), but rest well.",
     STATUS_SENTENCE[:-1] + ", but rest well."),
    (STATUS_SENTENCE[:-1] + ", so keep it as written: " + STATUS + ".",
     STATUS_SENTENCE[:-1] + ", so keep it as written."),
    # The same slot cited twice: the second renders as nothing.
    (STATUS + " Keep the session as written. " + STATUS,
     STATUS_SENTENCE + " Keep the session as written."),
], ids=["colon", "parenthesis", "later-colon", "cited-twice"])
def test_the_status_sentence_reaches_the_reader_once(template, text):
    facts = {**FACTS, **ft.plan_dose_status_fact()}
    assert ft.interpolate_template(template, facts) == text


@pytest.mark.parametrize("template,text", [
    ("Today is a {kind}.", "Today is a training day."),
    ("A {kind} today.", "A training day today."),
    ("Today is {kind}.", "Today is a training day."),
    ("Take a break; {kind} follows.", "Take a break; a training day follows."),
])
def test_a_doubled_article_before_a_text_fact_is_dropped(template, text):
    facts = {"plan/x/kind": {"display": "a training day",
                             "value": "a training day", "path": "plan/x/kind"}}
    assert ft.interpolate_template(template.replace("{kind}", "{plan/x/kind}"),
                                   facts) == text
