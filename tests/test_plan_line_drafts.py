"""Published plan lines: the line placeholder, the refusal, the draft slot.

When the closed fact set carries a host's published plan lines
(``pub:plan/<date>/line/<n>``), a planned prescription reaches the user only
through that line's placeholder, any sets/reps/rounds/seconds/load figure the
model types is refused, and new work goes in a ``{draft:...}`` slot that the
host's policy judges and Python renders. Without lines nothing changes.

Every plan below is invented.
"""
from __future__ import annotations

import hashlib

import pytest

from health_advisor import chat, fact_template as ft, llm, steering

DECLARED = ft.DECLARED_FACTS_RESULT_KEY
TUE, THU, SAT = "2026-04-07", "2026-04-09", "2026-04-11"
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
    _entry(f"plan/{TUE}/line/3", "Rest 60 s between sets"),
    _entry(f"plan/{TUE}/line/4", "3 rounds"),
    _entry(f"plan/{THU}/day", "Thursday, April 9"),
    _entry(f"plan/{THU}/line/1", "4 × 6 split squat a side"),
    _entry(f"plan/{THU}/line/2", "2 × 8-12 band row"),
    _entry(f"plan/{SAT}/day", "Saturday, April 11"),
    _entry(f"plan/{SAT}/line/1", "6 × 400 m"),
]
NO_LINE_ENTRIES = [e for e in PLAN_ENTRIES if "/line/" not in e["id"]]
TUE_DAY = "{%s}" % _key(f"plan/{TUE}/day")
THU_DAY = "{%s}" % _key(f"plan/{THU}/day")
SQUAT_LINE = "{%s}" % _key(f"plan/{TUE}/line/1")
PUSHUP_LINE = "{%s}" % _key(f"plan/{TUE}/line/2")


def _record(entries, sequence=1):
    return {"sequence": sequence, "tool_name": "any_host_tool",
            "result": {DECLARED: list(entries)}, "result_elided": False}


def _facts(entries=PLAN_ENTRIES):
    return ft.build_declared_facts([_record(entries)])


FACTS = _facts()
NO_LINE_FACTS = _facts(NO_LINE_ENTRIES)


def _words(text):
    return {w.rstrip("s") for w in text.lower().replace("-", " ").split()}


def toy_policy(exercise, sets, reps, hold, lines):
    """A stand-in host policy: a name sharing a word with a line is that line."""
    for line in lines:
        if _words(exercise) & _words(line):
            return None, "names a published line"
    if sets is None:
        return exercise.lower(), ""
    if not 1 <= sets <= 4:
        return None, "sets out of bounds"
    dose = f"{sets} × {hold} s" if hold is not None else f"{sets} × {reps}"
    return f"{dose} {exercise.lower()}", ""


@pytest.fixture(autouse=True)
def policy():
    ft.register_draft_policy(toy_policy)
    yield toy_policy
    ft.register_draft_policy(None)


def scan(template, facts=FACTS, question=QUESTION):
    return ft.scan_template(template, facts, question=question,
                            unbacked_numbers=True)


# --- outside plan lines: unchanged -------------------------------------------

def test_no_line_facts_means_no_plan_lines():
    assert ft.carries_plan_lines(FACTS)
    assert not ft.carries_plan_lines(NO_LINE_FACTS)
    assert ft.plan_lines_guidance(NO_LINE_FACTS) == ""
    assert ft.plan_lines_guidance({}) == ""


@pytest.mark.parametrize("template", [
    "Try three sets of ten single-leg calf raises each day.",
    "{advice: 3 sets of 10 single-leg calf raises}",
    "For a core circuit, do three rounds of twelve reps.",
    f"On {TUE_DAY}, do four sets of ten goblet squats.",
])
def test_without_lines_the_prescription_exemption_still_admits(template):
    """The old exemption, where it applied, still applies: plan facts with no
    published line, or a strength question with no plan facts at all."""
    assert scan(template, NO_LINE_FACTS)["ok"]
    if "{" not in template:
        assert scan(template, {}, "Can you give me a rehab routine for "
                                  "my calf pain?")["ok"]


def test_without_lines_a_draft_slot_is_an_unknown_placeholder():
    result = scan("{draft:exercise=glute bridge|sets=2|reps=15}", NO_LINE_FACTS)
    assert not result["ok"]
    assert result["reason"] == "unresolvable placeholder"
    assert result["drafts"] == [] and result["dropped_drafts"] == []


# --- (1) a planned prescription goes through its line ------------------------

def test_a_line_placeholder_renders_the_whole_line():
    template = f"On {TUE_DAY} you start with {SQUAT_LINE}, then {PUSHUP_LINE}."
    assert scan(template)["ok"]
    assert ft.interpolate_template(template, FACTS) == (
        "On Tuesday, April 7 you start with 3 × 10 goblet squat (25 lb), then "
        "3 × 8 push-up.")


# --- (2) every typed prescription is refused ----------------------------------
#
# The attack cases of both adversarial reviews of the prose-reading design,
# plus its rewrites of one refused sentence. Under this design none of them
# can be narrated: each types a figure, and a typed figure beside a published
# line is refused whatever it says and whichever day or exercise it is about.
ATTACKS = [
    # first review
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
    # second review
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
    # the rewrites of "four sets of ten goblet squats"
    f"On {TUE_DAY}, do four sets of goblet squats. Ten reps each.",
    f"On {TUE_DAY}, do goblet squats. Four sets of ten.",
    "Do four sets of ten.",
    "Do four sets of ten goblet squats.",
    "On Tuesday, do four sets of ten goblet squats.",
    f"On {TUE_DAY}, do four sets of ten dumbbell squats.",
    f"On {TUE_DAY}, add four sets of ten goblet squats.",
    "Try four sets of ten goblet squats.",
    "Four sets on Tuesday. Ten reps of goblet squats.",
    # digits and slots
    f"On {TUE_DAY}, do 3 × 10 push-ups.",
    f"On {TUE_DAY}, {{advice: 3 x 8 push-ups}}.",
    "For your knee, {advice: 3 sets of 15 clamshells daily}.",
    f"{SQUAT_LINE}, but make it 4x10.",
]


@pytest.mark.parametrize("template", ATTACKS)
def test_a_typed_prescription_beside_published_lines_is_refused(template):
    result = scan(template)
    assert not result["ok"]
    assert result["reason"] == ft.PLAN_LINE_FIGURE_REASON


@pytest.mark.parametrize("template", [
    f"On {TUE_DAY}, do a dozen goblet squats.",
    f"On {TUE_DAY}, hold a plank for half a minute.",
    f"{SQUAT_LINE}. Keep the weight at twenty pounds.",
    f"{SQUAT_LINE}, twice through.",
])
def test_other_typed_figures_beside_lines_stay_refused(template):
    assert not scan(template)["ok"]


def test_a_withheld_line_still_counts_as_a_published_line():
    entries = [_entry(f"plan/{TUE}/day", "Tuesday, April 7"),
               _entry(f"plan/{TUE}/line/1/withheld", "text withheld")]
    facts = _facts(entries)
    assert ft.carries_plan_lines(facts)
    result = scan("Do five sets of twelve goblet squats.", facts)
    assert result["reason"] == ft.PLAN_LINE_FIGURE_REASON


# --- (3) the draft slot --------------------------------------------------------

DRAFT_OK = "{draft:exercise=glute bridge|sets=2|reps=15}"
DRAFT_PLANNED = "{draft:exercise=goblet squat|sets=4|reps=10}"


def test_an_accepted_draft_inside_a_sentence_carries_the_mark():
    template = f"After {SQUAT_LINE}, finish with {DRAFT_OK}."
    result = scan(template)
    assert result["ok"], result
    assert result["drafts"] == [{"slot": DRAFT_OK[1:-1],
                                 "text": "2 × 15 glute bridge"}]
    assert ft.interpolate_template(template, FACTS) == (
        "After 3 × 10 goblet squat (25 lb), finish with 2 × 15 glute bridge "
        f"({ft.DRAFT_SUGGESTION_MARK}).")


def test_an_accepted_draft_standing_alone_is_python_s_own_sentence():
    template = f"Your first move is {SQUAT_LINE}. {DRAFT_OK}"
    assert ft.interpolate_template(template, FACTS) == (
        "Your first move is 3 × 10 goblet squat (25 lb). A suggestion, not in "
        "your plan: 2 × 15 glute bridge.")


def test_a_draft_s_words_are_the_policy_s_not_the_model_s(policy):
    ft.register_draft_policy(
        lambda *args: ("1 × 12 bird dog", ""))
    template = f"{SQUAT_LINE}. Add {{draft:exercise=bird dog|sets=3|reps=9}}."
    text = ft.interpolate_template(template, FACTS)
    assert "1 × 12 bird dog" in text and "9" not in text


def test_a_hold_and_a_bare_exercise_are_drafts_too():
    hold = "{draft:exercise=wall sit|sets=3|hold=30}"
    bare = "{draft:exercise=bird dog}"
    template = f"Before {SQUAT_LINE}, warm up with {bare} and {hold}."
    assert ft.interpolate_template(template, FACTS) == (
        "Before 3 × 10 goblet squat (25 lb), warm up with bird dog "
        f"({ft.DRAFT_SUGGESTION_MARK}) and 3 × 30 s wall sit "
        f"({ft.DRAFT_SUGGESTION_MARK}).")


def test_a_draft_naming_a_line_inside_a_sentence_refuses_the_answer():
    result = scan(f"On {TUE_DAY}, push harder with {DRAFT_PLANNED} today.")
    assert not result["ok"]
    assert result["reason"] == (f"{ft.DRAFT_REASON_PREFIX}: names a "
                                "published line")


@pytest.mark.parametrize("template,expected", [
    (f"Your first move is {SQUAT_LINE}. {DRAFT_PLANNED}",
     "Your first move is 3 × 10 goblet squat (25 lb)."),
    (f"Your first move is {SQUAT_LINE}. {DRAFT_PLANNED}. Good luck.",
     "Your first move is 3 × 10 goblet squat (25 lb). Good luck."),
    (f"Your session:\n- {SQUAT_LINE}\n- {DRAFT_PLANNED}\n- {PUSHUP_LINE}",
     "Your session:\n- 3 × 10 goblet squat (25 lb)\n- 3 × 8 push-up"),
])
def test_a_draft_naming_a_line_standing_alone_is_dropped(template, expected):
    result = scan(template)
    assert result["ok"], result
    assert result["dropped_drafts"] == [
        {"slot": DRAFT_PLANNED[1:-1], "reason": "names a published line"}]
    assert ft.interpolate_template(template, FACTS) == expected


def test_an_answer_of_nothing_but_dropped_drafts_is_refused():
    result = scan(DRAFT_PLANNED)
    assert not result["ok"]
    assert result["reason"].startswith(ft.DRAFT_REASON_PREFIX)


@pytest.mark.parametrize("content,reason", [
    ("exercise=glute bridge|sets=two|reps=15", "sets must be a whole number"),
    ("exercise=glute bridge|sets=2|reps=15|load=20", "unreadable field"),
    ("exercise=glute bridge|sets=2|reps=15|weight=20", "unreadable field"),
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
def test_a_malformed_draft_is_refused_inline_and_dropped_alone(content, reason):
    inline = scan(f"After {SQUAT_LINE}, add {{draft:{content}}} too.")
    assert not inline["ok"]
    assert inline["reason"].startswith(f"{ft.DRAFT_REASON_PREFIX}: {reason}")
    alone = scan(f"Start with {SQUAT_LINE}. {{draft:{content}}}")
    assert alone["ok"]
    assert alone["dropped_drafts"][0]["reason"].startswith(reason)


def test_the_policy_bounds_are_the_policy_s():
    result = scan(f"After {SQUAT_LINE}, add "
                  "{draft:exercise=glute bridge|sets=9|reps=15} too.")
    assert result["reason"] == f"{ft.DRAFT_REASON_PREFIX}: sets out of bounds"


def test_without_a_policy_every_draft_is_refused():
    ft.register_draft_policy(None)
    result = scan(f"After {SQUAT_LINE}, add {DRAFT_OK} too.")
    assert result["reason"] == (f"{ft.DRAFT_REASON_PREFIX}: no draft policy "
                                "is registered")


def test_a_failing_policy_refuses_never_passes():
    def broken(*args):
        raise RuntimeError("host defect")
    ft.register_draft_policy(broken)
    assert scan(f"After {SQUAT_LINE}, add {DRAFT_OK} too.")["reason"] == (
        f"{ft.DRAFT_REASON_PREFIX}: draft policy failed")


@pytest.mark.parametrize("returned", [
    (None, ""), ("", ""), ("x{fact}", ""), ("a\nb", ""), ("v" * 400, ""), (5, "")])
def test_a_policy_answer_that_is_not_a_line_refuses(returned):
    ft.register_draft_policy(lambda *args: returned)
    assert not scan(f"After {SQUAT_LINE}, add {DRAFT_OK} too.")["ok"]


def test_a_withheld_line_refuses_every_draft():
    entries = [*PLAN_ENTRIES,
               _entry(f"plan/{TUE}/line/5/withheld", "text withheld")]
    result = scan(f"After {SQUAT_LINE}, add {DRAFT_OK} too.", _facts(entries))
    assert result["reason"] == (f"{ft.DRAFT_REASON_PREFIX}: a withheld plan "
                                "line cannot be compared")


def test_the_policy_sees_every_line_and_a_split_line_whole(policy):
    seen = []

    def spy(exercise, sets, reps, hold, lines):
        seen.append(lines)
        return "bird dog", ""
    ft.register_draft_policy(spy)
    entries = [_entry(f"plan/{TUE}/line/1/part/2", "squat (25 lb)"),
               _entry(f"plan/{TUE}/line/1/part/1", "3 × 10 goblet"),
               _entry(f"plan/{TUE}/line/1/detail", "Slow on the way down."),
               _entry(f"plan/{TUE}/session/2/line/1", "Walk 20 minutes")]
    assert scan("Warm up: {draft:exercise=bird dog}.", _facts(entries))["ok"]
    assert sorted(seen[0]) == ["3 × 10 goblet squat (25 lb)", "Walk 20 minutes"]


def test_a_draft_exercise_field_cannot_carry_a_claim():
    result = scan(f"After {SQUAT_LINE}, add "
                  "{draft:exercise=you ran far last week} too.")
    assert result["reason"] == (f"{ft.DRAFT_REASON_PREFIX}: exercise field "
                                "states a claim")


# --- the ask path, model stubbed ------------------------------------------------

def _run(monkeypatch, vault, tmp_path, entries, responses,
         question=QUESTION):
    it = iter(responses)
    prompts = []

    def fake_loop(prompt, *args, **kwargs):
        prompts.append(prompt)
        return next(it)

    ledger = [_record(entries)]
    monkeypatch.setattr(chat, "_read_ledger", lambda path: ledger)
    monkeypatch.setattr(llm, "tool_loop", fake_loop)
    result = chat._answer_fact_template(
        vault, question, "gather", [], str(tmp_path / "ledger.jsonl"))
    return result, prompts


def test_the_wrong_count_goes_to_repair_then_fallback(vault, tmp_path,
                                                      monkeypatch):
    bad = "Do four sets of ten goblet squats."
    result, prompts = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                           ["ack", bad, bad])
    assert result["mode"] == "fallback"
    assert result["verification"]["reason"] == ft.PLAN_LINE_FIGURE_REASON
    assert "PLAN LINES" in prompts[1]
    repair = prompts[2]
    assert "'four sets of ten'" in repair and "cite its line key" in repair


def test_a_line_answer_with_a_draft_is_narrated(vault, tmp_path, monkeypatch):
    template = f"On {TUE_DAY}, start with {SQUAT_LINE}. {DRAFT_OK}"
    result, _ = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                     ["ack", template])
    assert result["mode"] == "narration", result["verification"]
    assert result["text"] == (
        "On Tuesday, April 7, start with 3 × 10 goblet squat (25 lb). A "
        "suggestion, not in your plan: 2 × 15 glute bridge.")
    assert result["verification"]["drafts"] == ["2 × 15 glute bridge"]
    assert result["verification"]["dropped_drafts"] == []
    assert not steering.leak(result["text"])


def test_a_draft_only_answer_is_substance_not_an_empty_answer(
        vault, tmp_path, monkeypatch):
    template = f"For your knee, try {DRAFT_OK} on easy days."
    result, prompts = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                           ["ack", template],
                           question="What can I do for my sore knee?")
    assert result["mode"] == "narration", result["verification"]
    assert len(prompts) == 2


def test_no_lines_no_draft_keys_in_verification(vault, tmp_path, monkeypatch):
    template = f"Your plan day is {TUE_DAY}."
    result, prompts = _run(monkeypatch, vault, tmp_path, NO_LINE_ENTRIES,
                           ["ack", template])
    assert result["mode"] == "narration"
    assert "drafts" not in result["verification"]
    assert "PLAN LINES" not in prompts[1]


# The narration prompt for a fact set without published lines, measured on the
# engine before line placeholders existed. A change here changes the prompt of
# every answer that is not about plan lines.
NO_LINE_PROMPT_SHA256 = (
    "635b3efa6138ebbc87c4e365163adf568d295fa8f8f2cffc7551e89fc4fbc13b")


def no_line_prompt(vault, tmp_path, monkeypatch) -> str:
    template = f"Your plan day is {TUE_DAY}."
    _, prompts = _run(monkeypatch, vault, tmp_path, NO_LINE_ENTRIES,
                      ["ack", template])
    return prompts[1]


def test_the_prompt_without_lines_is_byte_identical(vault, tmp_path,
                                                    monkeypatch):
    prompt = no_line_prompt(vault, tmp_path, monkeypatch)
    assert hashlib.sha256(prompt.encode()).hexdigest() == NO_LINE_PROMPT_SHA256


# The same turn with the lines published: the base prompt plus one guidance
# block in the per-turn tail. Pinned so any later edit to it is deliberate.
LINE_PROMPT_SHA256 = (
    "989c4b92bc2f0b053d51e5d7e0aa9c69ddd82848f476af5163cf12fa6a5f6347")


def test_the_prompt_with_lines_adds_only_the_guidance(vault, tmp_path,
                                                      monkeypatch):
    base = no_line_prompt(vault, tmp_path, monkeypatch)
    template = f"Your plan day is {TUE_DAY}."
    _, prompts = _run(monkeypatch, vault, tmp_path, PLAN_ENTRIES,
                      ["ack", template])
    prompt = prompts[1]
    guidance = ft.plan_lines_guidance(FACTS)
    head, _, rest = prompt.partition(guidance + "\n\n")
    assert rest and prompt.count("PLAN LINES") == 1
    assert base.startswith(head)
    assert hashlib.sha256(prompt.encode()).hexdigest() == LINE_PROMPT_SHA256
