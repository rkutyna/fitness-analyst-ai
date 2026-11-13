"""One resolution of the block line, a gap marker, and failing closed (downstream #683).

Second round on the dated block line. Three properties, every value and date
invented:

1. The line has ONE resolution (``metrics.block_qualify_hr_max_in_force``,
   reached through ``metrics.block_qualify_hr_max(conn, on=day)``). The
   documented setter no longer rewrites a value that decides no day: with a
   history it appends a dated entry or refuses. ``context.settings()`` states
   the undated value AS the undated value, beside the history.
2. A ``null`` bpm entry is an explicit "no dated line from this day", so a
   history can express a gap between two dated lines: the gap's days read the
   undated value, exactly as days before the first entry do.
3. A stored history that fails validation never costs a derived row (block
   length does not depend on the line), never grades at the undated value,
   and is logged once by key name, never by contents.

    undated ceiling 138
    history:  from 2030-03-01  140
              from 2030-04-10  145
              from 2030-04-17  null   (gap: undated 138)
              from 2030-04-24  140
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import date

import pytest

from health_advisor import analysis, db, derive, vault as vaultmod
from health_advisor import metrics as mx

from tests.test_block_line_in_force import _run_session

UNDATED = 138.0
GAPPED = [
    {"from": "2030-03-01", "bpm": 140},
    {"from": "2030-04-10", "bpm": 145},
    {"from": "2030-04-17", "bpm": None},
    {"from": "2030-04-24", "bpm": 140},
]
RUN = (30, 0.0, 10.0, 150.0)   # 30 jog buckets = 10.0 minutes; hr filled per case


def _one_run(conn, day, hr):
    count, _hr, pace, cadence = RUN
    return _run_session(conn, day, f"{day}T12:00:00Z", [(count, hr, pace, cadence)])


# ---- 2. the gap marker ------------------------------------------------------

@pytest.mark.parametrize("day, expected", [
    ("2030-04-16", 145.0),   # last day of 145
    ("2030-04-17", 138.0),   # first day of the gap: undated
    ("2030-04-23", 138.0),   # last day of the gap: undated
    ("2030-04-24", 140.0),   # the next dated line
])
def test_a_gap_entry_reads_the_undated_value_and_both_sides_their_own(conn, day, expected):
    vaultmod.set_block_qualify_hr_max(conn, UNDATED)
    vaultmod.set_block_qualify_hr_max_history(conn, GAPPED)
    assert mx.block_qualify_hr_max(conn, on=day) == expected


@pytest.mark.parametrize("day, hr, qualifies", [
    ("2030-04-16", 144.0, True),    # 145 in force
    ("2030-04-18", 139.0, False),   # gap: 138, so 139 does not qualify
    ("2030-04-18", 138.0, True),
    ("2030-04-24", 141.0, False),   # 140 in force
])
def test_runs_in_and_around_a_gap_are_graded_by_the_line_for_their_day(
        conn, tools, day, hr, qualifies):
    vaultmod.set_block_qualify_hr_max(conn, UNDATED)
    _one_run(conn, day, hr)
    vaultmod.set_block_qualify_hr_max_history(conn, GAPPED)
    conn.commit()
    out = tools.get_block_structure(day=day)
    assert (out["qualified_block_min"] == 10.0) is qualifies
    assert out["hr_ceiling_for_qualifying"] == mx.block_qualify_hr_max(conn, on=day)


def test_a_gap_entry_round_trips_as_null(conn):
    vaultmod.set_block_qualify_hr_max_history(conn, GAPPED)
    stored = conn.execute("SELECT value FROM vault_meta WHERE key = ?",
                          (vaultmod.BLOCK_QUALIFY_HR_MAX_HISTORY_KEY,)).fetchone()[0]
    assert json.loads(stored)[2] == {"from": "2030-04-17", "bpm": None}
    assert vaultmod.block_qualify_hr_max_history(conn)[2][1] is None


# ---- 1. one resolution: the setter and settings() ---------------------------

def test_the_setter_refuses_to_rewrite_a_value_that_decides_no_day(conn):
    """The adversarial scenario: history up/down, then the documented setter."""
    vaultmod.set_block_qualify_hr_max(conn, 140)
    today = "2030-06-01"
    start, end = _one_run(conn, today, 143.0)
    vaultmod.set_block_qualify_hr_max_history(conn, [
        {"from": "2030-03-01", "bpm": 140}, {"from": "2030-04-10", "bpm": 145},
        {"from": "2030-04-24", "bpm": 140}])
    conn.commit()
    with pytest.raises(ValueError, match="effective_from"):
        vaultmod.set_block_qualify_hr_max(conn, 145)
    # Nothing moved: the undated read and the run's grading still agree with
    # what is stored, and neither claims 145.
    assert vaultmod.block_qualify_hr_max(conn) == 140.0
    assert analysis.block_ceiling_for_session(conn, start, end) == 140.0
    assert analysis.longest_block(conn, start, end)["qualified_min"] is None


def test_changing_the_line_from_a_day_is_a_new_entry_and_grades_forward_only(conn):
    vaultmod.set_block_qualify_hr_max(conn, 140)
    before = _one_run(conn, "2030-05-19", 143.0)
    after = _one_run(conn, "2030-05-20", 143.0)
    vaultmod.set_block_qualify_hr_max_history(conn, [
        {"from": "2030-03-01", "bpm": 140}, {"from": "2030-04-10", "bpm": 145},
        {"from": "2030-04-24", "bpm": 140}])
    vaultmod.set_block_qualify_hr_max(conn, 145, effective_from="2030-05-20")
    assert vaultmod.block_qualify_hr_max_history(conn)[-1] == (
        date(2030, 5, 20), 145.0)
    assert vaultmod.block_qualify_hr_max(conn) == 140.0      # undated untouched
    assert analysis.longest_block(conn, *before)["qualified_min"] is None
    assert analysis.longest_block(conn, *after)["qualified_min"] == 10.0


@pytest.mark.parametrize("when", ["2030-04-24", "2030-04-01"])
def test_a_new_entry_on_or_before_the_last_one_is_refused(conn, when):
    vaultmod.set_block_qualify_hr_max_history(conn, [
        {"from": "2030-03-01", "bpm": 140}, {"from": "2030-04-24", "bpm": 140}])
    with pytest.raises(ValueError, match="after the last dated entry"):
        vaultmod.set_block_qualify_hr_max(conn, 150, effective_from=when)
    assert len(vaultmod.block_qualify_hr_max_history(conn)) == 2


def test_a_first_dated_change_creates_the_history_and_keeps_the_past(conn):
    vaultmod.set_block_qualify_hr_max(conn, 140)
    vaultmod.set_block_qualify_hr_max(conn, 145, effective_from="2030-05-20")
    assert vaultmod.block_qualify_hr_max(conn) == 140.0
    assert mx.block_qualify_hr_max(conn, on="2030-05-19") == 140.0
    assert mx.block_qualify_hr_max(conn, on="2030-05-20") == 145.0
    # Ending the dated line from a day appends a gap entry: undated again.
    vaultmod.set_block_qualify_hr_max(conn, None, effective_from="2030-06-01")
    assert mx.block_qualify_hr_max(conn, on="2030-06-01") == 140.0


def test_without_a_history_the_setter_is_unchanged(conn):
    vaultmod.set_block_qualify_hr_max(conn, 141)
    assert vaultmod.block_qualify_hr_max(conn) == 141.0
    assert vaultmod.block_qualify_hr_max_history(conn) is None
    vaultmod.set_block_qualify_hr_max(conn, None)
    assert vaultmod.block_qualify_hr_max(conn) is None


def test_settings_states_the_undated_value_beside_the_history(vault, conn):
    vaultmod.set_block_qualify_hr_max(conn, UNDATED)
    vaultmod.set_block_qualify_hr_max_history(conn, GAPPED)
    conn.commit()
    settings = vault.settings()
    assert settings["block_qualify_hr_max"] == UNDATED
    assert settings["block_qualify_hr_max_history"] == [
        {"from": e["from"], "bpm": None if e["bpm"] is None else float(e["bpm"])}
        for e in GAPPED]


def test_settings_without_a_history_reports_none(vault, conn):
    conn.commit()
    assert vault.settings()["block_qualify_hr_max_history"] is None


# ---- 3. a malformed stored history -----------------------------------------

MARKER = "do-not-log-this-0xC0FFEE"


def _store_malformed(conn):
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (vaultmod.BLOCK_QUALIFY_HR_MAX_HISTORY_KEY,
         json.dumps([{"from": "2030-03-01", "bpm": 140, "note": MARKER}])))


def _derived_digest(conn, history: str) -> str:
    conn.execute("DELETE FROM vault_meta WHERE key = ?",
                 (vaultmod.BLOCK_QUALIFY_HR_MAX_HISTORY_KEY,))
    conn.execute("DELETE FROM daily_metrics")
    if history == "valid":
        vaultmod.set_block_qualify_hr_max_history(conn, GAPPED)
    elif history == "malformed":
        _store_malformed(conn)
    conn.commit()
    days = ["2030-04-09", "2030-04-12", "2030-04-18"]
    derive.update_for_days(conn, days)
    conn.commit()
    rows = conn.execute("SELECT * FROM daily_metrics ORDER BY 1, 2, 3").fetchall()
    assert rows, "the derive produced nothing to compare"
    return hashlib.sha256(json.dumps([list(r) for r in rows],
                                     default=str).encode()).hexdigest()


def test_derived_rows_do_not_depend_on_the_history_valid_absent_or_malformed(conn):
    _one_run(conn, "2030-04-09", 139.0)
    _one_run(conn, "2030-04-12", 144.0)
    _one_run(conn, "2030-04-18", 150.0)
    conn.commit()
    absent = _derived_digest(conn, "absent")
    assert _derived_digest(conn, "valid") == absent
    assert _derived_digest(conn, "malformed") == absent
    assert conn.execute(
        "SELECT COUNT(*) FROM daily_metrics WHERE metric = ?",
        (derive.BLOCK_METRIC,)).fetchone()[0] == 3


def test_a_malformed_history_never_grades_at_the_undated_value(conn, tools):
    vaultmod.set_block_qualify_hr_max(conn, 145)
    start, end = _one_run(conn, "2030-04-12", 143.0)
    _store_malformed(conn)
    conn.commit()
    # Ungraded, never graded at the undated 145 (which 143 would pass).
    for kwargs in ({}, {"on": "2030-04-12"}):
        block = analysis.longest_block(conn, start, end, **kwargs)
        assert block["qualified_min"] is None
        assert block["qualified_is_longest"] is None
        assert block["line"] == analysis.LINE_INVALID
        assert block["bridged_min"] == 10.0
    scopes = analysis.session_hr_scopes(conn, start, end)
    assert scopes["qualified_block_min"] is None
    assert scopes["block_line"] == analysis.LINE_INVALID
    with pytest.raises(vaultmod.BlockLineHistoryInvalid):
        analysis.block_ceiling_for_session(conn, start, end)
    with pytest.raises(vaultmod.BlockLineHistoryInvalid):
        mx.block_qualify_hr_max(conn, on="2030-04-12")
    # Length is still measurable without the line.
    assert analysis.longest_block_minutes(conn, start, end) == 10.0
    out = tools.get_block_structure(day="2030-04-12")
    assert "error" not in out
    assert out["qualified_block_min"] is None
    assert out["block_line"] == "invalid"
    assert "cannot be graded" in out["note"]


def test_a_malformed_history_still_returns_the_structure_through_the_tool(conn, tools):
    """Finding 2 of the second review: block lengths need no line.

    A 40-minute block (the length a decoupling rule governs, which needs no
    line) and a 10-minute block on two days: through the tool's own entry
    point, each day keeps its lengths, reps and heart rates; the mean-HR
    figures are withheld and every session and day says why, and no ceiling
    is stated at all.
    """
    vaultmod.set_block_qualify_hr_max(conn, 145)
    _run_session(conn, "2030-04-12", "2030-04-12T12:00:00Z",
                 [(120, 141.0, 10.0, 150.0)])          # 120 buckets = 40.0 min
    _one_run(conn, "2030-04-13", 143.0)                # 10.0 min
    _store_malformed(conn)
    conn.commit()
    for day, minutes, hr in (("2030-04-12", 40.0, 141.0), ("2030-04-13", 10.0, 143.0)):
        out = tools.get_block_structure(day=day)
        assert "error" not in out, out
        assert out["longest_block_min"] == minutes
        assert out["qualified_block_min"] is None
        assert out["qualified_is_longest"] is None
        assert out["block_line"] == "invalid"
        assert "cannot be graded" in out["note"]
        assert "hr_ceiling_for_qualifying" not in out
        [session] = out["sessions"]
        assert session["longest_block_min"] == minutes
        assert session["unbridged_min"] == minutes
        assert session["avg_hr_longest_block"] == hr
        assert session["reps"] and session["reps"][0]["minutes"] == minutes
        assert session["qualified_block_min"] is None
        assert session["block_line"] == "invalid"
        assert "cannot be graded" in session["note"]
    # The same vault with the malformed key removed grades both days again.
    conn.execute("DELETE FROM vault_meta WHERE key = ?",
                 (vaultmod.BLOCK_QUALIFY_HR_MAX_HISTORY_KEY,))
    conn.commit()
    out = tools.get_block_structure(day="2030-04-13")
    assert out["qualified_block_min"] == 10.0
    assert out["hr_ceiling_for_qualifying"] == 145.0
    assert "block_line" not in out and "block_line" not in out["sessions"][0]


def test_a_malformed_history_reads_as_invalid_in_settings(vault, conn):
    _store_malformed(conn)
    conn.commit()
    settings = vault.settings()
    assert settings["block_qualify_hr_max_history"] == "invalid"
    assert settings["unit_system"] is None      # the rest of the mapping survives


def test_a_malformed_history_is_logged_once_by_key_never_by_contents(
        conn, caplog, monkeypatch):
    monkeypatch.setattr(vaultmod, "_INVALID_HISTORY_LOGGED", set())
    _store_malformed(conn)
    conn.commit()
    caplog.set_level(logging.ERROR, logger="health_advisor.vault")
    for _ in range(3):
        with pytest.raises(vaultmod.BlockLineHistoryInvalid):
            vaultmod.block_qualify_hr_max_history(conn)
    records = [r for r in caplog.records if r.name == "health_advisor.vault"]
    assert len(records) == 1
    assert vaultmod.BLOCK_QUALIFY_HR_MAX_HISTORY_KEY in records[0].getMessage()
    assert MARKER not in records[0].getMessage()


def test_a_rebuild_carries_a_malformed_history_unchanged(tmp_path):
    source = tmp_path / "source.db"
    vault_path = tmp_path / "vault.db"
    src = db.connect(source)
    db.init_db(src)
    src.commit()
    src.close()
    vaultmod.build_vault(source, vault_path, measure_gzip=False)
    conn = db.connect(vault_path)
    _store_malformed(conn)
    stored = conn.execute("SELECT value FROM vault_meta WHERE key = ?",
                          (vaultmod.BLOCK_QUALIFY_HR_MAX_HISTORY_KEY,)).fetchone()[0]
    conn.commit()
    conn.close()

    vaultmod.build_vault(source, vault_path, replace=True, measure_gzip=False)

    conn = db.connect(vault_path, read_only=True)
    try:
        assert conn.execute(
            "SELECT value FROM vault_meta WHERE key = ?",
            (vaultmod.BLOCK_QUALIFY_HR_MAX_HISTORY_KEY,)).fetchone()[0] == stored
        with pytest.raises(vaultmod.BlockLineHistoryInvalid):
            vaultmod.block_qualify_hr_max_history(conn)
    finally:
        conn.close()


def test_derive_never_reads_the_block_line(conn, monkeypatch):
    """Not 'reads it and survives': derive's rows need no line, so it reads none."""
    _one_run(conn, "2030-04-12", 144.0)
    conn.commit()

    def refuse(*_args, **_kwargs):
        raise RuntimeError("derive read the block line")

    monkeypatch.setattr(vaultmod, "block_qualify_hr_max_history", refuse)
    monkeypatch.setattr(vaultmod, "block_qualify_hr_max", refuse)
    derive.update_for_days(conn, ["2030-04-12"])
    assert conn.execute("SELECT sum FROM daily_metrics WHERE metric = ? "
                        "AND date = '2030-04-12'",
                        (derive.BLOCK_METRIC,)).fetchone()[0] == 10.0


def test_a_malformed_history_marks_the_presentation_line_cannot_be_graded(conn):
    """observations.week_lines: a null qualified figure says why it is null."""
    from health_advisor import observations

    _one_run(conn, "2030-04-09", 139.0)      # a Tuesday; the week starts 04-08
    conn.commit()
    [graded] = observations.week_lines(conn, "2030-04-08")
    assert "block_line" not in graded
    _store_malformed(conn)
    conn.commit()
    [line] = observations.week_lines(conn, "2030-04-08")
    assert line["longest_block_min"] == 10.0
    assert line["qualified_block_min"] is None
    assert line["block_line"] == analysis.LINE_INVALID


def test_a_malformed_history_refuses_the_block_cross_check_rather_than_read_zero(
        vault_path, conn):
    """An analyst's 'nothing qualified' (0.0) must not cross-check against an
    oracle that cannot grade: the null would otherwise default to 0.0."""
    from health_advisor import analyst_crosscheck as check
    from tests.test_analyst_crosscheck import _envelope

    _one_run(conn, "2030-04-12", 160.0)      # over every line: 0.0 qualified
    conn.commit()
    envelope = _envelope("block_structure",
                         ["date_yyyymmdd", "longest_block_min", "qualified_block_min"],
                         ["count", "min", "min"], [[20300412, 10.0, 0.0]])
    assert check.cross_check(vault_path, envelope).verification == "cross_checked"
    _store_malformed(conn)
    conn.commit()
    result = check.cross_check(vault_path, envelope)
    assert result.verification == "refused_disagreement"
    assert "cannot be graded" in result.reason
