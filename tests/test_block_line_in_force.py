"""The block-qualification line is read as of the graded day (downstream #683).

The rule: a grading threshold changed by decision applies forward only, so a
run is qualified by the block line in force on its own local date. The engine
holds the mechanism (``vault.block_qualify_hr_max_history``, a dated step
function); a consumer supplies the values. Every value and date here is
invented. The history mirrors the shape the issue reports in invented form:
the line rises for a stretch, then comes back down.

    undated ceiling 140 (today's single value, equal to the latest entry)
    history:  from 2030-03-01  140
              from 2030-04-10  145   (raised)
              from 2030-04-24  140   (back down)

Hand oracle (a block's mean HR against the line; 20-second buckets, so 30
buckets is 10.0 minutes):

| local date | mean HR | (a) one value, 140 | (b) as of the day |
|------------|---------|--------------------|-------------------|
| 2030-02-28 | 141     | no                 | no  (before the first entry: undated 140) |
| 2030-03-01 | 140     | yes                | yes (140, at the line) |
| 2030-04-09 | 142     | no                 | no  (last day of 140; starts 04-10 UTC) |
| 2030-04-10 | 143     | no                 | yes (first day of 145) |
| 2030-04-23 | 145.0   | no                 | yes (last day of 145, at the line) |
| 2030-04-24 | 144     | no                 | no  (first day back at 140) |
| 2030-05-15 | 140     | yes                | yes |

Only the 04-10 and 04-23 rows change between (a) and (b).
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone

import pytest

from health_advisor import analysis, db, observations, vault as vaultmod
from health_advisor import metrics as mx

BUCKET_MIN = mx.IMPACT_BUCKET_SECONDS / 60.0

UNDATED = 140.0
HISTORY = [
    {"from": "2030-03-01", "bpm": 140},
    {"from": "2030-04-10", "bpm": 145},
    {"from": "2030-04-24", "bpm": 140},
]
HISTORY_PAIRS = ((date(2030, 3, 1), 140.0), (date(2030, 4, 10), 145.0),
                 (date(2030, 4, 24), 140.0))

# (local_date, start_utc, specs (count, hr, pace, cadence), (a), (b))
# Minutes are the qualified block: None where the block does not qualify.
WALK = (3, 110.0, 17.0, 105.0)       # not jog, not a bridge: splits blocks
BRIDGE = (2, 135.0, 12.0, 120.0)     # not jog, but a bridge: joins blocks
ORACLE = [
    ("2030-02-28", "2030-02-28T12:00:00Z", [(30, 141.0, 10.0, 150.0)], None, None),
    ("2030-03-01", "2030-03-01T12:00:00Z", [(30, 140.0, 10.0, 150.0)], 10.0, 10.0),
    # An evening run west of UTC: its start is 04-10 in UTC, its local date is
    # 04-09, the last day of 140.
    ("2030-04-09", "2030-04-10T02:00:00Z", [(45, 142.0, 10.0, 150.0)], None, None),
    ("2030-04-10", "2030-04-10T12:00:00Z", [(60, 143.0, 10.0, 150.0)], None, 20.0),
    # (20*145 + 2*135 + 20*146) / 42 = 6090 / 42 = 145.0, bridged to 14.0 min.
    ("2030-04-23", "2030-04-23T12:00:00Z",
     [(20, 145.0, 10.0, 150.0), BRIDGE, (20, 146.0, 10.0, 150.0)], None, 14.0),
    ("2030-04-24", "2030-04-24T12:00:00Z", [(30, 144.0, 10.0, 150.0)], None, None),
    ("2030-05-15", "2030-05-15T12:00:00Z", [(30, 140.0, 10.0, 150.0)], 10.0, 10.0),
]


def _iso(base: str, i: int) -> str:
    t = datetime.fromisoformat(base.replace("Z", "+00:00"))
    return (t + timedelta(seconds=mx.IMPACT_BUCKET_SECONDS * i)
            ).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_session(conn, local_date: str, base: str, specs) -> tuple[str, str]:
    """Per-bucket distance, steps and HR for one run, then its workout row."""
    i = 0
    for count, hr, pace, cadence in specs:
        for _ in range(count):
            s = _iso(base, i)
            for metric, value, unit in (
                    ("distance_walking_running", BUCKET_MIN / pace, "mi"),
                    ("step_count", cadence * BUCKET_MIN, "count"),
                    ("heart_rate", hr, "count/min")):
                conn.execute(
                    "INSERT INTO records (metric, start_utc, end_utc, local_date, "
                    "value, unit, source, dedupe_key) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'test', ?)",
                    (metric, s, s, local_date, value, unit, f"{metric}|{s}|{value}"))
            i += 1
    end = _iso(base, i)
    conn.execute(
        "INSERT INTO workouts (workout_type, start_utc, end_utc, local_date, "
        "duration_min, avg_heart_rate, source, dedupe_key) "
        "VALUES ('running', ?, ?, ?, ?, NULL, 'test', ?)",
        (base, end, local_date, i * BUCKET_MIN, f"w|{base}|running"))
    return base, end


@pytest.fixture
def oracle_vault(conn):
    vaultmod.set_block_qualify_hr_max(conn, UNDATED)
    windows = {}
    for local, base, specs, _a, _b in ORACLE:
        windows[local] = _run_session(conn, local, base, specs)
    conn.commit()
    return windows


# ---- the pure resolver ------------------------------------------------------

@pytest.mark.parametrize("day, expected", [
    ("2030-02-28", 138.0),   # before the first entry: the undated value
    ("2030-03-01", 140.0),   # first day of the first entry
    ("2030-04-09", 140.0),   # last day of 140
    ("2030-04-10", 145.0),   # first day of 145
    ("2030-04-23", 145.0),   # last day of 145
    ("2030-04-24", 140.0),   # first day back at 140
    ("2031-01-01", 140.0),   # the last entry is open-ended
])
def test_resolver_reads_the_entry_in_force_on_the_day(day, expected):
    # Undated 138 differs from every entry, so "before the first entry" cannot
    # pass by reading the first entry, the latest one, or no ceiling at all.
    assert mx.block_qualify_hr_max_in_force(HISTORY_PAIRS, 138.0, day) == expected
    assert mx.block_qualify_hr_max_in_force(
        HISTORY_PAIRS, 138.0, date.fromisoformat(day)) == expected


def test_resolver_without_a_history_or_a_date_is_the_undated_value():
    assert mx.block_qualify_hr_max_in_force(None, 138.0, "2030-04-10") == 138.0
    assert mx.block_qualify_hr_max_in_force((), 138.0, "2030-04-10") == 138.0
    assert mx.block_qualify_hr_max_in_force(HISTORY_PAIRS, 138.0, None) == 138.0


# ---- the vault setting ------------------------------------------------------

def test_history_round_trips_and_clears(conn):
    assert vaultmod.block_qualify_hr_max_history(conn) is None
    vaultmod.set_block_qualify_hr_max_history(conn, HISTORY)
    conn.commit()
    assert vaultmod.block_qualify_hr_max_history(conn) == HISTORY_PAIRS
    # Pairs are accepted too, and store the same thing.
    vaultmod.set_block_qualify_hr_max_history(
        conn, [(d.isoformat(), v) for d, v in HISTORY_PAIRS])
    assert vaultmod.block_qualify_hr_max_history(conn) == HISTORY_PAIRS
    vaultmod.set_block_qualify_hr_max_history(conn, None)
    assert vaultmod.block_qualify_hr_max_history(conn) is None


def test_setting_a_history_leaves_the_undated_ceiling_alone(conn):
    vaultmod.set_block_qualify_hr_max(conn, 138)
    vaultmod.set_block_qualify_hr_max_history(conn, HISTORY)
    assert vaultmod.block_qualify_hr_max(conn) == 138.0
    assert mx.block_qualify_hr_max(conn) == 138.0
    assert mx.block_qualify_hr_max(conn, on="2030-02-28") == 138.0
    assert mx.block_qualify_hr_max(conn, on="2030-04-10") == 145.0


@pytest.mark.parametrize("bad", [
    [],                                                        # empty: clear with None
    [{"from": "2030-04-10", "bpm": 145}, {"from": "2030-04-10", "bpm": 140}],
    [{"from": "2030-04-10", "bpm": 145}, {"from": "2030-03-01", "bpm": 140}],
    [{"from": "2030-4-10", "bpm": 145}],                       # not ISO
    [{"from": "2030-04-10T00:00:00", "bpm": 145}],             # not a date
    [{"from": "2030-04-10", "bpm": math.inf}],
    [{"from": "2030-04-10", "bpm": 0}],
    [{"from": "2030-04-10", "bpm": True}],
    [{"from": "2030-04-10", "bpm": "high"}],
    [{"from": "2030-04-10", "bpm": 145, "to": "2030-05-01"}],  # no 'to': steps
    [{"from": "2030-04-10"}],
    {"from": "2030-04-10", "bpm": 145},
    "2030-04-10",
])
def test_a_malformed_history_is_refused(conn, bad):
    with pytest.raises(ValueError):
        vaultmod.set_block_qualify_hr_max_history(conn, bad)
    assert vaultmod.block_qualify_hr_max_history(conn) is None


def test_a_corrupt_stored_history_raises_rather_than_grading_undated(conn):
    conn.execute("INSERT INTO vault_meta (key, value) VALUES (?, ?)",
                 (vaultmod.BLOCK_QUALIFY_HR_MAX_HISTORY_KEY,
                  json.dumps([{"from": "2030-04-10", "bpm": 145},
                              {"from": "2030-03-01", "bpm": 140}])))
    with pytest.raises(ValueError):
        mx.block_qualify_hr_max(conn, on="2030-04-10")


# ---- the oracle, through the engine's readers -------------------------------

def _qualified(tools, day):
    return tools.get_block_structure(day=day)["qualified_block_min"]


def test_without_a_history_every_run_is_graded_at_the_one_value(oracle_vault, tools):
    """Column (a): no history declared, so this is the behaviour before #683."""
    for local, _base, _specs, single, _asof in ORACLE:
        out = tools.get_block_structure(day=local)
        assert out["qualified_block_min"] == single, local
        assert out["hr_ceiling_for_qualifying"] == UNDATED, local


def test_with_the_history_each_run_is_graded_at_the_line_in_force(
        oracle_vault, tools, conn):
    """Column (b): the same runs, the history declared."""
    vaultmod.set_block_qualify_hr_max_history(conn, HISTORY)
    conn.commit()
    lines = {"2030-02-28": 140.0, "2030-03-01": 140.0, "2030-04-09": 140.0,
             "2030-04-10": 145.0, "2030-04-23": 145.0, "2030-04-24": 140.0,
             "2030-05-15": 140.0}
    for local, _base, _specs, _single, asof in ORACLE:
        out = tools.get_block_structure(day=local)
        assert out["qualified_block_min"] == asof, local
        assert out["hr_ceiling_for_qualifying"] == lines[local], local


def test_only_the_runs_inside_the_raised_stretch_change(oracle_vault, tools, conn):
    before = {local: _qualified(tools, local) for local, *_ in ORACLE}
    vaultmod.set_block_qualify_hr_max_history(conn, HISTORY)
    conn.commit()
    after = {local: _qualified(tools, local) for local, *_ in ORACLE}
    changed = {d for d in before if before[d] != after[d]}
    assert changed == {"2030-04-10", "2030-04-23"}


def test_longest_block_resolves_the_local_date_from_the_workout(oracle_vault, conn):
    """No ``on``: the session's own local date decides, not its UTC start date."""
    vaultmod.set_block_qualify_hr_max_history(conn, HISTORY)
    conn.commit()
    for local, _base, _specs, _single, asof in ORACLE:
        start, end = oracle_vault[local]
        assert analysis.longest_block(conn, start, end)["qualified_min"] == asof, local
    start, end = oracle_vault["2030-04-09"]
    assert start.startswith("2030-04-10")
    assert analysis.session_local_date(conn, start, end) == "2030-04-09"


def test_observation_lines_and_hr_scopes_read_the_dated_line(oracle_vault, conn):
    vaultmod.set_block_qualify_hr_max_history(conn, HISTORY)
    conn.commit()
    import sqlite3
    conn.row_factory = sqlite3.Row
    lines = {line["date"]: line["qualified_block_min"]
             for line in observations.week_lines(conn, "2030-04-08")}
    assert lines == {"2030-04-09": None, "2030-04-10": 20.0}
    start, end = oracle_vault["2030-04-23"]
    assert analysis.session_hr_scopes(conn, start, end)["qualified_block_min"] == 14.0


def test_a_day_before_the_first_entry_is_graded_at_the_undated_line_not_none(conn, tools):
    """The trap: a dated read one day early finds no entry. That must fall back
    to the undated ceiling, never to "no ceiling" (which would qualify every
    block) and never to the first entry's value."""
    vaultmod.set_block_qualify_hr_max(conn, UNDATED)
    vaultmod.set_block_qualify_hr_max_history(
        conn, [{"from": "2030-04-10", "bpm": 145}])
    _run_session(conn, "2030-04-09", "2030-04-09T12:00:00Z", [(30, 143.0, 10.0, 150.0)])
    _run_session(conn, "2030-04-10", "2030-04-10T12:00:00Z", [(30, 143.0, 10.0, 150.0)])
    _run_session(conn, "2030-04-08", "2030-04-08T12:00:00Z", [(30, 170.0, 10.0, 150.0)])
    conn.commit()
    assert _qualified(tools, "2030-04-09") is None           # 143 > undated 140
    assert _qualified(tools, "2030-04-10") == 10.0            # 143 <= 145
    assert _qualified(tools, "2030-04-08") is None            # no ceiling would pass it
    assert tools.get_block_structure(day="2030-04-09")["hr_ceiling_for_qualifying"] == 140.0


def test_a_window_with_no_workout_row_uses_the_declared_zone(conn):
    vaultmod.set_block_qualify_hr_max_history(conn, HISTORY)
    # 02:00 UTC on 04-10 is the evening of 04-09 five hours west of UTC.
    assert analysis.session_local_date(
        conn, "2030-04-10T02:00:00Z", "2030-04-10T03:00:00Z") == "2030-04-10"
    vaultmod.set_local_timezone(conn, "America/Chicago")
    assert analysis.session_local_date(
        conn, "2030-04-10T02:00:00Z", "2030-04-10T03:00:00Z") == "2030-04-09"


def test_a_rebuild_carries_the_history_forward(tmp_path):
    source = tmp_path / "source.db"
    vault_path = tmp_path / "vault.db"
    src = db.connect(source)
    db.init_db(src)
    src.commit()
    src.close()
    vaultmod.build_vault(source, vault_path, measure_gzip=False)
    conn = db.connect(vault_path)
    vaultmod.set_block_qualify_hr_max_history(conn, HISTORY)
    conn.commit()
    conn.close()

    vaultmod.build_vault(source, vault_path, replace=True, measure_gzip=False)

    conn = db.connect(vault_path, read_only=True)
    try:
        assert vaultmod.block_qualify_hr_max_history(conn) == HISTORY_PAIRS
    finally:
        conn.close()
