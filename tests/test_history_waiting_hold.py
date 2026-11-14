"""The first-history compaction hold continues while a client reports history
types still waiting, up to a ceiling.

The hold (`vault.INITIAL_HISTORY_HOLD_DAYS`) stops compaction for 14 days from
a fresh vault's first batch, or until the client says its history load is
complete. A client that still owes a history type after day 14 (a type it backs
off from and retries about once a day) used to see compaction run anyway: the
watermark then froze those days, and every non-allowlisted point it sent for
them later was refused one by one under a 409 the client treats as success.

These tests drive the real `/v1/ingest` and `vault.run_compaction` on invented
vaults. A client that sends no signal gets exactly the previous behaviour.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from health_advisor import db, receiver
from health_advisor import vault as V

SECRET = "hk-secret"
H = {"x-health-secret": SECRET}
DEVICE = {"id": "dev-1", "name": "Phone", "model": "test"}
REVISION = {"source_name": "Watch", "bundle_id": "com.example.health"}
HEART = "HKQuantityTypeIdentifierHeartRate"
HRV = "HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
RESTING = "HKQuantityTypeIdentifierRestingHeartRate"
SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"
WORKOUT = "HKWorkoutTypeIdentifier"
ROUTE = "HKWorkoutRouteTypeIdentifier"
TODAY = datetime.now(timezone.utc).date()


def _day(back: int) -> str:
    return (TODAY - timedelta(days=back)).isoformat()


def _sample(uuid, tid, day, value, unit, hh="08"):
    return {"kind": "quantity", "hk_uuid": uuid, "type_identifier": tid,
            "start": f"{day}T{hh}:00:00-04:00", "end": f"{day}T{hh}:00:30-04:00",
            "value": value, "unit": unit, "source_revision": REVISION}


def _payload(samples=(), batch="b1", **extra):
    body = {"protocol_version": 1, "device": DEVICE, "app_version": "1.0",
            "batch_id": batch, "batch_sequence": 1,
            "sent_at": f"{TODAY.isoformat()}T13:00:00Z",
            "anchors": [], "samples": list(samples), "deletions": [],
            "workouts": []}
    body.update(extra)
    return body


def _meta(conn, key):
    row = conn.execute("SELECT value FROM vault_meta WHERE key = ?",
                       (key,)).fetchone()
    return row[0] if row else None


def _set_meta(path, key, value):
    conn = db.connect(path)
    if value is None:
        conn.execute("DELETE FROM vault_meta WHERE key = ?", (key,))
    else:
        conn.execute("INSERT INTO vault_meta (key, value) VALUES (?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                     (key, value))
    conn.commit()
    conn.close()


def _age_hold(path, days):
    """Move the hold's start back ``days`` days, as if the vault were older."""
    started = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    _set_meta(path, "initial_history_started_at", started)


@pytest.fixture
def client(vault, monkeypatch):
    monkeypatch.setattr(receiver, "SHARED_SECRET", SECRET)
    return TestClient(receiver.create_app(vault))


_ABSENT = object()


def _fresh(client, vault_path, *, history_waiting=_ABSENT, declare=True):
    """A fresh declared vault whose first batch starts the hold, carrying one
    HRV sample 60 days back (behind the 30-day raw window, so compaction
    would delete it) and one for today (the last sync)."""
    if declare:
        conn = db.connect(vault_path)
        db.init_db(conn)
        V.declare_vault(conn)
        conn.commit()
        conn.close()
    extra = ({} if history_waiting is _ABSENT
             else {"history_waiting": history_waiting})
    r = client.post("/v1/ingest", headers=H, json=_payload([
        _sample("hrv-old", HRV, _day(60), 45.0, "ms"),
        _sample("hrv-now", HRV, _day(0), 50.0, "ms"),
    ], **extra))
    assert r.status_code == 200, r.text
    return r


def _hrv_rows(vault_path):
    conn = db.connect(vault_path, read_only=True)
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM records WHERE metric = 'heart_rate_variability'"
        ).fetchone()[0]
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# An installed app that sends no signal: exactly the previous behaviour
# --------------------------------------------------------------------------- #
def test_no_signal_response_has_no_hold_key_and_the_hold_lapses_at_day_14(
        client, vault_path):
    r = _fresh(client, vault_path)
    assert "history_hold" not in r.json()
    conn = db.connect(vault_path, read_only=True)
    assert _meta(conn, "history_waiting_reported_at") is None
    conn.close()
    _age_hold(vault_path, 13)
    assert V.run_compaction(vault_path)["status"] == "skipped"
    _age_hold(vault_path, 14)
    report = V.run_compaction(vault_path)
    assert report["status"] == "compacted_clean"
    assert "history_hold" not in report
    assert report["deleted_total"] == 1 and _hrv_rows(vault_path) == 1


def test_hold_state_without_a_report_matches_the_14_day_rule_at_every_age(
        conn):
    V.declare_vault(conn)
    for days in range(0, 40):
        conn.execute("DELETE FROM vault_meta "
                     "WHERE key = 'initial_history_started_at'")
        started = datetime.now(timezone.utc) - timedelta(days=days, minutes=1)
        conn.execute("INSERT INTO vault_meta (key, value) VALUES "
                     "('initial_history_started_at', ?)", (started.isoformat(),))
        assert V.initial_history_pending(conn, datetime.now(timezone.utc)) == (
            days < V.INITIAL_HISTORY_HOLD_DAYS), days


# --------------------------------------------------------------------------- #
# The signal extends the hold, up to the ceiling
# --------------------------------------------------------------------------- #
def test_waiting_signal_keeps_the_hold_past_day_14_and_the_old_point_lands(
        client, vault_path):
    """The finding: an HRV point 60 days back, still owed at day 20, is stored
    instead of refused. Mutation: drop the `extended` branch in
    `initial_history_hold` (return "lapsed") -> compaction runs at day 20 and
    the late point is refused with a 409."""
    r = _fresh(client, vault_path, history_waiting=[HRV])
    hold = r.json()["history_hold"]
    assert hold["state"] == "held" and hold["recorded"] is True
    assert hold["waiting_types"] == 1 and hold["ignored_types"] == 0
    _age_hold(vault_path, 20)
    report = V.run_compaction(vault_path)
    assert report["status"] == "skipped"
    assert report["reason"] == "initial_history_pending"
    assert report["history_hold"] == "extended"
    assert _hrv_rows(vault_path) == 2
    late = client.post("/v1/ingest", headers=H, json=_payload(
        [_sample("hrv-late", HRV, _day(59), 44.0, "ms")], batch="b2",
        history_waiting=[]))
    assert late.status_code == 200, late.text
    assert _hrv_rows(vault_path) == 3


def test_until_inside_day_14_is_day_14_whether_or_not_types_wait(
        client, vault_path):
    """A report on day 0 goes stale before day 14, so it does not move the
    end: only reports that keep arriving do (see the freshness tests)."""
    r = _fresh(client, vault_path, history_waiting=[HRV])
    conn = db.connect(vault_path, read_only=True)
    started = datetime.fromisoformat(_meta(conn, "initial_history_started_at"))
    conn.close()
    for hold in (r.json()["history_hold"],
                 client.post("/v1/ingest", headers=H, json=_payload(
                     batch="b2", history_waiting=[])).json()["history_hold"]):
        assert hold["state"] == "held"
        until = datetime.fromisoformat(hold["until"])
        assert abs(until - started - timedelta(
            days=V.INITIAL_HISTORY_HOLD_DAYS)) < timedelta(seconds=1)


def test_ceiling_passed_compacts_by_the_old_rule_and_logs_once(
        client, vault_path):
    """Mutation: make `ceiling_passed` return "extended" -> compaction is
    skipped at day 31 and this test is red."""
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, V.INITIAL_HISTORY_HOLD_CEILING_DAYS + 1)
    report = V.run_compaction(vault_path)
    assert report["history_hold"] == "ceiling_passed"
    assert report["status"] == "compacted_clean" and report["deleted_total"] == 1
    conn = db.connect(vault_path, read_only=True)
    logs = conn.execute("SELECT source, kind, rows_seen, rows_added, detail "
                        "FROM ingest_log WHERE kind = 'history_hold'").fetchall()
    assert _meta(conn, "history_waiting_reported_at") is None
    conn.close()
    assert len(logs) == 1
    source, kind, seen, added, detail = logs[0]
    assert (source, kind, seen, added) == ("vault", "history_hold", 0, 0)
    # The hold's start and the ceiling, nothing else: no type, value or day.
    assert detail.startswith("ceiling_passed started_at=")
    assert detail.endswith(f"ceiling_days={V.INITIAL_HISTORY_HOLD_CEILING_DAYS}")
    assert "HRV" not in detail and "heart" not in detail
    again = V.run_compaction(vault_path)
    assert "history_hold" not in again
    conn = db.connect(vault_path, read_only=True)
    assert conn.execute("SELECT COUNT(*) FROM ingest_log "
                        "WHERE kind = 'history_hold'").fetchone()[0] == 1
    conn.close()


def test_a_signal_after_the_ceiling_cannot_restart_the_hold(client, vault_path):
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, V.INITIAL_HISTORY_HOLD_CEILING_DAYS + 1)
    r = client.post("/v1/ingest", headers=H,
                    json=_payload(batch="b2", history_waiting=[HRV]))
    hold = r.json()["history_hold"]
    assert hold["state"] == "ceiling_passed" and hold["recorded"] is False
    assert hold["until"] is None
    assert V.run_compaction(vault_path)["status"] == "compacted_clean"


def test_a_signal_cannot_revive_a_lapsed_hold(client, vault_path):
    """Day 15 with nothing reported: the hold has lapsed and a report now
    changes nothing. Mutation: let `record_history_waiting` write on a lapsed
    hold -> the key appears and compaction is skipped."""
    _fresh(client, vault_path)
    _age_hold(vault_path, 15)
    r = client.post("/v1/ingest", headers=H,
                    json=_payload(batch="b2", history_waiting=[HRV]))
    hold = r.json()["history_hold"]
    assert hold == {"state": "lapsed", "recorded": False, "report": "waiting",
                    "waiting_types": 1, "ignored_types": 0, "until": None}
    conn = db.connect(vault_path, read_only=True)
    assert _meta(conn, "history_waiting_reported_at") is None
    conn.close()
    assert V.run_compaction(vault_path)["status"] == "compacted_clean"


def test_a_signal_cannot_start_a_hold_on_a_vault_that_never_had_one(
        client, vault_path):
    conn = db.connect(vault_path)
    db.init_db(conn)
    V.declare_vault(conn)
    conn.execute("INSERT INTO records (metric, value, unit, start_utc, end_utc, "
                 "start_local, local_date, source, origin, dedupe_key) VALUES "
                 "('basal_energy', 1, 'kcal', ?, ?, ?, ?, 's', 'receiver', 'k')",
                 (f"{_day(1)}T08:00:00+00:00",) * 2 + (f"{_day(1)} 08:00:00",
                                                         _day(1)))
    conn.commit()
    conn.close()
    r = client.post("/v1/ingest", headers=H, json=_payload(
        [_sample("hrv-1", HRV, _day(0), 50.0, "ms")], history_waiting=[HRV]))
    assert r.json()["history_hold"]["state"] == "none"
    assert r.json()["history_hold"]["recorded"] is False
    conn = db.connect(vault_path, read_only=True)
    assert _meta(conn, "history_waiting_reported_at") is None
    assert _meta(conn, "initial_history_started_at") is None
    conn.close()


def test_an_empty_list_withdraws_the_extension(client, vault_path):
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, 20)
    r = client.post("/v1/ingest", headers=H,
                    json=_payload(batch="b2", history_waiting=[]))
    assert r.json()["history_hold"]["state"] == "lapsed"
    assert V.run_compaction(vault_path)["status"] == "compacted_clean"


def test_complete_releases_an_extended_hold(client, vault_path):
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, 20)
    conn = db.connect(vault_path)
    V.set_initial_history_complete(conn, datetime.now(timezone.utc).isoformat())
    conn.commit()
    conn.close()
    assert V.run_compaction(vault_path)["status"] == "compacted_clean"


def test_the_hold_survives_a_receiver_restart(vault, vault_path, monkeypatch):
    monkeypatch.setattr(receiver, "SHARED_SECRET", SECRET)
    _fresh(TestClient(receiver.create_app(vault)), vault_path,
           history_waiting=[RESTING])
    _age_hold(vault_path, 20)
    restarted = TestClient(receiver.create_app(vault))
    assert restarted.get("/health").status_code == 200
    assert V.run_compaction(vault_path)["history_hold"] == "extended"


# --------------------------------------------------------------------------- #
# Which types count, and hostile or malformed signals
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("types", [
    [HEART], [WORKOUT], [ROUTE], [HEART, WORKOUT, ROUTE],
    ["HKQuantityTypeIdentifierStepCount"],
])
def test_types_compaction_never_freezes_do_not_extend_the_hold(
        client, vault_path, types):
    """Heart rate, steps, workouts and routes are never frozen, so waiting on
    them needs no hold. Mutation: count every known type -> recorded."""
    r = _fresh(client, vault_path, history_waiting=types)
    hold = r.json()["history_hold"]
    assert hold["waiting_types"] == 0 and hold["ignored_types"] == 0
    assert hold["report"] == "nothing_freezable"
    _age_hold(vault_path, 15)
    assert V.run_compaction(vault_path)["status"] == "compacted_clean"


def test_sleep_counts_because_its_stage_series_are_frozen(client, vault_path):
    r = _fresh(client, vault_path, history_waiting=[SLEEP])
    assert r.json()["history_hold"]["waiting_types"] == 1


def test_unknown_names_are_ignored_and_cannot_extend_the_hold(
        client, vault_path):
    r = _fresh(client, vault_path,
               history_waiting=["HKQuantityTypeIdentifierMadeUp", "x", "x"])
    hold = r.json()["history_hold"]
    assert hold["waiting_types"] == 0 and hold["ignored_types"] == 2
    _age_hold(vault_path, 15)
    assert V.run_compaction(vault_path)["status"] == "compacted_clean"


@pytest.mark.parametrize("wire", [
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",   # not a list
    {"types": [HRV]},
    [HRV, 7],
    [HRV, None],
    [HRV, ""],
    [HRV, "H" * 129],
    [HRV] * 65,                                            # over the bound
    [f"{HRV}{i}" for i in range(5000)],                    # thousands
    None,
])
def test_a_malformed_signal_is_ignored_whole_and_the_batch_still_lands(
        client, vault_path, wire):
    """Mutation: accept a list over HISTORY_WAITING_MAX_TYPES -> the
    65-entry case records the hold and is red."""
    r = _fresh(client, vault_path, history_waiting=wire)
    body = r.json()
    assert body["records_added"] == 2
    assert body["history_hold"]["recorded"] is False
    assert body["history_hold"]["report"] == "malformed"
    conn = db.connect(vault_path, read_only=True)
    assert _meta(conn, "history_waiting_reported_at") is None
    conn.close()


def test_a_future_sent_at_does_not_move_the_recorded_time(client, vault_path):
    """The hold's clock is the server's; the client supplies no date."""
    conn = db.connect(vault_path)
    db.init_db(conn)
    V.declare_vault(conn)
    conn.commit()
    conn.close()
    before = datetime.now(timezone.utc).replace(microsecond=0)
    r = client.post("/v1/ingest", headers=H, json=_payload(
        [_sample("hrv-1", HRV, _day(0), 50.0, "ms")],
        history_waiting=[HRV], sent_at="2099-01-01T00:00:00Z"))
    assert r.status_code == 200, r.text
    conn = db.connect(vault_path, read_only=True)
    recorded = datetime.fromisoformat(_meta(conn, "history_waiting_reported_at"))
    conn.close()
    assert before <= recorded <= datetime.now(timezone.utc)


def test_a_request_without_a_valid_secret_records_nothing(client, vault_path):
    _fresh(client, vault_path)
    r = client.post("/v1/ingest", headers={"x-health-secret": "wrong"},
                    json=_payload(batch="b2", history_waiting=[HRV]))
    assert r.status_code == 401
    conn = db.connect(vault_path, read_only=True)
    assert _meta(conn, "history_waiting_reported_at") is None
    conn.close()


def test_a_replayed_batch_records_nothing_new(client, vault_path):
    _fresh(client, vault_path)
    body = _payload(batch="b1", history_waiting=[HRV])
    r = client.post("/v1/ingest", headers=H, json=body)
    assert r.json()["reason"] == "already_applied"
    assert "history_hold" not in r.json()
    conn = db.connect(vault_path, read_only=True)
    assert _meta(conn, "history_waiting_reported_at") is None
    conn.close()


def test_the_signal_rides_a_history_backfill_batch(client, vault_path):
    _fresh(client, vault_path)
    r = client.post("/v1/ingest", headers=H, json=_payload(
        batch="b2", history_backfill=True, daily_totals=[],
        history_waiting=[HRV]))
    assert r.status_code == 200, r.text
    assert r.json()["history_hold"]["recorded"] is True


def test_the_hold_answer_rides_a_compaction_409(client, vault_path):
    """A batch that is part-refused for compaction still carries the hold
    answer, so a client reads it on every batch it sends."""
    _fresh(client, vault_path)
    _age_hold(vault_path, 15)
    assert V.run_compaction(vault_path)["status"] == "compacted_clean"
    r = client.post("/v1/ingest", headers=H, json=_payload(
        [_sample("hrv-late", HRV, _day(59), 44.0, "ms")], batch="b2",
        history_waiting=[HRV]))
    assert r.status_code == 409
    assert r.json()["history_hold"]["state"] == "lapsed"


# --------------------------------------------------------------------------- #
# /health advertises both capabilities
# --------------------------------------------------------------------------- #
def test_health_lists_the_capability_tokens(vault, monkeypatch):
    """Mutation: drop a token from receiver.CAPABILITIES -> red."""
    monkeypatch.setattr(receiver, "SHARED_SECRET", SECRET)
    with TestClient(receiver.create_app(vault)) as client:
        caps = client.get("/health").json()["capabilities"]
    # Its own tokens are present; a later token may join, and the list is
    # sorted so two reads cannot differ by order.
    assert {"history_backfill_slack_day", "history_waiting_hold"} <= set(caps)
    assert caps == sorted(caps)
    assert all(isinstance(t, str) and t.isascii() and len(t) <= 40
               for t in caps)


# --------------------------------------------------------------------------- #
# A report extends the hold only while it is fresh
# --------------------------------------------------------------------------- #
def _ago_iso(**delta):
    return (datetime.now(timezone.utc) - timedelta(**delta)).isoformat(
        timespec="seconds")


def test_one_report_then_silence_falls_back_to_the_14_day_rule(
        client, vault_path):
    """The review's case: a report on day 0 and nothing after. Mutation:
    ignore the report's age in `initial_history_hold` -> compaction is still
    skipped at day 20 and this test is red."""
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, 20)
    _set_meta(vault_path, "history_waiting_reported_at", _ago_iso(days=20))
    report = V.run_compaction(vault_path)
    assert report["history_hold"] == "stale"
    assert report["status"] == "compacted_clean" and report["deleted_total"] == 1
    conn = db.connect(vault_path, read_only=True)
    logs = [r[0] for r in conn.execute(
        "SELECT detail FROM ingest_log WHERE kind = 'history_hold'")]
    assert _meta(conn, "history_waiting_reported_at") is None
    conn.close()
    assert len(logs) == 1 and logs[0].startswith("stale started_at=")
    assert logs[0].endswith(f"fresh_days={V.HISTORY_WAITING_FRESH_DAYS}")
    assert "history_hold" not in V.run_compaction(vault_path)


@pytest.mark.parametrize("silent, compacts", [
    (timedelta(days=V.HISTORY_WAITING_FRESH_DAYS) - timedelta(minutes=5), False),
    (timedelta(days=V.HISTORY_WAITING_FRESH_DAYS) + timedelta(minutes=5), True),
])
def test_the_freshness_window_edges(client, vault_path, silent, compacts):
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, 20)
    _set_meta(vault_path, "history_waiting_reported_at",
              (datetime.now(timezone.utc) - silent).isoformat(timespec="seconds"))
    report = V.run_compaction(vault_path)
    if compacts:
        assert report["status"] == "compacted_clean"
        assert report["history_hold"] == "stale"
    else:
        assert report["status"] == "skipped"
        assert report["history_hold"] == "extended"


def test_a_fresh_report_after_a_stale_one_cannot_revive_a_lapsed_hold(
        client, vault_path):
    """Past day 14 with a stale report the hold has lapsed; a new report is
    not recorded. Mutation: accept reports on a stale hold -> red."""
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, 20)
    old = _ago_iso(days=6)
    _set_meta(vault_path, "history_waiting_reported_at", old)
    r = client.post("/v1/ingest", headers=H,
                    json=_payload(batch="b2", history_waiting=[HRV]))
    hold = r.json()["history_hold"]
    assert hold["state"] == "stale" and hold["recorded"] is False
    assert hold["until"] is None
    conn = db.connect(vault_path, read_only=True)
    assert _meta(conn, "history_waiting_reported_at") == old
    conn.close()
    assert V.run_compaction(vault_path)["status"] == "compacted_clean"


def test_a_fresh_report_inside_day_14_after_a_gap_extends_again(
        client, vault_path):
    """A report gone stale while the 14-day hold still runs: a new report
    refreshes it, and the hold extends past day 14 again."""
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, 12)
    _set_meta(vault_path, "history_waiting_reported_at", _ago_iso(days=8))
    r = client.post("/v1/ingest", headers=H,
                    json=_payload(batch="b2", history_waiting=[HRV]))
    assert r.json()["history_hold"]["recorded"] is True
    conn = db.connect(vault_path, read_only=True)
    later = datetime.now(timezone.utc) + timedelta(days=3)   # hold day 15
    assert V.initial_history_hold(conn, later) == "extended"
    assert V.initial_history_hold(conn, later + timedelta(days=2)) == "stale"
    conn.close()


def test_a_malformed_report_does_not_refresh_the_last_good_one(
        client, vault_path):
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, 16)
    good = _ago_iso(days=3)
    _set_meta(vault_path, "history_waiting_reported_at", good)
    r = client.post("/v1/ingest", headers=H,
                    json=_payload(batch="b2", history_waiting=[HRV] * 65))
    assert r.json()["history_hold"]["report"] == "malformed"
    conn = db.connect(vault_path, read_only=True)
    assert _meta(conn, "history_waiting_reported_at") == good
    conn.close()


def test_until_is_the_earlier_of_the_ceiling_and_the_staleness_deadline(
        client, vault_path):
    """Mutation: drop the staleness term from `until` -> it names the
    ceiling, 9 days later, and this test is red."""
    _fresh(client, vault_path, history_waiting=[HRV])
    _age_hold(vault_path, 20)
    r = client.post("/v1/ingest", headers=H,
                    json=_payload(batch="b2", history_waiting=[HRV]))
    hold = r.json()["history_hold"]
    assert hold["state"] == "extended"
    until = datetime.fromisoformat(hold["until"])
    expected = datetime.now(timezone.utc) + timedelta(
        days=V.HISTORY_WAITING_FRESH_DAYS)
    assert abs(until - expected) < timedelta(seconds=5)
    _age_hold(vault_path, 28)
    hold = client.post("/v1/ingest", headers=H, json=_payload(
        batch="b3", history_waiting=[HRV])).json()["history_hold"]
    until = datetime.fromisoformat(hold["until"])
    expected = datetime.now(timezone.utc) + timedelta(days=2)   # the ceiling
    assert abs(until - expected) < timedelta(seconds=5)


# --------------------------------------------------------------------------- #
# A hold start dated in the future is read as the server's now
# --------------------------------------------------------------------------- #
def test_a_future_start_bounds_until_to_14_days_from_now(client, vault_path):
    """Mutation: drop the clamp in `_hold_times` and both rewrites -> until
    is 24 days out and this test is red."""
    _fresh(client, vault_path)
    _age_hold(vault_path, -10)
    r = client.post("/v1/ingest", headers=H,
                    json=_payload(batch="b2", history_waiting=[]))
    until = datetime.fromisoformat(r.json()["history_hold"]["until"])
    expected = datetime.now(timezone.utc) + timedelta(
        days=V.INITIAL_HISTORY_HOLD_DAYS)
    assert abs(until - expected) < timedelta(seconds=5)


def test_a_future_start_bounds_the_ceiling_to_30_days_from_now(
        client, vault_path):
    _fresh(client, vault_path)
    _age_hold(vault_path, -10)
    client.post("/v1/ingest", headers=H,
                json=_payload(batch="b2", history_waiting=[HRV]))
    conn = db.connect(vault_path, read_only=True)
    started = datetime.fromisoformat(_meta(conn, "initial_history_started_at"))
    assert abs(started - datetime.now(timezone.utc)) < timedelta(seconds=5)
    # Reports keep arriving fresh: the hold ends at the ceiling, 30 days
    # from now, not 40.
    for day in (29, 31):
        at = datetime.now(timezone.utc) + timedelta(days=day)
        conn_state = V.initial_history_hold
        # A report stamped just before `at`.
        conn.close()
        _set_meta(vault_path, "history_waiting_reported_at",
                  (at - timedelta(hours=1)).isoformat(timespec="seconds"))
        conn = db.connect(vault_path, read_only=True)
        expected = "extended" if day == 29 else "ceiling_passed"
        assert conn_state(conn, at) == expected, day
    conn.close()


def test_compaction_brings_a_future_start_back_to_now(tmp_path, client,
                                                      vault_path):
    _fresh(client, vault_path)
    _age_hold(vault_path, -10)
    assert V.run_compaction(vault_path)["status"] == "skipped"
    conn = db.connect(vault_path, read_only=True)
    started = datetime.fromisoformat(_meta(conn, "initial_history_started_at"))
    conn.close()
    assert abs(started - datetime.now(timezone.utc)) < timedelta(seconds=5)


def test_a_past_start_is_never_rewritten(client, vault_path):
    _fresh(client, vault_path)
    _age_hold(vault_path, 3)
    conn = db.connect(vault_path, read_only=True)
    before = _meta(conn, "initial_history_started_at")
    conn.close()
    client.post("/v1/ingest", headers=H, json=_payload(
        [_sample("hrv-x", HRV, _day(1), 40.0, "ms")], batch="b2"))
    V.run_compaction(vault_path)
    conn = db.connect(vault_path, read_only=True)
    assert _meta(conn, "initial_history_started_at") == before
    conn.close()


def test_a_read_only_reader_also_reads_a_future_start_as_now(client, vault_path):
    """Nothing has rewritten the start yet (a dry run, a status read): the
    reader still bounds it. Mutation: drop the clamp in `_hold_times` -> the
    hold reads 24 days out and is still held at day 20."""
    _fresh(client, vault_path)
    _age_hold(vault_path, -10)
    conn = db.connect(vault_path, read_only=True)
    now = datetime.now(timezone.utc)
    until = datetime.fromisoformat(V.initial_history_hold_until(conn, now))
    assert abs(until - now - timedelta(days=14)) < timedelta(seconds=5)
    conn.close()
    assert V.run_compaction(vault_path, dry_run=True)["status"] == "skipped"
