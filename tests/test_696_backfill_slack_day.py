"""#696: which lane may write a day's consolidated total, lag 0 to 20.

The live lane takes a total pulled up to DAILY_TOTAL_REPULL_WINDOW_DAYS (15)
after its day: the reference client's 14-day catch-up plus one slack day for a
zone-travel `queried_at` stamp. The history-backfill lane writes `settled`
rows, so it must not take a day the live catch-up still revises (a settled row
makes a later live re-pull a settled skip, #501). It refused the slack day as
well, so the day exactly 15 days back was written by neither lane and kept a
raw per-source sum, which double-counts a watch and a phone worn together.

Every cell drives the real `/v1/ingest` on an invented vault: raw samples from
two devices (2 x 5000 steps), then the lanes in the cell's order. Values are
distinct so the stored figure names the lane that won: raw 10000, history
6000 (settled), live 7000 (provisional).

Invariant: no day in 0..20 ends as a raw sum when the lane that may write it
sent Apple's total, and a live total is never replaced by a history one.
"""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from health_advisor import receiver

PULL = date(2026, 10, 26)
OFFSET = "-04:00"
SECRET = "hk-secret"
DEVICE = {"id": "dev-1", "name": "Phone", "model": "test"}

STEPS = ("HKQuantityTypeIdentifierStepCount", "count", "step_count")
DISTANCE = ("HKQuantityTypeIdentifierDistanceWalkingRunning", "mi",
            "distance_walking_running")
FLIGHTS = ("HKQuantityTypeIdentifierFlightsClimbed", "count", "flights_climbed")

RAW, HISTORY, LIVE = 10000.0, 6000.0, 7000.0
WINDOW = 15
LAGS = range(0, 21)


def _day(lag: int) -> str:
    return (PULL - timedelta(days=lag)).isoformat()


def _envelope(batch_id: str, sequence: int, **content) -> dict:
    body = {
        "protocol_version": 1, "device": DEVICE, "app_version": "1",
        "batch_id": batch_id, "batch_sequence": sequence,
        "sent_at": f"{PULL.isoformat()}T13:00:00Z",
        "anchors": [], "samples": [], "deletions": [], "workouts": [],
    }
    body.update(content)
    return body


def _raw(day: str, sequence: int, kind=STEPS, per_device=RAW / 2) -> dict:
    type_id, unit, _ = kind
    return _envelope(f"raw-{sequence}", sequence, samples=[
        {"kind": "quantity", "hk_uuid": f"raw-{sequence}-{type_id}-{source}",
         "type_identifier": type_id,
         "start": f"{day}T08:00:00{OFFSET}", "end": f"{day}T09:00:00{OFFSET}",
         "value": per_device, "unit": unit,
         "source_revision": {"source_name": source,
                             "bundle_id": f"com.example.{source}"}}
        for source in ("watch", "phone")])


def _total(day: str, value: float, state: str, *, kind=STEPS, pulled=PULL) -> dict:
    type_id, unit, _ = kind
    return {"type_identifier": type_id, "local_date": day, "value": value,
            "unit": unit, "interval": "day", "state": state,
            "queried_at": f"{pulled.isoformat()}T09:00:00{OFFSET}"}


def _history(day: str, sequence: int, *, kinds=(STEPS,), value=HISTORY,
             pulled=PULL) -> dict:
    return _envelope(f"history-{sequence}", sequence, history_backfill=True,
                     daily_totals=[_total(day, value, "settled", kind=k,
                                          pulled=pulled) for k in kinds])


def _live(day: str, sequence: int, *, pulled=PULL) -> dict:
    return _envelope(f"live-{sequence}", sequence,
                     daily_totals=[_total(day, LIVE, "provisional", pulled=pulled)])


@pytest.fixture
def client(vault, monkeypatch):
    monkeypatch.setattr(receiver, "SHARED_SECRET", SECRET)
    return TestClient(receiver.create_app(vault))


def _post(client, body):
    return client.post("/v1/ingest", json=body, headers={"x-health-secret": SECRET})


def _stored(vault_path, day: str, metric="step_count"):
    conn = sqlite3.connect(vault_path)
    try:
        return conn.execute(
            "SELECT sum, source_kind FROM daily_metrics WHERE metric = ? AND date = ?",
            (metric, day)).fetchone()
    finally:
        conn.close()


def _expected(lag: int, order: str) -> float:
    """The table this file pins. The live lane writes lag <= 15, the history
    lane lag >= 15 into a day with no total; whichever writes first keeps it."""
    live_ok = lag <= WINDOW
    history_ok = lag >= WINDOW
    first = order.split(">")[0]
    if first == "H" and history_ok:
        return HISTORY
    if first == "L" and live_ok:
        return LIVE
    if "L" in order and live_ok:
        return LIVE
    if "H" in order and history_ok:
        return HISTORY
    return RAW


ORDERS = ("H", "L", "H>L", "L>H")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("lag", LAGS)
def test_lane_table_lag_0_to_20(client, vault_path, lag, order):
    """Mutation (recorded): restoring `lag <= DAILY_TOTAL_REPULL_WINDOW_DAYS`
    in `_backfill_inside_live_catchup` turns lag 15 / H and H>L red (raw 10000
    and live 7000 respectively); dropping the window check from the backfill
    lane turns H and H>L red for every lag 0..14."""
    day = _day(lag)
    assert _post(client, _raw(day, 1)).status_code == 200
    assert _stored(vault_path, day) == (RAW, "records")

    for sequence, lane in enumerate(order.split(">"), start=2):
        body = _history(day, sequence) if lane == "H" else _live(day, sequence)
        response = _post(client, body)
        if lane == "L" and lag > WINDOW:
            assert response.status_code == 409, response.text
        else:
            assert response.status_code == 200, response.text

    value = _expected(lag, order)
    assert _stored(vault_path, day) == (
        value, "records" if value == RAW else "apple_consolidated")


def test_the_slack_day_takes_every_consolidated_sum_metric(client, vault_path):
    """Steps, walking distance and flights are the lane's allowlist
    (hk_parse.D19_TOTAL_METRICS); the boundary is per point, metric-agnostic.
    Mutation (recorded): `<=` back in the helper leaves all three raw."""
    day = _day(WINDOW)
    for sequence, kind in enumerate((STEPS, DISTANCE, FLIGHTS), start=1):
        assert _post(client, _raw(day, sequence, kind, per_device=10.0)).status_code == 200

    response = _post(client, _history(day, 9, kinds=(STEPS, DISTANCE, FLIGHTS),
                                      value=12.0))

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["daily_totals_added"] == 3
    assert body["daily_totals_backfill_skipped"]["backfill_inside_window"] == 0
    for _, _, metric in (STEPS, DISTANCE, FLIGHTS):
        assert _stored(vault_path, day, metric) == (12.0, "apple_consolidated")


def test_the_last_live_day_is_still_refused_for_every_metric(client, vault_path):
    """Lag 14 is inside the live catch-up: a settled history row there would
    freeze a day Apple still revises. Mutation (recorded): `lag < WINDOW - 1`
    in the helper writes all three."""
    day = _day(WINDOW - 1)
    response = _post(client, _history(day, 1, kinds=(STEPS, DISTANCE, FLIGHTS)))

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["daily_totals_added"] == 0
    assert body["daily_totals_backfill_skipped"]["backfill_inside_window"] == 3
    conn = sqlite3.connect(vault_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM hk_daily_totals").fetchone()[0] == 0
    finally:
        conn.close()


def test_westward_travel_live_first_keeps_the_live_total(client, vault_path):
    """After westward travel the reference client stamps `queried_at` with
    tomorrow, so the oldest day of its 14-day catch-up reads as lag 15. That
    live total arrives first; a backfill of the same day the next morning
    (lag 16 by its stamp) or the same evening (lag 15) is an existing-day
    skip and never replaces it. Mutation (recorded): disabling the existing-row
    check in `_backfill_skip_reason` turns this test and the table's lag-15
    L>H cell red."""
    phone_today = PULL
    day = (phone_today - timedelta(days=14)).isoformat()
    stamped = phone_today + timedelta(days=1)
    assert _post(client, _raw(day, 1)).status_code == 200
    assert _post(client, _live(day, 2, pulled=stamped)).status_code == 200

    response = _post(client, _history(day, 3, pulled=stamped))

    assert response.status_code == 200, response.text
    assert response.json()["daily_totals_backfill_skipped"][
        "backfill_existing_skip"] == 1
    assert _stored(vault_path, day) == (LIVE, "apple_consolidated")


def test_history_first_then_a_travel_stamped_live_pull_keeps_apples_total(
        client, vault_path):
    """The other order at the slack day: the backfill writes it settled, then
    a live re-pull stamped into the slack day arrives and is a settled skip
    (#501): a 200, counted, the stored figure still Apple's, never raw."""
    day = _day(WINDOW)
    assert _post(client, _raw(day, 1)).status_code == 200
    assert _post(client, _history(day, 2)).status_code == 200

    response = _post(client, _live(day, 3))

    assert response.status_code == 200, response.text
    assert response.json()["daily_totals_skipped_settled"] == 1
    assert _stored(vault_path, day) == (HISTORY, "apple_consolidated")


def test_a_backfill_cannot_carry_a_provisional_slack_day(client, vault_path):
    """Both kinds in one batch do not exist: a backfill batch is all-history,
    and a provisional point in it is refused even at an accepted lag."""
    day = _day(WINDOW)
    assert _post(client, _raw(day, 1)).status_code == 200
    body = _envelope("history-provisional", 2, history_backfill=True,
                     daily_totals=[_total(day, HISTORY, "provisional")])

    response = _post(client, body)

    assert response.status_code == 200, response.text
    assert response.json()["daily_totals_backfill_skipped"][
        "backfill_not_settled"] == 1
    assert _stored(vault_path, day) == (RAW, "records")


_HRV = "HKQuantityTypeIdentifierHeartRateVariabilitySDNN"


def _stat_batch(lag: int, batch_id: str) -> dict:
    return _envelope(batch_id, 1, history_backfill=True, daily_stats=[{
        "type_identifier": _HRV, "local_date": _day(lag), "value": 48.5,
        "unit": "ms", "statistic": "average",
        "queried_at": f"{PULL.isoformat()}T09:00:00{OFFSET}"}])


@pytest.mark.parametrize("lag,written", [(WINDOW - 1, 0), (WINDOW, 1)])
def test_daily_statistics_follow_the_same_boundary(client, vault_path, lag, written):
    """The statistics half of the lane (HRV average, resting HR most recent)
    uses the same helper. Mutation (recorded): `<=` back turns lag 15 red."""
    response = _post(client, _stat_batch(lag, f"stats-{lag}"))

    assert response.status_code == 200, response.text
    assert response.json()["daily_stats_backfill_skipped"][
        "backfill_inside_window"] == 1 - written
    conn = sqlite3.connect(vault_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM hk_daily_stats").fetchone()[0] == written
    finally:
        conn.close()
