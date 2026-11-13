"""Consolidated totals are applied for the pairs a batch touched, and only those.

downstream #736: every ingest batch, whatever it carried, re-applied the whole
of `hk_daily_totals` under the write lock. An empty batch reached
`recompute_daily_metrics(pairs=[])`, which reads "no restriction" and wrote one
no-op UPDATE per stored day; a non-empty batch scanned the whole table to find
its few pairs. Both grow with the vault's history, about a row per metric per
day, for nothing.

What must not move with it is D19: wherever a consolidated total exists it
wins over the sum of raw samples, including when the total arrives late for a
day whose samples are already stored and when a provisional total is replaced.
Those cases are written out by hand below, through the real ingest route.

The cost oracle is a count of SQLite VM steps at 1,000 and 10,000 stored
totals, never wall-clock, so it cannot flake on a loaded machine.
"""
from __future__ import annotations

from datetime import date, timedelta

from fastapi.testclient import TestClient

from health_advisor import db as dbmod
from health_advisor import receiver

STEPS = "HKQuantityTypeIdentifierStepCount"
HEART = "HKQuantityTypeIdentifierHeartRate"
DEVICE = {"id": "dev-1", "name": "iPhone", "model": "iPhone17,1"}
REVISION = {"source_name": "Apple Watch", "bundle_id": "com.apple.Health"}
DAY = "2026-10-20"


# ------------------------------------------------------------------ helpers
def _client(vault, monkeypatch):
    monkeypatch.setattr(receiver, "SHARED_SECRET", "hk-secret")
    return TestClient(receiver.create_app(vault))


_seq = [0]


def _post(client, *, samples=(), totals=(), deletions=(), anchors=(),
          backfill=False):
    _seq[0] += 1
    payload = {
        "protocol_version": 1, "device": DEVICE, "app_version": "1.0",
        "batch_id": f"scope-{_seq[0]}", "batch_sequence": _seq[0],
        "sent_at": "2026-10-31T13:00:00Z", "anchors": list(anchors),
        "samples": list(samples), "deletions": list(deletions),
        "workouts": [],
    }
    if totals:
        payload["daily_totals"] = list(totals)
    if backfill:
        payload["history_backfill"] = True
    resp = client.post("/v1/ingest", json=payload,
                       headers={"x-health-secret": "hk-secret"})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _step(uuid, day, hour, value):
    return {"kind": "quantity", "hk_uuid": uuid, "type_identifier": STEPS,
            "start": f"{day}T{hour:02d}:00:00-04:00",
            "end": f"{day}T{hour:02d}:05:00-04:00", "value": value,
            "unit": "count", "source_revision": REVISION}


def _total(day, value, state, queried_at="2026-10-31T09:00:00-04:00"):
    return {"type_identifier": STEPS, "local_date": day, "value": value,
            "unit": "count", "interval": "day", "state": state,
            "queried_at": queried_at}


def _dm(conn, day=DAY, metric="step_count"):
    row = conn.execute(
        "SELECT count, sum, source_kind FROM daily_metrics "
        "WHERE metric = ? AND date = ?", (metric, day)).fetchone()
    return None if row is None else tuple(row)


def _seed_history(conn, n, *, metric="flights_climbed",
                  first=date(1990, 1, 1)):
    """`n` settled totals on `n` distinct old days, each already applied."""
    rows = [(metric, (first + timedelta(days=k)).isoformat(), float(k % 40))
            for k in range(n)]
    conn.executemany(
        "INSERT INTO hk_daily_totals (metric, local_date, value, unit, "
        "interval, state, device_id, queried_at, first_seen_at, settled_at) "
        "VALUES (?, ?, ?, 'count', 'day', 'settled', 'dev-1', "
        "'2026-01-01T09:00:00', '2026-01-01T09:00:00Z', "
        "'2026-01-01T09:00:00Z')", rows)
    dbmod.apply_consolidated_totals(conn)
    conn.commit()
    return rows


# ------------------------------------------------------------ cost scaling
def _vm_steps_for_one_pair(tmp_path, n):
    conn = dbmod.connect(tmp_path / f"scale-{n}.db")
    try:
        dbmod.init_db(conn)
        _seed_history(conn, n)
        conn.execute(
            "INSERT INTO records (metric, value, unit, start_utc, end_utc, "
            "local_date, source, origin, dedupe_key) VALUES ('step_count', "
            "4000, 'count', ?, ?, ?, 'Apple Watch', 'receiver', 'k1')",
            (f"{DAY}T12:00:00Z", f"{DAY}T12:05:00Z", DAY))
        dbmod.insert_daily_totals(conn, [{
            "metric": "step_count", "local_date": DAY, "value": 9000.0,
            "unit": "count", "interval": "day", "state": "provisional",
            "device_id": "dev-1", "queried_at": "2026-10-21T09:00:00"}],
            batch_id="b")
        conn.commit()
        steps = [0]

        def tick():
            steps[0] += 1
            return 0

        conn.set_progress_handler(tick, 1)
        try:
            dbmod.recompute_daily_metrics(conn, pairs=[("step_count", DAY)])
        finally:
            conn.set_progress_handler(None, 1)
        assert _dm(conn) == (1, 9000.0, "apple_consolidated")
        return steps[0]
    finally:
        conn.close()


def test_one_pair_recompute_cost_does_not_grow_with_stored_totals(tmp_path):
    small = _vm_steps_for_one_pair(tmp_path, 1_000)
    large = _vm_steps_for_one_pair(tmp_path, 10_000)
    # A primary-key lookup costs the same number of VM steps at any table
    # size; a scan of 9,000 further rows costs tens of thousands more. The
    # slack absorbs planner noise, not a scan.
    assert large <= small + 200, (small, large)


def test_named_pairs_are_the_only_rows_written(conn):
    """The restriction is real: a row outside the named pairs is not touched,
    even one whose sum disagrees with its stored total."""
    rows = _seed_history(conn, 50)
    stale_metric, stale_day, _ = rows[10]
    conn.execute("UPDATE daily_metrics SET sum = -1, source_kind = 'records' "
                 "WHERE metric = ? AND date = ?", (stale_metric, stale_day))
    named = [rows[3][:2], rows[30][:2]]
    conn.execute("UPDATE daily_metrics SET sum = -2 "
                 "WHERE metric = ? AND date IN (?, ?)",
                 (stale_metric, named[0][1], named[1][1]))

    assert dbmod.apply_consolidated_totals(conn, pairs=named) == 2
    assert _dm(conn, named[0][1], stale_metric)[1] == rows[3][2]
    assert _dm(conn, named[1][1], stale_metric)[1] == rows[30][2]
    assert _dm(conn, stale_day, stale_metric)[1:] == (-1, "records")
    # No restriction stated still means every stored total (rebuilds, repairs).
    assert dbmod.apply_consolidated_totals(conn) == 50
    assert _dm(conn, stale_day, stale_metric)[1:] == (rows[10][2],
                                                       "apple_consolidated")


# ----------------------------------------------- the ingest route's scope
def test_a_batch_that_touches_no_pair_applies_nothing(conn, vault,
                                                      monkeypatch):
    _seed_history(conn, 200)
    calls = []
    real_totals, real_stats = (dbmod.apply_consolidated_totals,
                               dbmod.apply_daily_stats)

    def spy_totals(c, *, pairs=None):
        calls.append(("totals", None if pairs is None else sorted(pairs)))
        return real_totals(c, pairs=pairs)

    def spy_stats(c, *, pairs=None):
        calls.append(("stats", None if pairs is None else sorted(pairs)))
        return real_stats(c, pairs=pairs)

    monkeypatch.setattr(dbmod, "apply_consolidated_totals", spy_totals)
    monkeypatch.setattr(dbmod, "apply_daily_stats", spy_stats)
    client = _client(vault, monkeypatch)

    _post(client)
    _post(client, anchors=[{"type_identifier": HEART, "from": None,
                            "to": "anchor-1"}])
    _post(client, deletions=[{"type_identifier": HEART,
                              "hk_uuid": "never-stored"}])
    assert calls == []

    _post(client, samples=[_step("s-1", DAY, 9, 1200.0)])
    assert calls == [("totals", [("step_count", DAY)]),
                     ("stats", [("step_count", DAY)])]


def test_a_late_total_for_a_day_with_stored_samples_wins(conn, vault,
                                                         monkeypatch):
    _seed_history(conn, 200)
    client = _client(vault, monkeypatch)
    _post(client, samples=[_step("s-1", DAY, 8, 1000.0),
                           _step("s-2", DAY, 12, 2000.0),
                           _step("s-3", DAY, 18, 3000.0)])
    assert _dm(conn) == (3, 6000.0, "records")

    # Eleven days later, inside the re-pull window, the day's total arrives.
    _post(client, totals=[_total(DAY, 5000.0, "settled")])
    assert _dm(conn) == (3, 5000.0, "apple_consolidated")

    # A later sample for the day and an empty batch both leave it standing.
    _post(client, samples=[_step("s-4", DAY, 20, 1500.0)])
    assert _dm(conn) == (4, 5000.0, "apple_consolidated")
    _post(client)
    assert _dm(conn) == (4, 5000.0, "apple_consolidated")


def test_a_backfilled_total_for_an_old_day_wins(conn, vault, monkeypatch):
    old = "2025-01-10"
    _seed_history(conn, 200)
    client = _client(vault, monkeypatch)
    _post(client, samples=[_step("o-1", old, 9, 700.0),
                           _step("o-2", old, 15, 800.0)])
    assert _dm(conn, old) == (2, 1500.0, "records")

    _post(client, backfill=True, totals=[_total(old, 1234.0, "settled")])
    assert _dm(conn, old) == (2, 1234.0, "apple_consolidated")


def test_a_replaced_total_replaces_the_daily_sum(conn, vault, monkeypatch):
    _seed_history(conn, 200)
    client = _client(vault, monkeypatch)
    _post(client, samples=[_step("r-1", DAY, 9, 4000.0),
                           _step("r-2", DAY, 14, 4500.0)])
    _post(client, totals=[_total(DAY, 7000.0, "provisional",
                                 "2026-10-21T09:00:00-04:00")])
    assert _dm(conn) == (2, 7000.0, "apple_consolidated")

    _post(client, totals=[_total(DAY, 7100.0, "provisional",
                                 "2026-10-22T09:00:00-04:00")])
    assert _dm(conn) == (2, 7100.0, "apple_consolidated")

    _post(client, totals=[_total(DAY, 7250.0, "settled",
                                 "2026-10-24T09:00:00-04:00")])
    assert _dm(conn) == (2, 7250.0, "apple_consolidated")

    # A re-pull of the settled day is skipped (#501); the settled value stays.
    body = _post(client, totals=[_total(DAY, 1.0, "settled")])
    assert body["daily_totals_skipped_settled"] == 1
    assert _dm(conn) == (2, 7250.0, "apple_consolidated")
