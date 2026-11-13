"""Build and inspect the per-user SQLite vault.

The vault keeps every derived table and workout, plus allowlisted raw
``records`` and a transient tail of other live series until compaction. This
module is the one source of truth for that raw-series contract; the command-line
wrapper imports it rather than repeating SQL or a second allowlist. A build also
declares the source history's final local date so HealthKit-direct ingest cannot
silently append the imported history; the explicit setter is reserved for a
deliberate re-derivation migration.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import sqlite3
import tempfile
import logging
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, available_timezones
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import db
from . import hr_zones
from . import metrics
from . import unit_factors as _uf

_log = logging.getLogger(__name__)


# D3 raw-series contract.  Keep the reason beside each entry so adding a
# sample-level consumer requires an explicit review of what enters the vault.
VAULT_RAW_SERIES = frozenset({
    # metrics.bucket_series, HR zones, hr_load, and benchmark need raw heart rate.
    "heart_rate",
    # metrics.bucket_series, impact_volume, and longest_block classify movement
    # and jog buckets from step cadence at metrics.IMPACT_BUCKET_SECONDS.
    "distance_walking_running",
    # running_form.monthly_running_power aggregates 20-second power buckets.
    "running_power",
    # derive.py sessionizes and re-attributes the sleep interval streams.
    "sleep_asleep",
    # derive.py counts awake interruptions inside sleep sessions.
    "sleep_awake",
    # derive.py uses the in-bed interval to establish the sleep session boundary.
    "sleep_in_bed",
    # get_intraday's time-of-day pattern and the cadence-only jog classifier.
    # The latter reads step_count at metrics.IMPACT_BUCKET_SECONDS (#193), so
    # D3 must retain this series at that resolution rather than at the wider
    # question-oriented intraday resolution.
    "step_count",
})

# Series the vault stores at a coarser resolution than the phone recorded them,
# with the bucket width in seconds. See ARCHITECTURE.md D9 for the decision and,
# more importantly, for why it is reversible: the vault is a COPY. HealthKit on
# the device is the source of truth, so a series that later needs its original
# resolution is recovered by re-ingesting it, not by regretting this.
#
# The bucket width is not a guess — it is the width every consumer of the series
# already reduces to (`metrics.IMPACT_BUCKET_SECONDS`). Storing finer than the
# coarsest consumer reads is storage nobody is using.
VAULT_BUCKET_SECONDS: dict[str, int] = {
    # 1 sample/second, ~2.7 ft each, 9,950 rows/day — 89% of all vault growth.
    # bucket_series, impact_volume and longest_block all reduce it to this same
    # width, which is why the constant is IMPORTED rather than repeated: two
    # copies of one number is how the vault ends up storing a resolution its
    # consumers no longer read.
    "distance_walking_running": metrics.IMPACT_BUCKET_SECONDS,
    # `get_intraday` still rejects `bucket_hours < 1`; that tool contract does
    # not define storage resolution. The cadence-only jog classifier reads this
    # series at the 20-second impact width, so keep the two constants coupled.
    "step_count": metrics.IMPACT_BUCKET_SECONDS,
}

# Build facts are deliberately separate from the schema version. A vault can
# have the current table shape while still having been built before these
# facts were recorded; consumers must treat that older vault as unknown rather
# than infer a resolution from today's constants.
VAULT_META_BUCKET_SECONDS = "bucket_seconds"
VAULT_META_RAW_SERIES = "raw_series"
VAULT_META_SOURCE_RECORDS_SPAN = "source_records_span"

# Receiver rows are samples, not build buckets. These are bounds on the amount
# of evidence inspected, not a resolution default: the value written below is
# always a width measured from stored rows. A repeated width is required so a
# single malformed or unusual sample cannot declare a vault's resolution.
RESOLUTION_SAMPLE_LIMIT = 10_000
# Ten observations reject an isolated malformed interval while remaining far
# below the thousands of observations per width in the live vault's last
# 10,000 rows.
RESOLUTION_MIN_REPEAT = 10


# --------------------------------------------------------------------------- #
# The D3 contract, as something code can ask rather than a rule in prose
# --------------------------------------------------------------------------- #
# The key `build_vault` writes into its destination, and the only thing that
# makes a database D3-filtered. It is deliberately NOT `schema_version` or
# `created_at`: `init_db` stamps those into every database it touches, so
# keying off them would conflate "has been initialised" with "is a vault" —
# and then a full snapshot opened by backfill, and every test database, would
# have to opt back out. A marker only one function writes needs no exceptions.
VAULT_DECLARATION = "d3_filtered"

# Origins the D3 allowlist governs: rows that came off a device, which is the
# firehose D3 exists to bound. `checkin` is deliberately absent — those six
# series are six rows a day the user typed, mirrored into `records` so the
# analysis stack can see them (subjective.py). They are not a copy of anything;
# `records` is where they originate, and no allowlist can be their gate without
# making the nightly check-in fail against a real vault.
#
# Consequence worth knowing: build_vault DROPS check-in raw rows (they are not
# in VAULT_RAW_SERIES) while their daily aggregates travel, and live check-ins
# then write raw rows again after the build. A vault therefore holds subjective
# raw rows only for days since its last build. That is harmless because these
# are daily data and daily_metrics carries the same values — but it is why the
# two facts look inconsistent if you go looking.
D3_GOVERNED_ORIGINS = frozenset({"backfill", "receiver", "healthkit"})


def declare_vault(conn: sqlite3.Connection) -> None:
    """Mark this database as D3-filtered. `build_vault` calls this, and so does
    `declare_empty_vault` once it has confirmed there is nothing to filter;
    nothing else should. A snapshot that gains this key gets the D3 retention
    contract."""
    conn.execute(
        "INSERT OR IGNORE INTO vault_meta (key, value) VALUES (?, '1')",
        (VAULT_DECLARATION,),
    )


def declare_empty_vault(conn: sqlite3.Connection) -> None:
    """Declare a vault that has never received a row as D3-filtered.

    `build_vault` earns the declaration by filtering a real snapshot's raw rows
    through the D3 allowlist as it copies them. A freshly bootstrapped vault
    (schema initialized, owner stamped, nothing ingested) has nothing to
    filter, so it satisfies D3 trivially — but only if it is genuinely empty.

    "Empty" is checked against every table `build_vault` copies (`_COPY_ORDER`),
    not just `records`: a database that already holds, say, `workouts` or
    `daily_metrics` rows without having gone through `build_vault`'s filter is
    not empty, and declaring it here would assert a filtering pass that never
    happened, silently exposing it to `compact()`'s retention DELETE on
    `records` with none of the protection an honest D3 build provides. This
    refuses instead.

    Idempotent: calling this again on a vault that is still empty (no row has
    landed since the first call) is a no-op, same as `declare_vault`'s own
    `INSERT OR IGNORE`.
    """
    populated = [
        table for table in _COPY_ORDER
        if db.has_table(conn, table)
        and conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None
    ]
    if populated:
        raise ValueError(
            "declare_empty_vault: refusing to declare — not empty, rows "
            "found in: " + ", ".join(populated)
        )
    declare_vault(conn)


def is_vault(conn: sqlite3.Connection) -> bool:
    """Whether this database declares itself D3-filtered.

    A full snapshot has the same tables and columns as a vault and differs only
    in this declaration — which is why the declaration exists rather than a
    filename, a path, or an argument the caller passes, all of which are things
    a caller can get wrong.
    """
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM vault_meta WHERE key = ? AND value <> ''",
            (VAULT_DECLARATION,),
        ).fetchone()
    except sqlite3.Error:
        return False
    return bool(row[0])


def compacted_through(conn: sqlite3.Connection) -> str | None:
    """Return the D3 raw-compaction watermark, if this vault has one."""
    row = conn.execute(
        "SELECT value FROM vault_meta WHERE key = 'compacted_through'"
    ).fetchone()
    return row[0] if row else None


def history_imported_through(conn: sqlite3.Connection) -> str | None:
    """Return the declared imported-history watermark, if this vault has one."""
    row = conn.execute(
        "SELECT value FROM vault_meta WHERE key = 'history_imported_through'"
    ).fetchone()
    return row[0] if row else None


def set_history_imported_through(
    conn: sqlite3.Connection, through: str | None
) -> None:
    """Deliberately move or clear the imported-history watermark.

    ``None`` clears the declaration. The caller owns the surrounding
    transaction and must commit it. This is intentionally an explicit
    migration operation: normal HealthKit ingest has no switch that can bypass
    the guard.
    """
    if through is None:
        conn.execute(
            "DELETE FROM vault_meta WHERE key = 'history_imported_through'"
        )
        return
    try:
        parsed = date.fromisoformat(through)
    except (TypeError, ValueError):
        raise ValueError(
            "history_imported_through must be an ISO local date (YYYY-MM-DD)"
        ) from None
    if parsed.isoformat() != through:
        raise ValueError(
            "history_imported_through must be an ISO local date (YYYY-MM-DD)"
        )
    conn.execute(
        "INSERT INTO vault_meta (key, value) "
        "VALUES ('history_imported_through', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (through,),
    )


# Per-vault settings (T-032). These live in `vault_meta` beside `owner` and
# `history_imported_through` because they are the same kind of thing: a
# declaration the vault makes about itself.
#
# There is deliberately NO module-level fallback applied on read. An undeclared
# setting reads as None and the caller decides — exactly as `owner` does, where
# an unclaimed vault is allowed through rather than defaulted to somebody. A
# convenience default here would work perfectly until the second vault, which
# is the defect T-003 and D17 both forbid.

UNIT_SYSTEMS: dict[str, dict[str, str]] = {
    # What the stored values already ARE, not a display preference: `records`
    # and `workouts` carry miles, pounds and kcal in their column names
    # (`distance_mi`, `energy_kcal`). Declaring the system does not convert
    # anything -- changing what unit a stored value is in is a migration
    # against ten years of records, not a settings change.
    "imperial": {"distance": "mi", "mass": "lb", "energy": "kcal"},
    "metric": {"distance": "km", "mass": "kg", "energy": "kJ"},
}

# Canonical workout storage is imperial. Consumers use these factors when a
# vault asks for metric presentation; keeping them here prevents each consumer
# from becoming a second source of truth.
UNIT_CONVERSION_FACTORS: dict[str, float] = {
    "distance_mi_to_km": 1.609344,
    "energy_kcal_to_kj": 4.184,
    "pace_min_per_mi_to_min_per_km": 1.0 / 1.609344,
    "speed_mi_per_hr_to_km_per_hr": 1.609344,
    "mass_lb_to_kg": _uf.LB_TO_KG,
    "temperature_degF_to_degC": 5.0 / 9.0,
    "temperature_degF_to_degC_offset": -32.0,
    "length_ft_to_m": _uf.FT_TO_M,
    "length_in_to_cm": 2.54,
    "speed_ft_per_s_to_m_per_s": _uf.FT_TO_M,
}

# Canonical imperial spellings that have a metric presentation twin. The
# arithmetic remains in UNIT_CONVERSION_FACTORS; this index only names the
# target label and the factor key, so consumers cannot grow their own factors.
_METRIC_UNIT_TWINS: dict[str, tuple[str, str]] = {
    "mi": ("km", "distance_mi_to_km"),
    "kcal": ("kJ", "energy_kcal_to_kj"),
    "lb": ("kg", "mass_lb_to_kg"),
    "degF": ("degC", "temperature_degF_to_degC"),
    "mi/hr": ("km/hr", "speed_mi_per_hr_to_km_per_hr"),
    "min/mi": ("min/km", "pace_min_per_mi_to_min_per_km"),
    "ft": ("m", "length_ft_to_m"),
    "in": ("cm", "length_in_to_cm"),
    "ft/s": ("m/s", "speed_ft_per_s_to_m_per_s"),
}

# A swim's distance reads in metres in every unit system: a pool is measured in
# lengths, and a mile figure to one or two decimals says nothing a swimmer can
# use. Storage stays miles (the client sends every workout distance in miles).
SWIM_WORKOUT_TYPES: frozenset[str] = frozenset({"swimming"})


def swim_distance_m(distance_mi) -> int | None:
    """A swim's stored miles as whole metres, rounded half up; None stays None.

    Whole metres is the precision a pool length is stated in. The client
    sends unrounded miles and the ingest stores them as sent, so a pool
    distance comes back as itself (1,500 m as 1500, 1,000 yd as 914, which is
    914.4 m). Miles rounded before storage would not: 1,000 m stored as
    0.621 mi is 999 m.
    """
    if distance_mi is None:
        return None
    metres = float(distance_mi) * UNIT_CONVERSION_FACTORS["distance_mi_to_km"] * 1000.0
    return math.floor(metres + 0.5)


def convert_for_unit_system(value, unit: str | None,
                            unit_system: str | None) -> tuple[object, str | None]:
    """Convert one canonical value for the declared metric presentation.

    ``None`` means the vault did not declare a system and deliberately selects
    the legacy payload unchanged. Imperial is already the storage convention;
    only a declared metric vault takes this path.
    """
    if unit_system != "metric" or unit not in _METRIC_UNIT_TWINS:
        return value, unit
    target, factor_key = _METRIC_UNIT_TWINS[unit]
    if value is None:
        return value, target
    factor = UNIT_CONVERSION_FACTORS[factor_key]
    if unit == "degF":
        value = (float(value) + UNIT_CONVERSION_FACTORS[
            "temperature_degF_to_degC_offset"]) * factor
    else:
        value = float(value) * factor
    return value, target


def local_today(conn: sqlite3.Connection) -> date:
    """Today's date in the vault's declared zone, or the host date if undeclared."""
    tz = local_timezone(conn)
    return datetime.now(ZoneInfo(tz)).date() if tz else date.today()


def local_timezone(conn: sqlite3.Connection) -> str | None:
    """The IANA zone this vault's local dates are declared in, or None.

    Named `local_timezone` rather than `timezone` so that a later
    `from datetime import timezone` in this module cannot shadow it, and
    because it pairs with the `local_date` column it describes.

    None means undeclared, NOT UTC and not a default. Historical samples are
    attributed by the per-sample offset carried in the export, and that stays
    the fallback -- removing it would silently re-attribute a decade of data.
    """
    return _vault_meta_value(conn, "local_timezone")


_ZONE_WITHOUT_SLASH = frozenset({"UTC", "GMT"})
_ZONE_REFUSED_TREES = ("posix/", "right/")


def validate_zone(zone: str) -> str:
    """Return ``zone`` if it is a canonical IANA zone name, else raise ValueError.

    Membership is exact, so a name is accepted only in the spelling the tz
    database lists it under: a case variant that a case-insensitive filesystem
    would resolve is refused, because it may not load on a case-sensitive host.
    Slash-less entries other than UTC and GMT (``Factory``, ``EST``) are not zones,
    and the ``posix/`` and ``right/`` trees repeat the zones they mirror.
    """
    if not isinstance(zone, str):
        raise ValueError(f"unknown IANA time zone: {zone!r}")
    if zone in _ZONE_WITHOUT_SLASH:
        return zone
    if ("/" not in zone or zone.startswith(_ZONE_REFUSED_TREES)
            or zone not in available_timezones()):
        raise ValueError(f"unknown IANA time zone: {zone!r}")
    return zone


def set_local_timezone(conn: sqlite3.Connection, zone: str | None) -> None:
    """Declare (or clear) the vault's zone. Caller owns the transaction.

    Validated by :func:`validate_zone` so a typo cannot be stored and then
    silently mis-attribute dates later.
    """
    if zone is None:
        conn.execute("DELETE FROM vault_meta WHERE key = 'local_timezone'")
        return
    validate_zone(zone)
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES ('local_timezone', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (zone,))


def unit_system(conn: sqlite3.Connection) -> str | None:
    """The declared unit system name, or None if this vault has not said."""
    return _vault_meta_value(conn, "unit_system")


def set_unit_system(conn: sqlite3.Connection, name: str | None) -> None:
    """Declare (or clear) the vault's unit system. Caller owns the transaction."""
    if name is None:
        conn.execute("DELETE FROM vault_meta WHERE key = 'unit_system'")
        return
    if name not in UNIT_SYSTEMS:
        raise ValueError(
            f"unknown unit system: {name!r} (known: {sorted(UNIT_SYSTEMS)})")
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES ('unit_system', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (name,))


def week_start(conn: sqlite3.Connection) -> int | None:
    """The intake-declared first weekday, Monday as 0, or ``None``."""
    value = _vault_meta_value(conn, "week_start")
    return int(value) if value is not None else None


def set_week_start(conn: sqlite3.Connection, weekday: int | None) -> None:
    """Declare (or clear) the intake-declared first weekday."""
    if weekday is None:
        conn.execute("DELETE FROM vault_meta WHERE key = 'week_start'")
        return
    if (isinstance(weekday, bool) or not isinstance(weekday, int)
            or not 0 <= weekday <= 6):
        raise ValueError(
            f"week_start must be an integer from 0 to 6 or None, got {weekday!r}"
        )
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES ('week_start', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (weekday,))


def first_sync_reach_days(conn: sqlite3.Connection) -> int | None:
    """The iOS first-sync reach in days, or ``None`` if undeclared."""
    value = _vault_meta_value(conn, "first_sync_reach_days")
    return int(value) if value is not None else None


def set_first_sync_reach_days(
    conn: sqlite3.Connection, days: int | None,
) -> None:
    """Declare (or clear) the iOS first-sync reach in days."""
    if days is None:
        conn.execute("DELETE FROM vault_meta WHERE key = 'first_sync_reach_days'")
        return
    if isinstance(days, bool) or not isinstance(days, int) or days < 0:
        raise ValueError(
            f"first_sync_reach_days must be a non-negative integer or None, "
            f"got {days!r}"
        )
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES ('first_sync_reach_days', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (days,))


def first_sync_records(conn: sqlite3.Connection) -> int | None:
    """The iOS first-sync record count, or ``None`` if undeclared."""
    value = _vault_meta_value(conn, "first_sync_records")
    return int(value) if value is not None else None


def set_first_sync_records(
    conn: sqlite3.Connection, count: int | None,
) -> None:
    """Declare (or clear) the iOS first-sync record count."""
    if count is None:
        conn.execute("DELETE FROM vault_meta WHERE key = 'first_sync_records'")
        return
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(
            f"first_sync_records must be a non-negative integer or None, "
            f"got {count!r}"
        )
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES ('first_sync_records', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (count,))


# #701: a fresh vault's first history load can still be arriving when the
# nightly compaction runs. Compaction then sets the watermark ahead of days the
# phone has not sent yet, and the receiver refuses those days' governed samples
# for good. While the hold is pending, run_compaction does nothing.
INITIAL_HISTORY_HOLD_DAYS = 14


def mark_initial_history_started(conn: sqlite3.Connection, now_iso: str) -> bool:
    """Record when a fresh vault's first history load began; True if written.

    Only a vault with zero ``records`` rows and no existing key gets the mark.
    A vault that already held history before this change never gets it, so its
    compaction behaves exactly as before. Caller owns the transaction.
    """
    if _vault_meta_value(conn, "initial_history_started_at") is not None:
        return False
    if conn.execute("SELECT 1 FROM records LIMIT 1").fetchone() is not None:
        return False
    conn.execute(
        "INSERT INTO vault_meta (key, value) "
        "VALUES ('initial_history_started_at', ?)", (now_iso,))
    return True


def set_initial_history_complete(conn: sqlite3.Connection, now_iso: str) -> None:
    """Mark the first history load complete. Idempotent: keeps the first value.

    Caller owns the transaction.
    """
    conn.execute(
        "INSERT INTO vault_meta (key, value) "
        "VALUES ('initial_history_complete', ?) "
        "ON CONFLICT(key) DO NOTHING", (now_iso,))


def initial_history_pending(conn: sqlite3.Connection, now: datetime) -> bool:
    """True while a started first history load is neither complete nor expired."""
    return initial_history_hold(conn, now) in HISTORY_HOLD_ACTIVE


# A client that still owes history types after the 14-day hold (a type it
# backs off from, retried about once a day, or a slow load) would otherwise see
# compaction freeze those days, and every non-allowlisted point it sends later
# for them is refused. While the client's latest report names such types, the
# hold continues -- but never past this many days from the hold's start, so a
# client that reports "waiting" forever cannot switch compaction off. Equal to
# the raw window: the vault never keeps a first load's transient raw rows
# longer than it keeps any day's.
INITIAL_HISTORY_HOLD_CEILING_DAYS = 30
# A report extends the hold only while it is this fresh. A client sends the
# report on every ingest batch and syncs at least daily while in use; four
# days covers a phone left off over a long weekend (Friday evening to Tuesday
# morning) with a day to spare. A client that reports once and then goes
# silent (revoked, uninstalled) falls back to the 14-day rule four days later.
HISTORY_WAITING_FRESH_DAYS = 4
HISTORY_HOLD_ACTIVE = frozenset({"held", "extended"})


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _hold_times(conn: sqlite3.Connection, now: datetime
                ) -> tuple[datetime, datetime, datetime | None] | None:
    """(now, the hold's start, the latest report) or None with no hold.

    A start dated after ``now`` (a skewed clock when it was written) is read
    as ``now``, so neither the 14-day rule nor the ceiling can reach further
    than their own length ahead of the server's clock. A start in the past is
    used as it is.
    """
    started = _vault_meta_value(conn, "initial_history_started_at")
    if started is None:
        return None
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    reported = _vault_meta_value(conn, "history_waiting_reported_at")
    return (now, min(_parse_utc(started), now),
            _parse_utc(reported) if reported is not None else None)


def clamp_future_hold_start(conn: sqlite3.Connection, now: datetime) -> bool:
    """Rewrite a hold start dated after ``now`` to ``now``; True if written.

    A start in the future can only come from a skewed server clock when it was
    written. Read as-is it would let the 14-day hold and the ceiling end later
    than their length after the clock is corrected, so the first writer that
    sees it brings it back to the server's now. A start in the past is never
    touched. Caller owns the transaction.
    """
    started = _vault_meta_value(conn, "initial_history_started_at")
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    if started is None or _parse_utc(started) <= now:
        return False
    conn.execute(
        "UPDATE vault_meta SET value = ? WHERE key = 'initial_history_started_at'",
        (now.astimezone(timezone.utc).isoformat(),))
    return True


def initial_history_hold(conn: sqlite3.Connection, now: datetime) -> str:
    """The state of this vault's first-history compaction hold at ``now``.

    ``none``: no hold was ever started (a vault that held history before the
    hold existed). ``complete``: the client said its history load is done.
    ``held``: inside the first ``INITIAL_HISTORY_HOLD_DAYS``. ``extended``:
    past them, with the latest report naming types waiting, that report under
    ``HISTORY_WAITING_FRESH_DAYS`` old, and inside
    ``INITIAL_HISTORY_HOLD_CEILING_DAYS``. ``lapsed``: past the hold with
    nothing reported waiting. ``stale``: past the hold, the latest report too
    old. ``ceiling_passed``: a fresh report at the ceiling. Only ``held`` and
    ``extended`` stop compaction; a hold that is no longer active never
    becomes active again.
    """
    times = _hold_times(conn, now)
    if times is None:
        return "none"
    if _vault_meta_value(conn, "initial_history_complete") is not None:
        return "complete"
    now, started, reported = times
    age = now - started
    if age < timedelta(days=INITIAL_HISTORY_HOLD_DAYS):
        return "held"
    if reported is None:
        return "lapsed"
    if now - reported >= timedelta(days=HISTORY_WAITING_FRESH_DAYS):
        return "stale"
    if age < timedelta(days=INITIAL_HISTORY_HOLD_CEILING_DAYS):
        return "extended"
    return "ceiling_passed"


def initial_history_hold_until(conn: sqlite3.Connection,
                               now: datetime) -> str | None:
    """When the hold ends if nothing changes; None when it is not active.

    Day 14 of the hold, or, while the latest report names types waiting, the
    later of day 14 and the earlier of the ceiling and the report's staleness
    deadline.
    """
    if initial_history_hold(conn, now) not in HISTORY_HOLD_ACTIVE:
        return None
    _now, started, reported = _hold_times(conn, now)
    until = started + timedelta(days=INITIAL_HISTORY_HOLD_DAYS)
    if reported is not None:
        until = max(until, min(
            started + timedelta(days=INITIAL_HISTORY_HOLD_CEILING_DAYS),
            reported + timedelta(days=HISTORY_WAITING_FRESH_DAYS)))
    return until.isoformat(timespec="seconds")


def record_history_waiting(conn: sqlite3.Connection, now: datetime,
                           waiting: bool) -> str:
    """Record a client's report that history types are (or are not) waiting.

    Only an ACTIVE hold takes the report: a vault with no hold, a completed
    load, a lapsed or stale hold or one past its ceiling is left exactly as it
    was, so a report can never start or revive a hold, or lengthen one past
    the ceiling. ``waiting`` True stamps the report with the server's time,
    which keeps the hold going past ``INITIAL_HISTORY_HOLD_DAYS`` for as long
    as reports keep arriving fresh (up to the ceiling); False withdraws it,
    and the plain 14-day rule applies again. Returns the hold state after the
    report. Caller owns the transaction.
    """
    state = initial_history_hold(conn, now)
    if state not in HISTORY_HOLD_ACTIVE:
        return state
    if waiting:
        conn.execute(
            "INSERT INTO vault_meta (key, value) "
            "VALUES ('history_waiting_reported_at', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (now.astimezone(timezone.utc).isoformat(timespec="seconds"),))
    else:
        conn.execute(
            "DELETE FROM vault_meta WHERE key = 'history_waiting_reported_at'")
    return initial_history_hold(conn, now)


def _vault_meta_value(conn: sqlite3.Connection, key: str) -> str | None:
    """One vault_meta value, or None when unset OR when the table does not exist.

    A vault written before vault_meta existed, or any vault opened read-only
    before its first writable initialisation, has no vault_meta table at all.
    Such a vault has no settings by construction, and the legacy defaults
    apply; raising here would take every arbitration read down with it
    (measured 2026-09-03 on the reference snapshot).
    """
    try:
        row = conn.execute(
            "SELECT value FROM vault_meta WHERE key = ?", (key,)).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise
    return row[0] if row else None


def workout_source_arbitration_from(conn: sqlite3.Connection) -> str | None:
    """The vault's declared workout-arbitration start date, or ``None``."""
    row = _vault_meta_value(conn, "workout_source_arbitration_from")
    return row


def set_workout_source_arbitration_from(
    conn: sqlite3.Connection, through: str | None,
) -> None:
    """Declare (or clear) the vault's workout-arbitration start date."""
    if through is None:
        conn.execute(
            "DELETE FROM vault_meta WHERE key = 'workout_source_arbitration_from'"
        )
        return
    try:
        parsed = date.fromisoformat(through)
    except (TypeError, ValueError):
        raise ValueError(
            "workout_source_arbitration_from must be an ISO local date "
            "(YYYY-MM-DD)"
        ) from None
    if parsed.isoformat() != through:
        raise ValueError(
            "workout_source_arbitration_from must be an ISO local date "
            "(YYYY-MM-DD)"
        )
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES "
        "('workout_source_arbitration_from', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (through,))


def block_qualify_hr_max(conn: sqlite3.Connection) -> float | None:
    """The vault's declared qualifying-block HR ceiling, or ``None``."""
    row = _vault_meta_value(conn, "block_qualify_hr_max")
    return float(row) if row is not None else None


def set_block_qualify_hr_max(
    conn: sqlite3.Connection, ceiling: float | None, *,
    effective_from: date | str | None = None,
) -> None:
    """Declare (or clear) the vault's qualifying-block HR ceiling.

    Without ``effective_from`` and without a dated history (below) this is
    the one undated value, read for every day, exactly as it always was.

    Downstream #683: once a vault has a dated history, the undated value no
    longer decides any day on or after the history's first ``from``, so
    rewriting it would change nothing the user sees while appearing to
    succeed. Changing the line is then a NEW DATED ENTRY: pass
    ``effective_from`` (a local date) and the value is appended to the history
    from that day on (``None`` appends a "no dated line" entry, so the undated
    value applies again from that day). Days before it keep the line they
    were graded at. A date on or before the last entry's ``from`` is refused:
    that would rewrite a stretch already graded, which is a correction to
    make explicitly with ``set_block_qualify_hr_max_history``. Without
    ``effective_from``, a vault with a history refuses the call rather than
    silently changing nothing. With ``effective_from`` and no history yet, the
    history is created with that one entry and the undated value is left as
    it is, so every earlier day keeps its line.
    """
    if effective_from is not None:
        start = _checked_history([{"from": effective_from if isinstance(
            effective_from, str) else effective_from.isoformat(),
            "bpm": ceiling}])[0][0]
        existing = block_qualify_hr_max_history(conn)
        entries = list(existing or ())
        if entries and start <= entries[-1][0]:
            raise ValueError(
                "a new block line takes effect after the last dated entry "
                f"({entries[-1][0].isoformat()}); rewriting a graded stretch is "
                "an explicit set_block_qualify_hr_max_history correction")
        entries.append((start, None if ceiling is None else _checked_ceiling(ceiling)))
        set_block_qualify_hr_max_history(conn, entries)
        return
    if _vault_meta_value(conn, BLOCK_QUALIFY_HR_MAX_HISTORY_KEY) is not None:
        raise ValueError(
            "this vault grades blocks by a dated block-line history: changing "
            "the line is a new entry effective from a stated day "
            "(set_block_qualify_hr_max(conn, bpm, effective_from=...)); the "
            "undated value would decide no day on or after the first entry")
    if ceiling is None:
        conn.execute("DELETE FROM vault_meta WHERE key = 'block_qualify_hr_max'")
        return
    ceiling = _checked_ceiling(ceiling)
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES ('block_qualify_hr_max', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (str(ceiling),))


# Downstream #683: a grading rule is read as of the graded day. The ceiling
# above is ONE value for every date; a plan that changed its block line has a
# dated history instead, stored under this key as a JSON step function
# ``[{"from": "YYYY-MM-DD", "bpm": <float>}, ...]``, strictly increasing in
# ``from``. Each value is in force from its ``from`` (a local date, inclusive)
# up to the day before the next entry's; the last one is open-ended. A day
# before the first ``from`` is NOT covered: it reads the undated ceiling above
# (or the engine default), never "no ceiling". An entry whose ``bpm`` is
# ``null`` is an explicit "no dated line from this day": its days read the
# undated ceiling exactly as days before the first entry do, which is how a
# plan with a gap between two dated lines is written down (``from`` alone
# cannot end a stretch). An absent key is today's behaviour exactly. The
# consumer supplies the values; the engine holds none.
BLOCK_QUALIFY_HR_MAX_HISTORY_KEY = "block_qualify_hr_max_history"


class BlockLineHistoryInvalid(ValueError):
    """The stored block-line history does not validate (downstream #683).

    Raised on READ. Grading every day at the undated ceiling instead would
    re-grade the past silently, so a grader must not catch this and fall
    back: it states that blocks cannot be graded. Everything that does not
    depend on the line (``analysis.longest_block_minutes``) never reads it.
    """


_INVALID_HISTORY_LOGGED: set[str] = set()


def _checked_ceiling(value) -> float:
    try:
        ceiling = float(value)
    except (TypeError, ValueError):
        raise ValueError("block_qualify_hr_max must be a finite number") from None
    if not math.isfinite(ceiling) or ceiling <= 0 or ceiling >= 300:
        raise ValueError("block_qualify_hr_max must be a finite bpm ceiling")
    return ceiling


def _checked_history(entries) -> tuple[tuple[date, float | None], ...]:
    """Validate a block-line history; refuse rather than guess (downstream #683)."""
    if isinstance(entries, (str, bytes, dict)) or not isinstance(entries, Iterable):
        raise ValueError("block_qualify_hr_max_history must be a list of entries")
    out: list[tuple[date, float]] = []
    for entry in entries:
        if isinstance(entry, dict):
            if set(entry) != {"from", "bpm"}:
                raise ValueError(
                    "a block_qualify_hr_max_history entry holds exactly "
                    "'from' and 'bpm'")
            start, bpm = entry["from"], entry["bpm"]
        else:
            try:
                start, bpm = entry
            except (TypeError, ValueError):
                raise ValueError(
                    "a block_qualify_hr_max_history entry is (from, bpm)") from None
        if isinstance(start, datetime) or not isinstance(start, (date, str)):
            raise ValueError("a block_qualify_hr_max_history 'from' is a local date")
        if isinstance(start, str):
            try:
                parsed = date.fromisoformat(start)
            except ValueError:
                parsed = None
            if parsed is None or parsed.isoformat() != start:
                raise ValueError(
                    "a block_qualify_hr_max_history 'from' is an ISO local date "
                    "(YYYY-MM-DD)")
            start = parsed
        if isinstance(bpm, bool):
            raise ValueError("block_qualify_hr_max must be a finite number")
        out.append((start, None if bpm is None else _checked_ceiling(bpm)))
    if not out:
        raise ValueError("block_qualify_hr_max_history needs at least one entry; "
                         "clear it with None")
    for (earlier, _), (later, _) in zip(out, out[1:]):
        if later <= earlier:
            raise ValueError(
                "block_qualify_hr_max_history 'from' dates must strictly increase "
                f"({earlier.isoformat()} then {later.isoformat()})")
    return tuple(out)


def block_qualify_hr_max_history(
    conn: sqlite3.Connection,
) -> tuple[tuple[date, float | None], ...] | None:
    """The vault's dated block-line history as ``((from, bpm), ...)``, or ``None``.

    ``None`` means none is declared; a ``bpm`` of ``None`` is a "no dated
    line" entry. A stored value that does not validate raises
    ``BlockLineHistoryInvalid`` (a ``ValueError``): grading every day at the
    undated ceiling instead would re-grade the past silently. The first such
    read in a process is logged at ERROR with the vault key, never the
    stored contents.
    """
    raw = _vault_meta_value(conn, BLOCK_QUALIFY_HR_MAX_HISTORY_KEY)
    if raw is None:
        return None
    try:
        return _checked_history(json.loads(raw))
    except ValueError as exc:
        reason = ("is not JSON" if isinstance(exc, json.JSONDecodeError)
                  else str(exc))
        if BLOCK_QUALIFY_HR_MAX_HISTORY_KEY not in _INVALID_HISTORY_LOGGED:
            _INVALID_HISTORY_LOGGED.add(BLOCK_QUALIFY_HR_MAX_HISTORY_KEY)
            _log.error(
                "vault_meta %r fails validation; blocks cannot be graded "
                "until it is corrected (%s)",
                BLOCK_QUALIFY_HR_MAX_HISTORY_KEY,
                type(exc).__name__)
        raise BlockLineHistoryInvalid(
            f"stored {BLOCK_QUALIFY_HR_MAX_HISTORY_KEY} is invalid: {reason}"
        ) from None


def set_block_qualify_hr_max_history(conn: sqlite3.Connection, entries) -> None:
    """Declare (or, with ``None``, clear) the dated block-line history.

    ``entries`` is an iterable of ``{"from": "YYYY-MM-DD", "bpm": n}`` dicts or
    ``(from, bpm)`` pairs, ``from`` strictly increasing; ``bpm`` ``None``
    states that no dated line is in force from that day. This is the one
    writer of the key, and it validates: a value it would refuse is never
    stored by the engine. The undated ceiling
    (``set_block_qualify_hr_max``) is left as it is: it still answers an
    undated read and every day before the first ``from``.
    """
    if entries is None:
        conn.execute("DELETE FROM vault_meta WHERE key = ?",
                     (BLOCK_QUALIFY_HR_MAX_HISTORY_KEY,))
        return
    history = _checked_history(entries)
    value = json.dumps([{"from": start.isoformat(), "bpm": bpm}
                        for start, bpm in history], separators=(",", ":"))
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (BLOCK_QUALIFY_HR_MAX_HISTORY_KEY, value))


def _carry_block_line_history(conn: sqlite3.Connection, raw: str) -> None:
    """Carry a block-line history into a rebuilt vault (downstream #683).

    A valid history goes through the validating writer. A stored one that
    already fails validation is carried byte for byte and logged: a rebuild
    must neither fail on a setting it only carries nor repair it into a
    different grading (dropping it would grade every day at the undated
    value). The rebuilt vault refuses to grade, exactly as the old one did.
    """
    try:
        entries = json.loads(raw)
        _checked_history(entries)
    except ValueError:
        _log.error("vault_meta %r fails validation; the rebuild carries it "
                   "unchanged and blocks stay ungraded until it is corrected",
                   BLOCK_QUALIFY_HR_MAX_HISTORY_KEY)
        conn.execute(
            "INSERT INTO vault_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (BLOCK_QUALIFY_HR_MAX_HISTORY_KEY, raw))
        return
    set_block_qualify_hr_max_history(conn, entries)


def date_of_birth(conn: sqlite3.Connection) -> date | None:
    """The vault's declared birth date, or ``None`` if it has not been stated.

    Read by the zone arithmetic only. Never log or return it in a response.
    """
    value = _vault_meta_value(conn, "date_of_birth")
    return date.fromisoformat(value) if value is not None else None


def set_date_of_birth(conn: sqlite3.Connection, value: date | None) -> None:
    """Declare (or clear) the vault's birth date. Caller owns the transaction.

    Refused, and nothing written, unless the date is not in the future relative
    to the vault's own local today and gives an age from 10 to 100 (see
    :func:`hr_zones.check_date_of_birth`). The refusal message names the rule,
    never the value.
    """
    if value is None:
        conn.execute("DELETE FROM vault_meta WHERE key = 'date_of_birth'")
        return
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("date of birth must be a date or None")
    hr_zones.check_date_of_birth(value, on=local_today(conn))
    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES ('date_of_birth', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (value.isoformat(),))


def units(conn: sqlite3.Connection) -> dict[str, str] | None:
    """Concrete unit names for this vault, or None if undeclared.

    A copy, so a caller cannot mutate the shared vocabulary.
    """
    name = unit_system(conn)
    return dict(UNIT_SYSTEMS[name]) if name else None


def uncompacted_violations(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return non-allowlisted raw rows that are behind the compaction watermark."""
    through = compacted_through(conn)
    if through is None:
        return []
    placeholders = ",".join("?" * len(VAULT_RAW_SERIES))
    return conn.execute(
        "SELECT * FROM records "
        f"WHERE metric NOT IN ({placeholders}) AND local_date <= ? "
        "ORDER BY local_date, metric, id",
        (*sorted(VAULT_RAW_SERIES), through),
    ).fetchall()


def compaction_status(conn: sqlite3.Connection) -> dict[str, Any]:
    """Report whether this vault has ever compacted and whether it is clean.

    ``uncompacted_violations`` cannot distinguish an unset watermark from a
    clean vault: without a watermark there is no boundary against which to
    compare. This status keeps that distinction explicit and counts both the
    complete non-allowlisted raw tail and the portion behind an existing
    watermark. An undeclared database is reported as a state rather than being
    treated as a failed vault check.
    """
    declared = is_vault(conn)
    try:
        through = compacted_through(conn)
    except sqlite3.Error:
        # A plain snapshot may predate vault_meta entirely. It is still useful
        # to report its raw-row evidence, but it is not a declared vault.
        through = None
    placeholders = ",".join("?" * len(VAULT_RAW_SERIES))
    allowlist = tuple(sorted(VAULT_RAW_SERIES))
    total = conn.execute(
        "SELECT COUNT(*) FROM records "
        f"WHERE metric NOT IN ({placeholders})",
        allowlist,
    ).fetchone()[0]
    behind = 0
    if through is not None:
        behind = conn.execute(
            "SELECT COUNT(*) FROM records "
            f"WHERE metric NOT IN ({placeholders}) AND local_date <= ?",
            (*allowlist, through),
        ).fetchone()[0]

    if not declared:
        status = "not_a_declared_vault"
    elif through is None:
        status = "never_compacted"
    elif behind:
        status = "compacted_violated"
    else:
        status = "compacted_clean"

    return {
        "status": status,
        "is_declared_vault": declared,
        "watermark_exists": through is not None,
        "compacted_through": through,
        "non_allowlisted_raw_total": total,
        "non_allowlisted_raw_behind_watermark": behind,
    }


COMPACTION_CHUNK = 10_000

# D1 (consumer #37, 2026-09-25): the raw window is 30 days, measured back from
# the last sync, until the HealthKit-direct deletion lag has been measured. It
# must clear three things, all relative to the last sync: the receiver's D19
# re-pull window (`receiver.DAILY_TOTAL_REPULL_WINDOW_DAYS`, 15 -- inside it a
# compacted day would be re-pulled every day), late arrival (11.3 days maximum,
# HAE era), and the deletion lag (unmeasured; `hk_deletions.sample_local_date`
# measures it). Tighten only from measured data.
COMPACTION_WINDOW_DAYS = 30
# The floor the code itself imposes: one day past the re-pull window. The
# receiver's value is environment-tunable, so `run_compaction` also refuses a
# window at or under the live value; this is the default-configuration floor.
COMPACTION_MIN_WINDOW_DAYS = 16


def compacted_sample_key(hk_uuid: str) -> int:
    """64-bit key under which ``compacted_samples`` remembers one HealthKit UUID.

    BLAKE2b rather than a slice of the UUID: a v4 UUID carries fixed version
    bits, and nothing guarantees every writer's UUIDs are v4 at all.
    """
    digest = hashlib.blake2b(hk_uuid.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


def _unix_day(local_date: str) -> int:
    return (date.fromisoformat(local_date[:10]) - date(1970, 1, 1)).days


def _compacted_metric_id(conn: sqlite3.Connection, metric: str,
                         cache: dict[str, int]) -> int:
    if metric not in cache:
        conn.execute(
            "INSERT OR IGNORE INTO compacted_sample_metrics (metric) VALUES (?)",
            (metric,))
        cache[metric] = conn.execute(
            "SELECT id FROM compacted_sample_metrics WHERE metric = ?",
            (metric,)).fetchone()[0]
    return cache[metric]


def compacted_sample(conn: sqlite3.Connection,
                     hk_uuid: str) -> dict[str, str] | None:
    """The day and metric of a HealthKit sample that compaction removed.

    None when this vault never compacted a sample with that UUID -- which is
    also the answer for a UUID it never held at all. The receiver uses this to
    date a deletion whose `records` row is already gone (engine #28).
    """
    if not db.has_table(conn, "compacted_samples"):
        return None
    row = conn.execute(
        "SELECT s.local_day, m.metric FROM compacted_samples s "
        "JOIN compacted_sample_metrics m ON m.id = s.metric_id "
        "WHERE s.uuid_key = ?",
        (compacted_sample_key(hk_uuid),)).fetchone()
    if row is None:
        return None
    day = (date(1970, 1, 1) + timedelta(days=row[0])).isoformat()
    return {"local_date": day, "metric": row[1]}


def frozen_through(conn: sqlite3.Connection) -> str | None:
    """The watermark behind which non-allowlisted daily rows are FROZEN.

    D3 (consumer #37, 2026-09-25): once `compact()` has removed a
    non-allowlisted series' raw rows for a day, that day's `daily_metrics` row
    is a copy the engine can no longer rebuild. Nothing may delete or rewrite
    it from `records` -- `_recompute_core` and `rebuild_metric_source_months`
    skip such pairs and log them. None on anything that is not a declared,
    compacted vault, where nothing is frozen.
    """
    if not is_vault(conn):
        return None
    try:
        return compacted_through(conn)
    except sqlite3.Error:
        return None


def is_frozen(metric: str, day: str, through: str | None) -> bool:
    """Whether (metric, day) is a frozen pair under watermark ``through``."""
    return (through is not None and metric not in VAULT_RAW_SERIES
            and day[:10] <= through)


def compact(conn: sqlite3.Connection, *, through: str) -> dict[str, int]:
    """Delete transient raw rows through ``through`` and advance the watermark.

    Rows are deleted in short transactions because the database uses SQLite's
    DELETE journal mode. A repeated or older compaction is a logged no-op; the
    watermark is monotonic and only moves after all selected rows are gone.

    Each deleted row that carries a HealthKit UUID is remembered in
    ``compacted_samples`` (day and metric only) in the same transaction as its
    DELETE, so a later HealthKit deletion of it can still be dated.

    This frees no disk space by itself: the pages go to SQLite's freelist.
    `run_compaction` is the driver, and it VACUUMs (D4).
    """
    if not is_vault(conn):
        raise ValueError("compaction requires a declared vault")

    previous = compacted_through(conn)
    if previous is not None and through <= previous:
        db.log_ingest(
            conn, "vault", "compact", 0, 0,
            f"through={through} watermark={previous} deleted=none",
        )
        return {}

    if not db.has_table(conn, "compacted_samples"):
        # A vault migrated before engine #28 lacks the table; schema.sql is
        # the one declaration of it, so migrate rather than repeat the DDL.
        db.init_db(conn)
        conn.commit()

    placeholders = ",".join("?" * len(VAULT_RAW_SERIES))
    params = (*sorted(VAULT_RAW_SERIES), through)
    deleted: dict[str, int] = {}
    metric_ids: dict[str, int] = {}
    remembered_total = 0
    while True:
        rows = conn.execute(
            "SELECT id, metric, local_date, hk_uuid FROM records "
            f"WHERE metric NOT IN ({placeholders}) AND local_date <= ? "
            "ORDER BY id LIMIT ?",
            (*params, COMPACTION_CHUNK),
        ).fetchall()
        if not rows:
            break
        remembered = [
            (compacted_sample_key(row["hk_uuid"]),
             _unix_day(row["local_date"]),
             _compacted_metric_id(conn, row["metric"], metric_ids))
            for row in rows if row["hk_uuid"]
        ]
        if remembered:
            conn.executemany(
                "INSERT OR REPLACE INTO compacted_samples "
                "(uuid_key, local_day, metric_id) VALUES (?, ?, ?)",
                remembered)
            remembered_total += len(remembered)
        conn.executemany("DELETE FROM records WHERE id = ?",
                         [(row["id"],) for row in rows])
        for row in rows:
            deleted[row["metric"]] = deleted.get(row["metric"], 0) + 1
        conn.commit()

    conn.execute(
        "INSERT INTO vault_meta (key, value) VALUES ('compacted_through', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value "
        "WHERE vault_meta.value < excluded.value",
        (through,),
    )
    total = sum(deleted.values())
    detail = "through=" + through + " " + (
        " ".join(f"{metric}={n}" for metric, n in sorted(deleted.items()))
        if deleted else "deleted=none"
    ) + f" remembered_uuids={remembered_total}"
    db.log_ingest(conn, "vault", "compact", total, total, detail)
    conn.commit()
    return deleted


def last_sync_date(conn: sqlite3.Connection, *,
                   today: str | None = None) -> str | None:
    """The latest local date a device-origin raw row describes, capped at today.

    D1 measures the compaction window from the LAST SYNC, not from today, so a
    user who stops syncing for a fortnight does not have the unsynced days'
    late samples compacted out from under them. Future-dated samples (a skewed
    clock) are capped at ``today`` so they cannot drag the watermark forward.
    """
    origins = sorted(D3_GOVERNED_ORIGINS)
    row = conn.execute(
        "SELECT MAX(local_date) FROM records WHERE origin IN ("
        + ",".join("?" * len(origins)) + ")",
        origins).fetchone()
    latest = row[0] if row else None
    if latest is None:
        return None
    cap = today or date.today().isoformat()
    return min(latest[:10], cap)


def run_compaction(
    db_path: str | Path,
    *,
    window_days: int = COMPACTION_WINDOW_DAYS,
    through: str | None = None,
    vacuum: bool = True,
    dry_run: bool = False,
    today: str | None = None,
    repull_window_days: int | None = None,
) -> dict[str, Any]:
    """The compaction job: compact to (last sync - window), then VACUUM.

    D4 (consumer #37): VACUUM runs with every compaction. Without it compaction
    returns no bytes to the disk at all -- the pages go to SQLite's freelist
    and are reused, which caps growth but never shrinks the file.
    `auto_vacuum=INCREMENTAL` was rejected for its per-transaction cost.

    ``through`` overrides the computed watermark (for a measured test); the
    window is still checked against the re-pull floor. ``dry_run`` reports what
    would be deleted without writing. VACUUM needs exclusive access, so the
    caller holds the vault's write lease around this call.
    """
    floor = max(COMPACTION_MIN_WINDOW_DAYS, (repull_window_days or 0) + 1)
    path = Path(db_path)
    started = time.monotonic()
    conn = db.connect(path, read_only=dry_run)
    try:
        # #701: a fresh vault's first history load is still arriving. Skip
        # before any write, so the watermark cannot move past days not yet sent.
        now = datetime.now(timezone.utc)
        if not dry_run and clamp_future_hold_start(conn, now):
            conn.commit()
        hold = initial_history_hold(conn, now)
        if hold in HISTORY_HOLD_ACTIVE:
            skipped = {"status": "skipped", "reason": "initial_history_pending",
                       "initial_history_started_at": _vault_meta_value(
                           conn, "initial_history_started_at"),
                       "compacted_through": None, "deleted": {},
                       "vacuumed": False}
            if hold == "extended":
                # Only an extension adds a key: a plain hold's report is as
                # it was.
                skipped["history_hold"] = "extended"
            return skipped
        if not dry_run:
            db.init_db(conn)
            conn.commit()
        if not is_vault(conn):
            raise ValueError("compaction requires a declared vault")
        hold_ended = hold if hold in ("ceiling_passed", "stale") else None
        if hold_ended and not dry_run:
            # A report still stood when the ceiling came, or the latest one
            # went stale: compaction proceeds by the ordinary rule. Logged
            # once (the report is withdrawn, so the hold reads as lapsed from
            # here on), with the hold's start and the rule's length only.
            limit = (f"ceiling_days={INITIAL_HISTORY_HOLD_CEILING_DAYS}"
                     if hold_ended == "ceiling_passed"
                     else f"fresh_days={HISTORY_WAITING_FRESH_DAYS}")
            conn.execute("DELETE FROM vault_meta "
                         "WHERE key = 'history_waiting_reported_at'")
            db.log_ingest(
                conn, "vault", "history_hold", 0, 0,
                f"{hold_ended} started_at="
                f"{_vault_meta_value(conn, 'initial_history_started_at')} "
                f"{limit}")
            conn.commit()
        synced = last_sync_date(conn, today=today)
        if through is None:
            if window_days < floor:
                raise ValueError(
                    f"compaction window {window_days} days is under the floor of "
                    f"{floor}: the D19 re-pull window would re-pull compacted days "
                    "every day (engine #28)")
            if synced is None:
                return {"status": "no_raw_rows", "compacted_through": None,
                        "deleted": {}, "vacuumed": False}
            through = (date.fromisoformat(synced)
                       - timedelta(days=window_days)).isoformat()
        elif synced is not None:
            lag = (date.fromisoformat(synced) - date.fromisoformat(through)).days
            if lag < floor:
                raise ValueError(
                    f"through={through} leaves {lag} days behind the last sync "
                    f"({synced}); the floor is {floor} (engine #28)")
        before = compaction_status(conn)
        report: dict[str, Any] = {
            "last_sync": synced, "window_days": window_days,
            "through": through, "previous": before["compacted_through"],
            "dry_run": dry_run,
        }
        if hold_ended:
            report["history_hold"] = hold_ended
        if dry_run:
            placeholders = ",".join("?" * len(VAULT_RAW_SERIES))
            report["would_delete"] = conn.execute(
                "SELECT COUNT(*) FROM records "
                f"WHERE metric NOT IN ({placeholders}) AND local_date <= ?",
                (*sorted(VAULT_RAW_SERIES), through)).fetchone()[0]
            report["status"] = "dry_run"
            return report
        bytes_before = path.stat().st_size
        t = time.monotonic()
        deleted = compact(conn, through=through)
        report["deleted"] = deleted
        report["deleted_total"] = sum(deleted.values())
        report["compact_seconds"] = round(time.monotonic() - t, 1)
        report["vacuumed"] = False
        if vacuum:
            conn.commit()
            t = time.monotonic()
            conn.execute("VACUUM")
            report["vacuumed"] = True
            report["vacuum_seconds"] = round(time.monotonic() - t, 1)
            db.log_ingest(conn, "vault", "vacuum", 0, 0,
                          f"after compact through={through} "
                          f"seconds={report['vacuum_seconds']}")
            conn.commit()
        report["bytes_before"] = bytes_before
        report["bytes_after"] = path.stat().st_size
        report["status"] = compaction_status(conn)["status"]
        report["seconds"] = round(time.monotonic() - started, 1)
        return report
    finally:
        conn.close()


def raw_series_available(metric: str) -> bool:
    """Whether sample-level rows for ``metric`` exist in a D3 vault at all."""
    return metric in VAULT_RAW_SERIES


def _sample_width_seconds(start_utc: str, end_utc: str) -> int | None:
    """Return one stored interval's rounded width, or None when unusable."""
    try:
        start = datetime.fromisoformat(start_utc.replace("Z", "+00:00"))
        end = datetime.fromisoformat(end_utc.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return None
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    width = int(round((end - start).total_seconds()))
    return width if width > 0 else None


def _recorded_resolution_seconds(
    conn: sqlite3.Connection, metric: str,
) -> int | None:
    """Infer one metric's resolution from repeated recent stored widths.

    The smallest width with at least ``RESOLUTION_MIN_REPEAT`` observations is
    selected. Thus a mixture of fine samples and a few coarse samples remains
    visibly fine; averaging the mixture would invent a width no row has.
    Returning None is intentional when there is not enough repeated evidence.
    """
    counts: Counter[int] = Counter()
    rows = conn.execute(
        # Bound the window over USABLE intervals: a zero-width sample says
        # nothing about resolution, and a run of them at the head of the
        # table must not hide the valid widths beneath (found at review on
        # the dev snapshot, whose newest 10,000 step rows are all zero-width).
        "SELECT start_utc, end_utc FROM records "
        "WHERE metric = ? AND end_utc > start_utc "
        "ORDER BY id DESC LIMIT ?",
        (metric, RESOLUTION_SAMPLE_LIMIT),
    )
    for row in rows:
        width = _sample_width_seconds(row[0], row[1])
        if width is not None:
            counts[width] += 1
    candidates = [
        width for width, count in counts.items()
        if count >= RESOLUTION_MIN_REPEAT
    ]
    return min(candidates) if candidates else None


def mark_receiver_resolutions(
    conn: sqlite3.Connection,
    mapped_metrics: Iterable[str] | None = None,
) -> dict[str, int]:
    """Record resolutions measured from a receiver-built vault's raw rows.

    ``build_vault`` writes the same two metadata keys while it knows its own
    copy operation. Receiver databases have no such operation, so ``init_db``
    calls this once after schema migration. On an ingest batch,
    ``mapped_metrics`` identifies the mapped series that received rows; those
    series may refine an existing mark, but only toward finer measured data.
    A metric without enough evidence is omitted rather than assigned the
    current build bucket width.

    A D3-built vault is never measured. Its bucketed rows span the samples
    they aggregate (``MIN(start_utc)``..``MAX(end_utc)``), so a bucket holding
    one short sample measures as that sample: the newest step_count rows of a
    300 s build measure 2-5 s, and measuring them marked the vault as sample
    resolution and let a 300 s vault publish a figure (health_advisor#332).
    Only ``build_vault`` can declare a built vault's resolution. A built vault
    without that declaration predates it and stays unknown, and live batches
    cannot refine a declaration either, because they do not make the vault's
    older bucketed rows any finer. The remedy for either is a rebuild.
    """
    if is_vault(conn):
        return {}
    encoded_buckets = _vault_meta_value(conn, VAULT_META_BUCKET_SECONDS)
    encoded_raw = _vault_meta_value(conn, VAULT_META_RAW_SERIES)
    if encoded_buckets is None and encoded_raw is None:
        buckets: dict[str, int] = {}
        raw_series: list[str] = []
    else:
        try:
            buckets = json.loads(encoded_buckets or "{}")
            raw_series = json.loads(encoded_raw or "[]")
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        if not isinstance(buckets, dict) or not isinstance(raw_series, list):
            return {}
        if not all(isinstance(item, str) for item in raw_series):
            return {}

    known = set(buckets) | set(raw_series)
    candidates = set(VAULT_BUCKET_SECONDS)
    if mapped_metrics is not None:
        candidates = candidates & set(mapped_metrics)
    added: dict[str, int] = {}
    changed = False
    for metric in sorted(candidates):
        # Opening a database only establishes an absent mark. A batch carrying
        # this metric is the new evidence that permits an existing mark to
        # refine; this keeps build_vault's declaration independent.
        if metric in known and mapped_metrics is None:
            continue
        # A series already marked as sample resolution (raw_series) has no
        # finer mark to refine toward: the measurement below could only be
        # discarded (resolution >= 0). Skip it. It reads the metric's whole
        # history under the ingest's write lock, over half a second per step
        # or distance batch on a multi-million-row vault (downstream #734).
        if metric in known and metric in raw_series:
            continue
        resolution = _recorded_resolution_seconds(conn, metric)
        if resolution is None:
            continue
        if metric not in known:
            added[metric] = resolution
            changed = True
            if resolution < VAULT_BUCKET_SECONDS[metric]:
                raw_series.append(metric)
            else:
                buckets[metric] = resolution
            continue

        if metric in raw_series:
            current = 0
        else:
            current = buckets.get(metric)
            if (isinstance(current, bool) or not isinstance(current, int)
                    or current <= 0):
                continue
        if resolution >= current:
            continue
        added[metric] = resolution
        changed = True
        if metric in buckets:
            del buckets[metric]
        if metric not in raw_series:
            raw_series.append(metric)

    if not changed:
        return {}

    # Match build_vault's raw-series declaration for non-bucketed dependencies.
    raw_series.extend(
        metric for metric in sorted(VAULT_RAW_SERIES - set(VAULT_BUCKET_SECONDS))
        if metric not in raw_series
    )
    raw_series = sorted(set(raw_series))
    conn.executemany(
        "INSERT INTO vault_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        [
            (VAULT_META_BUCKET_SECONDS, json.dumps(
                buckets, sort_keys=True, separators=(",", ":"))),
            (VAULT_META_RAW_SERIES, json.dumps(
                raw_series, separators=(",", ":"))),
        ],
    )
    return added


def raw_resolution_seconds(
    metric: str | sqlite3.Connection | None = None,
    maybe_metric: str | None = None,
    *,
    conn: sqlite3.Connection | None = None,
) -> int | None:
    """The finest resolution a vault holds for ``metric``.

    Pass a vault connection to ask about that particular file. ``0`` means
    sample resolution; a positive value is the stored bucket width. A vault
    without build metadata returns ``None`` because its resolution is unknown
    and must not be assumed to match today's ``VAULT_BUCKET_SECONDS``.

    The connection is optional for compatibility with callers that only need
    the current build plan. That legacy form falls back to the module map; it
    does not make a claim about an existing vault. ``raw_resolution_seconds``
    also accepts ``(conn, metric)`` for consumers that naturally put the vault
    first.
    """
    if isinstance(metric, sqlite3.Connection):
        if conn is not None or maybe_metric is None:
            raise TypeError("pass either (conn, metric) or metric, conn=conn")
        conn, metric = metric, maybe_metric
    elif maybe_metric is not None:
        raise TypeError("pass either (conn, metric) or metric, conn=conn")
    if metric is None:
        raise TypeError("metric is required")

    if conn is None:
        # This is the build plan, not a statement about an existing vault.
        return VAULT_BUCKET_SECONDS.get(metric, 0)

    encoded_buckets = _vault_meta_value(conn, VAULT_META_BUCKET_SECONDS)
    encoded_raw = _vault_meta_value(conn, VAULT_META_RAW_SERIES)
    if encoded_buckets is None or encoded_raw is None:
        return None
    try:
        buckets = json.loads(encoded_buckets)
        raw_series = json.loads(encoded_raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(buckets, dict) or not isinstance(raw_series, list):
        return None
    if not all(isinstance(item, str) for item in raw_series):
        return None
    if metric in buckets:
        seconds = buckets[metric]
        if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
            return None
        return seconds
    if metric in raw_series:
        return 0
    return None


def resolution_refusal(
    conn: sqlite3.Connection,
    metric: str,
    required_seconds: int,
    *,
    needed_for: str,
) -> dict | None:
    """Return a status answer when a computation cannot trust resolution.

    ``None`` means the stored resolution is known and fine. The returned
    dictionaries are deliberately answers, not exceptions or empty results:
    a coarse or unmarked vault must not produce a plausible number.
    """
    if required_seconds <= 0:
        raise ValueError("required_seconds must be positive")
    stored = raw_resolution_seconds(conn, metric)
    if stored is None:
        return {
            "status": "unavailable",
            "metric": metric,
            "needed_for": needed_for,
            "reason": "resolution_unknown",
            "detail": (
                f"{metric!r} has no recorded build resolution; {needed_for} "
                "declines rather than assume the vault is fine"
            ),
        }
    if stored > required_seconds:
        return {
            "status": "unavailable",
            "metric": metric,
            "needed_for": needed_for,
            "reason": "resolution_too_coarse",
            "detail": (
                f"{metric!r} is stored at {stored} s, but {needed_for} "
                f"requires {required_seconds} s or finer"
            ),
        }
    return None


def raw_unavailable(metric: str, *, needed_for: str) -> dict:
    """The answer a raw-dependent computation gives for a non-allowlisted series.

    Not an error and not an empty result. ``readiness`` returning
    ``establishing_baseline`` and ``coverage`` returning ``stale`` are answers;
    this joins that vocabulary. The distinction matters more here than anywhere:
    an empty series that actually means "these samples are not in this vault"
    reads as "you did not do that", which is how the VO2max ingest defect stayed
    invisible for weeks.
    """
    return {
        "status": "unavailable",
        "metric": metric,
        "needed_for": needed_for,
        "reason": "raw_series_not_in_vault",
        "detail": (
            f"{metric!r} has no sample-level rows here: the vault ships raw "
            f"samples only for the series that sample-level analysis needs "
            f"(D3). Daily aggregates for {metric!r} are present and usable — "
            f"use get_daily_series or summarize_metric. This is a property of "
            f"the vault, not of your data."
        ),
        "raw_series_in_vault": sorted(VAULT_RAW_SERIES),
    }


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
# `vault_meta` is deliberately NOT here. It is the destination's identity —
# whose vault this is, what shape it was built in, when — and copying it from a
# source that may be a plain snapshot would import a stranger's answer to all
# three. Owner and epoch carry across a REPLACE instead, from the vault being
# replaced, because those are history rather than content.
#
# `hk_sync_state` is NOT here for a sharper version of the same reason, and it
# is the more dangerous of the two. An anchor is a claim: "this vault has
# consumed HealthKit type T up to point A, do not send it again." This build
# *drops* raw records for every metric outside `_streamed_raw_series()` (D3).
# Copy the anchor and the destination asserts it holds samples this very
# function threw away — the phone resumes past them and they are gone, per
# metric, permanently, presenting as a series that simply has no data. The
# anchor belongs to whoever actually holds the samples, so a rebuilt vault
# starts with none and resyncs.
#
# `hk_deletions` IS here, and the asymmetry is deliberate: a tombstone is a
# fact about what was removed, and losing it lets a stale replayed batch
# resurrect a sample the user deleted.
_COPY_ORDER = (
    # workout_weather has a foreign key to workouts.id.
    "commit_log",
    "hk_deletions",
    "workouts",
    # workout_routes references workouts.id and must follow its parent; copying
    # the packed BLOB preserves route telemetry without introducing a trace.
    "workout_routes",
    # records.source_revision_id names a row here (downstream issue #702), and
    # the target is freshly initialised, so copying ids verbatim keeps every
    # copied record's revision resolvable.
    "source_revisions",
    "records",
    "workout_events",
    "daily_metrics",
    # Derived provenance. It is here rather than reconstructed on the far side
    # precisely because most raw `records` do not travel — see schema.sql.
    "metric_source_months",
    "insights",
    "ingest_log",
    "subjective",
    "workout_weather",
    "workout_weather_status",
    "manual_jog",
    "food_catalog",
    "benchmark",
)


def _user_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def _history_at(
    path: Path,
) -> tuple[int, list, str | None, str | None, str | None, int, list, list, dict]:
    """History declarations of an existing vault, to survive a rebuild.

    These are things the SOURCE cannot know: who the vault belongs to, how far
    its commit history got, which commits already landed, through which local
    date its imported history is declared complete, the earliest day on which
    it has already accepted a HealthKit-direct sample, and the live-acquired
    consolidated totals and their revision history. Rebuilding replaces the
    data, not the identity or the live facts received after the snapshot.
    """
    conn = db.connect(path, read_only=True)
    try:
        try:
            commits = [tuple(r) for r in conn.execute(
                "SELECT key, epoch, applied_at, detail FROM commit_log")]
        except sqlite3.Error:          # a vault predating commit_log
            commits = []
        try:
            row = conn.execute(
                "SELECT value FROM vault_meta WHERE key = 'owner'").fetchone()
        except sqlite3.Error:
            row = None
        owner = row[0] if row else None
        try:
            row = conn.execute(
                "SELECT value FROM vault_meta "
                "WHERE key = 'history_imported_through'"
            ).fetchone()
        except sqlite3.Error:
            row = None
        history = row[0] if row else None
        try:
            row = conn.execute(
                "SELECT MIN(local_date) FROM records "
                "WHERE hk_uuid IS NOT NULL").fetchone()
        except sqlite3.Error:
            row = None
        live_floor = row[0] if row and row[0] is not None else None
        try:
            existing_totals = conn.execute(
                "SELECT COUNT(*) FROM hk_daily_totals").fetchone()[0]
            # consumer #430: migration_id must survive a rebuild, or a
            # migrated row comes back with migration_id NULL -- which the
            # settled trigger then protects forever, making the migration
            # irreversible (revert_historical_migration can no longer find it,
            # and hk_daily_totals_settled_no_delete refuses the DELETE).
            # `_columns` (PRAGMA table_info) rather than a query-and-catch: a
            # vault that predates the column must read as NULL -- an ordinary
            # live pull -- not silently drop every row the way catching
            # sqlite3.Error around the whole SELECT would (that except exists
            # for the table not existing at all, a vault predating D19).
            select_migration_id = (
                "migration_id" in _columns(conn, "hk_daily_totals"))
            total_rows = [
                tuple(r) + (() if select_migration_id else (None,))
                for r in conn.execute(
                    "SELECT metric, local_date, value, unit, interval, state, "
                    "device_id, queried_at, first_seen_at, settled_at"
                    + (", migration_id" if select_migration_id else "")
                    + " FROM hk_daily_totals")]
        except sqlite3.Error:          # a vault predating D19
            existing_totals, total_rows = 0, []
        try:
            # consumer #430: prior_sum/prior_source_kind must also survive --
            # they are the only record of what a migration overwrote, and
            # revert_historical_migration cannot restore a frozen pair (D3,
            # consumer #37) without them. Same `_columns` reasoning as above.
            rev_cols = _columns(conn, "hk_daily_total_revisions")
            select_migration_cols = "migration_id" in rev_cols
            revision_rows = [
                tuple(r) + (() if select_migration_cols else (None, None, None))
                for r in conn.execute(
                    "SELECT id, metric, local_date, from_value, to_value, "
                    "from_state, to_state, lag_days, batch_id, recorded_at"
                    + (", migration_id, prior_sum, prior_source_kind"
                       if select_migration_cols else "")
                    + " FROM hk_daily_total_revisions")]
        except sqlite3.Error:          # a vault predating D19
            revision_rows = []
        try:
            expected = dict(conn.execute(
                "SELECT key, value FROM vault_meta "
                "WHERE key LIKE 'daily_totals_expected_from:%'"))
        except sqlite3.Error:
            expected = {}
        return (
            _user_version(conn), commits, owner, history, live_floor,
            existing_totals, total_rows, revision_rows, expected,
        )
    finally:
        conn.close()


def _daily_stats_at(path: Path) -> tuple[int, list]:
    """Apple daily statistics (#696 E3) of an existing vault, to survive a rebuild.

    Same reasoning as the hk_daily_totals carry in ``_history_at``: the rows are
    history the source cannot know, and dropping them would silently turn a
    statistic-filled day back into an empty one. A vault that predates E3 has
    no hk_daily_stats table and reads as (0, []), so it rebuilds unchanged.
    """
    conn = db.connect(path, read_only=True)
    try:
        if not db.has_table(conn, "hk_daily_stats"):
            return 0, []
        rows = [tuple(r) for r in conn.execute(
            "SELECT metric, local_date, value, unit, statistic, device_id, "
            "queried_at, batch_id, first_seen_at FROM hk_daily_stats")]
        return len(rows), rows
    finally:
        conn.close()


def _tuning_settings_at(path: Path) -> dict[str, str]:
    """Read the analysis settings that a rebuild must carry forward."""
    conn = db.connect(path, read_only=True)
    try:
        try:
            rows = conn.execute(
                "SELECT key, value FROM vault_meta WHERE key IN "
                "('workout_source_arbitration_from', 'block_qualify_hr_max', "
                f"'{BLOCK_QUALIFY_HR_MAX_HISTORY_KEY}')"
            ).fetchall()
        except sqlite3.Error:
            return {}
        return {row[0]: row[1] for row in rows}
    finally:
        conn.close()


def _streamed_raw_series() -> frozenset[str]:
    """Allowlisted series copied sample-for-sample; the rest are bucketed."""
    return VAULT_RAW_SERIES - VAULT_BUCKET_SECONDS.keys()


def _source_history_imported_through(
    source: sqlite3.Connection, source_tables: set[str]
) -> str | None:
    """Find the source's last historical local day for the new vault.

    Raw records are authoritative when present. A vault source can have no raw
    rows after filtering/compaction, while its derived daily history remains;
    in that case its latest daily date is the safe fallback. An entirely empty
    source has no history to guard and therefore returns ``None``.
    """
    if "records" in source_tables:
        row = source.execute("SELECT MAX(local_date) FROM records").fetchone()
        if row and row[0] is not None:
            return row[0]
    if "daily_metrics" in source_tables:
        row = source.execute("SELECT MAX(date) FROM daily_metrics").fetchone()
        if row and row[0] is not None:
            return row[0]
    return None


def _source_records_span(
    source: sqlite3.Connection, source_tables: set[str]
) -> dict[str, str | None]:
    """Return the source's complete raw-record local-date span.

    This is intentionally measured before D3 filtering. A filtered vault must
    retain the extent of the source it was built from, including dates whose
    raw series were not allowlisted, so a later rebuild cannot mistake a
    truncated source for complete history.
    """
    if "records" not in source_tables:
        return {"from": None, "through": None}
    row = source.execute(
        "SELECT MIN(local_date), MAX(local_date) FROM records"
    ).fetchone()
    return {
        "from": row[0] if row else None,
        "through": row[1] if row else None,
    }


def _cap_history_to_live_floor(
    history: str | None, live_floor: str | None
) -> str | None:
    """Hold the watermark strictly below the first day of live HealthKit data.

    ``live_floor`` is the earliest ``local_date`` for which the destination has
    already accepted a HealthKit-direct row. Returns ``None`` when there is no
    day left to declare, which leaves the vault unguarded — correct, because a
    vault whose every day carries live data has no imported history to protect.
    """
    if history is None or live_floor is None or history < live_floor:
        return history
    capped = (date.fromisoformat(live_floor) - timedelta(days=1)).isoformat()
    return capped if capped >= "0001-01-01" else None


def _quote(identifier: str) -> str:
    """Quote an identifier after it came from SQLite metadata."""
    return '"' + identifier.replace('"', '""') + '"'


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_info({_quote(table)})")]


def _batches(rows: Iterable[Sequence[Any]], size: int) -> Iterable[list[Sequence[Any]]]:
    batch: list[Sequence[Any]] = []
    for row in rows:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


class _ByteCounter:
    """A file-like sink for measuring gzip output without creating an artifact."""

    def __init__(self) -> None:
        self.size = 0

    def write(self, data: bytes) -> int:
        self.size += len(data)
        return len(data)


def _gzip_size(path: Path) -> int:
    sink = _ByteCounter()
    with path.open("rb") as source, gzip.GzipFile(
        fileobj=sink, mode="wb", filename="", mtime=0
    ) as compressed:
        while chunk := source.read(1024 * 1024):
            compressed.write(chunk)
    return sink.size


def _copy_table(
    source: sqlite3.Connection,
    target: sqlite3.Connection,
    table: str,
    *,
    batch_size: int,
    allow_metrics: frozenset[str] | None = None,
) -> tuple[int, int, dict[str, int], dict[str, int]]:
    """Copy one table, optionally filtering ``records``.

    The source and target are schema versions from this repository.  Taking
    the common columns makes the copy tolerant of an additive source column;
    the target schema supplies its normal NULL/default for a new column.
    """
    source_columns = _columns(source, table)
    target_columns = _columns(target, table)
    columns = [column for column in target_columns if column in source_columns]
    if not columns:
        return 0, 0, {}, {}

    select = f"SELECT {', '.join(_quote(c) for c in columns)} FROM {_quote(table)}"
    if table == "records":
        select += " ORDER BY id"
    insert = (
        f"INSERT INTO {_quote(table)} ({', '.join(_quote(c) for c in columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)})"
    )
    metric_index = columns.index("metric") if table == "records" else None
    seen = copied = 0
    copied_by_metric: dict[str, int] = {}
    dropped_by_metric: dict[str, int] = {}

    cursor = source.execute(select)

    def rows() -> Iterable[Sequence[Any]]:
        nonlocal seen, copied
        for row in cursor:
            if metric_index is None:
                yield tuple(row)
                continue
            seen += 1
            metric = row[metric_index]
            if metric not in allow_metrics:
                dropped_by_metric[metric] = dropped_by_metric.get(metric, 0) + 1
                continue
            copied += 1
            copied_by_metric[metric] = copied_by_metric.get(metric, 0) + 1
            yield tuple(row)

    for batch in _batches(rows(), batch_size):
        target.executemany(insert, batch)

    if metric_index is None:
        copied = target.execute(
            f"SELECT COUNT(*) FROM {_quote(table)}"
        ).fetchone()[0]
        seen = copied
    return seen, copied, copied_by_metric, dropped_by_metric


def _copy_bucketed(source: sqlite3.Connection, target: sqlite3.Connection,
                   metric: str, seconds: int) -> tuple[int, int]:
    """Copy one series into the vault as fixed-width buckets. (seen, written).

    **Grouped per source, not globally.** Collapsing two devices' samples into
    one row would destroy `db._arbitration`, which decides cross-source overlap
    by dropping a mirror source — and that decision is the difference between
    44,965 steps and 430x nonsense. It costs almost nothing to honour: 36,600
    per-source buckets against 36,479 global ones, 0.3% more rows.

    `local_date` is part of the key so a bucket cannot span two local days, and
    `start_utc` keeps the earliest sample in the bucket rather than the bucket's
    nominal start — any timestamp inside the window floors to the same bucket
    index, so a consumer re-bucketing on the same grid gets identical groups,
    and the real instant is more useful than a synthetic one.
    """
    seen = source.execute(
        "SELECT COUNT(*) FROM records WHERE metric = ?", (metric,)).fetchone()[0]
    cursor = source.execute(
        """
        SELECT metric,
               SUM(value)                                        AS value,
               MAX(unit)                                         AS unit,
               MIN(start_utc)                                    AS start_utc,
               MAX(end_utc)                                      AS end_utc,
               MIN(start_local)                                  AS start_local,
               local_date,
               source,
               MIN(origin)                                       AS origin,
               CAST(strftime('%s', start_utc) / ? AS INT)         AS bucket
          FROM records
         WHERE metric = ?
      GROUP BY metric, local_date, source,
               CAST(strftime('%s', start_utc) / ? AS INT)
        """,
        (seconds, metric, seconds),
    )

    def keyed(rows):
        """Swap the bucket index for its hashed key.

        `records.dedupe_key` is documented as a sha1 of the row's natural key,
        and a bucket's natural key is the window rather than a sample. A plain
        composite string sitting among hashes is the kind of difference nobody
        notices until an upsert silently duplicates.
        """
        for row in rows:
            fields = tuple(row)[:-1]
            yield fields + (db.bucket_key(row["metric"], row["local_date"],
                                          row["source"], row["bucket"], seconds),)

    written = 0
    for batch in _batches(keyed(cursor), 10_000):
        target.executemany(
            "INSERT INTO records (metric, value, unit, start_utc, end_utc, "
            "start_local, local_date, source, origin, dedupe_key) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", batch)
        written += len(batch)
    return seen, written


def build_vault(
    source_path: str | Path,
    vault_path: str | Path,
    *,
    batch_size: int = 10_000,
    replace: bool = False,
    owner: str | None = None,
    local_timezone: str | None = None,
    unit_system: str | None = None,
    measure_gzip: bool = True,
) -> dict[str, Any]:
    """Stream a full snapshot into a filtered vault and return measurements.

    ``source_path`` is opened through the project's read-only connection.  The
    destination is built in a sibling temporary file and atomically moved into
    place only after it is closed successfully.  Existing destinations require
    ``replace=True`` so a typo cannot silently destroy a vault.

    ``local_timezone`` and ``unit_system`` stamp the vault's declared settings
    (T-032).  Both are validated here, so a typo fails the build rather than
    sitting in `vault_meta` until something mis-attributes a date.  Leaving
    either unset produces a vault that has not declared it, which is what every
    existing snapshot is -- undeclared is a legitimate state, not a missing
    default.

    ``owner`` stamps the vault with the user it belongs to, after which a
    session carrying a different user id is refused at connect
    (:class:`context.VaultOwnershipError`).  Build time is where a per-user
    vault gets its identity; leaving it unset produces an unclaimed vault, which
    is right for a development copy and wrong for a user's.

    The destination also records ``history_imported_through`` from the source's
    latest raw local date (or latest derived date when a vault source has no raw
    rows). Rebuilding preserves the existing declaration and never lowers it.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    source_path = Path(source_path).expanduser().resolve()
    vault_path = Path(vault_path).expanduser().resolve()
    if source_path == vault_path:
        raise ValueError("source and vault must be different files")
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    if vault_path.exists() and not replace:
        raise FileExistsError(
            f"vault already exists: {vault_path} (pass replace=True/--force to replace it)"
        )

    # A replace inherits two things from the vault it replaces: the fencing
    # epoch, and the set of commit keys already applied. Both are history rather
    # than content — dropping the epoch lets a stale worker back in, and
    # dropping the keys means a retried commit re-applies, which is a duplicate
    # insight and a duplicate provider charge. The *data* is rebuilt from the
    # source; this is what the source cannot know.
    (
        existing_epoch, existing_commits, existing_owner, existing_history,
        live_floor, existing_totals, existing_total_rows,
        existing_revision_rows, existing_expected,
    ) = (
        _history_at(vault_path) if vault_path.exists()
        else (0, [], None, None, None, 0, [], [], {}))
    existing_tuning = (_tuning_settings_at(vault_path)
                       if vault_path.exists() else {})
    existing_stats, existing_stat_rows = (
        _daily_stats_at(vault_path) if vault_path.exists() else (0, []))
    owner = owner or existing_owner
    vault_path.parent.mkdir(parents=True, exist_ok=True)
    fd, staging_name = tempfile.mkstemp(
        prefix=f".{vault_path.name}.", suffix=".tmp", dir=vault_path.parent
    )
    os.close(fd)
    staging_path = Path(staging_name)
    started = time.perf_counter()
    source = target = None
    try:
        source = db.connect(source_path, read_only=True)
        source_tables = _table_names(source)
        bucket_seconds = {
            metric: int(seconds)
            for metric, seconds in sorted(VAULT_BUCKET_SECONDS.items())
            if metric in VAULT_RAW_SERIES
        }
        raw_series = sorted(VAULT_RAW_SERIES)
        source_records_span = _source_records_span(source, source_tables)
        source_history = _source_history_imported_through(source, source_tables)
        # A replace inherits an existing declaration and also cannot lower it.
        # A newer source date may extend the declaration, but an older source
        # must not erase the protection deliberately established on the vault.
        history = max(
            (through for through in (existing_history, source_history) if through),
            default=None,
        )
        # A watermark may never reach a day on which this vault has ALREADY
        # accepted a HealthKit-direct sample, however fresh the source is.
        # Measured 2026-08-22: without this cap, refreshing the snapshot and
        # rebuilding moves the watermark onto the day the phone is currently
        # syncing, `_healthkit_ingest` then refuses every batch containing that
        # day, and the client — which commits its anchor only after a 2xx —
        # retries the identical batch forever. The sync wedges permanently and
        # silently, and only an explicit `set_history_imported_through` frees
        # it. Declaring history through a day we took live data for is a false
        # statement anyway; the cap keeps the declaration honest.
        history = _cap_history_to_live_floor(history, live_floor)
        target = db.connect(staging_path)
        db.init_db(target)
        target_tables = _table_names(target)

        unknown = source_tables - target_tables
        if unknown:
            raise ValueError(
                "source contains tables not present in the vault schema: "
                + ", ".join(sorted(unknown))
            )

        target.execute("BEGIN")
        # Inside the transaction: a vault that was interrupted mid-build is not
        # a vault, and must not come back declared. (This does not gate
        # build_vault's own copy — _copy_table writes raw SQL and never goes
        # through insert_records, which is where the D3 guard lives.)
        declare_vault(target)
        table_counts: dict[str, int] = {}
        records_seen = records_copied = 0
        copied_by_metric: dict[str, int] = {}
        dropped_by_metric: dict[str, int] = {}
        for table in _COPY_ORDER:
            if table not in source_tables:
                continue
            seen, copied, copied_metrics, dropped_metrics = _copy_table(
                source,
                target,
                table,
                batch_size=batch_size,
                allow_metrics=_streamed_raw_series() if table == "records" else None,
            )
            table_counts[table] = copied
            if table == "records":
                records_seen, records_copied = seen, copied
                copied_by_metric = copied_metrics
                dropped_by_metric = dropped_metrics

        # Bucketed series are aggregated rather than streamed, so they are
        # copied here instead of by _copy_table's row filter — which saw them,
        # counted them as dropped, and skipped them. Move that count across: a
        # bucketed series is stored coarser, not omitted, and a report that
        # calls it "dropped" is the kind of thing somebody later believes.
        bucketed_by_metric: dict[str, tuple[int, int]] = {}
        for metric, seconds in bucket_seconds.items():
            written = _copy_bucketed(source, target, metric, seconds)[1]
            raw = dropped_by_metric.pop(metric, 0)
            if not raw and not written:
                continue          # the source has none of this series; say nothing
            bucketed_by_metric[metric] = (raw, written)
            records_copied += written
            copied_by_metric[metric] = written

        # Provenance is derived from raw `records`, and most of those do not
        # travel. Build it here from the SOURCE — after this the vault is the
        # only place the fact "the watch stopped recording steps in 2022"
        # survives at all, and rebuilding it inside the vault later would find
        # nothing to rebuild from. Copying the table above handles a source that
        # already has it; this fills a source that predates it.
        # Rebuild from the source's raw rows whenever it HAS raw rows, rather
        # than trusting a copied table that merely has some. A source whose
        # table was filled incrementally by the receiver covers recent months
        # only; accepting it as complete makes a historical instrument change
        # disappear, which is F3-2 with no symptom. When the source is itself a
        # vault it has no raw rows to rebuild from, and the copy is all there
        # is — which is correct, because that copy is already the full answer.
        if source.execute("SELECT 1 FROM records LIMIT 1").fetchone():
            target.execute("DELETE FROM metric_source_months")
            target.executemany(
                "INSERT INTO metric_source_months (metric, month, source, n) "
                "VALUES (?, ?, ?, ?)",
                source.execute(
                    "SELECT metric, substr(local_date, 1, 7), COALESCE(source, ''), COUNT(*) "
                    "FROM records "
                    "GROUP BY metric, substr(local_date, 1, 7), COALESCE(source, '')"),
            )
        table_counts["metric_source_months"] = target.execute(
            "SELECT COUNT(*) FROM metric_source_months").fetchone()[0]
        if owner is not None:
            target.execute(
                "INSERT OR REPLACE INTO vault_meta (key, value) "
                "VALUES ('owner', ?)", (owner,))
        if local_timezone is not None:
            set_local_timezone(target, local_timezone)
        if unit_system is not None:
            set_unit_system(target, unit_system)
        if existing_tuning.get("workout_source_arbitration_from") is not None:
            set_workout_source_arbitration_from(
                target, existing_tuning["workout_source_arbitration_from"])
        if existing_tuning.get("block_qualify_hr_max") is not None:
            set_block_qualify_hr_max(
                target, float(existing_tuning["block_qualify_hr_max"]))
        if existing_tuning.get(BLOCK_QUALIFY_HR_MAX_HISTORY_KEY) is not None:
            _carry_block_line_history(
                target, existing_tuning[BLOCK_QUALIFY_HR_MAX_HISTORY_KEY])
        if history is not None:
            target.execute(
                "INSERT OR REPLACE INTO vault_meta (key, value) "
                "VALUES ('history_imported_through', ?)", (history,))
        target.executemany(
            "INSERT OR REPLACE INTO vault_meta (key, value) VALUES (?, ?)",
            [
                (VAULT_META_BUCKET_SECONDS,
                 json.dumps(bucket_seconds, sort_keys=True, separators=(",", ":"))),
                (VAULT_META_RAW_SERIES,
                 json.dumps(raw_series, separators=(",", ":"))),
                (VAULT_META_SOURCE_RECORDS_SPAN,
                 json.dumps(source_records_span, sort_keys=True,
                            separators=(",", ":"))),
            ],
        )

        # Carry the fencing epoch forward. A fresh SQLite file starts at
        # user_version 0, so rebuilding a vault that had committed at epoch 5
        # would silently reset its fence — after which a worker still holding
        # epoch 3 passes `landed >= lease.epoch` and overwrites work that
        # replaced it. The epoch may only ever move forward, including across a
        # rebuild, so take the highest of the source and whatever the
        # destination already reached.
        epoch = max(_user_version(source), existing_epoch)
        if epoch:
            target.execute(f"PRAGMA user_version = {int(epoch)}")
        if existing_commits:
            target.executemany(
                "INSERT OR IGNORE INTO commit_log (key, epoch, applied_at, detail) "
                "VALUES (?, ?, ?, ?)", existing_commits)

        if existing_total_rows:
            # migration_id (consumer #430) is carried through here even though
            # `target` always has the current schema: `_history_at` already
            # backfilled NULL for a source vault that predates the column, so
            # this INSERT's column list and its tuples agree regardless of the
            # source's age.
            target.executemany(
                "INSERT INTO hk_daily_totals "
                "(metric, local_date, value, unit, interval, state, device_id, "
                "queried_at, first_seen_at, settled_at, migration_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", existing_total_rows)
        if existing_stat_rows:
            # #696 E3: Apple's daily statistics are INSERT-only and immutable, so
            # they are copied verbatim and never re-derived from the source.
            target.executemany(
                "INSERT INTO hk_daily_stats "
                "(metric, local_date, value, unit, statistic, device_id, "
                "queried_at, batch_id, first_seen_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", existing_stat_rows)
        if existing_revision_rows:
            # prior_sum/prior_source_kind (consumer #430) likewise -- dropping
            # them here is what would make a migrated day's revert silently
            # forget what it overwrote after the vault's next rebuild.
            target.executemany(
                "INSERT INTO hk_daily_total_revisions "
                "(id, metric, local_date, from_value, to_value, from_state, "
                "to_state, lag_days, batch_id, recorded_at, migration_id, "
                "prior_sum, prior_source_kind) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                existing_revision_rows)
        if existing_expected:
            target.executemany(
                "INSERT OR REPLACE INTO vault_meta (key, value) VALUES (?, ?)",
                existing_expected.items())
        # The source's daily_metrics rows carry records-derived sums. The
        # consolidated totals are live-acquired and were just restored above,
        # so apply Apple's figures again before the rebuilt vault is committed.
        db.apply_consolidated_totals(target)
        # #696 E3: fill-only, so a day with a raw sample keeps its records row.
        db.apply_daily_stats(target)

        # An affirmative expectation. A rebuild may ADD consolidated totals; it may
        # never lose them. Checked here rather than by a later verify because here is
        # where the old vault still exists to be compared against — and because the
        # staging file is discarded on a raise, so the failure costs a rebuild
        # rather than a vault. (D19; the check `consolidated_diffs` cannot make.)
        kept = target.execute("SELECT COUNT(*) FROM hk_daily_totals").fetchone()[0]
        if kept < existing_totals:
            raise ValueError(
                f"rebuild would drop {existing_totals - kept} consolidated daily "
                f"total(s) ({existing_totals} in the vault being replaced, {kept} in "
                "the staging database) — these are live-acquired and have no source; "
                "see D19 §Q3")
        kept_stats = target.execute(
            "SELECT COUNT(*) FROM hk_daily_stats").fetchone()[0]
        if kept_stats != existing_stats:
            raise ValueError(
                f"rebuild would change the Apple daily statistic count from "
                f"{existing_stats} to {kept_stats}; these are immutable and have "
                "no source (#696 E3)")
        target.commit()
        target.close()
        target = None
        source.close()
        source = None
        os.replace(staging_path, vault_path)
        elapsed = time.perf_counter() - started
        size_bytes = vault_path.stat().st_size
        return {
            "source": str(source_path),
            "vault": str(vault_path),
            "build_seconds": elapsed,
            "size_bytes": size_bytes,
            "gzip_size_bytes": _gzip_size(vault_path) if measure_gzip else None,
            "records_seen": records_seen,
            "records_copied": records_copied,
            "records_dropped": records_seen - records_copied,
            "copied_by_metric": dict(sorted(copied_by_metric.items())),
            "bucketed_by_metric": {m: {"seconds": bucket_seconds[m],
                                       "raw": raw, "buckets": n}
                                   for m, (raw, n) in bucketed_by_metric.items()},
            "dropped_by_metric": dict(sorted(dropped_by_metric.items())),
            "table_counts": table_counts,
            "owner": owner,
            "history_imported_through": history,
            "epoch": epoch,
        }
    finally:
        if target is not None:
            target.close()
        if source is not None:
            source.close()
        if staging_path.exists():
            staging_path.unlink()


def format_bytes(value: int) -> str:
    """Format a byte count in decimal units, matching the G-02 figures."""
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.1f} GB"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f} MB"
    if value >= 1_000:
        return f"{value / 1_000:.1f} kB"
    return f"{value} B"


def format_report(report: dict[str, Any]) -> str:
    """Render a complete human-readable build report."""
    lines = [
        f"vault: {report['vault']}",
        f"build time: {report['build_seconds']:.2f} s",
        f"size: {format_bytes(report['size_bytes'])}"
        + (f" ({format_bytes(report['gzip_size_bytes'])} gzipped)"
           if report.get("gzip_size_bytes") is not None else " (gzip not measured)"),
        f"records: {report['records_copied']:,} copied / "
        f"{report['records_seen']:,} source / {report['records_dropped']:,} dropped",
        "copied raw series:",
    ]
    lines.extend(
        f"  {metric}: {count:,}"
        for metric, count in report["copied_by_metric"].items()
    )
    if report.get("bucketed_by_metric"):
        lines.append("bucketed raw series (stored coarser than recorded):")
        lines.extend(
            f"  {metric}: {info['raw']:,} samples -> {info['buckets']:,} "
            f"{info['seconds']}s buckets "
            f"({info['raw'] / max(info['buckets'], 1):.1f}x)"
            for metric, info in report["bucketed_by_metric"].items()
        )
    lines.append("dropped raw series (visible omissions):")
    lines.extend(
        f"  {metric}: {count:,}"
        for metric, count in report["dropped_by_metric"].items()
    )
    lines.append("vault table rows:")
    lines.extend(
        f"  {table}: {count:,}"
        for table, count in report["table_counts"].items()
    )
    return "\n".join(lines)
