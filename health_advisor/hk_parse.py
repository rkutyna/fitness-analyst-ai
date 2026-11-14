"""Parse the HealthKit-direct delta envelope into canonical record rows.

This module is deliberately a pure boundary: it validates and normalizes one
already-decoded dictionary and does not open a database or apply anchors and
tombstones.  Protocol versions other than the server's supported version are
refused, and anchors for types outside the persistence vocabulary are returned
as explicitly rejected status entries rather than as advanceable anchors.  The
vocabulary and unit arithmetic belong to ``normalize``;
``db.record_key`` supplies the existing window/value-aware identity.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from . import db
from . import hr_zones
from . import normalize as nz

# The origin tag this parser stamps on records.origin. Named for its writer
# rather than the bare name it had: subjective.py and scripts/reingest_vo2max.py
# each defined the same bare name with a DIFFERENT value ("checkin",
# "backfill"), so it read as "the" origin at a call site while meaning three
# different things. Renamed, not unified — the three values are all correct.
# #127 (F-50); found by tests/test_constant_collisions.py.
HEALTHKIT_ORIGIN = "healthkit"

_TOP_FIELDS = frozenset({
    "protocol_version", "device", "app_version", "batch_id",
    "batch_sequence", "sent_at", "anchors", "samples", "deletions",
    "workouts", "daily_totals", "daily_stats",
    "workout_routes",
    "workout_elevation",
    "workout_context",
    "characteristics",
    "history_backfill",
    "history_waiting",
})
# #696 E2: a history_backfill batch carries only daily totals. Every other
# content section (the envelope's required lists included) must be empty.
_BACKFILL_FORBIDDEN_FIELDS = (
    "samples", "deletions", "workouts", "anchors", "workout_routes",
    "workout_elevation", "workout_context", "characteristics",
)
# The optional envelope section a client states about the person (#113).
_CHARACTERISTICS_FIELDS = frozenset({"date_of_birth"})
_DEVICE_FIELDS = frozenset({"id", "name", "model"})
_SAMPLE_DEVICE_FIELDS = frozenset({"name", "model"})
# Every field the source_revision object MAY carry (unknown ones are rejected)…
_REVISION_FIELDS = frozenset({"source_name", "bundle_id", "version",
                              "product_type", "operating_system_version"})
# …and the two the contract actually requires. HealthKit does not always
# populate the rest, and demanding them drops real samples into `unhandled`.
_REVISION_REQUIRED = ("source_name", "bundle_id")
_SAMPLE_FIELDS = frozenset({
    "kind", "hk_uuid", "type_identifier", "start", "end", "value",
    "unit", "source_revision", "device", "local_date",
})
_WORKOUT_FIELDS = frozenset({
    "hk_uuid", "workout_activity_type", "start", "end", "duration_min",
    "energy_kcal", "distance_mi", "avg_heart_rate", "max_heart_rate",
    "elevation_ascended_m", "elevation_descended_m",
    "is_indoor", "fitness_machine",
    "source_revision",
})
_WORKOUT_ELEVATION_FIELDS = frozenset({
    "hk_uuid", "start", "end", "source_name",
    "elevation_ascended_m", "elevation_descended_m",
})
# The one-time context backfill (consumer #590): a sibling of workout_elevation
# so each can be re-run on its own generation.
_WORKOUT_CONTEXT_FIELDS = frozenset({
    "hk_uuid", "start", "end", "source_name", "is_indoor", "fitness_machine",
})
_DAILY_TOTAL_FIELDS = frozenset({
    "type_identifier", "local_date", "value", "unit", "interval",
    "state", "queried_at",
})
# #696 E3: a daily statistic has no interval or state; it is a settled value
# by construction and only ever arrives in a history_backfill batch.
_DAILY_STAT_FIELDS = frozenset({
    "type_identifier", "local_date", "value", "unit", "statistic", "queried_at",
})
_ROUTE_FIELDS = frozenset({
    "hk_route_uuid", "start", "end", "source_name", "workout_hk_uuid",
    "start_lat_1dp", "start_lon_1dp", "points",
})
_ROUTE_POINT_FIELDS = frozenset({
    "t_offset_s", "altitude_m", "vertical_accuracy_m", "horizontal_accuracy_m",
})
_ANCHOR_FIELDS = frozenset({"type_identifier", "from", "to"})
_DELETION_FIELDS = frozenset({"hk_uuid", "type_identifier"})
_HK_WORKOUT_TYPE_IDENTIFIER = "HKWorkoutTypeIdentifier"
# Workout routes are HKSeriesType samples synced in their own anchored pass;
# their anchor and deletions must be advanceable or the route backfill stalls.
_HK_WORKOUT_ROUTE_TYPE_IDENTIFIER = "HKWorkoutRouteTypeIdentifier"

# The one shared list of metrics for which the phone pulls Apple's
# consolidated daily statistics.  The verifier imports this rather than
# maintaining a second list that could silently drift from the wire.
D19_TOTAL_METRICS = (
    "distance_walking_running", "flights_climbed", "step_count",
)
DAILY_TOTAL_METRICS = D19_TOTAL_METRICS
# #696 E3: Apple's daily STATISTICS for a history day, for the non-sum metrics
# only. A statistic is never summed; it is the value of the metric's own
# aggregate for that day (average for HRV, most recent for resting HR). The
# statistic on the wire must be the one named here, so a client cannot write a
# resting-HR "average" that the stored metric would misread.
DAILY_STAT_METRICS = {
    "heart_rate_variability": "average",
    "resting_heart_rate": "most_recent",
}


# The optional `history_waiting` list: HealthKit type identifiers whose history
# the client still owes. Bounded, so a hostile or broken client cannot make the
# server walk an unbounded list; a list over the bound, or one that is not a
# list of short strings, is IGNORED (reported back, nothing recorded) rather
# than refused, so the batch's data still lands.
HISTORY_WAITING_MAX_TYPES = 64
HISTORY_WAITING_MAX_CHARS = 128


class PayloadError(ValueError):
    """The envelope shape is not a HealthKit-direct payload."""


class CharacteristicsError(PayloadError):
    """The optional `characteristics` section is refused; the batch is not applied.

    The receiver answers 422 for this, where any other envelope shape error is
    400, so a client that sends a bad birth date can tell it apart from one that
    sent a malformed batch. The message never echoes the stated value.
    """


def _parse_characteristics(wire: Any) -> dict:
    """The stated characteristics, keyed by name; ``{}`` when none are stated."""
    if not isinstance(wire, dict):
        raise CharacteristicsError("characteristics must be a JSON object")
    unknown = sorted(set(wire) - _CHARACTERISTICS_FIELDS)
    if unknown:
        raise CharacteristicsError(
            f"characteristics has unknown field(s): {', '.join(unknown)}")
    parsed: dict[str, Any] = {}
    if "date_of_birth" in wire:
        try:
            parsed["date_of_birth"] = hr_zones.parse_date_of_birth(
                wire["date_of_birth"])
        except ValueError:
            raise CharacteristicsError(
                "characteristics.date_of_birth must be a calendar date in "
                "YYYY-MM-DD form") from None
    return parsed


def _mapping(value: Any, what: str) -> dict:
    if not isinstance(value, dict):
        raise PayloadError(f"{what} must be a JSON object, got {type(value).__name__}")
    return value


def _list(value: Any, what: str) -> list:
    if not isinstance(value, list):
        raise PayloadError(f"{what} must be a JSON array, got {type(value).__name__}")
    return value


def _reject_unknown(mapping: dict, allowed: frozenset[str], what: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise PayloadError(f"{what} has unknown field(s): {', '.join(unknown)}")


def _required(mapping: dict, fields: tuple[str, ...], what: str) -> list[str]:
    """The required fields this mapping lacks, in declaration order.

    Returns the list rather than a bool so the caller can name them. A sample
    routed to `unhandled` as "missing required field" is an absence nobody can
    explain, which is the one kind of answer this project is not allowed to
    give.
    """
    return [field for field in fields if field not in mapping]


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    # A server cannot derive the client's local calendar day from a naive time.
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _json_number(value: Any) -> float | None:
    """A JSON number, unlike the legacy sample parser's numeric coercion."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return _number(value)


def _revision_json(revision: dict) -> str:
    return json.dumps(revision, sort_keys=True, separators=(",", ":"))


def _type_info(type_identifier: str, category_value: Any):
    """Resolve through normalize's catalog, never through a local map."""
    if type_identifier in nz.HK_QUANTITY:
        return "quantity", [nz.hk_quantity_to_canonical(type_identifier)]
    if type_identifier == nz.HK_SLEEP_TYPE_IDENTIFIER:
        return "sleep", nz.SLEEP_VALUE_MAP.get(category_value)
    if type_identifier in nz.HK_CATEGORY:
        return "category", [nz.HK_CATEGORY[type_identifier]["metric"]]
    return None, None


def type_metrics(type_identifier: str) -> frozenset[str]:
    """Every canonical metric samples of this HealthKit type can be stored as.

    Empty for a type this server cannot persist as samples (workouts, routes,
    anything unknown).
    """
    if type_identifier == nz.HK_SLEEP_TYPE_IDENTIFIER:
        return frozenset(metric for metrics in nz.SLEEP_VALUE_MAP.values()
                         if metrics for metric in metrics)
    _, metrics = _type_info(type_identifier, None)
    return frozenset(metrics or ())


def _parse_history_waiting(envelope: dict) -> dict | None:
    """The optional history_waiting signal; None when the key is absent.

    ``valid`` False means the value was malformed or over the bounds and is
    ignored whole. Otherwise ``types`` holds the distinct identifiers this
    server can persist as samples, and ``ignored`` counts the rest.
    """
    if "history_waiting" not in envelope:
        return None
    wire = envelope["history_waiting"]
    if (not isinstance(wire, list) or len(wire) > HISTORY_WAITING_MAX_TYPES
            or not all(isinstance(item, str)
                       and 0 < len(item) <= HISTORY_WAITING_MAX_CHARS
                       for item in wire)):
        return {"valid": False, "types": [], "ignored": 0}
    known = sorted({item for item in wire if _anchor_type_supported(item)})
    return {"valid": True, "types": known,
            "ignored": len(set(wire)) - len(known)}


def _anchor_type_supported(type_identifier: str) -> bool:
    """Whether this server can persist samples for a HealthKit anchor type."""
    return (
        type_identifier in nz.HK_QUANTITY
        or type_identifier == nz.HK_SLEEP_TYPE_IDENTIFIER
        or type_identifier in nz.HK_CATEGORY
        or type_identifier == _HK_WORKOUT_TYPE_IDENTIFIER
        or type_identifier == _HK_WORKOUT_ROUTE_TYPE_IDENTIFIER
    )


class _Unhandled(list[str]):
    """Legacy human strings plus durable, machine-readable rejection facts."""

    def __init__(self, *, batch_id: str, device_id: str):
        super().__init__()
        self.batch_id = batch_id
        self.device_id = device_id
        self.context: dict | None = None
        self.rejections: list[dict] = []


def _reason_category(reason: str) -> str:
    """Map parser prose to the small vocabulary the diagnostics tool reports."""
    if reason.startswith("unknown type_identifier"):
        return "unknown_type"
    if "UnitError" in reason or reason.startswith("unknown unit") \
            or reason.startswith("cannot convert"):
        return "unit_mismatch"
    return "malformed"


def _structured_rejection(unhandled: _Unhandled, index: int, reason: str,
                          point_kind: str) -> None:
    item = unhandled.context or {}
    type_identifier = item.get("type_identifier")
    metric = None
    if isinstance(type_identifier, str) and type_identifier in nz.HK_QUANTITY:
        metric = nz.hk_quantity_to_canonical(type_identifier)
    elif isinstance(type_identifier, str) and type_identifier:
        # Preserve an unsupported source identifier so the rejection is still
        # searchable; it is not presented as a canonical stored metric.
        metric = type_identifier
    local_date = item.get("local_date")
    if point_kind == "sample":
        start_dt = _parse_dt(item.get("start"))
        end_dt = _parse_dt(item.get("end"))
        date_dt = end_dt if metric and metric.startswith("sleep_") else start_dt
        local_date = nz.local_date_of(date_dt) if date_dt else None
    unhandled.rejections.append({
        "point_kind": point_kind,
        "point_index": index,
        "batch_id": unhandled.batch_id,
        "metric": metric,
        "type_identifier": type_identifier,
        "local_date": local_date,
        "source": ((item.get("source_revision") or {}).get("source_name")
                   if isinstance(item.get("source_revision"), dict) else None),
        "device_id": unhandled.device_id,
        "hk_uuid": item.get("hk_uuid"),
        "unit": item.get("unit"),
        "reason": _reason_category(reason),
        "detail": reason,
    })


def _unhandled(unhandled: list[str], index: int, reason: str) -> None:
    unhandled.append(f"samples[{index}]: {reason}")
    if isinstance(unhandled, _Unhandled):
        _structured_rejection(unhandled, index, reason, "sample")


def _workout_unhandled(unhandled: list[str], index: int, reason: str) -> None:
    unhandled.append(f"workouts[{index}]: {reason}")


def _daily_total_unhandled(unhandled: list[str], index: int, reason: str) -> None:
    unhandled.append(f"daily_totals[{index}]: {reason}")
    if isinstance(unhandled, _Unhandled):
        _structured_rejection(unhandled, index, reason, "daily_total")


def _record(metric: str, value: float, unit: str | None,
            start_dt: datetime, end_dt: datetime, source: str,
            hk_uuid: str, type_identifier: str, revision_json: str | None,
            device_id: str, *, source_value: Any, source_metric: str,
            point_index: int) -> dict:
    start_utc = nz.to_utc_iso(start_dt)
    end_utc = nz.to_utc_iso(end_dt)
    # local_date is intentionally derived here.  A client field of the same
    # name is accepted for forwards compatibility but is never consulted.
    local_date = nz.local_date_of(end_dt if metric.startswith("sleep_") else start_dt)
    return {
        "metric": metric,
        "value": value,
        "unit": unit,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "start_local": nz.local_naive(start_dt),
        "local_date": local_date,
        "source": source,
        "origin": HEALTHKIT_ORIGIN,
        "dedupe_key": db.record_key(
            metric, start_utc, end_utc, value, unit or "", source,
            source_metric=source_metric, source_value=source_value,
        ),
        "hk_uuid": hk_uuid,
        "hk_type_identifier": type_identifier,
        "source_revision_json": revision_json,
        "hk_device_id": device_id,
        "_point_index": point_index,
    }


def _parse_sample(sample: dict, index: int, device_id: str,
                  records: list[dict], pairs: set[tuple[str, str]],
                  unhandled: _Unhandled) -> None:
    unhandled.context = sample
    # `device` is NOT required: HealthKit returns no device for a great many
    # samples, and demanding one drops real data into `unhandled` silently.
    # The wire contract lists it as optional; this used to require it.
    required = ("kind", "hk_uuid", "type_identifier", "start", "end", "value",
                "source_revision")
    missing = _required(sample, required, f"samples[{index}]")
    if missing:
        _unhandled(unhandled, index,
                   f"missing required field(s): {', '.join(missing)}")
        return
    kind = sample["kind"]
    type_identifier = sample["type_identifier"]
    if kind not in ("quantity", "category"):
        _unhandled(unhandled, index, f"unknown sample kind {kind!r}")
        return
    if kind == "quantity" and "unit" not in sample:
        _unhandled(unhandled, index, "quantity sample is missing unit")
        return
    if kind == "category" and sample.get("unit") is not None:
        _unhandled(unhandled, index, "category unit must be null when present")
        return
    if not all(_text(sample.get(field)) for field in ("hk_uuid", "type_identifier")):
        _unhandled(unhandled, index, "missing or invalid identity")
        return
    start_dt, end_dt = _parse_dt(sample["start"]), _parse_dt(sample["end"])
    if start_dt is None or end_dt is None or end_dt < start_dt:
        _unhandled(unhandled, index, "unparseable or inverted start/end")
        return

    revision = sample["source_revision"]
    # `device` is absent for a great many real HealthKit samples — the watch
    # writes one, a manual entry does not. Absent and null are both fine and
    # mean "no device", not "malformed".
    sample_device = sample.get("device")
    if not isinstance(revision, dict):
        _unhandled(unhandled, index, "source_revision is not an object")
        return
    if sample_device is not None and not isinstance(sample_device, dict):
        _unhandled(unhandled, index, "device is present but is not an object")
        return
    # These are part of the sample's shape, so an unknown nested field is still
    # a whole-batch rejection rather than point attrition.
    _reject_unknown(revision, _REVISION_FIELDS,
                    f"samples[{index}].source_revision")
    if sample_device is not None:
        _reject_unknown(sample_device, _SAMPLE_DEVICE_FIELDS,
                        f"samples[{index}].device")
    if not all(_text(revision.get(field)) for field in _REVISION_REQUIRED):
        _unhandled(unhandled, index,
                   "source_revision needs a non-empty source_name and bundle_id")
        return

    source = revision["source_name"]
    if kind == "category" and not isinstance(sample["value"], str):
        _unhandled(unhandled, index, "category value is not a string")
        return
    info_kind, metrics = _type_info(type_identifier, sample["value"])
    if info_kind is None:
        _unhandled(unhandled, index,
                   f"unknown type_identifier {type_identifier!r}")
        return
    if not metrics:
        _unhandled(unhandled, index,
                   f"unknown category value {sample['value']!r} for {type_identifier!r}")
        return
    if kind == "quantity" and info_kind != "quantity":
        _unhandled(unhandled, index, "quantity kind does not match type_identifier")
        return
    if kind == "category" and info_kind == "quantity":
        _unhandled(unhandled, index, "category kind does not match type_identifier")
        return

    revision_json = _revision_json(revision)
    if info_kind == "quantity":
        raw_value = _number(sample["value"])
        if raw_value is None:
            _unhandled(unhandled, index, "quantity value is not a finite number")
            return
        raw_unit = sample.get("unit")
        if raw_unit is not None and not isinstance(raw_unit, str):
            _unhandled(unhandled, index, "quantity unit is not a string")
            return
        metric = metrics[0]
        try:
            convert, unit = nz.unit_converter(metric, raw_unit)
            # HealthKit-specific: '%' quantities arrive as a 0–1 ratio. Most are
            # recovered by value; walking asymmetry has to be keyed on the type,
            # because sub-1% readings there are real. See normalize (#143).
            value = nz.hk_canonical_value(type_identifier, metric,
                                          convert(raw_value))
        except nz.UnitError as exc:
            _unhandled(unhandled, index, f"{exc}; point dropped")
            return
        row = _record(metric, value, unit, start_dt, end_dt, source,
                      sample["hk_uuid"], type_identifier, revision_json, device_id,
                      source_value=sample["value"], source_metric=type_identifier,
                      point_index=index)
        records.append(row)
        pairs.add((metric, row["local_date"]))
        return

    # Category samples are interval/event data. Sleep is the one category
    # family whose canonical rows must retain a numeric duration for derive.py;
    # other category rows follow the existing category encodings in normalize.
    if info_kind == "sleep":
        value = (end_dt - start_dt).total_seconds() / 60.0
        unit = "min"
    else:
        spec = nz.HK_CATEGORY[type_identifier]
        if spec["mode"] == "duration":
            value = (end_dt - start_dt).total_seconds() / 60.0
            unit = "min"
        elif spec["mode"] == "flag":
            value = 1.0 if sample["value"] in spec.get("positive", set()) else 0.0
            unit = "count"
        else:
            value, unit = 1.0, "count"
    for metric in metrics:
        row = _record(metric, value, unit, start_dt, end_dt, source,
                      sample["hk_uuid"], type_identifier, revision_json, device_id,
                      source_value=sample["value"],
                      source_metric=f"{type_identifier}:{metric}",
                      point_index=index)
        records.append(row)
        pairs.add((metric, row["local_date"]))


def _context_flags(mapping: dict, where: str) -> tuple[int | None, str | None]:
    """The (is_indoor, fitness_machine) a workout or backfill entry states.

    ``is_indoor`` is a JSON boolean or null; it is stored as 1, 0 or None, and
    a number, string or anything else is refused (``1`` is not ``true``).
    ``fitness_machine`` is a machine kind or null, reduced to the stored
    vocabulary by :func:`normalize.fitness_machine_kind`. A missing key is the
    same as null: nothing is stated.
    """
    raw_indoor = mapping.get("is_indoor")
    if raw_indoor is None:
        is_indoor = None
    elif isinstance(raw_indoor, bool):
        is_indoor = int(raw_indoor)
    else:
        raise PayloadError(f"{where}.is_indoor must be true, false or null")
    raw_machine = mapping.get("fitness_machine")
    if raw_machine is None:
        machine = None
    else:
        machine = nz.fitness_machine_kind(raw_machine)
        if machine is None:
            raise PayloadError(
                f"{where}.fitness_machine must be a machine kind of at most "
                f"{nz.FITNESS_MACHINE_MAX_LENGTH} letters, digits, spaces, "
                "'.', '_' or '-', or null")
    return is_indoor, machine


def _parse_workout(workout: dict, index: int, workouts: list[dict],
                   workout_dates: set[str], unhandled: list[str]) -> None:
    required = ("hk_uuid", "workout_activity_type", "start", "end",
                "duration_min", "source_revision")
    missing = _required(workout, required, f"workouts[{index}]")
    if missing:
        _workout_unhandled(unhandled, index,
                           f"missing required field(s): {', '.join(missing)}")
        return
    if not all(_text(workout.get(field))
               for field in ("hk_uuid", "workout_activity_type")):
        _workout_unhandled(unhandled, index, "missing or invalid identity")
        return

    start_dt, end_dt = _parse_dt(workout["start"]), _parse_dt(workout["end"])
    if start_dt is None or end_dt is None or end_dt < start_dt:
        _workout_unhandled(unhandled, index, "unparseable or inverted start/end")
        return

    duration_min = _json_number(workout["duration_min"])
    if duration_min is None or duration_min < 0:
        _workout_unhandled(unhandled, index,
                           "duration_min is not a non-negative finite number")
        return

    revision = workout["source_revision"]
    if not isinstance(revision, dict):
        _workout_unhandled(unhandled, index, "source_revision is not an object")
        return
    _reject_unknown(revision, _REVISION_FIELDS,
                    f"workouts[{index}].source_revision")
    if not all(_text(revision.get(field)) for field in _REVISION_REQUIRED):
        _workout_unhandled(
            unhandled, index,
            "source_revision needs a non-empty source_name and bundle_id")
        return

    optional_numbers: dict[str, float | None] = {}
    for field in ("energy_kcal", "distance_mi", "avg_heart_rate", "max_heart_rate"):
        if field not in workout or workout[field] is None:
            optional_numbers[field] = None
            continue
        value = _json_number(workout[field])
        if value is None:
            _workout_unhandled(unhandled, index,
                               f"{field} is not a finite number or null")
            return
        optional_numbers[field] = value

    elevation_present = (
        "elevation_ascended_m" in workout or
        "elevation_descended_m" in workout
    )
    elevation_numbers: dict[str, float | None] = {}
    for field in ("elevation_ascended_m", "elevation_descended_m"):
        if field not in workout or workout[field] is None:
            elevation_numbers[field] = None
            continue
        value = _json_number(workout[field])
        if value is None or value < 0:
            raise PayloadError(
                f"payload.workouts[{index}].{field} must be a finite non-negative number or null"
            )
        elevation_numbers[field] = value

    # Absent and null both mean "not stated" (the phone's Codable omits a nil
    # key), exactly as for distance_mi above. A key that IS stated but of the
    # wrong type refuses the payload, as a malformed elevation field does.
    is_indoor, fitness_machine = _context_flags(
        workout, f"payload.workouts[{index}]")

    start_utc, end_utc = nz.to_utc_iso(start_dt), nz.to_utc_iso(end_dt)
    workout_type = nz.workout_label(workout["workout_activity_type"])
    row = {
        "workout_type": workout_type,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "local_date": nz.local_date_of(start_dt),
        "duration_min": duration_min,
        "energy_kcal": optional_numbers["energy_kcal"],
        "distance_mi": optional_numbers["distance_mi"],
        "unit_distance": "mi" if "distance_mi" in workout
        and workout["distance_mi"] is not None else None,
        "source": revision["source_name"],
        # The live path stores packed route telemetry in workout_routes. The
        # retired export/backfill path may still populate the legacy route_ref.
        "route_ref": None,
        "avg_heart_rate": optional_numbers["avg_heart_rate"],
        "max_heart_rate": optional_numbers["max_heart_rate"],
        "elevation_ascended_m": None,
        "elevation_descended_m": None,
        "elevation_source": None,
        "is_indoor": is_indoor,
        "fitness_machine": fitness_machine,
        "dedupe_key": db.workout_key(workout_type, start_utc, end_utc),
        "hk_uuid": workout["hk_uuid"],
    }
    if elevation_present:
        row.update({
            "elevation_ascended_m": elevation_numbers["elevation_ascended_m"],
            "elevation_descended_m": elevation_numbers["elevation_descended_m"],
            "elevation_source": (
                "device_metadata"
                if any(value is not None for value in elevation_numbers.values())
                else None
            ),
        })
    workouts.append(row)
    workout_dates.add(row["local_date"])


def _parse_workout_elevation(entry: dict, index: int,
                             entries: list[dict]) -> None:
    """Parse the strict, one-time workout elevation backfill section."""
    _reject_unknown(entry, _WORKOUT_ELEVATION_FIELDS,
                    f"payload.workout_elevation[{index}]")
    missing = _required(
        entry, ("hk_uuid", "start", "end", "source_name",
                "elevation_ascended_m", "elevation_descended_m"),
        f"workout_elevation[{index}]",
    )
    if missing:
        raise PayloadError(
            f"payload.workout_elevation[{index}] is missing required field(s): "
            f"{', '.join(missing)}"
        )
    if entry["hk_uuid"] is not None and not _text(entry["hk_uuid"]):
        raise PayloadError(
            f"payload.workout_elevation[{index}].hk_uuid must be a string or null"
        )
    if not _text(entry["source_name"]):
        raise PayloadError(
            f"payload.workout_elevation[{index}].source_name must be a non-empty string"
        )
    start_dt, end_dt = _parse_dt(entry["start"]), _parse_dt(entry["end"])
    if start_dt is None or end_dt is None or end_dt <= start_dt:
        raise PayloadError(
            f"payload.workout_elevation[{index}] has unparseable or inverted start/end"
        )
    values: dict[str, float | None] = {}
    for field in ("elevation_ascended_m", "elevation_descended_m"):
        value = entry[field]
        if value is None:
            values[field] = None
            continue
        number = _json_number(value)
        if number is None or number < 0:
            raise PayloadError(
                f"payload.workout_elevation[{index}].{field} must be a finite non-negative number or null"
            )
        values[field] = number
    entries.append({
        "hk_uuid": entry["hk_uuid"],
        "start_utc": nz.to_utc_iso(start_dt),
        "end_utc": nz.to_utc_iso(end_dt),
        "source_name": entry["source_name"],
        **values,
    })


def _parse_workout_context(entry: dict, index: int,
                           entries: list[dict]) -> None:
    """Parse the strict, one-time workout context backfill section.

    Like workout_elevation, all six keys are required and a missing value is
    an explicit null: this section exists only for phones that know it, so
    there is no older shape to stay compatible with.
    """
    where = f"payload.workout_context[{index}]"
    _reject_unknown(entry, _WORKOUT_CONTEXT_FIELDS, where)
    missing = _required(
        entry, ("hk_uuid", "start", "end", "source_name",
                "is_indoor", "fitness_machine"),
        f"workout_context[{index}]",
    )
    if missing:
        raise PayloadError(
            f"{where} is missing required field(s): {', '.join(missing)}")
    if entry["hk_uuid"] is not None and not _text(entry["hk_uuid"]):
        raise PayloadError(f"{where}.hk_uuid must be a string or null")
    if not _text(entry["source_name"]):
        raise PayloadError(f"{where}.source_name must be a non-empty string")
    start_dt, end_dt = _parse_dt(entry["start"]), _parse_dt(entry["end"])
    if start_dt is None or end_dt is None or end_dt <= start_dt:
        raise PayloadError(f"{where} has unparseable or inverted start/end")
    is_indoor, machine = _context_flags(entry, where)
    entries.append({
        "hk_uuid": entry["hk_uuid"],
        "start_utc": nz.to_utc_iso(start_dt),
        "end_utc": nz.to_utc_iso(end_dt),
        "source_name": entry["source_name"],
        "is_indoor": is_indoor,
        "fitness_machine": machine,
    })


def _parse_daily_total(total: dict, index: int, device_id: str,
                       daily_totals: list[dict], daily_total_dates: set[str],
                       unhandled: _Unhandled) -> None:
    unhandled.context = total
    required = ("type_identifier", "local_date", "value", "unit", "interval",
                "state", "queried_at")
    missing = _required(total, required, f"daily_totals[{index}]")
    if missing:
        _daily_total_unhandled(
            unhandled, index,
            f"missing required field(s): {', '.join(missing)}")
        return
    if not _text(total["type_identifier"]):
        _daily_total_unhandled(unhandled, index,
                               "type_identifier must be a non-empty string")
        return
    if not _text(total["local_date"]):
        _daily_total_unhandled(unhandled, index,
                               "local_date must be a non-empty string")
        return
    try:
        parsed_date = date.fromisoformat(total["local_date"])
    except (TypeError, ValueError):
        parsed_date = None
    if parsed_date is None or parsed_date.isoformat() != total["local_date"]:
        _daily_total_unhandled(unhandled, index,
                               "local_date must be YYYY-MM-DD")
        return
    value = _json_number(total["value"])
    if value is None or value < 0:
        _daily_total_unhandled(
            unhandled, index,
            "value is not a non-negative finite number")
        return
    if not _text(total["unit"]):
        _daily_total_unhandled(unhandled, index,
                               "unit must be a non-empty string")
        return
    if total["interval"] != "day":
        _daily_total_unhandled(unhandled, index,
                               "interval must be 'day'")
        return
    if total["state"] not in ("provisional", "settled"):
        _daily_total_unhandled(unhandled, index,
                               "state must be 'provisional' or 'settled'")
        return
    queried_at = _parse_dt(total["queried_at"])
    if queried_at is None:
        _daily_total_unhandled(unhandled, index,
                               "queried_at must be an aware ISO timestamp")
        return

    type_identifier = total["type_identifier"]
    if type_identifier not in nz.HK_QUANTITY:
        _daily_total_unhandled(
            unhandled, index,
            f"unknown type_identifier {type_identifier!r}")
        return
    metric = nz.hk_quantity_to_canonical(type_identifier)
    if metric not in DAILY_TOTAL_METRICS:
        # Every accepted total is applied as a SUM override downstream, so
        # only the consolidated-statistics metrics may pass.
        _daily_total_unhandled(
            unhandled, index,
            f"type_identifier {type_identifier!r} is not a daily total metric")
        return
    try:
        convert, unit = nz.unit_converter(metric, total["unit"])
        value = nz.hk_canonical_value(type_identifier, metric, convert(value))
    except nz.UnitError as exc:
        _daily_total_unhandled(unhandled, index, f"{exc}; point dropped")
        return

    daily_totals.append({
        "metric": metric,
        "local_date": total["local_date"],
        "value": value,
        "unit": unit,
        "interval": total["interval"],
        "state": total["state"],
        "device_id": device_id,
        "queried_at": total["queried_at"],
        "_point_index": index,
    })
    daily_total_dates.add(total["local_date"])


def _daily_stat_unhandled(unhandled: list[str], index: int, reason: str) -> None:
    unhandled.append(f"daily_stats[{index}]: {reason}")


def _parse_daily_stat(stat: dict, index: int, device_id: str,
                      daily_stats: list[dict], unhandled: _Unhandled) -> None:
    required = ("type_identifier", "local_date", "value", "unit", "statistic",
                "queried_at")
    missing = _required(stat, required, f"daily_stats[{index}]")
    if missing:
        _daily_stat_unhandled(
            unhandled, index,
            f"missing required field(s): {', '.join(missing)}")
        return
    if not _text(stat["type_identifier"]):
        _daily_stat_unhandled(unhandled, index,
                              "type_identifier must be a non-empty string")
        return
    type_identifier = stat["type_identifier"]
    if type_identifier not in nz.HK_QUANTITY:
        _daily_stat_unhandled(
            unhandled, index,
            f"unknown type_identifier {type_identifier!r}")
        return
    metric = nz.hk_quantity_to_canonical(type_identifier)
    if metric not in DAILY_STAT_METRICS:
        # A statistic is applied to daily_metrics as the day's value, so only
        # the metrics named in DAILY_STAT_METRICS may pass. Refused, not counted.
        raise PayloadError(
            f"daily_stats[{index}]: type_identifier {type_identifier!r} is not "
            "a daily statistic metric; refused")
    if stat["statistic"] != DAILY_STAT_METRICS[metric]:
        raise PayloadError(
            f"daily_stats[{index}]: statistic {stat['statistic']!r} is not the "
            f"statistic for {metric} ({DAILY_STAT_METRICS[metric]!r}); refused")
    if not _text(stat["local_date"]):
        _daily_stat_unhandled(unhandled, index,
                              "local_date must be a non-empty string")
        return
    try:
        parsed_date = date.fromisoformat(stat["local_date"])
    except (TypeError, ValueError):
        parsed_date = None
    if parsed_date is None or parsed_date.isoformat() != stat["local_date"]:
        _daily_stat_unhandled(unhandled, index, "local_date must be YYYY-MM-DD")
        return
    value = _json_number(stat["value"])
    if value is None or value < 0:
        _daily_stat_unhandled(
            unhandled, index, "value is not a non-negative finite number")
        return
    if not _text(stat["unit"]):
        _daily_stat_unhandled(unhandled, index,
                              "unit must be a non-empty string")
        return
    queried_at = _parse_dt(stat["queried_at"])
    if queried_at is None:
        _daily_stat_unhandled(unhandled, index,
                              "queried_at must be an aware ISO timestamp")
        return
    try:
        convert, unit = nz.unit_converter(metric, stat["unit"])
        value = nz.hk_canonical_value(type_identifier, metric, convert(value))
    except nz.UnitError as exc:
        _daily_stat_unhandled(unhandled, index, f"{exc}; point dropped")
        return

    daily_stats.append({
        "metric": metric,
        "local_date": stat["local_date"],
        "value": value,
        "unit": unit,
        "statistic": stat["statistic"],
        "device_id": device_id,
        "queried_at": stat["queried_at"],
        "_point_index": index,
    })


def _rounded_coordinate(value: Any, field: str, index: int) -> float | None:
    if value is None:
        return None
    number = _json_number(value)
    if number is None:
        raise PayloadError(f"payload.workout_routes[{index}].{field} must be a finite JSON number or null")
    try:
        decimal = Decimal(str(value))
        rounded = decimal.quantize(Decimal("0.1"))
    except (InvalidOperation, ValueError):
        raise PayloadError(
            f"payload.workout_routes[{index}].{field} must have at most 1 decimal place"
        ) from None
    if decimal != rounded:
        raise PayloadError(
            f"payload.workout_routes[{index}].{field} must have at most 1 decimal place"
        )
    if field == "start_lat_1dp" and not -90 <= number <= 90:
        raise PayloadError(f"payload.workout_routes[{index}].{field} is out of range")
    if field == "start_lon_1dp" and not -180 <= number <= 180:
        raise PayloadError(f"payload.workout_routes[{index}].{field} is out of range")
    return round(number, 1)


def _parse_workout_route(route: dict, index: int, routes: list[dict],
                         route_dates: set[str]) -> None:
    required = ("hk_route_uuid", "start", "end", "source_name", "points")
    missing = _required(route, required, f"workout_routes[{index}]")
    if missing:
        raise PayloadError(
            f"payload.workout_routes[{index}] is missing required field(s): "
            f"{', '.join(missing)}")
    if not _text(route["hk_route_uuid"]) or not _text(route["source_name"]):
        raise PayloadError(
            f"payload.workout_routes[{index}] requires non-empty hk_route_uuid and source_name")
    start_dt, end_dt = _parse_dt(route["start"]), _parse_dt(route["end"])
    if start_dt is None or end_dt is None or end_dt < start_dt:
        raise PayloadError(f"payload.workout_routes[{index}] has unparseable or inverted start/end")
    if "workout_hk_uuid" in route and route["workout_hk_uuid"] is not None \
            and not _text(route["workout_hk_uuid"]):
        raise PayloadError(
            f"payload.workout_routes[{index}].workout_hk_uuid must be a string or null")
    start_lat = _rounded_coordinate(route.get("start_lat_1dp"), "start_lat_1dp", index)
    start_lon = _rounded_coordinate(route.get("start_lon_1dp"), "start_lon_1dp", index)
    if (start_lat is None) != (start_lon is None):
        raise PayloadError(
            f"payload.workout_routes[{index}] must provide both start coordinates or neither")

    points = _mapping(route["points"], f"payload.workout_routes[{index}].points")
    _reject_unknown(points, _ROUTE_POINT_FIELDS,
                    f"payload.workout_routes[{index}].points")
    missing = _required(
        points,
        ("t_offset_s", "altitude_m", "vertical_accuracy_m", "horizontal_accuracy_m"),
        f"payload.workout_routes[{index}].points",
    )
    if missing:
        raise PayloadError(
            f"payload.workout_routes[{index}].points is missing required field(s): "
            f"{', '.join(missing)}")
    arrays: dict[str, list[float]] = {}
    lengths = set()
    for field in _ROUTE_POINT_FIELDS:
        values = _list(points[field], f"payload.workout_routes[{index}].points.{field}")
        if len(values) > 20_000:
            raise PayloadError(f"payload.workout_routes[{index}] has more than 20000 points")
        parsed_values: list[float] = []
        for point_index, value in enumerate(values):
            number = _json_number(value)
            if number is None:
                raise PayloadError(
                    f"payload.workout_routes[{index}].points.{field}[{point_index}] "
                    "must be a finite JSON number")
            if field == "t_offset_s" and number < 0:
                raise PayloadError(
                    f"payload.workout_routes[{index}].points.t_offset_s[{point_index}] "
                    "must be non-negative")
            parsed_values.append(number)
        arrays[field] = parsed_values
        lengths.add(len(parsed_values))
    if len(lengths) != 1:
        raise PayloadError(f"payload.workout_routes[{index}].points arrays must have equal length")
    n_points = lengths.pop()
    routes.append({
        "hk_route_uuid": route["hk_route_uuid"],
        "start_utc": nz.to_utc_iso(start_dt),
        "end_utc": nz.to_utc_iso(end_dt),
        "source_name": route["source_name"],
        "workout_hk_uuid": route.get("workout_hk_uuid"),
        "start_lat_1dp": start_lat,
        "start_lon_1dp": start_lon,
        "points": arrays,
        "n_points": n_points,
    })
    route_dates.add(nz.local_date_of(start_dt))


def parse_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return canonical rows, advanceable anchors, and envelope IDs.

    Unsupported protocol versions fail the whole payload. Unsupported anchor
    types remain visible in ``anchor_results`` but are excluded from the
    advanceable ``anchors`` collection.
    """
    envelope = _mapping(payload, "payload")
    _reject_unknown(envelope, _TOP_FIELDS, "payload")
    required = ("protocol_version", "device", "app_version", "batch_id",
                "batch_sequence", "sent_at", "anchors", "samples",
                "deletions", "workouts")
    missing = _required(envelope, required, "payload")
    if missing:
        raise PayloadError(
            f"payload is missing required envelope field(s): {', '.join(missing)}")
    if envelope["protocol_version"] != 1:
        raise PayloadError(f"unsupported protocol_version {envelope['protocol_version']!r}")
    history_backfill = envelope.get("history_backfill", False)
    if not isinstance(history_backfill, bool):
        raise PayloadError("payload.history_backfill must be a boolean")
    if history_backfill:
        carried = [name for name in _BACKFILL_FORBIDDEN_FIELDS if envelope.get(name)]
        if carried:
            raise PayloadError(
                "history_backfill batch may carry only daily_totals; refused "
                f"non-empty field(s): {', '.join(carried)}")
    if envelope.get("daily_stats") and not history_backfill:
        raise PayloadError(
            "daily_stats is accepted only in a history_backfill batch (#696)")
    device = _mapping(envelope["device"], "payload.device")
    _reject_unknown(device, _DEVICE_FIELDS, "payload.device")
    if not all(_text(device.get(field)) for field in _DEVICE_FIELDS):
        raise PayloadError("payload.device requires non-empty id, name, and model")
    if not all(_text(envelope.get(field)) for field in ("app_version", "batch_id", "sent_at")):
        raise PayloadError("payload app_version, batch_id, and sent_at must be strings")
    if (isinstance(envelope["batch_sequence"], bool)
            or not isinstance(envelope["batch_sequence"], int)
            or envelope["batch_sequence"] < 0):
        raise PayloadError("payload.batch_sequence must be a non-negative integer")

    anchors_wire = _list(envelope["anchors"], "payload.anchors")
    anchors: list[dict] = []
    anchor_results: list[dict] = []
    rejected_anchors: list[dict] = []
    unhandled = _Unhandled(batch_id=envelope["batch_id"],
                           device_id=device["id"])
    for i, anchor in enumerate(anchors_wire):
        anchor = _mapping(anchor, f"payload.anchors[{i}]")
        _reject_unknown(anchor, _ANCHOR_FIELDS, f"payload.anchors[{i}]")
        missing = _required(anchor, ("type_identifier", "from", "to"),
                            f"payload.anchors[{i}]")
        if missing:
            raise PayloadError(
                f"payload.anchors[{i}] is missing required field(s): "
                f"{', '.join(missing)}")
        if not _text(anchor["type_identifier"]):
            raise PayloadError(f"payload.anchors[{i}].type_identifier must be a string")
        if anchor["from"] is not None and not _text(anchor["from"]):
            raise PayloadError(f"payload.anchors[{i}].from must be a string or null")
        if not _text(anchor["to"]):
            raise PayloadError(f"payload.anchors[{i}].to must be a string")
        if not _anchor_type_supported(anchor["type_identifier"]):
            reason = (
                f"unknown type_identifier {anchor['type_identifier']!r}; "
                "anchor is not advanceable"
            )
            unhandled.append(
                f"anchors[{i}]: unknown type_identifier {anchor['type_identifier']!r}"
            )
            rejected_anchors.append(anchor)
            anchor_results.append({
                "index": i,
                "type_identifier": anchor["type_identifier"],
                "accepted": False,
                "reason": reason,
            })
        else:
            anchors.append(anchor)
            anchor_results.append({
                "index": i,
                "type_identifier": anchor["type_identifier"],
                "accepted": True,
            })

    deletions = _list(envelope["deletions"], "payload.deletions")
    for i, deletion in enumerate(deletions):
        deletion = _mapping(deletion, f"payload.deletions[{i}]")
        _reject_unknown(deletion, _DELETION_FIELDS, f"payload.deletions[{i}]")
        missing = _required(deletion, ("hk_uuid", "type_identifier"),
                            f"payload.deletions[{i}]")
        if missing:
            raise PayloadError(
                f"payload.deletions[{i}] is missing required field(s): "
                f"{', '.join(missing)}")
        if not _text(deletion["hk_uuid"]) or not _text(deletion["type_identifier"]):
            raise PayloadError(f"payload.deletions[{i}] has invalid identity")
        if (deletion["type_identifier"] not in nz.HK_QUANTITY
                and deletion["type_identifier"] != nz.HK_SLEEP_TYPE_IDENTIFIER
                and deletion["type_identifier"] != _HK_WORKOUT_ROUTE_TYPE_IDENTIFIER
                and deletion["type_identifier"] not in nz.HK_CATEGORY):
            unhandled.append(
                f"deletions[{i}]: unknown type_identifier {deletion['type_identifier']!r}"
            )

    samples = _list(envelope["samples"], "payload.samples")
    records: list[dict] = []
    pairs: set[tuple[str, str]] = set()
    # Unknown sample fields reject the batch before any point can be emitted.
    for i, sample in enumerate(samples):
        if not isinstance(sample, dict):
            unhandled.context = None
            _unhandled(unhandled, i, "sample is not an object")
            continue
        sample = _mapping(sample, f"payload.samples[{i}]")
        _reject_unknown(sample, _SAMPLE_FIELDS, f"payload.samples[{i}]")
        _parse_sample(sample, i, device["id"], records, pairs, unhandled)

    workouts = _list(envelope["workouts"], "payload.workouts")
    parsed_workouts: list[dict] = []
    workout_dates: set[str] = set()
    for i, workout in enumerate(workouts):
        if not isinstance(workout, dict):
            raise PayloadError(f"payload.workouts[{i}] must be a JSON object")
        _reject_unknown(workout, _WORKOUT_FIELDS, f"payload.workouts[{i}]")
        _parse_workout(workout, i, parsed_workouts, workout_dates, unhandled)
    workout_elevation_present = "workout_elevation" in envelope
    workout_elevation_wire = _list(
        envelope.get("workout_elevation", []), "payload.workout_elevation"
    )
    workout_elevation: list[dict] = []
    for i, entry in enumerate(workout_elevation_wire):
        if not isinstance(entry, dict):
            raise PayloadError(
                f"payload.workout_elevation[{i}] must be a JSON object"
            )
        _parse_workout_elevation(entry, i, workout_elevation)
    workout_context_present = "workout_context" in envelope
    workout_context_wire = _list(
        envelope.get("workout_context", []), "payload.workout_context"
    )
    workout_context: list[dict] = []
    for i, entry in enumerate(workout_context_wire):
        if not isinstance(entry, dict):
            raise PayloadError(
                f"payload.workout_context[{i}] must be a JSON object"
            )
        _parse_workout_context(entry, i, workout_context)
    characteristics = _parse_characteristics(
        envelope.get("characteristics", {}))
    daily_totals_wire = _list(envelope.get("daily_totals", []),
                              "payload.daily_totals")
    daily_totals: list[dict] = []
    daily_total_dates: set[str] = set()
    for i, total in enumerate(daily_totals_wire):
        if not isinstance(total, dict):
            raise PayloadError(f"payload.daily_totals[{i}] must be a JSON object")
        _reject_unknown(total, _DAILY_TOTAL_FIELDS,
                        f"payload.daily_totals[{i}]")
        _parse_daily_total(total, i, device["id"], daily_totals,
                           daily_total_dates, unhandled)
    daily_stats_wire = _list(envelope.get("daily_stats", []),
                             "payload.daily_stats")
    daily_stats: list[dict] = []
    for i, stat in enumerate(daily_stats_wire):
        if not isinstance(stat, dict):
            raise PayloadError(f"payload.daily_stats[{i}] must be a JSON object")
        _reject_unknown(stat, _DAILY_STAT_FIELDS,
                        f"payload.daily_stats[{i}]")
        _parse_daily_stat(stat, i, device["id"], daily_stats, unhandled)
    routes_present = "workout_routes" in envelope
    routes_wire = _list(envelope.get("workout_routes", []),
                        "payload.workout_routes")
    parsed_routes: list[dict] = []
    route_dates: set[str] = set()
    for i, route in enumerate(routes_wire):
        if not isinstance(route, dict):
            raise PayloadError(f"payload.workout_routes[{i}] must be a JSON object")
        _reject_unknown(route, _ROUTE_FIELDS, f"payload.workout_routes[{i}]")
        _parse_workout_route(route, i, parsed_routes, route_dates)
    return {
        "records": records,
        "workouts": parsed_workouts,
        "workout_dates": workout_dates,
        "workout_elevation": workout_elevation,
        "workout_elevation_present": workout_elevation_present,
        "workout_context": workout_context,
        "workout_context_present": workout_context_present,
        "characteristics": characteristics,
        "daily_totals": daily_totals,
        "daily_total_dates": daily_total_dates,
        "daily_stats": daily_stats,
        "history_backfill": history_backfill,
        "history_waiting": _parse_history_waiting(envelope),
        "workout_routes": parsed_routes,
        "route_dates": route_dates,
        "routes_present": routes_present,
        "pairs": pairs,
        "unhandled": unhandled,
        "rejections": unhandled.rejections,
        "deletions": deletions,
        "anchors": anchors,
        "rejected_anchors": rejected_anchors,
        "anchor_results": anchor_results,
        "batch_id": envelope["batch_id"],
        "batch_sequence": envelope["batch_sequence"],
        "device_id": device["id"],
    }
