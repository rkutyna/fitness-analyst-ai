"""Health MCP server — curated, parameterized, read-only-by-default tools over
stdio so the agent can spawn it. The agent reaches the DB ONLY through these tools
(no raw SQL). Every tool computes server-side on a bounded copy and returns a
COMPACT summary — never a huge raw result set.

Computation model: each tool runs a bounded query, computes with SQL/numpy, and
returns small structured JSON (stats, trends, <=~400 points). The model reasons
over the summary; the firehose never enters its context.

Run:  python -m health_advisor.mcp_server --vault PATH   (stdio)

There is no module-global server and no module-global database path. Each tool
below is a plain function whose first parameter is the session's VaultContext;
`build_server(ctx)` binds them to one session and returns a FastMCP for it. One
process can therefore serve two users at once without either of them being able
to reach the other's vault, which a module global made impossible (T-003).
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import sqlite3
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

import numpy as np
from mcp.server.fastmcp import FastMCP

from . import analysis as A
from . import correlate as C
from . import benchmark
from . import dates
from . import db
from . import food as fd
from . import hr_load as HL
from . import metrics as mx
from . import normalize as nz
from . import running_form as RF
from . import sleep_regularity as SR
from . import subjective as subj
from . import vault as V
from .context import RAW_SAMPLES, VaultContext

# Every tool is registered here as an unbound function taking the session's
# vault as its first argument. Nothing is bound to a server or a path at import
# time — that binding is what `build_server` does, once per session.
_TOOLS: list = []


def tool(fn):
    """Mark a function as one of this server's tools. First parameter is `ctx`."""
    _TOOLS.append(fn)
    return fn


def _bind(fn, ctx: VaultContext):
    """The tool as the model sees it: `ctx` bound away and out of the schema.

    FastMCP derives each tool's JSON schema from the signature, so the bound
    function must not advertise `ctx` — naming a vault is not the model's
    business. Setting `__signature__` also stops `inspect.signature` from
    following `functools.wraps`'s `__wrapped__` back to the unbound function,
    which would put the parameter straight back into the schema. `__wrapped__`
    itself is kept, so `inspect.unwrap(bound)` still names the real tool.
    """
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def bound(*args, **kwargs):
        return fn(ctx, *args, **kwargs)

    bound.__signature__ = sig.replace(parameters=list(sig.parameters.values())[1:])
    return bound


def build_tools(ctx: VaultContext) -> dict:
    """`{name: callable}` for one session. Calling one reads that vault, only."""
    return {fn.__name__: _bind(fn, ctx) for fn in _TOOLS}


def build_server(ctx: VaultContext, *, name: str = "health-advisor",
                 include: "frozenset[str] | tuple[str, ...] | None" = None,
                 tools: "dict | None" = None) -> FastMCP:
    """A FastMCP bound to one session. `include` narrows the surface — the
    researcher gets a strict subset (llm.RESEARCHER_TOOLS), and D5 wants that
    asymmetry expressed here rather than enforced by convention elsewhere.

    `tools` is an explicit `{name: callable}` mapping to register instead of the
    engine's `build_tools(ctx)`; `include` still filters it. Each callable must
    already be bound to `ctx` (see `build_tools`)."""
    server = FastMCP(name)
    for tool_name, bound in (build_tools(ctx) if tools is None else tools).items():
        if include is not None and tool_name not in include:
            continue
        server.tool()(bound)
    return server

MAX_WORKOUTS = 200

# The scopes build_briefing actually distinguishes. Taken from analysis.py's own
# table so a new scope there cannot be rejected here.
BRIEFING_SCOPES = tuple(A.MOVER_TOPK)

# --------------------------------------------------------------------------- #
# helpers — delegates to metrics.py primitives
# --------------------------------------------------------------------------- #
_r = mx.r


def _literature_figure(name: str) -> dict:
    """Return a cited literature figure without sharing its citation mapping."""
    figure = A.LITERATURE_FIGURES[name]
    return {**figure, "citation": dict(figure["citation"])}


_agg = mx.agg
_value_col = mx.value_col
_anchor_end = mx.anchor_end
_parse_period = mx.parse_period
_parse_range = mx.parse_range
_series = mx.series
_stats = mx.stats
_metric_exists = mx.metric_exists
MAX_SERIES_POINTS = mx.MAX_SERIES_POINTS


def _unknown_metric(metric) -> dict:
    """The refusal every tool returns for a metric the vault does not hold."""
    return {"error": f"unknown metric {metric!r}. Call list_available_metrics."}


def _unit_system(settings) -> str:
    """The vault's declared unit system, from a ``ctx.settings()`` mapping."""
    return settings["unit_system"]


# One source of truth, deliberately not a copy (#215). `metrics` owns which
# fields are in the metric's own unit, which are signed, and which are not
# unit-preserving at all — and `format_presentation` gates on those groups. A
# second list here would have to be kept in step by hand, which is the drift
# shape #53 closed for the numeric tokenizer.
#
# It had already drifted before this line was written: `latest_sd_hours` was
# added to the grouped table in `metrics` and not to the copy here, on the very
# first change after the copy existed. Nothing broke, because that field is
# published directly rather than through the stat loop below — which is exactly
# how this class of defect stays invisible until it isn't.
_PRESENTATION_FIELDS = mx._PRESENTATION_FIELDS


def _add_caveat(node: dict, metric: str) -> None:
    """health_advisor#434: publish the catalogue's caveat (if any) alongside a
    metric's value/summary/series, wherever this metric is the whole node —
    e.g. body_fat_percentage and lean_body_mass are pure functions of
    body_mass on this device and carry no independent information. Mirrors
    `_add_presentation`'s one-source-of-truth pattern: nz.caveat() owns the
    text, this just wires it into the outgoing dict."""
    c = nz.caveat(metric)
    if c:
        node["caveat"] = c


def _add_presentation(node: dict, metric: str, period, value, *, field: str) -> None:
    """Publish the Python-owned rendering as a first-class claim leaf."""
    leaf = mx.presentation_leaf(metric, period, value, field=field)
    if leaf is not None:
        node["presentation"] = leaf


def _add_stat_presentations(node: dict, metric: str, period) -> None:
    """Add leaves for the metric-owned statistics in one result object."""
    leaves = {}
    for field in _PRESENTATION_FIELDS:
        value = node.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            leaf = mx.presentation_leaf(metric, period, value, field=field)
            if leaf is not None:
                leaves[field] = leaf
    if leaves:
        node["presentations"] = leaves




def _n_segments_by_workout(conn, keys: list[str]) -> dict[str, int]:
    """Splits per workout, counted the same way get_workout_segments reports
    them — one partition, not every stored event. A raw COUNT(*) here said 9
    where the detail tool showed 5, which is the kind of contradiction the
    agent resolves by picking one at random."""
    if not keys:
        return {}
    rows = conn.execute(
        f"SELECT workout_key, start_utc, end_utc, duration_min FROM workout_events "
        f"WHERE event_type IN ('segment', 'lap') "
        f"AND workout_key IN ({','.join('?' * len(keys))})", keys).fetchall()
    by_workout: dict[str, list] = {}
    for r in rows:
        by_workout.setdefault(r["workout_key"], []).append(dict(r))
    return {k: len(mx.segment_chains(v)[0]) for k, v in by_workout.items()}


@tool
def mark_workout_not_a_session(ctx: VaultContext, workout_key: str,
                               reason: str = "", source: str = "user",
                               marked_at: str | None = None) -> dict:
    """Mark one stored workout as not a real session.

    This is explicit user correction only: it never deletes or edits the
    device-recorded workout. The stable ``workout_key`` comes from
    ``list_workouts``; ``source`` and ``marked_at`` make the correction
    attributable and durable. Repeating the call is idempotent.
    """
    conn = ctx.connect()
    try:
        db.init_db(conn)
        mark = db.mark_workout_not_a_session(
            conn, workout_key, source=source, reason=reason or None,
            marked_at=marked_at,
        )
        conn.commit()
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    finally:
        conn.close()
    return {"ok": True, **mark}


def _bad_dates(**named: str | None) -> str | None:
    """Validate ISO date parameters, returning an error message or None.

    Every date parameter on every tool goes through this. Relative words
    ('yesterday', 'last week') and impossible dates used to fall through to a
    query that matched nothing and returned "no data" — which the agent
    narrates as "nothing recorded that day". A tool must not confuse "I didn't
    understand you" with "it didn't happen". Pairs named start/end are also
    checked for order.
    """
    for name, value in named.items():
        if value is None:
            continue
        try:
            date.fromisoformat(value)
        except (ValueError, TypeError):
            return (f"{name}={value!r} is not a YYYY-MM-DD date. Dates must be "
                    "explicit — relative words like 'yesterday' are not resolved here.")
    start, end = named.get("start"), named.get("end")
    if start and end and start > end:
        return f"start={start!r} is after end={end!r}"
    return None


def _as_timezone(local_timezone: str | tzinfo | None) -> tzinfo | None:
    """Resolve a declared IANA zone once at a tool boundary."""
    if local_timezone is None or isinstance(local_timezone, tzinfo):
        return local_timezone
    return ZoneInfo(local_timezone)


def _today(local_timezone: str | tzinfo | None = None) -> date:
    """Return today's date in a declared zone, or the host date if unset."""
    local_tz = _as_timezone(local_timezone)
    return datetime.now(local_tz).date() if local_tz is not None else date.today()


def _session_as_of(ctx: VaultContext) -> str | None:
    """The as-of an ask pinned on this session, or None (downstream #596).

    None is production's case, and every branch keyed on it keeps the tool's
    pre-#596 behaviour exactly, wall clock included."""
    return getattr(ctx, "as_of", None)


def _clamp_to_as_of(ctx: VaultContext, **named: str | None
                    ) -> tuple[dict[str, str | None], dict[str, str]]:
    """Clamp each explicit date argument after the session's as-of to it.

    Returns ``(values, requested)``: the arguments to use, and
    ``{name: the date asked for}`` for each one that was clamped. Only a
    session with an as-of clamps; without one both come back unchanged and
    empty. Call after ``_bad_dates``, so every value is a real day."""
    as_of = _session_as_of(ctx)
    values, requested = dict(named), {}
    if as_of is None:
        return values, requested
    horizon = date.fromisoformat(as_of)
    for name, value in named.items():
        if not isinstance(value, str):
            continue
        try:
            later = date.fromisoformat(value) > horizon
        except ValueError:
            continue                # the tool's own validation reports it
        if later:
            values[name] = as_of
            requested[name] = value
    return values, requested


def _mark_clamped(out: dict, requested: dict[str, str]) -> dict:
    """Say on the result that an explicit date was clamped to the as-of.

    ``requested_dates`` maps each clamped argument to the date asked for. The
    key name is the same on every tool."""
    if requested and isinstance(out, dict) and "error" not in out:
        out["clamped_to_as_of"] = True
        out["requested_dates"] = dict(requested)
    return out


def _clamps_dates(*names: str, pairs: tuple[tuple[str, str], ...] = ()):
    """Clamp a tool's named date arguments to the session's as-of.

    For tools whose dates are plain YYYY-MM-DD arguments and that read nothing
    after them: the arguments are clamped with ``_clamp_to_as_of`` before the
    tool runs and the result is marked with ``_mark_clamped``. A value that is
    not a real day, or a ``(start, end)`` pair in ``pairs`` given in the wrong
    order, leaves the call untouched so the tool's own validation reports it
    exactly as before. Without an as-of the tool is called unchanged.
    ``functools.wraps`` keeps the name, docstring and signature the schema is
    built from."""
    def wrap(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def clamped(ctx, *args, **kwargs):
            if _session_as_of(ctx) is None:
                return fn(ctx, *args, **kwargs)
            try:
                call = sig.bind(ctx, *args, **kwargs)
            except TypeError:
                return fn(ctx, *args, **kwargs)
            given = {n: call.arguments.get(n) for n in names}
            if any(v is not None and _bad_dates(**{n: v})
                   for n, v in given.items()):
                return fn(ctx, *args, **kwargs)
            if any(isinstance(given.get(a), str) and isinstance(given.get(b), str)
                   and given[a] > given[b] for a, b in pairs):
                return fn(ctx, *args, **kwargs)
            values, requested = _clamp_to_as_of(ctx, **given)
            if not requested:
                return fn(ctx, *args, **kwargs)
            for n in requested:
                call.arguments[n] = values[n]
            return _mark_clamped(fn(*call.args, **call.kwargs), requested)
        return clamped
    return wrap


def _clamp_range_spec(ctx: VaultContext, spec: str, name: str = "period"
                      ) -> tuple[str, dict[str, str]]:
    """An explicit 'YYYY-MM-DD:YYYY-MM-DD' window spec, clamped to the as-of.

    A relative spec ('30d') is returned as is: it is anchored on a date that
    already respects the as-of. A malformed spec is also returned as is, so
    the tool's own parser reports it."""
    if _session_as_of(ctx) is None or not isinstance(spec, str) or ":" not in spec:
        return spec, {}
    a, b = (part.strip() for part in spec.split(":", 1))
    try:
        date.fromisoformat(a)
        date.fromisoformat(b)
    except ValueError:
        return spec, {}
    values, requested = _clamp_to_as_of(ctx, start=a, end=b)
    if not requested:
        return spec, {}
    return f"{values['start']}:{values['end']}", {name: spec}


def _metric_anchor(conn, metric: str, ctx: VaultContext) -> str | None:
    """A metric's most recent data day, as of the session.

    Without an as-of this is exactly ``mx.anchor_end`` (production). With one
    it is the metric's latest day on or before ``A.request_as_of``, or that
    day itself when the metric has none by then, so its windows are empty
    rather than anchored after the as-of."""
    if _session_as_of(ctx) is None:
        return _anchor_end(conn, metric)
    through = A.request_as_of(conn, ctx)
    row = conn.execute(
        "SELECT MAX(date) FROM daily_metrics WHERE metric = ? AND date <= ? "
        "AND " + mx.current_daily_metrics_predicate(conn),
        (metric, through)).fetchone()
    return row[0] if row and row[0] else through


def _local_hhmm(utc_iso: str | None,
                local_timezone: str | tzinfo | None = None,
                seconds: bool = False) -> str | None:
    """UTC ISO timestamp -> local wall clock 'HH:MM'.

    An undeclared vault passes None, preserving the historical host-timezone
    behavior. A declared IANA zone or tzinfo makes the rendering per-vault.
    seconds=True gives 'HH:MM:SS' (segment boundaries need the precision).
    """
    if not utc_iso:
        return None
    try:
        dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    local_tz = _as_timezone(local_timezone)
    rendered = dt.astimezone() if local_tz is None else dt.astimezone(local_tz)
    return rendered.strftime("%H:%M:%S" if seconds else "%H:%M")


# --------------------------------------------------------------------------- #
# read tools
# --------------------------------------------------------------------------- #
@tool
def list_available_metrics(ctx: VaultContext) -> dict:
    """List every metric that has data, with its unit, group, aggregation type
    (sum/mean/last), date span and number of days. Call this first to discover
    what can be queried."""
    conn = ctx.read_only()
    settings = ctx.settings()
    unit_system = _unit_system(settings)
    try:
        rows = conn.execute(
            "SELECT metric, MIN(date) f, MAX(date) l, COUNT(*) n, MAX(unit) u "
            "FROM daily_metrics WHERE " + mx.current_daily_metrics_predicate(conn) +
            " GROUP BY metric ORDER BY metric"
        ).fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        cat = nz.CATALOG.get(r["metric"], {})
        unit = cat.get("unit", r["u"])
        _, unit = V.convert_for_unit_system(None, unit, unit_system)
        out.append({
            "metric": r["metric"],
            "group": cat.get("group", "other"),
            "unit": unit,
            "agg": cat.get("agg", "mean"),
            "first_date": r["f"], "last_date": r["l"], "n_days": r["n"],
        })
    return {"count": len(out), "metrics": out}


@tool
def get_daily_series(ctx: VaultContext, metric: str, start: str | None = None, end: str | None = None) -> dict:
    """Daily values for a metric between start and end (YYYY-MM-DD; default = last
    90 days of available data). Automatically uses the right daily aggregate
    (sum for cumulative metrics like steps/energy, average for rates like heart
    rate). A range longer than 400 days is downsampled to Monday-anchored weekly
    buckets reduced the SAME way — a week of steps is that week's total, not its
    daily average. When 'downsampled' is true each point carries 'days'; a point
    with days < 7 is a partial week and must not be compared against a full one.
    Dates must be explicit YYYY-MM-DD — an 'error' comes back otherwise."""
    if err := _bad_dates(start=start, end=end):
        return {"error": err}
    dates_in, clamped = _clamp_to_as_of(ctx, start=start, end=end)
    start, end = dates_in["start"], dates_in["end"]
    unit_system = _unit_system(ctx.settings())
    conn = ctx.read_only()
    try:
        if not _metric_exists(conn, metric):
            return _unknown_metric(metric)
        anchor = end or _metric_anchor(conn, metric, ctx)
        if start is None:
            start = (date.fromisoformat(anchor) - timedelta(days=89)).isoformat()
        dates, vals, unit = _series(conn, metric, start, anchor)
        vals = [V.convert_for_unit_system(v, unit, unit_system)[0]
                for v in vals]
        _, unit = V.convert_for_unit_system(None, unit, unit_system)
    finally:
        conn.close()
    downsampled = False
    points = [{"date": d, "value": _r(v)} for d, v in zip(dates, vals)]
    for point in points:
        _add_presentation(point, metric, point["date"], point["value"],
                          field="value")
    out = {"metric": metric, "unit": unit, "agg": _agg(metric),
           "start": start, "end": anchor}
    _add_caveat(out, metric)
    if len(points) > MAX_SERIES_POINTS:
        # Weekly resample, reduced the same way the metric's dailies are: a
        # weekly MEAN of a cumulative metric is not that week's total.
        downsampled = True
        points = mx.downsample_weekly(dates, vals, _agg(metric))
        for point in points:
            _add_presentation(point, metric, point["date"], point["value"],
                              field="value")
        out["bucket"] = "week"
        out["downsample_agg"] = _agg(metric)
        out["note"] = (
            f"weekly buckets (Monday-anchored), each the {_agg(metric)} of its "
            "days; 'days' < 7 marks a partial week that is not comparable to a "
            "full one")
    result = {**out, "downsampled": downsampled, "n": len(points),
              "points": points}
    if dates and not downsampled:
        # The window's own mean, so "what did I average" is a published
        # figure and never a sum the model does over the points (#558, E).
        # The same statistic, period and rounding summarize_metric publishes
        # for that window, so the two tools agree fact for fact.
        stats = _stats(dates, vals)
        summary = {"metric": metric, "unit": unit,
                   "period": f"{stats['start']}:{stats['end']}",
                   "n_days": stats["n_days"], "mean": stats["mean"]}
        _add_stat_presentations(summary, metric, summary["period"])
        result["window_summary"] = summary
    return _mark_clamped(result, clamped)


@tool
def summarize_metric(ctx: VaultContext, metric: str, period: str = "30d") -> dict:
    """Summarize a metric over a period ('30d','12w','6m','1y','all'). Returns
    mean/median/min/max, recent-vs-baseline change, and a linear trend per week.
    Anchored to the metric's most recent data. A period the server can't parse
    comes back as an 'error' — it is never silently replaced with a default."""
    unit_system = _unit_system(ctx.settings())
    window_spec, clamped = _clamp_range_spec(ctx, period)
    conn = ctx.read_only()
    try:
        if not _metric_exists(conn, metric):
            return _unknown_metric(metric)
        anchor = _metric_anchor(conn, metric, ctx)
        try:
            # parse_range, NOT parse_period: parse_period rejects explicit
            # ranges, yet its own error message tells the caller to "use ... an
            # explicit 'YYYY-MM-DD:YYYY-MM-DD' range". A researcher following
            # that advice got the identical error back and had no way forward.
            start_iso, end_iso = mx.parse_range(window_spec, anchor)
        except ValueError as e:
            return {"error": str(e)}
        dates, vals, unit = _series(conn, metric, start_iso, end_iso)
        vals = [V.convert_for_unit_system(v, unit, unit_system)[0]
                for v in vals]
        _, unit = V.convert_for_unit_system(None, unit, unit_system)
    finally:
        conn.close()
    if not vals:
        empty_out = {"metric": metric, "period": period, "n_days": 0,
                     "note": "no data in this period"}
        _add_caveat(empty_out, metric)
        return _mark_clamped(empty_out, clamped)
    stats = _stats(dates, vals)
    # `stats` already carries the true start/end of the rows it summarised
    # (the first and last dates actually returned by `_series`, i.e.
    # max(requested start, first row date) to min(requested end, last row
    # date)) — no extra DB query needed. Publish THAT as the stat's period,
    # not the caller's raw spec, which can be far wider than the data (an
    # explicit '2020-01-01:2039-12-31' over 60 days of rows must not be
    # labelled as spanning two decades). The raw spec is kept alongside as
    # `requested_period` so nothing is lost.
    published_period = f"{stats['start']}:{stats['end']}"
    out = {"metric": metric, "unit": unit, "agg": _agg(metric),
           "period": published_period, "requested_period": period}
    _add_caveat(out, metric)
    out.update(stats)
    # recent vs baseline
    n = len(vals)
    rn = max(1, min(7, n // 3))
    recent, baseline = vals[-rn:], (vals[:-rn] or vals)
    rmean, bmean = float(np.mean(recent)), float(np.mean(baseline))
    out["recent_window_days"] = rn
    out["recent_avg"] = _r(rmean)
    out["baseline_avg"] = _r(bmean)
    out["delta_vs_baseline"] = _r(rmean - bmean)
    out["delta_pct"] = _r((rmean - bmean) / bmean * 100) if bmean else None
    # linear trend per week
    out["trend_per_week"] = _r(mx.slope_per_week(dates, vals))
    _add_stat_presentations(out, metric, published_period)
    return _mark_clamped(out, clamped)


def _fit_declared_facts(out: dict) -> dict:
    """Keep ``out`` under the ledger's result limit by trimming its declared
    facts from the END (each builder orders them most useful first).

    A result over ``deepdive_mcp.LEDGER_RESULT_MAX_BYTES`` is elided from the
    ledger whole, so it publishes nothing at all, not even the figures it
    carried before it had declared facts. Measured on a live-sized vault:
    get_impact_volume by day over a year was 197 KB before these facts and
    484 KB with them, so the facts made the whole answer uncitable. Facts are
    trimmed (never the tool's own figures) until the result fits; a result
    whose own figures already exceed the limit gets none, since an elided
    result publishes nothing anyway. Encoded exactly as the ledger encodes."""
    facts = out.get(_PUBLISHABLE_FACTS_KEY)
    if not facts:
        return out
    from .deepdive_mcp import LEDGER_RESULT_MAX_BYTES  # deepdive_mcp imports this module

    def fits(n: int) -> bool:
        trial = {**out, _PUBLISHABLE_FACTS_KEY: facts[:n]}
        return len(json.dumps(trial, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False, default=str).encode("utf-8")) \
            <= LEDGER_RESULT_MAX_BYTES
    if fits(len(facts)):
        return out
    if not fits(0):
        out[_PUBLISHABLE_FACTS_KEY] = []
        return out
    lo, hi = 0, len(facts)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    out[_PUBLISHABLE_FACTS_KEY] = facts[:lo]
    return out


def _metric_words(metric: str) -> str:
    return metric.replace("_", " ")


def _range_text(start: str, end: str) -> str:
    return f"{_day_text(start)} to {_day_text(end)}"


def _metric_figure_fact(fid: str, metric: str, value, unit, path: str,
                        label: str, *, field: str) -> dict | None:
    """One declared fact for a metric-valued figure that has no single
    (metric, period) identity, rendered by the metric's own presenter (a
    bedtime's change is "-18 min", not "-0.3"). ``None`` for a missing or
    non-finite value."""
    if (value is None or isinstance(value, bool)
            or not isinstance(value, (int, float)) or not np.isfinite(value)):
        return None
    fact = {"id": fid, "value": value, "restates": path, "label": label}
    if isinstance(unit, str) and unit.strip():
        fact["unit"] = unit
    display = mx.format_presentation(metric, value, field=field)
    if display is not None:
        fact["display"] = display
    return fact


def _clock_time_metric(metric: str) -> bool:
    """A time-of-day metric, whose percentage change is meaningless (the
    fact builder withholds the same for metric facts)."""
    return metric in (mx._PREVIOUS_NOON_CLOCK_METRICS
                      | mx._MIDNIGHT_CLOCK_METRICS)


def _compare_periods_facts(out: dict) -> list[dict]:
    """compare_periods' two-window changes as declared facts (downstream
    issue #578). A change belongs to BOTH windows, and a metric fact names
    one period, so the fact set had no slot for it; the id carries both
    resolved ranges instead."""
    metric = out["metric"]
    a0, a1 = out["period_a"]["range"]
    b0, b1 = out["period_b"]["range"]
    # An open window ("all") has no start or end to name, so its change has
    # no identity a fact id could carry: publish nothing rather than crash.
    if not all(isinstance(edge, str) for edge in (a0, a1, b0, b1)):
        return []
    base = f"compare/{metric}/{a0}:{a1}/vs/{b0}:{b1}"
    span = (f"between {_range_text(a0, a1)} and {_range_text(b0, b1)} "
            f"(the first window minus the second)")
    facts = [_metric_figure_fact(
        f"{base}/mean_delta", metric, out.get("mean_delta"), out.get("unit"),
        "$.result.mean_delta",
        f"Difference in average daily {_metric_words(metric)} {span}",
        field="mean_delta")]
    if not _clock_time_metric(metric):
        pct = out.get("mean_delta_pct")
        if (isinstance(pct, (int, float)) and not isinstance(pct, bool)
                and np.isfinite(pct)):
            facts.append({
                "id": f"{base}/mean_delta_pct", "value": pct, "unit": "%",
                "restates": "$.result.mean_delta_pct",
                "label": f"Percentage difference in average daily "
                         f"{_metric_words(metric)} {span}, relative to the "
                         f"second window"})
    return [fact for fact in facts if fact is not None]


@tool
def compare_periods(ctx: VaultContext, metric: str, period_a: str, period_b: str) -> dict:
    """Compare a metric across two windows. Each window is either an explicit
    'YYYY-MM-DD:YYYY-MM-DD' range or a period like '30d' (anchored to the
    metric's latest date). Returns stats for each window and the delta.

    An unparseable window is an 'error', never a default. If either window has
    no data the deltas come back null with a 'note' — an empty window is not a
    change of the other window's whole size. `publishable_facts` carries the
    mean change and its percentage, named by both windows."""
    unit_system = _unit_system(ctx.settings())
    spec_a, clamped = _clamp_range_spec(ctx, period_a, "period_a")
    spec_b, clamped_b = _clamp_range_spec(ctx, period_b, "period_b")
    clamped.update(clamped_b)
    conn = ctx.read_only()
    try:
        if not _metric_exists(conn, metric):
            return _unknown_metric(metric)
        anchor = _metric_anchor(conn, metric, ctx)
        try:
            a0, a1 = _parse_range(spec_a, anchor)
            b0, b1 = _parse_range(spec_b, anchor)
        except ValueError as e:
            return {"error": str(e)}
        da, va, unit = _series(conn, metric, a0, a1)
        db_, vb, _ = _series(conn, metric, b0, b1)
        va = [V.convert_for_unit_system(v, unit, unit_system)[0] for v in va]
        vb = [V.convert_for_unit_system(v, unit, unit_system)[0] for v in vb]
        _, unit = V.convert_for_unit_system(None, unit, unit_system)
    finally:
        conn.close()
    sa, sb = _stats(da, va), _stats(db_, vb)
    out = {"metric": metric, "unit": unit,
           "period_a": {"spec": period_a, "range": [a0, a1], **sa},
           "period_b": {"spec": period_b, "range": [b0, b1], **sb}}
    _add_caveat(out, metric)
    _add_stat_presentations(out["period_a"], metric, f"{a0}:{a1}")
    _add_stat_presentations(out["period_b"], metric, f"{b0}:{b1}")
    if not va or not vb:
        empty = period_a if not va else period_b
        return _mark_clamped(
            {**out, "mean_delta": None, "mean_delta_pct": None,
             "note": f"no data in {empty!r}; the two windows cannot be compared"},
            clamped)
    out["mean_delta"] = _r(sa["mean"] - sb["mean"])
    out["mean_delta_pct"] = _r((sa["mean"] - sb["mean"]) / sb["mean"] * 100) \
        if sb["mean"] else None
    out[_PUBLISHABLE_FACTS_KEY] = _compare_periods_facts(out)
    return _mark_clamped(out, clamped)


def _intraday_facts(metric: str, day: str, unit, agg: str,
                   bucket_hours: int, buckets: list[dict]) -> list[dict]:
    """Each bucket's figure as a declared fact named by its local hours
    (downstream issue #578).

    A bucket is a sub-day figure. Keyed as a metric fact it could only take
    the DAY as its period, where 24 buckets disagree with each other (and
    with the day's own figure), so the publisher withheld all of them while
    the denial gate still saw a value. The id carries the hour span instead,
    and each fact restates both the bucket's number and its presentation,
    the leaf the gate counts.
    """
    day_text = _day_text(day)
    words = _metric_words(metric)
    facts = []
    for index, bucket in enumerate(buckets):
        hour = bucket.get("hour")
        if isinstance(hour, bool) or not isinstance(hour, int):
            continue
        span = f"{hour:02d}:00 to {hour + bucket_hours:02d}:00"
        what = (f"Total {words} recorded" if agg == "sum"
                else f"Average {words} over the samples recorded")
        path = f"$.result.buckets[{index}]"
        restates = [f"{path}.value"]
        if isinstance(bucket.get("presentation"), dict):
            restates.append(f"{path}.presentation.value")
        fact = _metric_figure_fact(
            f"intraday/{metric}/{day}/{hour:02d}-{hour + bucket_hours:02d}",
            metric, bucket.get("value"), unit, f"{path}.value",
            f"{what} from {span} on {day_text} (local time)", field="value")
        if fact is not None:
            fact["restates"] = restates
            facts.append(fact)
    return facts


@tool
@_clamps_dates("day")
def get_intraday(ctx: VaultContext, metric: str, day: str, bucket_hours: int = 1) -> dict:
    """Intraday pattern for a metric on a single LOCAL day (YYYY-MM-DD), bucketed
    by local hour. Uses sum for cumulative metrics, average for rates. Returns up
    to 24 compact buckets — for time-of-day analysis. 'day' must be an explicit
    YYYY-MM-DD; a relative word comes back as an 'error', not an empty day.

    bucket_hours widens the bucket and must divide 24 (1, 2, 3, 4, 6, 8, 12, 24);
    anything else is an 'error'. 'hour' is the bucket's first local hour. Note
    that a wider bucket dilutes an event: an 08:00 hour can average 140.6 bpm
    over a run that spent 14.7 minutes above 150. For anything about
    an HR cap use get_hr_zones, which scopes to the workout itself.
    `publishable_facts` carries each bucket's figure, named by its hours."""
    if err := _bad_dates(day=day):
        return {"error": err}
    unit_system = _unit_system(ctx.settings())
    try:
        bucket_hours = int(bucket_hours)
    except (TypeError, ValueError):
        return {"error": f"bucket_hours={bucket_hours!r} must be a whole number of hours"}
    if bucket_hours < 1 or 24 % bucket_hours:
        return {"error": f"bucket_hours={bucket_hours} must divide 24 evenly "
                         "(1, 2, 3, 4, 6, 8, 12, 24)"}
    # D3: a vault carries sample-level rows only for the series that need them.
    # For anything else the honest answer is "not in this vault", not an empty
    # day — an empty day reads as "you did not move", which is a wrong fact
    # rather than a missing one.
    if not V.raw_series_available(metric):
        return V.raw_unavailable(metric, needed_for="intraday buckets")
    conn = ctx.read_only()
    try:
        if not _metric_exists(conn, metric):
            return _unknown_metric(metric)
        sqlagg = "SUM(value)" if _agg(metric) == "sum" else "AVG(value)"
        # Arbitrate exactly as the daily read path does. `daily_metrics` is
        # built through db._arbitration(), which drops a mirror source once the
        # Apple devices took over and drops whole-day estimates wearing a
        # sample's clothes. Reading raw `records` here skipped all of that, so
        # this tool and get_daily_series disagreed on 3,114 (metric, day) pairs
        # across the live DB — worst case 430x on step_count, and basal_energy
        # still affected as recently as 2026-07-21. Two tools answering the
        # same question differently is the failure the agent cannot detect.
        arb, arb_params = db._arbitration(
            conn, metric, day,
            arbitration_window=(day, day),
            arbitration_window_kind="local_date")
        # Bucket in SQL rather than re-reducing hourly rows in python: averaging
        # per-hour averages would weight a 3-sample hour like a 900-sample one.
        rows = conn.execute(
            f"SELECT (CAST(strftime('%H', start_local) AS INT) / ?) * ? h, "
            f"{sqlagg} v, COUNT(*) n "
            f"FROM records WHERE metric = ? AND local_date = ? AND start_local IS NOT NULL"
            f"{arb} "
            f"GROUP BY h ORDER BY h",
            (bucket_hours, bucket_hours, metric, day, *arb_params)).fetchall()
        unit = conn.execute(
            f"SELECT MAX(unit) FROM records WHERE metric = ? AND local_date = ?{arb}",
            (metric, day, *arb_params)).fetchone()[0]
    finally:
        conn.close()
    if not rows:
        return {"metric": metric, "day": day, "bucket_hours": bucket_hours,
                "note": "no data for this day", "buckets": []}
    buckets = []
    for r in rows:
        value, _ = V.convert_for_unit_system(r["v"], unit, unit_system)
        buckets.append({"hour": r["h"], "value": _r(value), "n": r["n"]})
    for bucket in buckets:
        _add_presentation(bucket, metric, day, bucket["value"], field="value")
    unit = unit or nz.canonical_unit(metric, None)
    _, unit = V.convert_for_unit_system(None, unit, unit_system)
    return _fit_declared_facts({
        "metric": metric, "day": day, "unit": unit,
        "agg": _agg(metric), "bucket_hours": bucket_hours, "buckets": buckets,
        _PUBLISHABLE_FACTS_KEY: _intraday_facts(
            metric, day, unit, _agg(metric), bucket_hours, buckets)})


HR_ZONE_DEFAULT_THRESHOLDS = "135,150,155,170"


def _local_window_utc(day: str, hhmm: str, label: str,
                      local_timezone: str | tzinfo | None = None) -> str:
    """'HH:MM' on a local day -> the UTC ISO string records are stored with."""
    try:
        h, m = (int(p) for p in hhmm.strip().split(":", 1))
        naive = datetime.fromisoformat(day).replace(hour=h, minute=m)
    except (TypeError, ValueError):
        raise ValueError(f"{label}={hhmm!r} must be a local 'HH:MM' time") from None
    local_tz = _as_timezone(local_timezone)
    aware = (naive.astimezone() if local_tz is None
             else naive.replace(tzinfo=local_tz))
    return aware.astimezone(timezone.utc).isoformat()


def _utc_bound(ts: str) -> str:
    """A timestamp in the exact form `records.start_utc` is stored in.

    Window bounds are compared as SQL strings, and '...12:00:00Z' sorts AFTER
    the equivalent '...12:00:00+00:00', so an unnormalized bound silently drops
    samples at the edge instead of failing. Live rows are uniformly '+00:00',
    which is precisely why a stray Z would go unnoticed."""
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")) \
            .astimezone(timezone.utc).isoformat()
    except (AttributeError, TypeError, ValueError):
        return ts


def _hr_samples(conn, *, day: str | None = None,
                start_utc: str | None = None, end_utc: str | None = None):
    """Raw heart_rate samples as [(datetime, bpm)] — by local day, or by an
    explicit UTC half-open [start, end) window."""
    if start_utc is not None:
        rows = conn.execute(
            "SELECT value, start_utc FROM records WHERE metric = 'heart_rate' "
            "AND start_utc >= ? AND start_utc < ? ORDER BY start_utc",
            (_utc_bound(start_utc), _utc_bound(end_utc))).fetchall()
    else:
        rows = conn.execute(
            "SELECT value, start_utc FROM records WHERE metric = 'heart_rate' "
            "AND local_date = ? ORDER BY start_utc", (day,)).fetchall()
    out = []
    for r in rows:
        try:
            out.append((datetime.fromisoformat(r["start_utc"].replace("Z", "+00:00")),
                        float(r["value"])))
        except (AttributeError, TypeError, ValueError):
            continue
    return out


def _hr_zone_window(conn, source: str, label: str | None, start_utc: str,
                    end_utc: str, thresholds, *, day: str | None = None,
                    local_timezone: tzinfo | None = None) -> dict:
    samples = (_hr_samples(conn, day=day) if source == "day"
               else _hr_samples(conn, start_utc=start_utc, end_utc=end_utc))
    end_dt = datetime.fromisoformat(end_utc.replace("Z", "+00:00"))
    z = mx.zone_minutes(samples, end_dt, thresholds)
    span = _elapsed_min(start_utc, end_utc)
    out = {"source": source, "label": label,
           "start_time_local": _local_hhmm(start_utc, local_timezone, seconds=True),
           "end_time_local": _local_hhmm(end_utc, local_timezone, seconds=True),
           "window_min": span, **z}
    if span and z["covered_min"] < 0.9 * span:
        out["note"] = (
            f"heart-rate samples cover only {z['covered_min']} of the window's "
            f"{span} min — the band minutes are a floor, not the whole window.")
    return out


def _bpm(edge) -> str:
    return f"{edge:g}"


def _hr_zone_facts(day: str, windows: list[dict]) -> list[dict]:
    """Each window's time in band, time above each threshold, and its average
    and peak heart rate, as declared facts (downstream issue #578).

    A heart-rate zone figure belongs to a window (the day, one workout, or an
    explicit span), not to a metric series, so the fact set had no slot for
    "how long was I above 150?" -- the question this tool exists to answer.
    Every value is the window's own computed figure, named by its window and
    its threshold or band edges; ``restates`` names the leaf it repeats.
    """
    day_text = _day_text(day)
    facts: list[dict] = []
    for w_index, window in enumerate(windows):
        source, label = window.get("source"), window.get("label")
        start = window.get("start_time_local")
        if source == "day":
            wid, scope = "day", f"on {day_text}"
        elif source == "workout":
            wid = f"workout/{label}/{start}"
            scope = f"during the {label} workout starting {start} on {day_text}"
        else:
            wid = f"window/{label}"
            scope = f"between {start} and {window.get('end_time_local')} on {day_text}"
        base = f"hr_zones/{day}/{wid}"
        prefix = f"$.result.windows[{w_index}]"
        floor = (" (counted only where heart-rate samples exist; they do not "
                 "cover the whole window)" if window.get("note") else "")

        def add(fid, value, unit, path, text):
            if (value is None or isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)):
                return
            facts.append({"id": f"{base}/{fid}", "value": value, "unit": unit,
                          "restates": f"{prefix}{path}", "label": text})

        add("avg_heart_rate", window.get("avg_heart_rate"), "bpm",
            ".avg_heart_rate",
            f"Average of the heart-rate samples recorded {scope}")
        add("max_heart_rate", window.get("max_heart_rate"), "bpm",
            ".max_heart_rate",
            f"Highest heart-rate sample recorded {scope}")
        for i, row in enumerate(window.get("above") or []):
            edge = row.get("threshold")
            if edge is None:
                continue
            add(f"above/{_bpm(edge)}/minutes", row.get("minutes"), "min",
                f".above[{i}].minutes",
                f"Minutes with heart rate above {_bpm(edge)} bpm {scope}{floor}")
            add(f"above/{_bpm(edge)}/pct_samples", row.get("pct_samples"), "%",
                f".above[{i}].pct_samples",
                f"Percentage of heart-rate samples above {_bpm(edge)} bpm "
                f"{scope}")
        for i, band in enumerate(window.get("bands") or []):
            lo, hi = band.get("lower_exclusive"), band.get("upper_inclusive")
            if lo is None and hi is None:
                continue
            if lo is None:
                edges, words = f"min-{_bpm(hi)}", f"at or under {_bpm(hi)} bpm"
            elif hi is None:
                edges, words = f"{_bpm(lo)}-max", f"above {_bpm(lo)} bpm"
            else:
                edges = f"{_bpm(lo)}-{_bpm(hi)}"
                words = f"above {_bpm(lo)} and at or under {_bpm(hi)} bpm"
            add(f"band/{edges}/minutes", band.get("minutes"), "min",
                f".bands[{i}].minutes",
                f"Minutes with heart rate {words} {scope}{floor}")
            add(f"band/{edges}/pct_samples", band.get("pct_samples"), "%",
                f".bands[{i}].pct_samples",
                f"Percentage of heart-rate samples {words} {scope}")
    return facts


@tool
@_clamps_dates("day")
def get_hr_zones(ctx: VaultContext, day: str, workout_type: str | None = None,
                 start_time: str | None = None, end_time: str | None = None,
                 thresholds: str = HR_ZONE_DEFAULT_THRESHOLDS) -> dict:
    """Time spent in each heart-rate band on a LOCAL day (YYYY-MM-DD) — the tool
    that answers "how long was I above 150?".

    Use this for any question about an HR CAP or ceiling. list_workouts reports
    only the session average and peak, and get_intraday's hourly buckets mix the
    run with the minutes either side of it: both can report "in band"
    (avg 144, hour-08 mean 140.6) while 41% of the run was over 150.

    'thresholds' is a comma-separated ascending list of bpm edges (default
    '135,150,155,170'); it is never silently replaced with a default. Bands are
    upper-INCLUSIVE — 'at or under 150' is exactly the '<=150' band plus
    everything below it, and a sample of exactly 150 is compliant. 'above' gives
    the direct answer per threshold: minutes and percentage of samples strictly
    above it.

    Scope: pass workout_type for one session's zones (canonical name from
    list_workouts), or start_time/end_time as local 'HH:MM' for an explicit
    window. With neither, 'windows' holds the whole day first and then each
    workout on it. Minutes are duration-weighted per sample and clipped at
    60 s, so a gap in the samples shows up as 'uncovered_min' instead of being
    charged to the last band seen — check it before quoting band minutes as the
    whole window. `publishable_facts` carries each window's band and
    above-threshold minutes and percentages, and its average and peak heart
    rate, each labelled with its window and edges."""
    if err := _bad_dates(day=day):
        return {"error": err}
    try:
        edges = mx.parse_thresholds(thresholds)
    except ValueError as e:
        return {"error": str(e)}
    if (start_time is None) != (end_time is None):
        return {"error": "start_time and end_time must be given together"}
    if start_time and workout_type:
        return {"error": "pass either workout_type or start_time/end_time, not both"}

    local_timezone = _as_timezone(ctx.settings()["local_timezone"])
    conn = ctx.read_only()
    try:
        if start_time:
            try:
                s_utc = _local_window_utc(day, start_time, "start_time",
                                          local_timezone)
                e_utc = _local_window_utc(day, end_time, "end_time",
                                          local_timezone)
            except ValueError as e:
                return {"error": str(e)}
            if s_utc >= e_utc:
                return {"error": f"start_time={start_time!r} is not before "
                                 f"end_time={end_time!r}"}
            windows = [_hr_zone_window(
                conn, "explicit", f"{start_time}-{end_time}", s_utc, e_utc,
                edges, local_timezone=local_timezone)]
            return {"day": day, "thresholds": [mx.r(e, 0) for e in edges],
                    "count": len(windows), "windows": windows,
                    _PUBLISHABLE_FACTS_KEY: _hr_zone_facts(day, windows)}

        marked = db.workout_mark_condition(conn, "w", marked=True)
        sql = ("SELECT w.workout_type, w.start_utc, w.end_utc FROM workouts AS w "
               "WHERE w.local_date = ? AND "
               f"{db.workout_mark_condition(conn, 'w')}")
        args: list = [day]
        if workout_type:
            sql += " AND w.workout_type = ?"
            args.append(workout_type)
        wrows = conn.execute(sql + " ORDER BY start_utc", args).fetchall()
        excluded_args: list = [day]
        excluded_sql = ("SELECT COUNT(*) FROM workouts AS w WHERE w.local_date = ? "
                        f"AND {marked}")
        if workout_type:
            excluded_sql += " AND w.workout_type = ?"
            excluded_args.append(workout_type)
        excluded = conn.execute(excluded_sql, excluded_args).fetchone()[0]

        windows = []
        if workout_type is None:
            row = conn.execute(
                "SELECT MIN(start_utc) a, MAX(start_utc) b FROM records "
                "WHERE metric = 'heart_rate' AND local_date = ?", (day,)).fetchone()
            if row and row["a"]:
                windows.append(_hr_zone_window(
                    conn, "day", day, row["a"], row["b"], edges, day=day,
                    local_timezone=local_timezone))
        for w in wrows:
            if not w["end_utc"]:
                continue
            windows.append(_hr_zone_window(
                conn, "workout", w["workout_type"], w["start_utc"],
                w["end_utc"], edges, local_timezone=local_timezone))
    finally:
        conn.close()

    out = {"day": day, "thresholds": [mx.r(e, 0) for e in edges],
           "count": len(windows), "excluded_count": excluded,
           "windows": windows,
           _PUBLISHABLE_FACTS_KEY: _hr_zone_facts(day, windows)}
    if not windows:
        out["note"] = (
            f"no workout of type {workout_type!r} on {day}" if workout_type else
            f"no heart-rate samples on {day}")
    return out


# Workout types a pace ("9:03 per mile") is a meaningful reading of. One
# definition, owned by ``normalize`` (the workout vocabulary) and shared with
# ``analysis.workout_focus``; this name is kept for existing importers.
_PACE_WORKOUT_TYPES = nz.PACE_WORKOUT_TYPES
# The key a tool result publishes its own citable facts under; pinned equal to
# ``fact_template.DECLARED_FACTS_RESULT_KEY`` by a test (that module imports
# this one's siblings, so the literal lives here).
_PUBLISHABLE_FACTS_KEY = "publishable_facts"
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
           "Oct", "Nov", "Dec")


def _day_text(iso_day: str) -> str:
    """A local date as people write it on the ask path: "Sat Aug 22"."""
    day = date.fromisoformat(iso_day)
    return f"{_WEEKDAYS[day.weekday()]} {_MONTHS[day.month - 1]} {day.day}"


def _pace_minutes(duration_min, distance_mi, metric_units: bool):
    """Minutes per mile (or per km) from the stored duration and distance, or
    ``None`` when either is missing or the distance is zero. Computed from the
    stored values, never from the rounded ones a row displays."""
    if duration_min is None or distance_mi is None or not distance_mi > 0:
        return None
    distance = (distance_mi * V.UNIT_CONVERSION_FACTORS["distance_mi_to_km"]
                if metric_units else distance_mi)
    return _r(duration_min / distance, 2)


def _average_grade_pct(ascended_m, distance_mi, fitness_machine):
    """The session's average grade, percent: climb over distance, or ``None``.

    Published ONLY for a session recorded with a connected fitness machine
    that also reported a climb, and only over a positive distance. The climb is
    the machine's own figure, and an outdoor or machine-less session has no
    such figure to divide, so none of those gets a grade (and a missing climb
    is never read as a flat 0). Computed from the stored metres and miles,
    never from rounded ones, in one unit (metres) on both sides.
    """
    if (not fitness_machine or ascended_m is None or distance_mi is None
            or not distance_mi > 0):
        return None
    distance_m = (distance_mi * V.UNIT_CONVERSION_FACTORS["distance_mi_to_km"]
                  * 1000.0)
    return _r(ascended_m / distance_m * 100.0, 1)


def _workout_window_facts(conn, active: str, start: str, end: str, *,
                          type_counts, total: int,
                          metric_units: bool) -> list[dict]:
    """The aggregates a "how many / longest" question asks for, over the WHOLE
    range (never the possibly truncated rows), as declared facts (#558, E).

    For the range: how many workouts, and per type how many, the longest by
    duration and by distance, each with the date it happened. Every value is a
    SQL result over the same unmarked rows ``list_workouts`` counts. A type
    with no stored duration or distance publishes no longest for it, and an
    empty range publishes only its zero count.
    """
    window = f"workouts/{start}:{end}"
    scope = f"from {start} to {end}"
    # ``restates`` names the result leaf each count repeats, so the fact's
    # provenance includes the figure a reader of the result sees.
    facts = [{"id": f"{window}/all/count", "value": total,
              "restates": "$.result.total_in_range",
              "label": f"Number of workouts of every type recorded {scope}"}]
    dist_unit = "km" if metric_units else "mi"
    # A question about "strength sessions" spans every strength type the vault
    # names (traditional, functional...), and a model cannot add their counts
    # itself: publish the family's count when more than one type belongs.
    strength = [row for row in type_counts if "strength" in row["workout_type"]]
    if len(strength) > 1:
        facts.append({
            "id": f"{window}/strength/count",
            "value": sum(row["n"] for row in strength),
            "label": f"Number of strength workouts of any strength type "
                     f"recorded {scope}"})
    for index, row in enumerate(type_counts):
        kind = row["workout_type"]
        base = f"{window}/{kind}"
        facts.append({"id": f"{base}/count", "value": row["n"],
                      "restates": f"$.result.workout_counts[{index}].count",
                      "label": f"Number of {kind} workouts recorded {scope}"})
        for name, column, unit in (("duration", "duration_min", "min"),
                                   ("distance", "distance_mi", dist_unit)):
            top = conn.execute(
                f"SELECT w.local_date, w.{column} AS v FROM workouts AS w "
                f"WHERE w.local_date BETWEEN ? AND ? AND {active} "
                f"AND w.workout_type = ? AND w.{column} IS NOT NULL "
                f"AND w.{column} > 0 "
                f"ORDER BY w.{column} DESC, w.start_utc DESC LIMIT 1",
                (start, end, kind)).fetchone()
            if top is None:
                continue
            value = top["v"]
            fact_unit = unit
            if name == "distance" and kind in V.SWIM_WORKOUT_TYPES:
                value, fact_unit = V.swim_distance_m(value), "m"
            elif name == "distance" and metric_units:
                value = value * V.UNIT_CONVERSION_FACTORS["distance_mi_to_km"]
            if fact_unit != "m":
                value = _r(value, 1 if name == "duration" else 2)
            facts.append({
                "id": f"{base}/longest_{name}", "unit": fact_unit,
                "value": value,
                "label": f"The longest {kind} workout {scope} by {name}"})
            facts.append({
                "id": f"{base}/longest_{name}_date",
                "value": _day_text(top["local_date"]),
                "label": f"The date of the longest {kind} workout {scope} "
                         f"by {name}"})
    return facts


@tool
def list_workouts(ctx: VaultContext, start: str | None = None, end: str | None = None,
                  limit: int = 50) -> dict:
    """List workouts between start and end (YYYY-MM-DD; default = last 90 days),
    most recent first. Returns type, duration (min), energy (kcal), distance
    (mi; whole metres for a swim), average/max heart rate (bpm), local start/end times (HH:MM), whether
    a GPS route exists, workout_key, and n_segments — how many splits get_workout_segments
    reports for that session (0 = none stored; it counts one partition, not
    every stored event, so the two tools always agree).

    'workout_key' is this session's stable server-side identity. A workout is
    not part of any metric series, so a claim citing a number from one of these
    rows must OMIT 'metric' — the row's workout_key is what identifies it.
    Naming a metric for a workout field is refused, and a per-session value
    must never be restated as a daily-metric series.

    'total_in_range' is how many unmarked workouts the range actually holds;
    'excluded_count' reports marked rows in the same range so the exclusion is
    visible.
    'truncated' says whether 'limit' cut the list short. Check truncated before
    counting sessions or totalling minutes: the returned rows are the most
    recent ones, not the range. 'workout_counts' is the full-range count by
    workout type. Distance and energy use the vault's declared display units:
    miles/kcal for imperial and kilometres/kJ for metric, except a swim, whose
    distance is `distance_m`, whole metres, in every unit system. `list_workouts` publishes
    full-range per-type counts as
    `workout_counts: [{type, count}]`; cite the `count` leaf at its exact path
    with `metric` omitted, and never count the possibly truncated `workouts`
    rows. For a metric-less claim, omit the `metric` key entirely; do not send
    `metric: null`, `metric: ""`, or whitespace as a substitute for
    omission. Dates must be explicit YYYY-MM-DD — an 'error' comes back
    otherwise.

    Running, walking and hiking rows carry `pace_min_per_mi` (`pace_min_per_km`
    for a metric vault), minutes per unit distance from the stored duration and
    distance. `publishable_facts` lists, over the WHOLE range (never just the
    returned rows): the count of workouts, each type's count, and each type's
    longest workout by duration and by distance with its date.

    `is_indoor` is HealthKit's own flag, stored as sent: true or false when the
    device stated one and null when it did not; null is not outdoors. It is only
    meaningful for travel-type workouts (running, walking, cycling, swimming
    and the like); a strength or yoga session can carry either value without
    that saying where it was done.
    `fitness_machine` names the connected machine that recorded it
    (treadmill, indoor_bike, elliptical, stair_stepper, rower, or another kind
    as sent) and is null when none was stated. A session recorded with a machine
    that also reported its climb carries `average_grade_pct`: that climb over
    the session's distance, one decimal, a whole-session average."""
    if err := _bad_dates(start=start, end=end):
        return {"error": err}
    dates_in, clamped = _clamp_to_as_of(ctx, start=start, end=end)
    start, end = dates_in["start"], dates_in["end"]
    limit = max(1, min(int(limit), MAX_WORKOUTS))
    settings = ctx.settings()
    local_timezone = _as_timezone(settings["local_timezone"])
    today = _today(local_timezone).isoformat()
    declared_unit_system = _unit_system(settings)
    metric_units = declared_unit_system == "metric"
    display_system = declared_unit_system or "imperial"
    display_units = settings["units"] or V.UNIT_SYSTEMS["imperial"]
    conn = ctx.read_only()
    try:
        active = db.workout_mark_condition(conn, "w")
        marked = db.workout_mark_condition(conn, "w", marked=True)
        if end is None and _session_as_of(ctx) is None:
            row = conn.execute(
                "SELECT MAX(w.local_date) FROM workouts AS w"
            ).fetchone()
            end = row[0] or today
        elif end is None:
            # The latest workout day on or before the as-of, as production
            # takes the latest workout day of the whole vault.
            through = A.request_as_of(conn, ctx)
            row = conn.execute(
                "SELECT MAX(w.local_date) FROM workouts AS w "
                "WHERE w.local_date <= ?", (through,)).fetchone()
            end = row[0] or through
        if start is None:
            start = (date.fromisoformat(end) - timedelta(days=89)).isoformat()
        # A read-only connection never migrates, so a vault that predates the
        # context (or elevation) columns reads them as NULL: not stated.
        have = {c[1] for c in conn.execute("PRAGMA table_info(workouts)")}
        context_sql = "".join(
            f", w.{c} AS {c}" if c in have else f", NULL AS {c}"
            for c in ("is_indoor", "fitness_machine", "elevation_ascended_m"))
        rows = conn.execute(
            "SELECT w.local_date, w.workout_type, w.duration_min, w.energy_kcal, "
            "w.distance_mi, w.avg_heart_rate, w.max_heart_rate, "
            "w.start_utc, w.end_utc, w.dedupe_key "
            ", EXISTS (SELECT 1 FROM workout_routes AS wr "
            "WHERE wr.workout_id = w.id) AS has_route "
            + context_sql +
            f" FROM workouts AS w WHERE w.local_date BETWEEN ? AND ? AND {active} "
            "ORDER BY start_utc DESC LIMIT ?", (start, end, limit)).fetchall()
        total = conn.execute(
            f"SELECT COUNT(*) FROM workouts AS w WHERE w.local_date BETWEEN ? AND ? "
            f"AND {active}",
            (start, end)).fetchone()[0]
        type_counts = conn.execute(
            f"SELECT w.workout_type, COUNT(*) AS n FROM workouts AS w "
            f"WHERE w.local_date BETWEEN ? AND ? AND {active} "
            "GROUP BY w.workout_type ORDER BY w.workout_type", (start, end)).fetchall()
        excluded = conn.execute(
            f"SELECT COUNT(*) FROM workouts AS w WHERE w.local_date BETWEEN ? AND ? "
            f"AND {marked}", (start, end)).fetchone()[0]
        n_segments = _n_segments_by_workout(conn, [r["dedupe_key"] for r in rows])
        window_facts = _workout_window_facts(
            conn, active, start, end, type_counts=type_counts, total=total,
            metric_units=metric_units)
    finally:
        conn.close()
    out = []
    for r in rows:
        # The ledger verifier uses this server-owned identity to keep a
        # per-session claim attached to this exact workouts row. It is
        # deliberately the database dedupe key, whose natural key omits
        # source so cross-source sightings remain one physical session.
        row = {
            "date": r["local_date"], "type": r["workout_type"],
            "workout_key": r["dedupe_key"],
            "duration_min": _r(r["duration_min"], 1),
        }
        if metric_units:
            row["energy_kj"] = _r(
                r["energy_kcal"] * V.UNIT_CONVERSION_FACTORS["energy_kcal_to_kj"], 1
            ) if r["energy_kcal"] is not None else None
        else:
            row["energy_kcal"] = _r(r["energy_kcal"], 1)
        if r["workout_type"] in V.SWIM_WORKOUT_TYPES:
            # A swim reads in whole metres in every unit system.
            row["distance_m"] = V.swim_distance_m(r["distance_mi"])
        elif metric_units:
            row["distance_km"] = _r(
                r["distance_mi"] * V.UNIT_CONVERSION_FACTORS["distance_mi_to_km"], 2
            ) if r["distance_mi"] is not None else None
        else:
            row["distance_mi"] = _r(r["distance_mi"], 2)
        if r["workout_type"] in _PACE_WORKOUT_TYPES:
            pace = _pace_minutes(r["duration_min"], r["distance_mi"],
                                 metric_units)
            if pace is not None:
                row["pace_min_per_km" if metric_units
                    else "pace_min_per_mi"] = pace
        row.update({
            "avg_heart_rate": _r(r["avg_heart_rate"], 0),
            "max_heart_rate": _r(r["max_heart_rate"], 0),
            "start_time_local": _local_hhmm(r["start_utc"], local_timezone),
            "end_time_local": _local_hhmm(r["end_utc"], local_timezone),
            "has_route": bool(r["has_route"]),
            "n_segments": n_segments.get(r["dedupe_key"], 0),
            # NULL is "not stated" and stays null: never False, never outdoors.
            "is_indoor": (None if r["is_indoor"] is None
                          else bool(r["is_indoor"])),
            "fitness_machine": r["fitness_machine"],
        })
        grade = _average_grade_pct(r["elevation_ascended_m"],
                                   r["distance_mi"], r["fitness_machine"])
        if grade is not None:
            row["average_grade_pct"] = grade
        out.append(row)
    res = {"start": start, "end": end, "count": len(out),
           "total_in_range": total, "truncated": total > len(out),
           "excluded_count": excluded,
           "limit": limit, "workout_counts": [
               {"type": r["workout_type"], "count": r["n"]}
               for r in type_counts],
           "units": {"system": display_system,
                     "declared": declared_unit_system is not None,
                     "distance": display_units["distance"],
                     "energy": display_units["energy"]},
           "workouts": out,
           _PUBLISHABLE_FACTS_KEY: window_facts}
    if res["truncated"]:
        res["note"] = (
            f"showing the {len(out)} most recent of {total} workouts in this "
            f"range — this is NOT the whole range. Raise 'limit' (max "
            f"{MAX_WORKOUTS}) or narrow the dates before counting or totalling.")
    return _mark_clamped(res, clamped)


@tool
@_clamps_dates("start", "end", pairs=(("start", "end"),))
def get_workout_coverage(ctx: VaultContext, start: str, end: str) -> dict:
    """Reconcile route and weather coverage for an inclusive local-date window.

    This is a separate tool because it answers a cross-table coverage question,
    not the one-metric ingest question answered by ``get_ingest_diagnostics``.
    ``workouts`` counts unmarked sessions, ``with_route`` counts sessions with
    a matched ``workout_routes`` row, and ``with_weather`` counts sessions whose
    weather status is ``fetched``. The nested ``weather_status`` split retains
    the distinction between ``no_route``, ``pending``, and ``fetched``; a
    status row is not silently promoted to weather data.

    ``unmatched_routes`` counts route rows without a workout parent whose UTC
    start date falls in the window. Route rows have no local-date column, so
    their UTC start date is the only stored window key for this diagnostic.

    A vault with no ``workout_routes`` table returns ``status: "unavailable"``:
    that question cannot be asked of that shape. A vault that HAS the table and
    no rows in it is answered normally, with ``with_route: 0`` and a
    ``route_status`` string naming the absence — a new vault genuinely has no
    routes yet, which is a fact about the data and not a gap in the instrument.
    ``route_status`` also separates the two zeros a caller would otherwise
    confuse: no routes anywhere, against routes in the vault but none on these
    workouts. Dates must be explicit YYYY-MM-DD.
    """
    if err := _bad_dates(start=start, end=end):
        return {"error": err}
    conn = ctx.read_only()
    try:
        has_routes_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'workout_routes'"
        ).fetchone() is not None
        if not has_routes_table:
            return {
                "status": "unavailable", "start": start, "end": end,
                "reason": "workout_routes_table_missing",
                "detail": (
                    "the vault has no workout_routes table, so route coverage "
                    "cannot be measured"
                ),
            }
        route_rows = conn.execute(
            "SELECT COUNT(*) FROM workout_routes"
        ).fetchone()[0]

        active = db.workout_mark_condition(conn, "w")
        has_weather_status = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'workout_weather_status'"
        ).fetchone() is not None
        if has_weather_status:
            summary = conn.execute(
                "SELECT COUNT(*) AS workouts, "
                "COUNT(CASE WHEN EXISTS ("
                "  SELECT 1 FROM workout_routes AS r WHERE r.workout_id = w.id"
                ") THEN 1 END) AS with_route, "
                "COUNT(CASE WHEN s.status = 'fetched' THEN 1 END) AS with_weather, "
                "COUNT(CASE WHEN s.status = 'no_route' THEN 1 END) AS no_route, "
                "COUNT(CASE WHEN s.status = 'pending' THEN 1 END) AS pending, "
                "COUNT(CASE WHEN s.status = 'fetched' THEN 1 END) AS fetched "
                "FROM workouts AS w "
                "LEFT JOIN workout_weather_status AS s ON s.workout_id = w.id "
                f"WHERE w.local_date BETWEEN ? AND ? AND {active}",
                (start, end),
            ).fetchone()
        else:
            summary = conn.execute(
                "SELECT COUNT(*) AS workouts, "
                "COUNT(CASE WHEN EXISTS ("
                "  SELECT 1 FROM workout_routes AS r WHERE r.workout_id = w.id"
                ") THEN 1 END) AS with_route "
                "FROM workouts AS w "
                f"WHERE w.local_date BETWEEN ? AND ? AND {active}",
                (start, end),
            ).fetchone()
        unmatched = conn.execute(
            "SELECT COUNT(*) FROM workout_routes AS r "
            "WHERE r.workout_id IS NULL "
            "AND substr(r.start_utc, 1, 10) BETWEEN ? AND ?",
            (start, end),
        ).fetchone()[0]
    finally:
        conn.close()

    if not has_weather_status:
        weather_status = {
            "status": "unavailable",
            "reason": "workout_weather_status_table_missing",
            "detail": (
                "the vault has no workout_weather_status table, so weather "
                "status coverage cannot be measured"
            ),
        }
        with_weather = None
    else:
        weather_status = {
            "no_route": summary["no_route"],
            "pending": summary["pending"],
            "fetched": summary["fetched"],
        }
        with_weather = summary["with_weather"]
    return {
        "status": "ok", "start": start, "end": end,
        "workouts": summary["workouts"],
        "with_route": summary["with_route"],
        "with_weather": with_weather,
        "unmatched_routes": unmatched,
        "route_status": ("no routes ingested yet" if route_rows == 0
                         else "routes present in the vault"),
        "weather_status": weather_status,
    }


MAX_SEGMENTS = 120


def _render_split(conn, e, n: int, local_timezone: tzinfo | None = None) -> dict:
    """One split, with the heart rate measured over its own window."""
    hr = conn.execute(
        "SELECT AVG(value) a, MAX(value) m FROM records WHERE "
        "metric = 'heart_rate' AND start_utc >= ? AND start_utc < ?",
        (e["start_utc"], e["end_utc"])).fetchone() if e["end_utc"] else None
    return {
        "n": n, "type": e["event_type"],
        "start_local": _local_hhmm(e["start_utc"], local_timezone, seconds=True),
        "end_local": _local_hhmm(e["end_utc"], local_timezone, seconds=True),
        "duration_min": _r(e["duration_min"], 2),
        "avg_heart_rate": _r(hr["a"], 0) if hr else None,
        "max_heart_rate": _r(hr["m"], 0) if hr else None,
    }


def _elapsed_min(start_utc: str, end_utc: str) -> float | None:
    """Wall-clock length of the session. `duration_min` is ACTIVE time, which a
    long pause pushes far below the span the splits actually cover."""
    try:
        return _r((datetime.fromisoformat(end_utc) -
                   datetime.fromisoformat(start_utc)).total_seconds() / 60, 1)
    except (TypeError, ValueError):
        return None


def _covered_min(splits) -> float | None:
    """Minutes the splits account for — compare against the workout's own
    duration to see whether a partition is complete."""
    return _r(sum(s["duration_min"] or 0 for s in splits), 2) if splits else None


@tool
@_clamps_dates("day")
def get_workout_segments(ctx: VaultContext, day: str, workout_type: str | None = None) -> dict:
    """Segment/lap breakdown of each workout on a LOCAL day (YYYY-MM-DD) —
    the watch's splits and intervals. Per split: local start and end time,
    duration (min), and average/max heart rate over that window (from raw
    samples). Pause/resume times and auto-pause counts are included so gaps are
    visible. Optional workout_type filters to one activity (canonical name from
    list_workouts).

    'segments' is ONE consistent partition of the session — the watch often
    stores several rival segmentations of the same workout (a 5-split and a
    4-split view of the same 36 minutes), and any of them describes the whole
    session on its own. Rivals appear in 'alternate_segmentations'. Never merge
    them or add their durations together: that invents a session twice as long
    as the one that happened, with splits nested inside other splits. Check
    'covered_min' against 'duration_min' before calling splits complete.

    Segments come from the periodic full Apple Health export, not the nightly
    phone sync — a recent workout may legitimately have none until the next
    export backfill; n_segments in list_workouts shows which workouts have them.
    Use get_intraday('heart_rate', day) for whole-day HR context instead."""
    try:
        date.fromisoformat(day)
    except ValueError:
        return {"error": "day must be YYYY-MM-DD"}
    local_timezone = _as_timezone(ctx.settings()["local_timezone"])
    conn = ctx.read_only()
    try:
        active = db.workout_mark_condition(conn, "w")
        marked = db.workout_mark_condition(conn, "w", marked=True)
        sql = ("SELECT w.workout_type, w.start_utc, w.end_utc, w.duration_min, "
               "w.dedupe_key FROM workouts AS w WHERE w.local_date = ? "
               f"AND {active}")
        args: list = [day]
        if workout_type:
            sql += " AND w.workout_type = ?"
            args.append(workout_type)
        wrows = conn.execute(sql + " ORDER BY start_utc", args).fetchall()
        excluded_args: list = [day]
        excluded_sql = ("SELECT COUNT(*) FROM workouts AS w WHERE w.local_date = ? "
                        f"AND {marked}")
        if workout_type:
            excluded_sql += " AND w.workout_type = ?"
            excluded_args.append(workout_type)
        excluded = conn.execute(excluded_sql, excluded_args).fetchone()[0]
        workouts = []
        for w in wrows:
            evs = conn.execute(
                "SELECT event_type, start_utc, end_utc, duration_min FROM workout_events "
                "WHERE workout_key = ? ORDER BY start_utc, duration_min LIMIT ?",
                (w["dedupe_key"], MAX_SEGMENTS)).fetchall()
            splits, pauses = [], []
            counts: dict[str, int] = {}
            for e in evs:
                counts[e["event_type"]] = counts.get(e["event_type"], 0) + 1
                if e["event_type"] in ("segment", "lap"):
                    splits.append(dict(e))
                elif e["event_type"] in ("pause", "resume"):
                    pauses.append({"event": e["event_type"],
                                   "at_local": _local_hhmm(
                                       e["start_utc"], local_timezone, seconds=True)})

            # One workout carries several rival partitions; report one of them.
            chains = mx.segment_chains(splits)
            rendered = [[_render_split(conn, e, i, local_timezone)
                         for i, e in enumerate(chain, 1)]
                        for chain in chains]
            primary = rendered[0] if rendered else []
            elapsed = _elapsed_min(w["start_utc"], w["end_utc"])
            entry = {
                "type": w["workout_type"],
                "start_time_local": _local_hhmm(w["start_utc"], local_timezone),
                "duration_min": _r(w["duration_min"], 1),
                "elapsed_min": elapsed,
                "n_segments": len(primary), "segments": primary,
                "covered_min": _covered_min(primary),
                "pauses": pauses,
                "auto_pause_count": counts.get("motion_paused", 0),
                "note": None if primary else
                        "no segments stored for this workout (live phone syncs "
                        "don't carry them; they arrive with the next full-export backfill)",
            }
            if len(rendered) > 1:
                entry["alternate_segmentations"] = [
                    {"n_segments": len(c), "covered_min": _covered_min(c),
                     "segments": c} for c in rendered[1:]]
                entry["note"] = (
                    f"the watch stored {len(rendered)} independent segmentations of "
                    "this workout; 'segments' is the one that covers it best — the "
                    "rest are in alternate_segmentations. Never combine them.")
            elif primary and elapsed and entry["covered_min"] < 0.9 * elapsed:
                # Measured against elapsed time, not duration_min: duration_min
                # is ACTIVE time, so on a paused session (8.6 active inside 38.2
                # elapsed) splits legitimately exceed it.
                entry["note"] = (
                    f"splits cover {entry['covered_min']} of the session's "
                    f"{elapsed} elapsed min — report them as partial.")
            workouts.append(entry)
    finally:
        conn.close()
    if not workouts:
        return {"day": day, "count": 0, "excluded_count": excluded, "workouts": [],
                "note": "no workouts on this day" + (f" of type {workout_type!r}" if workout_type else "")}
    return {"day": day, "count": len(workouts), "excluded_count": excluded,
            "workouts": workouts}


# How far below the cadence cutoff still counts as "one bad week from dropping out".
IMPACT_NEAR_THRESHOLD_STEPS_PER_MIN = 10.0
# Cadence thresholds probed either side of the live one, in steps/min.
IMPACT_SENSITIVITY_OFFSETS = (-10.0, -1.0, 0.0, 1.0, 10.0)


def _impact_period_keys(start: str, end: str, by: str) -> list[date]:
    """Every period the range touches, including ones with no samples at all.

    analysis.impact_volume emits a row only where data exists, so a week off
    vanished and the next week's 'vs the previous period' quietly spanned the
    gap. The ramp rule is week-over-week; a missing week has to be a zero, not
    an absence."""
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    if by == "day":
        return [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    keys, k = [], dates.week_start(d0)   # Monday, as analysis groups
    while k <= d1:
        keys.append(k)
        k += timedelta(days=7)
    return keys


def _impact_days_covered(key: date, by: str, start: str, end: str,
                         *, as_of: str | None = None,
                         local_timezone: tzinfo | None = None) -> int:
    """Days of this period that are inside the requested range AND have already
    happened. 5 of 7 on a Friday is why a mid-week week-over-week number reads
    as a collapse."""
    span = 1 if by == "day" else 7
    first = max(key, date.fromisoformat(start))
    horizon = date.fromisoformat(as_of) if as_of else _today(local_timezone)
    last = min(key + timedelta(days=span - 1), date.fromisoformat(end), horizon)
    return max(0, (last - first).days + 1)


def _impact_change_pct(periods: list[dict], by: str) -> None:
    """Recompute jog_change_pct in place over the gap-filled sequence, and
    withhold it — with the reason — where it would not mean what it says."""
    unit = "day" if by == "day" else "week"
    full = 1 if by == "day" else 7
    prev = None
    for p in periods:
        note = None
        if p["partial"]:
            note = (f"this {unit} covers {p['days_covered']} of its {full} days "
                    f"so far; comparing a part-{unit} against a whole one "
                    f"reports a drop that has not happened")
        elif prev is None:
            note = f"no preceding {unit} inside the requested range"
        elif p["jog_minutes"] is None:
            note = (f"this {unit} has no samples in the vault, so its jog "
                    "minutes are not measured and no change can be computed")
        elif prev["partial"]:
            note = f"the preceding {unit} is partial, so the two are not comparable"
        elif prev["jog_minutes"] is None:
            note = (f"the preceding {unit} has no samples in the vault, so the "
                    "change is not measured")
        elif not prev["jog_minutes"]:
            note = (f"the preceding {unit} recorded no jogging; a percentage "
                    "change off zero is undefined")
        if note:
            p["jog_change_pct"] = None
            p["jog_change_note"] = note
        else:
            p["jog_change_pct"] = _r(
                (p["jog_minutes"] - prev["jog_minutes"]) / prev["jog_minutes"] * 100, 1)
        prev = p


def _jog_threshold_sensitivity(conn, start: str, end: str, *,
                               bucket_rows: list[dict] | None = None
                               ) -> dict | None:
    """How much of jog_minutes depends on exactly where the cadence cutoff sits.

    Uses the shared bucket set and varies only the gait cadence line. Workout
    scope, the implausible-pace floor and the heart-rate-confirmed lane remain
    fixed, so the live threshold row is exactly the same classification as
    ``impact_volume``. ``bucket_rows`` is that shared set for ``start``..``end``
    when the caller already classified it; it is read, never changed.
    ``jog_minutes`` is the only
    series value in each sensitivity row and is recomputed at that cadence
    edge; ``cadence_min_steps_per_min``, ``jog_buckets``, and ``live_cutoff``
    are context about the sensitivity calculation and remain unowned.
    """
    bucket_min = mx.IMPACT_BUCKET_SECONDS / 60.0
    live = mx.IMPACT_JOG_CADENCE_MIN
    edges = sorted({round(live + off, 1) for off in IMPACT_SENSITIVITY_OFFSETS
                    if live + off > 0})
    near_floor = max(live - IMPACT_NEAR_THRESHOLD_STEPS_PER_MIN, 0.1)
    if bucket_rows is None:
        bucket_rows = mx.impact_bucket_rows(
            conn, "local_date BETWEEN ? AND ?", (start, end)
        )

    def is_jog_at(row: dict, cadence_min: float) -> bool:
        """Apply one gait-cadence edge to the shared bucket set."""
        return mx.is_jog_bucket(
            in_workout=bool(row["in_workout"]),
            pace_min_per_mi=bucket_min / row["mi"] if row["mi"] > 0 else None,
            cadence_spm=row["cadence_spm"], hr=row["hr"],
            gait_cadence_min=cadence_min)

    counts = [sum(is_jog_at(row, edge) for row in bucket_rows) for edge in edges]
    # "near the cliff" means an otherwise eligible bucket within the diagnostic
    # cadence band below the live threshold that does not count today: one that
    # lowering the gait line would add. A tired-stride bucket already counted by
    # the heart-rate-confirmed lane is not at risk from the gait line.
    near = sum((not row["is_jog"]) and is_jog_at(row, near_floor)
               for row in bucket_rows)
    at_live = counts[edges.index(live)] if live in edges else 0
    if not at_live and not any(counts):
        return None

    def sensitivity_row(edge: float, count: int) -> dict:
        row = {
            "cadence_min_steps_per_min": edge,
            "jog_buckets": count,
            "jog_minutes": _r(count * bucket_min, 1),
            "live_cutoff": edge == live,
            # jog_minutes is a series value at this cadence edge. The other
            # three fields above describe the diagnostic cutoff and buckets;
            # they are context, not separately owned metric values.
            "field_metrics": {"jog_minutes": "jog_minutes"},
        }
        # Keep this unscoped table from stealing the ordinary period table's
        # sole presentation leaf when fact_template pairs display metadata.
        _add_presentation(row, "jog_minutes", None, row["jog_minutes"],
                          field="jog_minutes")
        return row

    return {
        "sensitivity": [sensitivity_row(e, c) for e, c in zip(edges, counts)],
        "near": {
            "within_steps_per_min": IMPACT_NEAR_THRESHOLD_STEPS_PER_MIN,
            "jog_buckets": at_live,
            "buckets_near_cutoff": near,
            "pct_of_jog_buckets": _r(near / at_live * 100, 1) if at_live else None,
            "note": (
                f"{near} eligible buckets sit within "
                f"{IMPACT_NEAR_THRESHOLD_STEPS_PER_MIN} steps/min below the "
                f"{live:g} steps/min cadence cutoff. Read a fall in "
                "jog_minutes against the sensitivity row above before "
                "calling it a fall in training volume."),
        },
    }


def _impact_periods(rows: list[dict], start: str, end: str,
                    by: str, *, as_of: str | None = None,
                    local_timezone: tzinfo | None = None,
                    metric_units: bool = False,
                    unsynced_days: frozenset[str] = frozenset(),
                    unsynced_weeks: frozenset[str] = frozenset(),
                    not_recorded_days: frozenset[str] = frozenset(),
                    not_recorded_weeks: frozenset[str] = frozenset()) -> list[dict]:
    """Return the gap-filled impact periods with their completeness labels.

    ``unsynced_days`` are local dates that hold an outdoor running, walking or
    hiking workout whose samples are not in the vault yet, and that have no
    impact row. ``not_recorded_days`` are local dates whose only zero-bucket
    sessions are indoor or on a machine, which never record per-sample distance.
    Both are unmeasured, not zero. A day in either is published as None with
    ``samples`` "not_synced" or "not_recorded". A week lists them in
    ``samples_not_synced_days`` / ``samples_not_recorded_days`` and its total
    covers only the measured days. A day with no workout at all stays a true
    zero. A week in ``unsynced_weeks`` or ``not_recorded_weeks`` holds no
    measured day at all, so its totals are None rather than 0.0.

    Both the ordinary impact tool and its block-comparison mode need exactly
    this sequence. Keeping it here means the aggregate cannot accidentally
    lose the tool-layer completeness rule that analysis.impact_volume does not
    emit itself.
    """
    if not rows:
        return []

    # The query should already be bounded by this same horizon, but keep the
    # pure presentation helper defensive: a future period must never become a
    # published zero merely because a caller supplied an end beyond as_of.
    horizon = date.fromisoformat(as_of) if as_of else _today(local_timezone)
    start_date = date.fromisoformat(start)
    end_date = min(date.fromisoformat(end), horizon)
    if start_date > horizon:
        return []
    end = end_date.isoformat()

    have = {r["period_start"]: r for r in rows}
    distance_key = "jog_km" if metric_units else "jog_miles"
    pace_key = "jog_pace_min_per_km" if metric_units else "jog_pace_min_per_mi"
    walk_key = "walk_km" if metric_units else "walk_miles"
    periods = []
    for key in _impact_period_keys(start, end, by):
        iso = key.isoformat()
        bucket_end = min(key + timedelta(days=6), end_date).isoformat()
        covered = _impact_days_covered(
            key, by, start, end, as_of=as_of, local_timezone=local_timezone)
        if iso in have:
            label = None
        elif by == "day":
            label = ("not_synced" if iso in unsynced_days
                     else "not_recorded" if iso in not_recorded_days else None)
        else:
            label = ("not_synced" if iso in unsynced_weeks
                     else "not_recorded" if iso in not_recorded_weeks else None)
        if label is not None:
            # The workout exists but it has no distance samples: unmeasured, so
            # jog/walk figures are None, never a published 0.
            row = {
                "period_start": iso, "jog_minutes": None,
                distance_key: None, pace_key: None,
                "walk_minutes": None, walk_key: None,
                "jog_change_pct": None, "samples": label,
            }
        else:
            row = have.get(iso) or {
                "period_start": iso, "jog_minutes": 0.0, distance_key: 0.0,
                pace_key: None, "walk_minutes": 0.0, walk_key: 0.0,
                "jog_change_pct": None,
            }
        extra = {}
        if by == "week":
            unsynced_here = sorted(
                d for d in unsynced_days
                if key.isoformat() <= d <= bucket_end)
            if unsynced_here:
                extra["samples_not_synced_days"] = unsynced_here
            recorded_here = sorted(
                d for d in not_recorded_days
                if key.isoformat() <= d <= bucket_end)
            if recorded_here:
                extra["samples_not_recorded_days"] = recorded_here
        periods.append({**row, **extra, "no_data": iso not in have,
                        # This labels only the canonical jog-minute series.
                        # Other fields in the row are impact context and stay
                        # available for Tier 1 path provenance.
                        "metric": "jog_minutes",
                        "period": (iso if by == "day"
                                   else f"{iso}:{bucket_end}"),
                        "days_covered": covered,
                        "partial": covered < (1 if by == "day" else 7)})
    _impact_change_pct(periods, by)
    return periods


def _impact_block_comparison(periods: list[dict], start: str, end: str,
                             weeks_per_block: int, anchor: str,
                             *, as_of: str | None = None,
                             local_timezone: tzinfo | None = None) -> dict:
    """Aggregate adjacent weekly jog-minute blocks from labelled tool rows."""
    anchor_aliases = {
        "last_complete_week": "last_complete_week",
        "last_day_with_data": "last_day_with_data",
        # These short forms are accepted for callers, but the canonical names
        # are always emitted so a response never leaves the convention implicit.
        "complete_week": "last_complete_week",
        "data_end": "last_day_with_data",
    }
    canonical_anchor = anchor_aliases.get(anchor)
    if canonical_anchor is None:
        return {"error": (
            "anchor must be 'last_complete_week' or 'last_day_with_data'"
        )}
    if len(periods) < 2 * weeks_per_block:
        return {"error": (
            f"the requested range has {len(periods)} weekly periods; "
            f"at least {2 * weeks_per_block} are required for two "
            f"{weeks_per_block}-week blocks"
        )}

    trailing = periods[-1]
    trailing_partial = bool(trailing["partial"])
    if canonical_anchor == "last_complete_week":
        anchor_index = len(periods) - 1
        while anchor_index >= 0 and periods[anchor_index]["partial"]:
            anchor_index -= 1
        if anchor_index < 0:
            return {"error": "the requested range contains no complete week"}
    else:
        anchor_index = len(periods) - 1

    recent_start = anchor_index - weeks_per_block + 1
    prior_start = recent_start - weeks_per_block
    if prior_start < 0:
        return {"error": (
            f"the requested range does not include {weeks_per_block} weeks "
            "before the selected anchor"
        )}
    recent = periods[recent_start:anchor_index + 1]
    prior = periods[prior_start:recent_start]

    # Only the explicitly selected last-day anchor may contain a partial week.
    # A leading partial week or a partial predecessor would make the comparison
    # a different question and must be rejected rather than normalized away.
    allowed_partial = (canonical_anchor == "last_day_with_data"
                       and recent[-1]["partial"])
    if any(p["partial"] for p in prior) or any(p["partial"] for p in recent[:-1]):
        return {"error": (
            "the selected blocks contain a partial non-trailing week; "
            "choose an explicit range containing complete Monday-Sunday weeks"
        )}
    if recent[-1]["partial"] and not allowed_partial:
        return {"error": "the selected trailing week is partial"}

    def block(rows: list[dict]) -> dict:
        starts = [row["period_start"] for row in rows]
        if any(row["jog_minutes"] is None for row in rows):
            # A week with no synced samples is unmeasured: the block total is
            # not a sum of measured weeks, so it is None, never a published 0.
            total = mean = None
        else:
            values = [float(row["jog_minutes"]) for row in rows]
            total = round(sum(values), 1)
            mean = round(total / len(values), 1)
        out = {
            "metric": "jog_minutes",
            "period": {
                "start": starts[0], "end": starts[-1],
                "period_starts": starts,
            },
            "period_starts": starts,
            "weeks": [
                {"metric": "jog_minutes", "period": row["period"],
                 "field": "jog_minutes", "value": row["jog_minutes"],
                 "days_covered": row["days_covered"],
                 "days_expected": 7, "partial": row["partial"],
                 "no_data": row["no_data"]}
                for row in rows
            ],
            "total": total,
            "mean": mean,
        }
        # Days whose samples are not synced are left out of the total, not
        # counted as zero; they are named here so the total is never silent.
        for key in ("samples_not_synced_days", "samples_not_recorded_days"):
            named = [d for row in rows for d in row.get(key, [])]
            if named:
                out[key] = sorted(set(named))
        return out

    recent_block, prior_block = block(recent), block(prior)
    change_note = None
    if recent_block["total"] is None or prior_block["total"] is None:
        total_delta = mean_delta = change_pct = None
        change_note = ("a week in a compared block has no synced samples, "
                       "so the change is not measured")
    else:
        total_delta = round(recent_block["total"] - prior_block["total"], 1)
        mean_delta = round(recent_block["mean"] - prior_block["mean"], 1)
        prior_total = prior_block["total"]
        if not prior_total:
            change_pct = None
            change_note = "a percentage change off a zero prior total is undefined"
        elif abs(mean_delta) <= 0.1:
            change_pct = None
            change_note = (
                "the published mean changed by at most one 0.1-minute rounding unit; "
                "the percentage is not resolvable at the payload's precision"
            )
        else:
            change_pct = round(total_delta / prior_total * 100, 1)

    if canonical_anchor == "last_complete_week":
        anchor_period = periods[anchor_index]
        anchor_end = (date.fromisoformat(anchor_period["period_start"])
                      + timedelta(days=6)).isoformat()
        trailing_reason = (
            "dropped because anchor='last_complete_week'; it covers "
            f"{trailing['days_covered']} of 7 days inside the explicit range"
            if trailing_partial else
            "no partial trailing week was present in the explicit range"
        )
        trailing_included = False if trailing_partial else None
    else:
        anchor_end = end
        trailing_reason = (
            "included because anchor='last_day_with_data'; it is the trailing "
            f"week ending at the explicit end and covers {trailing['days_covered']} "
            "of 7 days"
            if trailing_partial else
            "included; the explicit end falls on the complete trailing week"
        )
        trailing_included = True

    change = {
        "mean_delta": mean_delta,
        "total_delta": total_delta,
        "total_delta_pct": change_pct,
    }
    if change_note:
        change["total_delta_pct_note"] = change_note

    return {
        "metric": "jog_minutes",
        "weeks_per_block": weeks_per_block,
        "anchor": canonical_anchor,
        "anchor_end": anchor_end,
        "requested_range": {"start": start, "end": end},
        "blocks": {"recent": recent_block, "prior": prior_block},
        "change": change,
        "completeness": {
            "rule": (
                "days_covered is the number of days inside the explicit start/end "
                "range and no later than the session as_of date; a week is complete only "
                "when days_covered is 7"
            ),
            "as_of": as_of or _today(local_timezone).isoformat(),
            "end_default": False,
            "partial_trailing_week": {
                "period_start": trailing["period_start"],
                "days_covered": trailing["days_covered"],
                "days_expected": 7,
                "partial": trailing_partial,
                "included": trailing_included,
                "reason": trailing_reason,
            },
        },
    }


def _impact_unsynced_days(conn, start: str, end: str, bucket_rows: list[dict],
                          *, metric_units: bool
                          ) -> tuple[frozenset[str], frozenset[str],
                                     frozenset[str], frozenset[str]]:
    """Local dates, and Monday weeks, whose running, walking or hiking sessions
    have no distance buckets and no measured value of their own.

    Returns ``(unsynced_days, unsynced_weeks, not_recorded_days,
    not_recorded_weeks)``. The day rule is analysis.unmeasured_workout_days,
    shared with derive. A day with a manual jog entry or any bucket is measured,
    so it is excluded. A week is unmeasured only when it holds an unmeasured day
    and no measured day: its total would otherwise be a sum over measured days
    that were never zero. A week with an unsynced day is "unsynced" even if it
    also holds an indoor day; the two never overlap.
    """
    measured = ({b["local_date"] for b in bucket_rows}
                | set(db.manual_jog_by_day(conn, start, end)))
    days, recorded = A.unmeasured_workout_days(
        conn, start, end, measured_days=frozenset(measured),
        metric_units=metric_units)
    measured_weeks = {A._week_start(d) for d in measured}
    weeks = frozenset(A._week_start(d) for d in days) - measured_weeks
    recorded_weeks = (frozenset(A._week_start(d) for d in recorded)
                      - measured_weeks - weeks)
    return days, weeks, recorded, recorded_weeks


def _impact_period_text(period: str, by: str) -> str:
    if by == "day":
        return f"on {_day_text(period)}"
    first, _, last = period.partition(":")
    return f"in the week of {_day_text(first)} to {_day_text(last or first)}"


def _impact_block_range(block: dict) -> str | None:
    starts = (block.get("period") or {}).get("period_starts") \
        if isinstance(block.get("period"), dict) else None
    if not isinstance(starts, list) or not starts:
        return None
    last = date.fromisoformat(str(starts[-1])) + timedelta(days=6)
    return f"{starts[0]}:{last.isoformat()}"


def _impact_facts(out: dict, metric_units: bool) -> list[dict]:
    """The period rows' jog and walk figures beside ``jog_minutes``, and the
    block comparison's changes, as declared facts (downstream issue #578).

    Only ``jog_minutes`` is a catalogue metric. Its siblings are other
    quantities (miles, a pace, walking minutes, a percentage change), so
    each is published under its OWN id and label, never by inheriting the
    row's ``jog_minutes`` metric, which would label miles as minutes. A
    period with no samples at all (``no_data``) is emitted as zeros only to
    keep the sequence gap-free; none of its figures is published, because a
    zero there is not a measurement.
    """
    by = out.get("by")
    dist_unit = "km" if metric_units else "mi"
    dist_key = "jog_km" if metric_units else "jog_miles"
    walk_key = "walk_km" if metric_units else "walk_miles"
    pace_key = "jog_pace_min_per_km" if metric_units else "jog_pace_min_per_mi"
    facts: list[dict] = []

    def add(fid, value, unit, path, text):
        if (value is None or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)):
            return
        facts.append({"id": fid, "value": value, "unit": unit,
                      "restates": path, "label": text})

    # Newest period first: the declared-fact builder keeps at most its first
    # 400 entries per result, and a long by-day range would otherwise lose
    # the recent days a question is most likely about.
    rows = list(enumerate(out.get("periods") or []))
    for index, row in reversed(rows):
        period = row.get("period")
        if not isinstance(period, str) or row.get("no_data"):
            continue
        when = _impact_period_text(period, by)
        if row.get("partial"):
            when += " (a partial period: not all of its days have happened)"
        base, path = f"impact/{period}", f"$.result.periods[{index}]"
        add(f"{base}/{dist_key}", row.get(dist_key), dist_unit,
            f"{path}.{dist_key}",
            f"Distance covered while jogging (minutes the tool classifies as "
            f"jogging) {when}")
        add(f"{base}/{pace_key}", row.get(pace_key), f"min/{dist_unit}",
            f"{path}.{pace_key}", f"Average jogging pace {when}")
        add(f"{base}/{walk_key}", row.get(walk_key), dist_unit,
            f"{path}.{walk_key}",
            f"Distance covered while walking (all walking movement the watch "
            f"recorded, not only deliberate walks) {when}")
        add(f"{base}/walk_minutes", row.get("walk_minutes"), "min",
            f"{path}.walk_minutes",
            f"Minutes of walking movement the watch recorded (all walking "
            f"movement, not only deliberate walks; not exercise volume) {when}")
        add(f"{base}/jog_change_pct", row.get("jog_change_pct"), "%",
            f"{path}.jog_change_pct",
            f"Percentage change in jog minutes {when} versus the preceding "
            f"{'day' if by == 'day' else 'week'}")

    comparison = out.get("block_comparison")
    if isinstance(comparison, dict):
        blocks = comparison.get("blocks") or {}
        prior = _impact_block_range(blocks.get("prior") or {})
        recent = _impact_block_range(blocks.get("recent") or {})
        change = comparison.get("change") or {}
        if prior and recent:
            weeks = comparison.get("weeks_per_block")
            span = (f"from the {weeks} weeks {_day_text(prior.split(':')[0])} "
                    f"to {_day_text(prior.split(':')[1])} to the {weeks} weeks "
                    f"{_day_text(recent.split(':')[0])} to "
                    f"{_day_text(recent.split(':')[1])}")
            trailing = (comparison.get("completeness") or {}).get(
                "partial_trailing_week") or {}
            if trailing.get("included") and trailing.get("partial"):
                span += " (the recent block includes a partial week)"
            base = f"impact/blocks/{prior}/{recent}/jog_minutes"
            path = "$.result.block_comparison.change"
            add(f"{base}/mean_delta", change.get("mean_delta"), "min",
                f"{path}.mean_delta",
                f"Change in average weekly jog minutes {span}")
            add(f"{base}/total_delta", change.get("total_delta"), "min",
                f"{path}.total_delta", f"Change in total jog minutes {span}")
            add(f"{base}/total_delta_pct", change.get("total_delta_pct"), "%",
                f"{path}.total_delta_pct",
                f"Percentage change in total jog minutes {span}")
    return facts


@tool
def get_impact_volume(ctx: VaultContext, start: str, end: str, by: str = "week",
                      weeks_per_block: int | None = None,
                      anchor: str = "last_complete_week") -> dict:
    """Minutes actually spent JOGGING vs walking over a date range — the real
    impact-volume dial for the plan's absolute weekly jog-minute dose ceiling.

    Use this instead of summing workout durations: a run/walk workout's duration
    counts its walk breaks, which overstates impact by roughly 2x. This buckets
    90-second interval still resolves, and counts a bucket as jogging when its
    start-bucket ``step_count`` sum multiplied by three is at least 140
    steps/min -- or at least 130 steps/min with a heart rate of 130 bpm or
    over -- and the bucket start lies inside any workout window. Workout type
    does not change that classification, and pace decides nothing beyond the
    implausible-pace floor, which remains in force with the positive distance
    guard. A bucket with no step data cannot be a jog bucket, so a session or
    vault without ``step_count`` has no jog minutes at all. The two cadence
    lines are published as ``jog_cadence_threshold_steps_per_min`` (the gait
    line) and ``jog_effort_cadence_threshold_steps_per_min`` with
    ``jog_effort_heart_rate_threshold_bpm`` (the heart-rate-confirmed lane).
    Returns per-week (Monday anchored) or per-day rows with jog_minutes,
    jog_miles, average jog pace, walking equivalents, and jog_change_pct vs the
    previous period.

    Jog minutes, not workout duration, are the volume dial; the two are not
    convertible. The plan's governing dials are the longest continuous jog
    block at HR <= 150 and the absolute weekly jog-minute dose ceiling.
    jog_change_pct is diagnostic context for explaining week-over-week change,
    not a governing rule. It is null whenever it would not mean what it says —
    a partial period, a partial predecessor, or a predecessor with no jogging —
    and 'jog_change_note' says which. Never substitute your own division in
    that case: the current week is partial all week, and 2 days measured against
    7 reads as a 71% drop that did not happen. 'partial' and 'days_covered' say
    how much of the period has happened; 'no_data' marks a period with no
    distance samples at all (those are emitted as zeros so the sequence has no
    gaps to compare across). A day that holds a running, walking or hiking
    workout whose samples have not synced is different: it is unmeasured, so
    its figures are null with ``samples`` "not_synced", and a week lists such
    days in ``samples_not_synced_days`` with a total over the measured days.
    A treadmill or other indoor session records no per-sample distance, so a
    day whose only such workout is indoor is null with ``samples``
    "not_recorded", and a week lists it in ``samples_not_recorded_days``, never
    zero.

    'jog_threshold_sensitivity' gives jog_minutes recomputed at CADENCE cutoffs
    either side of the live one, and 'jog_near_threshold' the share of eligible
    buckets just below that cutoff. A drop in jog_minutes can therefore reflect
    the hard cadence edge rather than less running — check these before
    reporting a fall in volume.

    When ``weeks_per_block`` is set (for example, ``4``), the same tool also
    returns ``block_comparison``: two adjacent blocks of that many Monday-
    anchored weeks, their per-week ``jog_minutes`` inputs, means, totals, and
    mean and total deltas plus a total-based percentage change. The percentage
    is withheld when the prior total is zero or the published mean change is
    only rounding noise. ``anchor`` must be ``last_complete_week`` or
    ``last_day_with_data``. The former drops a partial trailing week; the latter
    includes it. ``start`` and ``end`` are required and never default to today;
    the completeness output states the session's ``as_of`` horizon.

    Note that walk_minutes covers ALL ambulatory movement the watch saw, not
    just deliberate walks, so it runs far higher than session time — don't
    report it as exercise volume. Dates are local YYYY-MM-DD.

    `publishable_facts` carries each measured period's jog distance, jog
    pace, walk distance, walk minutes and jog_change_pct, and the block
    comparison's changes, each labelled with what it is and its period."""
    for label, value in (("start", start), ("end", end)):
        try:
            date.fromisoformat(value)
        except ValueError:
            return {"error": f"{label} must be YYYY-MM-DD"}
    if start > end:
        return {"error": "start must be on or before end"}
    settings = ctx.settings()
    local_timezone = _as_timezone(settings["local_timezone"])
    declared_unit_system = settings["unit_system"]
    metric_units = declared_unit_system == "metric"
    clamped: dict[str, str] = {}
    conn = ctx.read_only()
    try:
        as_of = A.request_as_of(conn, ctx)
        as_of_date = date.fromisoformat(as_of)
        requested_start = date.fromisoformat(start)
        if requested_start > as_of_date:
            return {"start": start, "end": end, "by": by, "as_of": as_of,
                    "count": 0, "periods": [],
                    "reason": "window_after_as_of"}
        # A pinned as-of clamps the echoed end too, so the window this
        # result names is the window it read (production keeps its echo).
        dates_in, clamped = _clamp_to_as_of(ctx, end=end)
        end = dates_in["end"]

        effective_end = min(date.fromisoformat(end), as_of_date).isoformat()
        A.check_impact_volume_by(by)
        # One classification of the window feeds both the period rows and the
        # cadence-sensitivity table, so they cannot disagree and the vault's
        # raw samples are bucketed once.
        bucket_rows = mx.impact_bucket_rows(
            conn, "local_date BETWEEN ? AND ?", (start, effective_end))
        rows = A.impact_volume(conn, start, effective_end, by=by,
                               metric_units=metric_units,
                               bucket_rows=bucket_rows)
        sens = _jog_threshold_sensitivity(conn, start, effective_end,
                                          bucket_rows=bucket_rows)
        unsynced, unsynced_weeks, recorded, recorded_weeks = _impact_unsynced_days(
            conn, start, effective_end, bucket_rows, metric_units=metric_units)
        # Fill periods analysis had no rows for, then recompute the change
        # column over the complete sequence. The same labelled rows feed block
        # comparison. Do this while the read-only connection is open only
        # because the source rows are computed here; the helper itself is pure.
        periods = _impact_periods(
            rows, start, effective_end, by, as_of=as_of,
            local_timezone=local_timezone, metric_units=metric_units,
            unsynced_days=unsynced, unsynced_weeks=unsynced_weeks,
            not_recorded_days=recorded, not_recorded_weeks=recorded_weeks)
    except ValueError as e:
        return {"error": str(e)}
    finally:
        conn.close()
    if not rows:
        return _mark_clamped({
            "start": start, "end": end, "by": by, "as_of": as_of,
            "count": 0, "periods": [],
            # This is an unavailable window, not a measured zero. Keep
            # the distinction in the Python result so a model cannot turn
            # an empty list into "you did nothing".
            "data_status": "unavailable",
            "reason": (f"vault has no distance samples in {start}..{end}; "
                       "this is no data, not zero activity")}, clamped)

    out = {"start": start, "end": end, "by": by, "as_of": as_of,
           "count": len(periods), "periods": periods,
           # The whole jog rule's thresholds, not only the gait line: a bucket
           # is jog at the gait cadence, or at the effort cadence with a heart
           # rate at or over the effort heart-rate line. Publishing one number
           # for a two-lane rule invites the model to state the rule from it.
           "jog_cadence_threshold_steps_per_min": A.IMPACT_JOG_CADENCE_MIN,
           "jog_effort_cadence_threshold_steps_per_min":
               A.IMPACT_JOG_EFFORT_CADENCE_MIN,
           "jog_effort_heart_rate_threshold_bpm": A.IMPACT_JOG_HR_MIN}
    for row in periods:
        if "jog_minutes" in row:
            _add_presentation(row, "jog_minutes", row.get("period"),
                              row.get("jog_minutes"), field="jog_minutes")
    if sens:
        out["jog_threshold_sensitivity"] = sens["sensitivity"]
        out["jog_near_threshold"] = sens["near"]
    if weeks_per_block is not None:
        if by != "week":
            out["block_comparison_error"] = (
                "weeks_per_block is only valid when by='week'"
            )
        elif (isinstance(weeks_per_block, bool)
              or not isinstance(weeks_per_block, int)
              or weeks_per_block < 1):
            out["block_comparison_error"] = "weeks_per_block must be a positive integer"
        else:
            comparison = _impact_block_comparison(
                periods, start, end, weeks_per_block, anchor, as_of=as_of,
                local_timezone=local_timezone
            )
            if "error" in comparison:
                out["block_comparison_error"] = comparison["error"]
            else:
                for block in (comparison.get("blocks") or {}).values():
                    _add_stat_presentations(block, "jog_minutes",
                                            block.get("period"))
                out["block_comparison"] = comparison
    out[_PUBLISHABLE_FACTS_KEY] = _impact_facts(out, metric_units)
    return _fit_declared_facts(_mark_clamped(out, clamped))


@tool
def get_sleep_regularity(ctx: VaultContext, start: str | None = None, end: str | None = None) -> dict:
    """How regular the user's sleep TIMING is, over the whole sleep-timing series.

    'interval_regularity.match_pct' is NOT the Sleep Regularity Index and must
    not be compared against published SRI values. Real SRI is computed from
    minute-level sleep/wake state and is scaled -100..+100. This reconstructs
    one [bedtime, wake_time] interval per night and reports the percentage of
    minutes matching the state 24 hours later, so it counts sleep latency and
    every mid-night awakening as sleep. 'calibration' quantifies exactly that:
    it compares the reconstructed interval against real staged sleep on the
    ~1,000 days that carry both, and gives the mean bias in minutes with limits
    of agreement. Against 1,060 days carrying real sleep stages the proxy runs
    +36.2 minutes high on average, with limits of agreement from -248 to +320
    minutes — it tracks on average and disagrees badly on any single night.
    Quote the bias whenever you quote the score.

    'midpoint_variability' is the rolling 28-day SD of sleep midpoint in hours
    — lower is more regular, and it is the cleanest week-to-week signal here.
    Its 'latest_window' is the span of nights the latest SD was computed from;
    'start'/'end' above echo the request and are not the span of the data.
    'cosinor' separates the seasonal swing from linear drift: read
    'drift_hours_per_year' as bedtime creep with the seasonal component removed.
    'plan_compliance' reports three configured bedtime bands: nights inside
    the 11:00 PM anchor, social nights from after 23:00 through 00:30, and
    nights past the 00:30 limit. The middle band is NOT graded either way — the
    plan allows social nights to run to 12:30 and nothing in the data tells a
    social night from a scrolling night. 'inside_anchor_pct' counts only the
    first band, so it is not a compliance score and its complement is not a
    shortfall: report all three counts, and never call a social night a miss.

    The sleep-timing series is typically the largest coherent one in the DB and
    runs continuously through gaps in watch coverage, which can make it the only
    variable that links a much earlier era of a training history to the present
    one. Sleep is attributed to
    the WAKE day. Dates are local YYYY-MM-DD; both default to all of history."""
    if err := _bad_dates(start=start, end=end):
        return {"error": err}
    local_timezone = _as_timezone(ctx.settings()["local_timezone"])
    dates_in, clamped = _clamp_to_as_of(ctx, start=start, end=end)
    start, end = dates_in["start"], dates_in["end"]
    start = start or "2016-01-01"
    if end is None and _session_as_of(ctx) is not None:
        # A pinned as-of replaces the wall clock; production keeps it.
        conn = ctx.read_only()
        try:
            end = A.request_as_of(conn, ctx)
        finally:
            conn.close()
    end = end or _today(local_timezone).isoformat()
    if start > end:
        return {"error": "start must be on or before end"}
    conn = ctx.read_only()
    try:
        out = {
            "start": start, "end": end,
            "interval_regularity": SR.interval_regularity(
                SR.nights_from_db(conn, start, end)),
            "calibration": SR.calibrate_against_stages(conn, start, end),
            "midpoint_variability": SR.midpoint_variability(conn, start, end),
            "cosinor": SR.cosinor(*_midpoint_series(conn, start, end)),
            "plan_compliance": SR.plan_compliance(conn, start, end),
            "not_sri": ("Reconstructed from bedtime/wake timing, not from "
                        "minute-level sleep/wake state. Not comparable to "
                        "published SRI values."),
        }
        midpoint = out.get("midpoint_variability") or {}
        # The leaf's period is the window the value measures, never the query
        # window: an unset start is an all-of-history sentinel, and its period
        # label reached a refusal as the span of the user's data (#357).
        window = midpoint.get("latest_window") or {}
        leaf = (mx.presentation_leaf(
            "sleep_midpoint_sd_28d", f"{window['start']}:{window['end']}",
            midpoint.get("latest_sd_hours"), field="latest_sd_hours")
            if window.get("start") and window.get("end") else None)
        if leaf is not None:
            midpoint["presentation"] = leaf
        return _mark_clamped(out, clamped)
    finally:
        conn.close()


def _midpoint_series(conn, start: str, end: str):
    rows = conn.execute(
        "SELECT date, last AS v FROM daily_metrics WHERE metric = 'sleep_midpoint' "
        "AND " + mx.current_daily_metrics_predicate(conn) + " "
        "AND date BETWEEN ? AND ? AND last IS NOT NULL ORDER BY date",
        (start, end)).fetchall()
    return [r["date"] for r in rows], [r["v"] for r in rows]


@tool
def get_training_load_detail(ctx: VaultContext, start: str | None = None,
                             end: str | None = None) -> dict:
    """Daily session-scoped training load, and what the live ACWR is built on.

    'hr_load_proxy' is an intensity-aware load measure computed per WORKOUT and
    summed per day. It is NOT TRIMP: the functional form is Banister's, but
    HR_rest and HR_max here are estimated from observational data rather than
    measured under the protocols the published formula assumes, and heart rate
    during run/walk intervals is not continuous-exercise intensity. Its units
    are arbitrary — compare it against itself over time, never against a
    published load figure.

    A day with workouts but no usable heart-rate coverage reports
    status 'unknown' and load null. That is NOT a rest day, and must never be
    read or reported as one: a week of non-wear once produced 'acwr 0.08,
    detraining' from exactly that confusion. 'sessions_without_hr' says how many
    sessions could not be measured.

    'live_acwr' is what get_briefing reports, and SINCE 2026-08-09 it is computed
    from hr_load_proxy. It was computed from active_energy before that date.
    THE TWO ARE NOT INTERCHANGEABLE and any insight, review or briefing written
    before 2026-08-09 quotes the active_energy figure: never compare an ACWR
    number from an older insight against one from this tool. Over the 40 days to
    2026-08-09 the two inputs agreed on the band 32% of the time — active_energy
    read 'sweet-spot' on all 40, including the mid-July week where jog minutes
    more than quadrupled, because it counts all daily movement and cannot see
    intensity. hr_load_proxy read 'ramping-fast' through that week.

    For ACWR only, a day with no session but with the watch worn counts as a
    zero, because a rest day's training load is zero by observation. A day the
    watch was OFF stays absent and is never zeroed.

    Dates are local YYYY-MM-DD; both default to the last 90 days."""
    if err := _bad_dates(start=start, end=end):
        return {"error": err}
    local_timezone = _as_timezone(ctx.settings()["local_timezone"])
    dates_in, clamped = _clamp_to_as_of(ctx, start=start, end=end)
    start, end = dates_in["start"], dates_in["end"]
    if end is None and _session_as_of(ctx) is not None:
        # A pinned as-of replaces the wall clock (the window end and the
        # day live_acwr is computed at); production keeps it.
        conn = ctx.read_only()
        try:
            end = A.request_as_of(conn, ctx)
        finally:
            conn.close()
    end = end or _today(local_timezone).isoformat()
    start = start or (date.fromisoformat(end) - timedelta(days=90)).isoformat()
    if start > end:
        return {"error": "start must be on or before end"}
    conn = ctx.read_only()
    try:
        days = HL.daily_load(conn, start, end)
        return _mark_clamped({
            "start": start, "end": end,
            "days": days,
            "days_unknown": sum(1 for d in days if d["status"] == "unknown"),
            "live_acwr": A.training_load(conn, as_of=end),
            "live_acwr_input": A.ACWR_LOAD_METRICS[0],
            "note": ("live_acwr has been computed from hr_load_proxy since "
                     "2026-08-09; before that date it came from active_energy "
                     "and the two are not comparable. Units are arbitrary."),
        }, clamped)
    finally:
        conn.close()


NOT_SYNCED_FORM_REFUSAL = {"status": "samples_not_synced",
                           "reason": "samples_not_synced",
                           "jog_minutes": None}
NOT_RECORDED_FORM_REFUSAL = {"status": "samples_not_recorded",
                             "reason": "samples_not_recorded",
                             "jog_minutes": None}


@tool
def get_run_form(ctx: VaultContext, workout_date: str | None = None, start: str | None = None,
                 end: str | None = None) -> dict:
    """Running form for one session, or the banded weekly trend over a range.

    THREE THINGS TO KNOW BEFORE QUOTING ANY NUMBER FROM THIS TOOL.

    First, 'efficiency_change_pct' is NOT aerobic decoupling and the familiar
    <5% rule does not apply to it. Decoupling is defined on prolonged
    steady-state efforts; these are 35-50 minute run/walk sessions containing
    10-25 minutes of jogging. Efficiency here is speed/HR over jog buckets only,
    compared between the first and second half of cumulative JOG time — so walk
    breaks cannot decide the answer by where they happened to fall. Negative
    means efficiency fell across the session.

    Second, judge a session against 'personal_reference', not against any
    published figure. That block is the user's own distribution of the same
    measure, with 'minimum_detectable_change_pct' being roughly the smallest
    shift that clears the noise in their own history. A change smaller than that
    is not a finding. The reference excludes the session being reported, so it
    is not compared against itself.

    Third, 'walk_structure' is where late fatigue usually shows first in a
    run/walk session: compare 'first_half_walk_fraction' with
    'second_half_walk_fraction'. The efficiency ratio has to exclude walk
    buckets or pace swamps it, so this is the part it cannot see.

    Nothing here controls for terrain, grade, heat, humidity, surface or GPS
    quality — none of which are in the Apple Health export. Every number is
    descriptive. The 13-15 min/mi reference band used for the weekly trend was
    chosen from an observed training week and is not an independent standard.

    Pass workout_date for one session, start+end for the weekly trend, or
    nothing for the most recent run. Dates are local YYYY-MM-DD."""
    if err := _bad_dates(workout_date=workout_date, start=start, end=end):
        return {"error": err}
    dates_in, clamped = _clamp_to_as_of(ctx, workout_date=workout_date,
                                        start=start, end=end)
    workout_date = dates_in["workout_date"]
    start, end = dates_in["start"], dates_in["end"]
    settings = ctx.settings()
    declared_unit_system = _unit_system(settings)
    metric_units = declared_unit_system == "metric"
    conn = ctx.read_only()
    try:
        if start and end:
            if start > end:
                return {"error": "start must be on or before end"}
            return _mark_clamped({"mode": "trend", **RF.banded_weekly(
                conn, start, end, metric_units=metric_units)}, clamped)

        active = db.workout_mark_condition(conn, "w")
        if workout_date:
            row = conn.execute(
                "SELECT w.start_utc, w.end_utc, w.local_date, w.is_indoor, "
                "w.fitness_machine FROM workouts AS w "
                "WHERE w.workout_type = 'running' AND w.local_date = ? "
                f"AND {active} ORDER BY w.duration_min DESC LIMIT 1",
                (workout_date,)).fetchone()
        elif _session_as_of(ctx) is None:
            row = conn.execute(
                "SELECT w.start_utc, w.end_utc, w.local_date, w.is_indoor, "
                "w.fitness_machine FROM workouts AS w "
                f"WHERE w.workout_type = 'running' AND {active} "
                "ORDER BY w.start_utc DESC LIMIT 1").fetchone()
        else:
            # The most recent run on or before the as-of.
            row = conn.execute(
                "SELECT w.start_utc, w.end_utc, w.local_date, w.is_indoor, "
                "w.fitness_machine FROM workouts AS w "
                f"WHERE w.workout_type = 'running' AND {active} "
                "AND w.local_date <= ? "
                "ORDER BY w.start_utc DESC LIMIT 1",
                (A.request_as_of(conn, ctx),)).fetchone()
        if not row:
            return {"found": False,
                    "error": f"no running workout on {workout_date}"
                             if workout_date else "no running workouts on record"}

        buckets = A.mx.bucket_series(conn, row["start_utc"], row["end_utc"],
                                     metric_units=metric_units)
        if buckets:
            efficiency = RF.efficiency_change_from_buckets(
                buckets, metric_units=metric_units)
            walk = RF.walk_structure_from_buckets(
                buckets, metric_units=metric_units)
        else:
            # Zero buckets is unmeasured, not "0 min of jogging". An indoor or
            # machine session never records distance; any other session's
            # samples may still sync. Each gets its own refusal.
            refusal = (NOT_RECORDED_FORM_REFUSAL if A.recorded_indoors(row)
                       else NOT_SYNCED_FORM_REFUSAL)
            efficiency = walk = dict(refusal)

        return _mark_clamped({
            "mode": "session",
            "found": True,
            "date": row["local_date"],
            "efficiency_change": efficiency,
            "walk_structure": walk,
            "personal_reference": RF.personal_reference(
                conn, "2026-01-01", row["local_date"],
                exclude_start_utc=row["start_utc"], metric_units=metric_units),
        }, clamped)
    finally:
        conn.close()


@tool
def get_briefing(ctx: VaultContext, scope: str = "daily", day: str | None = None) -> dict:
    """Deterministic health briefing: coverage, recovery readiness, trends,
    training load (ACWR), movers, long-term deltas, safe suggestions, highlights,
    and ordered talking points. scope='daily' (compact) or 'deep' (full) — any
    other scope is an 'error', not a near-enough default. 'day' defaults to the
    latest data date. Read-only; precomputed — prefer this over assembling
    metrics by hand."""
    if err := _bad_dates(day=day):
        return {"error": err}
    # Unvalidated, an unknown scope fell through to daily's mover count and no
    # long-term section, then echoed 'scope': 'weekly' back — a deep briefing
    # the agent had every reason to believe it had received.
    if scope not in BRIEFING_SCOPES:
        return {"error": f"scope={scope!r} is not a briefing scope; use "
                         f"{' or '.join(repr(s) for s in BRIEFING_SCOPES)}"}
    dates_in, clamped = _clamp_to_as_of(ctx, day=day)
    day = dates_in["day"]
    settings = ctx.settings()
    declared_unit_system = _unit_system(settings)
    metric_units = declared_unit_system == "metric"
    conn = ctx.read_only()
    try:
        # request_as_of is what build_briefing resolved an unset day to
        # before #596, so production's briefing is unchanged.
        return _mark_clamped(
            A.build_briefing(conn, scope=scope,
                             as_of=day or A.request_as_of(conn, ctx),
                             metric_units=metric_units,
                             through=_session_as_of(ctx)),
            clamped)
    finally:
        conn.close()


@tool
def get_latest(ctx: VaultContext, metric: str) -> dict:
    """Most recent reading for a metric: the latest daily aggregate plus the
    most recent stored sample (value + local timestamp).

    `latest_sample.resolution_seconds` says what that sample IS, for THIS
    vault. 0 means it is a sample as the device recorded it. A positive
    number means the vault stores that series aggregated into windows of
    that width (D9), so the value is a sum over the window and the
    timestamp is its earliest sample — calling it "the latest reading"
    would be a claim about an instant that never happened. When this
    vault's build resolution was never recorded, `resolution_seconds` is
    null and `latest_sample.resolution_status` says so explicitly, rather
    than assuming today's build width applies to a vault that may predate
    it.
    """
    unit_system = _unit_system(ctx.settings())
    conn = ctx.read_only()
    try:
        if not _metric_exists(conn, metric):
            return _unknown_metric(metric)
        col = _value_col(metric)
        if _session_as_of(ctx) is None:
            dm = conn.execute(
                f"SELECT date, {col} v, unit FROM daily_metrics WHERE metric = ? AND "
                + mx.current_daily_metrics_predicate(conn) + " "
                f"ORDER BY date DESC LIMIT 1", (metric,)).fetchone()
        else:
            # The latest day on or before the as-of. The raw sample below is
            # read on that same day, so it cannot come from after it either.
            dm = conn.execute(
                f"SELECT date, {col} v, unit FROM daily_metrics WHERE metric = ? "
                "AND date <= ? AND " + mx.current_daily_metrics_predicate(conn)
                + " ORDER BY date DESC LIMIT 1",
                (metric, A.request_as_of(conn, ctx))).fetchone()
        # Keep the raw sample on the same local day and with the same total
        # order as daily_metrics.last. Otherwise a last-valued metric could
        # report two different readings under one label when a malformed
        # local_date or a timestamp tie put the rows on different paths.
        # Two independent reasons the sample half may be withheld, and they
        # are not the same reason: D3 (the series is not in this vault at all)
        # and RAW_SAMPLES (this session's output reaches a provider). Both must
        # say which, or "no sample" reads as a claim about the data.
        raw = conn.execute(
            "SELECT value, unit, start_local FROM records WHERE metric = ? "
            "AND local_date = ? ORDER BY start_utc DESC, end_utc DESC, id DESC "
            "LIMIT 1", (metric, dm["date"])).fetchone() \
            if dm and V.raw_series_available(metric) and ctx.can(RAW_SAMPLES) \
            else None
        # This vault's OWN recorded resolution (health_advisor#332), not the
        # module's current build plan — a vault built at a different width,
        # or never marked at all, must not be reported as if it matched
        # today's constant. Must be read before conn closes below.
        resolution_seconds = V.raw_resolution_seconds(conn, metric) if raw else None
    finally:
        conn.close()
    day_value, day_unit = (V.convert_for_unit_system(
        dm["v"], dm["unit"] or nz.canonical_unit(metric, None), unit_system)
        if dm else (None, None))
    raw_value, raw_unit = (V.convert_for_unit_system(
        raw["value"], raw["unit"] or nz.canonical_unit(metric, None), unit_system)
        if raw else (None, None))
    latest_sample = None
    if raw:
        latest_sample = {"value": _r(raw_value), "unit": raw_unit,
                         "local_time": raw["start_local"],
                         "resolution_seconds": resolution_seconds}
        if resolution_seconds is None:
            # Absence is not a fact (#326): say why there is no number
            # rather than publish a bare null a caller can round to zero.
            latest_sample["resolution_status"] = (
                "unknown: this vault records no build resolution for "
                f"{metric!r}"
            )
    out = {
        "metric": metric, "agg": _agg(metric),
        "latest_day": {"date": dm["date"], "value": _r(day_value), "unit": day_unit} if dm else None,
        "latest_sample": latest_sample,
    }
    _add_caveat(out, metric)
    if out["latest_day"] is not None:
        _add_presentation(out["latest_day"], metric, dm["date"],
                          out["latest_day"]["value"], field="value")
    if out["latest_sample"] is not None:
        _add_presentation(out["latest_sample"], metric, dm["date"],
                          out["latest_sample"]["value"], field="value")
    if not V.raw_series_available(metric):
        # `latest_sample: null` alone would say "the last reading has no
        # timestamp", which is a claim about the data. Say which it is.
        out["latest_sample_status"] = V.raw_unavailable(
            metric, needed_for="the most recent raw sample")
    elif not ctx.can(RAW_SAMPLES):
        out["latest_sample_status"] = {
            "status": "withheld",
            "metric": metric,
            "reason": "provider_facing_session",
            "detail": (
                "This session's output reaches a model provider, so it does not "
                "receive values identifying a single stored reading. The daily "
                "aggregate above is the answer to use; nothing about it is "
                "withheld."
            ),
        }
    return out


# --------------------------------------------------------------------------- #
# correlation tools
# --------------------------------------------------------------------------- #
def _corr_window(conn, metric_y: str, period: str,
                 ctx: VaultContext) -> tuple[str, str]:
    """Resolve a period spec to [start, end] anchored on metric_y's latest
    date (as of the session, when it pins one)."""
    anchor = _metric_anchor(conn, metric_y, ctx)
    start_iso, end_iso = _parse_period(period, anchor)
    if start_iso is None:  # 'all'
        start_iso = conn.execute(
            "SELECT MIN(date) FROM daily_metrics WHERE metric = ? AND "
            + mx.current_daily_metrics_predicate(conn), (metric_y,)
        ).fetchone()[0]
    return start_iso, end_iso


@tool
def correlate_metrics(ctx: VaultContext, metric_x: str, metric_y: str, lag_days: int = 0,
                      period: str = "90d") -> dict:
    """Correlation between two daily metrics with optional lag. lag_days=1
    tests 'x on day D-1 vs y on day D' (e.g. yesterday's activity vs tonight's
    sleep); lag_days=0 is same-day. Pairs days present in BOTH series over the
    period ('30d','12w','6m','1y','all'; anchored to metric_y's latest date);
    watch-derived metrics exclude days with wear_hours < 12. Returns Pearson r
    (with 95% CI), Spearman rho, p-values, n_pairs, coverage, and caveats.
    Correlation is NOT causation — report it as an association."""
    conn = ctx.read_only()
    cold_block = None
    try:
        for m in (metric_x, metric_y):
            if not _metric_exists(conn, m):
                return _unknown_metric(m)
        lag_days = max(0, min(int(lag_days), 7))
        try:
            start_iso, end_iso = _corr_window(conn, metric_y, period, ctx)
        except ValueError as e:
            return {"error": str(e)}
        xs, ys, meta = C.paired_series(conn, metric_x, metric_y, lag_days,
                                       start_iso, end_iso)
        res = C.correlate(xs, ys)
        if res["status"] == "insufficient_data":
            from . import cold_start
            cold_block = cold_start.describe(
                conn, end_iso, metric_x=metric_x, metric_y=metric_y,
                surfaces={"correlate"})["correlate"]
    finally:
        conn.close()
    lag_semantics = ("same day" if lag_days == 0 else
                     f"{metric_x} on day D-{lag_days} vs {metric_y} on day D")
    caveats = []
    if res["status"] == "ok":
        if res["n_pairs"] < 20:
            caveats.append(f"only {res['n_pairs']} paired days — low confidence")
        for name, cov in ((metric_x, meta["coverage_x_pct"]),
                          (metric_y, meta["coverage_y_pct"])):
            if cov is not None and cov < 80:
                caveats.append(f"{name} present on only {cov}% of window days")
        if meta["dropped_low_wear"]:
            caveats.append(f"{meta['dropped_low_wear']} days excluded for wear_hours < 12")
        # health_advisor#434: the catalogue's own caveat (e.g. body_fat_percentage
        # is a pure function of body_mass on this device) travels with the figure
        # regardless of what it's being correlated against, and a pair coupled
        # through derived_from gets an explicit "not independent" flag — this is
        # the surface catalog.caveat() exists to reach.
        for name in (metric_x, metric_y):
            c = nz.caveat(name)
            if c:
                caveats.append(f"{name}: {c}")
        if C.derived_pair(metric_x, metric_y):
            caveats.append(
                f"{metric_x} and {metric_y} are coupled through the metric "
                "catalogue's derived_from marker — this is not an independent "
                "finding, do not report it as one"
            )
        caveats.append("correlation is not causation — report as association")
    return {"metric_x": metric_x, "metric_y": metric_y, "lag_days": lag_days,
            "lag_semantics": lag_semantics, "period": period,
            "window": [start_iso, end_iso], **meta, **res,
            **({"cold_start": cold_block, "status_text": cold_block["status_text"]}
               if cold_block is not None else {}),
            "caveats": caveats}


@tool
def scan_correlations(ctx: VaultContext, target: str, period: str = "90d", lags: str = "0,1",
                      max_results: int = 15) -> dict:
    """Sweep ALL metrics against `target` at each lag (comma-separated day
    lags, e.g. '0,1'; lag 1 = candidate on day D-1 vs target on day D) and
    rank associations by |Spearman rho|. All p-values are jointly corrected
    with Benjamini-Hochberg FDR (q=0.10): only trust passed_fdr=true, and use
    tested_count to report honestly ('3 of 41 associations survived
    correction'). related_group=true pairs are trivially coupled (e.g. sleep
    stages vs total sleep, or a metric and something the catalogue marks as
    derived from it, such as body_fat_percentage vs body_mass) — never report
    them as findings. Each row's `caveats` carries any catalogue caveat for
    the target or candidate metric. Follow up on interesting hits with
    correlate_metrics."""
    conn = ctx.read_only()
    try:
        if not _metric_exists(conn, target):
            return _unknown_metric(target)
        try:
            lag_list = tuple(sorted({max(0, min(int(p), 7))
                                     for p in lags.split(",") if p.strip()})) or (0,)
        except ValueError:
            return {"error": "lags must be comma-separated integers, e.g. '0,1'"}
        try:
            start_iso, end_iso = _corr_window(conn, target, period, ctx)
        except ValueError as e:
            return {"error": str(e)}
        tests = C.scan(conn, target, start_iso, end_iso, lag_list)
    finally:
        conn.close()
    n_pass = sum(1 for t in tests if t["passed_fdr"])
    max_results = max(1, min(int(max_results), 50))
    return {"target": target, "period": period, "window": [start_iso, end_iso],
            "lags": list(lag_list), "fdr_q": C.FDR_Q,
            "tested_count": len(tests), "passed_fdr_count": n_pass,
            "note": (f"{n_pass} of {len(tests)} tested associations passed FDR "
                     f"(q={C.FDR_Q}). Ignore related_group=true rows."),
            "results": tests[:max_results]}


# --------------------------------------------------------------------------- #
# write tools: write_insight (daily digests) + log_subjective (check-in)
# --------------------------------------------------------------------------- #
@tool
def write_insight(ctx: VaultContext, day: str, text: str, tags: str = "") -> dict:
    """Record a daily insight/summary (the only write operation). 'day' is the
    date the insight is about (YYYY-MM-DD); 'tags' is a comma-separated list.
    Shown on the Grafana dashboard."""
    try:
        date.fromisoformat(day)
    except ValueError:
        return {"ok": False, "error": "day must be YYYY-MM-DD"}
    if not text or not text.strip():
        return {"ok": False, "error": "text is required"}
    conn = ctx.connect()
    try:
        db.init_db(conn)
        rid = db.write_insight(conn, day, text.strip(), tags.strip())
    finally:
        conn.close()
    return {"ok": True, "id": rid, "day": day, "tags": tags}


@tool
def log_subjective(ctx: VaultContext, day: str, stress: int | None = None,
                   soreness: int | None = None, energy: int | None = None,
                   sleep_quality: int | None = None,
                   caffeine_drinks: float | None = None,
                   alcohol_drinks: float | None = None,
                   food_note: str = "", jog_niggle: str = "",
                   jog_niggle_detail: str = "", talk_test: str = "",
                   waist_circumference: float | None = None,
                   waist_circumference_unit: str = "",
                   notes: str = "") -> dict:
    """Store the user's nightly subjective check-in for a day (YYYY-MM-DD).
    Scales: stress, soreness (muscle), energy, sleep_quality (last night's
    sleep) are integers 1=lowest/worst to 5=highest/best for energy and
    sleep_quality, 5=most severe for stress and soreness. caffeine_drinks /
    alcohol_drinks are counts of drinks (non-negative; 0 is a valid answer).
    waist_circumference is a self-reported tape measurement. It is stored in
    the catalog's canonical length unit and is attributed to this check-in,
    never to HealthKit. If no unit is supplied, the vault's declared unit
    system selects the input unit (the legacy/default system is canonical
    inches; metric vaults accept cm). 'notes' is a catch-all for anything that doesn't fit (illness, travel,
    niggles, life events).

    Three further fields, kept deliberately cheap to answer — one free-text
    line every night, two taps on jog days:
      food_note          free text, EVERY night. What they ate or drank that is
                         worth noting.
      jog_niggle         'y' or 'n', JOG DAYS ONLY, with
      jog_niggle_detail  free text: where, and whether it changed the session.
                         This replaces the 1-5 soreness scale FOR RUNNING only.
                         Keep logging `soreness` as well — the 1-5 series is
                         still the right instrument for hikes, where it moves.
      talk_test          'comfortable' | 'not_sure' | 'not_comfortable',
                         JOG DAYS ONLY.
    An out-of-domain jog_niggle or talk_test is rejected rather than stored.

    Gather the answers first, then call this ONCE with every field given;
    omit fields that weren't answered. Upserts per day: a later correction
    ("actually 2 beers", including for a previous day) is another call with
    just that field — other fields keep their stored values. Numeric fields
    also become daily metrics (subjective_stress, subjective_soreness,
    subjective_energy, subjective_sleep_quality, caffeine_drinks,
    alcohol_drinks) usable in summaries and correlations. Notes are replaced
    only when provided — they cannot be cleared to empty. 'day' must be today or
    earlier: a check-in is a report of a day that happened."""
    if err := _bad_dates(day=day):
        return {"ok": False, "error": err}
    settings = ctx.settings()
    local_timezone = _as_timezone(settings["local_timezone"])
    today = _today(local_timezone).isoformat()
    # A check-in about a day that hasn't happened is not a correction anyone can
    # make. Left open, a mis-parsed "tomorrow" writes a future row that then
    # mirrors into daily_metrics and shifts every baseline that reads forward.
    if day > today:
        return {"ok": False,
                "error": f"day={day!r} is in the future; a check-in reports a "
                         "day that has happened. Today is "
                         f"{today}."}
    conn = ctx.connect()
    try:
        db.init_db(conn)
        unit_system = _unit_system(settings)
        row = subj.log(conn, day, stress=stress, soreness=soreness,
                       energy=energy, sleep_quality=sleep_quality,
                       caffeine_drinks=caffeine_drinks,
                       alcohol_drinks=alcohol_drinks,
                       food_note=food_note.strip() or None,
                       jog_niggle=jog_niggle.strip() or None,
                       jog_niggle_detail=jog_niggle_detail.strip() or None,
                       talk_test=talk_test.strip() or None,
                       waist_circumference=waist_circumference,
                       waist_circumference_unit=waist_circumference_unit.strip() or None,
                       unit_system=unit_system,
                       notes=notes.strip() or None)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    finally:
        conn.close()
    return {"ok": True, "stored": row}


@tool
@_clamps_dates("start_date", "end_date",
               pairs=(("start_date", "end_date"),))
def get_subjective(ctx: VaultContext, start_date: str, end_date: str) -> dict:
    """Subjective check-in rows (stress/soreness/energy/sleep_quality 1-5,
    caffeine/alcohol drink counts, free-text notes) for a date range,
    ascending. This is the only way to read the notes; the numeric fields are
    also ordinary daily metrics queryable via summarize_metric etc.

    `get_subjective` keeps flat day fields and adds `period` equal to the day
    plus `field_metrics` for the non-null rating fields (`stress`, `soreness`,
    `energy`, `sleep_quality`) and drink counts (`caffeine_drinks`,
    `alcohol_drinks`); cite the direct field with its mapped metric
    (`subjective_*` for a rating, the drink metric of the same name for a
    count), and omit `metric` for fields absent from `field_metrics`."""
    if err := _bad_dates(start=start_date, end=end_date):
        return {"ok": False, "error": err}
    # Read-only, like every other read tool. This one opened the 3.6 GB DB
    # WRITABLE and ran init_db's DDL on it on every call — schema churn and a
    # write lock on the production database to answer a SELECT.
    conn = ctx.read_only()
    try:
        days = subj.get_range(conn, start_date, end_date,
                              unit_system=V.unit_system(conn))
    except sqlite3.OperationalError as e:
        # Read-only can no longer CREATE TABLE its way past a missing table, so
        # the missing table has to be an answer instead of a crash.
        if "no such table" not in str(e):
            raise
        return {"days": [], "count": 0,
                "note": "no check-ins have ever been recorded"}
    finally:
        conn.close()
    for row in days:
        # The drink counts are published like any daily metric value: Python
        # renders them with the one formatter, beside the raw figure, so the
        # same day reads identically here and in get_daily_series.
        for field in subj.COUNT_FIELDS:
            if row.get(field) is None:
                continue
            leaf = mx.presentation_leaf(subj.METRIC_NAMES[field], row["period"],
                                        row[field])
            if leaf is not None:
                row.setdefault("presentations", {})[field] = leaf
    return {"days": days, "count": len(days)}


# --------------------------------------------------------------------------- #
# Food catalog — nutrition reference with provenance
# --------------------------------------------------------------------------- #
_TIER_HELP = (
    "source tiers, WORST to BEST: 'estimate' (no source; reasoned from a "
    "similar product), 'web' (a nutrition database or manufacturer page), "
    "'label_text' (the user typed the label numbers), 'label_photo' (the user "
    "sent a photo of the label). These are not interchangeable and every read "
    "returns the tier, so a guess can never present itself as a measurement."
)


def _empty_catalog(e: sqlite3.OperationalError):
    """The catalog table does not exist until the first write, and read tools
    open read-only so they cannot create it. Mirrors get_subjective above."""
    if "no such table" not in str(e):
        raise e
    return {"items": [], "count": 0,
            "note": "the food catalog is empty — nothing has been added yet"}


# A food figure has no metric or period identity, so the closed fact set had
# no slot for it and a narrating model could only omit or deny a catalog's
# own numbers (consumer #578). The food tools now declare them as
# ``publishable_facts``, each naming the leaf it restates.
_FOOD_FIGURES = (("kcal", "Calories", "kcal"),
                 ("protein_g", "Protein", "g"),
                 ("carb_g", "Carbohydrate", "g"),
                 ("fat_g", "Fat", "g"))
# Mirrors fact_template._DECLARED_MAX_TEXT; a longer label is skipped there,
# so a fallback that names no catalog text is used instead.
_FOOD_LABEL_MAX = 320


def _food_label(text: str, fallback: str) -> str:
    """``text`` when the declared-fact builder will accept it, else
    ``fallback`` (catalog names are user text and may be long)."""
    if len(text) <= _FOOD_LABEL_MAX and not any(ord(c) < 32 for c in text):
        return text
    return fallback


def _food_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and np.isfinite(value))


def _food_item_facts(items: list[dict]) -> list[dict]:
    """One declared fact per stored per-serving figure of each catalog row."""
    facts = []
    for index, row in enumerate(items):
        key = row.get("item_key")
        if not isinstance(key, str) or not key:
            continue
        what = (f"one serving ({row.get('serving_desc')}) of "
                f"{row.get('display_name')}, from the food catalog "
                f"(source: {row.get('source')})")
        fields = _FOOD_FIGURES + (("serving_g", "Weight in grams", "g"),)
        for field, noun, unit in fields:
            value = row.get(field)
            if not _food_number(value):
                continue
            facts.append({
                "id": f"food/{key}/per_serving/{field}", "value": value,
                "unit": unit, "restates": f"$.result.items[{index}].{field}",
                "label": _food_label(
                    f"{noun} in {what}",
                    f"{noun} in one serving of catalog item {key}")})
    return facts


def _food_meal_facts(out: dict, pairs: list) -> list[dict]:
    """The meal's summed figures and each item's calories, as declared facts.

    The meal id is a digest of its (item, servings) list, so the same meal
    totalled twice in one turn publishes once, and two different meals never
    share an id. A macro that could not be totalled is null and publishes
    nothing: a partial sum is not a total.
    """
    canon = repr([(str(k), float(n)) for k, n in pairs])
    meal = "food/meal/" + hashlib.sha256(canon.encode()).hexdigest()[:12]
    items = out.get("items") or []
    parts = [f"{row['servings']:g} x {row['display_name']} "
             f"({row['serving_desc']})" for row in items]
    what = (f"the meal of {' + '.join(parts)}, summed from the food catalog "
            f"(weakest source: {out.get('weakest_source')})")
    fallback = (f"the meal of {len(items)} catalog items totalled in this "
                f"call (weakest source: {out.get('weakest_source')})")
    facts = []
    for field, noun, unit in _FOOD_FIGURES:
        value = out.get(field)
        if not _food_number(value):
            continue
        facts.append({
            "id": f"{meal}/{field}", "value": value, "unit": unit,
            "restates": f"$.result.{field}",
            "label": _food_label(f"Total {noun.lower()} in {what}",
                                 f"Total {noun.lower()} in {fallback}")})
    for index, row in enumerate(items):
        if not _food_number(row.get("kcal")):
            continue
        servings = f"{row['servings']:g}"
        facts.append({
            "id": f"food/{row['item_key']}/servings/{servings}/kcal",
            "value": row["kcal"], "unit": "kcal",
            "restates": f"$.result.items[{index}].kcal",
            "label": _food_label(
                f"Calories in {servings} servings ({row['serving_desc']} "
                f"each) of {row['display_name']}, from the food catalog "
                f"(source: {row['source']})",
                f"Calories in {servings} servings of catalog item "
                f"{row['item_key']}")})
    return facts


@tool
def food_lookup(ctx: VaultContext, query: str = "") -> dict:
    """Look up food items and their nutrition per serving from the user's catalog.

    Case-insensitive substring search over the item name and its aliases; an
    empty query returns the whole catalog, which is how you audit what is in
    it. Returns each item's serving description, kcal and macros, plus the
    provenance of those numbers.

    Always call this BEFORE estimating anything the user ate. On a miss, you may
    look the product up online and offer to add it with food_catalog_add — do
    not silently fall back to nutrition facts you remember.

    Every result carries: `source` (%s), `source_detail` (the URL, or what the
    photo showed, or the reasoning behind an estimate), `confirmed` (1 only if
    the user looked at these numbers and agreed), and `verified_at`. When
    you report a number from here, report where it came from.
    `publishable_facts` carries each item's per-serving kcal, macros and
    serving weight, labelled with the item and its source.
    """ % _TIER_HELP
    conn = ctx.read_only()
    try:
        items = fd.search(conn, query)
    except sqlite3.OperationalError as e:
        return _empty_catalog(e)
    finally:
        conn.close()
    return _fit_declared_facts({"items": items, "count": len(items),
                                _PUBLISHABLE_FACTS_KEY: _food_item_facts(items)})


@tool
def food_catalog_add(ctx: VaultContext, item_key: str, display_name: str, serving_desc: str,
                     kcal: float, source: str, source_detail: str,
                     brand: str = "", aliases: str = "",
                     serving_g: float | None = None,
                     protein_g: float | None = None,
                     carb_g: float | None = None, fat_g: float | None = None,
                     confirmed: int = 0, notes: str = "") -> dict:
    """Add or update one item in the user's food catalog.

    THIS REPLACES THE WHOLE ROW. Every field is written from the arguments and
    anything you omit becomes empty — it does NOT keep its previous value. So
    supply the complete set of numbers on every write. This is deliberate: it
    is what stops a row being relabelled from 'estimate' to 'web' while its
    guessed macros quietly survive underneath the better label.

    `item_key` is a stable lowercase slug with no spaces, e.g.
    'tj-strained-greek-yogurt-plain'. `serving_desc` is the label's own serving
    ('3/4 cup', '2 tortillas', '4 oz raw') and every macro is PER THAT SERVING.
    `aliases` is pipe-separated and is what makes a casual mention findable:
    'greek yogurt|strained yogurt'.

    `source` is required and is one of — %s

    `source_detail` is required and must be specific enough that someone could
    re-check the number later: the URL, what the photo showed and when, or the
    reasoning behind an estimate. An entry nobody can audit does not get to
    exist, so a vague detail is worse than no entry.

    Set `confirmed=1` ONLY after you have shown the user the actual numbers and
    they agreed to them. The normal flow is: search the catalog, miss, look the
    product up online, show them what you found WITH the source, and add it
    once they confirm. If you could not find it, say so plainly and offer an
    'estimate' row with your reasoning written into source_detail — never
    present a guess as a lookup.
    """ % _TIER_HELP
    conn = ctx.connect()
    try:
        db.init_db(conn)
        row = fd.add(conn, item_key, display_name, serving_desc=serving_desc,
                     kcal=kcal, source=source, source_detail=source_detail,
                     brand=brand.strip() or None, aliases=aliases.strip() or None,
                     serving_g=serving_g, protein_g=protein_g, carb_g=carb_g,
                     fat_g=fat_g, confirmed=confirmed,
                     notes=notes.strip() or None)
    except (ValueError, TypeError, sqlite3.Error) as e:
        return {"ok": False, "error": str(e)}
    finally:
        conn.close()
    return {"ok": True, "stored": row}


@tool
def food_meal_total(ctx: VaultContext, items: list[dict]) -> dict:
    """Total a meal from catalog items. USE THIS RATHER THAN DOING THE
    ARITHMETIC YOURSELF — deriving numbers is not your job on this project.

    `items` is a list of {"item_key": str, "servings": number}, where servings
    is in units of that item's `serving_desc`. Six mini tortillas whose serving
    is '2 tortillas' means servings=3.

    Returns summed kcal and macros, a per-item breakdown, and two fields that
    matter more than the total:

      `weakest_source`  the worst provenance tier in the meal. This is the
                        headline. A meal containing one 'estimate' item is an
                        estimate, however precise the other rows are.
      `incomplete`      macros that could not be totalled because at least one
                        item is missing them. Those come back as null rather
                        than as a partial sum, because a partial sum reads as a
                        complete number and is not one.

    An unknown item_key is an error, not a skip — a total quietly missing a
    food is worse than no total. Look the item up and add it first.

    `publishable_facts` carries the meal's totals (a null macro publishes
    nothing) and each item's calories for its servings.
    """
    try:
        pairs = []
        for it in items:
            if not isinstance(it, dict) or "item_key" not in it or "servings" not in it:
                raise ValueError(
                    'each item must be {"item_key": str, "servings": number}, '
                    f"got {it!r}")
            pairs.append((it["item_key"], it["servings"]))
    except (ValueError, TypeError) as e:
        return {"ok": False, "error": str(e)}

    conn = ctx.read_only()
    try:
        out = fd.totals(conn, pairs)
    except (ValueError, TypeError, sqlite3.Error) as e:
        return {"ok": False, "error": str(e)}
    finally:
        conn.close()
    return {"ok": True, **out,
            _PUBLISHABLE_FACTS_KEY: _food_meal_facts(out, pairs)}


@tool
@_clamps_dates("start", "end", pairs=(("start", "end"),))
def get_ingest_diagnostics(ctx: VaultContext, metric: str, start: str,
                           end: str) -> dict:
    """Explain HealthKit ingest coverage for one metric and local date range.

    ``arrived`` is stored plus rejected points once the structured rejection
    ledger exists. ``stored`` is the current number
    of matching raw records. ``rejected`` is Python-counted by category and
    ``rejection_details`` preserves the parser's exact detail and raw unit.
    ``last_stored_timestamp`` is grouped by the source in ``records``. An old
    vault with no structured ledger returns ``arrived: 0`` rather than
    fabricating history from its aggregates.

    Dates are inclusive local calendar dates. An empty range is explicit:
    every count is zero and both rejection details and source timestamps are
    empty. This tool is read-only and the vault is supplied by ``ctx``; there
    is no ambient database path.
    """
    if err := _bad_dates(start=start, end=end):
        return {"error": err}
    conn = ctx.read_only()
    try:
        stored_rows = conn.execute(
            "SELECT source, COUNT(*) AS n, MAX(start_utc) AS last_stored_timestamp "
            "FROM records WHERE metric = ? AND local_date BETWEEN ? AND ? "
            "GROUP BY source ORDER BY source",
            (metric, start, end),
        ).fetchall()
        stored = sum(row["n"] for row in stored_rows)
        last_stored = {
            (row["source"] if row["source"] is not None else ""): row["last_stored_timestamp"]
            for row in stored_rows
        }
        has_ledger = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'ingest_diagnostics'"
        ).fetchone() is not None
        arrived = 0
        rejected: dict[str, int] = {}
        rejection_details: list[dict] = []
        if has_ledger:
            for row in conn.execute(
                "SELECT reason, COUNT(*) AS n FROM ingest_diagnostics "
                "WHERE metric = ? AND local_date BETWEEN ? AND ? "
                "GROUP BY reason ORDER BY reason",
                (metric, start, end),
            ):
                rejected[row["reason"]] = row["n"]
            arrived = stored + sum(rejected.values())
            for row in conn.execute(
                "SELECT metric, reason, unit, detail, source, device_id, batch_id, "
                "local_date, COUNT(*) AS n FROM ingest_diagnostics "
                "WHERE metric = ? AND local_date BETWEEN ? AND ? "
                "GROUP BY reason, unit, detail, source, "
                "device_id, batch_id, local_date ORDER BY local_date, reason, detail",
                (metric, start, end),
            ):
                rejection_details.append({
                    "metric": row["metric"], "reason": row["reason"], "count": row["n"],
                    "unit": row["unit"], "detail": row["detail"],
                    "source": row["source"], "device_id": row["device_id"],
                    "batch_id": row["batch_id"], "local_date": row["local_date"],
                })
    finally:
        conn.close()
    return {
        "metric": metric,
        "start": start,
        "end": end,
        "arrived": arrived,
        "stored": stored,
        "rejected": rejected,
        "rejection_details": rejection_details,
        "last_stored_timestamp": last_stored,
        "stored_by_source": [
            {"source": row["source"], "count": row["n"],
             "last_stored_timestamp": row["last_stored_timestamp"]}
            for row in stored_rows
        ],
    }


def _convert_spread(value, unit, unit_system):
    """A spread or difference (sd, minimum detectable change) in the declared
    system. A difference of two temperatures scales but takes no offset, so it
    is the conversion of the value minus the conversion of zero, using the one
    conversion table rather than a second set of factors."""
    if value is None:
        return None
    shifted = V.convert_for_unit_system(value, unit, unit_system)[0]
    origin = V.convert_for_unit_system(0.0, unit, unit_system)[0]
    return _r(shifted - origin)


@tool
@_clamps_dates("start", "end", pairs=(("start", "end"),))
def get_weekly_series(ctx: VaultContext, metric: str, start: str, end: str) -> dict:
    """Weekly means of a metric, each with its day count and its noise floor.

    Use this for any weekly figure. The reporting rules mandate weekly means —
    resting heart rate and VO2 max are never to be quoted as daily lows — and a
    weekly mean worked out by hand is exactly where a figure goes wrong: one
    that silently dropped its highest day became a published number that does
    not reproduce.

    `get_weekly_series` publishes each row's inclusive Monday-Sunday `period`
    as `YYYY-MM-DD:YYYY-MM-DD`; copy that exact string into a claim and never
    invent a period from `week_start`.

    Each row carries:
      period    the inclusive Monday-Sunday range, ``YYYY-MM-DD:YYYY-MM-DD``;
                copy it verbatim into a claim
      mean      the week's mean
      agg       the metric's own reducer: "sum", "last" or "mean"
      total     (agg "sum") the week's total — quote this, not the mean, for
                "how many steps that week"
      latest    (agg "last") the week's final reading
                ``total``/``latest`` are the figures get_daily_series reports
                for the same week when it downsamples to weeks.
      n_days    how many days it rests on. A mean of two days and a mean of
                seven are not the same claim. Say which you have.
      verification_status
                ``verified`` or ``unverified_legacy``; this travels with each
                week's figure and must be quoted with it.
      mdc95     the smallest week-to-week change that is NOT noise, given this
                metric's own day-to-day variability and autocorrelation.

    **Do not report a change smaller than mdc95 as a change.** The per-vault
    weekly resting-HR MDC is compared with the expected 0–3 bpm training effect
    reported by Reimers, Knapp & Reimers (2018, J Clin Med, DOI
    10.3390/jcm7120503). At weekly cadence that metric can miss a small effect,
    so the honest answer is "no change is measurable at this cadence", not a
    number. The returned `expected_training_effect_bpm` record carries this
    citation beside the literature figure.

    The response-level ``status`` is ``verified``, ``unverified_legacy``, or
    ``partially_unverified``. A NULL formula stamp is served as legacy data,
    never silently dropped, and is always marked in the week carrying it.

    mdc95 is null when there is too little history to estimate a floor. A null
    floor means you cannot say whether a delta is real, not that it is.

    Metric ownership is per field: inherit a row's `metric` only for its own
    series-value leaves (`mean`, `median`, `min`, `max`, `std`, `latest`,
    `sum`, `recent_avg`, `baseline_avg`, `delta_pct`, `slope_per_week`) or a
    leaf whose field is exactly that metric; never inherit it for context
    fields such as `n_days`, `rho`, `sd_day`, `mdc95`, `unit`, dates, day
    counts, or other siblings.
    """
    if err := _bad_dates(start=start, end=end):
        return {"error": err}
    unit_system = ctx.settings()["unit_system"]
    conn = ctx.read_only()
    try:
        if not A.mx.metric_exists(conn, metric):
            return {"error": f"no data for metric {metric!r}"}
        weeks = A.weekly_series(conn, metric, start, end)
        floor = A.metric_noise_floor(conn, metric, end)
    finally:
        conn.close()
    # The same presentation boundary get_daily_series applies: storage stays in
    # canonical units, a vault that declared the metric system is shown the
    # metric twin, and the presentation leaf below renders the converted value.
    # The noise floor is a spread in the metric's own unit, so it travels with
    # the mean it is compared against.
    if weeks:
        stored_unit = weeks[0]["unit"]
        for row in weeks:
            row["mean"] = _r(V.convert_for_unit_system(
                row["mean"], stored_unit, unit_system)[0])
            for level in ("total", "latest"):
                if level in row:
                    row[level] = _r(V.convert_for_unit_system(
                        row[level], stored_unit, unit_system)[0])
            for spread in ("sd_day", "mdc95"):
                row[spread] = _convert_spread(
                    row[spread], stored_unit, unit_system)
            row["unit"] = V.convert_for_unit_system(
                None, stored_unit, unit_system)[1]
        floor = {**floor, "sd_day": _convert_spread(
            floor.get("sd_day"), stored_unit, unit_system)}
    statuses = {row["verification_status"] for row in weeks}
    if not statuses or statuses == {A.mx.VERIFIED_STATUS}:
        status = A.mx.VERIFIED_STATUS
    elif statuses == {A.mx.UNVERIFIED_LEGACY_STATUS}:
        status = A.mx.UNVERIFIED_LEGACY_STATUS
    else:
        status = "partially_unverified"
    for row in weeks:
        _add_presentation(row, metric, row.get("period"), row.get("mean"),
                          field="mean")
    result = {"metric": metric, "start": start, "end": end,
            "weeks": weeks, "count": len(weeks), "noise_floor": floor,
            "status": status,
            "expected_training_effect_bpm": _literature_figure(
                "expected_training_effect_bpm")}
    _add_caveat(result, metric)
    if A.mx.agg(metric) == "sum" or metric in {"jog_minutes", "longest_block_min"}:
        result["total"] = A.mx.r(sum(row["total"] for row in weeks), 1)
        # The sum over every returned week. It is published as a declared
        # fact named by the weeks' own span, never as a metric fact for the
        # requested range: a summarize_metric total of that range at another
        # rounding would collide with it and withhold both (downstream issue
        # #578).
        first, last = weeks[0].get("period"), weeks[-1].get("period")
        if isinstance(first, str) and isinstance(last, str):
            span_start, span_end = first.split(":")[0], last.split(":")[-1]
            fact = _metric_figure_fact(
                f"weekly/{metric}/{span_start}:{span_end}/total", metric,
                result["total"], weeks[0].get("unit"), "$.result.total",
                f"Total {_metric_words(metric)} summed over the {len(weeks)} "
                f"weeks from {_range_text(span_start, span_end)}"
                + (" (the last week is partial)" if weeks[-1].get("partial")
                   else ""),
                field="total")
            if fact is not None:
                result[_PUBLISHABLE_FACTS_KEY] = [fact]
    return result


def _block_diff_facts(result: dict) -> list[dict]:
    """The recent-minus-previous block ``diff`` as a declared fact, named by
    both blocks (downstream issue #578), ONLY when it exceeds mdc95. The
    tool's own rule is that a change under the noise floor is not to be
    reported as a change, so a slot for it would invite exactly that."""
    if result.get("exceeds_mdc95") is not True:
        return []
    blocks = result.get("blocks") or {}
    recent = (blocks.get("recent") or {}).get("period")
    previous = (blocks.get("previous") or {}).get("period")
    metric = result.get("metric")
    if not (isinstance(recent, str) and isinstance(previous, str)
            and isinstance(metric, str)):
        return []
    p0, p1 = previous.split(":")
    r0, r1 = recent.split(":")
    fact = _metric_figure_fact(
        f"blocks/{metric}/{previous}/vs/{recent}/diff", metric,
        result.get("diff"), None, "$.result.diff",
        f"Change in average daily {_metric_words(metric)} from "
        f"{_range_text(p0, p1)} to {_range_text(r0, r1)} (recent block minus "
        f"previous block; larger than the minimum detectable change)",
        field="mean_delta")
    return [fact] if fact is not None else []


@tool
@_clamps_dates("as_of")
def get_block_comparison(ctx: VaultContext, metric: str, block_weeks: int,
                         as_of: str) -> dict:
    """Compare the last two fixed-length blocks of a metric, gated by MDC95.

    Each block's inclusive `period` is `YYYY-MM-DD:YYYY-MM-DD`; copy that exact
    string into a claim. The result includes each block's `mean`, `n`, and
    sample `sd`, the recent-minus-previous `diff`, and `mdc95`.

    **Do not report a change smaller than mdc95 as a change.** When the noise
    floor cannot be estimated, `mdc95` and `exceeds_mdc95` are null, so the
    result cannot support a real-change claim. A block below the 75% coverage
    floor returns `status: "insufficient_coverage"` and no mean.

    Metric ownership is per field: a fact-template may attribute `mean`, `sd`,
    and `diff` to the queried metric; it must not inherit that metric for
    context fields such as `period`, `n`, `mdc95`, `exceeds_mdc95`, dates, or
    refusal status. Python owns every returned number and verdict.
    """
    if err := _bad_dates(as_of=as_of):
        return {"error": err}
    if (isinstance(block_weeks, bool) or not isinstance(block_weeks, int)
            or block_weeks <= 0):
        return {"error": "block_weeks must be a positive integer"}
    conn = ctx.read_only()
    try:
        if not _metric_exists(conn, metric):
            return {"error": f"no data for metric {metric!r}"}
        result = A.block_comparison(conn, metric, block_weeks, as_of)
        _add_caveat(result, metric)
        facts = _block_diff_facts(result)
        if facts:
            result[_PUBLISHABLE_FACTS_KEY] = facts
        return result
    finally:
        conn.close()


NOT_SYNCED_NOTE = ("this session's minute-by-minute distance and step samples "
                   "are not in the vault yet, so its blocks cannot be measured")
NOT_RECORDED_NOTE = ("an indoor or treadmill session records no per-sample "
                     "distance, so its blocks cannot be measured")
NOT_SYNCED_HR_NOTE = ("The heart rate for this session has not synced yet, so "
                      "its blocks cannot be graded.")


BLOCK_LINE_INVALID_NOTE = (
    "blocks cannot be graded: the vault's stored block-line history is invalid "
    "and must be corrected; no block is judged against any other line")
#: The ``block_line`` value a session and the day carry when the stored
#: history is invalid: block lengths are measured, the mean-HR verdict is not.
BLOCK_LINE_INVALID = "invalid"


@tool
@_clamps_dates("day")
def get_block_structure(ctx: VaultContext, day: str) -> dict:
    """How long the user ran CONTINUOUSLY, and whether it was easy enough to count.

    This is the dial the impact ramp progresses on: the longest continuous jog
    block at or below the block-mean heart-rate ceiling in force that day.
    Weekly jog minutes is a consequence of session
    shape, not a target — six two-minute reps and one twelve-minute rep are the
    same number of minutes and are not the same training.

    Returns per running session and for the day:
      longest_block_min      longest continuous block, bridge rule applied
      qualified_block_min    the longest block whose own mean HR is at or below
                             the configured ceiling; it can be a different, shorter block
                             than longest_block_min — check qualified_is_longest.
                             Null means "nothing ran easy enough to count
                             toward the ramp" ONLY when the session has no "hr"
                             and no "block_line" key — it does NOT mean they did not run. With
                             "hr": "not_synced" the heart rate has not arrived
                             yet, and with "block_line": "invalid" the stored line
                             cannot be read: null there says nothing about effort.
      qualified_is_longest   true when the qualifying block IS the longest block
                             (same start and end); false when it is a shorter
                             block; null when qualified_block_min is null. On the
                             day it is true only when the qualified and longest
                             figures are equal and the session that carries the
                             qualified figure has this flag true.
      unbridged_min          the block without the bridge rule, for comparison
      avg_hr_longest_block   mean HR over the longest block. This is one of
                             THREE different "average heart rates" and they run
                             up to 20 bpm apart: this one, avg_hr_all_jog (mean
                             over every jog bucket) and avg_hr_session (the
                             whole session including prescribed walk breaks).
                             Always say which you are quoting.
      reps                   every block in the session, longest first
      hr                     "not_synced" when the session has buckets but none
                             carries a heart rate yet; absent otherwise.
      block_line             "invalid" (on each session and the day) when the
                             vault's stored block-line history is invalid: the
                             lengths, reps and heart rates are still measured,
                             no qualified figure and no ceiling is given, and
                             the note says the blocks cannot be graded.

    The bridge rule: up to two consecutive 16-18 min/mi buckets may join two jog
    segments when heart rate confirms the user was still running (>= 130 bpm)
    and no recording time is missing. Without it, one GPS wobble splits a run in
    two — a 9.3-minute continuous jog gets reported as 4.0.

    A treadmill or other indoor session has no buckets either: GymKit records no
    per-sample distance, so its block figures are null with samples
    "not_recorded", never zero.

    A running session whose distance, step and heart-rate samples have not synced
    yet has no buckets at all. It is NOT a zero: its block figures are null, it
    carries samples "not_synced" and a note, and the day's longest block is taken
    over the measured sessions only (null when none is measured).
    """
    if err := _bad_dates(day=day):
        return {"error": err}
    conn = ctx.read_only()
    try:
        active = db.workout_mark_condition(conn, "w")
        marked = db.workout_mark_condition(conn, "w", marked=True)
        rows = conn.execute(
            "SELECT w.id, w.workout_type, w.start_utc, w.end_utc, w.duration_min, "
            "w.avg_heart_rate, w.is_indoor, w.fitness_machine FROM workouts AS w "
            "WHERE w.local_date = ? "
            "AND w.workout_type IN ('running', 'walking', 'hiking') "
            f"AND {active} ORDER BY w.start_utc", (day,)).fetchall()
        excluded = conn.execute(
            f"SELECT COUNT(*) FROM workouts AS w WHERE w.local_date = ? "
            f"AND w.workout_type IN ('running', 'walking', 'hiking') AND {marked}",
            (day,)).fetchone()[0]
        sessions = []
        # Walks dropped below. A walk with no buckets is unmeasured (unsynced or
        # indoor), not a measured "no run": tracked so a walk-only day can say so.
        skipped_walks_unmeasured = []
        skipped_walks_measured = 0
        for w in rows:
            block = A.longest_block(conn, w["start_utc"], w["end_utc"], on=day)
            if not block["reps"] and w["workout_type"] != "running":
                if A.mx.session_hr_figures(conn, w["start_utc"], w["end_utc"],
                                           w["avg_heart_rate"])["n_buckets"] == 0:
                    skipped_walks_unmeasured.append(w)
                else:
                    skipped_walks_measured += 1
                continue          # a walk with no jog block is not a session here
            hr = A.mx.session_hr_figures(conn, w["start_utc"], w["end_utc"],
                                         w["avg_heart_rate"])
            entry = {
                "workout_type": w["workout_type"],
                "duration_min": A.mx.r(w["duration_min"], 1),
                "longest_block_min": block["bridged_min"],
                "qualified_block_min": block["qualified_min"],
                "qualified_is_longest": block["qualified_is_longest"],
                "unbridged_min": block["unbridged_min"],
                "avg_hr_longest_block": block["avg_hr_longest_block"],
                "avg_hr_all_jog": hr["avg_hr_all_jog"],
                "avg_hr_session": hr["avg_hr_session"],
                "reps": block["reps"],
            }
            if hr["n_buckets"] == 0:
                # Zero buckets is unmeasured, not "ran zero minutes". Indoor and
                # machine sessions never record distance; the rest may sync.
                indoor = A.recorded_indoors(w)
                entry.update(longest_block_min=None, qualified_block_min=None,
                             qualified_is_longest=None,
                             unbridged_min=None, avg_hr_longest_block=None,
                             reps=[], samples="not_recorded" if indoor
                             else "not_synced",
                             note=NOT_RECORDED_NOTE if indoor
                             else NOT_SYNCED_NOTE)
            elif "hr" in block:
                # Distance and steps synced but no heart rate: qualified_block_min
                # is null for a reason the model must not read as "too hard".
                entry.update(hr=block["hr"], note=NOT_SYNCED_HR_NOTE)
            elif block.get("line") == A.LINE_INVALID:
                # Downstream #683: the stored history is invalid. The structure
                # is measured; the mean-HR verdict is withheld, never judged at
                # another line, and the null must not read as "too hard".
                entry.update(block_line=BLOCK_LINE_INVALID,
                             note=BLOCK_LINE_INVALID_NOTE)
            sessions.append(entry)
        # Downstream #683: the line in force on this day, the one its
        # sessions were just graded by; none at all when it is invalid.
        try:
            hr_ceiling = A.mx.block_qualify_hr_max(conn, on=day)
        except A.V.BlockLineHistoryInvalid:
            hr_ceiling = None
    finally:
        conn.close()
    if not sessions and rows and skipped_walks_measured == 0:
        # Every workout on the day is a walk with zero buckets: nothing was
        # measured, so the day is unmeasured, not a measured 0.0.
        indoor = all(A.recorded_indoors(w) for w in skipped_walks_unmeasured)
        return {"day": day, "sessions": [], "excluded_count": excluded,
                "longest_block_min": None, "qualified_block_min": None,
                "qualified_is_longest": None,
                "samples": "not_recorded" if indoor else "not_synced",
                "note": NOT_RECORDED_NOTE if indoor else NOT_SYNCED_NOTE}
    if not sessions:
        return {"day": day, "sessions": [], "longest_block_min": 0.0,
                "excluded_count": excluded,
                "qualified_block_min": None,
                "qualified_is_longest": None,
                "note": "no session with measurable block structure on this day"}
    measured = [s for s in sessions if s["longest_block_min"] is not None]
    if not measured:
        # Any unsynced session makes the day "not_synced": it may still measure.
        unsynced = any(s["samples"] == "not_synced" for s in sessions)
        return {"day": day, "sessions": sessions, "excluded_count": excluded,
                "longest_block_min": None, "qualified_block_min": None,
                "qualified_is_longest": None,
                "samples": "not_synced" if unsynced else "not_recorded",
                "note": NOT_SYNCED_NOTE if unsynced else NOT_RECORDED_NOTE,
                **({"hr_ceiling_for_qualifying": hr_ceiling}
                   if hr_ceiling is not None
                   else {"block_line": BLOCK_LINE_INVALID})}
    best = max(measured, key=lambda s: s["longest_block_min"])
    if hr_ceiling is None:
        # Downstream #683: no line, so no qualified figure for the day either;
        # the lengths above stand and the day says why it is not graded.
        return {
            "day": day, "sessions": sessions, "excluded_count": excluded,
            "longest_block_min": best["longest_block_min"],
            "qualified_block_min": None, "qualified_is_longest": None,
            "block_line": BLOCK_LINE_INVALID, "note": BLOCK_LINE_INVALID_NOTE,
        }
    qualified = [s["qualified_block_min"] for s in measured
                 if s["qualified_block_min"] is not None]
    day_qualified = max(qualified) if qualified else None
    # The day's qualifying figure comes from the session(s) carrying it. The
    # flag is true only if that figure equals the day's longest AND such a
    # session's own identity check says its qualifying block is its longest.
    day_is_longest = None
    if day_qualified is not None:
        carriers = [s for s in measured
                    if s["qualified_block_min"] == day_qualified]
        day_is_longest = (day_qualified == best["longest_block_min"]
                          and any(s["qualified_is_longest"] is True
                                  for s in carriers))
    return {
        "day": day, "sessions": sessions, "excluded_count": excluded,
        # Across a multi-session day the dial is the LONGEST block, not the sum:
        # the question it answers is "how long can they run continuously".
        "longest_block_min": best["longest_block_min"],
        "qualified_block_min": day_qualified,
        "qualified_is_longest": day_is_longest,
        "hr_ceiling_for_qualifying": hr_ceiling,
    }


@tool
def get_weekly_readiness(ctx: VaultContext, as_of: str = "") -> dict:
    """Readiness as a WEEK, plus continuity — the two numbers that survived review.

    The daily 0-100 composite was retired. Over 53 scored days it
    produced 40 steady, 13 strong and recover NEVER; recover would have needed a 3-day
    mean resting HR of 77 against a 60 baseline, and both reachable bands
    licensed the same session. A number that cannot reach a third of its range,
    whose two attainable values imply the same action, was not informing a
    decision — so it is read weekly now, where seven days of averaging make it
    mean something.

    Returns:
      score          mean composite over the 7 days ending at `as_of`, or null
      n_days         how many of those days were scoreable — read this first
      components     each component's weekly mean subscore
      trend          week-over-week sentence, or null. REFUSES to compare across
                     2026-07-31, when SUBSCORE_K was halved:
                     the two sides are different instruments, and all four
                     mornings the brief said "recover" recompute as steady.
      alert          the one thing worth interrupting a day for, or null. Fires
                     only when a component has been across its threshold on TWO
                     CONSECUTIVE days. Null is the expected answer.
      continuity     days with measurable movement, week to date. The
                     floor is an ACTION now — "a 15-minute walk, or 15 minutes
                     of deliberate movement at home" — and only the walk half
                     leaves a trace, so `unmeasured` days are days the watch
                     could not see, NOT missed days. Never report one as a miss.

    There is no band and no cue on purpose. Re-attaching a label to the weekly
    mean would put back the thing that was removed.
    """
    if as_of and (err := _bad_dates(as_of=as_of)) and _session_as_of(ctx):
        return {"error": err}
    dates_in, clamped = _clamp_to_as_of(ctx, as_of=as_of or None)
    as_of = dates_in["as_of"] or as_of
    conn = ctx.read_only()
    try:
        as_of = as_of or A.request_as_of(conn, ctx)
        out = A.weekly_readiness(conn, as_of)
        out["trend"] = A.weekly_readiness_trend(conn, as_of)
        out["alert"] = A.readiness_alert(conn, as_of)
        days = A.movement_floor_days(conn, out["week_start"], out["week_end"])
        out["continuity"] = {
            "active_days": sum(1 for d in days if d["active"]),
            "days": len(days),
            "unmeasured": [d["date"] for d in days if not d["active"]],
            "walk_minutes_floor": A.FLOOR_WALK_MINUTES,
        }
    finally:
        conn.close()
    return _mark_clamped(out, clamped)


@tool
def record_benchmark(ctx: VaultContext, date: str, stage: int, pace: str,
                     median_hr_last_two_min: float | None = None,
                     talk_test: str = "", temp_c: float | None = None,
                     dew_point_c: float | None = None, notes: str = "",
                     stage_start_utc: str = "", stage_end_utc: str = "") -> dict:
    """Store one stage of the monthly treadmill benchmark.

    Protocol: 4 x 4 min at 15:00 / 14:00 / 13:00 / 12:00 min/mi, the median HR
    of each stage's LAST TWO MINUTES, a spoken sentence per stage, stop at HR
    170 or loss of speech. A protocol may extend this with further optional
    stages; any stage from 1 to 8 is accepted.
    Call once per completed stage. A run stopped early stores the stages that
    were completed and nothing for the rest — never a zero.

    `median_hr_last_two_min` is a FALLBACK only. Whenever heart-rate records
    cover the stage, Python recomputes the median and ignores what you pass,
    because a typed number and a measured one are not the same evidence. The
    stored `median_source` says which happened:
      records:explicit  you gave stage_start_utc, so the window is measured
      records:protocol  the window was INFERRED from the published stage
                        structure (8 min warmup, then 4-on/2-off). A session
                        that ran to a different shape yields a plausible wrong
                        median — pass stage_start_utc when you know it.
      typed             no records covered the stage; the number is yours.
    """
    if err := _bad_dates(date=date):
        return {"ok": False, "error": err}
    metric_units = _unit_system(ctx.settings()) == "metric"
    conn = ctx.connect()
    try:
        db.init_db(conn)
        benchmark.record(conn, date=date, stage=stage, pace=pace,
                         median_hr_last_two_min=median_hr_last_two_min,
                         talk_test=talk_test or None, temp_c=temp_c,
                         dew_point_c=dew_point_c, notes=notes or None,
                         stage_start_utc=stage_start_utc or None,
                         stage_end_utc=stage_end_utc or None)
        rows = [r for r in benchmark.series(conn, metric_units=metric_units)
                if r["date"] == date]
    finally:
        conn.close()
    return {"ok": True, "date": date, "stages": rows}


@tool
def get_benchmark_series(ctx: VaultContext, *, runs_recorded: int | None = None) -> dict:
    """Every benchmark stage ever recorded, in date/stage order.

    This is the instrument to reach for because uncontrolled weekly wearable
    data cannot resolve training adaptation at this horizon: on measurement, 5
    of 7 tracked metrics could not detect change, and heat alone (~1 bpm/°C) is
    larger than the training signal (Pandolf KB, Cafarelli E, Noble BJ & Metz
    KF, 1975, Arch Phys Med Rehabil, PMID 1200826). A treadmill holds pace and
    grade fixed, so HR at a fixed pace is finally comparable month to month.

    The returned `heat_effect_bpm_per_c` record carries that citation beside
    the literature figure.

    Compare stages ACROSS dates, never stages within one date — each stage's
    pace is a different effort. Read `median_source` before comparing: a
    "records:protocol" median came from an inferred window.

    The engine keeps no register of benchmark runs — only this vault's stage
    rows. So an empty `stages` list here says only "no completed stage rows",
    never "no run ever happened": a run can be underway, or recorded elsewhere
    and not yet re-imported. `status` states the row count in words and, when
    a deployment passes `runs_recorded` (its own register's count — this tool
    never computes one), states that count beside it. With no `runs_recorded`
    supplied, `status` says the run count is UNKNOWN rather than implying
    zero: silence about the register is not evidence the register is empty.
    """
    metric_units = _unit_system(ctx.settings()) == "metric"
    conn = ctx.read_only()
    try:
        rows = benchmark.series(conn, metric_units=metric_units)
    finally:
        conn.close()
    count = len(rows)
    if runs_recorded is None:
        status = (f"`benchmark` holds {count} row(s); how many runs have "
                  "been recorded is UNKNOWN (no external count was supplied "
                  "-- this is not evidence of zero runs).")
    else:
        status = f"`benchmark` holds {count} row(s); {runs_recorded} run(s) recorded."
    return {"stages": rows, "count": count, "status": status,
            "dates": sorted({r["date"] for r in rows}),
            "heat_effect_bpm_per_c": _literature_figure(
                "heat_effect_bpm_per_c")}


@tool
def get_monthly_running_power(ctx: VaultContext, month: str) -> dict:
    """Mean running power at matched pace for a month, or null.

    `month` is "YYYY-MM". Watts are the one instrument here that can say
    whether easy running is getting CHEAPER independent of HR lag, heat and
    drift — the three confounders that make speed-at-HR unusable over this
    dataset. Read it monthly, beside the benchmark, and nowhere else.

    Restricted to buckets at least 3 minutes into a continuous block, because
    any speed-at-HR comparison over this dataset is confounded by HR lag
    otherwise, and to outdoor route-backed runs, because Apple
    Watch reports running power OUTDOORS ONLY — it cannot come from the
    treadmill benchmark itself.

    Returns null when the month holds fewer than two qualifying outdoor runs.
    That is a refusal, not a gap: one run is a session, not a month.
    """
    # Downstream #596: a month after the session's as-of is clamped to the
    # as-of's month, and the as-of's own month is read only through the as-of
    # (unflagged, like every default window the as-of bounds, so an as-of on
    # the last data day answers byte for byte as no as-of does). Without an
    # as-of the month is read whole, exactly as before.
    as_of, requested, through = _session_as_of(ctx), {}, None
    if as_of is not None and isinstance(month, str):
        try:
            date.fromisoformat(f"{month}-01")
        except ValueError:
            pass                    # the tool's own read reports it
        else:
            if month > as_of[:7]:
                requested = {"month": month}
                month = as_of[:7]
            if month == as_of[:7]:
                through = as_of
    conn = ctx.read_only()
    try:
        watts = RF.monthly_running_power(conn, month, through=through)
    finally:
        conn.close()
    out = {"month": month, "mean_power_w": watts,
           "pace_band_min_per_mi": list(RF.REFERENCE_PACE_BAND),
           "note": (None if watts is not None else
                    "fewer than two qualifying outdoor runs this month")}
    return _mark_clamped(out, requested)


@tool
def log_manual_jog_minutes(ctx: VaultContext, day: str, jog_minutes: float, source_note: str,
                           why: str) -> dict:
    """Record jog minutes for a session the watch could not measure.

    Use this ONLY when the minutes genuinely happened and the data cannot show
    them. The standard case is a treadmill session, where GymKit produces no
    per-sample distance so `impact_volume` scores 0.0 for a run that really
    happened. Any indoor or unmeasured session has the same problem.

    This is the only tool here that can manufacture training volume. Three
    guards, all enforced:
      - A manual value NEVER overwrites a measured one. If the day already has
        real distance samples, this entry is stored and ignored.
      - Every consumer that uses a manual value says so: impact_volume returns
        `jog_minutes_source` = manual / partly_manual / measured.
      - Every entry is stored in its own table and stays listable, so a wrong
        one is findable rather than permanent.

    `why` is REQUIRED and stored. Do not invent minutes to fill a gap, and do
    not estimate from a prescription — if what they actually did is not recorded
    somewhere, say so and ask them rather than entering a number.

    Upserts on (day, source_note): a correction replaces, never accumulates.
    """
    if err := _bad_dates(day=day):
        return {"ok": False, "error": err}
    settings = ctx.settings()
    local_timezone = _as_timezone(settings["local_timezone"])
    declared_unit_system = _unit_system(settings)
    metric_units = declared_unit_system == "metric"
    if day > _today(local_timezone).isoformat():
        return {"ok": False, "error": f"day={day!r} is in the future"}
    conn = ctx.connect()
    try:
        db.init_db(conn)
        db.log_manual_jog(conn, day, jog_minutes=jog_minutes,
                          source_note=source_note, why=why)
        rows = A.impact_volume(conn, day, day, by="day",
                               metric_units=metric_units)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    finally:
        conn.close()
    return {"ok": True, "day": day, "day_totals": rows}


def main(argv: "list[str] | None" = None, *, prog: "str | None" = None,
         tools: "dict | None" = None,
         make_tools: Callable[[VaultContext], dict] | None = None) -> int:
    """Serve one session over stdio. The vault arrives on argv, not from the
    environment: an env var is ambient, and ambient is how a worker ends up
    serving the vault it happened to inherit.

    `prog` names the program in usage text and `tools` is passed through to
    `build_server`; both default to the engine's own values. `make_tools`, when
    given, is called with the context built from argv and its result is the
    tool mapping served, so a caller can compose tools bound to that vault
    without parsing argv itself. Passing both `tools` and `make_tools` is a
    TypeError."""
    import argparse

    if tools is not None and make_tools is not None:
        raise TypeError("main() takes tools= or make_tools=, not both")
    ap = argparse.ArgumentParser(prog=prog or "python -m health_advisor.mcp_server")
    ap.add_argument("--vault", "--db", dest="vault", required=True,
                    help="path to the vault this session serves")
    ap.add_argument("--user", default="local", help="user id this vault belongs to")
    args = ap.parse_args(argv)
    ctx = VaultContext.local(args.vault, user_id=args.user, writable=True)
    if make_tools is not None:
        tools = make_tools(ctx)
    build_server(ctx, tools=tools).run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
