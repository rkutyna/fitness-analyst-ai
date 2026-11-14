"""SQLite connection + idempotent helpers — the single source of truth.

Both ingestion paths (backfill.py, receiver.py) and the MCP server import from
here so there is exactly one place that knows the schema and the upsert rules.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import re
import sqlite3
import struct
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
# schema.sql ships INSIDE the package. It used to sit at the repository root,
# resolved via REPO_ROOT — which works from a checkout and breaks under a
# non-editable `pip install`, where there is no repository root and the file
# was not packaged at all. Keeping it beside the code makes the installed
# artifact self-contained; pyproject ships it as package data.
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

# The shape of a vault, stamped into `vault_meta` when one is created and
# advanced only after the migration sequence has completed. A migration across
# every user's vault has to know what shape each one is in, and a vault that
# never said cannot be asked: the answer would have to be inferred from its
# contents, per user, at the exact moment inference is least affordable. Three
# lines now against that, decided 2026-08-22 (#11).
#
# Bump when a change would make an older vault read wrongly rather than merely
# incompletely — a renamed column, a changed unit, a redefined key. Adding a
# table is not a bump; the code already tolerates absence.
VAULT_SCHEMA_VERSION = 2

# There is deliberately no default database path here. One process serves more
# than one user's vault, so a module-level default is how a session ends up
# reading the wrong one; every caller passes a path, and above this layer that
# path arrives inside a context.VaultContext. Entry points resolve it from argv.


# --------------------------------------------------------------------------- #
# Connection / init
# --------------------------------------------------------------------------- #
# How long a blocked connection waits for the lock before SQLITE_BUSY.
# DELETE journal mode means a writer holds EXCLUSIVE for its whole transaction
# and readers are locked out for the duration. At 5 s a reader that arrived
# during an ingest simply failed; the receiver's largest observed batch was
# 1,052,330 records. Writes are chunked now (see receiver.INGEST_CHUNK) so the
# lock is held in short bursts, and 30 s is far longer than any one burst —
# together they turn "reader errors out" into "reader waits a moment".
BUSY_TIMEOUT_MS = 30_000

# Page cache for the HealthKit ingest's main write transaction, in KiB
# (downstream #734). With the library default (a few MiB at most) a normal
# sync batch spills dirty pages mid-transaction, which escalates the writer to
# EXCLUSIVE, so every READER is refused until the commit, not only during it.
# Measured on an invented multi-million-row vault: a 2,000-record batch of new
# heart-rate rows (random UUIDs, the densest index churn of any sync batch)
# dirtied up to about 5,300 pages of 4 KiB; other metrics dirtied fewer. 32 MiB
# (8,192 pages) covers that with about 50% margin. Only clean pages are evicted
# to make room, so the dirty pages are what has to fit; a batch of twice that
# size (about 9,000 dirty pages) spills.
#
# Opt-in, per connection, through `use_ingest_cache`: every other connection,
# writable or not, keeps the library default, because a large cache is also
# filled by plain reads and a process with many connections open would hold
# one per connection. A batch that dirties more than this still spills, as
# every batch did before: correct, only readers wait longer.
INGEST_CACHE_KIB = 32_768

# Per-request lock-wait budget (downstream #734). A user-facing request makes
# several connections; each waits up to its busy timeout, so a request behind
# a long sync could wait 30 s several times over and outlive the phone's own
# timeout. A caller (the consumer, per request) may set a deadline with
# `busy_budget(ms)`; every `connect` in that context then waits at most the
# time left, never less than BUSY_BUDGET_FLOOR_MS. Unset, nothing changes.
# contextvars travel into asyncio.to_thread and Starlette's threadpool.
# Limitation: the budget is read when a connection OPENS; one connection's
# busy timeout applies to each of its statements, so a long-lived connection
# can still wait more than once.
BUSY_BUDGET_FLOOR_MS = 500
_busy_deadline: "contextvars.ContextVar[float | None]" = contextvars.ContextVar(
    "health_advisor_busy_deadline", default=None)


@contextlib.contextmanager
def busy_budget(ms: int):
    """Bound the lock waits of every connection opened inside this block."""
    token = _busy_deadline.set(time.monotonic() + ms / 1000)
    try:
        yield
    finally:
        _busy_deadline.reset(token)


def busy_timeout_ms() -> int:
    """The busy timeout a connection opened now gets."""
    deadline = _busy_deadline.get()
    if deadline is None:
        return BUSY_TIMEOUT_MS
    left = int((deadline - time.monotonic()) * 1000)
    return max(BUSY_BUDGET_FLOOR_MS, min(BUSY_TIMEOUT_MS, left))


def is_busy_error(exc: BaseException) -> bool:
    """Whether ``exc`` is SQLite refusing a lock (the SQLITE_BUSY family).

    True for a busy timeout ("database is locked"); False for every other
    OperationalError (no such table, disk I/O, ...), which is a real fault.
    """
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    name = getattr(exc, "sqlite_errorname", "") or ""
    return name.startswith("SQLITE_BUSY") or "database is locked" in str(exc)


def workout_source_arbitration_cutoff(conn: sqlite3.Connection) -> str:
    """Resolve the cutoff from vault metadata at the time of the query.

    An unset setting keeps the migration value so existing data is unchanged
    until its owner explicitly declares a setting. To arbitrate every date,
    callers can store ``date.min.isoformat()`` as the setting.
    """
    from . import vault

    configured = vault.workout_source_arbitration_from(conn)
    if configured is not None:
        return configured
    # Legacy migration value for databases created before this setting existed.
    return "2026-08-21"


class _VaultConnection(sqlite3.Connection):
    """Connection type used to retain the requested open mode locally."""


def connect(db_path: str | Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a connection with sane pragmas. read_only uses a URI immutable mode."""
    db_path = Path(db_path)
    # The busy timeout is set FIRST, and also as the driver's own timeout:
    # `PRAGMA journal_mode` below can wait for a lock, and before this it
    # waited Python's default 5 s rather than this timeout (downstream #734).
    timeout_ms = busy_timeout_ms()
    if read_only:
        conn = sqlite3.connect(
            f"file:{db_path}?mode=ro", uri=True, factory=_VaultConnection,
            timeout=timeout_ms / 1000,
        )
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, factory=_VaultConnection,
                               timeout=timeout_ms / 1000)
    conn.execute(f"PRAGMA busy_timeout = {timeout_ms}")
    conn._health_advisor_read_only = read_only
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if not read_only:
        # DELETE (rollback) journal — NOT WAL. In WAL mode even a SELECT writes
        # the -shm file, which fails when Grafana opens the DB from a read-only
        # mount ("attempt to write a readonly database"). DELETE-mode reads never
        # write, so the :ro mount works. Writes here are infrequent (daily).
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def use_ingest_cache(conn: sqlite3.Connection) -> None:
    """Give ``conn`` the ingest's page cache (see INGEST_CACHE_KIB).

    For the HealthKit ingest's main write transaction only. The cache is
    allocated as pages are touched and freed when ``conn`` closes; journal
    mode and synchronous are untouched.
    """
    conn.execute(f"PRAGMA cache_size = -{INGEST_CACHE_KIB}")
    # The spill threshold is a page count and its default varies by build;
    # pin it to the same budget so both the no-spill margin and the memory
    # bound are INGEST_CACHE_KIB.
    page_size = conn.execute("PRAGMA page_size").fetchone()[0] or 4096
    conn.execute(f"PRAGMA cache_spill = {ingest_spill_pages(page_size)}")


def ingest_spill_pages(page_size: int) -> int:
    """The spill threshold, in pages, that ``use_ingest_cache`` sets.

    INGEST_CACHE_KIB in pages, one page less when that count is a multiple of
    256. SQLite releases before 3.54 read ``PRAGMA cache_spill = N`` twice: as
    the threshold, and as an on/off switch truncated to its low byte, so any N
    that is a multiple of 256 (8,192 is one) sets the threshold AND turns
    spilling off altogether. With spilling off the cache has no bound inside a
    transaction. One page less keeps the switch on in every release and the
    threshold within the budget.
    """
    pages = max(1, INGEST_CACHE_KIB * 1024 // page_size)
    if pages % 256 == 0:
        pages -= 1
    return pages


# Columns added after the initial schema. `CREATE TABLE IF NOT EXISTS` won't add
# them to a pre-existing table, so apply them as idempotent ALTERs on every init.
_ADDED_COLUMNS = {
    "records": {
        "hk_uuid": "TEXT",
        "hk_type_identifier": "TEXT",
        "source_revision_json": "TEXT",
        "hk_device_id": "TEXT",
        # downstream issue #702: the interned revision, an id into
        # source_revisions (declared in schema.sql). Nullable and added with
        # no backfill: existing rows keep their JSON until an explicit
        # intern_source_revisions run, so init_db never rewrites records.
        "source_revision_id": "INTEGER",
    },
    "workouts": {
        "avg_heart_rate": "REAL",
        "max_heart_rate": "REAL",
        "hk_uuid": "TEXT",
        "elevation_ascended_m": "REAL",
        "elevation_descended_m": "REAL",
        "elevation_source": "TEXT",
        # consumer #590: NULL on every existing row, meaning "not stated".
        # Adding a nullable column is not a VAULT_SCHEMA_VERSION bump, the
        # same as the elevation columns above.
        "is_indoor": "INTEGER",
        "fitness_machine": "TEXT",
    },
    "workout_routes": {
        "workout_hk_uuid": "TEXT",
        "source_name": "TEXT",
    },
    # source_kind is the D19 discriminator: which provenance the row's `sum`
    # currently carries. A constant DEFAULT is legal in SQLite's ALTER TABLE ADD
    # COLUMN, so every existing vault gains it — labelled 'records', which is
    # what every pre-D19 row actually is — on its next init_db.
    "daily_metrics": {"last": "REAL",
                      "source_kind": "TEXT NOT NULL DEFAULT 'records'",
                      "derived_version": "INTEGER"},
    # Deletion lag is measurable only if the sample's date is captured at the
    # moment its row is deleted; every vault ingesting before this existed has
    # tombstones that cannot be back-filled. Additive so the live vault gains
    # them on its next ingest rather than needing a rebuild.
    "hk_deletions": {
        "sample_local_date": "TEXT",
        "sample_metric": "TEXT",
    },
    # These are additive because subjective rows are hand-entered and cannot
    # be regenerated (P1-3, W7-3). The nightly food line is convenience data
    # (P5-4); the running-only fields are deliberately separate from the
    # long-standing 1-5 soreness series (P8-3, P4-5).
    "subjective": {
        "food_note": "TEXT",
        "jog_niggle": "TEXT",
        "jog_niggle_detail": "TEXT",
        "talk_test": "TEXT",
        "waist_circumference": "REAL",
    },
    "conversation_turns": {
        "answers_turn_id": "TEXT",
        "client_disconnected_at": "TEXT",
        "delivered_at": "TEXT",
        "progress_id": "TEXT",
        "mode": "TEXT",
        "attachments_json": "TEXT",
    },
    # A plan week's explicit last day (inclusive). NULL on every row written
    # before it existed, and NULL still means the seven days from week_start,
    # so an existing vault's weeks read exactly as they did.
    "plan_week_log": {
        "week_end": "TEXT",
    },
    # A claim's authored scope lines, as a JSON array in authored order. No
    # default: rows imported before the column existed read NULL (scope
    # unknown) until the next import, rather than '[]' (states no scope).
    # section/row_id (consumer #502): which of the three split-register
    # tables the row belongs to ("rules"/"facts"/"archive"), and its
    # permanent R<n> identity. No default: pre-existing rows read NULL
    # (unknown) until the next import, not a guessed section or id.
    "claims_register": {
        "does_not_license": "TEXT",
        "section": "TEXT",
        "row_id": "TEXT",
    },
    # M6 historical migration (consumer #430, D7/D19 decision brief 20260925
    # item 2). NULL on every column here for an existing vault's rows: they are
    # all ordinary D19 live pulls, and the settled-immutability triggers below
    # (init_db's DROP TRIGGER pair) must keep refusing them exactly as before.
    "hk_daily_totals": {"migration_id": "TEXT"},
    "hk_daily_total_revisions": {
        "migration_id": "TEXT",
        "prior_sum": "REAL",
        "prior_source_kind": "TEXT",
    },
}

# Tables which were not present in older vaults.
#
# READ THIS BEFORE ADDING A KEY (corrected 2026-08-26, #124). The comment that
# used to sit here said schema.sql "carries the canonical fresh-database
# declaration", which reads as though it does not reach existing vaults. It
# does: init_db below runs `executescript(schema.sql)` unconditionally on every
# call, and every table there is CREATE TABLE IF NOT EXISTS. Measured on a vault
# built from the snapshot's real 11 tables: init_db takes it to 20, and emptying
# this dict entirely changes nothing.
#
# Two sessions reasoned from the old wording and both concluded a table declared
# only in schema.sql would be silently absent from existing vaults. It would not.
#
# Worse, the duplication runs the wrong way: _apply_table_migrations executes at
# the TOP of init_db, before the executescript, so for any table named here THIS
# copy wins and schema.sql's is a dead no-op -- on fresh vaults too. Editing the
# schema.sql declaration of a table listed here has no effect on any vault, with
# a green suite. tests/test_schema_declarations.py is what makes that fail loudly.
#
# So: a new table needs schema.sql only. This dict is now EMPTY, and #124's last
# open box -- "a table is declared in exactly one place" -- is what emptied it.
# plan_projections lived here and in schema.sql; the schema.sql copy was the dead
# one. Removing this copy leaves schema.sql as the single declaration, which is
# the file a reader goes to. Measured before removing: no entry in _ADDED_COLUMNS
# targets plan_projections, so the "must exist before the column migrations run"
# justification did not apply to it.
#
# Add a key here ONLY for a table that must exist before _apply_column_migrations
# runs -- and then it must NOT also be in schema.sql, or this copy silently wins
# again. tests/test_schema_declarations.py enforces that disjointness.
_ADDED_TABLES: dict[str, str] = {}


def _apply_column_migrations(conn: sqlite3.Connection) -> None:
    """Add columns that must exist before schema indexes are created."""
    tables = {
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    for table, cols in _ADDED_COLUMNS.items():
        if table not in tables:
            continue
        # ``init_db`` is also a public seam for callers holding a plain
        # sqlite3.Connection (without sqlite3.Row), including old vault
        # upgrade tooling. PRAGMA rows are tuples in that case.
        have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in cols.items():
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


def _conversation_turns_need_migration(conn: sqlite3.Connection) -> bool:
    """Return whether the old assistant-only answer constraint is present.

    SQLite has no ALTER CHECK. The decision queue needs both legal edges:
    assistant -> user for ordinary follow-ups and user -> assistant for a
    decision answering a proposal. A pre-existing vault therefore needs a
    table rebuild, while a fresh vault gets the declaration from schema.sql.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' "
        "AND name = 'conversation_turns'"
    ).fetchone()
    if row is None:
        return False
    sql = row[0] or ""
    # A legacy table with no answer CHECK is already compatible with the new
    # trigger and must not be rebuilt merely to normalize its DDL. Only the
    # explicit assistant-only CHECK requires a table migration.
    return re.search(
        r"answers_turn_id\s+IS\s+NULL\s+OR\s+role\s*=\s*'assistant'",
        sql, re.I,
    ) is not None


def _migrate_conversation_turns_answers_constraint(conn: sqlite3.Connection) -> None:
    """Rebuild old conversation_turns without losing its append-only log.

    This is deliberately separate from additive column migrations: changing a
    CHECK constraint is a table migration. The replacement keeps all known
    columns and existing values, then the canonical schema recreates the
    triggers with the new opposite-role rule.
    """
    if not _conversation_turns_need_migration(conn):
        return

    columns = {row[1] for row in conn.execute("PRAGMA table_info(conversation_turns)")}
    copied = (
        "id", "conversation_id", "sequence", "role", "content", "created_at",
        "supersedes_turn_id", "answers_turn_id", "client_disconnected_at",
        "delivered_at", "progress_id", "mode",
        "attachments_json",
    )
    expressions = [name if name in columns else "NULL" for name in copied]

    # Foreign-key enforcement cannot be toggled inside a transaction. init_db
    # owns the open operation, so make the rebuild atomic while temporarily
    # disabling checks; the copied rows are retained exactly and the pragma is
    # restored before returning.
    if conn.in_transaction:
        conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN")
        conn.execute("DROP TRIGGER IF EXISTS conversation_turns_no_update")
        conn.execute("DROP TRIGGER IF EXISTS conversation_turns_no_delete")
        conn.execute("DROP TRIGGER IF EXISTS conversation_turns_supersedes_same_conversation")
        conn.execute("DROP TRIGGER IF EXISTS conversation_turns_answers_same_conversation")
        conn.execute(
            """
            CREATE TABLE conversation_turns__new (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL
                    REFERENCES conversations(id) ON DELETE RESTRICT,
                sequence INTEGER NOT NULL CHECK (sequence > 0),
                role TEXT NOT NULL CHECK (length(trim(role)) > 0),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                supersedes_turn_id TEXT
                    REFERENCES conversation_turns(id) ON DELETE RESTRICT,
                answers_turn_id TEXT
                    REFERENCES conversation_turns(id) ON DELETE RESTRICT,
                client_disconnected_at TEXT,
                delivered_at TEXT,
                progress_id TEXT,
                mode TEXT CHECK (mode IS NULL OR mode IN ('narration', 'fallback', 'status')),
                attachments_json TEXT,
                UNIQUE (conversation_id, sequence),
                CHECK (supersedes_turn_id IS NULL OR supersedes_turn_id <> id),
                CHECK (answers_turn_id IS NULL OR role IN ('assistant', 'user')),
                CHECK (client_disconnected_at IS NULL OR role = 'assistant'),
                CHECK (delivered_at IS NULL OR role = 'assistant')
            )
            """
        )
        names = ", ".join(copied)
        conn.execute(
            f"INSERT INTO conversation_turns__new ({names}) "
            f"SELECT {', '.join(expressions)} FROM conversation_turns"
        )
        conn.execute("DROP TABLE conversation_turns")
        conn.execute("ALTER TABLE conversation_turns__new RENAME TO conversation_turns")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


def _review_questions_need_migration(conn: sqlite3.Connection) -> bool:
    """Return whether an older vault rejects the session confirmation kind."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' "
        "AND name = 'review_questions'"
    ).fetchone()
    if row is None:
        return False
    sql = (row[0] or "").lower()
    return "session_confirmation" not in sql


def _migrate_review_questions_kind_constraint(conn: sqlite3.Connection) -> None:
    """Add the weekly review's session-confirmation question kind."""
    if not _review_questions_need_migration(conn):
        return
    if conn.in_transaction:
        conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN")
        conn.execute("DROP INDEX IF EXISTS idx_review_questions_conversation")
        conn.execute(
            """
            CREATE TABLE review_questions__new (
                asked_turn_id TEXT PRIMARY KEY
                    REFERENCES conversation_turns(id) ON DELETE RESTRICT,
                conversation_id TEXT NOT NULL
                    REFERENCES conversations(id) ON DELETE RESTRICT,
                kind TEXT NOT NULL CHECK (
                    kind IN ('standing', 'session_confirmation', 'anomaly', 'followup')
                ),
                anomaly_ref TEXT,
                asked_at TEXT NOT NULL,
                CHECK ((kind = 'anomaly') = (anomaly_ref IS NOT NULL))
            )
            """
        )
        conn.execute(
            "INSERT INTO review_questions__new "
            "(asked_turn_id, conversation_id, kind, anomaly_ref, asked_at) "
            "SELECT asked_turn_id, conversation_id, kind, anomaly_ref, asked_at "
            "FROM review_questions"
        )
        conn.execute("DROP TABLE review_questions")
        conn.execute("ALTER TABLE review_questions__new RENAME TO review_questions")
        conn.execute(
            "CREATE INDEX idx_review_questions_conversation "
            "ON review_questions (conversation_id, kind)"
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


_BENCHMARK_DDL = """
        CREATE TABLE IF NOT EXISTS {name} (
            date TEXT NOT NULL,
            stage INTEGER NOT NULL CHECK (stage BETWEEN 1 AND 8),
            pace_min_per_mi REAL NOT NULL,
            median_hr_last_two_min REAL,
            talk_test TEXT,
            temp_c REAL,
            dew_point_c REAL,
            notes TEXT,
            -- How median_hr_last_two_min was arrived at. A protocol-derived
            -- window is a GUESS about session structure (8 min warmup, then
            -- 4-on/2-off), so a stage timed differently produces a plausible
            -- wrong number. Recording the provenance is what lets a reader
            -- tell those apart instead of trusting all stages equally.
            median_source TEXT,
            PRIMARY KEY (date, stage)
        )
        """

_BENCHMARK_COLUMNS = (
    "date", "stage", "pace_min_per_mi", "median_hr_last_two_min", "talk_test",
    "temp_c", "dew_point_c", "notes", "median_source",
)


def _benchmark_stage_bound(conn: sqlite3.Connection) -> int | None:
    """The upper stage bound the stored `benchmark` DDL declares, if any."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'benchmark'"
    ).fetchone()
    if row is None:
        return None
    found = re.search(r"stage\s+BETWEEN\s+1\s+AND\s+(\d+)", row[0] or "", re.I)
    return int(found.group(1)) if found else None


def _benchmark_needs_migration(conn: sqlite3.Connection) -> bool:
    """Whether an existing `benchmark` table carries a stale stage CHECK.

    The table was created with `stage BETWEEN 1 AND 4`; the protocol later
    gained optional stages (consumer #571). SQLite has no ALTER CHECK, so such
    a vault needs a table rebuild. A fresh vault, or one already rebuilt,
    declares the current bound and is left alone.
    """
    from . import benchmark
    bound = _benchmark_stage_bound(conn)
    return bound is not None and bound != benchmark.MAX_STAGE


def _migrate_benchmark_stage_constraint(conn: sqlite3.Connection) -> None:
    """Rebuild `benchmark` under the current stage CHECK, row for row."""
    if not _benchmark_needs_migration(conn):
        return
    have = {row[1] for row in conn.execute("PRAGMA table_info(benchmark)")}
    expressions = [c if c in have else "NULL" for c in _BENCHMARK_COLUMNS]
    if conn.in_transaction:
        conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN")
        conn.execute("DROP INDEX IF EXISTS idx_benchmark_date")
        conn.execute("DROP TABLE IF EXISTS benchmark__new")
        conn.execute(_BENCHMARK_DDL.format(name="benchmark__new"))
        # rowid is copied too, so the rebuild is byte-for-byte.
        conn.execute(
            f"INSERT INTO benchmark__new (rowid, {', '.join(_BENCHMARK_COLUMNS)}) "
            f"SELECT rowid, {', '.join(expressions)} FROM benchmark"
        )
        conn.execute("DROP TABLE benchmark")
        conn.execute("ALTER TABLE benchmark__new RENAME TO benchmark")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


def _apply_table_migrations(conn: sqlite3.Connection) -> None:
    """Create additive projection tables before the canonical schema indexes."""
    for ddl in _ADDED_TABLES.values():
        conn.execute(ddl)


def init_db(conn: sqlite3.Connection) -> None:
    """Migrate a writable vault, then declare the shape that migration made.

    A read-only connection is intentionally a no-op after the compatibility
    check. Newer vaults are refused before any schema operation; older and
    undeclared writable vaults are stamped only after all migrations succeed.
    """
    declared = vault_schema_version(conn)
    if declared is not None and declared > VAULT_SCHEMA_VERSION:
        raise ValueError(
            f"vault declares schema version {declared}, newer than code version "
            f"{VAULT_SCHEMA_VERSION}"
        )
    if getattr(conn, "_health_advisor_read_only", False):
        return
    if declared == VAULT_SCHEMA_VERSION and _schema_is_current(conn):
        # Fast path (downstream #734): the vault was fully migrated by this
        # exact migration code and its schema has not changed since, so every
        # statement below would be a no-op -- but the DROP TRIGGERs and the
        # schema script would still take the write lock, and a request that
        # only needs a current schema would queue behind any writer (an
        # ingest) for up to BUSY_TIMEOUT_MS and then fail. Only reads here.
        # The resolution marks are data, not schema: keep establishing an
        # absent one, which reads and writes only when a mark is added.
        from . import vault
        vault.mark_receiver_resolutions(conn)
        conn.commit()
        return

    # Constraint changes are table migrations, not column migrations. Do this
    # before schema.sql so its IF NOT EXISTS triggers cannot preserve the old
    # assistant-only trigger on an existing vault.
    _migrate_conversation_turns_answers_constraint(conn)
    _migrate_review_questions_kind_constraint(conn)
    _migrate_benchmark_stage_constraint(conn)
    # Whether `metric_source_months` predates this call. CREATE TABLE IF NOT
    # EXISTS below creates it EMPTY on a vault that already holds raw rows, so
    # that case needs a one-time full rebuild (see the block after the schema).
    msm_existed = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'metric_source_months'").fetchone() is not None
    # Recreate the append-only trigger below so existing vaults gain the sole
    # permitted mutation: a one-way delivered_at stamp.
    conn.execute("DROP TRIGGER IF EXISTS conversation_turns_no_update")
    # CREATE TRIGGER IF NOT EXISTS cannot replace #108's assistant-only
    # trigger on a table that did not need a table rebuild.
    conn.execute("DROP TRIGGER IF EXISTS conversation_turns_answers_same_conversation")
    # consumer #430: the settled-immutability pair gained a `migration_id IS
    # NULL` clause. A vault that predates that column still has the OLD
    # trigger body (CREATE TRIGGER IF NOT EXISTS cannot replace it), which
    # would refuse write_historical_consolidated_totals/revert_historical_
    # migration outright. Drop both here, before the column migration below,
    # and let schema.sql recreate them with the new WHEN clause.
    conn.execute("DROP TRIGGER IF EXISTS hk_daily_totals_settled_immutable")
    conn.execute("DROP TRIGGER IF EXISTS hk_daily_totals_settled_no_delete")
    # schema.sql creates the partial HK indexes. Existing vaults need their
    # nullable columns first or SQLite would reject those CREATE INDEX lines.
    _apply_column_migrations(conn)
    _apply_table_migrations(conn)
    conn.executescript(SCHEMA_PATH.read_text())
    # W7-7: the treadmill benchmark is deliberately outside the raw workout
    # schema. Its stage rows are a hand-recorded instrument, not Apple
    # Health workout data, and must survive re-ingestion of that data.
    conn.execute(_BENCHMARK_DDL.format(name="benchmark"))
    conn.execute("CREATE INDEX IF NOT EXISTS idx_benchmark_date ON benchmark (date)")
    # Keep this second pass for a partially-created database where the table
    # did not exist during the pre-schema pass.
    _apply_column_migrations(conn)
    _apply_table_migrations(conn)

    # A vault migrated in place gets this table EMPTY while its `records`
    # already span years, so a one-time full rebuild fills it. Not on a
    # compacted vault: its raw rows for frozen pairs are gone.
    from . import vault
    if (not msm_existed
            and vault.compacted_through(conn) is None
            and conn.execute("SELECT 1 FROM records LIMIT 1").fetchone()
            is not None):
        rebuild_metric_source_months(conn, full=True)

    # A receiver vault has no build step from which to copy resolution facts.
    # Measure its existing raw rows after the schema is ready; build_vault
    # already writes these keys itself. The marker is additive and idempotent.
    vault.mark_receiver_resolutions(conn)

    # The declaration is metadata about the shape after the complete
    # migration sequence above, not about the code that happened to open the
    # file. Preserve created_at while advancing an existing declaration;
    # insert it for a pre-stamp vault or a fresh one. This is intentionally the
    # last database operation before commit, so a failed migration cannot make
    # the vault claim a shape it does not have.
    if declared is None:
        conn.execute(
            "INSERT OR IGNORE INTO vault_meta (key, value) VALUES (?, ?)",
            ("schema_version", str(VAULT_SCHEMA_VERSION)),
        )
    elif declared < VAULT_SCHEMA_VERSION:
        conn.execute(
            "UPDATE vault_meta SET value = ? WHERE key = 'schema_version'",
            (str(VAULT_SCHEMA_VERSION),),
        )
    conn.execute(
        "INSERT OR IGNORE INTO vault_meta (key, value) VALUES (?, ?)",
        ("created_at", utcnow_iso()),
    )
    # Stamp what this complete run produced, so the next init_db can tell
    # without DDL that there is nothing left to do (see _schema_is_current).
    conn.execute(
        "INSERT OR REPLACE INTO vault_meta (key, value) VALUES (?, ?)",
        (SCHEMA_FINGERPRINT_KEY, _schema_fingerprint(conn)),
    )
    conn.commit()


# vault_meta key holding the fingerprint init_db stamps after a complete
# migration run (downstream #734).
SCHEMA_FINGERPRINT_KEY = "schema_fingerprint"
_CODE_DIGEST_CACHE: dict[str, str] = {}


def _migration_code_digest() -> str:
    """Digest of everything that decides what init_db's full run does.

    The module source (every migration function, _ADDED_COLUMNS,
    _ADDED_TABLES, _BENCHMARK_DDL) and schema.sql, plus the live values of the
    migration tables and the benchmark stage bound, so a changed migration --
    shipped in code or patched in at runtime -- is never mistaken for a
    current vault. Any edit to this file makes every vault take the full path
    once, which is the conservative direction.
    """
    from . import benchmark
    source = _CODE_DIGEST_CACHE.get("source")
    if source is None:
        source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        _CODE_DIGEST_CACHE["source"] = source
    h = hashlib.sha256()
    for part in (source, Path(SCHEMA_PATH).read_text(), repr(VAULT_SCHEMA_VERSION),
                 repr(sorted((t, sorted(c.items()))
                             for t, c in _ADDED_COLUMNS.items())),
                 repr(sorted(_ADDED_TABLES.items())), _BENCHMARK_DDL,
                 repr(benchmark.MAX_STAGE)):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


def _schema_fingerprint(conn: sqlite3.Connection) -> str:
    """The migration code's digest bound to this database's actual schema.

    sqlite_master holds the text of every table, index and trigger, so a
    trigger with an old body (consumer #430's settled-immutability pair, #108's
    assistant-only trigger), a missing column, or a dropped index changes the
    fingerprint even though the migration code did not change.
    """
    h = hashlib.sha256(_migration_code_digest().encode())
    for row in conn.execute(
        "SELECT type, name, tbl_name, COALESCE(sql, '') FROM sqlite_master "
        "ORDER BY type, name, tbl_name"
    ):
        h.update("\0".join(str(v) for v in tuple(row)).encode())
        h.update(b"\1")
    return h.hexdigest()


def _schema_is_current(conn: sqlite3.Connection) -> bool:
    """Whether the last complete init_db stamped exactly this code and schema.

    Read-only: a vault that predates the stamp, or has no vault_meta yet,
    answers False and takes the full migration path.
    """
    try:
        row = conn.execute(
            "SELECT value FROM vault_meta WHERE key = ?", (SCHEMA_FINGERPRINT_KEY,)
        ).fetchone()
    except sqlite3.Error:
        return False
    return row is not None and row[0] == _schema_fingerprint(conn)


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def register_device_token(
    conn: sqlite3.Connection,
    token: str,
    apns_environment: str,
    *,
    seen_at: str | None = None,
) -> dict[str, str]:
    """Insert or refresh one APNs device registration.

    The token is the primary key deliberately: registering the same device
    token again must refresh its liveness rather than create a second row.
    The environment is part of the registration state because APNs does not
    accept a token issued by one environment at the other environment.
    """
    if not isinstance(token, str) or not token.strip():
        raise ValueError("device token must be a non-empty string")
    if apns_environment not in {"sandbox", "production"}:
        raise ValueError("APNs environment must be sandbox or production")
    token = token.strip()
    seen_at = seen_at or utcnow_iso()
    conn.execute(
        "INSERT INTO device_tokens "
        "(token, first_seen_at, last_seen_at, apns_environment) "
        "VALUES (?, ?, ?, ?) "
        "ON CONFLICT(token) DO UPDATE SET "
        "last_seen_at=excluded.last_seen_at, "
        "apns_environment=excluded.apns_environment",
        (token, seen_at, seen_at, apns_environment),
    )
    conn.commit()
    row = conn.execute(
        "SELECT token, first_seen_at, last_seen_at, apns_environment "
        "FROM device_tokens WHERE token = ?",
        (token,),
    ).fetchone()
    return dict(row)


def workout_session_marks_available(conn: sqlite3.Connection) -> bool:
    """Whether this connection can see the additive mark table.

    Read-only connections deliberately do not run migrations. Keeping this
    probe lets a reader of an older vault continue to see its unmarked rows
    until the next writable initialization creates the table.
    """
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'workout_session_marks'"
    ).fetchone() is not None


def workout_mark_condition(conn: sqlite3.Connection, alias: str = "w",
                           *, marked: bool = False) -> str:
    """Return a SQL condition for marked or unmarked workout rows.

    The alias is code-owned, never request input. A missing table means an
    older read-only vault has no possible marks, so all rows are unmarked.
    """
    if not workout_session_marks_available(conn):
        return "1 = 0" if marked else "1 = 1"
    exists = (
        "EXISTS (SELECT 1 FROM workout_session_marks AS m "
        f"WHERE m.workout_key = {alias}.dedupe_key)"
    )
    return exists if marked else f"NOT {exists}"


def mark_workout_not_a_session(
    conn: sqlite3.Connection,
    workout_key: str,
    *,
    source: str = "user",
    reason: str | None = None,
    marked_at: str | None = None,
) -> dict:
    """Append an attributed not-a-session mark without changing the workout.

    The stable ``workout_key`` identifies the row across re-ingestion. Marking
    the same row again is idempotent and preserves the first attribution.
    """
    if not isinstance(workout_key, str) or not workout_key.strip():
        raise ValueError("workout_key must be a non-empty string")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("reason must be text")
    if marked_at is None:
        marked_at = utcnow_iso()
    else:
        try:
            datetime.fromisoformat(marked_at.replace("Z", "+00:00"))
        except (TypeError, ValueError):
            raise ValueError("marked_at must be an ISO-8601 timestamp") from None

    workout = conn.execute(
        "SELECT id, dedupe_key FROM workouts WHERE dedupe_key = ?",
        (workout_key,),
    ).fetchone()
    if workout is None:
        raise ValueError("workout_key does not identify a stored workout")
    existing = conn.execute(
        "SELECT workout_id, workout_key, mark, source, marked_at, reason "
        "FROM workout_session_marks WHERE workout_key = ?",
        (workout_key,),
    ).fetchone()
    if existing is None:
        conn.execute(
            "INSERT INTO workout_session_marks "
            "(workout_id, workout_key, mark, source, marked_at, reason) "
            "VALUES (?, ?, 'not_a_session', ?, ?, ?)",
            (workout["id"], workout["dedupe_key"], source.strip(), marked_at,
             reason.strip() if reason else None),
        )
        existing = conn.execute(
            "SELECT workout_id, workout_key, mark, source, marked_at, reason "
            "FROM workout_session_marks WHERE workout_key = ?",
            (workout_key,),
        ).fetchone()
        already_marked = False
    else:
        already_marked = True
    return {**dict(existing), "already_marked": already_marked}


# --------------------------------------------------------------------------- #
# Dedupe keys (source-native identities -> idempotent INSERT OR IGNORE)
# --------------------------------------------------------------------------- #
def _value_identifies_sample(metric: str) -> bool:
    """Whether two same-window samples with different values are two real
    observations rather than one sample re-sent.

    Cumulative device samples (steps, distance, energy, minutes) measure a
    window, so the window IS the identity: Health Auto Export re-transmits
    overlapping windows on every sync and recomputes the quantity between
    sends, which used to insert a second row for one physical sample and
    inflate the daily sum by up to 12.7%.

    Everything else keeps value in the key. Instantaneous samples legitimately
    repeat a timestamp (150 such heart_rate groups in the backfill), and
    nutrition entries are per-food — two items logged in the same second are
    two foods, not a correction.
    """
    from . import normalize as nz  # local: normalize imports nothing from db

    return not (nz.agg_for(metric) == "sum" and not metric.startswith("dietary_"))


def record_key(
    metric: str,
    start_utc: str,
    end_utc: str,
    value,
    unit: str,
    source: str,
    *,
    source_metric: str | None = None,
    source_value=None,
) -> str:
    """Return the stable identity of one source sample.

    ``metric``, ``value`` and ``unit`` are normalized fields. They are not a
    durable identity: catalog additions can rename a metric, unit policy can
    change (``Cal`` -> ``kcal``), and canonicalization can rescale a value.
    Ingest callers therefore pass the source-native metric name and raw value.
    The optional arguments keep callers that have no native representation
    (for example subjective rows) compatible; their fallback deliberately
    omits the canonical unit so a unit-label edit alone cannot re-key them.
    """
    identity_metric = source_metric if source_metric is not None else metric
    identity_value = value if source_value is None else source_value
    if _value_identifies_sample(metric):
        raw = f"{identity_metric}|{start_utc}|{end_utc}|{identity_value}|{source}"
    else:
        raw = f"{identity_metric}|{start_utc}|{end_utc}|{source}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def vault_schema_version(conn: sqlite3.Connection) -> int | None:
    """The shape this vault currently declares, or None if it predates the stamp.

    None is a real answer and not an error: every vault built before
    2026-08-22 is in that state, and init_db handles it as a legacy vault by
    running the migration sequence before adding the declaration.
    """
    try:
        row = conn.execute(
            "SELECT value FROM vault_meta WHERE key = 'schema_version'").fetchone()
    except sqlite3.Error:
        return None
    return int(row[0]) if row else None


# --------------------------------------------------------------------------- #
# Plan projection storage
# --------------------------------------------------------------------------- #
def save_week_projection(
    conn: sqlite3.Connection,
    week,
    *,
    projection_id: str | None = None,
) -> str:
    """Append one rebuildable Week envelope as a projection row.

    A repeated projection id is ignored; changing a rebuild gets a new id.
    Projection rows are never updated in place.

    The import is local so the DB layer remains usable by the existing plan
    parser without creating an import cycle.  A parsed projection is a
    historical source and therefore cannot carry an enforced rule.
    """
    from . import plan_model

    if not isinstance(week, plan_model.Week):
        raise TypeError("week must be a plan_model.Week")
    if isinstance(week.provenance, plan_model.ParsedProvenance):
        if any(rule.enforced_from is not None for rule in week.rules):
            raise ValueError("historical parsed rules cannot be enforced retroactively")

    payload_json = week.to_json()
    if projection_id is None:
        projection_id = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    if isinstance(week.provenance, plan_model.ConversationTurnProvenance):
        conversation_turn_id = week.provenance.conversation_turn_id
        parsed_file = parsed_line = None
    else:
        conversation_turn_id = None
        parsed_file = week.provenance.file
        parsed_line = week.provenance.line

    conn.execute(
        """
        INSERT OR IGNORE INTO plan_projections
            (projection_id, week_start, payload_json, schema_version,
             conversation_turn_id, parsed_file, parsed_line, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            projection_id,
            week.week_start.isoformat(),
            payload_json,
            plan_model.PLAN_MODEL_SCHEMA_VERSION,
            conversation_turn_id,
            parsed_file,
            parsed_line,
            utcnow_iso(),
        ),
    )
    conn.commit()
    return projection_id


def load_week_projection(conn: sqlite3.Connection, week_start: str):
    """Load the newest projection for an ISO week start, if one exists."""
    from . import plan_model

    row = conn.execute(
        """
        SELECT payload_json, schema_version
        FROM plan_projections
        WHERE week_start = ?
        ORDER BY created_at DESC, projection_id DESC
        LIMIT 1
        """,
        (week_start,),
    ).fetchone()
    if row is None:
        return None
    if row["schema_version"] != plan_model.PLAN_MODEL_SCHEMA_VERSION:
        raise ValueError(f"unsupported plan projection schema version: {row['schema_version']}")
    payload = json.loads(row["payload_json"])
    return plan_model.Week.from_dict(payload)


def list_week_projections(conn: sqlite3.Connection) -> list:
    """Load all plan projections in deterministic storage order."""
    from . import plan_model

    rows = conn.execute(
        "SELECT payload_json FROM plan_projections ORDER BY week_start, created_at, projection_id"
    ).fetchall()
    return [plan_model.Week.from_json(row[0]) for row in rows]


# Explicit aliases make the projection boundary readable to callers that use
# "store" terminology while retaining the more precise save/load names.
store_week_projection = save_week_projection
load_plan_projection = load_week_projection


def bucket_key(metric: str, local_date: str, source: str, bucket: int,
               seconds: int) -> str:
    """Identity of an aggregated bucket, not of a sample.

    A bucketed row (vault.VAULT_BUCKET_SECONDS) has no sample identity to hash:
    it is a sum over a window. Its natural key is therefore the window itself —
    metric, local day, source, bucket index and width. `seconds` is part of it
    so a vault rebuilt at a different width cannot collide with the old rows.

    Same sha1 shape as the sample keys, because `records.dedupe_key` is
    documented as a hash and a plain composite string sitting among hashes is
    the kind of difference nobody notices until an upsert silently duplicates.
    """
    raw = f"bucket|{metric}|{local_date}|{source}|{seconds}|{bucket}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def workout_key(workout_type: str, start_utc: str, end_utc: str) -> str:
    # `source` is deliberately NOT part of the key: the two ingest paths label
    # one physical session differently (the export says "<name>'s Apple
    # Watch", HAE says "GymKit", "GymKit|<name>'s Apple Watch", "<name>'s
    # iPhone "), so including it made every fresh export.zip re-add workouts
    # the receiver had already stored. Type + exact start + exact end
    # identifies the session. A stored row's key is fixed at first sighting; a
    # later sighting of the same hk_uuid under another type merges into it
    # (consumer #713).
    raw = f"{workout_type}|{start_utc}|{end_utc}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


ROUTE_POINT_ENCODING = "f32le-columns-v1"
_ROUTE_POINT_FIELDS = ("t_offset_s", "altitude_m", "vertical_accuracy_m",
                       "horizontal_accuracy_m")


def pack_route_points(points: dict[str, Sequence[float]]) -> bytes:
    """Pack route columns with a fixed-size bind (one BLOB per route)."""
    lengths = {len(points[field]) for field in _ROUTE_POINT_FIELDS}
    if len(lengths) != 1:
        raise ValueError("route point arrays must have equal length")
    n_points = lengths.pop()
    if n_points > 20_000:
        raise ValueError("route point count exceeds 20000")
    return b"".join(
        struct.pack(f"<{n_points}f", *points[field])
        for field in _ROUTE_POINT_FIELDS
    )


def unpack_route_points(blob: bytes, n_points: int) -> dict[str, list[float]]:
    """Decode the stored route BLOB; malformed/truncated blobs fail loudly."""
    if n_points < 0 or n_points > 20_000:
        raise ValueError("invalid route point count")
    width = 4 * n_points
    if len(blob) != width * len(_ROUTE_POINT_FIELDS):
        raise ValueError("route point BLOB length does not match n_points")
    return {
        field: list(struct.unpack_from(f"<{n_points}f", blob, offset * width))
        for offset, field in enumerate(_ROUTE_POINT_FIELDS)
    }


def decode_route_points(blob: bytes, encoding: str, n_points: int) -> dict[str, list[float]]:
    """Decode a stored route after checking its declared representation."""
    if encoding != ROUTE_POINT_ENCODING:
        raise ValueError(f"unsupported route encoding: {encoding!r}")
    return unpack_route_points(blob, n_points)


def workout_event_key(workout_key: str, event_type: str, start_utc: str, duration_min) -> str:
    # duration is part of the key: concurrent segment streams can share a start
    # time (observed in real exports), differing only in duration.
    raw = f"{workout_key}|{event_type}|{start_utc}|{duration_min}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Upserts. Each row dict carries its own dedupe_key (callers build via *_key()).
# --------------------------------------------------------------------------- #
RECORD_COLS = (
    "metric", "value", "unit", "start_utc", "end_utc", "start_local",
    "local_date", "source", "origin", "dedupe_key", "hk_uuid",
    "hk_type_identifier", "source_revision_json", "hk_device_id",
)
# RECORD_COLS is the caller-facing row shape: a row dict still carries
# `source_revision_json`, and insert_records stores it interned as
# `source_revision_id` (downstream issue #702).
WORKOUT_COLS = (
    "workout_type", "start_utc", "end_utc", "local_date", "duration_min",
    "energy_kcal", "distance_mi", "unit_distance", "source", "route_ref",
    "avg_heart_rate", "max_heart_rate", "elevation_ascended_m",
    "elevation_descended_m", "elevation_source", "is_indoor", "fitness_machine",
    "dedupe_key", "hk_uuid",
)
# New identity fields are optional until the HealthKit-direct ingest exists.
_RECORD_OPTIONAL = (
    "hk_uuid", "hk_type_identifier", "source_revision_json", "hk_device_id",
)
# Optional workout columns default to NULL when a caller (e.g. backfill) omits them.
_WORKOUT_OPTIONAL = ("route_ref", "avg_heart_rate", "max_heart_rate", "hk_uuid",
                     "elevation_ascended_m", "elevation_descended_m",
                     "elevation_source", "_elevation_fields_present",
                     "is_indoor", "fitness_machine")


def insert_records(conn: sqlite3.Connection, rows: Iterable[dict]) -> int:
    """Upsert records. Returns the number of NEW rows added.

    A key collision now means "this sample again": for cumulative metrics the
    key is the window (see record_key), so the newer send carries the newer
    quantity and wins. For value-keyed metrics the colliding row is identical
    and the update is a no-op.

    Added rows are counted from the rowid high-water mark rather than
    total_changes, which would also count those updates.
    """
    # A row's source revision is stored interned (downstream issue #702):
    # `source_revision_id` points into source_revisions and the per-row JSON
    # column is written NULL. The conflict clause is unchanged and touches
    # neither revision column, so a re-sent sample keeps its first revision
    # exactly as it kept its first JSON before.
    sql = (
        "INSERT INTO records (metric, value, unit, start_utc, end_utc, "
        "start_local, local_date, source, origin, dedupe_key, hk_uuid, "
        "hk_type_identifier, source_revision_json, source_revision_id, "
        "hk_device_id) "
        "VALUES (:metric, :value, :unit, :start_utc, :end_utc, :start_local, "
        ":local_date, :source, :origin, :dedupe_key, :hk_uuid, "
        ":hk_type_identifier, NULL, :source_revision_id, :hk_device_id) "
        "ON CONFLICT(dedupe_key) DO UPDATE SET "
        "value = excluded.value, unit = excluded.unit, origin = excluded.origin"
    )
    rows = [{**{k: None for k in _RECORD_OPTIONAL}, **r} for r in rows]
    revision_ids: dict[str, int] = {}
    for row in rows:
        row["source_revision_id"] = _intern_source_revision(
            conn, row["source_revision_json"], revision_ids)
    mapped_metrics = set()
    if rows:
        # Import lazily: vault.py imports db for its copy/upsert helpers. The
        # declaration check is once per call, before executemany, not once per
        # row in a receiver chunk.
        from . import vault
        mapped_metrics = {
            row["metric"] for row in rows
            if row["metric"] in vault.VAULT_BUCKET_SECONDS
        }

        if vault.is_vault(conn):
            watermark = vault.compacted_through(conn)
            invalid = sorted({row["metric"] for row in rows
                              if watermark is not None
                              and row.get("origin") in vault.D3_GOVERNED_ORIGINS
                              and row["metric"] not in vault.VAULT_RAW_SERIES
                              and row["local_date"] <= watermark})
            if invalid:
                raise ValueError(
                    "vault raw records are behind compacted_through for metric(s) "
                    f"{', '.join(repr(metric) for metric in invalid)}; "
                    f"watermark is {watermark!r}; allowlist is "
                    f"{sorted(vault.VAULT_RAW_SERIES)}"
                )
    before = conn.execute("SELECT COALESCE(MAX(id), 0) FROM records").fetchone()[0]
    conn.executemany(sql, rows)
    after = conn.execute("SELECT COALESCE(MAX(id), 0) FROM records").fetchone()[0]
    # Receiver batches arrive after init_db. Only a mapped series in this batch
    # supplies new evidence; its bounded window may refine its existing mark.
    if mapped_metrics:
        vault.mark_receiver_resolutions(conn, mapped_metrics=mapped_metrics)
    return after - before


def _intern_source_revision(conn: sqlite3.Connection, revision_json: str | None,
                            cache: dict[str, int]) -> int | None:
    """The source_revisions id for ``revision_json``, inserting it if new.

    ``cache`` is the caller's per-call memo; a vault holds a handful of
    distinct revisions, so a batch costs one lookup per distinct value. The
    memo deliberately does not outlive the call: an id cached across a rolled
    back transaction could name a row that no longer exists.
    """
    if revision_json is None:
        return None
    if revision_json not in cache:
        conn.execute("INSERT OR IGNORE INTO source_revisions (json) VALUES (?)",
                     (revision_json,))
        cache[revision_json] = conn.execute(
            "SELECT id FROM source_revisions WHERE json = ?",
            (revision_json,)).fetchone()[0]
    return cache[revision_json]


def source_revision_json(conn: sqlite3.Connection, row_or_id) -> str | None:
    """A record's source-revision JSON, from whichever form stores it.

    ``row_or_id`` is a ``records.id`` or a mapping holding a record's
    ``source_revision_json`` and/or ``source_revision_id``. A row written
    before downstream issue #702 (or not yet moved by intern_source_revisions)
    carries the JSON itself; a row written since carries the id. None means
    the record has no revision, as for backfill and subjective rows.
    """
    if isinstance(row_or_id, int):
        cols = ["source_revision_json"]
        if has_column(conn, "records", "source_revision_id"):
            cols.append("source_revision_id")
        found = conn.execute(
            f"SELECT {', '.join(cols)} FROM records WHERE id = ?",
            (row_or_id,)).fetchone()
        if found is None:
            raise KeyError(f"no records row with id {row_or_id}")
        row = dict(zip(cols, tuple(found)))
    else:
        row = row_or_id
    keys = row.keys()
    text = row["source_revision_json"] if "source_revision_json" in keys else None
    if text is not None:
        return text
    rev_id = row["source_revision_id"] if "source_revision_id" in keys else None
    if rev_id is None:
        return None
    found = conn.execute("SELECT json FROM source_revisions WHERE id = ?",
                         (rev_id,)).fetchone()
    if found is None:
        raise LookupError(f"records refer to source_revisions id {rev_id}, "
                          "which does not exist")
    return found[0]


def intern_source_revisions(conn: sqlite3.Connection, *,
                            batch_rows: int = 10_000) -> dict[str, int]:
    """Move existing rows' revision JSON into source_revisions, in batches.

    Downstream issue #702. For each records row still holding
    ``source_revision_json``, set ``source_revision_id`` to the interned id
    and NULL the JSON, ``batch_rows`` rows per transaction, each committed.
    Idempotent and resumable: only rows that still hold JSON are selected, so
    a second run, or a run after one that was interrupted between batches,
    picks up exactly the rows left. Lossless: ``source_revision_json(conn,
    id)`` returns the same text before and after.

    NOT called by init_db or the receiver: a vault holds millions of records,
    and startup must not rewrite them. Run it explicitly, under the same
    write exclusion as any other bulk write.

    It returns no disk space by itself. The NULLed text goes to SQLite's
    freelist; the file shrinks only at the next VACUUM, which
    ``vault.run_compaction`` runs after every compaction (``vacuum=True`` is
    its default) -- or run VACUUM by hand.

    Returns ``{"rows_interned", "batches", "revisions", "remaining"}``:
    rows moved by this call, committed batches, distinct revisions now
    stored, and rows still holding JSON (0 after a completed run).
    """
    if batch_rows < 1:
        raise ValueError("batch_rows must be at least 1")
    if not (has_column(conn, "records", "source_revision_id")
            and has_table(conn, "source_revisions")):
        raise ValueError("vault predates source_revisions; run init_db first")
    cache: dict[str, int] = {}
    after_id = 0
    interned = batches = 0
    while True:
        # Keyset by rowid so each batch starts where the last one stopped
        # instead of rescanning the rows already moved.
        rows = conn.execute(
            "SELECT id, source_revision_json FROM records "
            "WHERE id > ? AND source_revision_json IS NOT NULL "
            "ORDER BY id LIMIT ?", (after_id, batch_rows)).fetchall()
        if not rows:
            break
        updates = [
            (_intern_source_revision(conn, row[1], cache), row[0], row[1])
            for row in rows
        ]
        # The JSON guard keeps the move exact even if a writer slipped in
        # between the SELECT and this UPDATE.
        cur = conn.executemany(
            "UPDATE records SET source_revision_id = ?, "
            "source_revision_json = NULL "
            "WHERE id = ? AND source_revision_json = ?", updates)
        interned += cur.rowcount
        after_id = rows[-1][0]
        conn.commit()
        batches += 1
    remaining = conn.execute(
        "SELECT COUNT(*) FROM records WHERE source_revision_json IS NOT NULL"
    ).fetchone()[0]
    revisions = conn.execute(
        "SELECT COUNT(*) FROM source_revisions").fetchone()[0]
    return {"rows_interned": interned, "batches": batches,
            "revisions": revisions, "remaining": remaining}


def delete_records_for_pairs(
    conn: sqlite3.Connection,
    pairs,
    *,
    origin: str = "backfill",
) -> int:
    """Delete records for the given (metric, local_date) pairs, optionally only
    of a given origin. Callers: subjective.py and scripts/repair_missing_days.py.
    The HealthKit receiver does not use it: it refuses a whole batch (409) that
    holds rows on or before history_imported_through instead of evicting."""
    n = 0
    for metric, date in set(pairs):
        cur = conn.execute(
            "DELETE FROM records WHERE metric = ? AND local_date = ? AND origin = ?",
            (metric, date, origin),
        )
        n += cur.rowcount
    return n


# Columns a second sighting of the same session may FILL but never overwrite.
_WORKOUT_MERGE = ("duration_min", "energy_kcal", "distance_mi", "unit_distance",
                  "route_ref", "avg_heart_rate", "max_heart_rate", "hk_uuid")


def _contains(outer_start: str, outer_end: str, start: str, end: str) -> bool:
    """True when [start, end] lies strictly inside [outer_start, outer_end].

    Strict: an identical span is the same session, not a fragment of one — and
    it hashes to the same `workout_key`, so it belongs on the merge path.
    """
    return (outer_start <= start and end <= outer_end
            and (outer_start < start or end < outer_end))


def contained_by(conn: sqlite3.Connection, row: dict,
                 accepted: Sequence[dict] = ()) -> dict | None:
    """The workout that wholly contains `row`, or None. Same type, SAME SOURCE.

    The phone ships workout objects that are sub-workouts of another object in
    the same batch — each with its own `hk_uuid`, so they are distinct
    HealthKit sessions as far as identity goes, and nothing upstream refuses
    them. #150: 2026-08-25 arrived as a 57.6-min run plus two 4-min, 0.2-mi
    rows nested inside it, one sharing its exact start. `workout_key` is
    type|start|end (see :func:`workout_key`), so a contained row hashes
    differently from its container BY CONSTRUCTION — no key over those three
    fields can ever collide a row with a row that contains it. The refusal has
    to be a containment rule, and it lives here because this is the one choke
    point every ingest path funnels through.

    `source` is the discriminator, and it is measured, not assumed. The
    snapshot holds 48 same-type containment pairs; 47 are CROSS-source —
    ErgData nested inside the Apple Watch, mostly rowing, 2019-2021 — two
    devices legitimately recording one session, and both rows are real
    historical record. Exactly one is same-source, and it is this defect. So
    same-source containment separates the bug from the history cleanly, and a
    cross-source contained row still stores.

    The two sources are compared TO EACH OTHER, never to a literal: the stored
    strings carry a curly apostrophe and a NO-BREAK SPACE (repr:
    '<name>\\u2019s Apple\\xa0Watch'), so any hardcoded comparand silently
    never matches.

    `accepted` are rows already admitted from the same batch, so a page that
    carries the container and its fragments together resolves without needing
    them committed first. A container found there is the candidate dict as the
    caller built it (no `id` yet); one found in the table is the stored row.
    Both carry type/start/end/duration/source, which is what a caller reporting
    the refusal needs.
    """
    src = row.get("source") or ""
    if not src:
        # Neither ingest path writes NULL here, but a source-less row cannot
        # prove same-source containment, and guessing would risk the 47.
        return None
    start, end = row["start_utc"], row["end_utc"]
    wtype = row["workout_type"]
    for a in accepted:
        if (a["workout_type"] == wtype and (a.get("source") or "") == src
                and _contains(a["start_utc"], a["end_utc"], start, end)):
            return a
    # A session we already hold is a re-sighting to be merged, not a new
    # fragment; refusing it would strand the half of the truth the other path
    # carries. Both identities count: the session key, and the HealthKit UUID.
    hk_uuid = row.get("hk_uuid")
    if conn.execute(
        "SELECT 1 FROM workouts WHERE dedupe_key = ? "
        "OR (hk_uuid IS NOT NULL AND hk_uuid = ?)",
        (row["dedupe_key"], hk_uuid),
    ).fetchone():
        return None
    hit = conn.execute(
        "SELECT id, workout_type, start_utc, end_utc, duration_min, source, dedupe_key "
        "FROM workouts WHERE workout_type = ? AND source = ? "
        "AND start_utc <= ? AND end_utc >= ? AND (start_utc < ? OR end_utc > ?) "
        # Outermost first, so the reported container is the real session and not
        # an intermediate fragment in a nested chain.
        "ORDER BY start_utc ASC, end_utc DESC LIMIT 1",
        (wtype, src, start, end, start, end),
    ).fetchone()
    return dict(hit) if hit is not None else None


def _span_seconds(row: dict) -> float:
    return _span_minutes(row["start_utc"], row["end_utc"]) * 60.0


def insert_workouts(conn: sqlite3.Connection, rows: Iterable[dict],
                    *, report=None) -> int:
    """Upsert workouts, merging a second sighting into the row we already have.

    This used to be INSERT OR IGNORE, which meant whichever ingest path saw a
    session first owned every column of it forever. The two paths carry
    disjoint halves of the truth — the export XML has duration/energy/distance
    and rarely HR, Health Auto Export has the GPS route, the HR summary and the
    per-second samples — so the second half was simply discarded.

    The merge is one-directional: COALESCE(existing, excluded), i.e. fill the
    holes and never clobber. `source` follows the same rule with '' treated as
    absent, since neither path writes NULL there.

    A row wholly contained in a same-type, same-source workout is refused
    outright (see :func:`contained_by`) — it is a sub-workout the phone emitted
    as a top-level session, and storing it makes every per-workout iteration
    count one session as two or three. `report(row, container)` is called once
    per refusal so the ingest can name what it dropped instead of dropping it
    silently, which is the half of #150 that let this run for two months.

    HealthKit UUID identity (consumer #713). A row whose `hk_uuid` is already
    stored is the same HealthKit object, whatever type it now carries:
    - The stored dedupe_key NEVER changes. It is the stable `workout_key` that
      workout_session_marks, workout_events and consumer code hold, so a
      renamed session keeps the key of its first sighting.
    - A named type replaces the stored one; `other` never replaces a name.
    - When the incoming key matches a DIFFERENT stored row (an export-era row
      with no UUID) but the UUID matches another row, the UUID wins and the
      UUID-less row is left exactly as it was.
    """
    sets = ", ".join(f"{c} = COALESCE({c}, excluded.{c})" for c in _WORKOUT_MERGE)
    sql = (
        "INSERT INTO workouts (workout_type, start_utc, end_utc, local_date, "
        "duration_min, energy_kcal, distance_mi, unit_distance, source, route_ref, "
        "avg_heart_rate, max_heart_rate, elevation_ascended_m, "
        "elevation_descended_m, elevation_source, is_indoor, fitness_machine, "
        "dedupe_key, hk_uuid) "
        "VALUES (:workout_type, :start_utc, :end_utc, :local_date, :duration_min, "
        ":energy_kcal, :distance_mi, :unit_distance, :source, :route_ref, "
        ":avg_heart_rate, :max_heart_rate, :elevation_ascended_m, "
        ":elevation_descended_m, :elevation_source, :is_indoor, "
        ":fitness_machine, :dedupe_key, :hk_uuid) "
        f"ON CONFLICT(dedupe_key) DO UPDATE SET {sets}, "
        "source = COALESCE(NULLIF(source, ''), excluded.source), "
        "elevation_ascended_m = CASE WHEN :_elevation_fields_present "
        "THEN excluded.elevation_ascended_m ELSE elevation_ascended_m END, "
        "elevation_descended_m = CASE WHEN :_elevation_fields_present "
        "THEN excluded.elevation_descended_m ELSE elevation_descended_m END, "
        "elevation_source = CASE WHEN :_elevation_fields_present THEN "
        "CASE WHEN excluded.elevation_ascended_m IS NOT NULL "
        "OR excluded.elevation_descended_m IS NOT NULL "
        "THEN 'device_metadata' ELSE NULL END "
        "ELSE elevation_source END, "
        # consumer #590. A STATED value replaces what is stored (as the
        # elevation columns do on this path); NULL means "not stated" and
        # leaves the stored value alone, so a later upload that cannot say
        # never erases one that did.
        "is_indoor = COALESCE(excluded.is_indoor, is_indoor), "
        "fitness_machine = COALESCE(excluded.fitness_machine, fitness_machine) "
        "WHERE (duration_min IS NULL AND excluded.duration_min IS NOT NULL) "
        "OR (energy_kcal IS NULL AND excluded.energy_kcal IS NOT NULL) "
        "OR (distance_mi IS NULL AND excluded.distance_mi IS NOT NULL) "
        "OR (unit_distance IS NULL AND excluded.unit_distance IS NOT NULL) "
        "OR (route_ref IS NULL AND excluded.route_ref IS NOT NULL) "
        "OR (avg_heart_rate IS NULL AND excluded.avg_heart_rate IS NOT NULL) "
        "OR (max_heart_rate IS NULL AND excluded.max_heart_rate IS NOT NULL) "
        "OR (hk_uuid IS NULL AND excluded.hk_uuid IS NOT NULL) "
        "OR (NULLIF(source, '') IS NULL AND excluded.source IS NOT NULL) "
        "OR (:_elevation_fields_present AND "
        "(elevation_ascended_m IS NOT excluded.elevation_ascended_m "
        "OR elevation_descended_m IS NOT excluded.elevation_descended_m "
        "OR elevation_source IS NOT excluded.elevation_source)) "
        "OR (excluded.is_indoor IS NOT NULL "
        "AND is_indoor IS NOT excluded.is_indoor) "
        "OR (excluded.fitness_machine IS NOT NULL "
        "AND fitness_machine IS NOT excluded.fitness_machine)"
    )
    # Tolerate rows missing optional keys (backfill) and ignore transient extras
    # like route_points that aren't columns.
    source_rows = list(rows)
    rows = []
    for row in source_rows:
        merged = {**{k: None for k in _WORKOUT_OPTIONAL}, **row}
        merged["_elevation_fields_present"] = bool(
            row.get("_elevation_fields_present", False)
            or row.get("elevation_ascended_m") is not None
            or row.get("elevation_descended_m") is not None)
        # The INSERT writes elevation_source verbatim while the conflict path
        # derives it, so derive it here too: a caller that supplies a device
        # total without naming its source must not store an unlabelled total.
        if (merged["elevation_source"] is None
                and (merged["elevation_ascended_m"] is not None
                     or merged["elevation_descended_m"] is not None)):
            merged["elevation_source"] = "device_metadata"
        rows.append(merged)
    # consumer #713: a HealthKit UUID names one immutable HealthKit object, so
    # it outranks the type-derived key. The phone once sent 71 activity types
    # as HKWorkoutActivityTypeOther and now names them; a re-sent session then
    # hashes to a different dedupe_key, and the INSERT hit the hk_uuid unique
    # index instead of merging, which rolled back the whole batch forever.
    # Adopting the STORED key sends the row down the ordinary ON CONFLICT
    # merge (fill holes, never clobber). A named type that differs from the
    # stored one is remembered and applied after the insert; `other` never
    # replaces a name, because an old build re-sending must not erase it.
    renamed: list[tuple[int, str]] = []
    for r in rows:
        if not r.get("hk_uuid"):
            continue
        stored = conn.execute(
            "SELECT id, dedupe_key, workout_type FROM workouts WHERE hk_uuid = ?",
            (r["hk_uuid"],),
        ).fetchone()
        if stored is None:
            continue
        if stored["dedupe_key"] != r["dedupe_key"]:
            r["dedupe_key"] = stored["dedupe_key"]
        if (r["workout_type"] != stored["workout_type"]
                and r["workout_type"] != "other"):
            renamed.append((stored["id"], r["workout_type"]))
    # Longest span first so one batch carrying a session and its fragments
    # resolves the same way whatever order they arrive in. list.sort is stable,
    # so equal spans keep the caller's order — and two rows of one type with
    # equal spans share a dedupe_key anyway, which is the merge path.
    rows.sort(key=_span_seconds, reverse=True)
    kept: list[dict] = []
    for r in rows:
        outer = contained_by(conn, r, kept)
        if outer is not None:
            if report is not None:
                report(r, outer)
            continue
        kept.append(r)
    rows = kept
    # Count new rows from the rowid high-water mark: total_changes would also
    # count the merges above, and `workouts_added` is reported to the phone and
    # asserted on by the cross-source dedupe tests.
    before = conn.execute("SELECT COALESCE(MAX(id), 0) FROM workouts").fetchone()[0]
    conn.executemany(sql, rows)
    for stored_id, named_type in renamed:
        conn.execute(
            "UPDATE workouts SET workout_type = ? WHERE id = ?",
            (named_type, stored_id))
    after = conn.execute("SELECT COALESCE(MAX(id), 0) FROM workouts").fetchone()[0]
    return after - before


def _normalise_source(value: str | None) -> str:
    """Collapse whitespace for source-name comparisons."""
    return " ".join((value or "").split())


def _workout_parent_id(conn: sqlite3.Connection, item: dict,
                       *, uuid_key: str) -> int | None:
    """Find a workout parent by UUID, then by the shared 90% overlap rule.

    The UUID and overlap arithmetic are shared by route and workout-elevation
    attachment. A HealthKit UUID is authoritative. Legacy rows have no UUID,
    so a UUID miss may only fall back to those rows; UUID-less items retain the
    normal overlap candidate set. Choose the candidate with the largest
    interval overlap, subject to both sides being at least 90% covered. Source
    names only break equal-overlap ties and are compared after whitespace
    normalization.
    """
    has_uuid = bool(item.get(uuid_key))
    if has_uuid:
        candidates = conn.execute(
            "SELECT id FROM workouts WHERE hk_uuid = ? ORDER BY id LIMIT 1",
            (item[uuid_key],),
        ).fetchall()
        if candidates:
            return candidates[0]["id"]

    # A UUID-bearing item may be from a newer ingest than the legacy workout
    # row it describes. Only legacy rows are eligible for this fallback: a
    # non-NULL UUID that differs from the item's UUID identifies another
    # workout and must remain unmatched.
    legacy_only = " AND hk_uuid IS NULL" if has_uuid else ""

    item_start = datetime.fromisoformat(item["start_utc"])
    item_end = datetime.fromisoformat(item["end_utc"])
    item_duration = (item_end - item_start).total_seconds()
    if item_duration <= 0:
        return None

    candidates = conn.execute(
        "SELECT id, start_utc, end_utc, source FROM workouts "
        "WHERE start_utc < ? AND end_utc > ?" + legacy_only,
        (item["end_utc"], item["start_utc"]),
    ).fetchall()

    item_source = _normalise_source(item.get("source_name"))
    matches = []
    for candidate in candidates:
        workout_start = datetime.fromisoformat(candidate["start_utc"])
        workout_end = datetime.fromisoformat(candidate["end_utc"])
        workout_duration = (workout_end - workout_start).total_seconds()
        if workout_duration <= 0:
            continue
        overlap = (
            min(item_end, workout_end) - max(item_start, workout_start)
        ).total_seconds()
        if (overlap < item_duration * 0.90
                or overlap < workout_duration * 0.90):
            continue
        source_match = bool(
            item_source
            and item_source in _normalise_source(candidate["source"])
        )
        # Largest overlap wins. Source containment is only the tie-break;
        # id makes fully indistinguishable legacy candidates deterministic.
        matches.append((overlap, source_match, -candidate["id"], candidate["id"]))

    return max(matches)[3] if matches else None


def workout_for_window(conn: sqlite3.Connection, start_utc: str, end_utc: str, *,
                       source_name: str | None = None) -> int | None:
    """Return the workout matched to a window by the shared attachment rule.

    The largest interval overlap wins, provided both the window and workout
    are at least 90% covered; source name only breaks equal-overlap ties, and
    ``None`` is returned when no candidate qualifies. This is the same matcher
    used by route and workout-elevation attachment.
    """
    return _workout_parent_id(
        conn,
        {"start_utc": start_utc, "end_utc": end_utc,
         "source_name": source_name},
        uuid_key="workout_hk_uuid",
    )


def _route_parent_id(conn: sqlite3.Connection, route: dict) -> int | None:
    """Find a route's workout parent using the shared attachment rule."""
    return _workout_parent_id(conn, route, uuid_key="workout_hk_uuid")


def attach_workout_elevation(conn: sqlite3.Connection, rows: Iterable[dict]) -> dict[str, int]:
    """Fill missing device elevation totals from the one-time backfill.

    Each entry is matched by UUID or the same overlap rule as routes. The
    per-column COALESCE is intentional: the workout pass is authoritative and
    a backfill entry may never overwrite a value it already supplied.
    """
    seen = matched = updated = unmatched = 0
    for row in rows:
        seen += 1
        parent_id = _workout_parent_id(conn, row, uuid_key="hk_uuid")
        if parent_id is None:
            unmatched += 1
            continue
        matched += 1
        changed = conn.execute(
            "UPDATE workouts SET "
            "elevation_ascended_m = COALESCE(elevation_ascended_m, ?), "
            "elevation_descended_m = COALESCE(elevation_descended_m, ?), "
            "elevation_source = CASE WHEN "
            "(elevation_ascended_m IS NULL AND ? IS NOT NULL) OR "
            "(elevation_descended_m IS NULL AND ? IS NOT NULL) "
            "THEN 'device_metadata' ELSE elevation_source END "
            "WHERE id = ? AND "
            "((elevation_ascended_m IS NULL AND ? IS NOT NULL) OR "
            "(elevation_descended_m IS NULL AND ? IS NOT NULL))",
            (row["elevation_ascended_m"], row["elevation_descended_m"],
             row["elevation_ascended_m"], row["elevation_descended_m"],
             parent_id, row["elevation_ascended_m"],
             row["elevation_descended_m"]),
        ).rowcount
        updated += int(changed > 0)
    return {"seen": seen, "matched": matched, "updated": updated,
            "unmatched": unmatched}


# Bump when a matcher or ingest change can fill context an earlier backfill
# could not (the elevation backfill's WORKOUT_ELEVATION_BACKFILL_GENERATION
# works the same way). Advertised by the receiver's /health so a phone knows
# whether it still owes the server a workout_context pass (consumer #590).
WORKOUT_CONTEXT_BACKFILL_GENERATION = 1


def has_workout_context_columns(conn: sqlite3.Connection) -> bool:
    """Whether this connection's ``workouts`` table has the context columns.

    A read-only connection never migrates (see :func:`init_db`), so a reader of
    a vault that has not been opened for writing since the columns were added
    must be able to ask, and read its rows as "not stated" when they are absent.
    """
    have = {row[1] for row in conn.execute("PRAGMA table_info(workouts)")}
    return {"is_indoor", "fitness_machine"} <= have


def attach_workout_context(conn: sqlite3.Connection,
                           rows: Iterable[dict]) -> dict[str, int]:
    """Fill missing indoor / fitness-machine context from the backfill.

    Each entry is matched exactly as a workout-elevation entry is: by HealthKit
    UUID, then by the shared overlap rule against UUID-less rows. The
    per-column COALESCE is intentional and mirrors
    :func:`attach_workout_elevation`: the workout pass is authoritative, and a
    backfill entry fills only a column that is still NULL. It never overwrites a
    stated value and a NULL in an entry never clears one.
    """
    seen = matched = updated = unmatched = 0
    for row in rows:
        seen += 1
        parent_id = _workout_parent_id(conn, row, uuid_key="hk_uuid")
        if parent_id is None:
            unmatched += 1
            continue
        matched += 1
        changed = conn.execute(
            "UPDATE workouts SET "
            "is_indoor = COALESCE(is_indoor, ?), "
            "fitness_machine = COALESCE(fitness_machine, ?) "
            "WHERE id = ? AND "
            "((is_indoor IS NULL AND ? IS NOT NULL) OR "
            "(fitness_machine IS NULL AND ? IS NOT NULL))",
            (row["is_indoor"], row["fitness_machine"], parent_id,
             row["is_indoor"], row["fitness_machine"]),
        ).rowcount
        updated += int(changed > 0)
    return {"seen": seen, "matched": matched, "updated": updated,
            "unmatched": unmatched}


def insert_workout_routes(conn: sqlite3.Connection, rows: Iterable[dict]) -> int:
    """Upsert packed routes, returning only newly-created route rows."""
    sql = (
        "INSERT INTO workout_routes "
        "(workout_id, hk_route_uuid, start_utc, end_utc, n_points, "
        " workout_hk_uuid, source_name, "
        " start_lat_1dp, start_lon_1dp, encoding, points, ascent_m, descent_m, "
        " method_version) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL) "
        "ON CONFLICT(hk_route_uuid) DO UPDATE SET "
        "workout_id = COALESCE(excluded.workout_id, workout_routes.workout_id), "
        "workout_hk_uuid = excluded.workout_hk_uuid, "
        "source_name = excluded.source_name, "
        "start_utc = excluded.start_utc, end_utc = excluded.end_utc, "
        "n_points = excluded.n_points, start_lat_1dp = excluded.start_lat_1dp, "
        "start_lon_1dp = excluded.start_lon_1dp, encoding = excluded.encoding, "
        "points = excluded.points"
    )
    added = 0
    for route in rows:
        existing = conn.execute(
            "SELECT 1 FROM workout_routes WHERE hk_route_uuid = ?",
            (route["hk_route_uuid"],),
        ).fetchone()
        parent_id = _route_parent_id(conn, route)
        blob = pack_route_points(route["points"])
        conn.execute(sql, (
            parent_id, route["hk_route_uuid"], route["start_utc"],
            route["end_utc"], route["n_points"], route.get("workout_hk_uuid"),
            route["source_name"], route["start_lat_1dp"], route["start_lon_1dp"],
            ROUTE_POINT_ENCODING, blob,
        ))
        if existing is None:
            added += 1
    return added


def attach_unmatched_workout_routes(conn: sqlite3.Connection) -> int:
    """Attach previously unmatched routes after a later workout ingest."""
    attached = 0
    rows = conn.execute(
        "SELECT id, start_utc, end_utc, source_name, workout_hk_uuid "
        "FROM workout_routes WHERE workout_id IS NULL"
    ).fetchall()
    for row in rows:
        parent = _route_parent_id(conn, dict(row))
        if parent is not None:
            attached += conn.execute(
                "UPDATE workout_routes SET workout_id = ? WHERE id = ? "
                "AND workout_id IS NULL", (parent, row["id"])
            ).rowcount
    return attached


# Reconciliation thresholds: how far the device summary may drift from the raw
# samples before the samples win (bpm).
HR_AVG_TOLERANCE = 5.0
HR_MAX_TOLERANCE = 8.0
# ...and how much sample series is needed before it may overrule the summary:
# enough samples, spanning enough of the workout to be representative of it.
HR_MIN_SAMPLES = 20
HR_MIN_COVERAGE = 0.8


def _span_minutes(lo: str, hi: str) -> float:
    try:
        return (datetime.fromisoformat(hi) - datetime.fromisoformat(lo)).total_seconds() / 60.0
    except (TypeError, ValueError):
        return 0.0


def reconcile_workout_heart_rate(
    conn: sqlite3.Connection,
    local_dates=None,
    *,
    since: str | None = None,
    until: str | None = None,
    dry_run: bool = False,
    report=None,
) -> int:
    """Correct workout avg/max HR from the raw heart_rate sample series.

    Device summaries occasionally contradict the samples shipped for the same
    window (HAE, 2026-07-22: 129/134 against samples averaging 152, peak 184 —
    a hard run graded easy). The samples win, but only when they're strong
    evidence: at least HR_MIN_SAMPLES of them, spanning HR_MIN_COVERAGE of the
    workout so a partial series can't misrepresent the whole. A summary that
    merely drifts within the tolerances is left alone as aggregation noise; a
    missing summary is always filled in.

    `local_dates` scopes the pass to those workout local_dates (None = all).
    `since`/`until` bound it by local_date instead, for the history-wide pass
    (see `python -m health_advisor.db --reconcile-hr`). `dry_run` counts what
    would change without writing.
    Returns the number of workouts updated.
    """
    sql = ("SELECT id, local_date, start_utc, end_utc, duration_min, avg_heart_rate, "
           "max_heart_rate FROM workouts")
    where: list[str] = []
    params: list = []
    if local_dates is not None:
        dates = sorted(local_dates)
        if not dates:
            return 0
        where.append(f"local_date IN ({','.join('?' * len(dates))})")
        params += dates
    if since:
        where.append("local_date >= ?")
        params.append(since)
    if until:
        where.append("local_date <= ?")
        params.append(until)
    if where:
        sql += " WHERE " + " AND ".join(where)
    params = tuple(params)
    updated = 0
    for w in conn.execute(sql, params).fetchall():
        s = conn.execute(
            "SELECT COUNT(*) n, AVG(value) a, MAX(value) m, "
            "MIN(start_utc) lo, MAX(start_utc) hi FROM records "
            "WHERE metric = 'heart_rate' AND start_utc BETWEEN ? AND ?",
            (w["start_utc"], w["end_utc"]),
        ).fetchone()
        if s["n"] < HR_MIN_SAMPLES:
            continue
        if _span_minutes(s["lo"], s["hi"]) < HR_MIN_COVERAGE * (w["duration_min"] or 0):
            continue
        if (w["avg_heart_rate"] is not None
                and abs(w["avg_heart_rate"] - s["a"]) <= HR_AVG_TOLERANCE
                and abs((w["max_heart_rate"] or 0) - s["m"]) <= HR_MAX_TOLERANCE):
            continue
        if report is not None:
            report(w, s)
        if not dry_run:
            conn.execute(
                "UPDATE workouts SET avg_heart_rate = ?, max_heart_rate = ? WHERE id = ?",
                (s["a"], s["m"], w["id"]),
            )
        updated += 1
    return updated


def insert_workout_events(conn: sqlite3.Connection, rows: Iterable[dict]) -> int:
    sql = (
        "INSERT OR IGNORE INTO workout_events (workout_key, event_type, start_utc, "
        "end_utc, duration_min, dedupe_key) VALUES (:workout_key, :event_type, "
        ":start_utc, :end_utc, :duration_min, :dedupe_key)"
    )
    before = conn.total_changes
    conn.executemany(sql, rows)
    return conn.total_changes - before


# --------------------------------------------------------------------------- #
# daily_metrics recompute (idempotent upsert from records)
# --------------------------------------------------------------------------- #
def _source_table(source_table: str) -> str:
    """Quote one of our SQL source-table names.

    This is an internal selector, not a SQL fragment supplied by a caller.
    Keeping the validation here makes the two aggregation queries below safe
    when the HealthKit path points them at its connection-local staging table.
    """
    if not source_table or not source_table.replace("_", "").isalnum():
        raise ValueError(f"invalid aggregation source table: {source_table!r}")
    return '"' + source_table.replace('"', '""') + '"'


def _arbitration(
    conn: sqlite3.Connection, metric: str, date: str, *,
    source_table: str = "records",
    arbitration_window: tuple[str, str] | None = None,
    arbitration_window_kind: str = "local_date",
) -> tuple[str, list]:
    """Extra WHERE clause excluding rows another source already accounts for.

    Only cumulative metrics can double-count, so everything else gets an empty
    clause. Three exclusions, all scoped to the data being recomputed (see
    normalize.MIRROR_SOURCES / SAMPLE_CEILING for why each exists):

      * a mirror source loses to the Apple devices from its cutoff date on, and
        wins before it — but only when the other source actually wrote that
        day. A coarse number beats no number.
      * a sample above the metric's ceiling is a whole-day estimate, dropped
        only when normal samples remain to take its place.
      * a post-2026-08-21 workout's lower-priority concurrent device samples
        lose to GymKit indoors or Apple Watch outdoors. This is workout-window
        device priority, not a new whole-day mirror source.
    """
    from . import normalize as nz
    source = _source_table(source_table)

    if nz.agg_for(metric) != "sum":
        return "", []

    clause, params = "", []
    sources = [r[0] for r in conn.execute(
        f"SELECT DISTINCT source FROM {source} WHERE metric = ? AND local_date = ?",
        (metric, date),
    )]
    mirrors = [s for s in sources if nz.is_mirror_source(s)]
    others = [s for s in sources if not nz.is_mirror_source(s)]
    if mirrors and others:
        losers = mirrors if date >= nz.mirror_loses_from(mirrors[0]) else others
        clause += f" AND source NOT IN ({','.join('?' * len(losers))})"
        params += losers

    workout_clause, workout_params = _workout_arbitration(
        conn, metric, date=date, source_table=source_table,
        arbitration_window=arbitration_window,
        arbitration_window_kind=arbitration_window_kind)
    clause += workout_clause
    params += workout_params

    ceiling = nz.SAMPLE_CEILING.get(metric)
    if ceiling is not None:
        has_normal = conn.execute(
            f"SELECT 1 FROM {source} WHERE metric = ? AND local_date = ? "
            "AND value <= ? LIMIT 1", (metric, date, ceiling),
        ).fetchone()
        if has_normal:
            clause += " AND value <= ?"
            params.append(ceiling)
    return clause, params


def _workout_source_labels(
    conn: sqlite3.Connection, *, source_table: str, date: str | None,
    arbitration_window: tuple[str, str] | None,
    arbitration_window_kind: str,
    scoped,
) -> dict[str, list[str]]:
    """Resolve the relevant raw source labels in the caller's window."""
    from . import normalize as nz

    source = _source_table(source_table)
    scope, scope_args = scoped(source)
    date_clause = ""
    date_args: list[str] = []
    if arbitration_window is None and date is not None:
        date_clause = f" AND {source}.local_date = ?"
        date_args.append(date)
    rows = conn.execute(
        f"SELECT DISTINCT source FROM {source} "
        "WHERE metric = ? AND local_date >= ?"
        f"{date_clause}{scope}",
        ("distance_walking_running", workout_source_arbitration_cutoff(conn),
         *date_args, *scope_args),
    ).fetchall()
    labels = {role: [] for role in ("watch", "iphone", "gymkit")}
    for row in rows:
        raw = row[0]
        normalized = " ".join((raw or "").replace("\xa0", " ").split())
        if not normalized or "|" in normalized:
            raise ValueError(
                "distance arbitration refuses post-cutoff source label "
                f"{raw!r}: pipe-joined and empty labels have no device "
                "identity")
        role = nz.workout_source_role(raw)
        if role in labels:
            labels[role].append(raw)
    for role in labels:
        labels[role].sort(key=lambda value: (value is not None, value or ""))
    return labels


def _workout_role_ctes(
    labels: dict[str, list[str]],
    arbitration_window: tuple[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Build one-bind-per-label SQL sets shared by all arbitration predicates."""
    ctes: list[str] = []
    args: list[str] = []
    for role in ("watch", "iphone", "gymkit"):
        values = labels[role]
        if values:
            ctes.append(
                f"{role}_sources(source) AS "
                f"(VALUES {','.join('( ?)' for _ in values)})")
            args.extend(values)
        else:
            ctes.append(f"{role}_sources(source) AS (SELECT NULL WHERE 0)")
    if arbitration_window is not None:
        ctes.append(
            "arbitration_window(start_value, end_value) AS "
            "(VALUES (?, ?))")
        args.extend(arbitration_window)
    return ", ".join(ctes), args


def _workout_arbitration(
    conn: sqlite3.Connection, metric: str, *, date: str | None = None,
    source_table: str = "records",
    arbitration_window: tuple[str, str] | None = None,
    arbitration_window_kind: str = "utc",
) -> tuple[str, list]:
    """Filter lower-priority device samples in the requested read window.

    Distinct post-cutoff source labels are classified in Python on every call.
    Their raw spellings are then bound once in role-specific SQL sets. The
    correlated filter remains a ``NOT EXISTS`` so it never binds one value per
    losing sample and is valid on raw sqlite connections without custom
    functions.
    """
    query, params = _workout_arbitration_query(
        conn, metric, date=date, source_table=source_table,
        arbitration_window=arbitration_window,
        arbitration_window_kind=arbitration_window_kind)
    if not query:
        return "", []
    return " AND NOT EXISTS (" + query + ")", params


# `AS MATERIALIZED` (SQLite >= 3.35) makes an uncorrelated CTE inside a
# correlated subquery run once per statement rather than be flattened into
# the per-row subquery. Older libraries reject the keyword, so they get the
# plain form: the result is identical, only the cost bound is not promised
# there (downstream #734).
_MATERIALIZED = "MATERIALIZED " if sqlite3.sqlite_version_info >= (3, 35, 0) else ""


def _workout_arbitration_query(
    conn: sqlite3.Connection, metric: str, *, date: str | None = None,
    source_table: str = "records",
    arbitration_window: tuple[str, str] | None = None,
    arbitration_window_kind: str = "utc",
) -> tuple[str, list]:
    """Build the shared loser subquery used by both arbitration directions."""
    from . import normalize as nz

    if metric != "distance_walking_running":
        return "", []
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'workouts'"
    ).fetchone() is None:
        return "", []
    if arbitration_window is not None:
        if len(arbitration_window) != 2:
            raise ValueError("arbitration_window must be (start, end)")
    if arbitration_window_kind not in ("utc", "local_date"):
        raise ValueError("arbitration_window_kind must be 'utc' or 'local_date'")
    if arbitration_window is not None:
        start, end = arbitration_window
        if (arbitration_window_kind == "utc" and start >= end) or \
                (arbitration_window_kind == "local_date" and start > end):
            relation = "start < end" if arbitration_window_kind == "utc" \
                else "start <= end"
            raise ValueError(f"arbitration_window must have {relation}")
    source = _source_table(source_table)

    def query_scoped(alias: str) -> tuple[str, list]:
        """Return the caller's read-window predicate for one SQL alias."""
        if arbitration_window is None:
            return "", []
        start, end = arbitration_window
        if arbitration_window_kind == "local_date":
            return f" AND {alias}.local_date >= ? AND {alias}.local_date <= ?", [start, end]
        return f" AND {alias}.start_utc >= ? AND {alias}.start_utc < ?", [start, end]

    def scoped(alias: str) -> tuple[str, list]:
        """Use the one shared caller-window bind set in the returned clause."""
        if arbitration_window is None:
            return "", []
        if arbitration_window_kind == "local_date":
            return (
                f" AND {alias}.local_date >= "
                "(SELECT start_value FROM arbitration_window)"
                f" AND {alias}.local_date <= "
                "(SELECT end_value FROM arbitration_window)", []
            )
        return (
            f" AND {alias}.start_utc >= "
            "(SELECT start_value FROM arbitration_window)"
            f" AND {alias}.start_utc < "
            "(SELECT end_value FROM arbitration_window)", []
        )

    def workout_scoped(alias: str) -> tuple[str, list]:
        """Bound workout candidates with the indexed date column first.

        UTC windows can straddle a source's local calendar date. One day on
        either side is therefore only a candidate bound; the exact UTC range
        below remains authoritative. The local-date bound is what prevents a
        query for a short UTC window from walking every post-floor workout via
        the unindexed start_utc predicate.
        """
        if arbitration_window is None or arbitration_window_kind == "local_date":
            return scoped(alias)
        start, end = arbitration_window
        start_day = (datetime.fromisoformat(start.replace("Z", "+00:00")).date()
                     - timedelta(days=1)).isoformat()
        end_day = (datetime.fromisoformat(end.replace("Z", "+00:00")).date()
                   + timedelta(days=1)).isoformat()
        return (
            f" AND {alias}.local_date >= ?"
            f" AND {alias}.local_date <= ?"
            + scoped(alias)[0], [start_day, end_day]
        )

    role_labels = _workout_source_labels(
        conn, source_table=source_table, date=date,
        arbitration_window=arbitration_window,
        arbitration_window_kind=arbitration_window_kind,
        scoped=query_scoped,
    )
    role_ctes, role_args = _workout_role_ctes(
        role_labels, arbitration_window=arbitration_window)

    def member(column: str, role: str) -> str:
        return f"{column} IN (SELECT source FROM {role}_sources)"

    cutoff = workout_source_arbitration_cutoff(conn).replace("'", "''")
    day_scope, day_scope_args = scoped("day_winner")
    workout_scope, workout_scope_args = workout_scoped("workout")
    # downstream #734: the per-workout and per-day winner tests used to be
    # EXISTS subqueries CORRELATED to each candidate row, so every distance
    # sample re-walked its whole workout window through idx_records_metric_start
    # (and a role with no labels in scope walked it to the end): O(n^2) in a
    # workout's samples, seconds of write-lock hold for a thousand-record
    # batch on a workout day. Each test depends only on the workout (or the day),
    # never on the candidate row, so it is computed ONCE per workout and per
    # day in uncorrelated MATERIALIZED CTEs, and the per-row work is a lookup
    # in those small sets. The truth value of every predicate is unchanged.
    #
    # In date mode (a ``date`` and no ``arbitration_window``) the clause has
    # always been built for rows of that local_date only -- the source labels
    # above are that date's labels -- so the sets are bounded to that date:
    # winner days to the date, workouts to those overlapping the date's rows.
    date_mode = arbitration_window is None and date is not None
    day_bound, day_bound_args = "", []
    workout_bound, workout_bound_args = "", []
    if date_mode:
        day_bound, day_bound_args = " AND day_winner.local_date = ?", [date]
        workout_bound = (
            " AND workout.end_utc > (SELECT MIN(bound.start_utc || '') "
            f"FROM {source} AS bound "
            "WHERE bound.metric = 'distance_walking_running' "
            "AND bound.local_date = ?)"
            " AND workout.start_utc <= (SELECT MAX(bound.start_utc || '') "
            f"FROM {source} AS bound "
            "WHERE bound.metric = 'distance_walking_running' "
            "AND bound.local_date = ?)")
        # `|| ''` keeps the planner on (metric, local_date): a bare MIN/MAX
        # of start_utc is answered from idx_records_metric_start by walking
        # the metric's whole history until a row of this date turns up.
        workout_bound_args = [date, date]
    winner_window = (
        "winner.metric = 'distance_walking_running' "
        "AND winner.start_utc >= workout.start_utc "
        "AND winner.start_utc < workout.end_utc"
    )

    def has_role(role: str) -> str:
        # A role with no labels in scope can never match (`x IN (empty)` is
        # false); say so as a constant instead of walking the window.
        if not role_labels[role]:
            return "0"
        return (f"EXISTS (SELECT 1 FROM {source} AS winner "
                f"WHERE {winner_window} AND {member('winner.source', role)})")

    materialized = _MATERIALIZED
    watch_days_cte = (
        f"watch_days(local_date) AS {materialized}("
        "SELECT DISTINCT day_winner.local_date "
        f"FROM {source} AS day_winner "
        "WHERE day_winner.metric = 'distance_walking_running' "
        f"AND day_winner.local_date >= '{cutoff}'{day_bound} "
        f"{day_scope} AND {member('day_winner.source', 'watch')})"
    )
    workout_flags_cte = (
        "workout_flags(start_utc, end_utc, has_gymkit, has_watch) AS "
        f"{materialized}(SELECT start_utc, end_utc, has_gymkit, has_watch FROM ("
        "SELECT workout.start_utc AS start_utc, workout.end_utc AS end_utc, "
        f"{has_role('gymkit')} AS has_gymkit, "
        f"{has_role('watch')} AS has_watch "
        "FROM workouts AS workout "
        f"WHERE workout.local_date >= '{cutoff}' "
        f"{workout_scope}{workout_bound}) "
        "WHERE has_gymkit OR has_watch)"
    )
    day_loser = (
        f"({source}.local_date >= '{cutoff}' "
        f"AND {member(f'{source}.source', 'iphone')} "
        f"AND {source}.local_date IN (SELECT local_date FROM watch_days))"
    )
    workout_loser = (
        "EXISTS (SELECT 1 FROM workout_flags AS flags "
        f"WHERE {source}.start_utc >= flags.start_utc "
        f"AND {source}.start_utc < flags.end_utc "
        "AND (("
        f"{member(f'{source}.source', 'iphone')} "
        "AND (flags.has_gymkit OR flags.has_watch)"
        ") OR ("
        f"{member(f'{source}.source', 'watch')} AND flags.has_gymkit"
        ")))"
    )
    return (
        "WITH " + role_ctes + ", " + watch_days_cte + ", "
        + workout_flags_cte + " "
        "SELECT 1 FROM (SELECT 1) AS arbitration WHERE ("
        f"{day_loser} OR {workout_loser})",
        [*role_args, *day_bound_args, *day_scope_args,
         *workout_scope_args, *workout_bound_args],
    )


def arbitrated_pairs(
    conn: sqlite3.Connection, *, source_table: str = "records",
) -> list[tuple[str, str]]:
    """Every (metric, date) whose aggregate cross-source arbitration changes.

    The full rebuild aggregates in one bulk pass for speed; these few thousand
    pairs are then recomputed the careful way.
    """
    from . import normalize as nz
    source_ref = _source_table(source_table)

    pairs: set[tuple[str, str]] = set()
    for source in nz.MIRROR_SOURCES:
        pairs |= {(r["metric"], r["local_date"]) for r in conn.execute(
            f"SELECT DISTINCT metric, local_date FROM {source_ref} WHERE source LIKE ?",
            (f"%{source}%",),
        )}
    for metric, ceiling in nz.SAMPLE_CEILING.items():
        pairs |= {(metric, r["local_date"]) for r in conn.execute(
            f"SELECT DISTINCT local_date FROM {source_ref} WHERE metric = ? AND value > ?",
            (metric, ceiling),
        )}
    query, params = _workout_arbitration_query(
        conn, "distance_walking_running", source_table=source_table,
    )
    if query:
        pairs |= {("distance_walking_running", r["local_date"]) for r in conn.execute(
            f"SELECT DISTINCT local_date FROM {source_ref} "
            "WHERE metric = ? AND EXISTS (" + query + ")",
            ("distance_walking_running", *params),
        )}
    # Whole-day iPhone-vs-Watch arbitration has no workout row to correlate
    # with, so report its changed dates separately. Resolve the same scoped
    # raw labels as _workout_arbitration; the CTE keeps every label bound once.
    if query:
        def unscoped(alias: str) -> tuple[str, list]:
            return "", []

        role_labels = _workout_source_labels(
            conn, source_table=source_table, date=None,
            arbitration_window=None, arbitration_window_kind="local_date",
            scoped=unscoped,
        )
        role_ctes, role_args = _workout_role_ctes(role_labels)
        cutoff = workout_source_arbitration_cutoff(conn).replace("'", "''")
        day_loser = (
            f"{source_ref}.local_date >= '{cutoff}' AND "
            f"{source_ref}.source IN (SELECT source FROM iphone_sources) AND "
            f"EXISTS (SELECT 1 FROM {source_ref} AS day_winner "
            "WHERE day_winner.metric = 'distance_walking_running' "
            f"AND day_winner.local_date = {source_ref}.local_date "
            "AND day_winner.source IN (SELECT source FROM watch_sources))"
        )
        pairs |= {("distance_walking_running", r[0]) for r in conn.execute(
            f"WITH {role_ctes} SELECT DISTINCT local_date FROM {source_ref} "
            "WHERE metric = ? AND " + day_loser,
            (*role_args, "distance_walking_running"),
        )}
    return sorted(p for p in pairs if nz.agg_for(p[0]) == "sum")


# One (metric, month) recount, sargable (downstream #734). The month test is
# still `substr(local_date, 1, 7) = month`, so the rows counted are exactly the
# rows the old query counted; the range in front of it is what lets SQLite seek
# idx_records_metric_localdate instead of walking the metric's whole history.
# Every string that starts with `month` sorts in [month, month with its last
# character incremented) under BINARY collation, so the range never excludes a
# row the substr() test would keep. Measured on a synthetic 13.9M-row vault:
# one heart_rate month recount went from 12.2 s (a scan of every heart_rate row,
# held inside the ingest's write transaction) to 0.01 s.
_MONTH_RECOUNT_WHERE = (
    "metric = ? AND local_date >= ? AND local_date < ? "
    "AND substr(local_date, 1, 7) = ?"
)


def _month_recount_params(metric: str, month: str) -> tuple[str, str, str, str]:
    if not month:  # an empty local_date prefix matches every row
        return (metric, "", "\U0010ffff", month)
    upper = month[:-1] + chr(ord(month[-1]) + 1)
    return (metric, month, upper, month)


def rebuild_metric_source_months(
    conn: sqlite3.Connection,
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    full: bool = False,
) -> int:
    """Rebuild `metric_source_months` from `records`.

    full=True  -> every (metric, month) that has raw samples.
    pairs      -> (metric, local_date) tuples; the months they fall in.

    This is the only surviving consumer of raw `records.source`, and it exists
    so that consumer can stop being raw: under D3 most series' samples never
    reach a vault, and `analysis.instrument_eras` reading `records` directly
    would see no instrument change and report none. A missing boundary is worse
    than a wrong one here — `history.py` refuses to average across a boundary,
    so an unreported one means it averages straight through the watch leaving in
    2022 (F3-2).

    Returns the number of rows written.
    """
    outer = conn.in_transaction
    from . import vault
    through = vault.frozen_through(conn)
    if through is not None:
        written = _rebuild_source_months_frozen(conn, through, pairs=pairs,
                                                full=full)
        if not outer:
            conn.commit()
        return written
    if full:
        conn.execute("DELETE FROM metric_source_months")
        conn.execute(
            "INSERT INTO metric_source_months (metric, month, source, n) "
            "SELECT metric, substr(local_date, 1, 7), COALESCE(source, ''), COUNT(*) "
            "FROM records GROUP BY metric, substr(local_date, 1, 7), COALESCE(source, '')"
        )
        if not outer:
            conn.commit()
        return conn.execute(
            "SELECT COUNT(*) FROM metric_source_months").fetchone()[0]

    if not pairs:
        return 0

    months = sorted({(metric, date[:7]) for metric, date in pairs})
    written = 0
    for metric, month in months:
        # Recount the whole month rather than incrementing: an ingest can
        # re-deliver samples already stored (every write here is idempotent by
        # dedupe_key), and an increment would count those twice.
        conn.execute(
            "DELETE FROM metric_source_months WHERE metric = ? AND month = ?",
            (metric, month),
        )
        cur = conn.execute(
            "INSERT INTO metric_source_months (metric, month, source, n) "
            "SELECT metric, substr(local_date, 1, 7), COALESCE(source, ''), COUNT(*) "
            f"FROM records WHERE {_MONTH_RECOUNT_WHERE} "
            "GROUP BY metric, substr(local_date, 1, 7), COALESCE(source, '')",
            _month_recount_params(metric, month),
        )
        written += cur.rowcount if cur.rowcount > 0 else 0
    if not outer:
        conn.commit()
    return written


def _rebuild_source_months_frozen(
    conn: sqlite3.Connection,
    through: str,
    *,
    pairs: Sequence[tuple[str, str]] | None,
    full: bool,
) -> int:
    """`rebuild_metric_source_months` on a compacted vault (engine #28).

    A (non-allowlisted metric, month) on or before the watermark's month has
    lost some or all of its raw rows, so a recount from `records` would
    shrink or erase provenance the engine cannot rebuild -- a full recompute
    turned `instrument_eras_status` from `ok` into `raw_series_not_in_vault`,
    an answer about the vault that compaction made false. Those months are
    FROZEN: never deleted, and merged rather than recounted -- n becomes
    MAX(stored, recount), and a source seen for the first time is added.

    The watermark's own month is only partly compacted. There MAX is a lower
    bound: samples that arrive for its post-watermark days after the month
    froze are not added to the frozen count. It never loses a source and
    never lowers a count, which is the failure this exists to stop. Every
    other month -- and every allowlisted metric -- is recounted exactly as
    on an uncompacted vault.
    """
    from . import vault
    cutoff = through[:7]
    allow = sorted(vault.VAULT_RAW_SERIES)
    ph = ",".join("?" * len(allow))
    frozen_sql = f"(metric NOT IN ({ph}) AND month <= ?)"
    if full:
        frozen_months = conn.execute(
            "SELECT COUNT(DISTINCT metric || '|' || month) FROM "
            f"metric_source_months WHERE {frozen_sql}", (*allow, cutoff)
        ).fetchone()[0]
        conn.execute(f"DELETE FROM metric_source_months WHERE NOT {frozen_sql}",
                     (*allow, cutoff))
        conn.execute(
            "INSERT INTO metric_source_months (metric, month, source, n) "
            "SELECT metric, substr(local_date, 1, 7), COALESCE(source, ''), COUNT(*) "
            "FROM records WHERE 1 GROUP BY metric, substr(local_date, 1, 7), COALESCE(source, '') "
            "ON CONFLICT(metric, month, source) DO UPDATE SET "
            "n = MAX(metric_source_months.n, excluded.n)")
        log_ingest(conn, "recompute", "frozen", frozen_months, 0,
                   f"caller=rebuild_metric_source_months(full) "
                   f"compacted_through={through} merged={frozen_months} frozen "
                   "(metric, month) pair(s); counts kept, not recounted")
        return conn.execute(
            "SELECT COUNT(*) FROM metric_source_months").fetchone()[0]

    if not pairs:
        return 0
    written = 0
    merged = 0
    for metric, month in sorted({(metric, day[:7]) for metric, day in pairs}):
        frozen = metric not in vault.VAULT_RAW_SERIES and month <= cutoff
        if frozen:
            merged += 1
        else:
            conn.execute(
                "DELETE FROM metric_source_months WHERE metric = ? AND month = ?",
                (metric, month))
        cur = conn.execute(
            "INSERT INTO metric_source_months (metric, month, source, n) "
            "SELECT metric, substr(local_date, 1, 7), COALESCE(source, ''), COUNT(*) "
            f"FROM records WHERE {_MONTH_RECOUNT_WHERE} "
            "GROUP BY metric, substr(local_date, 1, 7), COALESCE(source, '') "
            "ON CONFLICT(metric, month, source) DO UPDATE SET "
            "n = MAX(metric_source_months.n, excluded.n)",
            _month_recount_params(metric, month))
        written += cur.rowcount if cur.rowcount > 0 else 0
    if merged:
        log_ingest(conn, "recompute", "frozen", merged, 0,
                   f"caller=rebuild_metric_source_months "
                   f"compacted_through={through} merged={merged} frozen "
                   "(metric, month) pair(s); counts kept, not recounted")
    return written


def record_backed_series(conn: sqlite3.Connection) -> list[str]:
    """Metrics that actually have sample-level rows in THIS database.

    In the full snapshot that is every ingested metric; in a D3 vault it is the
    six in `vault.VAULT_RAW_SERIES`. Anything that rebuilds a cache from
    `records` has to scope itself to this, or it deletes rows it cannot
    reconstruct.
    """
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT metric FROM records ORDER BY metric")]


def _without_frozen_pairs(
    conn: sqlite3.Connection,
    pairs: Sequence[tuple[str, str]],
    *,
    source_table: str = "records",
    caller: str,
) -> list[tuple[str, str]]:
    """Drop FROZEN pairs from a recompute, and log how many were skipped.

    D3 (consumer #37, engine #28): behind a compaction watermark a
    non-allowlisted series has no raw rows left, so re-aggregating one of its
    days finds `count == 0` and deletes a row the engine can never rebuild --
    an ordinary incremental rebuild on a compacted vault deleted 48% of
    `daily_metrics` that way, and a D19 re-pull stripped a row to its `sum`.
    Such a row is a frozen copy: it is skipped, never deleted or rewritten.

    One exception, because it is not a copy of anything: a pair that holds a
    raw row of an origin D3 does not govern (a check-in mirrored into
    `records`, typed behind the watermark) is rebuilt from those rows, since
    those rows are where the value originates.
    """
    from . import vault
    through = vault.frozen_through(conn)
    if through is None:
        return list(pairs)
    governed = sorted(vault.D3_GOVERNED_ORIGINS)
    has_origin = any(r[1] == "origin" for r in conn.execute(
        f"PRAGMA table_info({source_table})"))
    keep: list[tuple[str, str]] = []
    frozen: list[tuple[str, str]] = []
    for metric, day in pairs:
        if vault.is_frozen(metric, day, through):
            own = None if not has_origin else conn.execute(
                f"SELECT 1 FROM {source_table} WHERE metric = ? AND local_date = ? "
                "AND origin IS NOT NULL AND origin NOT IN ("
                + ",".join("?" * len(governed)) + ") LIMIT 1",
                (metric, day, *governed)).fetchone()
            if own is None:
                frozen.append((metric, day))
                continue
        keep.append((metric, day))
    if frozen:
        frozen = sorted(set(frozen))
        log_ingest(
            conn, "recompute", "frozen", len(frozen), 0,
            f"caller={caller} compacted_through={through} "
            f"skipped={len(frozen)} frozen pair(s), not re-derivable: "
            + ", ".join(f"{m}@{d}" for m, d in frozen[:8])
            + (", ..." if len(frozen) > 8 else ""))
    return keep


def recompute_daily_metrics(
    conn: sqlite3.Connection,
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    full: bool = False,
    source_table: str = "records",
) -> int:
    """Recompute daily_metrics from records, then re-apply Apple's own totals.

    A thin wrapper on purpose (D19 §Q2). `_recompute_core` below is the whole of
    the old body; the one thing this adds is that `apply_consolidated_totals`
    runs after EVERY return path of it, including the two early ones
    (`if not rebuildable: return 0` and `if not pairs: return 0`). Both are
    states in which a consolidated total can be sitting in `hk_daily_totals`
    with a double-counted `daily_metrics` row in front of it, so a call placed
    at the end of either branch would miss them.

    The override is a property of "daily_metrics has just been recomputed", not
    of one branch of how it was recomputed — which is also why it cannot be an
    event that happens once at ingest: `_healthkit_ingest` recomputes
    (step_count, day) on every batch carrying a raw step sample, so a value
    written once would be rebuilt into the double-count by the next sync.

    NOT a rebuild's override, though: `build_vault` never calls this function at
    all, so a rebuild has to call `apply_consolidated_totals` itself (D19 §Q3).
    """
    written = _recompute_core(conn, pairs=pairs, full=full,
                              source_table=source_table)
    # `pairs=None` when full, because a full rebuild relabels every series it
    # touched. An empty `pairs` sequence means "no restriction was stated", the
    # same reading `_recompute_core`'s own `if not pairs` takes of it — D19's
    # test 12c calls recompute_daily_metrics(pairs=[]) and requires the override
    # to have run.
    apply_consolidated_totals(conn, pairs=None if full else pairs)
    # #696 E3: fill-only, after the consolidated override, so a day with a raw
    # sample (count > 0) keeps the records-derived row it was just given.
    apply_daily_stats(conn, pairs=None if full else pairs)
    return written


def _recompute_core(
    conn: sqlite3.Connection,
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    full: bool = False,
    source_table: str = "records",
) -> int:
    """Recompute daily_metrics from one connection-local source table.

    Call `recompute_daily_metrics` instead unless you are it: this half knows
    nothing about Apple's consolidated totals, so on its own it leaves a
    double-counted `sum` behind wherever one exists.

    full=True  -> rebuild every series that HAS raw records (used after a
                  backfill). In a declared vault this is limited to the
                  allowlist, whose raw history is complete; series without raw
                  rows keep the daily aggregates they already have.
    pairs      -> only recompute these (metric, local_date) tuples (incremental).
    Returns the number of (metric, date) aggregate rows written.

    **`full` does not mean "the whole table".** It used to: `DELETE FROM
    daily_metrics` followed by a rebuild from `records`. That is safe only where
    `records` holds every series, which is true of the full snapshot and false
    of a D3 vault — there, `records` carries the complete allowlist plus a
    transient tail while `daily_metrics` carries about a hundred series. The
    old form deleted aggregates it could not reconstruct. Everything else would
    have come back as "no data", which is the one answer this project is not
    allowed to give when it means "not in this vault". So the rebuild is scoped
    to the series it can actually reconstruct, and it records in `ingest_log`
    which those were.
    """
    source = _source_table(source_table)
    if full:
        from . import vault

        scope = ""
        scope_params: list[str] = []
        if vault.is_vault(conn):
            allowed = sorted(vault.VAULT_RAW_SERIES)
            scope = " WHERE metric IN (" + ",".join("?" * len(allowed)) + ")"
            scope_params = allowed
        rebuildable = [r[0] for r in conn.execute(
            f"SELECT DISTINCT metric FROM {source}{scope} ORDER BY metric",
            scope_params,
        )]
        if not rebuildable:
            log_ingest(conn, "recompute", "rebuild", 0, 0,
                       "no raw records: nothing rebuilt, daily_metrics left intact")
            return 0
        placeholders = ",".join("?" * len(rebuildable))
        untouched = [r[0] for r in conn.execute(
            f"SELECT DISTINCT metric FROM daily_metrics "
            f"WHERE metric NOT IN ({placeholders}) ORDER BY metric", rebuildable)]
        conn.execute(
            f"DELETE FROM daily_metrics WHERE metric IN ({placeholders})",
            rebuildable)
        # Same scope as the DELETE above (`rebuildable`/`placeholders`), used
        # here too: on a declared vault `source` still carries raw rows for
        # metrics outside the allowlist (a vault that has never been
        # compacted holds them for every metric), and ranking those alongside
        # the rebuildable set re-inserts rows the DELETE never removed, which
        # collides with the UNIQUE(metric, date) index. Scoping the INSERT to
        # the same list the DELETE used keeps the two statements agreeing
        # about which metrics this pass touches; the rest are left exactly as
        # `untouched` (and its log line above) already say they are.
        conn.execute(
            f"""
            INSERT INTO daily_metrics
                (metric, date, count, sum, avg, min, max, last, unit)
            WITH ranked AS (
                SELECT metric, local_date, value, unit,
                       ROW_NUMBER() OVER (
                           PARTITION BY metric, local_date
                           -- start_utc is the sample's observation time. The
                           -- end_utc and id tie-breakers make equal starts
                           -- deterministic without letting an end-time
                           -- ordering disagreement change the primary rule.
                           ORDER BY start_utc DESC, end_utc DESC, id DESC
                       ) AS rn
                FROM {source}
                WHERE metric IN ({placeholders})
            )
            SELECT metric, local_date, COUNT(*), SUM(value), AVG(value),
                   MIN(value), MAX(value), MAX(value) FILTER (WHERE rn = 1),
                   MAX(unit)
            FROM ranked GROUP BY metric, local_date
            """,
            rebuildable,
        )
        # The bulk pass above sums every row; redo the days where more than one
        # source describes the same movement.
        arbitration_pairs = arbitrated_pairs(conn, source_table=source_table)
        if vault.is_vault(conn):
            arbitration_pairs = [pair for pair in arbitration_pairs
                                 if pair[0] in rebuildable]
        # `_recompute_core`, NOT the wrapper: the wrapper applies the
        # consolidated override, and the wrapper that called us will apply it
        # again on the way out. Going through it here would run the override
        # twice per full rebuild. It is idempotent, so that is waste rather than
        # a defect — but do not "simplify" this back to the public name (D19).
        _recompute_core(conn, pairs=arbitration_pairs,
                        source_table=source_table)
        # Provenance travels with the aggregates: instrument_eras reads it, and
        # in a vault it is the only place source information survives.
        rebuild_metric_source_months(conn, full=True)
        written = conn.execute(
            "SELECT COUNT(*) FROM daily_metrics").fetchone()[0]
        # Say what was rebuilt and what was deliberately left alone. A silent
        # partial rebuild is indistinguishable from a complete one until
        # somebody asks a series that was not in scope.
        log_ingest(
            conn, "recompute", "rebuild", written, written,
            f"rebuilt={len(rebuildable)} series from records; "
            f"left_intact={len(untouched)} series with no raw rows here"
            + (" (" + ", ".join(untouched[:12])
               + (", …" if len(untouched) > 12 else "") + ")" if untouched else ""),
        )
        return written

    if not pairs:
        return 0

    written = 0
    source = _source_table(source_table)
    pairs = _without_frozen_pairs(conn, pairs, source_table=source,
                                  caller="recompute_daily_metrics")
    for metric, date in set(pairs):
        clause, extra = _arbitration(conn, metric, date,
                                     source_table=source_table)
        agg = conn.execute(
            f"""
            SELECT COUNT(*) c, SUM(value) s, AVG(value) a, MIN(value) mn,
                   MAX(value) mx, MAX(unit) u,
                    (SELECT value FROM {source}
                    WHERE metric = ? AND local_date = ?{clause}
                    -- Match the full rebuild's total order. id is stable for
                    -- otherwise identical timestamps and values.
                    ORDER BY start_utc DESC, end_utc DESC, id DESC LIMIT 1) AS last
            FROM {source} WHERE metric = ? AND local_date = ?{clause}
            """,
            (metric, date, *extra, metric, date, *extra),
        ).fetchone()
        if agg["c"] == 0:
            conn.execute("DELETE FROM daily_metrics WHERE metric = ? AND date = ?", (metric, date))
            continue
        conn.execute(
            """
            INSERT INTO daily_metrics
                (metric, date, count, sum, avg, min, max, last, unit)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(metric, date) DO UPDATE SET
                count=excluded.count, sum=excluded.sum, avg=excluded.avg,
                min=excluded.min, max=excluded.max, last=excluded.last,
                unit=excluded.unit,
                -- The sum this statement just wrote came from `records`, so the
                -- label has to say so: source_kind describes the provenance of
                -- the sum in the row as it stands, and a stale
                -- 'apple_consolidated' on a records-derived sum is exactly the
                -- quiet lie D19 exists to prevent. recompute_daily_metrics
                -- re-applies the override on the way out, so a pair that still
                -- has a consolidated total gets its label straight back.
                -- (The full branch above needs no equivalent: it DELETEs and
                -- re-INSERTs, so those rows take the column DEFAULT.)
                source_kind='records'
            """,
            (metric, date, agg["c"], agg["s"], agg["a"], agg["mn"], agg["mx"],
             agg["last"], agg["u"]),
        )
        written += 1
    return written


def stored_record_metrics(conn: sqlite3.Connection) -> list[str]:
    """Every distinct `records.metric`, by a loose scan of the metric index.

    One index seek per metric rather than a walk of every row: the receiver
    uses it to turn a HealthKit deletion's lookup by UUID into a SEARCH of
    ``idx_records_metric_hk_uuid`` (metric, hk_uuid) over this exact list,
    instead of a SCAN of that whole index (downstream #734). The list is
    exact, so the rows found are exactly the rows a lookup by UUID alone
    finds.
    """
    return [r[0] for r in conn.execute(
        "WITH RECURSIVE m(metric) AS ("
        "SELECT MIN(metric) FROM records "
        "UNION ALL "
        "SELECT (SELECT MIN(metric) FROM records WHERE metric > m.metric) "
        "FROM m WHERE m.metric IS NOT NULL) "
        "SELECT metric FROM m WHERE metric IS NOT NULL")]


def has_table(conn: sqlite3.Connection, name: str) -> bool:
    """Whether ``name`` exists as a table in this database."""
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,)).fetchone() is not None


def has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    """Whether ``table.column`` exists.

    Reads PRAGMA table_info column 1 by position, so it holds whether or not
    the caller set ``row_factory``.
    """
    return any(row[1] == column
               for row in conn.execute(f"PRAGMA table_info({table})"))


def apply_consolidated_totals(
    conn: sqlite3.Connection,
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
) -> int:
    """Overwrite daily_metrics.sum with Apple's consolidated total (D19, #218).

    This must run after EVERY recompute — including the two that return early —
    not once at ingest: the receiver recomputes (step_count, day) on every batch
    that carries a raw step sample, so a value written once would be rebuilt
    into the double-count by the next sync. It is called from
    `recompute_daily_metrics`' wrapper, outside both branches, for exactly that
    reason. `build_vault` does not call recompute at all and must call this
    directly (D19 §Q3) — that call is step 4's, and is not here yet.

    Only `sum` and `unit` move, and `count` is NEVER synthesised: it stays the
    raw record count, 0 included, because it is one of the three columns
    verify_daily_metrics still compares on these rows. avg/min/max/last stay
    records-derived too. Note what that costs elsewhere: on a consolidated row
    `avg * count != sum`, and analysis._worn_rows must not read `count` as a
    wear-density signal (D19 §Q2).

    `pairs` restricts the update to those (metric, local_date) tuples, and the
    work with it: each pair is one primary-key lookup, so a call naming K pairs
    costs K lookups however many days of totals the vault holds (downstream
    #736). None — and an empty sequence, which states no restriction — means
    every row in `hk_daily_totals`, which is the full application a rebuild or
    a repair needs and an ingest batch never does: the receiver does not call
    recompute at all for a batch that touched no pair. Idempotent: running it
    twice writes the same values.

    Returns the number of daily_metrics rows written. Guarded on the table's
    existence the way `_arbitration` guards on `workouts`, so a database that
    predates D19 still works.
    """
    if not has_table(conn, "hk_daily_totals"):
        return 0
    # `pairs` is looked up one pair at a time rather than bound into an IN
    # list: it is caller-sized (an ingest batch's whole affected set) and
    # SQLite's bind limit differs between the development Mac and the
    # deployment host, so a query that scales its binds passes here and breaks
    # in production. Nor is the table scanned and filtered in Python, as it
    # once was: it grows by a row per metric per day, so a scan made every
    # batch's cost proportional to the vault's history (downstream #736).
    select = "SELECT metric, local_date, value, unit FROM hk_daily_totals"
    if pairs:
        rows = [r for m, d in sorted({(m, d) for m, d in pairs})
                for r in conn.execute(
                    select + " WHERE metric = ? AND local_date = ?",
                    (m, d)).fetchall()]
    else:
        rows = conn.execute(select).fetchall()
    written = 0
    for row in rows:
        metric, day, value, unit = (row["metric"], row["local_date"],
                                    row["value"], row["unit"])
        updated = conn.execute(
            "UPDATE daily_metrics SET sum = ?, unit = ?, "
            "source_kind = 'apple_consolidated' WHERE metric = ? AND date = ?",
            (value, unit, metric, day)).rowcount
        if not updated:
            # A consolidated total for a day with no raw samples at all, which
            # is legitimate. count = 0 is the honest raw record count; the other
            # aggregates have nothing to be derived from and stay NULL.
            conn.execute(
                "INSERT INTO daily_metrics (metric, date, count, sum, avg, min, "
                "max, last, unit, source_kind) "
                "VALUES (?, ?, 0, ?, NULL, NULL, NULL, NULL, ?, "
                "'apple_consolidated')",
                (metric, day, value, unit))
        written += 1
    return written


def apply_daily_stats(conn: sqlite3.Connection, *, pairs=None) -> int:
    """Fill daily_metrics from `hk_daily_stats` where no raw samples exist (#696 E3).

    FILL-ONLY, and the rule is the whole point: a (metric, date) whose
    daily_metrics row has count > 0 is records-derived and is never touched. A
    day with no row, or a count = 0 row, takes Apple's statistic in the metric's
    value column (`metrics.value_col`: avg for HRV, last for resting HR), with
    source_kind 'apple_statistics' and derived_version NULL — the stamp exists
    only for `metrics.VERSIONED_DERIVED_METRICS`, and neither metric is one, so
    this row carries what its records-derived sibling and
    `apply_consolidated_totals` carry: no stamp. A later raw sample for the day goes through the
    normal recompute path, which overwrites this row with count >= 1 and
    source_kind 'records'.

    `pairs` restricts the update, with the same reading as apply_consolidated_
    totals: None, and an empty sequence, mean every stored statistic. Returns
    the number of daily_metrics rows written.
    """
    if not has_table(conn, "hk_daily_stats"):
        return 0
    from . import metrics as mx
    select = "SELECT metric, local_date, value, unit FROM hk_daily_stats"
    if pairs:
        # A batch names its days; look those up rather than scanning a decade.
        rows = [r for m, d in sorted(set(pairs)) for r in conn.execute(
            select + " WHERE metric = ? AND local_date = ?", (m, d)).fetchall()]
    else:
        rows = conn.execute(select).fetchall()
    written = 0
    for row in rows:
        metric, day, value, unit = (row["metric"], row["local_date"],
                                    row["value"], row["unit"])
        existing = conn.execute(
            "SELECT count FROM daily_metrics WHERE metric = ? AND date = ?",
            (metric, day)).fetchone()
        if existing is not None and (existing["count"] or 0) > 0:
            continue
        column = mx.value_col(metric)
        values = {"sum": None, "avg": None, "min": None, "max": None,
                  "last": None}
        values[column] = value
        conn.execute(
            "INSERT INTO daily_metrics (metric, date, count, sum, avg, min, "
            "max, last, unit, source_kind, derived_version) "
            "VALUES (?, ?, 0, ?, ?, ?, ?, ?, ?, 'apple_statistics', NULL) "
            "ON CONFLICT(metric, date) DO UPDATE SET count = 0, "
            "sum = excluded.sum, avg = excluded.avg, min = excluded.min, "
            "max = excluded.max, last = excluded.last, unit = excluded.unit, "
            "source_kind = 'apple_statistics', "
            "derived_version = NULL",
            (metric, day, values["sum"], values["avg"], values["min"],
             values["max"], values["last"], unit))
        written += 1
    return written


def daily_total_lag_days(queried_at: str, local_date: str) -> int:
    """Days between a consolidated total's day and the pull that described it.

    `queried_at`'s own local date minus `local_date`. The single definition of
    "lag" for #220: `hk_daily_total_revisions.lag_days` stores it and the
    receiver's re-pull window guard bounds it, so the instrument that chooses N
    and the guard that bounds the re-pull cannot disagree about a day.
    """
    return (datetime.fromisoformat(queried_at[:10]).date()
            - datetime.fromisoformat(local_date).date()).days


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def daily_total_revision_report(conn: sqlite3.Connection) -> dict:
    """How many consolidated days changed on a re-pull, by how much, at what lag.

    The read side of #220 Done-when 1: the settle lag N is chosen from this
    distribution, not assumed. Every accepted write appends a
    `hk_daily_total_revisions` row, so a *re-pull* is a row with a prior value
    (`from_value IS NOT NULL`) and a *change* is a re-pull whose value moved.

    Per metric:

    - `days`: distinct days with any write; `repulls`/`changed_repulls`: counts;
      `days_changed`: distinct days on which any re-pull moved the value.
    - `by_lag`: `{lag_days: {repulls, changed, max_abs_delta, max_rel_delta}}`.
    - `abs_delta`/`rel_delta`: median and max over changed re-pulls. Relative
      delta is `|to - from| / from` and is omitted when `from` is 0.
    - `last_change_lag`: the largest lag at which any value still moved (None
      when nothing moved) — a settle lag at or below it would have frozen a
      value that later changed. `max_observed_lag`: the largest lag re-pulled at
      all, i.e. how far the evidence reaches.

    Read-only; one scan of a table that holds a few rows per metric per day.
    """
    if not has_table(conn, "hk_daily_total_revisions"):
        return {"metrics": {}}
    metrics: dict[str, dict] = {}
    rows = conn.execute(
        "SELECT metric, local_date, from_value, to_value, lag_days "
        "FROM hk_daily_total_revisions ORDER BY metric, local_date, id")
    for metric, day, from_value, to_value, lag in rows:
        m = metrics.setdefault(metric, {
            "_days": set(), "_changed_days": set(), "_abs": [], "_rel": [],
            "repulls": 0, "changed_repulls": 0, "by_lag": {},
            "last_change_lag": None, "max_observed_lag": None})
        m["_days"].add(day)
        if from_value is None:
            continue
        m["repulls"] += 1
        m["max_observed_lag"] = (lag if m["max_observed_lag"] is None
                                 else max(m["max_observed_lag"], lag))
        bucket = m["by_lag"].setdefault(lag, {
            "repulls": 0, "changed": 0, "max_abs_delta": 0.0,
            "max_rel_delta": None})
        bucket["repulls"] += 1
        if to_value == from_value:
            continue
        delta = abs(to_value - from_value)
        rel = delta / from_value if from_value else None
        m["changed_repulls"] += 1
        m["_changed_days"].add(day)
        m["_abs"].append(delta)
        if rel is not None:
            m["_rel"].append(rel)
        m["last_change_lag"] = (lag if m["last_change_lag"] is None
                                else max(m["last_change_lag"], lag))
        bucket["changed"] += 1
        bucket["max_abs_delta"] = max(bucket["max_abs_delta"], delta)
        if rel is not None:
            bucket["max_rel_delta"] = (rel if bucket["max_rel_delta"] is None
                                       else max(bucket["max_rel_delta"], rel))
    report = {}
    for metric, m in metrics.items():
        report[metric] = {
            "days": len(m["_days"]),
            "repulls": m["repulls"],
            "changed_repulls": m["changed_repulls"],
            "days_changed": len(m["_changed_days"]),
            "by_lag": dict(sorted(m["by_lag"].items())),
            "abs_delta": {"median": _median(m["_abs"]),
                          "max": max(m["_abs"], default=None)},
            "rel_delta": {"median": _median(m["_rel"]),
                          "max": max(m["_rel"], default=None)},
            "last_change_lag": m["last_change_lag"],
            "max_observed_lag": m["max_observed_lag"],
        }
    return {"metrics": report}


def insert_daily_totals(
    conn: sqlite3.Connection,
    rows: Iterable[dict],
    *,
    batch_id: str,
) -> int:
    """Write received consolidated daily totals, with their revision history.

    One call writes all three things D19 §Q3 wants in one transaction:
    `hk_daily_totals`, one `hk_daily_total_revisions` row per write, and — on
    the first accepted row for each metric —
    `vault_meta.daily_totals_expected_from:<metric>`, the affirmative
    expectation `verify_daily_metrics`' check 6 reads. INSERT OR IGNORE for
    each key: it records where this deployment started receiving that metric's
    totals and must never move forward on a later pull. Per-metric keys matter
    because the phone may ship only a subset of the three D19 metrics.

    Each row is a dict with `metric`, `local_date`, `value`, `unit`, `interval`,
    `state`, `device_id` and `queried_at`.

    `lag_days` is derived HERE, from `queried_at`'s local date minus
    `local_date`, and is never taken from the phone as a count — a phone with a
    wrong clock then produces a visibly wrong lag rather than a plausible one.

    A revision row is written for every accepted write, including one that does
    not change the value. That is deliberate: N is read off this table as "the
    lag by which values stop changing", and a no-change write at lag k is the
    evidence for it. Duplicate suppression is the `commit_log` preflight's job,
    not this function's.

    Does NOT enforce the settle guard. A settled row is immutable in the storage
    engine (the `hk_daily_totals_settled_immutable` trigger), so an attempt to
    overwrite one raises sqlite3.IntegrityError from here; the receiver filters
    settled days out of a batch before calling this, skipping them with a
    diagnostic rather than failing the batch (#501).
    """
    now = utcnow_iso()
    written = 0
    for row in rows:
        metric, day = row["metric"], row["local_date"]
        state = row["state"]
        prior = conn.execute(
            "SELECT value, state, first_seen_at FROM hk_daily_totals "
            "WHERE metric = ? AND local_date = ?", (metric, day)).fetchone()
        lag_days = daily_total_lag_days(row["queried_at"], day)
        if prior is None:
            conn.execute(
                "INSERT INTO hk_daily_totals (metric, local_date, value, unit, "
                "interval, state, device_id, queried_at, first_seen_at, "
                "settled_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (metric, day, row["value"], row["unit"], row["interval"], state,
                 row["device_id"], row["queried_at"], now,
                 now if state == "settled" else None))
        else:
            conn.execute(
                "UPDATE hk_daily_totals SET value = ?, unit = ?, interval = ?, "
                "state = ?, device_id = ?, queried_at = ?, settled_at = ? "
                "WHERE metric = ? AND local_date = ?",
                (row["value"], row["unit"], row["interval"], state,
                 row["device_id"], row["queried_at"],
                 now if state == "settled" else None, metric, day))
        conn.execute(
            "INSERT INTO hk_daily_total_revisions (metric, local_date, "
            "from_value, to_value, from_state, to_state, lag_days, batch_id, "
            "recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (metric, day, prior["value"] if prior else None, row["value"],
             prior["state"] if prior else None, state, lag_days, batch_id, now))
        conn.execute(
            "INSERT OR IGNORE INTO vault_meta (key, value) VALUES "
            "(?, ?)", (f"daily_totals_expected_from:{metric}", day))
        written += 1
    return written


def write_historical_consolidated_totals(
    conn: sqlite3.Connection,
    rows: Iterable[dict],
    *,
    migration_id: str,
) -> int:
    """Write a batch of historical Apple-consolidated totals as `settled`.

    Consumer #430 (M6), D7/D19 decision brief 20260925 item 2: "settled, but
    only once a migration_id column exists AND each revision row records the
    daily_metrics.sum it overwrote." This is step 1's engine primitive for that
    decision — the history pull, the staging import and `--apply` (build steps
    2-4) are NOT here.

    Each row is a dict shaped like `insert_daily_totals`' rows (`metric`,
    `local_date`, `value`, `unit`, `interval`, `device_id`, `queried_at`) minus
    `state`: a migration writes `settled` directly. There is no provisional
    phase to wait out — the live re-pull window (#220) exists because a fresh
    phone pull can still change in the next few days; a historical pull of a
    day years gone cannot. `migration_id` is required and stamped on every
    hk_daily_totals/hk_daily_total_revisions row this writes; NULL stays
    reserved for an ordinary live pull (schema.sql).

    **Refuses the whole batch if ANY (metric, local_date) already has an
    `hk_daily_totals` row of any kind** (#430 review, defect 1) — an ordinary
    PROVISIONAL row (`migration_id IS NULL`, `state='provisional'`), an
    ordinary settled row, or a previous migration's row. The first draft of
    this function let the UPDATE branch silently take over any of those: a
    provisional row is not trigger-protected at all, and two migrations
    writing the same day meant whichever reverted LAST won, restoring
    `daily_metrics` to a state that was never the true "before" for the other
    migration. There is no partial-overwrite case that is safe to allow here,
    so this never UPDATEs an existing `hk_daily_totals` row — "revert the
    migration (or clear the ordinary row) first, then re-migrate" is the only
    path to redo a batch, including re-running this exact `migration_id`.

    Before writing, this reads each (metric, local_date)'s CURRENT
    `daily_metrics.sum`/`source_kind` and records them on the revision row as
    `prior_sum`/`prior_source_kind` — the one thing a migration id alone cannot
    recover (brief item 2's own reasoning: "a migration id alone can re-run a
    batch, but it cannot restore the old value"). `prior_source_kind IS NULL`
    means no `daily_metrics` row existed for that pair yet (the column is NOT
    NULL on every row that exists), which is what tells
    `revert_historical_migration` to delete the pair rather than restore it.

    Applies the value to `daily_metrics` through `apply_consolidated_totals` —
    the same function the live D19 path uses, not a parallel computation — so
    only `sum`/`unit`/`source_kind` move and a frozen pair (D3, consumer #37)
    is overwritten exactly as it already is for a live re-pull. This is the
    correct behaviour for a migration, not a gap: Apple's consolidated total is
    authoritative even where the raw rows behind the old sum are gone, which is
    the whole reason `prior_sum` exists — to make that overwrite reversible.

    Does NOT touch `vault_meta.daily_totals_expected_from:<metric>` (#430
    review, defect 2). That key records where THIS deployment started
    receiving LIVE totals, and `verify_daily_metrics` check 6 reads it as an
    affirmative expectation: every day from it onward should have a
    consolidated total. A historical migration covers only specific
    multi-source days in the past; writing that key here on a vault that
    never had it would move the marker back years and make check 6 demand a
    total for every single-source day since — see `insert_daily_totals`'s
    docstring, which this deliberately does not replicate.

    Wrapped in one SAVEPOINT (#430 review, defect 4): if any row after the
    first raises, everything this call did — writes and the
    `apply_consolidated_totals` pass — is rolled back, leaving zero partial
    rows regardless of what the caller does with the exception.

    Returns the number of days written. Every check and write scopes by the
    single `migration_id` string or a per-row lookup, never by an IN-list of
    (metric, date) pairs sized to the batch, so the bind count is independent
    of batch size (production's 32,766-bind limit differs from a Mac's; #430
    review note).
    """
    rows = list(rows)
    now = utcnow_iso()

    conn.execute("SAVEPOINT write_historical_consolidated_totals")
    try:
        # Pre-check EVERY pair before writing anything. One SELECT per row —
        # not an IN-list sized to the batch — so this still costs a bind per
        # row rather than per row squared, and stays under the production bind
        # limit regardless of batch size.
        conflicts: list[tuple[str, str]] = []
        for row in rows:
            exists = conn.execute(
                "SELECT 1 FROM hk_daily_totals "
                "WHERE metric = ? AND local_date = ?",
                (row["metric"], row["local_date"])).fetchone()
            if exists is not None:
                conflicts.append((row["metric"], row["local_date"]))
        if conflicts:
            shown = ", ".join(f"{m}@{d}" for m, d in conflicts[:8])
            more = (f", and {len(conflicts) - 8} more"
                    if len(conflicts) > 8 else "")
            raise ValueError(
                f"write_historical_consolidated_totals: {len(conflicts)} "
                f"pair(s) already have an hk_daily_totals row: {shown}{more} "
                "-- revert the migration (or clear the ordinary row) that "
                "holds them first; this never overwrites an existing row")

        written = 0
        pairs: list[tuple[str, str]] = []
        for row in rows:
            metric, day = row["metric"], row["local_date"]
            prior_dm = conn.execute(
                "SELECT sum, source_kind FROM daily_metrics "
                "WHERE metric = ? AND date = ?", (metric, day)).fetchone()
            lag_days = daily_total_lag_days(row["queried_at"], day)
            conn.execute(
                "INSERT INTO hk_daily_totals (metric, local_date, value, unit, "
                "interval, state, device_id, queried_at, first_seen_at, "
                "settled_at, migration_id) "
                "VALUES (?, ?, ?, ?, ?, 'settled', ?, ?, ?, ?, ?)",
                (metric, day, row["value"], row["unit"], row["interval"],
                 row["device_id"], row["queried_at"], now, now, migration_id))
            # from_value/from_state are always NULL: the pre-check above
            # guarantees no hk_daily_totals row existed for this pair before
            # this INSERT.
            conn.execute(
                "INSERT INTO hk_daily_total_revisions (metric, local_date, "
                "from_value, to_value, from_state, to_state, lag_days, "
                "batch_id, recorded_at, migration_id, prior_sum, "
                "prior_source_kind) "
                "VALUES (?, ?, NULL, ?, NULL, 'settled', ?, ?, ?, ?, ?, ?)",
                (metric, day, row["value"], lag_days, migration_id, now,
                 migration_id, prior_dm["sum"] if prior_dm else None,
                 prior_dm["source_kind"] if prior_dm else None))
            pairs.append((metric, day))
            written += 1
        apply_consolidated_totals(conn, pairs=pairs)
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT write_historical_consolidated_totals")
        conn.execute("RELEASE SAVEPOINT write_historical_consolidated_totals")
        raise
    else:
        conn.execute("RELEASE SAVEPOINT write_historical_consolidated_totals")
    return written


def insert_backfill_daily_totals(
    conn: sqlite3.Connection,
    rows: Iterable[dict],
    *,
    batch_id: str,
) -> int:
    """Write backfilled Apple-consolidated SUM totals as `settled` (#696 E2).

    The history-backfill lane's only write. It is `write_historical_consolidated_totals`
    without a migration: each row is INSERTed `settled` with `migration_id` NULL
    (the settled-immutable trigger protects it, exactly as an ordinary settled
    row), and each write leaves one `hk_daily_total_revisions` row with the
    `daily_metrics.sum`/`source_kind` it overwrote recorded in
    `prior_sum`/`prior_source_kind`.

    Deliberately does NOT call `insert_daily_totals`: that writes
    `vault_meta.daily_totals_expected_from:<metric>`, the affirmative expectation
    `verify_daily_metrics` check 6 reads. A backfill covers days long before this
    deployment's first live pull, so writing that key would move the marker back
    years (see `write_historical_consolidated_totals`, #430 review defect 2).

    Refuses the whole call if ANY (metric, local_date) already has an
    `hk_daily_totals` row of any kind; the receiver filters those out first and
    counts them, so reaching this refusal is a caller bug. INSERT only, never an
    UPDATE. Wrapped in one SAVEPOINT so a failure leaves zero partial rows.

    Returns the number of days written.
    """
    rows = list(rows)
    now = utcnow_iso()

    conn.execute("SAVEPOINT insert_backfill_daily_totals")
    try:
        conflicts: list[tuple[str, str]] = []
        for row in rows:
            exists = conn.execute(
                "SELECT 1 FROM hk_daily_totals "
                "WHERE metric = ? AND local_date = ?",
                (row["metric"], row["local_date"])).fetchone()
            if exists is not None:
                conflicts.append((row["metric"], row["local_date"]))
        if conflicts:
            shown = ", ".join(f"{m}@{d}" for m, d in conflicts[:8])
            raise ValueError(
                f"insert_backfill_daily_totals: {len(conflicts)} pair(s) already "
                f"have an hk_daily_totals row: {shown}; this never overwrites")

        written = 0
        pairs: list[tuple[str, str]] = []
        for row in rows:
            metric, day = row["metric"], row["local_date"]
            prior_dm = conn.execute(
                "SELECT sum, source_kind FROM daily_metrics "
                "WHERE metric = ? AND date = ?", (metric, day)).fetchone()
            lag_days = daily_total_lag_days(row["queried_at"], day)
            conn.execute(
                "INSERT INTO hk_daily_totals (metric, local_date, value, unit, "
                "interval, state, device_id, queried_at, first_seen_at, "
                "settled_at, migration_id) "
                "VALUES (?, ?, ?, ?, ?, 'settled', ?, ?, ?, ?, NULL)",
                (metric, day, row["value"], row["unit"], row["interval"],
                 row["device_id"], row["queried_at"], now, now))
            conn.execute(
                "INSERT INTO hk_daily_total_revisions (metric, local_date, "
                "from_value, to_value, from_state, to_state, lag_days, "
                "batch_id, recorded_at, migration_id, prior_sum, "
                "prior_source_kind) "
                "VALUES (?, ?, NULL, ?, NULL, 'settled', ?, ?, ?, NULL, ?, ?)",
                (metric, day, row["value"], lag_days, batch_id, now,
                 prior_dm["sum"] if prior_dm else None,
                 prior_dm["source_kind"] if prior_dm else None))
            pairs.append((metric, day))
            written += 1
        apply_consolidated_totals(conn, pairs=pairs)
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT insert_backfill_daily_totals")
        conn.execute("RELEASE SAVEPOINT insert_backfill_daily_totals")
        raise
    else:
        conn.execute("RELEASE SAVEPOINT insert_backfill_daily_totals")
    return written


def insert_backfill_daily_stats(conn: sqlite3.Connection, rows, *,
                                batch_id: str) -> int:
    """INSERT the accepted history-backfill daily statistics (#696 E3).

    INSERT only, never an UPDATE: the table's triggers refuse both, and a
    statistic already stored is refused here. Refuses the whole call if ANY
    (metric, local_date) already has an hk_daily_stats row (the receiver filters
    those out and counts them, so reaching this is a caller bug). One SAVEPOINT,
    so a failure leaves zero partial rows. Returns the number of rows written.
    """
    rows = list(rows)
    now = utcnow_iso()

    conn.execute("SAVEPOINT insert_backfill_daily_stats")
    try:
        conflicts: list[tuple[str, str]] = []
        for row in rows:
            exists = conn.execute(
                "SELECT 1 FROM hk_daily_stats WHERE metric = ? AND local_date = ?",
                (row["metric"], row["local_date"])).fetchone()
            if exists is not None:
                conflicts.append((row["metric"], row["local_date"]))
        if conflicts:
            shown = ", ".join(f"{m}@{d}" for m, d in conflicts[:8])
            raise ValueError(
                f"insert_backfill_daily_stats: {len(conflicts)} pair(s) already "
                f"have an hk_daily_stats row: {shown}; this never overwrites")
        written = 0
        for row in rows:
            conn.execute(
                "INSERT INTO hk_daily_stats (metric, local_date, value, unit, "
                "statistic, device_id, queried_at, batch_id, first_seen_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (row["metric"], row["local_date"], row["value"], row["unit"],
                 row["statistic"], row["device_id"], row["queried_at"],
                 batch_id, now))
            written += 1
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT insert_backfill_daily_stats")
        conn.execute("RELEASE SAVEPOINT insert_backfill_daily_stats")
        raise
    else:
        conn.execute("RELEASE SAVEPOINT insert_backfill_daily_stats")
    return written


def revert_historical_migration(conn: sqlite3.Connection, migration_id: str) -> dict:
    """Undo one `write_historical_consolidated_totals` batch, in full.

    Consumer #430 (M6). Two things happen, scoped to THIS `migration_id` only:

    1. Every `daily_metrics` row the migration touched is restored from the
       `prior_sum`/`prior_source_kind` its own revision row recorded —
       INCLUDING a frozen pair (D3, consumer #37) with no raw rows left to
       recompute from. That is the entire reason those two columns exist: once
       compaction has removed a non-allowlisted series' raw rows for a day,
       `_without_frozen_pairs` refuses to delete-and-recompute it, so
       delete-and-recompute is not an available undo — restoring the recorded
       prior value is the only one. A revision with `prior_source_kind IS
       NULL` means no `daily_metrics` row existed before the migration wrote
       it, so that pair is DELETEd instead of restored.
    2. The migration's own `hk_daily_totals` and `hk_daily_total_revisions`
       rows are deleted — the visible state and the audit trail this specific
       migration created, not the whole table. `hk_daily_totals_settled_no_
       delete` (schema.sql) permits this because these rows carry a non-NULL
       `migration_id`; an ordinary settled row (`migration_id IS NULL`) still
       refuses, unconditionally.

    Every statement here is scoped by the `migration_id` column directly, never
    by an IN-list of the (metric, date) pairs it covers, so this reverting a
    decade of days costs the same bind count as reverting one (#430 review
    note on the 32,766-bind production limit).

    Wrapped in one SAVEPOINT (#430 review, defect 4), matching
    `write_historical_consolidated_totals`: a mid-loop failure leaves neither
    `daily_metrics` nor `hk_daily_totals`/`hk_daily_total_revisions` partially
    reverted.

    Returns `{"restored": n, "deleted": n}` — daily_metrics rows put back to a
    real prior value vs. removed because none existed before the migration.
    Does nothing, and returns zeros, for an unknown `migration_id` (including
    one that was never applied, or already reverted).
    """
    conn.execute("SAVEPOINT revert_historical_migration")
    try:
        revisions = conn.execute(
            "SELECT metric, local_date, prior_sum, prior_source_kind "
            "FROM hk_daily_total_revisions WHERE migration_id = ?",
            (migration_id,)).fetchall()
        restored = 0
        deleted = 0
        for row in revisions:
            metric, day = row["metric"], row["local_date"]
            if row["prior_source_kind"] is None:
                conn.execute(
                    "DELETE FROM daily_metrics WHERE metric = ? AND date = ?",
                    (metric, day))
                deleted += 1
            else:
                conn.execute(
                    "UPDATE daily_metrics SET sum = ?, source_kind = ? "
                    "WHERE metric = ? AND date = ?",
                    (row["prior_sum"], row["prior_source_kind"], metric, day))
                restored += 1
        conn.execute(
            "DELETE FROM hk_daily_totals WHERE migration_id = ?",
            (migration_id,))
        conn.execute(
            "DELETE FROM hk_daily_total_revisions WHERE migration_id = ?",
            (migration_id,))
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT revert_historical_migration")
        conn.execute("RELEASE SAVEPOINT revert_historical_migration")
        raise
    else:
        conn.execute("RELEASE SAVEPOINT revert_historical_migration")
    return {"restored": restored, "deleted": deleted}


# --------------------------------------------------------------------------- #
# insights + ingest_log
# --------------------------------------------------------------------------- #
def write_insight(conn: sqlite3.Connection, date: str, text: str, tags: str = "") -> int:
    """Replace the canonical insight for a ``(date, tags)`` pair.

    Insight writes are retryable deliveries, not an append-only event log.  The
    schema's ``(date, created_at)`` uniqueness cannot express that rule, so it
    belongs here rather than in each caller's path-specific helper.

    **Transaction-neutral.** This used to be a ``with conn:`` block, which
    commits on exit — inside a caller's larger transaction that silently ended
    it, so the insight landed and everything the caller did afterwards could
    still be rolled back. That is the partial write T-005's commit phase exists
    to make impossible, and no test could have caught it because standalone
    behaviour is identical. A writer that may run inside a commit must leave
    transaction control to whoever opened one.
    """
    outer = conn.in_transaction
    try:
        conn.execute("DELETE FROM insights WHERE date = ? AND tags = ?", (date, tags))
        cur = conn.execute(
            "INSERT INTO insights (date, text, tags, created_at) VALUES (?, ?, ?, ?)",
            (date, text, tags, utcnow_iso()),
        )
    except Exception:
        if not outer:
            conn.rollback()
        raise
    if not outer:
        conn.commit()
    return cur.lastrowid or 0


def write_insight_ctx(ctx, date: str, text: str, tags: str = "") -> int:
    """:func:`write_insight` against a session's vault.

    Takes the context rather than a path so that a read-only session cannot
    write by holding a path it was handed for reading — ``ctx.connect()``
    refuses without the ``write`` capability. Every runner writes through here.
    """
    conn = ctx.connect()
    try:
        init_db(conn)
        return write_insight(conn, date, text, tags=tags)
    finally:
        conn.close()


def log_ingest(
    conn: sqlite3.Connection,
    source: str,
    kind: str,
    rows_seen: int,
    rows_added: int,
    detail: str = "",
) -> None:
    outer = conn.in_transaction
    conn.execute(
        "INSERT INTO ingest_log (source, kind, rows_seen, rows_added, detail, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (source, kind, rows_seen, rows_added, detail, utcnow_iso()),
    )
    # Only commit if we opened the transaction. Committing a caller's
    # transaction from inside a logging helper is how a partial write happens —
    # see write_insight, which was the same bug (T-005).
    if not outer:
        conn.commit()


def log_ingest_diagnostics(conn: sqlite3.Connection,
                           rows: Iterable[dict]) -> int:
    """Persist rejected points for one parsed HealthKit batch.

    The receiver calls this inside its batch transaction, so a failed ingest
    cannot leave a diagnostic row claiming that a point arrived. The unique
    batch/point key also makes a direct retry harmless, including when metric
    is unknown for a malformed point.
    """
    rows = list(rows)
    if not rows:
        return 0
    outer = conn.in_transaction
    now = utcnow_iso()
    values = []
    for row in rows:
        values.append((
            row["batch_id"], row["point_kind"], row["point_index"],
            row.get("metric"), row.get("type_identifier"),
            row.get("local_date"), row.get("source"), row["device_id"],
            row.get("hk_uuid"), row.get("unit"),
            row.get("reason"), row.get("detail", ""), row.get("created_at", now),
        ))
    cur = conn.executemany(
        "INSERT OR IGNORE INTO ingest_diagnostics "
        "(batch_id, point_kind, point_index, metric, type_identifier, "
        "local_date, source, device_id, hk_uuid, unit, reason, detail, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        values,
    )
    if not outer:
        conn.commit()
    return cur.rowcount


# --------------------------------------------------------------------------- #
# Maintenance entry point
# --------------------------------------------------------------------------- #
def _main(argv: Sequence[str] | None = None) -> int:
    """`python -m health_advisor.db --reconcile-hr [--db P] [--since D] [--dry-run]`

    reconcile_workout_heart_rate runs at ingest (#96): the receiver calls it
    after each applied batch, scoped to the local dates that batch touched, and
    the backfill calls it over the range it backfilled. This entry point is for
    everything else — a vault whose history predates both, or any range an
    operator wants to revisit — and `scripts/survey_workout_mutations.py`
    reuses it read-only. This runs the pass over history, with the same
    evidence gates (HR_MIN_SAMPLES / HR_MIN_COVERAGE) deliberately unchanged:
    the point is to reach the rows, not to lower the bar for overruling a
    device summary.
    """
    import argparse

    ap = argparse.ArgumentParser(prog="python -m health_advisor.db")
    ap.add_argument("--reconcile-hr", action="store_true",
                    help="recompute workout avg/max HR from the raw heart_rate series")
    ap.add_argument("--db", required=True, help="path to the vault to reconcile")
    ap.add_argument("--since", help="only workouts with local_date >= this (YYYY-MM-DD)")
    ap.add_argument("--until", help="only workouts with local_date <= this (YYYY-MM-DD)")
    ap.add_argument("--dry-run", action="store_true", help="report, write nothing")
    ap.add_argument("--verbose", action="store_true", help="one line per workout changed")
    args = ap.parse_args(argv)

    if not args.reconcile_hr:
        ap.error("nothing to do: pass --reconcile-hr")

    conn = connect(args.db)
    try:
        def _show(w, s):
            if args.verbose:
                print(f"  {w['local_date']}  id={w['id']:<6} "
                      f"avg {w['avg_heart_rate']} -> {s['a']:.1f}  "
                      f"max {w['max_heart_rate']} -> {s['m']:.0f}  ({s['n']} samples)")

        n = reconcile_workout_heart_rate(
            conn, since=args.since, until=args.until,
            dry_run=args.dry_run, report=_show)
        if args.dry_run:
            print(f"dry run: {n} workouts would be updated (nothing written)")
        else:
            conn.commit()
            log_ingest(conn, "maintenance", "reconcile_hr", 0, n,
                       f"since={args.since} until={args.until} updated={n}")
            print(f"{n} workouts updated")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess in tests
    raise SystemExit(_main())


# --- hand-entered jog minutes (F2-4) ---------------------------------------
#
# This is the only path in the system that can manufacture training volume that
# never happened, so it carries three guards, all of them required:
#   1. a manual value NEVER overwrites a measured one (analysis.impact_volume
#      prefers measured and falls back, and never blends the two — that is the
#      unlabelled-blend defect 19c5edc again);
#   2. every consumer that uses a manual value SAYS SO in its output; and
#   3. every entry ever made is listable, so a wrong one is findable rather
#      than permanent.
MANUAL_JOG_MAX_MINUTES = 300.0


def log_manual_jog(conn, local_date: str, *, jog_minutes: float,
                   source_note: str, why: str) -> None:
    """Record jog minutes for a session the watch could not measure.

    `why` is required and stored. A manual number with no reason attached is
    unauditable six weeks later, which is exactly when someone will be trying
    to work out where 22 minutes came from. Upserts on (local_date,
    source_note): a correction replaces, it does not accumulate.
    """
    minutes = float(jog_minutes)
    if minutes <= 0:
        raise ValueError("jog_minutes must be positive")
    if minutes > MANUAL_JOG_MAX_MINUTES:
        raise ValueError(
            f"jog_minutes={minutes} exceeds {MANUAL_JOG_MAX_MINUTES}; if that "
            "is real, it needs a second pair of eyes rather than a typo path")
    if not (source_note or "").strip():
        raise ValueError("source_note is required (e.g. 'treadmill')")
    if not (why or "").strip():
        raise ValueError("why is required — an unexplained manual entry is "
                         "indistinguishable from a mistake later")
    conn.execute(
        "INSERT INTO manual_jog (local_date, source_note, jog_minutes, why, "
        "entered_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(local_date, source_note) DO UPDATE SET "
        "jog_minutes = excluded.jog_minutes, why = excluded.why, "
        "entered_at = excluded.entered_at",
        (local_date, source_note.strip(), minutes, why.strip(),
         datetime.now(timezone.utc).isoformat(timespec="seconds")))
    conn.commit()


def manual_jog_entries(conn, start: str | None = None,
                       end: str | None = None) -> list[dict]:
    """Every hand-entered jog session, oldest first. Guard 3.

    Returns [] when the table does not exist. impact_volume calls this on every
    read, including against read-only connections to databases that predate the
    migration and against backups — and a missing optional table must not take
    out the number the whole plan is graded on.
    """
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                        "AND name = 'manual_jog'").fetchone():
        return []
    where, args = "", []
    if start:
        where, args = " WHERE local_date >= ?", [start]
        if end:
            where, args = " WHERE local_date BETWEEN ? AND ?", [start, end]
    return [dict(r) for r in conn.execute(
        "SELECT local_date, source_note, jog_minutes, why, entered_at "
        f"FROM manual_jog{where} ORDER BY local_date, source_note", args)]


def manual_jog_by_day(conn, start: str, end: str) -> dict[str, dict]:
    """{local_date: {minutes, note}} over a range, summed across entries."""
    out: dict[str, dict] = {}
    for r in manual_jog_entries(conn, start, end):
        day = out.setdefault(r["local_date"], {"minutes": 0.0, "notes": []})
        day["minutes"] += r["jog_minutes"]
        day["notes"].append(f"{r['source_note']}: {r['why']}")
    return {d: {"minutes": round(v["minutes"], 1), "note": "; ".join(v["notes"])}
            for d, v in out.items()}
