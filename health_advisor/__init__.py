"""Health Advisor engine.

``CAPABILITIES`` is the engine's one list of capability tokens: short, stable
names for what this engine does that an older one does not. It is a sorted
tuple, served on the receiver's ``/health`` (``receiver.CAPABILITIES`` is this
same object) and readable without importing the receiver, so a consumer
installed against an engine without a token it needs can refuse at startup
with one sentence instead of failing on a missing attribute mid-request.
Tokens are only ever added.

* ``dated_block_line``: the block-qualification line can carry an
  effective-dated history, read as of each session's local date
  (``vault.block_qualify_hr_max_history`` and its setter,
  ``vault.BlockLineHistoryInvalid``, ``metrics.block_qualify_hr_max_in_force``,
  ``analysis.session_local_date``, ``analysis.LINE_INVALID``).
* ``history_backfill_slack_day``: the history-backfill lane accepts a daily
  total or statistic exactly ``DAILY_TOTAL_REPULL_WINDOW_DAYS`` before the
  pull (an older server refuses that day), so a client may end its history
  backfill one day later.
* ``history_waiting_hold``: ``/v1/ingest`` takes an optional
  ``history_waiting`` list and keeps the first-history compaction hold while
  it names types still owed (an older server's strict parser refuses the
  unknown field with 400, so a client sends it only when it sees this token).
* ``plan_line_drafts``: the ask path takes host hooks for structured plan
  lines and the draft slot (``fact_template.register_plan_lines_source``,
  ``register_draft_policy``, ``register_structured_line_reader``,
  ``register_draft_vocabulary``); a host registers them only when it sees
  this token, and can say so in one sentence on an older engine.
"""

CAPABILITIES = ("dated_block_line", "history_backfill_slack_day",
                "history_waiting_hold", "plan_line_drafts")
