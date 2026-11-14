"""Health Advisor engine.

``CAPABILITIES`` names features a consumer may require at startup, so a
consumer installed against an engine without them refuses to start with one
sentence instead of failing on a missing attribute mid-request.

* ``dated_block_line``: the block-qualification line can carry an
  effective-dated history, read as of each session's local date
  (``vault.block_qualify_hr_max_history`` and its setter,
  ``vault.BlockLineHistoryInvalid``, ``metrics.block_qualify_hr_max_in_force``,
  ``analysis.session_local_date``, ``analysis.LINE_INVALID``).
"""

CAPABILITIES = frozenset({"dated_block_line"})
