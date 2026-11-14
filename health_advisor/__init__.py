"""Health Advisor engine.

``CAPABILITIES`` names features a consumer may require at startup, so a
consumer installed against an engine without them can say so in one sentence
instead of failing on a missing attribute mid-request. One name per line.

* ``plan_line_drafts``: structured plan lines and the draft slot on the ask
  path (``fact_template.register_plan_lines_source``,
  ``fact_template.register_draft_policy``, ``PLAN_LINE_FIGURE_REASON``,
  ``DRAFT_SUGGESTION_MARK``).
"""

CAPABILITIES = frozenset({
    "plan_line_drafts",
})
