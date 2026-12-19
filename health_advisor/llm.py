"""Robust model runtime for the health_advisor PIPELINE (briefings + deep-dive).
The ONLY module that talks to the model. Five backends, selected by
HA_LLM_BACKEND:

There is no default backend: an unset HA_LLM_BACKEND refuses at start, and
every backend below is chosen by naming it (#99).

- "codex" (explicit opt-in only): GPT via a `codex exec` subprocess (ChatGPT auth). Tool-less
  calls run sandboxed read-only with MCP disabled; the researcher paths run a
  single agentic `codex exec` with the curated health-deepdive MCP server.
- "ollama": the original direct Ollama /api/chat transport (local fallback;
  also what the httpx-level tests exercise).
- "openrouter": an OpenAI-compatible HTTP transport. `complete` is single-shot;
  `tool_loop`/`research_loop` run the same in-process agentic loop the ollama
  backend does, in the OpenAI dialect (tool results keyed by tool_call_id, not
  by tool name). Its reasoning mode is explicitly set by
  `HA_OPENROUTER_REASONING=on|off|low`; an unset or invalid value refuses
  startup. `on`/`off` send OpenRouter's boolean `{"reasoning": {"enabled": …}}`;
  `low` sends its effort form, `{"reasoning": {"effort": "low"}}`, which the
  boolean cannot express. A model whose approved endpoints differ in what they
  accept (Claude Haiku 5.5: no sampling parameters, explicit prompt caching,
  reasoning replayed with tool results) has a request profile in
  OPENROUTER_WIRE_PROFILES; every other model's body is unchanged.
  Added on #128, because the rebuilt host runs neither of the other two
  backends. Naming it opts into the engine's built-in OpenRouter profile: the
  host is openrouter.ai and the provider pin is checked against the reviewed
  per-model table below.
- "openai_compatible": any endpoint serving the OpenAI chat-completions shape —
  a local model server, a LAN box, or a provider's own API (#79). Base URL,
  model and approved hosts come ONLY from the environment
  (`HA_OPENAI_COMPAT_URL`, `HA_OPENAI_COMPAT_MODEL`,
  `HA_OPENAI_COMPAT_APPROVED_HOSTS`, optional key); there is no default for
  any of them, so an unconfigured process refuses. It uses the same
  OpenAI-dialect transport and loops as openrouter but sends only the standard
  request fields — never OpenRouter's `provider` block or `reasoning`.
- "anthropic": Claude on Anthropic's own Messages API, https://api.anthropic.com
  and no other host. THIS HOST RETAINS PROMPTS, so the backend refuses to start
  until `HA_ANTHROPIC_RETENTION_ACKNOWLEDGED=this-host-retains-prompts` says the
  operator knows, and a deployment that serves other people can rule it out with
  `HA_LLM_FORBID_RETAINING_HOSTS=1`. `HA_ANTHROPIC_MODEL`, `HA_ANTHROPIC_EFFORT`
  and `HA_ANTHROPIC_API_KEY_FILE` (a file only, never an environment key) have
  no default. It runs the same in-process loops as openrouter: the history is
  kept in the OpenAI shape the loops read and translated to native
  tool_use/tool_result blocks for each request.

Every error degrades to "" and never raises, so the callers'
grounding/judge/fallback gates always receive a clean string and a slow or down
model can never crash a briefing. Interactive chat is outside this model
transport."""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import httpx
import urllib.parse

from . import claim_contract as _CLAIM_CONTRACT
from . import ledger_lock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Above float noise on a monotonic clock, far below any real overlap.
_ACCOUNTING_TOLERANCE_S = 0.001

@dataclass
class ModelCallAccounting:
    """One answer turn's model-call measurements.

    The transport records only timings and token counts (plus, where the
    provider bills per call, the reported cost).  In particular, no prompt or
    completion text is retained here or in the question log.
    """

    started: float = field(default_factory=time.monotonic)
    calls: list[dict] = field(default_factory=list)
    finished: float | None = None

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def record(self, elapsed_seconds: float, usage: dict | None = None,
               *, finish_reason: str | None = None) -> None:
        usage = usage or {}
        self.calls.append({
            "elapsed_seconds": max(0.0, float(elapsed_seconds)),
            "prompt_tokens": _token_count(usage.get("prompt_tokens")),
            "cached_tokens": _token_count(usage.get("cached_tokens")),
            "cache_write_tokens": _token_count(usage.get("cache_write_tokens")),
            "completion_tokens": _token_count(usage.get("completion_tokens")),
            "reasoning_tokens": _token_count(usage.get("reasoning_tokens")),
            "cost": _usage_cost(usage.get("cost")),
            "finish_reason": (str(finish_reason)
                              if finish_reason is not None else None),
        })

    def snapshot(self, *, require_nonzero: bool = False) -> dict:
        """Publish the turn's accounting, INCLUDING when it does not add up.

        ``python_seconds`` is derived as ``elapsed - call_elapsed``, so
        ``elapsed == python_seconds + call_elapsed`` is an algebraic identity
        whenever the calls fall inside the window -- which is every correct
        turn. A test asserting that identity therefore measures nothing.

        The one thing the arithmetic CAN reveal is ``call_elapsed > elapsed``:
        transport time attributed to a turn that is shorter than the transport.
        Model calls happen inside the window, so that is impossible in correct
        operation, and what produces it is accounting leaking across turns -- a
        contextvar that outlived the turn that set it. Clamping
        ``python_seconds`` to zero absorbs exactly that signal and reports a
        tidy, wrong number, which is indistinguishable from a healthy turn.

        So the clamp stays (a negative duration helps nobody) and the overrun
        is published beside it as ``accounting_anomaly``: ``None`` on a healthy
        turn, a description otherwise. The tolerance is a millisecond, well
        above float noise on a monotonic clock and far below any real overlap.
        """
        if require_nonzero and not self.calls:
            raise RuntimeError("ask model-call accounting recorded zero model calls")
        elapsed = max(0.0, (self.finished if self.finished is not None
                            else time.monotonic()) - self.started)
        call_elapsed = sum(call["elapsed_seconds"] for call in self.calls)
        anomaly = None
        overrun = call_elapsed - elapsed
        if overrun > _ACCOUNTING_TOLERANCE_S:
            anomaly = (f"model-call time {call_elapsed:.6f}s exceeds the turn's "
                       f"{elapsed:.6f}s window by {overrun:.6f}s across "
                       f"{len(self.calls)} call(s)")
            print(f"ask model-call accounting anomaly: {anomaly}", file=sys.stderr)
        return {
            "elapsed_seconds": elapsed,
            "python_seconds": max(0.0, elapsed - call_elapsed),
            "model_call_count": len(self.calls),
            "model_calls": [dict(call) for call in self.calls],
            "accounting_anomaly": anomaly,
        }


_MODEL_CALL_ACCOUNTING: ContextVar[ModelCallAccounting | None] = ContextVar(
    "health_advisor_model_call_accounting", default=None)


@contextmanager
def model_call_accounting():
    """Account model transports for one logical answer turn."""
    accounting = ModelCallAccounting()
    token = _MODEL_CALL_ACCOUNTING.set(accounting)
    try:
        yield accounting
    finally:
        accounting.finished = time.monotonic()
        _MODEL_CALL_ACCOUNTING.reset(token)


def _token_count(value) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _usage_cost(value) -> float | None:
    """A provider's per-call cost figure, or ``None`` when absent/unusable.

    Unlike token counts, an absent cost is not equivalent to a free call, so
    this deliberately does not coerce a missing or malformed value to 0.0.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _record_model_call(elapsed_seconds: float, usage: dict | None = None,
                       *, prompt_tokens: int | None = None,
                       cached_tokens: int | None = None,
                       completion_tokens: int | None = None,
                       reasoning_tokens: int | None = None,
                       finish_reason: str | None = None) -> None:
    """Record one transport call if an answer turn is being measured.

    ``usage`` accepts either OpenRouter's nested usage shape or Ollama's
    ``prompt_eval_count``/``eval_count`` shape.  The record deliberately has
    no model-generated content.
    """
    accounting = _MODEL_CALL_ACCOUNTING.get()
    if accounting is None:
        return
    usage = usage if isinstance(usage, dict) else {}
    if prompt_tokens is not None:
        usage = {**usage, "prompt_tokens": prompt_tokens}
    if cached_tokens is not None:
        usage = {**usage, "cached_tokens": cached_tokens}
    if completion_tokens is not None:
        usage = {**usage, "completion_tokens": completion_tokens}
    if reasoning_tokens is not None:
        usage = {**usage, "reasoning_tokens": reasoning_tokens}
    if "prompt_eval_count" in usage or "eval_count" in usage:
        usage = _usage_tokens(usage, ollama=True)
    else:
        usage = _usage_tokens({"usage": usage})
    accounting.record(elapsed_seconds, usage, finish_reason=finish_reason)


def _usage_tokens(data: dict, *, ollama: bool = False) -> dict:
    """Normalize provider usage without retaining model-generated content.

    OpenRouter's cache figures (#304) live one level down, under
    ``prompt_tokens_details``/``completion_tokens_details``; a flat
    ``cached_tokens``/``cache_write_tokens``/``reasoning_tokens`` on ``usage``
    itself (used by ``_record_model_call``'s override kwargs and by the
    Ollama shape below) is accepted as a fallback. All of these are
    legitimately absent, null, or zero on the wire -- under-cache-threshold
    prompts and cold calls report no cache activity at all -- so every read
    here goes through ``_token_count``, which never raises. ``cost`` is
    OpenRouter-only and NOT a token count, so it is kept separately as a
    float-or-None rather than coerced to 0.
    """
    data = data if isinstance(data, dict) else {}
    usage = data.get("usage") if not ollama else data
    usage = usage if isinstance(usage, dict) else {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    if not isinstance(prompt_details, dict):
        prompt_details = {}
    if not isinstance(completion_details, dict):
        completion_details = {}
    if ollama:
        return {
            "prompt_tokens": _token_count(data.get("prompt_eval_count")),
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "completion_tokens": _token_count(data.get("eval_count")),
            "reasoning_tokens": 0,
            "cost": None,
        }
    return {
        "prompt_tokens": _token_count(usage.get("prompt_tokens")),
        "cached_tokens": _token_count(
            prompt_details.get("cached_tokens", usage.get("cached_tokens"))),
        "cache_write_tokens": _token_count(
            prompt_details.get("cache_write_tokens",
                              usage.get("cache_write_tokens"))),
        "completion_tokens": _token_count(usage.get("completion_tokens")),
        "reasoning_tokens": _token_count(
            completion_details.get("reasoning_tokens",
                                  usage.get("reasoning_tokens"))),
        "cost": _usage_cost(usage.get("cost")),
    }


def _openai_finish_reason(data: dict) -> str | None:
    """Read the provider's per-choice completion reason without retaining text."""
    if not isinstance(data, dict):
        return None
    choices = data.get("choices") or []
    choice = (choices[0] if choices else None) or {}
    return choice.get("finish_reason") if isinstance(choice, dict) else None


@contextmanager
def _measured_model_call():
    """Measure one provider request, including a request that raises."""
    started = time.monotonic()
    usage = {}
    try:
        yield usage
    finally:
        _record_model_call(time.monotonic() - started, usage)

# #99: there is NO default backend. An unset HA_LLM_BACKEND is the empty string,
# which assert_backend_approved() refuses with a message naming the variable and
# the accepted values; a backend that receives health data is chosen by naming
# it, never by absence. `codex` stays available, but only when named.
BACKEND = os.environ.get("HA_LLM_BACKEND", "")
CODEX_MODEL = os.environ.get("HA_CODEX_MODEL", "gpt-5.6-luna")
CODEX_BIN = os.environ.get("HA_CODEX_BIN") or shutil.which("codex")

OLLAMA_URL = os.environ.get("HA_OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("HA_LLM_MODEL", "qwen3.5:9b-q4_K_M")
KEEP_ALIVE = os.environ.get("HA_LLM_KEEP_ALIVE", "10m")  # stay resident across narrate→judge→retry
OPENROUTER_URL = os.environ.get("HA_OPENROUTER_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.environ.get("HA_OPENROUTER_MODEL")
# The plan flow's model, or None to use the daily model. Kept raw and resolved at
# call time by _plan_model(): snapshotting OPENROUTER_MODEL here would freeze the
# plan pair at import while the daily pair can still be reassigned.
PLAN_MODEL = os.environ.get("HA_PLAN_MODEL")

# The wire `max_tokens` bounds COMPLETION tokens, and completion includes
# reasoning. Reasoning is not bounded separately on the wire: its level is the
# one global `HA_OPENROUTER_REASONING` knob (`effort: low` in production), and
# sending a reasoning token budget would replace that measured setting.
# REASONING_HEADROOM_TOKENS is therefore headroom inside the completion cap,
# not an enforced limit, and it must be sized from the ANSWER call's own
# reasoning -- not from tool turns (median 138 reasoning tokens), which is
# where the old 4,200 came from.
#
# Measured 2026-09-23 on the six-question ask battery (n=72, ten-year vault,
# deepseek-v4-flash, reasoning low), after health_advisor#469 began publishing per-workout
# figures and grew the answer prompt from a median ~13k to ~20k tokens:
#   cap 5,820 : 32/72 asks fell back, 26 as `answer truncated`; 44 calls hit
#               `finish_reason=length`, median 81% of the cap spent reasoning
#   cap 12,000: 8/72 fell back (Fisher p < 0.0001), 5 truncated; answer calls
#               that finished: p95 6,949, p99 8,203, max 11,698 completion
#               tokens. Cost per 72 asks $0.905 against $0.919; ask p50
#               57 s against 59 s, p95 121 s against 92 s.
# On a 21-day vault the same pair read 27/72 -> 6/72 fallback, ask p50 46 s
# -> 38 s, asks over 100 s 1/72 -> 2/72.
# The 13 calls still capped at 12,000 are runaway generations (median ~10k
# reasoning), which a larger cap would only make slower.
# ANSWER_MAX_TOKENS is the answer text itself: p95 838, max 1,620 over 592
# calls (engine #56).
ANSWER_MAX_TOKENS = 1620
REASONING_HEADROOM_TOKENS = 10380
ANSWER_COMPLETION_MAX_TOKENS = ANSWER_MAX_TOKENS + REASONING_HEADROOM_TOKENS
# Tool-wired turns were uncapped until #56; they share the envelope. Their
# measured p99 is 4,151, so the cap binds only a runaway turn (the largest
# measured spent 43,001 reasoning tokens and is now stopped at 12,000).
TOOL_LOOP_MAX_TOKENS = ANSWER_COMPLETION_MAX_TOKENS


def _read_openrouter_api_key_file(path: str, *,
                                  variable: str = "HA_OPENROUTER_API_KEY_FILE",
                                  fallback: str = "OPENROUTER_API_KEY",
                                  label: str = "OpenRouter") -> str:
    """Read and validate an explicitly configured key file.

    The defaults are the OpenRouter variables; the openai_compatible backend
    passes its own names so its refusals name the variable actually set.
    """
    try:
        raw = Path(path).read_text()
    except OSError as exc:
        raise RuntimeError(
            f"{variable}={path!r} is set but could not be "
            f"read ({exc}). Refusing to start rather than falling back to "
            f"{fallback}.") from exc

    mode = stat.S_IMODE(os.stat(path).st_mode)
    if mode not in (0o600, 0o400):
        raise RuntimeError(
            f"refusing to start: {path} is mode {mode:o}; D16 requires 600 "
            "or 400. Run chmod 600 on it (host side).")

    key = "".join(raw.split())
    if not key:
        raise RuntimeError(
            f"refusing to start: the {label} key in {path} is empty "
            f"after trimming; refusing to fall back to {fallback}.")
    return key


OPENROUTER_API_KEY_FILE = os.environ.get(
    "HA_OPENROUTER_API_KEY_FILE", "").strip()
_OPENROUTER_API_KEY_ENV = os.environ.get("OPENROUTER_API_KEY")
_OPENROUTER_API_KEY_FILE_VALUE = (
    _read_openrouter_api_key_file(OPENROUTER_API_KEY_FILE)
    if OPENROUTER_API_KEY_FILE else None)
OPENROUTER_API_KEY = (_OPENROUTER_API_KEY_FILE_VALUE
                      if OPENROUTER_API_KEY_FILE
                      else (_OPENROUTER_API_KEY_ENV or ""))
OPENROUTER_API_KEY_SOURCE = (
    "file" if OPENROUTER_API_KEY_FILE else "env")
# Unlike sampling defaults, this changes both cost and model behaviour. It is
# deliberately absent when unstated: assert_backend_approved() refuses an
# OpenRouter process that does not name `on`, `off` or `low` at its entry point.
OPENROUTER_REASONING = os.environ.get("HA_OPENROUTER_REASONING")
# Route control. Not only a speed knob: pinning decides WHICH third party sees
# the health data in a prompt, which is the concern #41 raises about the codex
# path. HA_OPENROUTER_PROVIDERS is an explicit allow-list (fallbacks OFF, so a
# pin cannot silently degrade to whoever else is cheap); HA_OPENROUTER_PROVIDER_SORT
# ("throughput", "price", "latency") only reorders OpenRouter's own routing.
OPENROUTER_PROVIDERS = os.environ.get("HA_OPENROUTER_PROVIDERS", "")
PLAN_PROVIDERS = os.environ.get("HA_PLAN_PROVIDERS")


def _plan_model() -> str | None:
    """HA_PLAN_MODEL, or the daily model when it is unset."""
    return PLAN_MODEL if PLAN_MODEL is not None else OPENROUTER_MODEL


def _plan_providers() -> str:
    """HA_PLAN_PROVIDERS, or the daily pin when it is unset (set-but-empty is refused)."""
    return PLAN_PROVIDERS if PLAN_PROVIDERS is not None else OPENROUTER_PROVIDERS
OPENROUTER_PROVIDER_SORT = os.environ.get("HA_OPENROUTER_PROVIDER_SORT", "")

# The bring-your-own-endpoint backend (#79). Every value is the operator's
# statement at the entry point, and none has a default: an unset URL, model or
# approved-host list refuses in assert_backend_approved(), exactly as an unset
# OpenRouter pin does. In particular the engine ships NO approved host for this
# backend -- not even loopback -- so the host a deployment sends health data to
# is always one its operator wrote down.
OPENAI_COMPATIBLE = "openai_compatible"
OPENAI_COMPAT_URL = os.environ.get("HA_OPENAI_COMPAT_URL")
OPENAI_COMPAT_MODEL = os.environ.get("HA_OPENAI_COMPAT_MODEL")
OPENAI_COMPAT_APPROVED_HOSTS = os.environ.get("HA_OPENAI_COMPAT_APPROVED_HOSTS")
# The key is optional (a local server usually has none). When given, it follows
# the OpenRouter key's rules: a file must be mode 600/400 and non-empty, and a
# file and an env value that disagree refuse rather than pick one.
OPENAI_COMPAT_API_KEY_FILE = os.environ.get(
    "HA_OPENAI_COMPAT_API_KEY_FILE", "").strip()
_OPENAI_COMPAT_API_KEY_ENV = os.environ.get("HA_OPENAI_COMPAT_API_KEY")
_OPENAI_COMPAT_API_KEY_FILE_VALUE = (
    _read_openrouter_api_key_file(
        OPENAI_COMPAT_API_KEY_FILE,
        variable="HA_OPENAI_COMPAT_API_KEY_FILE",
        fallback="HA_OPENAI_COMPAT_API_KEY", label="endpoint")
    if OPENAI_COMPAT_API_KEY_FILE else None)
OPENAI_COMPAT_API_KEY = (_OPENAI_COMPAT_API_KEY_FILE_VALUE
                         if OPENAI_COMPAT_API_KEY_FILE
                         else (_OPENAI_COMPAT_API_KEY_ENV or ""))

# Claude on Anthropic's own API. The host is a constant and not a setting: no
# environment variable (ANTHROPIC_BASE_URL included) can move it. Everything
# else is the operator's statement and has no default.
ANTHROPIC = "anthropic"
ANTHROPIC_URL = "https://api.anthropic.com"
ANTHROPIC_API_VERSION = "2026-10-21"
APPROVED_ANTHROPIC_MODELS = frozenset({"claude-haiku-5-5"})
# `output_config.effort`. xhigh and max are valid on the wire and left out: both
# think far longer than the interactive deadlines here allow.
ANTHROPIC_EFFORTS = ("low", "medium", "high")
ANTHROPIC_MODEL = os.environ.get("HA_ANTHROPIC_MODEL")
ANTHROPIC_EFFORT = os.environ.get("HA_ANTHROPIC_EFFORT")
# The acknowledgement is a sentence, not a switch: `on` or `1` copied from a
# neighbouring setting does not satisfy it.
ANTHROPIC_RETENTION_PHRASE = "this-host-retains-prompts"
ANTHROPIC_RETENTION_ACKNOWLEDGED = os.environ.get(
    "HA_ANTHROPIC_RETENTION_ACKNOWLEDGED")
# A key file only. An `ANTHROPIC_API_KEY` in the environment is never read: it
# is commonly some other tool's key.
ANTHROPIC_API_KEY_FILE = os.environ.get(
    "HA_ANTHROPIC_API_KEY_FILE", "").strip()
ANTHROPIC_API_KEY = (
    _read_openrouter_api_key_file(
        ANTHROPIC_API_KEY_FILE, variable="HA_ANTHROPIC_API_KEY_FILE",
        fallback="any other key", label="Anthropic")
    if ANTHROPIC_API_KEY_FILE else "")
# The Messages API requires `max_tokens`; this is sent when a caller states no
# cap of its own. Thinking counts toward it.
ANTHROPIC_MAX_TOKENS = 16000
# Retries of one request, all inside the caller's own timeout: the API asks for
# backoff on 408, 409, 429 and 5xx (529 is "overloaded"), and there is no second
# provider to fail over to here.
ANTHROPIC_MAX_RETRIES = 2

# The other side of the acknowledgement. A deployment whose users were promised
# zero retention sets HA_LLM_FORBID_RETAINING_HOSTS (any non-empty value), and
# the backends whose host keeps prompts are then refused whatever else is set.
FORBID_RETAINING_HOSTS = os.environ.get(
    "HA_LLM_FORBID_RETAINING_HOSTS", "").strip()
RETAINING_BACKENDS = frozenset({ANTHROPIC, "codex"})

# D15 (2026-08-24 amendment): this is an explicit allow-list for every
# provider-facing entry point. Codex is approved for the solo phase only under
# D17; that approval expires when the first other person's vault exists.
#
# #79: which backend a deployment connects to is the operator's choice.
# `openai_compatible` is the bring-your-own-endpoint backend; being on this list
# admits the NAME only -- its destination, model and hosts are refused until
# the operator states them (assert_backend_approved).
APPROVED_BACKENDS = frozenset({"ollama", "openrouter", OPENAI_COMPATIBLE,
                               "codex", ANTHROPIC})

# THE BUILT-IN OPENROUTER PROFILE (#79). Everything from here to
# OPENROUTER_PROVIDER_TAGS is the policy that `HA_LLM_BACKEND=openrouter`
# opts into: the endpoint host is openrouter.ai, and a provider pin is admitted
# only if every name in it is in the reviewed per-model table below. The
# profile is selected by NAMING that backend and never by absence -- there is no
# default backend, and an openrouter process still refuses without an explicit
# model, pin and reasoning mode. A deployment that wants a different endpoint or
# policy states it through `openai_compatible` instead of editing this table.

# D15 (2026-08-25 amendment, enforced by #104): the approved OpenRouter
# providers per model. This is the ONE place the mapping lives; both the
# entry-point gate and the response-side provider check below read the set for
# the configured model.
#
# Admission criteria (decided 2026-08-26) — a provider may be added only if it
# has **zero data retention and no training on prompts**, and either **similar
# throughput** to the entries here or is **significantly cheaper**. Adding one
# changes *who sees the health data*, which is what D15 is about, so a candidate
# is proposed with evidence of its published terms — never merged because it
# benchmarked well.
#
# This is deliberately NOT a default for HA_OPENROUTER_PROVIDERS. A default
# would supply the pin when it is absent and let an unpinned process look
# approved, which is exactly what #76 exists to prevent. This set only refuses a
# pin that is present and wrong; unset or empty still fails below.
# Admitted 2026-08-28, after verifying zero data retention and no training on
# prompts for both: `together` and `parasail/fp8`. They serve the
# same pinned model and cost the same as coreweave/fp8 ($0.14/$0.28 vs
# $0.13/$0.28 per M tokens), so they clear the "similar throughput or
# significantly cheaper" half of the criteria on price rather than on speed
# (55 and 48 tok/s against CoreWeave's 72).
#
# The reason they were sought is a CAPABILITY gap, measured 2026-08-28 against
# OpenRouter's own endpoint metadata. `coreweave/fp8` does NOT support
# `structured_outputs`, does NOT support `response_format`, and supports
# `tool_choice` only as "auto" — not "required" and not a named function. So
# nothing constrains tool-call arguments at generation time, and the terminal
# submit_answer call cannot be compelled. 24 of 26 measured loop failures were
# malformed submit_answer arguments, with garbage injected mid-JSON
# (`{"sequence":  ript 19, ...}`). Its context window is also 262,144 against
# these two at 1,048,576.
#
# NOTE the tag formats differ and are not interchangeable: Together's endpoint
# tag is bare `together`, Parasail's is `parasail/fp8`. A wrong tag fails
# closed here, which is the intended direction.
#
# ADMITTED 2026-09-05 — `relace/fp4`, on the maintainer's direct reading of the
# provider's terms. This REVERSES the 2026-08-30 decline on its terms half only,
# and that half was declined for absent evidence rather than adverse evidence:
# OpenRouter's provider page stated zero data retention, OpenRouter's docs treat
# retention and training as separate policies, and the privacy policy OpenRouter
# linked for this provider 404'd at the time. The policy has since been read
# directly and both halves confirmed. The earlier note said "do not re-propose
# without terms to quote"; that condition is met by the reading, not by this
# comment, so a session wanting the text should ask rather than re-decline on
# the stale 404.
#
# THE CAPABILITY HALF OF #194's DECLINE STILL STANDS, and it is why membership
# here is not a recommendation to pin. Relace's profile is coreweave/fp8's
# exactly — no `structured_outputs`, no `response_format`, `tool_choice` "auto"
# only — so it cannot compel the terminal submit_answer call, which is the gap
# `together` and `parasail/fp8` were added to close. That profile is the one
# under which 24 of 26 measured loop failures were malformed submit_answer
# arguments.
#
# It is admitted because it is by far the fastest endpoint serving this model
# and the cheapest ($0.065/$0.18 per M, 1,048,576 context): decode measured
# 2026-09-05 at 185.5 tok/s by slope, against `coreweave/fp8` 91.2-110.0,
# `parasail/fp8` 62.5 and `together` 27.9-45.9. It honours `max_tokens`
# exactly (cap 150 -> 150 completion tokens, finish_reason "length") — which
# `wafer/fast` does NOT, returning 7,709 against the same cap while reporting
# "stop", and which is why that faster endpoint is absent from this set.
#
# BEFORE PINNING IT, measure the malformed-submit_answer rate (#308). A retry
# costs 3.2x turn latency (33.9 s against a 10.7 s median), so an endpoint 4x
# faster that fails one turn in eight can be net SLOWER end to end. Decode rate
# is not the objective; end-to-end turn latency including retries is.
# ADMITTED 2026-09-06 — `reka/fp4` ONLY, and it is now the pin. Four shielded
# endpoints were admitted on 2026-09-05 to be measured end to end; three were
# removed the next day when the measurement came back. Membership here is
# permission to receive health data, so an endpoint that cannot serve the
# workload is not neutral to keep — it is surface with no benefit.
#
# REMOVED after measurement — `makora`, `fireworks`, `baseten/fp8`. A six-arm
# ask battery (n=72 each) found they could not carry four concurrent requests,
# which no published throughput figure predicts: `fireworks` returned HTTP 429
# on 91.4% of requests and fell back on 63 of 72 turns, `baseten/fp8` 429'd on
# 52.3% with 25 fallbacks, `makora` on 44.1% with 17. `baseten/fp8` remains
# approved for `z-ai/glm-5.3-flash`, where it was measured separately; the
# per-model split is the point of keying this map by model.
#
# `reka/fp4` was chosen on END-TO-END TURN LATENCY, not decode rate, and the
# deciding number was the tail: zero turns over 60 s in 72, worst case 47.7 s,
# against `together`'s ten over 60 s and a worst case of 1,202.8 s, and
# `coreweave/fp8`'s three over 300 s. Median 16.1 s against `together`'s 25.0,
# p95 37.3 against 104.9. Grounding was identical on both clean arms — 72/72
# narration, zero fallbacks — so nothing was traded for the speed.
#
# It keeps `structured_outputs`, so unlike `coreweave/fp8` and `relace/fp4` it
# gives up nothing `together` was admitted to provide. It is fp4-quantized at
# 262,144 context — ample against measured ask prompts of ~35k tokens, but it
# is a lower-precision endpoint serving a system whose model COPIES figures
# into placeholders. Its grounding held at 72/72 in that battery; re-check
# that, not its speed, after any prompt or fact-template change.
#
# REMOVED 2026-09-13 — `reka/fp4`. Its endpoint stopped listing
# `presence_penalty`, which `_openai_sampling` always sends, and with
# `require_parameters: true` OpenRouter answers 404 "No endpoints found that can
# handle the requested parameters" while the endpoint still serves plain
# requests. A one-entry pin had nowhere to fail over to, so every completion
# returned "". An endpoint admitted here must list every parameter the request
# carries, not only the capability flags.
#
# ADMITTED 2026-09-13 — `nextbit/fp8` for this model (already approved for V4
# Pro), replacing it. Probed on the engine's exact request shape: 200 on a plain
# call, a 150-token cap returned exactly 150 completion tokens, and eight
# requests at four concurrent returned eight 200s (median 3.3 s). It lists
# `presence_penalty` and keeps `structured_outputs`. That is a probe, not the
# six-arm battery: re-check grounding before making it the sole pin.
#
# NOT ADMITTED — `wafer/fast`, despite the highest published throughput
# (159 tps), a full capability profile and 99.89% uptime. It IGNORES
# `max_tokens`: a cap of 150 returned 7,709 completion tokens, 51.4x over,
# reporting finish_reason "stop" rather than "length". The violation reports
# success, so any generation cap would be silently inoperative. Re-test that
# before proposing it.
APPROVED_OPENROUTER_PROVIDERS = {
    "deepseek/deepseek-v4-flash-0731": frozenset({
        "coreweave/fp8", "together", "parasail/fp8", "relace/fp4",
        "nextbit/fp8"}),
    "z-ai/glm-5.3-flash": frozenset({
        "baseten/fp8", "novita/fp8", "together"}),
    "deepseek/deepseek-v4-pro": frozenset({
        "novita/fp8", "fireworks", "deepinfra/fp8", "siliconflow/fp8",
        "baseten/fp4", "nextbit/fp8", "digitalocean", "parasail/fp8",
        "coreweave/fp8", "together"}),
    # ADMITTED 2026-10-24 -- exactly the pin the consumer's #667 benchmark ran.
    # Both endpoints are green-shield on OpenRouter's provider table: no
    # training on prompts and zero data retention. That benchmark measured 53
    # of 63 in-app weekly reviews valid on the first try and a step-6 call p50
    # of 10.7 s, on the engine's unchanged request body (full sampling profile,
    # `require_parameters: true`). Both display names were already mapped in
    # OPENROUTER_PROVIDER_TAGS, so the response check needs no new entry.
    "minimax/minimax-m3.1-flash": frozenset({
        "together", "parasail/fp8"}),
    # ADMITTED 2026-12-02 -- the two endpoints OpenRouter itself lists as zero
    # data retention for this model, and no others. Evidence, read that day
    # from OpenRouter's public pages:
    #   - GET /api/v1/models/anthropic/claude-haiku-5.5/endpoints lists five
    #     endpoints (model `anthropic/claude-haiku-5.5-20261007`), all at the
    #     same price: `google-vertex/global` (provider "Google"),
    #     `amazon-bedrock` ("Amazon Bedrock"), `azure/global` ("Azure"),
    #     `anthropic` ("Anthropic") and `claude-on-aws` ("Claude Platform on
    #     AWS").
    #   - GET /api/v1/endpoints/zdr lists exactly two of them,
    #     `google-vertex/global` and `amazon-bedrock`, each with
    #     `safety_retention: false`.
    #   - OpenRouter's provider-logging page lists Google Vertex and Amazon
    #     Bedrock as zero retention and not training on prompts.
    # Both criteria hold for both, and the price equals every other endpoint's
    # (so the throughput-or-price half is not where any alternative wins).
    #
    # REFUSED, and the reason is recorded so it is not re-proposed on price:
    # `anthropic` and `claude-on-aws` retain prompts for 30 days per that page.
    # `azure/global` is listed as zero retention and no training at the
    # PROVIDER level, but its endpoint for this model is NOT in the ZDR
    # endpoint list; with `zdr: true` OpenRouter would refuse it anyway, and an
    # endpoint the hard filter excludes has no business in the allow-list.
    #
    # The tags are the exact endpoint slugs. OpenRouter's provider-routing docs
    # match a slug by prefix segment: `google-vertex/global` selects only that
    # region's standard endpoint (a bare `google-vertex` would select every
    # Vertex region, including any later one that is not ZDR-listed).
    # `amazon-bedrock` is that endpoint's own slug and has no narrower form.
    #
    # NOT LIKE THE ENTRIES ABOVE ON THE WIRE: neither endpoint lists
    # `temperature`, `top_p` or `presence_penalty`, so under
    # `require_parameters: true` the engine's ordinary sampling profile would
    # find no endpoint (the `reka/fp4` failure above). The model's request
    # profile lives in OPENROUTER_WIRE_PROFILES below. Bedrock also lacks
    # `structured_outputs`; the engine sends neither that nor
    # `response_format`, so both endpoints carry every request it makes.
    "anthropic/claude-haiku-5.5": frozenset({
        "google-vertex/global", "amazon-bedrock"}),
}
# `coreweave/fp8` and `together` are green-shield on OpenRouter's provider table and carry these
# tags on the Flash listing, but were NOT serving V4 Pro when the endpoints
# were resolved on 2026-09-10.

# OpenRouter reports the provider's display name in responses, while the
# request-side pin and D15 allow-list use endpoint tags. Keep this translation
# explicit and exact: an unfamiliar display name is not an approved provider.
OPENROUTER_PROVIDER_TAGS = {
    "DigitalOcean": frozenset({"digitalocean"}),
    "Fireworks": frozenset({"fireworks"}),
    "DeepInfra": frozenset({"deepinfra/fp8"}),
    "SiliconFlow": frozenset({"siliconflow/fp8"}),
    "Novita": frozenset({"novita/fp8"}),
    "BaseTen": frozenset({"baseten/fp8", "baseten/fp4"}),
    "Parasail": frozenset({"parasail/fp8"}),
    "NextBit": frozenset({"nextbit/fp8"}),
    "CoreWeave": frozenset({"coreweave/fp8"}),
    "Together": frozenset({"together"}),
    "Relace": frozenset({"relace/fp4"}),
    # 2026-12-02, for anthropic/claude-haiku-5.5. Every name above equals the
    # provider's `name` in OpenRouter's GET /api/v1/providers, which is also
    # the endpoints API's `provider_name`; for these two that is "Google"
    # (slug `google-vertex`) and "Amazon Bedrock" (slug `amazon-bedrock`).
    # "Google Vertex" is the label OpenRouter's own provider table shows for
    # the same slug, mapped so a response carrying that spelling is not
    # refused; it names no other provider. A display name cannot tell Vertex
    # regions apart, so the region boundary is the request's `only` list and
    # its `zdr: true` filter, not this check.
    "Google": frozenset({"google-vertex/global"}),
    "Google Vertex": frozenset({"google-vertex/global"}),
    "Amazon Bedrock": frozenset({"amazon-bedrock"}),
}

# Per-model request profile on the OpenRouter wire (2026-12-02). A model
# absent from this table gets the engine's ordinary body, byte for byte:
# `_DEFAULT_WIRE_PROFILE` is exactly what every request carried before.
#
#   sampling_keys     which keys of the sampling profile go on the wire. An
#                     approved endpoint must list every parameter the request
#                     carries (`require_parameters: true`), so a model whose
#                     endpoints list none sends none.
#   explicit_cache    add OpenRouter's top-level `cache_control` to multi-turn
#                     tool-loop requests. Anthropic models cache only when
#                     asked (`supports_implicit_caching: false` on every
#                     endpoint); OpenRouter applies the top-level field on
#                     both Vertex and Bedrock. Single-shot calls are left
#                     uncached: a cache write costs 1.25x input and a prompt
#                     sent once is never read back. OpenRouter's ZDR policy
#                     does not count an in-memory prompt cache as retention.
#   replay_reasoning  echo an assistant turn's `reasoning_details` back with
#                     its tool results, unchanged, as OpenRouter's reasoning
#                     docs ask for Claude. A turn whose history is later
#                     edited (elision, compaction) drops the blocks from the
#                     edit on, because a thinking block is valid only while
#                     everything before it is unchanged.
#
# Nothing here touches the `provider` block or the reasoning mode: those stay
# the D15 controls they are for every model.
class _WireProfile(NamedTuple):
    sampling_keys: tuple[str, ...]
    explicit_cache: bool
    replay_reasoning: bool


_DEFAULT_WIRE_PROFILE = _WireProfile(
    sampling_keys=("temperature", "top_p", "presence_penalty"),
    explicit_cache=False, replay_reasoning=False)

OPENROUTER_WIRE_PROFILES = {
    # Claude Haiku 5.5 rejects non-default temperature/top_p, and neither
    # approved endpoint lists any sampling parameter. Its thinking is adaptive
    # and on by default; `reasoning` (the one global knob) still decides it.
    "anthropic/claude-haiku-5.5": _WireProfile(
        sampling_keys=(), explicit_cache=True, replay_reasoning=True),
}


def _openrouter_wire_profile(model: str | None) -> _WireProfile:
    """The request profile for one OpenRouter model (default: unchanged)."""
    return OPENROUTER_WIRE_PROFILES.get(model, _DEFAULT_WIRE_PROFILE)

# D15 (#138): the provider pin says who OpenRouter routes to. It says nothing
# about who receives the request in the first place, and HA_OPENROUTER_URL is an
# env var. Measured 2026-08-26: HA_OPENROUTER_URL='https://not-openrouter.example/v1'
# with an approved provider pin PASSED assert_backend_approved(), so the check
# reported approval for a host D15 never named. This is the same shape #76
# closed for the backend name, on the axis it did not range over.
#
# Keyed by backend, compared on the PARSED HOSTNAME and never by substring:
# 'https://openrouter.ai.attacker.example/' contains "openrouter.ai" and is a
# different host. Loopback is written out rather than assumed, because the
# default being local is not the same as the variable being local.
APPROVED_ENDPOINT_HOSTS = {
    "openrouter": frozenset({"openrouter.ai"}),
    "ollama": frozenset({"127.0.0.1", "::1", "localhost"}),
    ANTHROPIC: frozenset({"api.anthropic.com"}),
}

# Remote endpoints must be TLS. Loopback is exempt: ollama serves plain HTTP on
# 127.0.0.1 by default and there is no network hop to protect.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _endpoint_host(url: str) -> str:
    """The hostname of a configured endpoint, lowercased, brackets stripped."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    return host


def _openai_compat_approved_hosts() -> frozenset[str]:
    """Parse HA_OPENAI_COMPAT_APPROVED_HOSTS, refusing unset, empty or wildcards.

    The list holds bare hostnames or IP literals, compared EXACTLY against the
    parsed host of HA_OPENAI_COMPAT_URL -- never by substring, suffix or
    pattern, so a wildcard or a URL in the list is refused rather than
    interpreted. There is no default: absence is a refusal, never "any host".
    """
    raw = OPENAI_COMPAT_APPROVED_HOSTS
    prefix = (f"LLM backend {OPENAI_COMPATIBLE!r} is not approved under D15: "
              "HA_OPENAI_COMPAT_APPROVED_HOSTS")
    if raw is None:
        raise RuntimeError(
            f"{prefix} is unset; list the endpoint host(s) this deployment "
            "approves to receive health data. There is no default.")
    hosts = []
    for entry in raw.split(","):
        entry = entry.strip().lower()
        if not entry:
            continue
        if entry.startswith("[") and entry.endswith("]"):
            entry = entry[1:-1]
        if any(ch in entry for ch in "*?/@ ") or "://" in entry:
            raise RuntimeError(
                f"{prefix} entry {entry!r} is not a bare hostname; wildcards, "
                "URLs and paths are refused, not interpreted.")
        hosts.append(entry)
    if not hosts:
        raise RuntimeError(
            f"{prefix} is empty; list the endpoint host(s) this deployment "
            "approves to receive health data. There is no default.")
    return frozenset(hosts)


def assert_endpoint_approved(backend: str | None = None) -> None:
    """Refuse an endpoint host D15 does not name, whatever the provider pin says.

    ``HA_CODEX_BIN`` is deliberately NOT covered here and is not exempt either:
    it names a local executable, and D15's question is who *receives* the data,
    which a filesystem path cannot establish — a check that a path exists would
    look like coverage and provide none. Recorded on #138 as its own axis.

    For ``openai_compatible`` the approved set is the operator's
    HA_OPENAI_COMPAT_APPROVED_HOSTS rather than a constant (#79); the host
    comparison, the TLS rule and the loopback exemption are the same code.
    """
    backend = backend or BACKEND
    if backend == OPENAI_COMPATIBLE:
        approved = _openai_compat_approved_hosts()
        url = OPENAI_COMPAT_URL
        if not url:
            raise RuntimeError(
                f"LLM backend {backend!r} is not approved under D15: "
                "HA_OPENAI_COMPAT_URL is unset; set it to the endpoint's base "
                "URL (the part before /chat/completions). There is no "
                "default.")
        remedy = ("Add the host to HA_OPENAI_COMPAT_APPROVED_HOSTS only if "
                  "this deployment approves it to receive health data.")
    else:
        approved = APPROVED_ENDPOINT_HOSTS.get(backend)
        if approved is None:
            return
        url = {"openrouter": OPENROUTER_URL, "ollama": OLLAMA_URL,
               ANTHROPIC: ANTHROPIC_URL}[backend]
        remedy = ("Set the endpoint back to its default, or propose the host "
                  "with its published terms.")
    host = _endpoint_host(url)
    if not host:
        raise RuntimeError(
            f"LLM backend {backend!r} is not approved under D15: its endpoint "
            f"{url!r} has no host.")
    if host not in approved:
        raise RuntimeError(
            f"LLM backend {backend!r} is not approved under D15: endpoint host "
            f"{host!r} is not in the approved set "
            f"({', '.join(sorted(approved))}). {remedy}")
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if host not in _LOOPBACK_HOSTS and scheme != "https":
        raise RuntimeError(
            f"LLM backend {backend!r} is not approved under D15: endpoint "
            f"{url!r} is not https.")


def _pinned_providers(value: str | None = None) -> list[str]:
    """HA_OPENROUTER_PROVIDERS parsed into the order sent to OpenRouter."""
    value = OPENROUTER_PROVIDERS if value is None else value
    return [name.strip() for name in value.split(",") if name.strip()]


def _approved_openrouter_providers(
        model: str | None = None) -> frozenset[str] | None:
    """Return the D15 provider set belonging to the configured model."""
    model = OPENROUTER_MODEL if model is None else model
    return APPROVED_OPENROUTER_PROVIDERS.get(model)


OPENROUTER_REASONING_MODES = ("on", "off", "low")


def _openrouter_reasoning_mode() -> str:
    """Parse the explicitly stated OpenRouter reasoning mode.

    Returns the stated mode itself — ``"on"``, ``"off"`` or ``"low"`` — and not
    a bool: three states do not fit in two, and a bool would have made ``low``
    indistinguishable from ``on`` at every call site that has to decide a
    timeout or a wire field.

    There is intentionally no fallback here. The entry-point guard calls this
    before allowing a provider-facing run, and direct completion calls use the
    same refusal rather than silently selecting the model's own default. Adding
    ``low`` adds a third value a run may STATE; it does not add a default, and
    an unset or misspelled value is refused exactly as before.
    """
    if OPENROUTER_REASONING in OPENROUTER_REASONING_MODES:
        return OPENROUTER_REASONING
    state = "unset" if OPENROUTER_REASONING is None else (
        f"set to invalid value {OPENROUTER_REASONING!r}")
    raise RuntimeError(
        "LLM backend 'openrouter' is not approved under D15: "
        f"HA_OPENROUTER_REASONING is {state}; set it to 'on', 'off' or 'low'."
    )


def _openrouter_reasoning_field(mode: str) -> dict:
    """The ``reasoning`` object one stated mode puts on the wire.

    ``on``/``off`` keep OpenRouter's boolean ``enabled`` form byte-for-byte, so
    every existing run's payload is unchanged. ``low`` is not expressible that
    way: it is an effort level, and OpenRouter reads it from ``effort``.
    """
    if mode == "low":
        return {"effort": "low"}
    return {"enabled": mode == "on"}


def _assert_openrouter_pair(*, model: str | None, providers: str,
                            model_variable: str,
                            providers_variable: str) -> None:
    """Apply the D15 model/provider checks to one configured flow."""
    known_models = ", ".join(sorted(APPROVED_OPENROUTER_PROVIDERS))
    if model is None:
        raise RuntimeError(
            "LLM backend 'openrouter' is not approved under D15: "
            f"{model_variable} is unset; set it to a pinned model "
            f"(known models: {known_models})."
        )
    if model.startswith("~"):
        raise RuntimeError(
            "LLM backend 'openrouter' is not approved under D15: "
            f"{model_variable} {model!r} is a floating model; set a pinned "
            f"model (known models: {known_models})."
        )
    approved_providers = _approved_openrouter_providers(model)
    if approved_providers is None:
        raise RuntimeError(
            "LLM backend 'openrouter' is not approved under D15: "
            f"{model_variable} {model!r} has no approved provider set "
            f"(known models: {known_models})."
        )
    approved = ", ".join(sorted(approved_providers))
    pinned = _pinned_providers(providers)
    if not pinned:
        raise RuntimeError(
            "LLM backend 'openrouter' is not approved under D15: "
            f"model {model!r}: {providers_variable} must be set and "
            f"non-empty (approved: {approved})."
        )
    # Every name has to be approved, not just one of them: fallbacks are off, so
    # the whole list is who may receive the health data.
    unapproved = [name for name in pinned if name not in approved_providers]
    if unapproved:
        raise RuntimeError(
            "LLM backend 'openrouter' is not approved under D15: "
            f"{model_variable}={model!r}, {providers_variable} names "
            f"{', '.join(repr(name) for name in unapproved)}, which D15 does "
            f"not approve (approved: {approved})."
        )


def _assert_openai_compat_configured() -> None:
    """The openai_compatible checks beyond the endpoint host (#79)."""
    if not (OPENAI_COMPAT_MODEL or "").strip():
        raise RuntimeError(
            f"LLM backend {OPENAI_COMPATIBLE!r} is not approved under D15: "
            "HA_OPENAI_COMPAT_MODEL is unset; name the model the endpoint "
            "serves. There is no default.")
    if (_OPENAI_COMPAT_API_KEY_FILE_VALUE is not None
            and _OPENAI_COMPAT_API_KEY_ENV is not None
            and _OPENAI_COMPAT_API_KEY_FILE_VALUE != _OPENAI_COMPAT_API_KEY_ENV):
        raise RuntimeError(
            f"LLM backend {OPENAI_COMPATIBLE!r} is not approved under D15: "
            "HA_OPENAI_COMPAT_API_KEY_FILE and HA_OPENAI_COMPAT_API_KEY are "
            "both set but disagree; remove one or make them identical.")


def _assert_anthropic_configured() -> None:
    """The anthropic checks beyond the endpoint host: every one a refusal."""
    prefix = f"LLM backend {ANTHROPIC!r} is not approved under D15: "

    def state(value) -> str:
        return "unset" if value is None else f"set to {value!r}"

    if ANTHROPIC_RETENTION_ACKNOWLEDGED != ANTHROPIC_RETENTION_PHRASE:
        raise RuntimeError(
            f"{prefix}this host retains prompts, and "
            "HA_ANTHROPIC_RETENTION_ACKNOWLEDGED is "
            f"{state(ANTHROPIC_RETENTION_ACKNOWLEDGED)}. Set it to "
            f"{ANTHROPIC_RETENTION_PHRASE!r} only where everyone whose data "
            "is sent has agreed to that.")
    if ANTHROPIC_MODEL not in APPROVED_ANTHROPIC_MODELS:
        raise RuntimeError(
            f"{prefix}HA_ANTHROPIC_MODEL is {state(ANTHROPIC_MODEL)}; "
            f"approved: {', '.join(sorted(APPROVED_ANTHROPIC_MODELS))}. "
            "There is no default.")
    if ANTHROPIC_EFFORT not in ANTHROPIC_EFFORTS:
        raise RuntimeError(
            f"{prefix}HA_ANTHROPIC_EFFORT is {state(ANTHROPIC_EFFORT)}; set it "
            f"to one of: {', '.join(ANTHROPIC_EFFORTS)}. There is no default.")
    if not ANTHROPIC_API_KEY:
        raise RuntimeError(
            f"{prefix}HA_ANTHROPIC_API_KEY_FILE is unset; name a mode-600 file "
            "holding the key. A key in the environment is not read.")


def _unset_backend_message() -> str:
    """The refusal for a process that never named a backend (#99)."""
    accepted = ", ".join(sorted(APPROVED_BACKENDS))
    return (
        "LLM backend is not set: HA_LLM_BACKEND is unset and there is no "
        f"default. Set HA_LLM_BACKEND to one of: {accepted}. A backend that "
        "receives health data is chosen by naming it, never by absence.")


def assert_backend_approved() -> None:
    """Refuse a provider-facing process whose backend is outside D15's list."""
    if not BACKEND:
        raise RuntimeError(_unset_backend_message())
    if BACKEND not in APPROVED_BACKENDS:
        raise RuntimeError(
            f"LLM backend '{BACKEND}' is not approved under D15."
        )
    if BACKEND == "codex" and not CODEX_BIN:
        raise RuntimeError(
            "LLM backend 'codex' is not approved: no codex executable was "
            "configured or found on PATH; set HA_CODEX_BIN or put codex on "
            "PATH."
        )
    if FORBID_RETAINING_HOSTS and BACKEND in RETAINING_BACKENDS:
        raise RuntimeError(
            f"LLM backend {BACKEND!r} is not approved under D15: its host "
            "retains prompts and this deployment sets "
            "HA_LLM_FORBID_RETAINING_HOSTS.")
    # The destination, not only the name of who is meant to be at it (#138).
    assert_endpoint_approved(BACKEND)
    if BACKEND == ANTHROPIC:
        _assert_anthropic_configured()
        return
    if BACKEND == OPENAI_COMPATIBLE:
        _assert_openai_compat_configured()
        return
    if BACKEND != "openrouter":
        return
    if (_OPENROUTER_API_KEY_FILE_VALUE is not None
            and _OPENROUTER_API_KEY_ENV is not None
            and _OPENROUTER_API_KEY_FILE_VALUE != _OPENROUTER_API_KEY_ENV):
        raise RuntimeError(
            "LLM backend 'openrouter' is not approved under D15: "
            "HA_OPENROUTER_API_KEY_FILE and OPENROUTER_API_KEY are both set "
            "but disagree; remove one or make them identical. Refusing to "
            "start rather than silently choosing different credentials.")
    _assert_openrouter_pair(
        model=OPENROUTER_MODEL,
        providers=OPENROUTER_PROVIDERS,
        model_variable="HA_OPENROUTER_MODEL",
        providers_variable="HA_OPENROUTER_PROVIDERS",
    )
    # A missing plan variable inherits the daily pair, resolved now rather than
    # at import.
    _assert_openrouter_pair(
        model=_plan_model(),
        providers=_plan_providers(),
        model_variable="HA_PLAN_MODEL",
        providers_variable="HA_PLAN_PROVIDERS",
    )
    _openrouter_reasoning_mode()

TIMEOUT_BRIEF = 180       # tool-less, reasoning-OFF call (briefings)
TIMEOUT_THINK = 600       # tool-less, reasoning-ON call (deep-dive planner/compiler/judge)
TIMEOUT_TOOL_TURN = 2400  # per researcher turn (think-ON, tools). The weekly deep dive
                          # is not time-sensitive, so this covers the worst case: a cache
                          # eviction forcing a full reprocess of a compaction-threshold
                          # prompt (~39k tokens ≈ 30 min at this box's ~22 tok/s) + thinking
DEADLINE_TOOL_LOOP = 900  # overall wall-clock for one researcher task

# The scheduled briefing chain can make four tool-less calls (generate, judge,
# regenerate, judge) under systemd's 900 s start limit. Keep the existing
# 180-second per-call ceiling, while deriving the caller-stated bound from the
# chain shape and a 120-second scheduling/serialization reserve:
# 4 calls × 180 s + 120 s overhead = 840 s < 900 s. If the chain length
# changes, this expression changes the bound instead of leaving a guessed
# timeout behind. The min also preserves TIMEOUT_BRIEF's established single-
# call ceiling for other callers.
BRIEFING_SYSTEMD_TIMEOUT = 900
BRIEFING_CHAIN_CALLS = 4
BRIEFING_OVERHEAD = 120
TIMEOUT_BRIEFING = min(
    TIMEOUT_BRIEF,
    (BRIEFING_SYSTEMD_TIMEOUT - BRIEFING_OVERHEAD - 1)
    // BRIEFING_CHAIN_CALLS,
)

# The ASK path is interactive and must not inherit the researcher's bounds.
# Measured 2026-08-28 on together/deepseek-v4-flash-0731: a whole question
# averages 38 s across ~7 tool turns, so ~5 s per turn. TIMEOUT_TOOL_TURN is
# 2400 s -- 480x that -- because it is sized for an unattended weekly deep dive
# on a ~22 tok/s LOCAL box, and `chat.answer_question` was silently inheriting
# it. A stalled request therefore blocked for up to 40 minutes, and
# DEADLINE_TOOL_LOOP could not cut it short because the deadline is only
# checked BETWEEN turns and cannot interrupt an in-flight request.
#
# Measured consequence: five concurrent battery processes hung for ~26 minutes
# with the provider healthy the whole time (a one-line probe returned in 1.4 s).
# Bounds are derived from the measurement, not guessed: 120 s per turn is 24x
# the observed mean turn, and 300 s per question is well above the slowest
# question yet recorded on this provider.
TIMEOUT_ASK_TURN = int(os.environ.get("HA_ASK_TIMEOUT_TURN", "120"))
DEADLINE_ASK_LOOP = int(os.environ.get("HA_ASK_DEADLINE", "300"))
# Soft throughput floor, tokens/sec, applied to OpenRouter's own rolling
# 5-minute p50 for each model+provider. It REORDERS the pinned list toward
# endpoints currently clearing the floor; it never filters, never widens the
# set, and never prevents a request. 0 disables it. See _openrouter_provider.
OPENROUTER_MIN_THROUGHPUT = int(
    os.environ.get("HA_OPENROUTER_MIN_THROUGHPUT", "50"))

# Keep enough stderr to explain a failed scheduled run without allowing a CLI
# diagnostic (which can contain a very large prompt/tool dump) to dominate the
# durable scratchpad trace.
CODEX_STDERR_MAX = 2000
CODEX_FAST_FAILURE_SECONDS = 60

# Sampling profiles override the model's poor Modelfile defaults (temp=1, pp=1.5).
GROUNDED_OPTS = {"temperature": 0.3, "top_p": 0.9, "presence_penalty": 0.0}
JUDGE_OPTS = {"temperature": 0.0, "top_p": 0.9, "presence_penalty": 0.0}
CREATIVE_OPTS = {"temperature": 0.7, "top_p": 0.95}  # deep-dive generative

# Tests set this to an httpx.MockTransport; None = real network transport.
_TRANSPORT: httpx.BaseTransport | None = None

# A single-shot completion has the same string contract as before, including
# the legitimate ``""`` result.  This side channel records whether that empty
# string came from a completed model response or from a backend that could not
# produce one.  ``call_id`` lets callers distinguish a fresh status from a
# status left by an earlier call without clearing the loop status semantics.
#
# The status is PER THREAD, like the loop status below: a caller attributes an
# outcome to its own call by reading it right after ``complete()`` returns, and
# with one process-global dict a call finishing on another thread in between
# replaced it (a timeout read back as a neighbour's success). ``complete()`` is
# synchronous and never hops threads, so the thread that calls it is the thread
# that sets and reads its status. ``call_id`` still comes from one process-wide
# counter under a lock, so it is unique and monotonic across threads.
_COMPLETE_CALL_ID = 0
_COMPLETE_CALL_LOCK = threading.Lock()
_THREAD_COMPLETE_STATUS = threading.local()


def _not_called_complete_status() -> dict:
    return {
        "call_id": 0,
        "outcome": "not_called",
        "backend": None,
        "response_received": None,
        "request_made": False,
        "detail": "",
        "text_length": 0,
    }


def last_complete_status() -> dict:
    """Return the calling thread's most recent single-shot completion status.

    Outcomes include ``success``, ``empty_response``, ``timeout``,
    ``backend_error``, ``no_api_key``, ``not_called``, and
    ``provider_key_refused`` (HTTP 401/402/403 from OpenRouter: the key is
    expired, revoked, or out of credit), and ``rate_limited`` (HTTP 429). Its
    ``detail`` carries the status code only, never a response body. The
    anthropic backend adds ``model_refused`` (the model declined: no text is
    returned) and ``truncated`` (the completion cap cut the answer: the partial
    text IS returned, and ``response_received`` is True).

    The return value of :func:`complete` deliberately stays a string.  A
    non-empty answer has ``outcome == "success"`` and
    ``response_received == True``; an empty answer has a different outcome and
    ``response_received == False``.  This is an inspectable transport fact,
    independent of the coaching length gate or the model's interpretation.
    A thread that has not called :func:`complete` reads ``not_called``.
    """
    status = getattr(_THREAD_COMPLETE_STATUS, "status", None)
    return dict(status) if status is not None else _not_called_complete_status()


def _begin_complete() -> int:
    global _COMPLETE_CALL_ID
    with _COMPLETE_CALL_LOCK:
        _COMPLETE_CALL_ID += 1
        call_id = _COMPLETE_CALL_ID
    # Built whole and assigned once: no reader can see a half-filled status.
    _THREAD_COMPLETE_STATUS.status = {
        "call_id": call_id,
        "outcome": "in_progress",
        "backend": BACKEND,
        "response_received": None,
        "request_made": False,
        "detail": "",
        "text_length": 0,
    }
    return call_id


def _set_complete_status(*, outcome: str, response_received: bool,
                         request_made: bool, detail: str = "",
                         text_length: int = 0) -> None:
    status = getattr(_THREAD_COMPLETE_STATUS, "status", None)
    if status is None:
        status = _not_called_complete_status()
    _THREAD_COMPLETE_STATUS.status = {
        **status,
        "outcome": outcome,
        "backend": BACKEND,
        "response_received": response_received,
        "request_made": request_made,
        "detail": str(detail)[:CODEX_STDERR_MAX],
        "text_length": text_length,
    }


# The researcher response remains string-compatible with the pipeline while
# carrying its structured claim channel. This side channel lets a caller decide
# whether an empty string was
# a legitimate empty answer or a backend failure, and is also emitted in the
# research scratchpad log below.
_LAST_CODEX_STATUS = {
    "outcome": "not_called",
    "backend_broken": False,
    "retryable": False,
    "fast_failure_signature": False,
    "returncode": None,
    "stderr": "",
    "elapsed_seconds": 0.0,
    "timeout_seconds": None,
}


def last_codex_status() -> dict:
    """Return a copy of the most recent codex call's JSON-safe status.

    ``complete()`` returns a string; researcher loops return a string-compatible
    ``ResearchResponse`` with claims. Callers that need failure policy inspect this
    status immediately after the call: ``outcome`` is ``success`` or
    ``empty_success`` for a completed process, while the other values identify
    backend failures. ``retryable`` is true only for a normal empty success;
    backend failures, including the fast-empty auth/rate-limit signature, are
    not safe to re-run immediately. ``stderr`` is already bounded.
    """
    return dict(_LAST_CODEX_STATUS)


# #128: the agentic loops return an empty ResearchResponse on every failure, and
# an empty answer is a LEGITIMATE result — the `discovery` deep dive is
# documented as one that may honestly find nothing. So "this backend cannot
# serve the call" was indistinguishable from "the researcher found nothing", and
# `tool_loop` produced no trace at all. Every non-answer now lands in three
# places at once: the caller's on_log when it has one, stderr so a scheduled
# run's journal carries it, and this side channel for a caller that wants to
# branch on it. It is a separate dict from _LAST_CODEX_STATUS because that one
# describes a subprocess and these are HTTP loops.
#
# health_advisor#487: the side channel is PER THREAD. A caller attributes an
# event to its own call by comparing `call_id` before and after the call, which
# is only sound if nothing else can write between the two reads. With a single
# process-global dict, concurrent asks (the receiver serves /v1/ask on worker
# threads; the ask battery runs a thread pool) charged a neighbour's
# `tool_loop_truncated` to an answer that had finished cleanly, turning it into
# an unneeded repair and sometimes a fallback. The loops are synchronous and
# never hop threads (no executor, no to_thread inside them; the deadline timer
# thread announces nothing), so the thread that calls a loop is the thread that
# announces its events, and `threading.local` is exactly "events emitted by this
# call's thread". `call_id` still comes from one process-wide counter, so it is
# unique and monotonic across threads; `loop_event_count()` is the process-wide
# total for a caller that wants a run-level count across workers.
# `_LAST_LOOP_STATUS` remains the process-wide most recent event, for
# diagnostics only: nothing may attribute from it.
_LOOP_EVENT_ID = 0
_LOOP_EVENT_LOCK = threading.Lock()
_LAST_LOOP_STATUS = {"call_id": 0, "outcome": "not_called", "backend": None, "detail": ""}
_THREAD_LOOP_STATUS = threading.local()


def _thread_loop_status() -> dict:
    status = getattr(_THREAD_LOOP_STATUS, "status", None)
    # `_LAST_LOOP_STATUS` always carries the highest id issued, so a thread's
    # event with a HIGHER id means the global was reset from outside (test
    # fixtures written against the process-global channel clear it in place).
    # Honour that reset as they intended: this thread reads `not_called` again.
    # Read under the lock, because `_announce` rewrites the global in place.
    with _LOOP_EVENT_LOCK:
        latest = _LAST_LOOP_STATUS.get("call_id") or 0
    if status is None or status["call_id"] > latest:
        status = {"call_id": 0, "outcome": "not_called", "backend": None,
                  "detail": ""}
        _THREAD_LOOP_STATUS.status = status
    return status


def _reset_loop_status() -> None:
    """Forget the calling thread's and the process-wide latest event (tests)."""
    _THREAD_LOOP_STATUS.status = None
    _LAST_LOOP_STATUS.clear()
    _LAST_LOOP_STATUS.update({"call_id": 0, "outcome": "not_called",
                              "backend": None, "detail": ""})


def loop_event_count() -> int:
    """Loop events announced by ANY thread since the process started.

    Monotonic, so a difference across a window counts every non-answer
    announced in it, whichever thread announced it. Use this, not
    ``last_loop_status()["call_id"]``, for a run-level count: the latter is the
    calling thread's own latest event.
    """
    with _LOOP_EVENT_LOCK:
        return _LOOP_EVENT_ID

# The submit_answer repair turn's counters. PROCESS-CUMULATIVE, never reset by a
# loop, because a caller like `chat.answer_question` runs two `tool_loop`s per
# question and a per-loop counter would report only the second. Readers that
# already snapshot `last_loop_status()` before and after a call (scripts/
# ask_battery.py does) get the per-question figure by subtraction. They ride on
# `last_loop_status` rather than in a new channel because that is the side
# channel a caller already reads to explain a non-answer.
_SUBMIT_REPAIRS = {"attempted": 0, "succeeded": 0}


def last_loop_status() -> dict:
    """The calling thread's most recent `tool_loop`/`research_loop` non-answer.

    JSON-safe. ``outcome`` is ``not_called`` until a loop on THIS thread
    declines or fails; another thread's events never appear here
    (health_advisor#487), so comparing ``call_id`` before and after a call
    attributes exactly this call's events even under concurrent asks. It is not
    cleared by a successful loop: a caller reads it immediately after receiving
    an empty answer, to tell a refusal from a genuinely empty finding.

    ``submit_repairs_attempted``/``submit_repairs_succeeded`` count the
    in-loop submit_answer repair turns (see :data:`_SUBMIT_REPAIRS`) since the
    process started, so they are read as a difference across a call.
    """
    status = dict(_thread_loop_status())
    status["submit_repairs_attempted"] = _SUBMIT_REPAIRS["attempted"]
    status["submit_repairs_succeeded"] = _SUBMIT_REPAIRS["succeeded"]
    return status


def _announce(event: str, detail: str = "", *, on_log=None, turn: int = 0) -> None:
    """Record and surface a loop outcome that is not a model answer."""
    global _LOOP_EVENT_ID
    with _LOOP_EVENT_LOCK:
        _LOOP_EVENT_ID += 1
        status = {"call_id": _LOOP_EVENT_ID, "outcome": event,
                  "backend": BACKEND,
                  "detail": str(detail)[:CODEX_STDERR_MAX]}
        _LAST_LOOP_STATUS.clear()
        _LAST_LOOP_STATUS.update(status)
    _THREAD_LOOP_STATUS.status = status
    if on_log:
        try:
            on_log(turn, event, str(detail)[:CODEX_STDERR_MAX])
        except Exception:
            pass
    try:
        print(f"[llm.{event}] backend={BACKEND} {detail}", file=sys.stderr, flush=True)
    except Exception:
        pass


def _provider_http_outcome(exc) -> tuple[str, str] | None:
    """Typed outcome for a provider HTTP refusal, or None for any other error.

    401/402/403 (expired, revoked, out of credit) are ``provider_key_refused``;
    429 is ``rate_limited``. The detail is the status code only: a response body
    or URL can echo account details and never reaches a status or a log line.
    On the anthropic backend a reached spend limit (HTTP 400 or 429 there) is
    ``provider_key_refused`` too, because no retry heals it, and an answer the
    model declined to give is ``model_refused``.
    """
    if isinstance(exc, _AnthropicRefusal):
        return ("model_refused", str(exc))
    if not isinstance(exc, httpx.HTTPStatusError):
        return None
    code = exc.response.status_code
    if getattr(exc, "spend_limit", False):
        return ("provider_key_refused", f"HTTP {code} spend limit reached")
    if code in (401, 402, 403):
        return ("provider_key_refused", f"HTTP {code}")
    if code == 429:
        return ("rate_limited", "HTTP 429")
    return None


def _stderr_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")[:CODEX_STDERR_MAX]
    return str(value)[:CODEX_STDERR_MAX]


def _set_codex_status(*, outcome: str, returncode=None, stderr="",
                      elapsed_seconds: float = 0.0, timeout_seconds=None) -> dict:
    fast = (outcome != "timeout" and not outcome == "success"
            and elapsed_seconds < CODEX_FAST_FAILURE_SECONDS
            and timeout_seconds is not None and timeout_seconds >= DEADLINE_TOOL_LOOP)
    broken = outcome not in {"success", "empty_success"}
    status = {
        "outcome": outcome,
        "backend_broken": broken,
        "retryable": outcome == "empty_success" and not fast,
        "fast_failure_signature": fast,
        "returncode": returncode,
        "stderr": _stderr_text(stderr),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "timeout_seconds": timeout_seconds,
    }
    _LAST_CODEX_STATUS.clear()
    _LAST_CODEX_STATUS.update(status)
    return status


def _diagnostic_outcome(returncode, stderr: str, *, has_output: bool,
                        exception=None) -> str:
    """Classify the failure using stderr before falling back to process status."""
    if isinstance(exception, FileNotFoundError):
        return "binary_missing"
    if isinstance(exception, subprocess.TimeoutExpired):
        return "timeout"
    lower = stderr.lower()
    if re.search(r"auth|unauthori[sz]ed|credential|api key|token|login|\b401\b", lower) \
            and (not has_output or returncode != 0):
        return "auth_failure"
    if re.search(r"rate limit|too many requests|\b429\b|quota|resource exhausted", lower) \
            and (not has_output or returncode != 0):
        return "rate_limited"
    if exception is not None:
        return "process_error"
    if returncode != 0:
        return "nonzero_exit"
    return "empty_success" if not has_output else "success"


# ---------------------------------------------------------------------------
# codex backend — every call is one `codex exec` subprocess
# ---------------------------------------------------------------------------

def _codex_exec(prompt: str, *, reasoning: str = "medium", timeout: int,
                config: tuple[str, ...] = ()) -> str:
    """Run one non-interactive ``codex exec`` and return its final message.

    The return value remains ``""`` on missing binary, timeout, non-zero exit,
    or empty output because existing callers use that fail-closed behavior and
    must not be taken down by a model outage. The side-channel
    :func:`last_codex_status` records which case occurred, including bounded
    stderr, so callers can avoid retrying a broken backend and traces can show
    why no answer was produced. Sandbox is read-only and sessions are
    ephemeral; ``config`` entries are extra ``-c key=value`` TOML overrides.
    """
    out_path = None
    started = time.monotonic()
    proc = None
    stderr = ""
    try:
        fd, out_path = tempfile.mkstemp(prefix="ha_codex_", suffix=".txt")
        os.close(fd)
        cmd = [CODEX_BIN, "exec", "--skip-git-repo-check", "--ephemeral",
               "--color", "never", "-C", REPO_ROOT,
               "-s", "read-only", "-m", CODEX_MODEL,
               "-c", 'approval_policy="never"',
               "-c", f'model_reasoning_effort="{reasoning}"',
               "-c", "project_doc_max_bytes=0"]
        for kv in config:
            cmd += ["-c", kv]
        cmd += ["-o", out_path, "-"]  # "-" = prompt on stdin
        proc = subprocess.run(cmd, input=prompt.encode(), capture_output=True,
                              timeout=timeout, cwd=REPO_ROOT)
        stderr = _stderr_text(getattr(proc, "stderr", ""))
        with open(out_path) as fh:
            text = fh.read().strip()
        outcome = _diagnostic_outcome(proc.returncode, stderr,
                                      has_output=bool(text))
        _set_codex_status(outcome=outcome, returncode=proc.returncode,
                          stderr=stderr, elapsed_seconds=time.monotonic() - started,
                          timeout_seconds=timeout)
        return text if outcome == "success" else ""
    except Exception as exc:
        stderr = _stderr_text(getattr(exc, "stderr", ""))
        outcome = _diagnostic_outcome(getattr(proc, "returncode", None), stderr,
                                      has_output=False, exception=exc)
        _set_codex_status(outcome=outcome,
                          returncode=getattr(proc, "returncode", None),
                          stderr=stderr, elapsed_seconds=time.monotonic() - started,
                          timeout_seconds=timeout)
        return ""
    finally:
        _record_model_call(time.monotonic() - started)
        if out_path:
            try:
                os.unlink(out_path)
            except OSError:
                pass


def _deepdive_mcp_config(ctx, scratch_path: str | None = None,
                         task_id=None, ledger_path: str | None = None,
                         include=None) -> tuple[str, ...]:
    """-c overrides that hand codex exactly one MCP server: the curated
    health-deepdive stdio server (read-only research tools, plus the run-scoped
    notepad when a scratchpad is given and an append-only call ledger when a
    ledger path is given). Nothing else from ~/.codex/config.toml
    can reach the researcher because these overrides replace `mcp_servers`.

    The vault goes in the launcher's ARGV, not its environment. A subprocess
    inherits the environment; it does not inherit argv, so a spawned researcher
    can only ever open the vault this session named. A scratch-backed run gets a
    sibling ``*_ledger.jsonl`` path unless its caller supplies one explicitly."""
    launcher = os.path.join(REPO_ROOT, "deepdive_mcp_launch.py")
    launch_args = [launcher, "--vault", str(ctx.db_path), "--user", ctx.user_id]
    if scratch_path:
        launch_args += ["--scratch", scratch_path, "--task-id", str(task_id)]
        ledger_path = _derived_ledger_path(scratch_path, ledger_path)
    if ledger_path:
        launch_args += ["--ledger", ledger_path]
    if include is not None:
        # Defense in depth: analyst_query is an in-process-only seam and must
        # never be forwarded to the codex stdio MCP server, even if a caller
        # accidentally supplies the full coach tool tuple here.
        codex_include = set(include) - {ANALYST_QUERY_NAME}
        launch_args += ["--include", ",".join(sorted(codex_include))]
    args_toml = ", ".join(f'"{a}"' for a in launch_args)
    return ("mcp_servers={}",
            f'mcp_servers.health-deepdive.command="{sys.executable}"',
            f"mcp_servers.health-deepdive.args=[{args_toml}]",
            # exec mode auto-DENIES MCP calls that would prompt (stdin is
            # closed), so the read-only server must be pre-approved
            'mcp_servers.health-deepdive.default_tools_approval_mode="approve"')

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(text: str) -> str:
    """Defensively remove any <think>…</think> block. The native /api/chat with
    think:true keeps reasoning in message.thinking (content is already clean);
    this only guards a future config that inlines it."""
    return _THINK_RE.sub("", text or "")


def _openrouter_provider(providers: str | None = None) -> dict:
    """The `provider` routing block, or {} to let OpenRouter choose.

    An explicit allow-list wins and disables fallbacks: a pin that silently
    fails over to an unpinned provider is not a pin, and here the thing being
    pinned is who receives the health data.
    """
    order = _pinned_providers(providers)
    if order:
        # `order` is preference; `only` is the boundary. Both are the pinned
        # list, so ordered failover happens strictly INSIDE the D15 set.
        #
        # Verified live against OpenRouter 2026-09-06, because the docs are
        # ambiguous about whether allow_fallbacks:false stops at the first
        # entry or walks the list. It WALKS, and the control proves it:
        #   order=[fireworks]                     -> HTTP 429, 6 of 6
        #   order=[fireworks, reka, coreweave]    -> Reka,     6 of 6
        # and ordering is a real preference rather than "fastest wins":
        #   order=[together, reka]                -> Together, 6 of 6
        #
        # `zdr` and `data_collection` are HARD filters, unlike the throughput
        # preference below. They make OpenRouter itself refuse an endpoint that
        # retains data or trains on prompts, so D15 no longer rests only on
        # this process getting its own allow-list right. All five approved
        # endpoints pass both, measured the same day, so they cost no coverage.
        block = {"order": order, "only": order, "allow_fallbacks": False,
                 "require_parameters": True,
                 "zdr": True, "data_collection": "deny"}
        # SOFT, and that asymmetry is the whole safety argument: a preference
        # can only reorder what `only` already permits. Verified with a control
        # differing in exactly this field:
        #   order=[together, reka]                    -> Together, 6 of 6
        #   order=[together, reka] + p50>=50          -> Reka,     6 of 6
        #   order=[together] + p50>=100000 (nothing)  -> Together, 6 of 6
        # The last line is the one that matters: an unmeetable floor still
        # served the request. This can never strand a turn.
        if OPENROUTER_MIN_THROUGHPUT > 0:
            block["preferred_min_throughput"] = {
                "p50": OPENROUTER_MIN_THROUGHPUT}
        return block
    if OPENROUTER_PROVIDER_SORT:
        return {"sort": OPENROUTER_PROVIDER_SORT}
    return {}


def _assert_openrouter_response_provider(data: dict, *, model: str | None = None) -> None:
    """Refuse a response served by a provider D15 does not approve.

    OpenRouter returns a display name, not the endpoint tag used in the
    request. A reported provider must be a known exact name; in particular,
    this never uses substring or prefix matching. Some existing OpenAI-
    compatible response shapes omit the optional field, so there is no
    provider identity to translate in that case.
    """
    if not isinstance(data, dict) or "provider" not in data:
        return
    display_name = data.get("provider")
    tags = (OPENROUTER_PROVIDER_TAGS.get(display_name)
            if isinstance(display_name, str) else None)
    approved_providers = _approved_openrouter_providers(model)
    model = OPENROUTER_MODEL if model is None else model
    if approved_providers is None:
        detail = (
            f"OpenRouter served provider {display_name!r} for model "
            f"{model!r}, which has no approved provider set "
            f"(known models: {', '.join(sorted(APPROVED_OPENROUTER_PROVIDERS))})."
        )
        _announce("openrouter_provider_mismatch", detail)
        raise RuntimeError(detail)
    if not tags or not (tags & approved_providers):
        detail = (
            f"OpenRouter served provider {display_name!r}, which maps to "
            f"{sorted(tags) if tags else None!r}; it is not approved for model "
            f"{model!r}. "
            f"Approved endpoint tags for this model are "
            f"{', '.join(sorted(approved_providers))}."
        )
        _announce("openrouter_provider_mismatch", detail)
        raise RuntimeError(detail)


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout, transport=_TRANSPORT)


def _ollama_chat_post(payload: dict, *, timeout: float) -> dict:
    """POST one body to Ollama's /api/chat and return the decoded response.

    The one place that owns the client, the status check and the JSON decode.
    Each caller keeps its own bookkeeping (``_record_model_call``, the status
    it reports) in its own ``finally``, because what to record on failure is
    the caller's contract, not the transport's.
    """
    with _client(timeout) as client:
        resp = client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()


def _openrouter_reported_provider(body: bytes) -> str | None:
    """Extract a provider name from a complete or partial response body."""
    try:
        data = json.loads(body)
    except (TypeError, ValueError):
        data = None
    if isinstance(data, dict) and isinstance(data.get("provider"), str):
        return data["provider"]
    match = re.search(rb'"provider"\s*:\s*"([^"\\]*)"', body)
    if match:
        return match.group(1).decode("utf-8", errors="replace")
    return None


class _OpenRouterDeadlineTimeout(httpx.ReadTimeout):
    """Marker preventing the deadline handler from logging twice."""


def _openrouter_deadline_timeout(*, flow: str, model: str | None,
                                 providers: str | None, timeout: float,
                                 started: float, body: bytes) -> httpx.ReadTimeout:
    """Log one stalled request and move its first pinned provider to the end."""
    global OPENROUTER_PROVIDERS, PLAN_PROVIDERS
    order = _pinned_providers(providers)
    demoted = order[0] if order else None
    next_order = order
    if len(order) > 1:
        next_order = order[1:] + order[:1]
        if flow == "plan":
            PLAN_PROVIDERS = ",".join(next_order)
        else:
            OPENROUTER_PROVIDERS = ",".join(next_order)
    label = "Anthropic" if BACKEND == ANTHROPIC else "OpenRouter"
    reported = _openrouter_reported_provider(body) if body else None
    reported_text = reported if reported is not None else (
        "unknown" if body else "none")
    detail = (
        f"{label} wall-clock deadline expired: "
        f"flow={flow} model={model} pin={'PLAN_PROVIDERS' if flow == 'plan' else 'OPENROUTER_PROVIDERS'} "
        f"provider_order={order!r} elapsed={time.monotonic() - started:.3f}s "
        f"timeout={timeout}s reported_provider={reported_text!r} "
        f"demoted={demoted!r} next_provider_order={next_order!r}"
    )
    _announce(f"{label.lower()}_deadline", detail)
    return _OpenRouterDeadlineTimeout(detail)


def _openrouter_request(payload: dict, *, timeout: float, flow: str,
                        model: str | None = None,
                        providers: str | None = None) -> dict:
    """Make one OpenAI-dialect request with a total, rather than read, deadline.

    Serves both OpenAI-dialect backends. On ``openai_compatible`` the URL is the
    operator's base URL and the Authorization header is sent only when a key is
    configured; the openrouter request is built exactly as before #79. It also
    carries the anthropic backend's request, whose body is already native, so
    the socket deadline below exists once; ``_anthropic_request`` is that
    backend's caller.
    """
    started = time.monotonic()
    deadline = started + float(timeout)
    body = bytearray()
    if BACKEND == OPENAI_COMPATIBLE:
        request_url = f"{(OPENAI_COMPAT_URL or '').rstrip('/')}/chat/completions"
        headers = ({"Authorization": f"Bearer {OPENAI_COMPAT_API_KEY}"}
                   if OPENAI_COMPAT_API_KEY else {})
    elif BACKEND == ANTHROPIC:
        request_url = f"{ANTHROPIC_URL}/v1/messages"
        headers = {"x-api-key": ANTHROPIC_API_KEY,
                   "anthropic-version": ANTHROPIC_API_VERSION}
    else:
        request_url = f"{OPENROUTER_URL}/chat/completions"
        headers = {"Authorization": f"Bearer {_openrouter_api_key()}"}
    timer_fired = threading.Event()
    handles: dict[str, object] = {}

    def close_request() -> None:
        # Shut the SOCKET down; never close the response or client from this
        # thread. Measured on a real loopback socket: response.close()/client.close()
        # from the timer thread neither interrupted a recv blocked in the reading
        # thread nor avoided contending for its connection lock (a trickling stub
        # took 5.5 s against a 3 s timeout). shutdown() is lock-free and wakes the
        # blocked recv, which then fails and is re-raised as the deadline timeout.
        # Before headers there is no response yet; that phase is one read and the
        # per-operation read timeout already bounds it.
        import socket
        timer_fired.set()
        response = handles.get("response")
        stream = getattr(response, "extensions", {}).get("network_stream") \
            if response is not None else None
        sock = stream.get_extra_info("socket") if stream is not None else None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    deadline_timer = threading.Timer(max(0.0, float(timeout)), close_request)
    deadline_timer.daemon = True
    try:
        with _client(timeout) as client:
            handles["client"] = client
            deadline_timer.start()
            if hasattr(client, "stream"):
                with client.stream("POST", request_url, json=payload,
                                   headers=headers) as resp:
                    handles["response"] = resp
                    if BACKEND == ANTHROPIC:
                        _raise_for_anthropic_status(resp)
                    resp.raise_for_status()
                    for chunk in resp.iter_bytes():
                        body.extend(chunk)
                        if time.monotonic() >= deadline:
                            raise _openrouter_deadline_timeout(
                                flow=flow, model=model, providers=providers,
                                timeout=timeout, started=started,
                                body=bytes(body))
            else:
                resp = client.post(request_url, json=payload, headers=headers)
                handles["response"] = resp
                resp.raise_for_status()
                body.extend(resp.content)
                if time.monotonic() >= deadline:
                    raise _openrouter_deadline_timeout(
                        flow=flow, model=model, providers=providers,
                        timeout=timeout, started=started,
                        body=bytes(body))
        if time.monotonic() >= deadline:
            raise _openrouter_deadline_timeout(
                flow=flow, model=model, providers=providers, timeout=timeout,
                started=started, body=bytes(body))
        return json.loads(body)
    except _OpenRouterDeadlineTimeout:
        raise
    except httpx.TimeoutException as exc:
        if timer_fired.is_set() or time.monotonic() >= deadline:
            raise _openrouter_deadline_timeout(
                flow=flow, model=model, providers=providers, timeout=timeout,
                started=started, body=bytes(body)) \
                from exc
        raise
    except Exception as exc:
        if timer_fired.is_set() or time.monotonic() >= deadline:
            raise _openrouter_deadline_timeout(
                flow=flow, model=model, providers=providers, timeout=timeout,
                started=started, body=bytes(body)) from exc
        raise
    finally:
        deadline_timer.cancel()
        if deadline_timer.is_alive():
            deadline_timer.join()


class _AnthropicStatusError(httpx.HTTPStatusError):
    """A non-2xx Messages response, described without its message text.

    ``str()`` names the status, the API's ``error.type`` and the request id.
    The message itself is read once, for the spend-limit check, and dropped: it
    can echo the request.
    """

    def __init__(self, response: httpx.Response):
        try:
            error = json.loads(response.content).get("error") or {}
            kind = str(error.get("type") or "unknown_error")
            message = str(error.get("message") or "")
            code = (error.get("details") or {}).get("error_code")
        except (ValueError, AttributeError):
            kind, message, code = "unreadable_error", "", None
        if not re.fullmatch(r"[a-z_]{1,64}", kind):
            kind = "unknown_error"
        request_id = response.headers.get("request-id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", request_id):
            request_id = "unknown"
        # A limit the account owner set answers 400 invalid_request_error with
        # no error code; the documented start of its message is the only mark.
        # If that wording moves, the outcome degrades to backend_error.
        self.spend_limit = (
            kind == "billing_error" or code == "enforced_spend_limit_reached"
            or message.startswith("You have reached your specified"))
        self.should_retry = response.headers.get("x-should-retry")
        self.retry_after = response.headers.get("retry-after")
        super().__init__(
            f"HTTP {response.status_code} {kind} (request {request_id})",
            request=response.request, response=response)


class _AnthropicRefusal(RuntimeError):
    """``stop_reason: refusal``: a 200 whose content must not be used."""


def _raise_for_anthropic_status(response: httpx.Response) -> None:
    if response.status_code != 200:
        response.read()
        raise _AnthropicStatusError(response)


def _anthropic_retry_delay(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait before trying again, or None when a retry cannot help."""
    backoff = 0.5 * 2 ** attempt
    if not isinstance(exc, _AnthropicStatusError):
        return backoff
    if exc.spend_limit or exc.should_retry == "false":
        return None
    code = exc.response.status_code
    if not (code in (408, 409, 429) or code >= 500
            or exc.should_retry == "true"):
        return None
    try:
        return max(0.0, float(exc.retry_after))
    except (TypeError, ValueError):
        return backoff


def _anthropic_request(payload: dict, *, timeout: float, flow: str) -> dict:
    """POST one Messages body, retrying inside ``timeout`` where that can help.

    ``timeout`` bounds the whole call, retries and waits included, so a caller's
    deadline means what it does on every other backend. A wait that would pass
    it is not taken: the error is raised now, not after a pointless sleep.
    """
    deadline = time.monotonic() + float(timeout)
    for attempt in range(ANTHROPIC_MAX_RETRIES + 1):
        try:
            return _openrouter_request(
                payload, timeout=max(0.0, deadline - time.monotonic()),
                flow=flow, model=payload["model"], providers="")
        except (_AnthropicStatusError, httpx.ConnectError) as exc:
            delay = _anthropic_retry_delay(exc, attempt)
            if (delay is None or attempt == ANTHROPIC_MAX_RETRIES
                    or time.monotonic() + delay >= deadline):
                raise
            # stderr only: an announced loop event would mark the answer that
            # follows as a failed one.
            print(f"[llm.anthropic_retry] attempt={attempt + 1} "
                  f"delay={delay:.1f}s {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            time.sleep(delay)
    raise AssertionError("unreachable")


def _anthropic_tools(tools) -> list[dict]:
    """The loops' OpenAI tool schemas in the Messages API's shape."""
    out = []
    for tool in tools:
        fn = tool.get("function") or {}
        out.append({"name": fn.get("name"),
                    "description": fn.get("description") or "",
                    "input_schema": fn.get("parameters")
                    or {"type": "object", "properties": {}}})
    return out


def _anthropic_messages(messages: list[dict]) -> list[dict]:
    """Translate the loops' OpenAI-shaped history to Messages turns.

    Consecutive user-side messages become ONE user turn with every tool_result
    first, which is what the API requires of a turn that answers tool calls (the
    loops may add a user note between two results). An assistant turn whose
    ``reasoning_details`` is present is sent back exactly as it was received;
    without it (no thinking, or dropped after a history edit) the turn is
    rebuilt from its text and calls.
    """
    out: list[dict] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "assistant":
            blocks = message.get("reasoning_details")
            if not blocks:
                blocks = ([{"type": "text", "text": content}]
                          if content.strip() else [])
                for call in message.get("tool_calls") or []:
                    args, _ = _decode_call_args(call)
                    blocks.append({
                        "type": "tool_use", "id": call.get("id"),
                        "name": (call.get("function") or {}).get("name"),
                        "input": args if isinstance(args, dict) else {}})
            if blocks:
                out.append({"role": "assistant", "content": list(blocks)})
            continue
        if role not in ("user", "tool"):
            raise ValueError(f"unsupported message role {role!r}")
        if not out or out[-1]["role"] != "user":
            out.append({"role": "user", "content": []})
        turn = out[-1]["content"]
        if role == "tool":
            at = sum(block["type"] == "tool_result" for block in turn)
            turn.insert(at, {"type": "tool_result",
                             "tool_use_id": message.get("tool_call_id"),
                             "content": content})
        elif content.strip():
            turn.append({"type": "text", "text": content})
    return [turn for turn in out if turn["content"]]


def _anthropic_payload(messages: list[dict], *, max_tokens: int | None,
                       tools=None) -> dict:
    """One Messages body.

    No sampling parameter is ever sent: the API version refuses them all, so a
    caller's ``options`` have nothing to map to here. A request with tools is a
    loop turn whose prefix is sent again, and is cached: one breakpoint after
    the tool definitions (shared by every question that carries them) and the
    automatic one at the end of the history. A single-shot prompt is not: a
    cache write costs more than plain input and nothing reads it back. Caching
    changes no text the model sees.
    """
    payload = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": max_tokens or ANTHROPIC_MAX_TOKENS,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": ANTHROPIC_EFFORT},
    }
    if tools:
        payload["tools"] = _anthropic_tools(tools)
        payload["tools"][-1]["cache_control"] = {"type": "ephemeral"}
        payload["tool_choice"] = {"type": "auto"}
        payload["cache_control"] = {"type": "ephemeral"}
    payload["messages"] = _anthropic_messages(messages)
    return payload


# The stop reasons with a usable body, in the finish_reason words the loops and
# the question log already use. `refusal` raises, and so does anything not
# listed (`pause_turn` belongs to server tools, which are never declared): an
# unknown reason to stop is a failure to report, not an answer to publish.
_ANTHROPIC_FINISH_REASONS = {
    "end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls",
    "max_tokens": "length", "model_context_window_exceeded": "length",
}


def _anthropic_message(data: dict) -> dict:
    """One Messages response as the assistant message the loops read."""
    stop = data.get("stop_reason")
    if stop == "refusal":
        category = (data.get("stop_details") or {}).get("category")
        raise _AnthropicRefusal(
            f"stop_reason refusal, category {category or 'not given'}")
    finish = _ANTHROPIC_FINISH_REASONS.get(stop)
    if finish is None:
        raise RuntimeError(f"unhandled Anthropic stop_reason {stop!r}")
    blocks = [block for block in data.get("content") or []
              if block.get("type") != "text" or block.get("text")]
    calls = []
    for index, block in enumerate(blocks):
        if block.get("type") != "tool_use":
            continue
        arguments = json.dumps(block.get("input") or {})
        if finish == "length" and index == len(blocks) - 1:
            # Cut off inside this call: its input is whatever had arrived, and
            # reads as complete. Make it undecodable, so the loop tells the
            # model so and does not run the tool on half its arguments.
            arguments = arguments[:-1]
        calls.append({"id": block.get("id"), "type": "function",
                      "function": {"name": block.get("name"),
                                   "arguments": arguments}})
    msg = {"role": "assistant", "_finish_reason": finish,
           "content": "".join(block["text"] for block in blocks
                              if block.get("type") == "text")}
    if calls:
        msg["tool_calls"] = calls
    if any(block.get("type") in ("thinking", "redacted_thinking")
           for block in blocks):
        # The whole turn, not only the thinking: the API wants it unmodified.
        msg["reasoning_details"] = blocks
        msg["_replay_reasoning"] = True
    return msg


def _anthropic_usage(data: dict) -> dict:
    """Messages usage in the normalised shape. ``input_tokens`` there excludes
    cached tokens; ``prompt_tokens`` here is the whole prompt, as elsewhere."""
    usage = data.get("usage") if isinstance(data, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    read = _token_count(usage.get("cache_read_input_tokens"))
    write = _token_count(usage.get("cache_creation_input_tokens"))
    details = usage.get("output_tokens_details")
    return {"prompt_tokens": _token_count(usage.get("input_tokens")) + read + write,
            "cached_tokens": read, "cache_write_tokens": write,
            "completion_tokens": _token_count(usage.get("output_tokens")),
            "reasoning_tokens": _token_count(
                details.get("thinking_tokens")
                if isinstance(details, dict) else None)}


def _anthropic_post(messages: list[dict], *, tools, timeout, flow: str,
                    max_tokens: int | None) -> tuple[dict, int]:
    """One Messages turn: (assistant message in the loops' shape, prompt tokens).

    Raises on transport error, non-200, refusal or an unhandled stop reason;
    the callers own the degrade-to-empty contract.
    """
    payload = _anthropic_payload(messages, max_tokens=max_tokens, tools=tools)
    call_started = time.monotonic()
    data: dict = {}
    try:
        data = _anthropic_request(payload, timeout=timeout, flow=flow)
        return _anthropic_message(data), _anthropic_usage(data)["prompt_tokens"]
    finally:
        stop = data.get("stop_reason") if isinstance(data, dict) else None
        _record_model_call(
            time.monotonic() - call_started, _anthropic_usage(data),
            finish_reason=_ANTHROPIC_FINISH_REASONS.get(stop, stop))


def _anthropic_complete(prompt: str, *, timeout: float, flow: str,
                        max_tokens: int | None) -> str:
    """``complete()`` on the anthropic backend, status included."""
    def fail(outcome: str, detail: str, *, request_made: bool = True) -> str:
        _set_complete_status(outcome=outcome, response_received=False,
                             request_made=request_made, detail=detail)
        return ""

    # The entry-point gate, re-applied per call as on openai_compatible: a
    # caller that skipped startup must not reach a host nobody acknowledged.
    try:
        assert_backend_approved()
    except RuntimeError as exc:
        return fail("backend_error", str(exc), request_made=False)
    try:
        msg, _ = _anthropic_post([{"role": "user", "content": prompt}],
                                 tools=None, timeout=timeout, flow=flow,
                                 max_tokens=max_tokens)
    except httpx.TimeoutException as exc:
        return fail("timeout", f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        typed = _provider_http_outcome(exc)
        return fail(*(typed or ("backend_error",
                                f"{type(exc).__name__}: {exc}")))
    text = _strip_think(msg["content"]).strip()
    truncated = msg["_finish_reason"] == "length"
    if not text:
        return fail("empty_response",
                    "the completion cap was reached before any text"
                    if truncated else "model content was empty")
    _set_complete_status(
        outcome="truncated" if truncated else "success",
        response_received=True, request_made=True,
        detail="the completion cap cut this answer" if truncated else "",
        text_length=len(text))
    return text


def _openrouter_api_key() -> str:
    """Get the process-configured key without logging or exposing it."""
    return OPENROUTER_API_KEY


def openrouter_credits(timeout: float = 10) -> dict[str, float]:
    """Read the OpenRouter balance after enforcing the normal D15 admission.

    This is intentionally separate from model completion: a healthy balance is
    only a preflight signal, never evidence that a later generation returned
    content. The caller must still inspect completion/loop status.
    """
    assert_backend_approved()
    if BACKEND != "openrouter":
        raise RuntimeError("OpenRouter credits require the openrouter backend")
    api_key = _openrouter_api_key()
    if not api_key:
        raise RuntimeError(
            "OpenRouter credits unavailable: OPENROUTER_API_KEY is unset. "
            "The key is stated at the entry point like the provider pin "
            "(D15); this module deliberately reads no key file, because a "
            "path baked in here is one deployment's layout and a credential "
            "read off disk is an implicit default.")
    with _client(timeout) as client:
        response = client.get(
            f"{OPENROUTER_URL}/credits",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        response.raise_for_status()
        data = response.json()["data"]
    total = float(data["total_credits"])
    usage = float(data["total_usage"])
    return {"total_credits": total, "total_usage": usage,
            "remaining": total - usage}


def complete(prompt: str, *, think: bool = False, timeout: int | None = None,
             options: dict | None = None, flow: str = "daily",
             max_tokens: int | None = None) -> str:
    """Single-shot text/JSON completion. Returns the model's message content, or
    "" on ANY error (timeout, transport, non-200, bad JSON, empty content).
    On the codex backend `options` (Ollama sampling) is ignored and `think`
    maps to reasoning effort."""
    if flow not in ("daily", "plan"):
        raise ValueError(f"unsupported completion flow {flow!r}")
    _begin_complete()
    if not BACKEND:
        # No default backend (#99): without this the unnamed process would fall
        # through every named branch to the Ollama transport below.
        _set_complete_status(outcome="backend_error", response_received=False,
                             request_made=False,
                             detail=_unset_backend_message())
        return ""
    request_model = OPENROUTER_MODEL if flow == "daily" else _plan_model()
    request_providers = (OPENROUTER_PROVIDERS if flow == "daily"
                         else _plan_providers())
    if BACKEND == OPENAI_COMPATIBLE:
        # One stated model serves both flows; the plan pair is an OpenRouter
        # profile setting, and there is no provider pin to carry.
        request_model = OPENAI_COMPAT_MODEL
        request_providers = ""
    openrouter_reasoning = None
    if BACKEND == "openrouter":
        try:
            openrouter_reasoning = _openrouter_reasoning_mode()
        except RuntimeError as exc:
            _set_complete_status(outcome="backend_error", response_received=False,
                                 request_made=False, detail=str(exc))
            return ""
    if timeout is None:
        if BACKEND == "openrouter":
            # OpenRouter ignores `think`; its explicit wire setting owns the
            # ceiling. Codex and Ollama retain the think-based selection below.
            # `low` still reasons, so it takes the thinking ceiling: only a
            # stated `off` buys the short one.
            timeout = (TIMEOUT_BRIEF if openrouter_reasoning == "off"
                       else TIMEOUT_THINK)
        elif BACKEND == ANTHROPIC:
            timeout = TIMEOUT_THINK  # every effort level may think
        else:
            timeout = TIMEOUT_THINK if think else TIMEOUT_BRIEF
    if BACKEND == "codex":
        text = _codex_exec(prompt, reasoning="high" if think else "medium",
                           timeout=timeout, config=("mcp_servers={}",))
        codex_status = last_codex_status()
        _set_complete_status(
            outcome=codex_status["outcome"],
            response_received=bool(text),
            request_made=True,
            detail=codex_status.get("stderr", ""),
            text_length=len(text),
        )
        return text
    if BACKEND == ANTHROPIC:
        # One stated model serves both flows; the plan pair is OpenRouter's.
        return _anthropic_complete(prompt, timeout=timeout, flow=flow,
                                   max_tokens=max_tokens)
    if BACKEND in (OPENAI_COMPATIBLE, "openrouter"):
        if BACKEND == OPENAI_COMPATIBLE:
            # The entry-point gate, re-applied per call: a direct caller that
            # skipped startup must not reach an endpoint nobody approved.
            try:
                assert_backend_approved()
            except RuntimeError as exc:
                _set_complete_status(outcome="backend_error",
                                     response_received=False,
                                     request_made=False, detail=str(exc))
                return ""
            # Standard chat-completions fields only: `provider` and
            # `reasoning` are OpenRouter's and go nowhere else (#79).
            payload = _openai_chat_payload(
                [{"role": "user", "content": prompt}], model=request_model,
                reasoning_mode=None, options=options, max_tokens=max_tokens)
        else:
            api_key = _openrouter_api_key()
            if not api_key:
                _set_complete_status(outcome="no_api_key",
                                     response_received=False,
                                     request_made=False,
                                     detail="OPENROUTER_API_KEY is unset")
                return ""
            payload = _openai_chat_payload(
                [{"role": "user", "content": prompt}], model=request_model,
                reasoning_mode=openrouter_reasoning, options=options,
                max_tokens=max_tokens, providers=request_providers)
        call_started = time.monotonic()
        data = {}
        try:
            data = _openrouter_request(
                payload, timeout=timeout, flow=flow, model=request_model,
                providers=request_providers)
            if BACKEND == "openrouter":
                _assert_openrouter_response_provider(data, model=request_model)
            content = data["choices"][0]["message"]["content"]
            text = _strip_think(content).strip()
            _set_complete_status(
                outcome="success" if text else "empty_response",
                response_received=bool(text), request_made=True,
                detail="" if text else "model content was empty",
                text_length=len(text),
            )
            return text
        except httpx.HTTPStatusError as exc:
            # A refused key (expired, revoked, out of credit) is a distinct
            # outcome, not a generic backend failure. Only the status code goes
            # into the detail: a body can echo account details.
            # A 429 is a rate limit, not a dead backend: its own outcome.
            typed = _provider_http_outcome(exc)
            if typed is not None:
                outcome, detail = typed
            else:
                outcome = "backend_error"
                detail = f"HTTP {exc.response.status_code}"
            _set_complete_status(outcome=outcome, response_received=False,
                                 request_made=True, detail=detail)
            return ""
        except httpx.TimeoutException as exc:
            # A timeout is NOT a dead backend. The sweep aborts on the first
            # no-response job by design (#178); one slow generation must not
            # be able to trigger that, or a long tail ends the whole run.
            _set_complete_status(outcome="timeout", response_received=False,
                                 request_made=True,
                                 detail=f"{type(exc).__name__}: {exc}")
            return ""
        except Exception as exc:
            _set_complete_status(outcome="backend_error", response_received=False,
                                 request_made=True,
                                 detail=f"{type(exc).__name__}: {exc}")
            return ""
        finally:
            _record_model_call(
                time.monotonic() - call_started,
                data.get("usage") if isinstance(data, dict) else None,
                finish_reason=_openai_finish_reason(data))
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": think,
        "options": options or GROUNDED_OPTS,
        "keep_alive": KEEP_ALIVE,
    }
    call_started = time.monotonic()
    data = {}
    try:
        data = _ollama_chat_post(payload, timeout=timeout)
        content = ((data.get("message") or {}).get("content")) or ""
        text = _strip_think(content).strip()
        _set_complete_status(
            outcome="success" if text else "empty_response",
            response_received=bool(text), request_made=True,
            detail="" if text else "model content was empty",
            text_length=len(text),
        )
        return text
    except httpx.TimeoutException as exc:
        _set_complete_status(outcome="timeout", response_received=False,
                             request_made=True,
                             detail=f"{type(exc).__name__}: {exc}")
        return ""
    except Exception as exc:
        _set_complete_status(outcome="backend_error", response_received=False,
                             request_made=True,
                             detail=f"{type(exc).__name__}: {exc}")
        return ""
    finally:
        _record_model_call(time.monotonic() - call_started, data)


# Read-only tools exposed to the deep-dive researcher. write_insight and the
# plan tools (get_planned_session/get_week_plan) are intentionally excluded —
# the researcher only reads health metrics.
RESEARCHER_TOOLS = ("list_available_metrics", "get_daily_series", "summarize_metric",
                    "compare_periods", "get_intraday", "list_workouts",
                    "get_latest", "get_briefing",
                    # PLAN.md's two central rules are the +15%/week impact ramp
                    # and the 150 bpm HR cap. The weekly deep dive was asked to
                    # judge both while holding neither instrument: workout
                    # duration counts walk breaks (~2x impact) and a session
                    # mean hides time over the cap.
                    "get_impact_volume", "get_hr_zones",
                    "get_sleep_regularity", "get_training_load_detail",
                    "correlate_metrics", "scan_correlations")

# The interactive question path is read-only, but deliberately broader than
# the autonomous researcher. It includes coach/planning and specialist read
# tools so the user's question, rather than a researcher's task template,
# chooses the useful instrument. The surface is bound from
# ``ctx.provider_facing()``; write tools and raw samples are absent by
# construction.
COACH_TOOLS = (
    "list_available_metrics", "get_daily_series", "summarize_metric",
    "compare_periods", "get_intraday", "get_hr_zones", "list_workouts",
    "get_workout_segments", "get_impact_volume", "get_sleep_regularity",
    "get_training_load_detail", "get_run_form", "get_briefing", "get_latest",
    "correlate_metrics", "scan_correlations", "get_planned_session",
    "get_week_plan", "get_plan_overview", "get_subjective", "food_lookup",
    "food_meal_total", "get_weekly_series", "get_block_comparison",
    "get_block_structure",
    "get_weekly_readiness", "get_benchmark_series", "get_monthly_running_power",
    "analyst_query",
    "cite",
)

# Names in COACH_TOOLS that the engine does not implement. A host application
# (the coaching layer, which owns the fitness plan) supplies them with
# :func:`register_tools`. They are declared here so the coach surface stays one
# list, and so a host that forgets to supply them can be told apart from a typo:
# a name that is neither an engine tool, a synthetic tool, a registered host
# tool nor declared here is a defect and raises (see ``_check_include``).
HOST_SUPPLIED_TOOLS = ("get_planned_session", "get_week_plan", "get_plan_overview")


class UnregisteredToolError(ValueError):
    """An ``include`` list names a tool nothing registers (issue #555).

    Before this existed the name simply vanished from the schema list, so the
    model was offered a smaller surface than the code claimed and nothing said
    so.
    """


# Host-supplied tools: name -> unbound ``fn(ctx, ...)``, in the same shape as the
# engine's own tools. Process-wide by design, and safe to be: what is stored is
# the UNBOUND function, never a vault. ``_registry`` binds it to one session's
# provider-facing context on every call, exactly as it does the engine tools, so
# the T-003 property (no ambient vault) is untouched.
_HOST_TOOLS: dict = {}
_HOST_TOOLS_LOCK = threading.Lock()
_HOST_MISSING_ANNOUNCED: set = set()


def register_tools(*fns) -> tuple:
    """Register host tools for the coach/ask paths. Idempotent; returns names.

    Each ``fn`` takes the vault context first, like every engine tool, and is
    bound to the session's ``provider_facing()`` context when a registry is
    built, so a host tool gets no capability an engine tool does not. A
    registered tool passes through ``_ledgered`` with the engine tools: its
    result is a ledger record, and its leaves are candidates for the fact set
    and the verifier like any other tool's.

    Registering an engine tool's name, or a different function under a name
    already registered, raises: a silent override would change what an
    engine-tested tool does.
    """
    from . import mcp_server as S
    engine_names = {fn.__name__ for fn in S._TOOLS}
    names = []
    with _HOST_TOOLS_LOCK:
        for fn in fns:
            name = fn.__name__
            if name in engine_names:
                raise ValueError(
                    f"host tool {name!r} collides with an engine tool")
            if name in (ANALYST_QUERY_NAME, EVIDENCE_CITE_NAME):
                raise ValueError(f"host tool {name!r} collides with a "
                                 "synthetic tool")
            existing = _HOST_TOOLS.get(name)
            if existing is not None and existing is not fn:
                raise ValueError(
                    f"host tool {name!r} is already registered by another "
                    "function")
            _HOST_TOOLS[name] = fn
            names.append(name)
    return tuple(names)


def unregister_tools(*names) -> None:
    """Remove host tools by name (test isolation). Unknown names are ignored."""
    with _HOST_TOOLS_LOCK:
        for name in names:
            _HOST_TOOLS.pop(name, None)
        _HOST_MISSING_ANNOUNCED.clear()


def registered_host_tools() -> tuple:
    """The names of the currently registered host tools, sorted."""
    with _HOST_TOOLS_LOCK:
        return tuple(sorted(_HOST_TOOLS))


def missing_host_tools(names=HOST_SUPPLIED_TOOLS) -> tuple:
    """Those of ``names`` no host has registered."""
    with _HOST_TOOLS_LOCK:
        return tuple(n for n in names if n not in _HOST_TOOLS)


def require_host_tools(names=HOST_SUPPLIED_TOOLS) -> None:
    """Raise :class:`UnregisteredToolError` unless a host registered ``names``.

    For a host application's startup, not for the request path. The engine on
    its own legitimately has none of these tools, so it cannot itself treat
    their absence as an error; a host that promises the coach surface can.
    Refusing to start is a deploy failure someone sees, where the alternative
    is a running service whose answers quietly know nothing of the plan.
    """
    missing = missing_host_tools(names)
    if missing:
        raise UnregisteredToolError(
            "host tools not registered: " + ", ".join(missing)
            + " (call llm.register_tools before serving the coach surface)")


# Engine tools a host has explicitly chosen to REPLACE (issue #650): name ->
# unbound ``fn(ctx, ...)`` with the same name as the engine tool it stands in
# for. Opt-in and separate from ``_HOST_TOOLS`` on purpose: ``register_tools``
# keeps refusing engine names, so an engine-tested tool can only change through
# this explicit call. Like ``_HOST_TOOLS`` it stores the UNBOUND function, so no
# vault is held process-wide.
_REPLACEMENT_TOOLS: dict = {}


def register_replacement(fn) -> str:
    """Replace one ENGINE tool on the ask path. Returns the replaced name.

    ``fn`` must carry the name of an engine tool and take the vault context
    first, like that tool. A host uses this when a tool's fixed default must
    be overridden by the host's own configuration, without forking the engine.
    The replacement's schema and description come from its own signature and
    docstring. It is bound to the session's ``provider_facing()`` context and
    passes through ``_ledgered`` exactly as any other tool does: it is
    registered in the same registry dict that ``_registry`` returns, and that
    dict is what ``_ledgered`` wraps on the ask and research paths.

    Refuses a name that is not an engine tool (use :func:`register_tools` for
    new tools), and refuses a different function under a name already
    replaced. Registering the same function again is idempotent.
    """
    from . import mcp_server as S
    name = fn.__name__
    if name not in {f.__name__ for f in S._TOOLS}:
        raise ValueError(
            f"{name!r} is not an engine tool; use register_tools")
    with _HOST_TOOLS_LOCK:
        existing = _REPLACEMENT_TOOLS.get(name)
        if existing is not None and existing is not fn:
            raise ValueError(
                f"replacement for {name!r} is already registered by another "
                "function")
        _REPLACEMENT_TOOLS[name] = fn
    return name


def unregister_replacements(*names) -> None:
    """Restore engine tools by name (test isolation). Unknown names are ignored."""
    with _HOST_TOOLS_LOCK:
        for name in names:
            _REPLACEMENT_TOOLS.pop(name, None)


def registered_replacements() -> tuple:
    """The engine tool names currently replaced by a host, sorted."""
    with _HOST_TOOLS_LOCK:
        return tuple(sorted(_REPLACEMENT_TOOLS))


def _check_include(include, *, engine_names) -> None:
    """Raise for an ``include`` name that nothing could ever register.

    Deliberately narrow. ``analyst_query`` and ``cite`` are synthetic and
    conditional (``cite`` exists only when a citation seam is passed). Names in
    ``HOST_SUPPLIED_TOOLS`` are legitimately absent from an engine with no host.
    Everything else must be an engine tool or a registered host tool.
    """
    if include is None:
        return
    known = (set(engine_names) | set(_HOST_TOOLS) | set(HOST_SUPPLIED_TOOLS)
             | {ANALYST_QUERY_NAME, EVIDENCE_CITE_NAME})
    unknown = sorted(set(include) - known)
    if unknown:
        raise UnregisteredToolError(
            "include names tools that are not registered: "
            + ", ".join(unknown))
    absent = tuple(n for n in include
                   if n in HOST_SUPPLIED_TOOLS and n not in _HOST_TOOLS)
    if absent and absent not in _HOST_MISSING_ANNOUNCED:
        # Once per distinct set per process, to stderr only: on a bare engine
        # this is the normal state, and touching last_loop_status here would
        # be overwritten by the very next model call anyway.
        _HOST_MISSING_ANNOUNCED.add(absent)
        try:
            print("[llm.host_tools_unregistered] the tool surface omits "
                  + ", ".join(absent) + ": no host registered them",
                  file=sys.stderr, flush=True)
        except Exception:
            pass


ANALYST_QUERY_NAME = "analyst_query"
EVIDENCE_CITE_NAME = "cite"
_CITE_QUERY_ALLOWED_RE = re.compile(r"[^\w\s_\-'’.,%/]+", re.UNICODE)
_ANALYST_QUERY_SCHEMA = {
    "type": "function",
    "function": {
        "name": ANALYST_QUERY_NAME,
        "description": "Run a validated analyst query against the health vault.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
            "additionalProperties": False,
        },
    },
}

_EVIDENCE_CITE_SCHEMA = {
    "type": "function",
    "function": {
        "name": EVIDENCE_CITE_NAME,
        "description": (
            "Retrieve published literature and evidence passages relevant to "
            "the question. This reaches the evidence corpus, not the user's "
            "health vault."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 5},
                "doc_id": {"type": ["string", "null"]},
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    },
}


def _analyst_tool(question: str, *, analyst_query_fn=None) -> dict:
    """Dispatch the in-process analyst seam, never the codex MCP server."""
    if analyst_query_fn is None:
        return {"refused": True,
                "reason": "analyst_query is unavailable on this tool path"}
    if not isinstance(question, str) or not question.strip():
        return {"refused": True, "reason": "question must be a non-empty string"}
    return analyst_query_fn(question.strip())


def _citation_tool(question: str, *, k=5, doc_id=None, citation_fn=None) -> dict:
    """Dispatch evidence retrieval after removing model query syntax."""
    if citation_fn is None:
        return {"refused": True,
                "reason": "cite is unavailable on this tool path"}
    if not isinstance(question, str) or not question.strip():
        return {"refused": True, "reason": "question must be a non-empty string"}
    # The corpus API intentionally rejects FTS/query syntax. The chat model
    # receives a natural-language question, so the tool boundary owns the
    # lossy removal of punctuation such as the final question mark.
    query = _CITE_QUERY_ALLOWED_RE.sub(" ", question).strip()
    if not query:
        return {"refused": True, "reason": "question has no searchable terms"}
    return citation_fn(query, k=k, doc_id=doc_id)


def _registry(ctx, include=None, *, analyst_query_fn=None,
              citation_fn=None) -> dict:
    """{name: (callable, ollama_schema)} for one session's selected tools,
    sourced from real FastMCP tool objects so schemas can't drift from the
    signatures/docstrings.

    Deliberately NOT cached. The callables close over `ctx`, so a process-wide
    memo would hand a later session the earlier session's vault — which is the
    whole defect T-003 removed. Building costs one FastMCP construction per
    research run, against a run that then spends minutes in a model."""
    from . import mcp_server as S
    # Narrowed here, once, rather than trusted to each tool: the researcher's
    # answers go to a model provider, so it gets a session without RAW_SAMPLES
    # and without WRITE. A tool cannot forget a capability it was never handed.
    selected = frozenset(RESEARCHER_TOOLS if include is None else include)
    _check_include(include, engine_names={fn.__name__ for fn in S._TOOLS})
    host_selected = frozenset(n for n in selected if n in _HOST_TOOLS)
    with _HOST_TOOLS_LOCK:
        # A replaced engine tool is built from the host's function, not from
        # the engine server, so the engine's copy is never constructed for it.
        replaced_selected = frozenset(
            n for n in selected if n in _REPLACEMENT_TOOLS)
        replacement_fns = [_REPLACEMENT_TOOLS[n]
                           for n in sorted(replaced_selected)]
    # analyst_query is deliberately not an MCP tool. Analyst mode is exempt
    # from the provider-boundary raw-sample guarantee until its service is
    # separately mediated; keeping it out of build_server preserves that
    # boundary's existing scope and keeps the codex subprocess unable to see it.
    mcp_selected = (selected - {ANALYST_QUERY_NAME} - host_selected
                    - replaced_selected)
    provider_ctx = ctx.provider_facing()
    server = S.build_server(provider_ctx, name="health-deepdive",
                            include=mcp_selected)
    registry = {t.name: (t.fn, {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description or "",
            "parameters": t.parameters,
        },
    }) for t in server._tool_manager.list_tools()}
    if host_selected or replacement_fns:
        # Same construction as the engine tools above (a real FastMCP object,
        # so the schema comes from the signature and docstring), bound to the
        # same provider-facing context. Replacements take the place of the
        # engine tool of the same name in the registry.
        from mcp.server.fastmcp import FastMCP
        host_server = FastMCP("health-host-tools")
        with _HOST_TOOLS_LOCK:
            host_fns = [_HOST_TOOLS[n] for n in sorted(host_selected)]
        for fn in host_fns + replacement_fns:
            host_server.tool()(S._bind(fn, provider_ctx))
        registry.update({t.name: (t.fn, {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.parameters,
            },
        }) for t in host_server._tool_manager.list_tools()})
    if ANALYST_QUERY_NAME in selected:
        registry[ANALYST_QUERY_NAME] = (
            lambda question: _analyst_tool(
                question, analyst_query_fn=analyst_query_fn),
            _ANALYST_QUERY_SCHEMA,
        )
    if EVIDENCE_CITE_NAME in selected and citation_fn is not None:
        registry[EVIDENCE_CITE_NAME] = (
            lambda question, k=5, doc_id=None: _citation_tool(
                question, k=k, doc_id=doc_id, citation_fn=citation_fn),
            _EVIDENCE_CITE_SCHEMA,
        )
    return registry


def tool_schemas(ctx, include=None, *, citation_fn=None) -> list[dict]:
    """Tool schemas for one provider-facing surface."""
    if citation_fn is None:
        registry = _registry(ctx, include=include)
    else:
        registry = _registry(ctx, include=include, citation_fn=citation_fn)
    return [schema for _, schema in registry.values()]


class ResearchResponse(str):
    """String-compatible researcher response with its structured claim channel."""

    def __new__(cls, text: str = "", claims=None):
        obj = super().__new__(cls, text or "")
        obj.text = text or ""
        obj.claims = claims if isinstance(claims, list) else None
        return obj

    def as_dict(self) -> dict:
        return {"text": self.text, "claims": self.claims}

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.as_dict()[key]
        return super().__getitem__(key)


def _research_response(raw) -> ResearchResponse:
    """Parse the shared {text, claims} channel without adding a tokenizer."""
    from .agents import split_claim_channel

    if isinstance(raw, ResearchResponse):
        return raw
    text, claims = split_claim_channel(raw or "")
    return ResearchResponse(text, claims)


_RESEARCH_CLAIM_INSTRUCTIONS = (
    "\n\nRESEARCH CLAIM CHANNEL: When you finish, return a JSON object with keys "
    "text and claims. text is the prose answer. claims is a list of the same "
    "scoped objects used by the coach: {metric, period, field, value}; "
    "`value` may be the exact number or exact string from a Python-owned "
    "`presentation` leaf. Each research claim must additionally include "
    "source {sequence, path}. The "
    "sequence is the _ledger.sequence shown in the tool result. The path must "
    "be the exact JSON path in the ledger, rooted as $.result... or "
    "$.arguments.... Name the field and metric that the path actually contains; "
    "EXCEPTION - a row published by list_workouts carries workout_key and "
    "belongs to no metric series: for a number taken from such a row omit "
    "metric entirely. Naming a metric there is refused, and a per-session "
    "workout value must never be relabelled as a daily-metric series. "
    "For period, copy one of the exact strings in "
    "_ledger.period_vocabulary[*].claim_period verbatim; do not compose an ISO "
    "range or reinterpret the ledger's internal period.end. A structured period "
    "dict may be copied only when it is present in the published vocabulary. "
    "do not use prose to infer a source. Derived claims use operation and "
    "operands, with every operand carrying its own source. Do not report a "
    "number in text unless its claim is present.\n"
    "`get_weekly_series` publishes each row's inclusive Monday-Sunday `period` "
    "as `YYYY-MM-DD:YYYY-MM-DD`; copy that exact string into a claim and "
    "never invent a period from `week_start`. "
    "Metric ownership is per field: inherit a row's `metric` only for its own "
    "series-value leaves (`mean`, `median`, `min`, `max`, `std`, `latest`, "
    "`sum`, `recent_avg`, `baseline_avg`, `delta_pct`, `slope_per_week`) or a "
    "leaf whose field is exactly that metric; never inherit it for context "
    "fields such as `n_days`, `rho`, `sd_day`, `mdc95`, `unit`, dates, day "
    "counts, or other siblings. "
    "`get_subjective` keeps flat day fields and adds `period` equal to the day "
    "plus `field_metrics` for the non-null rating fields (`stress`, `soreness`, "
    "`energy`, `sleep_quality`) and drink counts (`caffeine_drinks`, "
    "`alcohol_drinks`); cite the direct field with its mapped metric "
    "(`subjective_*` for a rating, the drink metric of the same name for a "
    "count), and omit `metric` for fields absent from `field_metrics`. "
    "`list_workouts` publishes full-range per-type counts as "
    "`workout_counts: [{type, count}]`; cite the `count` leaf at its exact "
    "path with `metric` omitted, and never count the possibly truncated "
    "`workouts` rows. "
    + _CLAIM_CONTRACT.metricless_claim_instruction_sentence()
)


# ---------------------------------------------------------------------------
# submit_answer — the claim channel as a typed tool call rather than as prose.
#
# The ask path used to terminate by parsing the model's final free-text message
# for a {text, claims} JSON object. With reasoning off the model frequently
# emitted bare prose (sometimes with a visible chain-of-thought preamble), so
# `claims` came back None, every figure was unsupported and the user got
# "Answer withheld" — a claim-CHANNEL failure, not a capability failure.
#
# This is a SYNTHETIC terminal tool. It is deliberately NOT in `_registry`: it
# reads nothing, touches no vault, and must never be wrapped by `_ledgered`,
# because a ledger entry for it would hand the model a way to satisfy the ask
# gate's "no tool-call ledger" refusal without ever reading data. The prose
# instructions still teach the claim grammar; the schema only guarantees the
# channel is PRESENT and TYPED. Encoding the full grammar in JSON Schema would
# move a verification decision out of Python, which is the one rule.
# ---------------------------------------------------------------------------

SUBMIT_ANSWER_NAME = "submit_answer"

# A SERIALISATION hint, not validation. `claims` used to be
# `{"type": "object"}` with no properties at all, and providers serialising an
# untyped object array frequently handed the array back as a *string* of
# malformed JSON (measured 2026-08-28: `{"sequence":  ript 19, ...}`, the token
# `ript` injected mid-JSON, which cost 3 of 6 retry attempts entirely). Naming
# the keys gives the provider's structured-output machinery a shape to fill.
#
# Deliberately absent: every `required`, enum, format and constraint. Nothing
# here decides whether a claim is TRUE, or even whether it is legal — the claim
# grammar stays in prose and the verdict stays in Python's verifier. `metric`
# in particular MUST stay omittable: the grammar requires omitting it for
# list_workouts rows. `period` and `value` carry no `type` because both are
# legitimately several JSON types (period is a string or null; value is a
# number or a string), and a type here would refuse a legal claim at the wire
# instead of at the gate.
CLAIM_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "metric": {
            "type": "string",
            "description": ("The metric key this number belongs to. OMIT it "
                            "where the claim grammar says to."),
        },
        "period": {
            "description": ("The display period the number covers, copied "
                            "verbatim from the tool result."),
        },
        "field": {
            "type": "string",
            "description": "The field within the result that holds the value.",
        },
        "value": {
            "description": ("The number exactly as the tool published it, not "
                            "rounded or recomputed."),
        },
        "source": {
            "type": "object",
            "description": ("The tool-call ledger record this number was read "
                            "from."),
            "properties": {
                "sequence": {
                    "type": "integer",
                    "description": ("The _ledger.sequence of the call that "
                                    "returned this number."),
                },
                "path": {
                    "type": "string",
                    "description": ("The exact JSON path within that call's "
                                    "result, e.g. $.result.mean."),
                },
            },
        },
    },
}

SUBMIT_ANSWER_TOOL = {
    "type": "function",
    "function": {
        "name": SUBMIT_ANSWER_NAME,
        "description": (
            "Deliver your final answer. Call this INSTEAD of writing a final "
            "message — do not write the answer as JSON in a message. Calling "
            "it ends the conversation. It reads no data: call the read-only "
            "data tools first, then call this once with the prose and the "
            "claims backing every number in it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The coach prose the user will read.",
                },
                "claims": {
                    "type": "array",
                    "description": (
                        "One claim object per number in text, in the claim "
                        "grammar given in the instructions. Send an empty "
                        "array only if text states no number at all."
                    ),
                    "items": CLAIM_ITEM_SCHEMA,
                },
            },
            "required": ["text", "claims"],
        },
    },
}


def _submit_answer_call(calls) -> dict | None:
    """The terminal ``submit_answer`` call in one assistant turn, if any.

    Scanned across the WHOLE turn before any tool runs. A model that calls a
    data tool and ``submit_answer`` in the same turn wrote its answer without
    ever seeing that tool's result, so running the data tool first would put a
    ledger entry behind an answer it cannot have supported. Terminating instead
    leaves the ledger honest and lets the gate refuse on the evidence.
    """
    for call in calls or []:
        if ((call.get("function") or {}).get("name")) == SUBMIT_ANSWER_NAME:
            return call
    return None


# --------------------------------------------------------------------------
# The repair turn — a malformed submit_answer as a tool error, not a dead end
#
# Measured 2026-08-28 over eight ask-battery runs (reasoning off,
# deepseek-v4-flash-0731 on coreweave/fp8): 24 of 26 loop failures were the
# claims channel arriving malformed —
# submit_answer_unparseable_claims 21, submit_answer_bad_claims 3 — and
# `no_model_response` was the most common outcome of every arm. The corruption
# is not double-encoding of valid JSON: it is garbage injected mid-JSON, e.g.
# `{"sequence":  ript 19, "path": "$.result.points[2].value"}` at char 555.
#
# The model usually gets the CONTENT right (one measured attempt filed 11
# well-formed claims and the retry corrupted a similar set), so this is a
# SERIALISATION failure, not a reasoning one — which is why the fix is to say
# what was malformed and let the model re-emit, inside the same loop, as
# ordinary tool-error handling. It is far cheaper than `chat.answer_question`'s
# whole second attempt.
#
# What the repair deliberately does NOT do: nothing here filters, coerces,
# pre-validates or reconstructs a claim. A repaired submit_answer is not
# evidence of anything — its claims go to _verify_ask_answer exactly as an
# uncorrupted one's would, and a submit-only answer is still refused for an
# empty ledger. Python still owns the truth.
# --------------------------------------------------------------------------

# The excerpt shown around a JSON failure offset. Small on purpose: the offset
# is genuinely useful for repair, but pasting the whole corrupt payload back is
# large, is corrupt, and invites the same garbage a second time.
SUBMIT_ANSWER_EXCERPT_CHARS = 60

# Repairs allowed per loop. Bounded so it is impossible to spend the whole turn
# budget re-asking for a well-formed channel; the measured failure is one bad
# serialisation, not an endless one.
SUBMIT_ANSWER_REPAIR_BUDGET = 2

_SUBMIT_ANSWER_REPAIR_SHAPE = (
    "Required shape: call submit_answer again with exactly two arguments — "
    "`text`, a string of coach prose, and `claims`, a JSON ARRAY of claim "
    "objects (not a string containing an array, not an object). Re-send the "
    "same answer, correctly encoded."
)


def _json_error_excerpt(raw, exc) -> str:
    """The text around a JSONDecodeError's offset, or "" when there is none."""
    pos = getattr(exc, "pos", None)
    if not isinstance(raw, str) or not isinstance(pos, int):
        return ""
    half = SUBMIT_ANSWER_EXCERPT_CHARS // 2
    start = max(0, pos - half)
    end = min(len(raw), pos + half)
    return (f" The text around character {pos} is: "
            f"{'...' if start > 0 else ''}{raw[start:end]}"
            f"{'...' if end < len(raw) else ''}")


def _submit_answer_repair(problem: str, excerpt: str = "") -> str:
    """The corrective tool result handed back for one malformed shape."""
    return ("submit_answer was NOT accepted and your answer was not delivered: "
            f"{problem}{excerpt} {_SUBMIT_ANSWER_REPAIR_SHAPE}")


def _submit_answer_decode(call: dict):
    """Decode one ``submit_answer`` call, without announcing anything.

    Returns ``(response, event, detail, repair)``. ``response`` is None exactly
    when the channel's SHAPE was rejected, and ``repair`` then carries the
    corrective text for the model. A well-formed but empty-text call is not a
    shape failure: it returns its response and the ``tool_loop_empty_answer``
    event, with no repair, exactly as before.

    The claims are passed through UNTOUCHED — not filtered, repaired, coerced
    or pre-validated. Verification belongs to Python's gate downstream, and a
    ``submit_answer`` call is never itself evidence of grounding.
    """
    args = (call.get("function") or {}).get("arguments")
    if args is None:
        args = {}
    if isinstance(args, str):
        raw_args = args
        try:
            args = json.loads(args)
        except Exception as exc:
            return (None, "submit_answer_unparseable_arguments",
                    f"{type(exc).__name__}: {exc}",
                    _submit_answer_repair(
                        "its arguments were not valid JSON "
                        f"({type(exc).__name__}: {exc}).",
                        _json_error_excerpt(raw_args, exc)))
    if not isinstance(args, dict):
        return (None, "submit_answer_bad_arguments",
                f"arguments decoded to {type(args).__name__}, not an object",
                _submit_answer_repair(
                    f"its arguments decoded to {type(args).__name__}, not an "
                    "object."))
    text = args.get("text")
    claims = args.get("claims")
    if not isinstance(text, str):
        return (None, "submit_answer_bad_text",
                f"text was {type(text).__name__}, not a string",
                _submit_answer_repair(
                    f"`text` was {type(text).__name__}, not a string."))
    if isinstance(claims, str):
        # Measured 2026-08-28: 3 of 6 ask-battery questions arrived with the
        # claims ARRAY double-encoded — a JSON string nested inside the
        # already-JSON `arguments` string. Decoding it is a WIRE concern and
        # not a verification one: `arguments` is decoded three lines up by the
        # same call, and the result still goes to _verify_ask_answer untouched.
        # This does not loosen a gate; a claim that decodes is still a claim
        # that must survive Python, and an empty or bogus one still fails there.
        raw_claims = claims
        try:
            claims = json.loads(claims)
        except Exception as exc:
            return (None, "submit_answer_unparseable_claims",
                    f"claims was a string that is not JSON: "
                    f"{type(exc).__name__}: {exc}",
                    _submit_answer_repair(
                        "`claims` arrived as a string, and that string was not "
                        f"valid JSON ({type(exc).__name__}: {exc}).",
                        _json_error_excerpt(raw_claims, exc)))
    if not isinstance(claims, list):
        return (None, "submit_answer_bad_claims",
                f"claims was {type(claims).__name__}, not a list",
                _submit_answer_repair(
                    f"`claims` was {type(claims).__name__}, not an array."))
    if not text.strip():
        return (ResearchResponse(text, claims), "tool_loop_empty_answer",
                "submit_answer carried no text", None)
    return (ResearchResponse(text, claims), None, "", None)


# ---------------------------------------------------------------------------
# OpenAI dialect (#128) — the shape the openrouter backend's tool path speaks.
#
# There is no provider-neutral loop that openrouter opted out of: below this
# point there was an Ollama loop and a codex loop. Ollama posts its own dialect
# to /api/chat (`think`, `options`, `keep_alive`) and keys a tool result by
# `tool_name`; OpenAI/OpenRouter post to /chat/completions and key a tool result
# by `tool_call_id` — the id of one specific call inside the assistant turn.
# These helpers are the whole of the difference; the loops themselves are shared,
# so the turn limit, deadline, compaction, stall detection and
# "return empty rather than something wrong" contract are the same code on
# every backend.
# ---------------------------------------------------------------------------

def _openai_sampling(options: dict | None, *, max_tokens: int | None = None,
                     keys: tuple[str, ...] = _DEFAULT_WIRE_PROFILE.sampling_keys
                     ) -> dict:
    """The subset of an Ollama sampling profile the OpenAI wire accepts.

    ``keys`` narrows that subset for an OpenRouter model whose endpoints do not
    list every sampling parameter (OPENROUTER_WIRE_PROFILES); ``max_tokens`` is
    a completion cap, not sampling, and is sent whatever ``keys`` says.
    """
    source = options or GROUNDED_OPTS
    sampling = {key: source[key] for key in keys if key in source}
    if max_tokens is not None:
        sampling["max_tokens"] = max_tokens
    return sampling


def _derived_ledger_path(scratch_path, ledger_path):
    """The run's ledger path: the caller's explicit one, else the scratchpad's
    sibling. ``agent_loop`` reads the artifact back by exactly this name, so the
    MCP config and the local transports have to derive it identically."""
    if ledger_path:
        return ledger_path
    if scratch_path:
        stem, _ = os.path.splitext(scratch_path)
        return stem + "_ledger.jsonl"
    return None


def _ledgered(reg: dict, ledger_path) -> dict:
    """Wrap a local tool registry in the MCP server's call ledger.

    The MCP server owns the canonical wrapper. Reuse it for the local transports
    so every backend produces the same append-only provenance — a research claim
    cites `_ledger.sequence`, and a claim that cannot cite one is dropped.
    """
    if not ledger_path:
        return reg
    from .deepdive_mcp import _CallLedger, _ledger_wrapper
    ledger = _CallLedger(ledger_path)
    return {name: (_ledger_wrapper(name, fn, ledger), schema)
            for name, (fn, schema) in reg.items()}


# ---------------------------------------------------------------------------
# The ledger index — what Python already knows, told to the model
# ---------------------------------------------------------------------------
# Measured 2026-08-28: /v1/ask files structurally perfect claims that cite the
# WRONG tool call. One attempt cited sequence 13 for sleep_time_in_bed and
# sequence 2 for sleep_asleep across a 13-call conversation; 11 well-formed
# claims verified 2. The model is being asked to REMEMBER, over a dozen turns,
# which call returned which metric. Python wrote the ledger and knows exactly.
#
# So it is computed here from the ledger Python wrote, never from anything the
# model said, and derived with deepdive_verify._ledger_scopes — the very
# function _resolve_ledger_value consults to decide what is citable. A second
# scope extractor would drift from the verifier, and a vocabulary the model
# cannot read is #93 one layer up.
#
# Only `result`-rooted leaves are listed. `_ledger_scopes` also walks
# `arguments`, but _resolve_ledger_value REFUSES an $.arguments path outright,
# so showing one would be teaching a citation that is rejected by construction.

# Per-record cap. A single record can publish hundreds of leaves — a daily
# series is three leaves per point — and the index is re-sent every turn, so an
# uncapped dump is the context cost this is meant to save. 24 covers every
# scalar-summary tool's full leaf set (the miscitations measured were all on
# summary scalars, which sit at the front of a record), while a long series is
# sampled rather than pasted. Truncation is stated in the text, never silent:
# the model is told how many leaves it cannot see and that calling the tool
# again is how to get one.
LEDGER_INDEX_MAX_LEAVES = 24

_LEDGER_INDEX_HEADER = (
    "LEDGER INDEX — computed by the server from the tool-call ledger, not by "
    "you, and authoritative. It lists every value each call published and the "
    "exact path that reaches it. When you cite a number, copy its sequence and "
    "path from the line below that carries it. Do not cite a sequence from "
    "memory, and do not cite one that is not listed here."
)


def _ledger_index_value(value) -> str:
    """One published value, rendered short enough to sit on an index line."""
    try:
        text = value if isinstance(value, str) else json.dumps(value)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _ledger_index_leaf(entry: dict) -> str:
    """One citable leaf: what it is, what it says, and how to cite it."""
    parts = []
    if not _CLAIM_CONTRACT.is_metricless_metric(entry.get("metric")):
        parts.append(f"metric={entry['metric']}")
    if entry.get("period"):
        parts.append(f"period={entry['period']}")
    parts.append(f"field={entry.get('field')}")
    parts.append(f"value={_ledger_index_value(entry.get('value'))}")
    parts.append(f"path={entry.get('path')}")
    return " ".join(parts)


def _ledger_index_text(ledger_path) -> str:
    """Index every ledger record written so far. "" when there is nothing yet.

    Follows the verifier's rule (``chat._read_ledger``): the index lists records
    only if the WHOLE file decodes. One undecodable line (a torn tail, a
    corrupt record) yields no index and one log line, because the verifier then
    accepts no citation at all and an index of the surviving records would
    invite the model to cite what will be refused. Never raises: an unreadable
    ledger yields no index rather than losing the conversation to a file error.
    """
    from .deepdive_verify import _ledger_scopes

    records: list[dict] = []
    try:
        with open(os.fspath(ledger_path), encoding="utf-8") as fh:
            ledger_lock.lock_for_read(fh)  # waits out an append in progress (#116)
            for line in fh:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError as exc:  # JSONDecodeError, UnicodeDecodeError
                    _announce("ledger_index_undecodable",
                              f"{type(exc).__name__}: {exc}; the index is empty "
                              "because the verifier reads no records from a "
                              "ledger with an undecodable line")
                    return ""
                if isinstance(record, dict):
                    records.append(record)
    except FileNotFoundError:
        return ""
    except ValueError as exc:  # a whole-file decode failure raised by the read
        _announce("ledger_index_undecodable", f"{type(exc).__name__}: {exc}")
        return ""
    except OSError as exc:
        _announce("ledger_index_unreadable", f"{type(exc).__name__}: {exc}")
        return ""
    if not records:
        return ""

    lines = [_LEDGER_INDEX_HEADER]
    for record in records:
        lines.append(f"sequence {record.get('sequence')} — "
                     f"{record.get('tool_name')}")
        if record.get("result_elided"):
            lines.append("  (result was too large to record; nothing in this "
                         "call is citable — call a narrower query)")
            continue
        try:
            entries = [scope for scope in _ledger_scopes(record)
                       if scope.get("kind") == "result"]
        except Exception as exc:  # a malformed record must not kill the loop
            _announce("ledger_index_scope_error", f"{type(exc).__name__}: {exc}")
            continue
        if not entries:
            lines.append("  (published no citable value)")
            continue
        for entry in entries[:LEDGER_INDEX_MAX_LEAVES]:
            lines.append("  " + _ledger_index_leaf(entry))
        hidden = len(entries) - LEDGER_INDEX_MAX_LEAVES
        if hidden > 0:
            lines.append(f"  ... and {hidden} more citable values in this call "
                         f"are NOT listed (the index shows at most "
                         f"{LEDGER_INDEX_MAX_LEAVES} per call); call the tool "
                         "again with a narrower query to cite one of them")
    return "\n".join(lines)


# The backends served by the in-process OpenAI-dialect loop (#128, #79). The
# anthropic backend is one of them because the loop's HISTORY is in that shape;
# _openrouter_post hands it to the native transport, which translates it.
_OPENAI_DIALECT_BACKENDS = frozenset({"openrouter", OPENAI_COMPATIBLE,
                                      ANTHROPIC})


def _openrouter_ready(on_log=None) -> bool:
    """D15 gate and credential check for the OpenAI-dialect tool path.

    The gate is :func:`assert_backend_approved` itself, called here rather than
    reimplemented, so this transport cannot become a way around the provider pin
    or the endpoint-host check (#76, #104, #138). The loops promise never to
    raise, so a refusal is announced instead of propagating — loudly, because a
    silent empty return is the defect #128 is about.
    """
    try:
        assert_backend_approved()
    except Exception as exc:
        _announce(f"{BACKEND or 'unset'}_not_approved", str(exc), on_log=on_log)
        return False
    if BACKEND in (OPENAI_COMPATIBLE, ANTHROPIC):
        # A key is optional on the first (a local server usually takes none);
        # on the second the gate above has already required it.
        return True
    if not _openrouter_api_key():
        _announce("openrouter_no_api_key",
                  "OPENROUTER_API_KEY is unset; no request was made", on_log=on_log)
        return False
    return True


def _openai_chat_payload(messages: list[dict], *, model: str,
                         reasoning_mode: str | None, options: dict | None,
                         max_tokens: int | None, tools=None,
                         providers: str | None = None,
                         cache: bool = False) -> dict:
    """The JSON body of one OpenAI-dialect chat request.

    ``reasoning_mode`` is the stated OpenRouter mode, and ``None`` selects the
    standard-fields dialect of the bring-your-own endpoint: there ``reasoning``
    and ``provider`` are OpenRouter's private fields and go nowhere else (#79).
    ``providers`` is handed to :func:`_openrouter_provider` unchanged (``None``
    meaning the process pin), and the block is added only when it is non-empty.
    Key order is part of the wire and is kept: model, messages, stream,
    reasoning, sampling, tools, tool_choice, cache_control, provider.

    On OpenRouter the model's wire profile (OPENROUTER_WIRE_PROFILES) decides
    which sampling keys are sent and whether ``cache`` -- the caller saying the
    prefix will be sent again -- adds the top-level ``cache_control``. The
    bring-your-own endpoint keeps the default profile whatever its model is
    named: that table describes OpenRouter's endpoints, not the operator's.
    """
    openrouter = reasoning_mode is not None
    profile = (_openrouter_wire_profile(model) if openrouter
               else _DEFAULT_WIRE_PROFILE)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if openrouter:
        payload["reasoning"] = _openrouter_reasoning_field(reasoning_mode)
    payload.update(_openai_sampling(options, max_tokens=max_tokens,
                                    keys=profile.sampling_keys))
    if tools:
        payload["tools"] = list(tools)
        payload["tool_choice"] = "auto"
    if cache and profile.explicit_cache:
        payload["cache_control"] = {"type": "ephemeral"}
    if openrouter:
        provider = _openrouter_provider(providers)
        if provider:
            payload["provider"] = provider
    return payload


def _openrouter_post(messages: list[dict], *, tools, timeout, options=None,
                     max_tokens: int | None = None):
    """One OpenAI-dialect chat turn. Returns (assistant message, prompt tokens).

    Transport, headers, provider pin and error handling mirror ``complete()``'s
    openrouter branch, which is the working reference for this wire. The
    explicit ``HA_OPENROUTER_REASONING`` setting controls the reasoning field;
    ``think`` is not sent on this dialect. Raises on transport error or
    non-200; the loops own the degrade-to-empty contract.
    """
    if tools:
        # A tool turn used to omit the completion cap entirely, and one
        # measured turn spent 43,001 reasoning tokens. Bound the whole
        # completion; the reasoning level itself stays the global knob.
        max_tokens = max_tokens or TOOL_LOOP_MAX_TOKENS
    if BACKEND == ANTHROPIC:
        return _anthropic_post(_payload_messages(messages), tools=tools,
                               timeout=timeout, flow="tool_loop",
                               max_tokens=max_tokens)
    openrouter = BACKEND != OPENAI_COMPATIBLE
    wire_messages = _payload_messages(messages)
    if openrouter:
        model, providers = OPENROUTER_MODEL, OPENROUTER_PROVIDERS
        reasoning_mode = _openrouter_reasoning_mode()
    else:
        # Standard fields only; OpenRouter's go to OpenRouter alone (#79).
        model, providers = OPENAI_COMPAT_MODEL, ""
        reasoning_mode = None
    # Every caller here is a multi-turn loop, so a tool turn's prefix is sent
    # again on the next turn: the case the explicit cache is for.
    payload = _openai_chat_payload(
        wire_messages, model=model, reasoning_mode=reasoning_mode,
        options=options, max_tokens=max_tokens, tools=tools,
        cache=bool(tools))
    replay_reasoning = (openrouter
                        and _openrouter_wire_profile(model).replay_reasoning)
    call_started = time.monotonic()
    data = {}
    finish_reason = None
    try:
        data = _openrouter_request(
            payload, timeout=timeout, flow="tool_loop", model=model,
            providers=providers)
        if openrouter:
            _assert_openrouter_response_provider(data)
        choices = data.get("choices") or []
        choice = (choices[0] if choices else None) or {}
        finish_reason = _openai_finish_reason(data)
        msg = choice.get("message") or {}
        if isinstance(msg, dict):
            msg = {**msg, "_finish_reason": finish_reason}
            if replay_reasoning:
                # Private (underscore) key: read by _openai_assistant_turn,
                # never sent.
                msg["_replay_reasoning"] = True
        prompt_tokens = int((data.get("usage") or {}).get("prompt_tokens") or 0)
        return msg, prompt_tokens
    finally:
        _record_model_call(
            time.monotonic() - call_started,
            data.get("usage") if isinstance(data, dict) else None,
            finish_reason=finish_reason)


def _decode_call_args(call: dict) -> tuple[object, bool]:
    """The arguments of one proposed tool call, and whether they were readable.

    Returns ``(args, undecodable)``. Arguments arrive as a mapping (Ollama) or
    as a JSON string (the OpenAI dialect); a missing value is ``{}``. A string
    that does not decode has no defined meaning, so it comes back as
    ``({}, True)`` and the caller must report that to the model and NOT run the
    tool: running it with ``{}`` would let a tool whose parameters all have
    defaults answer a question the model never asked (#102). A string that
    decodes to something other than a mapping is returned as decoded, exactly
    as the callers always received it.

    This is not :func:`_submit_answer_decode`, which refuses a malformed
    terminal call with a repair message instead.
    """
    fn = call.get("function") or {}
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            return json.loads(args), False
        except Exception:
            return {}, True
    return args, False


def _openai_assistant_turn(msg: dict, turn: int) -> tuple[dict, list[dict]]:
    """Sanitize an assistant turn for echo-back and give every call an id.

    Only role/content/tool_calls go back on the wire: a provider's extra fields
    (reasoning traces, native ids, annotations) are not part of the request
    schema and a strict validator rejects them. The id matters more than it
    looks — it is the ONLY thing pairing a result to a call, so a turn that
    calls one tool twice with different arguments is mispaired without it. A
    provider that omits the id gets a synthetic one, used consistently in both
    halves of the pair.

    The one exception is ``reasoning_details``, echoed unchanged when the
    turn came from a model whose wire profile replays reasoning
    (``_replay_reasoning``, set by :func:`_openrouter_post`): OpenRouter's
    documented way to hand a Claude turn's thinking back with its tool
    results. It is never copied into ``content``, so it cannot become part of
    an answer.
    """
    calls: list[dict] = []
    for index, call in enumerate(msg.get("tool_calls") or []):
        call = dict(call or {})
        call.setdefault("type", "function")
        if not call.get("id"):
            call["id"] = f"call_{turn}_{index}"
        calls.append(call)
    echo = {"role": "assistant", "content": msg.get("content") or ""}
    if calls:
        echo["tool_calls"] = calls
    details = msg.get("reasoning_details")
    if msg.get("_replay_reasoning") and isinstance(details, list) and details:
        echo["reasoning_details"] = details
    return echo, calls


def _drop_replayed_reasoning(messages: list[dict], start: int = 0) -> None:
    """Remove echoed ``reasoning_details`` from ``messages[start:]`` in place.

    A replayed thinking block is valid only while everything sent before it is
    unchanged, so after a history edit the blocks from the edit on are dropped
    rather than sent back invalid. A no-op for a history that carries none.
    """
    for index in range(max(0, start), len(messages)):
        if "reasoning_details" in messages[index]:
            messages[index] = {key: value for key, value
                               in messages[index].items()
                               if key != "reasoning_details"}


def _tool_result_message(call: dict, name, content: str, *, openai_dialect: bool) -> dict:
    """One tool result, in the dialect the backend reads."""
    if not openai_dialect:
        return {"role": "tool", "tool_name": name, "content": content}
    return {"role": "tool", "tool_call_id": call.get("id"),
            "name": name, "content": content}


def _prune_orphaned_tool_turns(messages: list[dict]) -> list[dict]:
    """Drop half-turns from an OpenAI-dialect window.

    Compaction keeps a fixed-size trailing slice, which can cut a turn in two.
    OpenAI requires every assistant `tool_calls` id to be answered by a tool
    message and every tool message to answer a call in the window; either half
    alone is a 400. Dropping both is the version of the Ollama loop's
    forward-trim that this dialect needs.
    """
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    kept_ids: set = set()
    out: list[dict] = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            ids = [c.get("id") for c in m["tool_calls"]]
            if not all(i in answered for i in ids):
                continue
            kept_ids.update(ids)
        elif m.get("role") == "tool" and m.get("tool_call_id") not in kept_ids:
            continue
        out.append(m)
    return out


def tool_loop(prompt: str, *, ctx, tools: list[dict], think: bool = True,
              max_turns: int = 12, timeout: int = TIMEOUT_TOOL_TURN,
              deadline: int = DEADLINE_TOOL_LOOP,
              max_tokens: int | None = None,
              ledger_path: str | None = None, tool_names=None,
              claim_instructions: str | None = _RESEARCH_CLAIM_INSTRUCTIONS,
              submit_tool: bool = False,
              ledger_index: bool = False,
              submit_repair: bool = False,
              submit_repair_budget: int = SUBMIT_ANSWER_REPAIR_BUDGET,
              analyst_query_fn=None,
              citation_fn=None,
              on_tool_call=None,
              ) -> ResearchResponse:
    """Researcher path: let the model call the read tools in-process until it
    returns a final text answer. Returns "" on any error, deadline/turn
    exhaustion, or an empty final answer (the deep-dive drops empty findings).
    On the codex backend the whole loop is one agentic `codex exec` run against
    the health-deepdive MCP server (codex manages its own turns/context). On
    ollama and openrouter it is this in-process loop, differing only in dialect
    (#128). Every empty return is announced through :func:`_announce`, because
    an empty answer is also a legitimate result and the two used to be
    indistinguishable.

    ``claim_instructions`` is the claim-channel block appended to the prompt.
    It defaults to the research block, which is what every historical caller
    got. Pass ``None`` when the caller has ALREADY put its own claim schema in
    ``prompt``: the ask path did not, so every /v1/ask call carried both blocks
    — 929 words of two schemas that contradict each other, the research one
    permitting a source path rooted at ``$.arguments...`` that the ask verifier
    rejects outright.

    ``submit_tool`` adds :data:`SUBMIT_ANSWER_TOOL` to the tools on the wire and
    makes a ``submit_answer`` call the loop's terminal condition, so the claim
    channel arrives typed instead of being parsed back out of prose. It is
    honoured only on the in-process (ollama/openrouter) loops: the codex backend
    is one `codex exec` run with no interception point, so it ignores the flag
    and keeps parsing the final message.

    ``ledger_index`` appends, after each turn's tool results, a Python-computed
    index of what every ledger record so far actually published — see
    :func:`_ledger_index_text`. It needs ``ledger_path``; without one there is
    no ledger to index and the flag is inert. Default off, so no existing
    caller's wire payload changes.

    ``submit_repair`` makes a MALFORMED ``submit_answer`` recoverable instead of
    terminal: the call is answered with a corrective tool result naming the
    shape failure, every other call in that turn is run normally, and the loop
    continues so the model can re-emit. ``submit_repair_budget`` bounds it per
    loop; past the budget the loop announces ``submit_answer_repair_exhausted``
    and returns empty exactly as it does today. Default off, so no existing
    caller's behaviour changes."""
    claim_prompt = prompt + (claim_instructions or "")
    if BACKEND == "codex":
        answer = _research_response(_codex_exec(
            claim_prompt, reasoning="high", timeout=deadline,
            config=_deepdive_mcp_config(ctx, ledger_path=ledger_path,
                                        include=tool_names)))
        if not answer:
            _announce("tool_loop_empty_answer",
                      json.dumps(last_codex_status(), sort_keys=True))
        return answer
    openai_dialect = BACKEND in _OPENAI_DIALECT_BACKENDS
    # An unnamed backend (#99) goes through the same gate so it refuses here
    # instead of falling through to the Ollama loop.
    if (openai_dialect or not BACKEND) and not _openrouter_ready():
        return ResearchResponse()
    if analyst_query_fn is None:
        if citation_fn is None:
            base_registry = (_registry(ctx) if tool_names is None else
                             _registry(ctx, include=tool_names))
        else:
            base_registry = (_registry(ctx, citation_fn=citation_fn)
                             if tool_names is None else
                             _registry(ctx, include=tool_names,
                                       citation_fn=citation_fn))
    else:
        if citation_fn is None:
            base_registry = (_registry(ctx, analyst_query_fn=analyst_query_fn)
                             if tool_names is None else
                             _registry(ctx, include=tool_names,
                                       analyst_query_fn=analyst_query_fn))
        else:
            base_registry = (_registry(ctx, analyst_query_fn=analyst_query_fn,
                                       citation_fn=citation_fn)
                             if tool_names is None else
                             _registry(ctx, include=tool_names,
                                       analyst_query_fn=analyst_query_fn,
                                       citation_fn=citation_fn))
    reg = _ledgered(base_registry, ledger_path)
    messages: list[dict] = [{"role": "user", "content": prompt}]
    if claim_instructions:
        messages.append({"role": "user", "content": claim_instructions})
    wire_tools = (list(tools) + [SUBMIT_ANSWER_TOOL]) if submit_tool else tools
    repairs_spent = 0
    tool_sequence = 1
    if ledger_path:
        try:
            with open(ledger_path, encoding="utf-8") as fh:
                ledger_lock.lock_for_read(fh)
                existing_sequences = []
                for line in fh:
                    try:
                        value = json.loads(line).get("sequence")
                    except (json.JSONDecodeError, AttributeError):
                        continue
                    if isinstance(value, int) and not isinstance(value, bool):
                        existing_sequences.append(value)
                tool_sequence = max(existing_sequences, default=0) + 1
        except (FileNotFoundError, OSError):
            pass
    start = time.monotonic()
    try:
        for turn in range(max_turns):
            if time.monotonic() - start > deadline:
                _announce("tool_loop_deadline",
                          f"{deadline}s elapsed with no final answer")
                return ResearchResponse()
            if openai_dialect:
                msg, _ = _openrouter_post(messages, tools=wire_tools, timeout=timeout,
                                          options=CREATIVE_OPTS,
                                          max_tokens=max_tokens)
            else:
                payload = {
                    "model": MODEL,
                    "messages": _payload_messages(messages),
                    "stream": False,
                    "think": think,
                    "tools": wire_tools,
                    "options": CREATIVE_OPTS,
                    "keep_alive": KEEP_ALIVE,
                }
                call_started = time.monotonic()
                data = {}
                try:
                    data = _ollama_chat_post(payload, timeout=timeout)
                    msg = (data.get("message")) or {}
                finally:
                    _record_model_call(time.monotonic() - call_started, data)
            truncated = msg.get("_finish_reason") == "length"
            if truncated:
                _announce("tool_loop_truncated",
                          f"answer generation reached max_tokens={max_tokens}")
            if msg.get("tool_calls"):
                # The assistant turn carrying the tool_calls, then one result per
                # call — paired by id on the OpenAI wire, by name on Ollama's.
                if openai_dialect:
                    echo, calls = _openai_assistant_turn(msg, turn)
                else:
                    echo, calls = msg, msg["tool_calls"]
                # Terminal, and checked before ANY tool runs: submit_answer is
                # synthetic, is absent from `reg`, and must leave no ledger
                # entry behind — a model that calls only it still faces the ask
                # gate's empty-ledger refusal.
                repair_pair = None   # (call, corrective text) for a repair turn
                if submit_tool:
                    terminal = _submit_answer_call(calls)
                    if terminal is not None:
                        response, event, detail, repair = \
                            _submit_answer_decode(terminal)
                        if response is None and repair and submit_repair:
                            if repairs_spent >= submit_repair_budget:
                                _announce(
                                    "submit_answer_repair_exhausted",
                                    f"{repairs_spent} repair(s) spent, budget "
                                    f"{submit_repair_budget}; last failure "
                                    f"{event}: {detail}")
                                return ResearchResponse()
                            repairs_spent += 1
                            _SUBMIT_REPAIRS["attempted"] += 1
                            repair_pair = (terminal, repair)
                        else:
                            if event:
                                _announce(event, detail)
                            if response is not None and repairs_spent:
                                _SUBMIT_REPAIRS["succeeded"] += 1
                            return (response if response is not None
                                    else ResearchResponse())
                messages.append(echo)
                for call in calls:
                    if repair_pair is not None and call is repair_pair[0]:
                        # The corrective result goes STRAIGHT into `messages`:
                        # submit_answer is not in `reg`, so it never reaches
                        # `_ledgered` and the repair adds no provenance the
                        # model could later cite. On the OpenAI wire it must be
                        # keyed by tool_call_id like any other result, or the
                        # next request is a 400 for an unanswered call.
                        messages.append(_tool_result_message(
                            call, SUBMIT_ANSWER_NAME, repair_pair[1],
                            openai_dialect=openai_dialect))
                        continue
                    # Every OTHER call in a repair turn IS run: they are
                    # legitimate reads, and the answer the model writes after
                    # the repair genuinely has their results in front of it.
                    # (The terminal-success path above still returns before
                    # running anything — there the answer was already written
                    # and must not get a ledger entry behind it.)
                    fn = call.get("function") or {}
                    name = fn.get("name")
                    args, args_undecodable = _decode_call_args(call)
                    if on_tool_call is not None:
                        try:
                            on_tool_call(name, tool_sequence)
                        except Exception as exc:
                            try:
                                print(
                                    "[llm.tool_call_progress_error] "
                                    f"{type(exc).__name__}: {exc}",
                                    file=sys.stderr, flush=True)
                            except Exception:
                                pass
                    entry = reg.get(name)
                    if entry is None:
                        result = {"error": f"unknown tool {name!r}"}
                    elif args_undecodable:
                        result = {"error": "arguments were not valid JSON"}
                    else:
                        try:
                            result = entry[0](**args)
                        except Exception as e:  # surface, don't raise (matches tools)
                            result = {"error": str(e)}
                        tool_sequence += 1
                    messages.append(_tool_result_message(
                        call, name, _encode_tool_result(result, name),
                        openai_dialect=openai_dialect))
                if ledger_index and ledger_path:
                    index_text = _ledger_index_text(ledger_path)
                    if index_text:
                        messages.append({"role": "user", "content": index_text})
                continue
            answer = _research_response(_strip_think(msg.get("content") or "").strip())
            if not answer and not truncated:
                _announce("tool_loop_empty_answer",
                          f"model finished at turn {turn} with no text")
            return answer
        _announce("tool_loop_turns_exhausted", f"max_turns={max_turns}")
        return ResearchResponse()
    except Exception as exc:
        typed = _provider_http_outcome(exc)
        if typed is not None:
            _announce(typed[0], typed[1])
        else:
            _announce("tool_loop_error", f"{type(exc).__name__}: {exc}")
        return ResearchResponse()


# ---------------------------------------------------------------------------
# research_loop — context-managed autonomous researcher (Task 3: core loop)
# Task 4 wires in tool-output elision, deterministic compaction, loop detection.
# ---------------------------------------------------------------------------

NUM_CTX                = int(os.environ.get("HA_LLM_NUM_CTX", "65536"))
# Absolute compaction point (prompt tokens), NOT a fraction of num_ctx, so the
# worst-case full reprocess (cache eviction near the threshold) has a known cost:
# ~39k tokens ≈ 30 min at ~22 tok/s, which TIMEOUT_TOOL_TURN is sized to absorb.
# History is append-only between compactions, so normal turns only pay the delta.
COMPACT_TOKENS         = int(os.environ.get("HA_LLM_COMPACT_TOKENS", "39000"))
KEEP_LAST_K_TURNS      = int(os.environ.get("HA_LLM_KEEP_LAST_K", "3"))
MAX_TOOL_RESULT_CHARS  = int(os.environ.get("HA_LLM_MAX_TOOL_CHARS", "4000"))
PER_TASK_DEADLINE      = int(os.environ.get("HA_LLM_TASK_DEADLINE", "7200"))  # 2 h/task
STALL_BUDGET           = int(os.environ.get("HA_LLM_STALL_BUDGET", "3"))
TURN_ERROR_BUDGET      = int(os.environ.get("HA_LLM_TURN_ERRORS", "2"))

_FINALIZE_MSG = ("Wrap up now: for anything you confirmed with a real number that you "
                 "have NOT already recorded, call record_finding (omit numbers you could "
                 "not obtain), then reply DONE.")


def _payload_messages(messages: list[dict]) -> list[dict]:
    """Strip private (underscore) keys before sending to Ollama."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


def _elide_old_tool_results(messages: list[dict], keep_last_k: int) -> None:
    """Replace all but the last keep_last_k tool-result messages with a one-line stub
    (the big dumps are the main context hog). Idempotent via the private _elided flag.

    The stub keeps whatever identifies the result to its backend: `tool_name` on
    Ollama, `tool_call_id` on the OpenAI wire. Dropping the id there would orphan
    the assistant turn that called it and make the next request a 400 — eliding
    is a size reduction, never a re-pairing.

    Eliding edits history, so replayed reasoning after the first edited message
    is dropped (:func:`_drop_replayed_reasoning`)."""
    tool_idxs = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    keep = set(tool_idxs[-keep_last_k:]) if keep_last_k > 0 else set()
    first_edit = None
    for i in tool_idxs:
        if i in keep or messages[i].get("_elided"):
            continue
        if first_edit is None:
            first_edit = i
        original = messages[i]
        name = original.get("tool_name") or original.get("name") or "tool"
        stub = {"role": "tool",
                "content": f"[{name} result elided — call again if needed]",
                "_elided": True}
        if "tool_call_id" in original:
            stub["tool_call_id"] = original["tool_call_id"]
            stub["name"] = name
        else:
            stub["tool_name"] = name
        messages[i] = stub
    if first_edit is not None:
        _drop_replayed_reasoning(messages, first_edit + 1)


def _compaction_tail(messages: list[dict], keep_last_k: int) -> list[dict]:
    """The trailing window kept verbatim on compaction, forward-trimmed so it never
    begins with an orphaned tool-result message whose assistant tool_calls parent was
    sliced off the front (some chat templates reject a leading bare tool message)."""
    tail = messages[-(2 * keep_last_k):] if keep_last_k > 0 else []
    while tail and tail[0].get("role") == "tool":
        tail = tail[1:]
    return tail


def _encode_tool_result(result, name: str) -> str:
    """JSON-encode one tool result, degrading to an error payload for THAT call
    rather than killing the loop.

    The tool *call* is already guarded by its callers; this is the *encode*,
    which used to sit outside that guard. A tool returning a value json cannot
    represent raised TypeError here, escaped to the loop's outer handler, and
    discarded the whole conversation — every earlier tool call with it.
    Measured 2026-08-27 on a live /v1/ask: ``TypeError: Object of type
    GradingPolicy is not JSON serializable`` produced a designed-looking
    refusal with no data behind it, indistinguishable from an ungrounded
    answer (#151).

    ``default=str`` is deliberately NOT used. It would hand the model a
    stringified object as though it were data, in a system whose one rule is
    that the model never derives a figure. An unencodable result is a defect to
    surface, not to paper over — so it is announced, and the model is told this
    one tool failed instead of being handed something that reads like a value.
    """
    try:
        return json.dumps(result)
    except (TypeError, ValueError) as exc:
        _announce("tool_result_unencodable",
                  f"{name}: {type(exc).__name__}: {exc}")
        return json.dumps(
            {"error": f"tool result is not JSON-encodable: {exc}"})


def _tool_content(result, max_chars: int, name: str = "tool") -> str:
    """JSON-encode a tool result, truncating with an explicit marker when oversized."""
    payload = _encode_tool_result(result, name)
    if len(payload) > max_chars:
        payload = payload[:max_chars] + "…[truncated]"
    return payload


def research_loop(prompt, *, ctx, extra_tools, compact_state, think=True, num_ctx=NUM_CTX,
                  max_turns=40, timeout=TIMEOUT_TOOL_TURN, deadline=PER_TASK_DEADLINE,
                  keep_last_k=KEEP_LAST_K_TURNS, compact_tokens=COMPACT_TOKENS,
                  max_tool_chars=MAX_TOOL_RESULT_CHARS, stall_budget=STALL_BUDGET,
                  on_log=None, scratch_path=None, task_id=None,
                  ledger_path: str | None = None) -> ResearchResponse:
    """Context-managed free-form research agent. Merges the static read tools with the
    run-scoped extra_tools and lets the model call them until it finalizes, bounding the
    working context via deterministic compaction and guarding against loops. Between
    compactions the message history is strictly APPEND-ONLY: rewriting old messages
    invalidates llama.cpp's context checkpoints for SWA/hybrid models and forces a full
    prompt reprocess every turn (the 2026-07-05 failure), so tool-output elision happens
    only at compaction or before a timeout retry. A failed model turn (timeout/5xx) does
    not abort the run: the loop elides old tool output, asks the model to finalize, and
    retries, giving up only after TURN_ERROR_BUDGET failures. Findings are a side effect
    of the agent's record_finding calls; returns the final assistant text (or "" on any
    error — never raises).

    On the codex backend the run collapses to one agentic `codex exec` against the
    health-deepdive MCP server: codex owns turns/compaction/loop-guarding, and the
    notepad tools live in the MCP subprocess bound to (scratch_path, task_id) — the
    in-process extra_tools/compact_state closures are unused there.

    On openrouter it is this same in-process loop in the OpenAI dialect (#128):
    tool results keyed by tool_call_id, prompt tokens read from usage, and the
    call ledger built here so provenance matches the codex path. Every empty
    return is announced (on_log, stderr, last_loop_status) — an empty answer is
    a legitimate deep-dive result, so a refusal that looks like one is a defect,
    not a quiet default."""
    claim_prompt = prompt + _RESEARCH_CLAIM_INSTRUCTIONS
    if BACKEND == "codex":
        def _log(event, detail=""):
            if on_log:
                try:
                    on_log(0, event, detail)
                except Exception:
                    pass
        _log("codex_exec", f"model={CODEX_MODEL}")
        text = _codex_exec(claim_prompt, reasoning="high", timeout=deadline,
                           config=_deepdive_mcp_config(
                               ctx, scratch_path, task_id, ledger_path=ledger_path))
        _log("codex_done" if text else "codex_error",
             json.dumps({**last_codex_status(), "answer_length": len(text)},
                        sort_keys=True))
        answer = _research_response(text)
        if not answer:
            _announce("research_loop_empty_answer", json.dumps(
                {**last_codex_status(), "answer_length": len(text)},
                sort_keys=True), on_log=on_log)
        return answer
    openai_dialect = BACKEND in _OPENAI_DIALECT_BACKENDS
    if (openai_dialect or not BACKEND) and not _openrouter_ready(on_log):
        return ResearchResponse()
    reg = {**_registry(ctx), **extra_tools}
    if openai_dialect:
        # Provenance. The codex path gets its ledger inside the MCP subprocess;
        # the OpenAI-dialect path has to build the same one here, under the name
        # _deepdive_mcp_config would have derived, because agent_loop reads the
        # artifact back by that name and a research claim that cannot cite a
        # _ledger.sequence is dropped by the verifier.
        #
        # Deliberately NOT applied to the Ollama path: research_loop has never
        # written a ledger there (it ignores ledger_path), and switching it on
        # would change tool results under the existing local-fallback tests.
        # That gap is real and is recorded on #128 rather than fixed in passing.
        reg = _ledgered(reg, _derived_ledger_path(scratch_path, ledger_path))
    tools = [schema for _, schema in reg.values()]
    messages: list[dict] = [{"role": "user", "content": prompt},
                            {"role": "user", "content": _RESEARCH_CLAIM_INSTRUCTIONS}]
    start = time.monotonic()
    recent: list = []
    stalls = 0
    turn_errors = 0
    last_typed = None  # the provider outcome of the latest failed turn, if any
    finalized = False

    def _log(turn, event, detail=""):
        if on_log:
            try:
                on_log(turn, event, detail)
            except Exception:
                pass

    def _post():
        """One model turn, in this backend's dialect. (message, prompt tokens)."""
        if openai_dialect:
            # think/num_ctx/keep_alive are Ollama's; the OpenAI wire has no
            # equivalent, so they map to nothing here exactly as in complete().
            return _openrouter_post(messages, tools=tools, timeout=timeout,
                                    options=CREATIVE_OPTS)
        payload = {"model": MODEL, "messages": _payload_messages(messages),
                   "stream": False, "think": think, "tools": tools,
                   "options": {**CREATIVE_OPTS, "num_ctx": num_ctx},
                   "keep_alive": KEEP_ALIVE}
        call_started = time.monotonic()
        data = {}
        try:
            data = _ollama_chat_post(payload, timeout=timeout)
            return (data.get("message") or {}), int(
                data.get("prompt_eval_count") or 0)
        finally:
            _record_model_call(time.monotonic() - call_started, data)

    last_content = ""
    try:
        for turn in range(max_turns):
            if not finalized and time.monotonic() - start > deadline:
                messages.append({"role": "user", "content": _FINALIZE_MSG})
                finalized = True
                _log(turn, "finalize", "deadline")
            try:
                msg, pec = _post()
            except Exception as e:
                typed = _provider_http_outcome(e)
                if typed is not None and typed[0] in ("provider_key_refused",
                                                      "model_refused"):
                    # A refused key does not heal between turns, and neither
                    # does a declined conversation: stop now rather than spend
                    # the retry budget on the same refusal.
                    _announce(typed[0], typed[1], on_log=on_log, turn=turn)
                    return _research_response(last_content)
                turn_errors += 1
                last_typed = typed
                _log(turn, "turn_error", type(e).__name__)
                if turn_errors > TURN_ERROR_BUDGET:
                    if last_typed is not None and last_typed[0] == "rate_limited":
                        _announce("rate_limited", "HTTP 429",
                                  on_log=on_log, turn=turn)
                        return _research_response(last_content)
                    _announce("research_loop_turn_error_budget",
                              f"{turn_errors} failed turns; last {type(e).__name__}: {e}",
                              on_log=on_log, turn=turn)
                    return _research_response(last_content)
                # Shrink the prompt (a too-slow reprocess is the usual culprit)
                # and switch to wrap-up so gathered work still gets recorded.
                _elide_old_tool_results(messages, keep_last_k)
                if not finalized:
                    messages.append({"role": "user", "content": _FINALIZE_MSG})
                    finalized = True
                continue
            if pec > compact_tokens:
                _elide_old_tool_results(messages, keep_last_k)
                tail = _compaction_tail(messages, keep_last_k)
                if openai_dialect:
                    tail = _prune_orphaned_tool_turns(tail)
                messages[:] = [
                    {"role": "user", "content": prompt},
                    {"role": "user", "content": _RESEARCH_CLAIM_INSTRUCTIONS +
                     "\n[context compacted] Your state so far:\n"
                     + compact_state() + "\nCall read_state() if you need detail. Continue; "
                     "record new findings with record_finding."},
                ] + tail
                # Every kept turn now follows a rewritten prefix, and so does
                # the turn just returned, which was generated before it.
                _drop_replayed_reasoning(messages)
                msg = {key: value for key, value in msg.items()
                       if key != "_replay_reasoning"}
                _log(turn, "compact", f"pec={pec}")
            if msg.get("tool_calls"):
                if openai_dialect:
                    echo, calls = _openai_assistant_turn(msg, turn)
                    messages.append(echo)
                else:
                    calls = msg["tool_calls"]
                    messages.append(msg)
                for call in calls:
                    fn = call.get("function") or {}
                    name = fn.get("name")
                    args, args_undecodable = _decode_call_args(call)
                    entry = reg.get(name)
                    if entry is None:
                        result = {"error": f"unknown tool {name!r}"}
                    elif args_undecodable:
                        result = {"error": "arguments were not valid JSON"}
                    else:
                        try:
                            result = entry[0](**args)
                        except Exception as e:
                            result = {"error": str(e)}
                    messages.append(_tool_result_message(
                        call, name, _tool_content(result, max_tool_chars, name),
                        openai_dialect=openai_dialect))
                    _log(turn, "tool", f"{name}({args})")
                    key = (name, json.dumps(args, sort_keys=True, default=str))
                    if key in recent:
                        stalls += 1
                        messages.append({"role": "user", "content":
                            f"You already called {name} with those arguments. Use that "
                            "result or investigate something else; do not repeat it."})
                        _log(turn, "loop", name)
                    recent.append(key)
                    del recent[:-6]
                if stalls >= stall_budget and not finalized:
                    messages.append({"role": "user", "content": _FINALIZE_MSG})
                    finalized = True
                    _log(turn, "finalize", "stall")
                continue
            last_content = _strip_think(msg.get("content") or "").strip()
            if finalized or last_content:
                return _research_response(last_content)
            messages.append({"role": "user", "content":
                "Call a tool to investigate, or record your findings and stop."})
        if not finalized:
            messages.append({"role": "user", "content": _FINALIZE_MSG})
            msg, _ = _post()
            final = _research_response(_strip_think(msg.get("content") or "").strip())
            if not final:
                _announce("research_loop_turns_exhausted", f"max_turns={max_turns}",
                          on_log=on_log, turn=max_turns)
            return final
        if not last_content:
            _announce("research_loop_turns_exhausted",
                      f"max_turns={max_turns} after finalize, no text",
                      on_log=on_log, turn=max_turns)
        return _research_response(last_content)
    except Exception as exc:
        # The finalize call above is outside the per-turn retry, so a refused
        # or rate-limited key surfaces here; type it like the turn path does.
        typed = _provider_http_outcome(exc)
        if typed is not None:
            _announce(typed[0], typed[1], on_log=on_log)
        else:
            _announce("research_loop_error", f"{type(exc).__name__}: {exc}",
                      on_log=on_log)
        return ResearchResponse()
