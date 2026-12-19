"""The `anthropic` backend: the native Messages API.

Three groups of properties:

* admission -- the host retains prompts, so the backend starts only where that
  is acknowledged in words, with the model, the effort and a key FILE stated,
  and never where the deployment forbids retaining hosts;
* the wire -- literal request bodies, one per path, including a tool loop whose
  second request carries the first answer back unmodified;
* outcomes -- every stop reason and every HTTP refusal ends in a status that
  says what happened, and no failure reads as an answer.

Every request is served by an httpx.MockTransport with a made-up key.
"""
from __future__ import annotations

import importlib
import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from health_advisor import chat, llm, receiver
from tests.conftest import seed_metric

KEY = "unit-test-anthropic-key"
SECRET_MARKER = "SECRET-BODY-MARKER"
URL = "https://api.anthropic.com/v1/messages"

THINKING = {"type": "thinking", "thinking": "", "signature": "sig-1"}
ECHO_SCHEMA = {"type": "function", "function": {
    "name": "echo", "description": "Echo a number.", "parameters": {
        "type": "object", "properties": {"a": {"type": "integer"}}}}}
ECHO_WIRE = {"name": "echo", "description": "Echo a number.", "input_schema": {
    "type": "object", "properties": {"a": {"type": "integer"}}},
    "cache_control": {"type": "ephemeral"}}

_ENV = ("HA_LLM_BACKEND", "HA_ANTHROPIC_MODEL", "HA_ANTHROPIC_EFFORT",
        "HA_ANTHROPIC_API_KEY_FILE", "HA_ANTHROPIC_RETENTION_ACKNOWLEDGED",
        "HA_LLM_FORBID_RETAINING_HOSTS", "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN")


@pytest.fixture(autouse=True)
def restore_llm_module():
    yield
    importlib.reload(llm)


@pytest.fixture
def configured(monkeypatch, tmp_path):
    """Reload llm with a complete configuration, changed by keyword."""
    key_file = tmp_path / "anthropic.key"
    key_file.write_text(KEY + "\n")
    os.chmod(key_file, 0o600)

    def load(**overrides):
        env = {"HA_LLM_BACKEND": "anthropic",
               "HA_ANTHROPIC_MODEL": "claude-haiku-5-5",
               "HA_ANTHROPIC_EFFORT": "low",
               "HA_ANTHROPIC_API_KEY_FILE": str(key_file),
               "HA_ANTHROPIC_RETENTION_ACKNOWLEDGED":
                   "this-host-retains-prompts", **overrides}
        for name in _ENV:
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            if value is not None:
                monkeypatch.setenv(name, value)
        importlib.reload(llm)
        llm._reset_loop_status()
        monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
        return llm
    return load


def _ok(*content, stop="end_turn", usage=None, **extra):
    return httpx.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant",
        "model": "claude-haiku-5-5", "content": list(content),
        "stop_reason": stop, **extra,
        "usage": usage or {"input_tokens": 7, "output_tokens": 3}})


def _error(code, kind="some_error", message=SECRET_MARKER, details=None,
           headers=None):
    error = {"type": kind, "message": message}
    if details:
        error["details"] = details
    return httpx.Response(code, headers=headers or {}, json={
        "type": "error", "error": error, "request_id": "req_1"})


def _text(text):
    return {"type": "text", "text": text}


def _use(ident, name="echo", **arguments):
    return {"type": "tool_use", "id": ident, "name": name, "input": arguments}


def _serve(monkeypatch, *responses):
    """Serve the responses in order (the last one repeats); return requests."""
    seen = []

    def handler(request):
        seen.append(request)
        answer = responses[min(len(seen), len(responses)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer.status_code, headers=answer.headers,
                              content=answer.content)

    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(handler))
    return seen


def _bodies(seen):
    return [json.loads(request.content) for request in seen]


def _loop(monkeypatch, ran=None, **kwargs):
    def echo(a=0):
        if ran is not None:
            ran.append(a)
        return {"echo": a}

    monkeypatch.setattr(llm, "_registry",
                        lambda ctx, **kw: {"echo": (echo, ECHO_SCHEMA)})
    return llm.tool_loop("loop prompt", ctx=None, tools=[ECHO_SCHEMA],
                         claim_instructions=None, **kwargs)


# --- admission ----------------------------------------------------------------

def test_the_complete_configuration_is_admitted(configured):
    configured().assert_backend_approved()


@pytest.mark.parametrize("name, value, says", [
    ("HA_ANTHROPIC_RETENTION_ACKNOWLEDGED", None, "retains prompts"),
    ("HA_ANTHROPIC_RETENTION_ACKNOWLEDGED", "", "retains prompts"),
    ("HA_ANTHROPIC_RETENTION_ACKNOWLEDGED", "on", "retains prompts"),
    ("HA_ANTHROPIC_RETENTION_ACKNOWLEDGED", "1", "retains prompts"),
    ("HA_ANTHROPIC_MODEL", None, "HA_ANTHROPIC_MODEL is unset"),
    ("HA_ANTHROPIC_MODEL", "claude-opus-5-5", "approved: claude-haiku-5-5"),
    ("HA_ANTHROPIC_EFFORT", None, "HA_ANTHROPIC_EFFORT is unset"),
    ("HA_ANTHROPIC_EFFORT", "max", "HA_ANTHROPIC_EFFORT"),
    ("HA_ANTHROPIC_API_KEY_FILE", None, "HA_ANTHROPIC_API_KEY_FILE is unset"),
    ("HA_LLM_FORBID_RETAINING_HOSTS", "1", "HA_LLM_FORBID_RETAINING_HOSTS"),
])
def test_each_missing_or_wrong_setting_refuses_and_sends_nothing(
        configured, monkeypatch, name, value, says):
    configured(**{name: value})
    seen = _serve(monkeypatch, _ok(_text("x")))
    with pytest.raises(RuntimeError, match="not approved under D15") as info:
        llm.assert_backend_approved()
    assert says in str(info.value)
    # The same refusal holds for a caller that skipped the startup check.
    assert llm.complete("prompt") == ""
    status = llm.last_complete_status()
    assert (status["outcome"], status["request_made"]) == ("backend_error", False)
    assert _loop(monkeypatch) == ""
    assert llm.last_loop_status()["outcome"] == "anthropic_not_approved"
    assert llm.research_loop("p", ctx=None, extra_tools={},
                             compact_state=lambda: "") == ""
    assert seen == []


def test_an_environment_key_is_never_read(configured):
    configured(HA_ANTHROPIC_API_KEY_FILE=None, ANTHROPIC_API_KEY="other-tool")
    assert llm.ANTHROPIC_API_KEY == ""


@pytest.mark.parametrize("mode", [0o644, 0o640])
def test_a_readable_key_file_refuses_at_import(configured, tmp_path, mode):
    os.chmod(tmp_path / "anthropic.key", mode)
    with pytest.raises(RuntimeError, match="requires 600"):
        configured()
    os.chmod(tmp_path / "anthropic.key", 0o600)


def test_no_environment_variable_moves_the_host(configured, monkeypatch):
    configured(ANTHROPIC_BASE_URL="https://elsewhere.example")
    seen = _serve(monkeypatch, _ok(_text("hi")))
    llm.complete("prompt")
    assert [str(request.url) for request in seen] == [URL]


@pytest.mark.parametrize("url", [
    "https://api.anthropic.com.attacker.example", "http://api.anthropic.com",
    "https://openrouter.ai", "https://anthropic.com"])
def test_any_other_host_refuses(configured, monkeypatch, url):
    configured()
    monkeypatch.setattr(llm, "ANTHROPIC_URL", url)
    with pytest.raises(RuntimeError, match="not approved under D15"):
        llm.assert_backend_approved()


def test_the_forbid_setting_leaves_other_backends_alone(configured):
    configured(HA_LLM_BACKEND="ollama", HA_LLM_FORBID_RETAINING_HOSTS="1")
    llm.assert_backend_approved()


# --- the wire -----------------------------------------------------------------

def test_a_single_shot_request_is_exactly_this(configured, monkeypatch):
    configured()
    seen = _serve(monkeypatch, _ok(THINKING, _text("hello")))
    assert llm.complete("the prompt", flow="plan", max_tokens=900,
                        options=llm.JUDGE_OPTS) == "hello"
    assert _bodies(seen) == [{
        "model": "claude-haiku-5-5", "max_tokens": 900,
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "the prompt"}]}]}]
    assert seen[0].headers["x-api-key"] == KEY
    assert seen[0].headers["anthropic-version"] == "2026-10-21"
    assert "authorization" not in seen[0].headers
    assert llm.last_complete_status()["outcome"] == "success"


def test_a_prompt_with_no_stated_cap_gets_the_documented_one(
        configured, monkeypatch):
    configured()
    seen = _serve(monkeypatch, _ok(_text("hello")))
    llm.complete("the prompt")
    assert _bodies(seen)[0]["max_tokens"] == 16000


def test_a_tool_loop_sends_native_turns(configured, monkeypatch):
    configured()
    first = [THINKING, _text("looking"), _use("toolu_1", a=1),
             _use("toolu_2", a=2)]
    seen = _serve(monkeypatch, _ok(*first, stop="tool_use"),
                  _ok(_text("done")))
    ran = []
    assert _loop(monkeypatch, ran) == "done"
    assert ran == [1, 2]
    common = {
        "model": "claude-haiku-5-5", "max_tokens": 12000,
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
        "tools": [ECHO_WIRE], "tool_choice": {"type": "auto"},
        "cache_control": {"type": "ephemeral"}}
    prompt = {"role": "user",
              "content": [{"type": "text", "text": "loop prompt"}]}
    assert _bodies(seen) == [
        {**common, "messages": [prompt]},
        {**common, "messages": [
            prompt, {"role": "assistant", "content": first},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1",
                 "content": '{"echo": 1}'},
                {"type": "tool_result", "tool_use_id": "toolu_2",
                 "content": '{"echo": 2}'}]}]}]


def test_tool_results_come_first_in_their_turn():
    """research_loop may put a note to the model between two results."""
    calls = [{"id": i, "function": {"name": "echo", "arguments": '{"a": 1}'}}
             for i in ("c1", "c2")]
    out = llm._anthropic_messages([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "c1", "content": "r1"},
        {"role": "user", "content": "note"},
        {"role": "tool", "tool_call_id": "c2", "content": "r2"}])
    assert [turn["role"] for turn in out] == ["user", "assistant", "user"]
    assert out[1]["content"] == [_use("c1", a=1), _use("c2", a=1)]
    assert [block.get("tool_use_id") or block["text"]
            for block in out[2]["content"]] == ["c1", "c2", "note"]


def test_submit_answer_ends_the_loop_with_its_claims(configured, monkeypatch):
    configured()
    _serve(monkeypatch, _ok(
        _use("t1", "submit_answer", text="prose", claims=[{"value": 4}]),
        stop="tool_use"))
    answer = _loop(monkeypatch, submit_tool=True)
    assert (str(answer), answer.claims) == ("prose", [{"value": 4}])


def test_research_loop_replays_thinking_only_while_history_is_unedited(
        configured, monkeypatch):
    configured()
    big = {"input_tokens": 10, "cache_read_input_tokens": 10**6,
           "output_tokens": 1}
    seen = _serve(
        monkeypatch, _ok(THINKING, _use("t1", a=1), stop="tool_use"),
        # Over the compaction point only when cached tokens are counted.
        _ok(THINKING, _use("t2", a=2), stop="tool_use", usage=big),
        _ok(_text("finding")))
    monkeypatch.setattr(llm, "_registry", lambda ctx, **kw: {})
    out = llm.research_loop(
        "research", ctx=None, extra_tools={"echo": (lambda a=0: a, ECHO_SCHEMA)},
        compact_state=lambda: "STATE", max_turns=5)
    assert out == "finding"
    second, third = _bodies(seen)[1:]
    assert second["messages"][1]["content"][0] == THINKING
    assert "STATE" in json.dumps(third["messages"][0])
    assert "thinking" not in json.dumps(third["messages"])


def test_usage_counts_the_whole_prompt(configured, monkeypatch):
    configured()
    _serve(monkeypatch, _ok(_text("hi"), usage={
        "input_tokens": 5, "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 20, "output_tokens": 9,
        "output_tokens_details": {"thinking_tokens": 6}}))
    with llm.model_call_accounting() as turn:
        llm.complete("prompt")
    call, = turn.calls
    assert {k: call[k] for k in ("prompt_tokens", "cached_tokens",
                                 "cache_write_tokens", "completion_tokens",
                                 "reasoning_tokens", "finish_reason")} == {
        "prompt_tokens": 125, "cached_tokens": 100, "cache_write_tokens": 20,
        "completion_tokens": 9, "reasoning_tokens": 6, "finish_reason": "stop"}


# --- stop reasons ---------------------------------------------------------------

REFUSAL = {"stop": "refusal", "stop_details": {
    "type": "refusal", "category": "bio", "explanation": SECRET_MARKER}}


@pytest.mark.parametrize("response, text, outcome, received", [
    (_ok(_text("whole"), stop="end_turn"), "whole", "success", True),
    (_ok(_text("whole"), stop="stop_sequence"), "whole", "success", True),
    (_ok(stop="end_turn"), "", "empty_response", False),
    (_ok(THINKING, stop="end_turn"), "", "empty_response", False),
    (_ok(_text("par"), stop="max_tokens"), "par", "truncated", True),
    (_ok(_text("par"), stop="model_context_window_exceeded"), "par",
     "truncated", True),
    (_ok(THINKING, stop="max_tokens"), "", "empty_response", False),
    (_ok(_text("partial"), **REFUSAL), "", "model_refused", False),
    (_ok(_text("partial"), stop="pause_turn"), "", "backend_error", False),
    (_ok(_text("partial"), stop="something_new"), "", "backend_error", False),
    (_ok(_text("partial"), stop=None), "", "backend_error", False),
])
def test_complete_gives_every_stop_reason_its_status(
        configured, monkeypatch, response, text, outcome, received):
    configured()
    _serve(monkeypatch, response)
    assert llm.complete("prompt") == text
    status = llm.last_complete_status()
    assert (status["outcome"], status["response_received"]) == (outcome, received)
    assert status["request_made"] is True
    assert bool(status["detail"]) is (outcome != "success")
    assert SECRET_MARKER not in repr(status)


@pytest.mark.parametrize("response, text, outcome", [
    (_ok(_text("par"), stop="max_tokens"), "par", "tool_loop_truncated"),
    (_ok(THINKING, stop="max_tokens"), "", "tool_loop_truncated"),
    (_ok(stop="end_turn"), "", "tool_loop_empty_answer"),
    (_ok(_text("partial"), **REFUSAL), "", "model_refused"),
    (_ok(_text("partial"), stop="pause_turn"), "", "tool_loop_error"),
])
def test_tool_loop_announces_every_stop_that_is_not_an_answer(
        configured, monkeypatch, response, text, outcome):
    configured()
    seen = _serve(monkeypatch, response)
    assert _loop(monkeypatch) == text
    status = llm.last_loop_status()
    assert (status["outcome"], status["backend"]) == (outcome, "anthropic")
    assert len(seen) == 1
    assert SECRET_MARKER not in repr(status)


def test_a_call_cut_off_by_the_cap_is_not_run(configured, monkeypatch):
    """Its input reads as complete JSON; only the stop reason says otherwise."""
    configured()
    seen = _serve(
        monkeypatch,
        _ok(_use("t1", a=1), _use("t2"), stop="max_tokens"),
        _ok(_text("done")))
    ran = []
    assert _loop(monkeypatch, ran) == "done"
    assert ran == [1]
    results = _bodies(seen)[1]["messages"][-1]["content"]
    assert results[1]["content"] == '{"error": "arguments were not valid JSON"}'


def test_research_loop_stops_on_a_refusal(configured, monkeypatch):
    configured()
    seen = _serve(monkeypatch, _ok(_text("partial"), **REFUSAL))
    monkeypatch.setattr(llm, "_registry", lambda ctx, **kw: {})
    assert llm.research_loop("p", ctx=None, extra_tools={},
                             compact_state=lambda: "") == ""
    assert llm.last_loop_status()["outcome"] == "model_refused"
    assert len(seen) == 1


# --- HTTP refusals and retries --------------------------------------------------

@pytest.mark.parametrize("code, outcome, loop_outcome, requests", [
    (400, "backend_error", "tool_loop_error", 1),
    (401, "provider_key_refused", "provider_key_refused", 1),
    (402, "provider_key_refused", "provider_key_refused", 1),
    (403, "provider_key_refused", "provider_key_refused", 1),
    (404, "backend_error", "tool_loop_error", 1),
    (429, "rate_limited", "rate_limited", 3),
    (500, "backend_error", "tool_loop_error", 3),
    (529, "backend_error", "tool_loop_error", 3),
])
def test_each_http_refusal_has_its_status(configured, monkeypatch, code,
                                          outcome, loop_outcome, requests):
    configured()
    seen = _serve(monkeypatch, _error(code))
    assert llm.complete("prompt") == ""
    status = llm.last_complete_status()
    assert (status["outcome"], status["response_received"]) == (outcome, False)
    assert f"HTTP {code}" in status["detail"]
    assert len(seen) == requests
    assert _loop(monkeypatch) == ""
    loop = llm.last_loop_status()
    assert loop["outcome"] == loop_outcome
    assert f"HTTP {code}" in loop["detail"]
    assert SECRET_MARKER not in repr((status, loop))
    assert KEY not in repr((status, loop))


@pytest.mark.parametrize("response", [
    _error(400, "invalid_request_error",
           "You have reached your specified API usage limits. " + SECRET_MARKER),
    _error(429, "rate_limit_error",
           details={"error_code": "enforced_spend_limit_reached"}),
])
def test_a_reached_spend_limit_is_not_retried(configured, monkeypatch, response):
    configured()
    seen = _serve(monkeypatch, response)
    assert llm.complete("prompt") == ""
    status = llm.last_complete_status()
    assert status["outcome"] == "provider_key_refused"
    assert status["detail"] == f"HTTP {response.status_code} spend limit reached"
    assert len(seen) == 1


def test_a_passing_overload_is_retried_and_leaves_no_failure_behind(
        configured, monkeypatch):
    configured()
    seen = _serve(monkeypatch, _error(529, "overloaded_error"),
                  httpx.ConnectError("refused"), _ok(_text("hi")))
    events = llm.loop_event_count()
    assert _loop(monkeypatch) == "hi"
    assert len(seen) == 3
    assert llm.loop_event_count() == events


@pytest.mark.parametrize("headers", [{"retry-after": "3600"},
                                     {"x-should-retry": "false"}])
def test_a_retry_the_server_rules_out_is_not_made(configured, monkeypatch,
                                                  headers):
    configured()
    seen = _serve(monkeypatch, _error(429, headers=headers))
    assert llm.complete("prompt", timeout=60) == ""
    assert llm.last_complete_status()["outcome"] == "rate_limited"
    assert len(seen) == 1


def test_a_timeout_is_a_timeout_and_is_not_retried(configured, monkeypatch):
    configured()
    seen = _serve(monkeypatch, httpx.ReadTimeout("slow"))
    assert llm.complete("prompt") == ""
    status = llm.last_complete_status()
    assert (status["outcome"], status["response_received"]) == ("timeout", False)
    assert _loop(monkeypatch) == ""
    assert llm.last_loop_status()["outcome"] == "tool_loop_error"
    assert "ReadTimeout" in llm.last_loop_status()["detail"]
    assert len(seen) == 2


# --- what a person is told -------------------------------------------------------

@pytest.mark.parametrize("response, cause", [
    (_ok(_text("Hello!"), **REFUSAL), "transport_failed"),
    (_error(401), "provider_key_refused"),
    (_error(529), "transport_failed"),
])
@pytest.mark.parametrize("question", [
    "How has my resting heart rate changed?", "thanks!"])
def test_the_ask_path_never_hides_a_failed_call(
        configured, monkeypatch, vault, conn, question, response, cause):
    """`thanks!` is the sharp case: a reply that merely failed its check is
    replaced there by a scripted one, and a refused call must not be."""
    seed_metric(conn, "fixture_metric", "2026-01-01", [1])
    configured()
    _serve(monkeypatch, response)
    monkeypatch.setenv("HA_ASK_FACT_TEMPLATE", "1")
    result = chat.answer_question(vault, question)
    assert result["mode"] == "fallback"
    assert result["verification"]["cause"] == cause


def test_an_ask_on_an_unacknowledged_host_says_the_service_is_unavailable(
        configured, monkeypatch, vault, conn):
    seed_metric(conn, "fixture_metric", "2026-01-01", [1])
    configured(HA_ANTHROPIC_RETENTION_ACKNOWLEDGED=None)
    seen = _serve(monkeypatch, _ok(_text("Hello!")))
    result = chat.answer_question(vault, "How has my resting heart rate changed?")
    assert result["mode"] == "fallback"
    assert result["verification"]["cause"] == "backend_unavailable"
    assert seen == []


def test_health_names_the_backend_and_not_the_key(configured, monkeypatch, vault):
    configured()
    monkeypatch.setattr(receiver, "SHARED_SECRET", "")
    with TestClient(receiver.create_app(vault)) as client:
        response = client.get("/health")
    assert response.json()["llm_backend"] == "anthropic"
    assert KEY not in response.text
