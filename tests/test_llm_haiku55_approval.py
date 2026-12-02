"""Claude Haiku 5.5 on OpenRouter: its D15 approval and its request profile.

The approval is exactly the two zero-retention endpoints, `google-vertex/global`
and `amazon-bedrock`; the other three endpoints serving the model (`anthropic`,
`claude-on-aws`, `azure/global`) and every near miss are refused, as daily pair
and as plan pair. The response check accepts only the display names that map
into that set.

The request profile differs from every other approved model's: the approved
endpoints list no sampling parameter, so none is sent (with
`require_parameters: true` a sampling key would leave no endpoint); tool-loop
turns carry the top-level `cache_control`; and an assistant turn's
`reasoning_details` go back with its tool results, dropped from the point
where history is edited. Every other model's body is unchanged, which
`test_llm_wire_payloads.py` pins byte for byte and the tests below restate for
the keys this change touches.

Nothing here touches a network, a real key or real data.
"""
from __future__ import annotations

import importlib
import json

import httpx
import pytest

from health_advisor import llm

HAIKU = "anthropic/claude-haiku-5.5"
PIN = "google-vertex/global,amazon-bedrock"
APPROVED = frozenset({"google-vertex/global", "amazon-bedrock"})
DISPLAY = {"Google": "google-vertex/global",
           "Google Vertex": "google-vertex/global",
           "Amazon Bedrock": "amazon-bedrock"}
MINIMAX = "minimax/minimax-m3.1-flash"
MINIMAX_PIN = "together,parasail/fp8"
FLASH = "deepseek/deepseek-v4-flash-0731"
FLASH_PIN = "coreweave/fp8,together"
SAMPLING_KEYS = ("temperature", "top_p", "presence_penalty", "top_k",
                 "frequency_penalty", "repetition_penalty", "seed")

# The three endpoints that serve the model and are NOT zero retention (or not
# ZDR-listed), and near misses of the two approved slugs. Every one is refused.
REFUSED_ENDPOINTS = ("anthropic", "claude-on-aws", "azure/global")
NEAR_MISSES = ("google-vertex", "google-vertex/us-east5",
               "google-vertex/global/priority", "google-ai-studio", "azure",
               "amazon-bedrock/us", "bedrock", "Amazon Bedrock", "Google",
               "vertex", "amazon-nova")

TOOL_SCHEMA = {"type": "function", "function": {
    "name": "echo", "description": "echo", "parameters": {
        "type": "object", "properties": {"a": {"type": "integer"}}}}}
CUSTOM_OPTS = {"temperature": 0.3, "top_p": 0.8, "presence_penalty": 0.5,
               "num_predict": 77, "seed": 1}
THOUGHT = "PRIVATE-REASONING-TEXT-must-never-be-returned"
DETAILS = [{"type": "reasoning.text", "text": THOUGHT,
            "signature": "sig-abc", "format": "anthropic-claude-v1",
            "index": 0}]


@pytest.fixture(autouse=True)
def restore_llm_module():
    yield
    importlib.reload(llm)


def _approve(monkeypatch, *, model, pin, plan_model=None, plan_pin=None,
             reasoning="low"):
    monkeypatch.setattr(llm, "BACKEND", "openrouter")
    monkeypatch.setattr(llm, "OPENROUTER_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(llm, "OPENROUTER_API_KEY", "unit-test-key")
    monkeypatch.setattr(llm, "_OPENROUTER_API_KEY_FILE_VALUE", None)
    monkeypatch.setattr(llm, "OPENROUTER_REASONING", reasoning)
    monkeypatch.setattr(llm, "OPENROUTER_MODEL", model)
    monkeypatch.setattr(llm, "OPENROUTER_PROVIDERS", pin)
    monkeypatch.setattr(llm, "PLAN_MODEL", plan_model)
    monkeypatch.setattr(llm, "PLAN_PROVIDERS", plan_pin)
    monkeypatch.setattr(llm, "OPENROUTER_MIN_THROUGHPUT", 0)
    llm.assert_backend_approved()


class Script:
    """A transport that records every body and serves scripted responses."""

    def __init__(self, provider: str, *, tool_first: bool,
                 reasoning: bool = True):
        self.provider = provider
        self.tool_first = tool_first
        self.reasoning = reasoning
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content.decode("utf-8")))
        message = {"role": "assistant", "content": "the answer"}
        if self.tool_first and len(self.bodies) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "toolu_1", "type": "function", "function": {
                    "name": "echo", "arguments": "{\"a\": 1}"}}]}
        if self.reasoning:
            message["reasoning"] = THOUGHT
            message["reasoning_details"] = DETAILS
        return httpx.Response(200, json={
            "choices": [{"message": message, "finish_reason": "stop"}],
            "provider": self.provider,
            "usage": {"prompt_tokens": 3, "completion_tokens": 1}})


def _echo(a=0):
    return {"echo": a}


def _run_tool_loop(monkeypatch, provider="Amazon Bedrock", **kwargs):
    script = Script(provider, tool_first=True)
    monkeypatch.setattr(llm, "_registry",
                        lambda ctx, **kw: {"echo": (_echo, TOOL_SCHEMA)})
    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(script))
    llm._reset_loop_status()
    result = llm.tool_loop("loop prompt", ctx=None, tools=[TOOL_SCHEMA],
                           **kwargs)
    return script, result


def _tags_approved_only_elsewhere() -> list[str]:
    others = set().union(*(tags for model, tags in
                           llm.APPROVED_OPENROUTER_PROVIDERS.items()
                           if model != HAIKU))
    return sorted(others - APPROVED)


# --- the allow-list ---------------------------------------------------------

def test_haiku_has_exactly_the_two_zdr_endpoints_as_its_approved_set():
    assert llm.APPROVED_OPENROUTER_PROVIDERS[HAIKU] == APPROVED
    assert frozenset(PIN.split(",")) == APPROVED


def test_the_approved_slugs_are_approved_for_no_other_model():
    for model, tags in llm.APPROVED_OPENROUTER_PROVIDERS.items():
        if model != HAIKU:
            assert not tags & APPROVED, model


def test_the_exact_pin_is_accepted_as_daily_and_as_plan_pair(monkeypatch):
    _approve(monkeypatch, model=HAIKU, pin=PIN)
    _approve(monkeypatch, model=HAIKU, pin="amazon-bedrock,google-vertex/global")
    _approve(monkeypatch, model=HAIKU, pin="google-vertex/global")
    _approve(monkeypatch, model=MINIMAX, pin=MINIMAX_PIN,
             plan_model=HAIKU, plan_pin=PIN)
    _approve(monkeypatch, model=HAIKU, pin=PIN,
             plan_model=HAIKU, plan_pin=PIN)


def test_the_daily_pin_from_the_environment_is_inherited_by_the_plan_flow(
        monkeypatch):
    """The deployment shape: HA_PLAN_MODEL and HA_PLAN_PROVIDERS unset."""
    monkeypatch.setenv("HA_LLM_BACKEND", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "unit-test-key")
    monkeypatch.delenv("HA_OPENROUTER_API_KEY_FILE", raising=False)
    monkeypatch.delenv("HA_OPENROUTER_URL", raising=False)
    monkeypatch.setenv("HA_OPENROUTER_MODEL", HAIKU)
    monkeypatch.setenv("HA_OPENROUTER_PROVIDERS", PIN)
    monkeypatch.setenv("HA_OPENROUTER_REASONING", "low")
    monkeypatch.delenv("HA_PLAN_MODEL", raising=False)
    monkeypatch.delenv("HA_PLAN_PROVIDERS", raising=False)
    importlib.reload(llm)

    llm.assert_backend_approved()
    assert (llm._plan_model(), llm._plan_providers()) == (HAIKU, PIN)


def test_the_refusal_list_below_is_not_vacuous():
    outsiders = _tags_approved_only_elsewhere()
    assert {"together", "parasail/fp8", "coreweave/fp8", "novita/fp8"} <= set(
        outsiders)


@pytest.mark.parametrize("outsider", list(REFUSED_ENDPOINTS)
                         + list(NEAR_MISSES)
                         + _tags_approved_only_elsewhere())
def test_a_pin_naming_any_other_tag_is_refused(monkeypatch, outsider):
    assert outsider not in llm.APPROVED_OPENROUTER_PROVIDERS[HAIKU]
    for pin in (outsider, f"amazon-bedrock,{outsider}", f"{PIN},{outsider}"):
        with pytest.raises(RuntimeError) as excinfo:
            _approve(monkeypatch, model=HAIKU, pin=pin)
        message = str(excinfo.value)
        assert "HA_OPENROUTER_PROVIDERS" in message, pin
        assert repr(outsider) in message, pin
        with pytest.raises(RuntimeError) as excinfo:
            _approve(monkeypatch, model=MINIMAX, pin=MINIMAX_PIN,
                     plan_model=HAIKU, plan_pin=pin)
        assert "HA_PLAN_PROVIDERS" in str(excinfo.value), pin


def test_the_haiku_slugs_are_refused_for_every_other_model(monkeypatch):
    for model in sorted(set(llm.APPROVED_OPENROUTER_PROVIDERS) - {HAIKU}):
        for tag in sorted(APPROVED):
            with pytest.raises(RuntimeError, match="does not approve"):
                _approve(monkeypatch, model=model, pin=tag)


# --- the response-side display names ----------------------------------------

def test_each_display_name_maps_to_exactly_one_approved_slug():
    for name, tag in DISPLAY.items():
        assert llm.OPENROUTER_PROVIDER_TAGS[name] == frozenset({tag}), name


def test_the_response_check_accepts_only_the_mapped_display_names(monkeypatch):
    monkeypatch.setattr(llm, "_announce", lambda *a, **k: None)
    for name in DISPLAY:
        llm._assert_openrouter_response_provider({"provider": name},
                                                 model=HAIKU)
    foreign = [name for name, tags in llm.OPENROUTER_PROVIDER_TAGS.items()
               if not tags & APPROVED]
    assert {"Together", "Parasail", "CoreWeave"} <= set(foreign)
    for name in foreign + ["Anthropic", "Azure", "Claude Platform on AWS",
                           "Google AI Studio", "Amazon Nova", "Bedrock",
                           "google", "Amazon bedrock", "Google ", ""]:
        with pytest.raises(RuntimeError, match="not approved for model"):
            llm._assert_openrouter_response_provider({"provider": name},
                                                     model=HAIKU)


def test_the_new_display_names_are_refused_for_other_models(monkeypatch):
    monkeypatch.setattr(llm, "_announce", lambda *a, **k: None)
    for name in DISPLAY:
        for model in (MINIMAX, FLASH):
            with pytest.raises(RuntimeError, match="not approved for model"):
                llm._assert_openrouter_response_provider({"provider": name},
                                                         model=model)


def test_a_response_from_an_unapproved_endpoint_returns_nothing(monkeypatch):
    _approve(monkeypatch, model=HAIKU, pin=PIN)
    monkeypatch.setattr(llm, "_announce", lambda *a, **k: None)
    script = Script("Anthropic", tool_first=False)
    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(script))
    assert llm.complete("prompt text") == ""
    assert llm.last_complete_status()["outcome"] != "success"


# --- the request body -------------------------------------------------------

@pytest.mark.parametrize("options", [None, llm.GROUNDED_OPTS, llm.JUDGE_OPTS,
                                     llm.CREATIVE_OPTS, CUSTOM_OPTS])
def test_a_haiku_completion_carries_no_sampling_parameter(monkeypatch,
                                                          options):
    _approve(monkeypatch, model=HAIKU, pin=PIN)
    script = Script("Google", tool_first=False)
    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(script))

    assert llm.complete("prompt text", options=options,
                        max_tokens=321) == "the answer"
    (body,) = script.bodies
    assert not set(SAMPLING_KEYS) & set(body), body
    assert body["max_tokens"] == 321
    assert body["model"] == HAIKU
    assert "cache_control" not in body   # single-shot: never read back
    assert list(body) == ["model", "messages", "stream", "reasoning",
                          "max_tokens", "provider"]
    assert body["provider"] == {
        "order": ["google-vertex/global", "amazon-bedrock"],
        "only": ["google-vertex/global", "amazon-bedrock"],
        "allow_fallbacks": False, "require_parameters": True,
        "zdr": True, "data_collection": "deny"}


def test_the_haiku_plan_flow_uses_the_haiku_profile(monkeypatch):
    _approve(monkeypatch, model=MINIMAX, pin=MINIMAX_PIN,
             plan_model=HAIKU, plan_pin="amazon-bedrock")
    script = Script("Amazon Bedrock", tool_first=False)
    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(script))

    assert llm.complete("plan prompt", flow="plan") == "the answer"
    (body,) = script.bodies
    assert body["model"] == HAIKU
    assert not set(SAMPLING_KEYS) & set(body)
    assert body["provider"]["only"] == ["amazon-bedrock"]
    assert body["provider"]["require_parameters"] is True


def test_the_daily_flow_beside_a_haiku_plan_flow_is_unchanged(monkeypatch):
    _approve(monkeypatch, model=MINIMAX, pin=MINIMAX_PIN,
             plan_model=HAIKU, plan_pin=PIN)
    script = Script("Together", tool_first=False)
    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(script))

    assert llm.complete("daily prompt") == "the answer"
    (body,) = script.bodies
    assert {key: body[key] for key in llm.GROUNDED_OPTS} == llm.GROUNDED_OPTS


@pytest.mark.parametrize("model,pin,provider", [
    (MINIMAX, MINIMAX_PIN, "Together"), (FLASH, FLASH_PIN, "CoreWeave")])
def test_other_models_keep_the_full_sampling_profile(monkeypatch, model, pin,
                                                     provider):
    _approve(monkeypatch, model=model, pin=pin)
    script = Script(provider, tool_first=False)
    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(script))

    llm.complete("prompt text", options=CUSTOM_OPTS)
    (body,) = script.bodies
    assert {key: body[key] for key in ("temperature", "top_p",
                                       "presence_penalty")} == {
        "temperature": 0.3, "top_p": 0.8, "presence_penalty": 0.5}
    assert "cache_control" not in body


def test_haiku_tool_turns_carry_the_cache_and_no_sampling(monkeypatch):
    _approve(monkeypatch, model=HAIKU, pin=PIN)
    script, _ = _run_tool_loop(monkeypatch)

    assert len(script.bodies) == 2
    for body in script.bodies:
        assert body["cache_control"] == {"type": "ephemeral"}
        assert not set(SAMPLING_KEYS) & set(body), body
        assert body["max_tokens"] == llm.TOOL_LOOP_MAX_TOKENS
        assert body["tool_choice"] == "auto"
        assert "response_format" not in body
        assert "structured_outputs" not in body
        assert body["provider"]["require_parameters"] is True
        assert list(body) == ["model", "messages", "stream", "reasoning",
                              "max_tokens", "tools", "tool_choice",
                              "cache_control", "provider"]


@pytest.mark.parametrize("model,pin,provider", [
    (MINIMAX, MINIMAX_PIN, "Parasail"), (FLASH, FLASH_PIN, "Together")])
def test_other_models_tool_turns_are_unchanged(monkeypatch, model, pin,
                                               provider):
    _approve(monkeypatch, model=model, pin=pin)
    script, _ = _run_tool_loop(monkeypatch, provider=provider)

    for body in script.bodies:
        assert "cache_control" not in body
        assert {key: body[key] for key in llm.CREATIVE_OPTS} == llm.CREATIVE_OPTS
    # A response's reasoning_details are NOT echoed for these models.
    assistant = [m for m in script.bodies[1]["messages"]
                 if m["role"] == "assistant"]
    assert assistant and all(set(m) <= {"role", "content", "tool_calls"}
                             for m in assistant)


def test_haiku_tool_turns_replay_reasoning_details_unchanged(monkeypatch):
    _approve(monkeypatch, model=HAIKU, pin=PIN)
    script, _ = _run_tool_loop(monkeypatch)

    (assistant,) = [m for m in script.bodies[1]["messages"]
                    if m["role"] == "assistant"]
    assert assistant["reasoning_details"] == DETAILS
    assert assistant["content"] == ""
    assert "reasoning" not in assistant
    assert not any(key.startswith("_") for message in script.bodies[1]["messages"]
                   for key in message)


def test_the_openai_compatible_backend_ignores_the_openrouter_profile(
        monkeypatch):
    """An operator endpoint whose model happens to share the name keeps the
    default body: the profile table describes OpenRouter's endpoints."""
    monkeypatch.setattr(llm, "BACKEND", llm.OPENAI_COMPATIBLE)
    monkeypatch.setattr(llm, "OPENAI_COMPAT_URL", "http://compat.invalid/v1")
    monkeypatch.setattr(llm, "OPENAI_COMPAT_MODEL", HAIKU)
    monkeypatch.setattr(llm, "OPENAI_COMPAT_API_KEY", "")
    monkeypatch.setattr(llm, "assert_backend_approved", lambda: None)
    script, _ = _run_tool_loop(monkeypatch, provider="Anything")

    for body in script.bodies:
        assert "cache_control" not in body
        assert "provider" not in body and "reasoning" not in body
        assert {key: body[key] for key in llm.CREATIVE_OPTS} == llm.CREATIVE_OPTS
    assistant = [m for m in script.bodies[1]["messages"]
                 if m["role"] == "assistant"]
    assert all("reasoning_details" not in m for m in assistant)


# --- reasoning ---------------------------------------------------------------

@pytest.mark.parametrize("mode,field", [
    ("off", {"enabled": False}), ("on", {"enabled": True}),
    ("low", {"effort": "low"})])
def test_the_reasoning_knob_maps_onto_the_haiku_wire(monkeypatch, mode, field):
    _approve(monkeypatch, model=HAIKU, pin=PIN, reasoning=mode)
    script = Script("Google", tool_first=False)
    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(script))

    llm.complete("prompt text")
    script_tools, _ = _run_tool_loop(monkeypatch)
    for body in script.bodies + script_tools.bodies:
        assert body["reasoning"] == field
        # `off` must be the explicit disable: Haiku 5.5 thinks by default, so
        # omitting the field would leave thinking on.
        assert "reasoning_effort" not in body


def test_reasoning_text_never_reaches_a_completion(monkeypatch):
    _approve(monkeypatch, model=HAIKU, pin=PIN)
    script = Script("Google Vertex", tool_first=False)
    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(script))

    text = llm.complete("prompt text")
    assert text == "the answer"
    assert THOUGHT not in text


def test_reasoning_text_never_reaches_a_tool_loop_answer(monkeypatch):
    _approve(monkeypatch, model=HAIKU, pin=PIN)
    _, result = _run_tool_loop(monkeypatch, provider="Google")

    assert result == "the answer"
    assert THOUGHT not in str(result)


def test_an_empty_haiku_content_with_reasoning_is_an_empty_answer(monkeypatch):
    """A response that spent its cap thinking has reasoning and no content:
    that is an empty answer, never the reasoning promoted to one."""
    _approve(monkeypatch, model=HAIKU, pin=PIN)

    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": None,
                                     "reasoning": THOUGHT,
                                     "reasoning_details": DETAILS},
                         "finish_reason": "length"}],
            "provider": "Amazon Bedrock",
            "usage": {"prompt_tokens": 3, "completion_tokens": 9}})

    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(handler))
    assert llm.complete("prompt text") == ""
    assert llm.last_complete_status()["outcome"] == "empty_response"


# --- history edits drop replayed reasoning ------------------------------------

def _history():
    def turn(n):
        return [{"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"c{n}", "type": "function",
                     "function": {"name": "echo", "arguments": "{}"}}],
                 "reasoning_details": [{"type": "reasoning.text",
                                        "text": f"t{n}"}]},
                {"role": "tool", "tool_call_id": f"c{n}", "name": "echo",
                 "content": f"result {n}"}]
    return [{"role": "user", "content": "q"}] + turn(1) + turn(2) + turn(3)


def test_elision_drops_reasoning_after_the_first_edited_message():
    messages = _history()
    llm._elide_old_tool_results(messages, keep_last_k=2)

    # Only the first tool result (index 2) is elided: the assistant turn before
    # it keeps its blocks, every turn after it loses them.
    assert messages[2]["_elided"] is True
    assert messages[1]["reasoning_details"] == [{"type": "reasoning.text",
                                                 "text": "t1"}]
    assert "reasoning_details" not in messages[3]
    assert "reasoning_details" not in messages[5]
    assert [m["role"] for m in messages] == ["user"] + ["assistant", "tool"] * 3


def test_elision_that_edits_nothing_keeps_every_block():
    messages = _history()
    llm._elide_old_tool_results(messages, keep_last_k=3)
    assert all("reasoning_details" in m for m in messages
               if m["role"] == "assistant")


def test_drop_replayed_reasoning_leaves_other_keys_alone():
    messages = _history()
    llm._drop_replayed_reasoning(messages)
    assert all("reasoning_details" not in m for m in messages)
    assert messages[1]["tool_calls"][0]["id"] == "c1"


def test_research_loop_compaction_drops_replayed_reasoning(monkeypatch):
    _approve(monkeypatch, model=HAIKU, pin=PIN)
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content.decode("utf-8")))
        n = len(bodies)
        message = {"role": "assistant", "content": None,
                   "reasoning_details": DETAILS,
                   "tool_calls": [{"id": f"toolu_{n}", "type": "function",
                                   "function": {"name": "echo",
                                                "arguments": json.dumps(
                                                    {"a": n})}}]}
        return httpx.Response(200, json={
            "choices": [{"message": message, "finish_reason": "tool_calls"}],
            "provider": "Google",
            # Over the compaction point from the second turn on.
            "usage": {"prompt_tokens": 10 if n == 1 else 10**6,
                      "completion_tokens": 1}})

    monkeypatch.setattr(llm, "_TRANSPORT", httpx.MockTransport(handler))
    monkeypatch.setattr(llm, "_registry", lambda ctx, **kw: {})
    monkeypatch.setattr(llm, "_RESEARCH_CLAIM_INSTRUCTIONS", "[claims]")
    llm.research_loop("research prompt", ctx=None,
                      extra_tools={"echo": (_echo, TOOL_SCHEMA)},
                      compact_state=lambda: "STATE", max_turns=3)

    assert len(bodies) >= 3
    # Turn 2 replays turn 1's blocks. Turn 2's response triggers compaction,
    # so the third request carries a rewritten prefix, and no assistant turn
    # in it -- including turn 2's own, generated against the old prefix --
    # replays a block.
    second_assistant = [m for m in bodies[1]["messages"]
                        if m["role"] == "assistant"]
    assert second_assistant[0]["reasoning_details"] == DETAILS
    third = bodies[2]["messages"]
    assert third[0] == {"role": "user", "content": "research prompt"}
    assert "[context compacted]" in third[1]["content"]
    assistants = [m for m in third if m["role"] == "assistant"]
    assert assistants
    assert all("reasoning_details" not in m for m in assistants)
