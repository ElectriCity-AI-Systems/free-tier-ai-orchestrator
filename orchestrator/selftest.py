"""Offline self-tests. No network and no API key required.

These exercise the parts that are easy to get subtly wrong (JSON extraction,
plan normalisation, model filtering/selection, model rotation) and run the
full orchestration pipeline against a deterministic fake client.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import tempfile
import threading
import wave

from . import agents
from .agent import Agent
from .client import (AnthropicProvider, AuthError, BudgetExceeded,
                     GeminiProvider, OpenAICompatibleProvider, OpenRouterClient,
                     OpenRouterError, OpenRouterProvider, RateLimited,
                     canonical_model_id, split_model_id)
from .config import Settings
from .godmode import GodMode, format_report
from .godmode_catalog import format_godmode_catalog
from .orchestrator import Orchestrator
from .registry import ModelRegistry
from .router import ModelRouter
from .stats import Leaderboard
from .tools import ToolBox


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
_FAKE_CATALOGUE = [
    {"id": "deepseek/deepseek-r1:free", "name": "DeepSeek R1",
     "context_length": 64000, "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "qwen/qwen-2.5-coder-32b-instruct:free", "name": "Qwen Coder",
     "context_length": 32000, "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "meta-llama/llama-3.3-70b-instruct:free", "name": "Llama 3.3",
     "context_length": 128000, "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "google/gemini-2.0-flash-exp:free", "name": "Gemini Flash",
     "context_length": 1000000, "pricing": {"prompt": "0", "completion": "0"}},
    # A paid model that must be filtered out:
    {"id": "openai/gpt-4o", "name": "GPT-4o", "context_length": 128000,
     "pricing": {"prompt": "0.0000025", "completion": "0.00001"}},
]


class FakeClient:
    """Deterministic stand-in for OpenRouterClient used by the pipeline test."""

    def __init__(self):
        self.request_count = 0
        self._lock = threading.Lock()
        self.on_request = None

    def list_models(self):
        return list(_FAKE_CATALOGUE)

    def chat(self, model, messages, temperature=None, max_tokens=None, usage=None):
        with self._lock:
            self.request_count += 1
        if usage is not None:  # exercise the telemetry/usage plumbing
            usage.update({"prompt_tokens": 20, "completion_tokens": 40, "total_tokens": 60})
        system = messages[0]["content"]
        if "lead planner" in system:
            return json.dumps({"subtasks": [
                {"id": "t1", "description": "Analyse the problem",
                 "role": "reasoning", "acceptance": "clear analysis", "depends_on": []},
                {"id": "t2", "description": "Write the answer",
                 "role": "general", "acceptance": "complete answer", "depends_on": ["t1"]},
            ]})
        if "rigorous, skeptical reviewer" in system:
            return json.dumps({"score": 90, "passed": True, "feedback": ""})
        if "expert judge" in system:
            return "MERGED: best-of solution from %s." % model
        if "integrator" in system:
            return "INTEGRATED DELIVERABLE covering all subtasks."
        if "verify whether a DELIVERABLE" in system:
            return json.dumps({"score": 95, "complete": True, "missing": ""})
        if system.startswith("Revise the DELIVERABLE"):
            return "REFINED DELIVERABLE."
        return "Worker output from %s." % model


class MultiProviderFakeClient(FakeClient):
    def list_models(self):
        return [
            {"id": canonical_model_id("gemini", "models/gemini-2.5-flash"),
             "provider": "gemini", "upstream_id": "models/gemini-2.5-flash",
             "name": "Gemini Flash", "context_length": 1000000,
             "free_tier": True, "free_kind": "free_api"},
            {"id": canonical_model_id("together", "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8"),
             "provider": "together", "upstream_id": "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8",
             "name": "Qwen3 Coder", "context_length": 131072,
             "free_tier": True, "free_kind": "credits"},
            {"id": canonical_model_id("huggingface", "openai/gpt-oss-120b"),
             "provider": "huggingface", "upstream_id": "openai/gpt-oss-120b",
             "name": "GPT OSS", "context_length": 131072,
             "free_tier": True, "free_kind": "credits"},
        ]


class _RotatingClient(FakeClient):
    """Rate-limits the first model it sees, succeeds afterwards."""

    def __init__(self):
        super().__init__()
        self._first = None

    def chat(self, model, messages, temperature=None, max_tokens=None, usage=None):
        if self._first is None:
            self._first = model
            raise RateLimited("simulated 429 on %s" % model, retry_after=0.01)
        if model == self._first:
            raise RateLimited("still limited", retry_after=0.01)
        return "ok from %s" % model


class _ScriptedClient(FakeClient):
    """Returns a fixed queue of responses regardless of model/prompt."""

    def __init__(self, responses):
        super().__init__()
        self._responses = list(responses)

    def chat(self, model, messages, temperature=None, max_tokens=None, usage=None):
        with self._lock:
            self.request_count += 1
        if self._responses:
            return self._responses.pop(0)
        return json.dumps({"thought": "done", "tool": "finish",
                           "args": {"summary": "done"}})


class _FailProviderClient(FakeClient):
    """The top-ranked provider 404s; the router must fall through to a good one."""

    def list_models(self):
        return [
            {"id": canonical_model_id("fireworks", "accounts/fireworks/models/deepseek-r1"),
             "provider": "fireworks",
             "upstream_id": "accounts/fireworks/models/deepseek-r1",
             "name": "DeepSeek R1", "context_length": 163840,
             "free_tier": True, "free_kind": "credits"},
            {"id": "meta-llama/llama-3.3-70b-instruct:free", "provider": "openrouter",
             "upstream_id": "meta-llama/llama-3.3-70b-instruct:free",
             "name": "Llama 3.3", "context_length": 131000,
             "pricing": {"prompt": "0", "completion": "0"},
             "free_tier": True, "free_kind": "zero"},
        ]

    def chat(self, model, messages, temperature=None, max_tokens=None, usage=None):
        with self._lock:
            self.request_count += 1
        if model.startswith("fireworks:"):
            from .client import ModelUnavailable
            raise ModelUnavailable("404 Model not found: " + model)
        return "ok from " + model


class _GodModeAllClient(FakeClient):
    def list_models(self):
        return [
            {"id": "plain/general-chat:free", "name": "General Chat",
             "context_length": 8000, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "coder/qwen-coder:free", "name": "Coder",
             "context_length": 8000, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "reason/deepseek-r1:free", "name": "Reasoner",
             "context_length": 8000, "pricing": {"prompt": "0", "completion": "0"}},
        ]

    def chat(self, model, messages, temperature=None, max_tokens=None, usage=None):
        with self._lock:
            self.request_count += 1
        return "ok from " + model


class _AuthFailThenOkClient(FakeClient):
    def list_models(self):
        return [
            {"id": canonical_model_id("huggingface", "deepseek-ai/DeepSeek-R1"),
             "provider": "huggingface", "upstream_id": "deepseek-ai/DeepSeek-R1",
             "name": "Bad Auth", "context_length": 8000,
             "free_tier": True, "free_kind": "credits"},
            {"id": canonical_model_id("huggingface", "Qwen/Qwen3-Coder"),
             "provider": "huggingface", "upstream_id": "Qwen/Qwen3-Coder",
             "name": "Bad Auth 2", "context_length": 8000,
             "free_tier": True, "free_kind": "credits"},
            {"id": "openrouter/good-chat:free", "provider": "openrouter",
             "upstream_id": "openrouter/good-chat:free",
             "name": "Good", "context_length": 8000,
             "pricing": {"prompt": "0", "completion": "0"},
             "free_tier": True, "free_kind": "zero"},
        ]

    def chat(self, model, messages, temperature=None, max_tokens=None, usage=None):
        with self._lock:
            self.request_count += 1
        if model.startswith("huggingface:"):
            raise AuthError("simulated bad Hugging Face token")
        return "ok from " + model


class _SilentUI:
    """No-op UI so tests stay quiet."""

    def __getattr__(self, _name):
        def _noop(*_a, **_k):
            return None
        return _noop

    def confirm(self, *_a, **_k):
        return False


class _ProviderOwner:
    def __init__(self, settings=None):
        self.s = settings or Settings(api_key="x", min_request_interval=0.0)
        self.provider_errors = {}


class _OpenRouterCatalogueAdapter(OpenAICompatibleProvider):
    def _json_request(self, *_a, **_k):
        return {"data": [
            {"id": "openai/gpt-4o", "name": "GPT-4o",
             "pricing": {"prompt": "0.0000025", "completion": "0.00001"}},
            {"id": "z-ai/glm-5.2", "name": "GLM 5.2 paid",
             "pricing": {"prompt": "0.000001", "completion": "0.000001"}},
            {"id": "deepseek/deepseek-r1:free", "name": "DeepSeek R1",
             "context_length": 64000,
             "pricing": {"prompt": "0", "completion": "0"}},
        ]}


class _OpenAICatalogueAdapter(OpenAICompatibleProvider):
    def _json_request(self, *_a, **_k):
        return {"data": [
            {"id": "gpt-5.5", "name": "GPT-5.5",
             "context_length": 400000},
            {"id": "text-embedding-3-large", "name": "embedding"},
        ]}


class _AnthropicAdapter(AnthropicProvider):
    def _json_request(self, url, method="GET", body=None, **_k):
        if method == "GET" and url.endswith("/models"):
            return {"data": [
                {"id": "claude-sonnet-4-6", "display_name": "Claude Sonnet 4.6"},
            ]}
        assert method == "POST" and url.endswith("/messages"), url
        assert body["system"] == "sys", body
        assert body["messages"] == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ], body
        return {"content": [{"type": "text", "text": "anthropic ok"}]}


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #
def _check_json_extraction():
    cases = [
        ('{"a": 1}', {"a": 1}),
        ('here you go:\n```json\n{"a": 2}\n```\nthanks', {"a": 2}),
        ('prefix [1, 2, 3] suffix', [1, 2, 3]),
        ('noise {"nested": {"x": [1,2]}} more noise', {"nested": {"x": [1, 2]}}),
        ('text with "quoted } brace" {"ok": true} end', {"ok": True}),
    ]
    for text, expected in cases:
        got = agents.extract_json(text)
        assert got == expected, "extract_json(%r) -> %r != %r" % (text, got, expected)
    assert agents.extract_json("no json here") is None


def _check_plan_parsing():
    plan = agents.parse_plan('{"subtasks":[{"description":"do x","role":"coder"},'
                             '{"id":"t2","description":"do y","depends_on":["t1","ghost"]}]}')
    assert plan and len(plan) == 2, plan
    assert plan[0]["id"] == "t1" and plan[0]["role"] == "coder"
    # the unknown "ghost" dependency must be dropped:
    assert plan[1]["depends_on"] == ["t1"], plan[1]
    assert agents.parse_plan("garbage") is None


def _check_verdict_parsing():
    score, passed, _ = agents.parse_verdict('{"score": 85, "passed": true}', threshold=80)
    assert score == 85 and passed is True
    # explicit pass but below threshold must NOT pass:
    score, passed, _ = agents.parse_verdict('{"score": 70, "passed": true}', threshold=80)
    assert passed is False, (score, passed)


def _check_registry():
    reg = ModelRegistry(Settings(api_key="x"))
    models = reg.load(FakeClient())
    ids = {m.id for m in models}
    assert "openai/gpt-4o" not in ids, "paid model leaked into free registry"
    assert len(models) == 4, ids
    coders = reg.select("coder", n=2)
    assert any("coder" in m.id for m in coders), [m.id for m in coders]
    # diversity: 3 picks should span >=2 vendors
    picks = reg.select("general", n=3)
    assert len({m.vendor for m in picks}) >= 2, [m.id for m in picks]
    # cooldown removes a model from selection
    top = reg.select("general", n=1)[0]
    reg.penalize(top.id, retry_after=999)
    assert reg.select("general", n=1)[0].id != top.id


def _check_multi_provider_registry():
    assert split_model_id("gemini:models/gemini-2.5-flash") == (
        "gemini", "models/gemini-2.5-flash")
    assert split_model_id("anthropic:claude-sonnet-4-6") == (
        "anthropic", "claude-sonnet-4-6")
    # Historical OpenRouter ids can contain :free and must remain unprefixed.
    assert split_model_id("deepseek/deepseek-r1:free") == (
        "openrouter", "deepseek/deepseek-r1:free")

    reg = ModelRegistry(Settings(api_key="x"))
    reg.load(MultiProviderFakeClient())
    picks = reg.select("reasoning", n=3)
    assert picks and all(m.provider == "gemini" for m in picks), [m.id for m in picks]
    coders = reg.select("coder", n=1)
    assert coders and coders[0].provider == "gemini", coders
    assert all(m.free_kind != "credits" for m in reg.select("general", n=10)), \
        "credit-backed routes must not be selected as workers by default"


def _check_openrouter_catalogue_filter():
    adapter = _OpenRouterCatalogueAdapter(_ProviderOwner(), "openrouter", "x",
                                          "https://example.test")
    models = adapter.list_models()
    ids = {m["upstream_id"] for m in models}
    assert "deepseek/deepseek-r1:free" in ids, ids
    assert "z-ai/glm-5.2" in ids, ids
    paid_glm = next(m for m in models if m["upstream_id"] == "z-ai/glm-5.2")
    assert paid_glm["free_kind"] == "paid", paid_glm
    assert "openai/gpt-4o" not in ids, ids


def _check_godmode_api_provider_adapters():
    openai = _OpenAICatalogueAdapter(_ProviderOwner(), "openai", "x",
                                     "https://example.test", "credits")
    models = openai.list_models()
    ids = {m["upstream_id"] for m in models}
    assert "gpt-5.5" in ids, ids
    assert "text-embedding-3-large" not in ids, ids

    anthropic = _AnthropicAdapter(_ProviderOwner(), "anthropic", "x",
                                  "https://example.test")
    models = anthropic.list_models()
    assert models and models[0]["provider"] == "anthropic", models
    text = anthropic.chat_once("claude-sonnet-4-6", [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ], temperature=0.2, max_tokens=100)
    assert text == "anthropic ok", text

    px = OpenRouterClient(Settings(provider_api_keys={"perplexity": "x"},
                                   enabled_providers="perplexity",
                                   min_request_interval=0.0))
    sonar = px.list_models()
    assert any(m["upstream_id"] == "sonar" for m in sonar), sonar


def _check_godmode_provider_catalog():
    text = format_godmode_catalog()
    assert "ChatGPT" in text and "openai" in text, text
    assert "Claude2" in text and "anthropic" in text, text
    assert "Bing" in text and "webapp-only" in text, text


def _check_model_rotation():
    settings = Settings(api_key="x", min_request_interval=0.0)
    reg = ModelRegistry(settings)
    reg.load(FakeClient())
    orch = Orchestrator(settings, _RotatingClient(), reg, _SilentUI())
    text, model = orch._call_role("general", [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
    assert text.startswith("ok from"), (text, model)


def _check_tools():
    root = tempfile.mkdtemp(prefix="ofo_tools_")
    try:
        tb = ToolBox(Settings(api_key="x", max_tool_output=20), _SilentUI(),
                     root=root, auto_approve=True, allow_bash=False)
        assert "run_bash" not in tb.names(), "bash should be disabled"
        assert "consult_models" not in tb.names(), "consult tool needs a callback"
        assert "web_search" not in tb.names(), "web tools need a browser bridge"
        assert "master_audio" in tb.names(), "audio mastering tool should be available"

        r = tb.run("write_file", {"path": "a.txt", "content": "hello world"})
        assert r.ok and os.path.isfile(os.path.join(root, "a.txt")), r.output

        r = tb.run("read_file", {"path": "a.txt"})
        assert r.ok and "hello" in r.output, r.output

        r = tb.run("list_dir", {"path": "."})
        assert "a.txt" in r.output, r.output

        r = tb.run("edit_file", {"path": "a.txt", "find": "hello", "replace": "bye"})
        assert r.ok, r.output
        with open(os.path.join(root, "a.txt")) as fh:
            assert fh.read() == "bye world"

        # sandbox: escaping the root must be refused
        r = tb.run("read_file", {"path": "../../etc/hostname"})
        assert not r.ok and "escape" in r.output, r.output

        # disabled bash returns an error rather than executing
        r = tb.run("run_bash", {"command": "echo hi"})
        assert not r.ok and "disabled" in r.output, r.output

        r = tb.run("master_audio", {"path": "missing.wav"})
        assert not r.ok and "no such audio file" in r.output, r.output

        # truncation honours max_tool_output
        tb.run("write_file", {"path": "big.txt", "content": "x" * 200})
        r = tb.run("read_file", {"path": "big.txt"})
        assert "truncated" in r.output, r.output
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _check_browser_web_tools():
    root = tempfile.mkdtemp(prefix="ofo_webtools_")
    calls = []

    def fake_browser(command, timeout=30.0):
        calls.append((command, timeout))
        return {"ok": True, "output": {"received": command}}

    try:
        tb = ToolBox(Settings(api_key="x"), _SilentUI(), root=root,
                     auto_approve=True, allow_bash=False,
                     browser_bridge=fake_browser)
        for name in ("browser_tabs", "browser_find_tab", "web_search",
                     "web_extract", "web_crawl"):
            assert name in tb.names(), tb.names()
            assert name in tb.spec(), tb.spec()

        r = tb.run("browser_find_tab", {"query": "bing webmaster"})
        assert r.ok, r.output
        assert calls[-1][0]["op"] == "find_tab", calls[-1]
        assert calls[-1][0]["query"] == "bing webmaster", calls[-1]

        r = tb.run("web_search", {"query": "open source LLM orchestration", "limit": 3})
        assert r.ok, r.output
        assert calls[-1][0]["op"] == "search", calls[-1]
        assert calls[-1][0]["query"] == "open source LLM orchestration", calls[-1]
        assert calls[-1][0]["limit"] == 3, calls[-1]

        r = tb.run("web_extract", {"url": "https://example.com", "selector": "main"})
        assert r.ok, r.output
        assert calls[-1][0]["op"] == "extract", calls[-1]
        assert calls[-1][0]["url"] == "https://example.com", calls[-1]

        r = tb.run("web_crawl", {"url": "https://example.com", "max_pages": 2,
                                 "depth": 1, "same_domain": "false"})
        assert r.ok, r.output
        assert calls[-1][0]["op"] == "crawl", calls[-1]
        assert calls[-1][0]["urls"] == ["https://example.com"], calls[-1]
        assert calls[-1][0]["max_pages"] == 2, calls[-1]
        assert calls[-1][0]["same_domain"] is False, calls[-1]

        r = tb.run("web_search", {"query": ""})
        assert not r.ok and "query" in r.output, r.output
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _check_browser_access_blocked_stops():
    class _BrowserBlockedClient(FakeClient):
        def chat(self, model, messages, temperature=None, max_tokens=None, usage=None):
            with self._lock:
                self.request_count += 1
            return json.dumps({
                "thought": "try to read a page",
                "tool": "web_extract",
                "args": {"url": "https://example.com", "what": "text"},
            })

    def blocked_browser(_command, timeout=30.0):
        return {"ok": False, "output": "host access not granted yet"}

    root = tempfile.mkdtemp(prefix="ofo_browser_block_")
    try:
        settings = Settings(api_key="x", min_request_interval=0.0,
                            verify_finish=False, max_steps=5)
        client = _BrowserBlockedClient()
        reg = ModelRegistry(settings)
        reg.load(client)
        router = ModelRouter(settings, client, reg)
        tb = ToolBox(settings, _SilentUI(), root=root, allow_bash=False,
                     auto_approve=True, browser_bridge=blocked_browser)
        agent = Agent(settings, router, _SilentUI(), tb, root=root)
        result = agent.handle("research UFOs on the web")
        assert result.startswith("Blocked: browser website access is not granted"), result
        assert client.request_count == 1, client.request_count
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _check_consult_models_tool():
    root = tempfile.mkdtemp(prefix="ofo_consult_")
    calls = []

    def fake_consult(prompt, role="reasoning", max_models=None):
        calls.append((prompt, role, max_models))
        return "consensus for: " + prompt

    try:
        tb = ToolBox(Settings(api_key="x"), _SilentUI(), root=root,
                     auto_approve=True, allow_bash=False,
                     model_consultant=fake_consult)
        assert "consult_models" in tb.names(), tb.names()
        assert "consult_models" in tb.spec(), tb.spec()
        assert "run_bash" not in tb.spec(), tb.spec()
        r = tb.run("consult_models", {
            "prompt": "choose mastering parameters",
            "max_models": 7,
        })
        assert r.ok and "consensus" in r.output, r.output
        assert calls == [("choose mastering parameters", "all", 7)], calls
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _check_godmode_diversity():
    from .godmode import GodMode
    settings = Settings(api_key="x", min_request_interval=0.0)
    client = FakeClient()
    reg = ModelRegistry(settings)
    reg.load(client)
    gm = GodMode(settings, ModelRouter(settings, client, reg), reg)
    picks = gm._models_for("all", 3)
    assert len(picks) == 3, [m.id for m in picks]
    assert len({m.vendor for m in picks}) == 3, "panel must be diverse vendors"
    res = gm.run("hello", role="all", width=2, synthesize=True)
    assert len(res.answers) == 2, res.answers


def _check_consult_default_cap():
    from .cli import _build_model_consultant
    settings = Settings(api_key="x", min_request_interval=0.0,
                        consult_default_models=2)
    client = FakeClient()
    reg = ModelRegistry(settings)
    reg.load(client)
    router = ModelRouter(settings, client, reg)
    consult = _build_model_consultant(settings, router, reg, _SilentUI())
    # No max_models -> must NOT consult all 4; capped to the default of 2.
    out = consult("please advise", role="all", max_models=None)
    assert "consulted 2 model(s)" in out, out
    # Explicit max_models widens it deliberately.
    out2 = consult("again", role="all", max_models=3)
    assert "consulted 3 model(s)" in out2, out2


def _check_moonshot_provider():
    from .client import PROVIDER_BASE_URLS, OPENAI_COMPATIBLE, OpenRouterClient
    from .config import PROVIDER_ORDER, PROVIDER_KEY_ENVS
    assert "moonshot" in PROVIDER_ORDER, PROVIDER_ORDER
    assert PROVIDER_BASE_URLS.get("moonshot"), "moonshot base url missing"
    assert "moonshot" in OPENAI_COMPATIBLE, "moonshot should be OpenAI-compatible"
    assert PROVIDER_KEY_ENVS["moonshot"] == "MOONSHOT_API_KEY"
    client = OpenRouterClient(Settings(api_key="", provider_api_keys={"moonshot": "sk-x"}))
    assert "moonshot" in client.enabled_provider_names(), client.enabled_provider_names()


def _check_login_env_update():
    from . import login
    root = tempfile.mkdtemp(prefix="ofo_login_")
    old = os.environ.get("XDG_CONFIG_HOME")
    try:
        os.environ["XDG_CONFIG_HOME"] = root
        # the user's four resolve to canonical provider ids
        assert login.resolve(["openai", "claude", "gemini", "kimi"]) == \
            ["openai", "anthropic", "gemini", "moonshot"]
        login.update_env({"OPENAI_API_KEY": "sk-a", "MOONSHOT_API_KEY": "sk-b"})
        login.update_env({"OPENAI_API_KEY": "sk-a2", "GEMINI_API_KEY": "AIza-x"})
        content = open(login.env_path()).read()
        assert "OPENAI_API_KEY=sk-a2" in content, content
        assert "OPENAI_API_KEY=sk-a\n" not in content, "old value not replaced cleanly"
        assert "MOONSHOT_API_KEY=sk-b" in content, "existing key must be preserved"
        assert "GEMINI_API_KEY=AIza-x" in content, "new key must be added"
        login.remove_env(["OPENAI_API_KEY"])
        content = open(login.env_path()).read()
        assert "OPENAI_API_KEY" not in content and "MOONSHOT_API_KEY=sk-b" in content
    finally:
        if old is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = old
        shutil.rmtree(root, ignore_errors=True)


def _check_temperature_adaptation():
    from .client import ModelUnavailable, OpenAICompatibleProvider
    owner = _ProviderOwner()

    class _TempPicky(OpenAICompatibleProvider):
        seen = []
        def _json_request(self, url, method="GET", body=None, headers=None, timeout=None):
            _TempPicky.seen.append(dict(body or {}))
            if "temperature" in (body or {}):
                raise ModelUnavailable("invalid temperature: only 1 is allowed for this model")
            return {"choices": [{"message": {"content": "ok"}}]}

    p = _TempPicky(owner, "moonshot", "k", "https://api.example/v1")
    assert p.chat_once("kimi-k2.7", [{"role": "user", "content": "hi"}], 0.3, 100) == "ok"
    assert len(_TempPicky.seen) == 2 and "temperature" not in _TempPicky.seen[1]

    class _MaxTokPicky(OpenAICompatibleProvider):
        seen = []
        def _json_request(self, url, method="GET", body=None, headers=None, timeout=None):
            _MaxTokPicky.seen.append(dict(body or {}))
            if "max_tokens" in (body or {}):
                raise ModelUnavailable("Unsupported parameter: 'max_tokens' is not "
                                       "supported; use 'max_completion_tokens'.")
            return {"choices": [{"message": {"content": "ok2"}}]}

    q = _MaxTokPicky(owner, "openai", "k", "https://api.example/v1")
    assert q.chat_once("o3", [{"role": "user", "content": "hi"}], 0.3, 100) == "ok2"
    assert "max_completion_tokens" in _MaxTokPicky.seen[-1] \
        and "max_tokens" not in _MaxTokPicky.seen[-1]


def _check_non_chat_filter():
    from .client import _chatlike_model
    for bad in ("sora-2", "gpt-4o-transcribe", "gpt-realtime", "davinci-002",
                "babbage-002", "o3-deep-research", "gemini-2.5-flash-image",
                "google/lyria-3-pro-preview", "gpt-3.5-turbo-instruct",
                "text-embedding-3-large", "dall-e-3", "whisper-1"):
        assert not _chatlike_model(bad, {}), "must reject non-chat model: " + bad
    for good in ("gpt-5.5", "claude-opus-4-8", "qwen/qwen3-coder", "gpt-4o-mini",
                 "kimi-k2.7-code", "moonshot-v1-128k", "deepseek-r1",
                 "gpt-4o-search-preview", "meta-llama/llama-3.3-70b-instruct"):
        assert _chatlike_model(good, {}), "must accept chat model: " + good


def _check_free_only():
    catalogue = [
        {"id": "deepseek/deepseek-r1:free", "provider": "openrouter",
         "upstream_id": "deepseek/deepseek-r1:free", "free_tier": True,
         "free_kind": "zero", "context_length": 64000,
         "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "gemini:models/gemini-2.5-flash", "provider": "gemini",
         "upstream_id": "models/gemini-2.5-flash", "free_tier": True,
         "free_kind": "free_api", "context_length": 1000000},
        {"id": "openai:gpt-5.5", "provider": "openai", "upstream_id": "gpt-5.5",
         "free_tier": True, "free_kind": "credits", "context_length": 0},
        {"id": "mystery/no-price", "provider": "openrouter",
         "upstream_id": "mystery/no-price", "context_length": 8000},
    ]

    class _Cat:
        def list_models(self):
            return list(catalogue)

    reg = ModelRegistry(Settings(api_key="x", free_only=True))
    reg.load(_Cat())
    kinds = {m.free_kind for m in reg.models}
    assert "credits" not in kinds, [m.id for m in reg.models]
    assert "zero" in kinds and "free_api" in kinds, kinds
    assert all("mystery/no-price" != m.id for m in reg.models), \
        "unknown-cost model must be excluded in free-only mode"
    reg2 = ModelRegistry(Settings(api_key="x", free_only=False))
    reg2.load(_Cat())
    assert any(m.free_kind == "credits" for m in reg2.models), "paid routes kept only for explicit advisor opt-in"
    assert all("mystery/no-price" != m.id for m in reg2.models), \
        "unknown-cost model must not be treated as free"
    assert all(m.free_kind != "credits" for m in reg2.select("general", n=10)), \
        "default worker routing must not silently use paid/credit routes"


def _check_free_candidate_discovery():
    """Free-candidate reporting excludes paid/unknown routes and ranks roles sanely."""
    from .registry import (ROLE_CODER, _is_paid_route, free_classification,
                           free_classification_tier, _base_score)
    from .team import _role_score, build_team, format_free_candidates

    class _CandidateClient(FakeClient):
        def list_models(self):
            return [
                {"id": canonical_model_id("openai", "gpt-5.5"), "provider": "openai",
                 "upstream_id": "gpt-5.5", "name": "GPT-5.5", "context_length": 400000,
                 "free_tier": True, "free_kind": "credits"},
                {"id": canonical_model_id("anthropic", "claude-sonnet-4-6"),
                 "provider": "anthropic", "upstream_id": "claude-sonnet-4-6",
                 "name": "Claude Sonnet", "context_length": 200000,
                 "free_tier": True, "free_kind": "credits"},
                {"id": canonical_model_id("moonshot", "kimi-k2.7-code"),
                 "provider": "moonshot", "upstream_id": "kimi-k2.7-code",
                 "name": "Kimi first-party", "context_length": 128000,
                 "free_tier": True, "free_kind": "credits"},
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-flash",
                 "name": "Gemini 2.5 Flash", "context_length": 1000000,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash-lite"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-flash-lite",
                 "name": "Gemini 2.5 Flash Lite", "context_length": 1000000,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": canonical_model_id("gemini", "models/gemini-3.0-flash-preview"),
                 "provider": "gemini", "upstream_id": "models/gemini-3.0-flash-preview",
                 "name": "Gemini newer Flash", "context_length": 1000000,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": "moonshotai/kimi-k2.6:free", "provider": "openrouter",
                 "upstream_id": "moonshotai/kimi-k2.6:free", "name": "Kimi K2.6",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "moonshotai/kimi-k2.7-code:free", "provider": "openrouter",
                 "upstream_id": "moonshotai/kimi-k2.7-code:free", "name": "Kimi K2.7 Code",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "z-ai/glm-4.5-air:free", "provider": "openrouter",
                 "upstream_id": "z-ai/glm-4.5-air:free", "name": "GLM free",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "qwen/qwen3-coder:free", "provider": "openrouter",
                 "upstream_id": "qwen/qwen3-coder:free", "name": "Qwen Coder",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "plain/general-chat:free", "provider": "openrouter",
                 "upstream_id": "plain/general-chat:free", "name": "General",
                 "context_length": 8000, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "mystery/no-price", "provider": "openrouter",
                 "upstream_id": "mystery/no-price", "name": "Unknown",
                 "context_length": 8000},
                {"id": canonical_model_id("together", "mystery-no-price"),
                 "provider": "together", "upstream_id": "mystery-no-price",
                 "name": "Commercial unknown", "context_length": 8000},
            ]

    settings = Settings(api_key="x", min_request_interval=0.0)
    reg = ModelRegistry(settings)
    reg.load(_CandidateClient())
    by_id = {m.id: m for m in reg.models}

    assert _is_paid_route(by_id[canonical_model_id("openai", "gpt-5.5")])
    assert free_classification(by_id[canonical_model_id("openai", "gpt-5.5")]) == \
        "frontier/paid"
    assert _is_paid_route(by_id[canonical_model_id("anthropic", "claude-sonnet-4-6")])
    assert free_classification(by_id[canonical_model_id("anthropic", "claude-sonnet-4-6")]) == \
        "frontier/paid"
    assert _is_paid_route(by_id[canonical_model_id("moonshot", "kimi-k2.7-code")])
    assert free_classification(by_id[canonical_model_id("moonshot", "kimi-k2.7-code")]) == \
        "paid"
    assert "mystery/no-price" not in by_id, "unknown-cost route must not load as free"

    gemini = by_id[canonical_model_id("gemini", "models/gemini-2.5-flash")]
    assert not _is_paid_route(gemini), gemini
    assert free_classification(gemini) == "free-tier / quota-limited", gemini
    assert free_classification_tier(gemini) == 1, gemini
    assert _base_score("google/gemini-3.0-flash-preview") >= 82

    kimi = by_id["moonshotai/kimi-k2.7-code:free"]
    assert not _is_paid_route(kimi), kimi
    assert free_classification(kimi) == "openrouter :free", kimi
    assert free_classification_tier(kimi) == 3, kimi
    assert ROLE_CODER in kimi.tags, kimi.tags

    coder = by_id["qwen/qwen3-coder:free"]
    general = by_id["plain/general-chat:free"]
    for label in ("Code Worker", "Refactor Worker", "Test Worker", "Firefox/UI Worker"):
        assert _role_score(reg, coder, ROLE_CODER, label) > \
            _role_score(reg, general, ROLE_CODER, label), label

    report = format_free_candidates(reg, settings, explain=True, size=10)
    assert "moonshotai/kimi-k2.6:free" in report, report
    assert "moonshotai/kimi-k2.7-code:free" in report, report
    assert "gemini:models/gemini-2.5-flash" in report, report
    assert "Tier 1 paid-provider free-tier / quota-limited" in report, report
    assert "Tier 3 OpenRouter :free" in report, report
    assert "paid-provider free-tier preferred first, then verified free routes" in report, report
    assert "free-tier / quota-limited" in report, report
    assert "openrouter :free" in report, report
    assert "role scores:" in report, report
    assert "openai:gpt-5.5" not in report, report
    assert "anthropic:claude-sonnet-4-6" not in report, report
    assert "moonshot:kimi-k2.7-code [Kimi/Moonshot] excluded: paid hosted route" \
        in report, report
    assert "together:mystery-no-price" not in report, report

    strict = ModelRegistry(Settings(api_key="x", free_only=True))
    strict.load(_CandidateClient())
    strict_ids = {m.id for m in strict.models}
    assert canonical_model_id("openai", "gpt-5.5") not in strict_ids
    assert canonical_model_id("anthropic", "claude-sonnet-4-6") not in strict_ids
    assert canonical_model_id("moonshot", "kimi-k2.7-code") not in strict_ids
    assert "mystery/no-price" not in strict_ids
    assert canonical_model_id("together", "mystery-no-price") not in strict_ids

    class _TierClient(FakeClient):
        def list_models(self):
            return [
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-flash",
                 "name": "Gemini Flash", "context_length": 32000,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": canonical_model_id("gemini", "neutral/equal-chat"),
                 "provider": "gemini", "upstream_id": "neutral/equal-chat",
                 "name": "Equal Gemini", "context_length": 32000,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": "neutral/equal-chat:free", "provider": "openrouter",
                 "upstream_id": "neutral/equal-chat:free", "name": "Equal OR",
                 "context_length": 32000,
                 "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "qwen/qwen3-coder:free", "provider": "openrouter",
                 "upstream_id": "qwen/qwen3-coder:free", "name": "Qwen Coder",
                 "context_length": 32000,
                 "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
            ]

    tier_reg = ModelRegistry(Settings(api_key="x", min_request_interval=0.0))
    tier_reg.load(_TierClient())
    tier_by_id = {m.id: m for m in tier_reg.models}
    gem_equal = tier_by_id[canonical_model_id("gemini", "neutral/equal-chat")]
    or_equal = tier_by_id["neutral/equal-chat:free"]
    assert tier_reg.score(gem_equal, "general") > tier_reg.score(or_equal, "general"), \
        (tier_reg.score(gem_equal, "general"), tier_reg.score(or_equal, "general"))
    qwen = tier_by_id["qwen/qwen3-coder:free"]
    assert _role_score(tier_reg, qwen, ROLE_CODER, "Code Worker") > \
        _role_score(tier_reg, gem_equal, ROLE_CODER, "Code Worker")


def _check_chinese_frontier_preference_layer():
    from .registry import (chinese_frontier_bonus, chinese_frontier_family,
                           _is_paid_route)
    from .team import build_team, format_free_candidates

    class _ChineseClient(FakeClient):
        def list_models(self):
            return [
                {"id": "plain/general-chat:free", "provider": "openrouter",
                 "upstream_id": "plain/general-chat:free", "name": "General",
                 "context_length": 8000, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "z-ai/glm-5.2", "provider": "openrouter",
                 "upstream_id": "z-ai/glm-5.2", "name": "GLM 5.2 paid",
                 "context_length": 200000,
                 "pricing": {"prompt": "0.000001", "completion": "0.000001"}},
                {"id": "z-ai/glm-5.2:free", "provider": "openrouter",
                 "upstream_id": "z-ai/glm-5.2:free", "name": "GLM 5.2 free",
                 "context_length": 200000,
                 "pricing": {"prompt": "0", "completion": "0"}, "free_tier": True},
                {"id": "qwen/qwen3-coder:free", "provider": "openrouter",
                 "upstream_id": "qwen/qwen3-coder:free", "name": "Qwen Coder",
                 "context_length": 131072,
                 "pricing": {"prompt": "0", "completion": "0"}, "free_tier": True},
                {"id": "deepseek/deepseek-r1:free", "provider": "openrouter",
                 "upstream_id": "deepseek/deepseek-r1:free", "name": "DeepSeek R1",
                 "context_length": 64000,
                 "pricing": {"prompt": "0", "completion": "0"}, "free_tier": True},
                {"id": "moonshotai/kimi-k2.7-code:free", "provider": "openrouter",
                 "upstream_id": "moonshotai/kimi-k2.7-code:free", "name": "Kimi K2.7",
                 "context_length": 131072,
                 "pricing": {"prompt": "0", "completion": "0"}, "free_tier": True},
                {"id": "minimax/minimax-m3:free", "provider": "openrouter",
                 "upstream_id": "minimax/minimax-m3:free", "name": "MiniMax M3",
                 "context_length": 1000000,
                 "pricing": {"prompt": "0", "completion": "0"}, "free_tier": True},
            ]

    strict = Settings(api_key="x", free_only=True, min_request_interval=0.0)
    reg = ModelRegistry(strict)
    reg.load(_ChineseClient())
    ids = {m.id for m in reg.models}
    assert "z-ai/glm-5.2" not in ids, ids
    assert "z-ai/glm-5.2:free" in ids, ids
    assert any(e["id"] == "z-ai/glm-5.2" and "paid hosted" in e["reason"]
               for e in reg.excluded_models), reg.excluded_models

    glm_free = next(m for m in reg.models if m.id == "z-ai/glm-5.2:free")
    assert not _is_paid_route(glm_free)
    assert chinese_frontier_family(glm_free) == "GLM"
    assert chinese_frontier_bonus(glm_free, "reasoning") > 0

    for mid, family in (
        ("qwen/qwen3-coder:free", "Qwen"),
        ("deepseek/deepseek-r1:free", "DeepSeek"),
        ("moonshotai/kimi-k2.7-code:free", "Kimi/Moonshot"),
        ("minimax/minimax-m3:free", "MiniMax"),
    ):
        m = next(x for x in reg.models if x.id == mid)
        assert chinese_frontier_family(m) == family, (mid, chinese_frontier_family(m))
        assert chinese_frontier_bonus(m, "coder") > 0, mid

    team = build_team(reg, strict, size=2)
    code_worker = [m for m in team.members if m.role == "Code Worker"][0]
    assert code_worker.model == "qwen/qwen3-coder:free", team.payload()
    assert not any(m.model == "z-ai/glm-5.2" for m in team.members), team.payload()

    report = format_free_candidates(reg, strict, explain=True, size=10)
    assert "Chinese/open frontier candidates" in report, report
    assert "z-ai/glm-5.2:free" in report, report
    assert "z-ai/glm-5.2 [GLM] desired Chinese frontier model excluded: paid hosted route" \
        in report, report

    class _PaidOnlyChinese(FakeClient):
        def list_models(self):
            return [
                {"id": "plain/general-chat:free", "provider": "openrouter",
                 "upstream_id": "plain/general-chat:free", "name": "General",
                 "context_length": 8000, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "z-ai/glm-5.2", "provider": "openrouter",
                 "upstream_id": "z-ai/glm-5.2", "name": "GLM 5.2 paid",
                 "context_length": 200000,
                 "pricing": {"prompt": "0.000001", "completion": "0.000001"}},
            ]

    paid_reg = ModelRegistry(strict)
    paid_reg.load(_PaidOnlyChinese())
    paid_report = format_free_candidates(paid_reg, strict)
    assert "desired Chinese frontier model excluded: paid hosted route" in paid_report
    assert "no verified free GLM 5.2 hosted route found" in paid_report
    assert not any(m.id == "z-ai/glm-5.2" for m in paid_reg.models)

    hosted_only = OpenRouterClient(Settings(enabled_providers="local-open",
                                           min_request_interval=0.0))
    assert hosted_only.enabled_provider_names() == [], hosted_only.enabled_provider_names()


def _check_max_zero_cost_performance_layer():
    """Zero-cost source classes are explicit and never silently spend paid routes."""
    from .registry import (ROLE_GENERAL, ROLE_REASONING, free_classification,
                           zero_cost_source_class, _is_paid_route)
    from .team import (_role_score, build_team, format_team,
                       format_zero_cost_sources)

    class _DirectPaidAndFree(FakeClient):
        def list_models(self):
            return [
                {"id": canonical_model_id("openai", "gpt-5.5"), "provider": "openai",
                 "upstream_id": "gpt-5.5", "name": "OpenAI paid",
                 "context_length": 400000, "free_tier": True, "free_kind": "credits"},
                {"id": canonical_model_id("anthropic", "claude-opus-4-8"),
                 "provider": "anthropic", "upstream_id": "claude-opus-4-8",
                 "name": "Claude paid", "context_length": 200000,
                 "free_tier": True, "free_kind": "credits"},
                {"id": canonical_model_id("moonshot", "kimi-k2.7-code"),
                 "provider": "moonshot", "upstream_id": "kimi-k2.7-code",
                 "name": "Kimi direct paid", "context_length": 128000,
                 "free_tier": True, "free_kind": "credits"},
                {"id": canonical_model_id("deepseek", "deepseek-chat"),
                 "provider": "deepseek", "upstream_id": "deepseek-chat",
                 "name": "DeepSeek direct paid", "context_length": 64000,
                 "free_tier": True, "free_kind": "credits"},
                {"id": "moonshotai/kimi-k2.6:free", "provider": "openrouter",
                 "upstream_id": "moonshotai/kimi-k2.6:free", "name": "Kimi OR free",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "deepseek/deepseek-r1-0528:free", "provider": "openrouter",
                 "upstream_id": "deepseek/deepseek-r1-0528:free", "name": "DeepSeek OR free",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "qwen/qwen3-coder:free", "provider": "openrouter",
                 "upstream_id": "qwen/qwen3-coder:free", "name": "Qwen Coder",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": "unknown/no-price", "provider": "together",
                 "upstream_id": "unknown/no-price", "name": "Unknown cost",
                 "context_length": 8000},
            ]

    strict = Settings(api_key="x", free_only=True, min_request_interval=0.0,
                      max_zero_cost_performance=True)
    reg = ModelRegistry(strict)
    reg.load(_DirectPaidAndFree())
    ids = {m.id for m in reg.models}
    assert canonical_model_id("openai", "gpt-5.5") not in ids, ids
    assert canonical_model_id("anthropic", "claude-opus-4-8") not in ids, ids
    assert canonical_model_id("moonshot", "kimi-k2.7-code") not in ids, ids
    assert canonical_model_id("deepseek", "deepseek-chat") not in ids, ids
    assert "unknown/no-price" not in ids, ids
    assert "moonshotai/kimi-k2.6:free" in ids, ids
    assert "deepseek/deepseek-r1-0528:free" in ids, ids
    assert zero_cost_source_class(next(m for m in reg.models
                                       if m.id == "moonshotai/kimi-k2.6:free")) == \
        "openrouter_free"
    assert any("OpenAI" in e["family"] for e in reg.excluded_models), reg.excluded_models
    assert any("Claude/Anthropic" in e["family"] for e in reg.excluded_models), \
        reg.excluded_models
    assert any("Kimi/Moonshot" in e["family"] for e in reg.excluded_models), \
        reg.excluded_models
    assert any("DeepSeek" in e["family"] for e in reg.excluded_models), reg.excluded_models

    class _GeminiFreeTierAdapter(GeminiProvider):
        def _json_request(self, *_a, **_k):
            return {"models": [
                {"name": "models/gemini-2.5-pro", "displayName": "Gemini 2.5 Pro",
                 "supportedGenerationMethods": ["generateContent"],
                 "inputTokenLimit": 1000000, "freeTier": True},
                {"name": "models/gemini-2.5-pro-studio-only",
                 "displayName": "Gemini Pro Studio Visible",
                 "supportedGenerationMethods": ["generateContent"],
                 "inputTokenLimit": 1000000},
                {"name": "models/gemini-2.5-flash", "displayName": "Gemini Flash",
                 "supportedGenerationMethods": ["generateContent"],
                 "inputTokenLimit": 1000000},
            ]}

    gem_rows = _GeminiFreeTierAdapter(_ProviderOwner(), "gemini", "x",
                                      "https://example.test").list_models()
    gem_by_id = {m["upstream_id"]: m for m in gem_rows}
    assert gem_by_id["models/gemini-2.5-pro"]["free_kind"] == "free_api", gem_rows
    assert gem_by_id["models/gemini-2.5-pro-studio-only"]["free_kind"] == "unknown", \
        gem_rows
    gem_reg = ModelRegistry(Settings(api_key="x", free_only=True,
                                     max_zero_cost_performance=True,
                                     pro_quota_strategy="conserve"))

    class _GeminiClient(FakeClient):
        def list_models(self):
            return list(gem_rows) + [
                {"id": "qwen/qwen3-coder:free", "provider": "openrouter",
                 "upstream_id": "qwen/qwen3-coder:free", "name": "Qwen Coder",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
            ]

    gem_reg.load(_GeminiClient())
    gem_ids = {m.id for m in gem_reg.models}
    assert canonical_model_id("gemini", "models/gemini-2.5-pro") in gem_ids, gem_ids
    assert canonical_model_id("gemini", "models/gemini-2.5-pro-studio-only") not in gem_ids, \
        gem_ids
    assert any(e["provider"] == "gemini" and "unknown-cost" in e["reason"]
               for e in gem_reg.excluded_models), gem_reg.excluded_models
    pro = next(m for m in gem_reg.models if "gemini-2.5-pro" in m.id)
    flash = next(m for m in gem_reg.models if "gemini-2.5-flash" in m.id)
    assert _role_score(gem_reg, pro, ROLE_REASONING, "Lead Planner") > \
        _role_score(gem_reg, flash, ROLE_REASONING, "Lead Planner")
    assert _role_score(gem_reg, pro, ROLE_REASONING, "Critic/Verifier") > \
        _role_score(gem_reg, flash, ROLE_REASONING, "Critic/Verifier")
    assert _role_score(gem_reg, pro, ROLE_REASONING, "Advisor (free)") > \
        _role_score(gem_reg, flash, ROLE_REASONING, "Advisor (free)")
    assert _role_score(gem_reg, pro, ROLE_GENERAL, "Docs/README Worker") < \
        _role_score(gem_reg, flash, ROLE_GENERAL, "Docs/README Worker")

    # Promo-credit routes require explicit opt-in AND all hard caps.
    no_promo = _OpenAICatalogueAdapter(_ProviderOwner(), "openai", "x",
                                       "https://example.test", "credits").list_models()
    assert all(m["free_kind"] == "credits" for m in no_promo), no_promo
    zero_cap = Settings(api_key="x", allow_promo_credits=True,
                        promo_credit_provider="openai",
                        promo_credit_budget_usd=0.0,
                        promo_credit_max_calls=2,
                        promo_credit_max_tokens=4096)
    capped_off = _OpenAICatalogueAdapter(_ProviderOwner(zero_cap), "openai", "x",
                                         "https://example.test", "credits").list_models()
    assert all(m["free_kind"] == "credits" for m in capped_off), capped_off
    promo_settings = Settings(api_key="x", allow_promo_credits=True,
                              promo_credit_provider="openai,anthropic",
                              promo_credit_budget_usd=1.0,
                              promo_credit_max_calls=2,
                              promo_credit_max_tokens=4096)
    promo_openai = _OpenAICatalogueAdapter(_ProviderOwner(promo_settings), "openai", "x",
                                           "https://example.test", "credits").list_models()
    assert any(m["free_kind"] == "promo_credit" for m in promo_openai), promo_openai
    promo_anthropic = _AnthropicAdapter(_ProviderOwner(promo_settings), "anthropic", "x",
                                        "https://example.test").list_models()
    assert any(m["free_kind"] == "promo_credit" for m in promo_anthropic), promo_anthropic

    class _PromoWorker(FakeClient):
        def list_models(self):
            return [
                {"id": canonical_model_id("openai", "gpt-5.5"), "provider": "openai",
                 "upstream_id": "gpt-5.5", "name": "OpenAI promo",
                 "context_length": 400000, "free_tier": True, "free_kind": "promo_credit"},
                {"id": canonical_model_id("anthropic", "claude-opus-4-8"),
                 "provider": "anthropic", "upstream_id": "claude-opus-4-8",
                 "name": "Claude promo", "context_length": 200000,
                 "free_tier": True, "free_kind": "promo_credit"},
                {"id": "qwen/qwen3-coder:free", "provider": "openrouter",
                 "upstream_id": "qwen/qwen3-coder:free", "name": "Qwen Coder",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
            ]

    promo_reg = ModelRegistry(Settings(api_key="x", free_only=True,
                                       allow_promo_credits=True,
                                       promo_credit_provider="openai,anthropic",
                                       promo_credit_budget_usd=1.0,
                                       promo_credit_max_calls=2,
                                       promo_credit_max_tokens=4096))
    promo_reg.load(_PromoWorker())
    assert any(m.free_kind == "promo_credit" for m in promo_reg.models), promo_reg.models
    assert all(not m.id.startswith(("openai:", "anthropic:"))
               for m in promo_reg.select("coder", n=5)), promo_reg.select("coder", n=5)
    team = build_team(promo_reg, promo_reg.s, size=2)
    assert all(not m.model.startswith(("openai:", "anthropic:")) for m in team.members), \
        team.payload()
    promo_model = next(m for m in promo_reg.models if m.free_kind == "promo_credit")
    assert _is_paid_route(promo_model)
    assert free_classification(promo_model) == "promotional credit / capped"
    assert zero_cost_source_class(promo_model) == "promotional_credit"

    class _TargetedOpenRouter(OpenRouterProvider):
        def _json_request(self, url, method="GET", body=None, headers=None, timeout=None):
            if url.endswith("/models"):
                return {"data": [
                    {"id": "plain/general-chat:free", "name": "Generic",
                     "context_length": 8000,
                     "pricing": {"prompt": "0", "completion": "0"}},
                ]}
            if "qwen%2Fqwen3-coder%3Afree" in url or "qwen%2Fqwen3-coder%3Afree" in url:
                return {"id": "qwen/qwen3-coder:free", "name": "Qwen targeted",
                        "context_length": 131072,
                        "pricing": {"prompt": "0", "completion": "0"}}
            if "qwen%2Fqwen3-coder%3Afree" not in url and "qwen%2Fqwen3-coder%3Afree" not in url:
                raise OpenRouterError("not found")
            raise OpenRouterError("not found")

    target_settings = Settings(api_key="x", max_zero_cost_performance=True,
                               probe_openrouter_free_families=True)
    targeted = _TargetedOpenRouter(_ProviderOwner(target_settings), "openrouter", "x",
                                   "https://example.test", "zero").list_models()
    assert any(m["upstream_id"] == "qwen/qwen3-coder:free" for m in targeted), targeted

    no_local = OpenRouterClient(Settings(enabled_providers="local-open,oobabooga",
                                         min_request_interval=0.0))
    assert no_local.enabled_provider_names() == [], no_local.enabled_provider_names()
    assert no_local.list_models() == []

    report = format_zero_cost_sources(promo_reg, promo_reg.s)
    assert "Maximum zero-cost performance sources" in report, report
    assert "promotional-credit routes available" in report, report
    assert "paid desired models excluded" in report, report
    assert "missing desired free routes" in report, report
    assert "auto-recharge: disabled" in report, report
    assert "hosted/API-only" in report, report

    max_settings = Settings(api_key="x", free_only=True, max_zero_cost_performance=True)
    max_reg = ModelRegistry(max_settings)
    max_reg.load(_DirectPaidAndFree())
    max_team = build_team(max_reg, max_settings, size=2)
    max_text = format_team(max_team)
    assert "max zero-cost performance: on" in max_text, max_text
    assert "hard paid block: active" in max_text, max_text
    assert "no local route support active" in max_text, max_text

    client = OpenRouterClient(Settings(provider_api_keys={"openai": "x"},
                                       enabled_providers="openai",
                                       allow_promo_credits=True,
                                       promo_credit_provider="openai",
                                       promo_credit_budget_usd=1.0,
                                       promo_credit_max_calls=1,
                                       promo_credit_max_tokens=2,
                                       min_request_interval=0.0))
    try:
        client.chat("openai:gpt-5.5", [{"role": "user", "content": "too many tokens"}],
                    max_tokens=10)
        assert False, "promo token cap should block before request"
    except BudgetExceeded:
        pass


def _check_gemini_pro_probe_activation():
    """HTTP-200 generateContent probe activates the quota-limited 2.5 Pro brain."""
    from .registry import free_classification, zero_cost_source_class
    from .team import zero_cost_summary

    catalogue = {"models": [
        {"name": "models/gemini-2.5-pro", "displayName": "Gemini 2.5 Pro",
         "supportedGenerationMethods": ["generateContent"],
         "inputTokenLimit": 1048576},
        {"name": "models/gemini-3.1-pro-preview",
         "displayName": "Gemini 3.1 Pro Preview",
         "supportedGenerationMethods": ["generateContent"],
         "inputTokenLimit": 1048576},
        {"name": "models/gemini-2.5-flash", "displayName": "Gemini 2.5 Flash",
         "supportedGenerationMethods": ["generateContent"],
         "inputTokenLimit": 1048576},
    ]}

    class _ProbedGemini(GeminiProvider):
        probed = []

        def _json_request(self, url, method="GET", body=None, headers=None,
                          timeout=None):
            if ":generateContent" in url:
                _ProbedGemini.probed.append((url, body))
                # Live-observed reply shape: HTTP 200 with usageMetadata and
                # modelVersion, but thinking consumed the small output budget.
                return {
                    "candidates": [{"content": {"role": "model"},
                                    "finishReason": "MAX_TOKENS", "index": 0}],
                    "usageMetadata": {"promptTokenCount": 5,
                                      "thoughtsTokenCount": 60,
                                      "totalTokenCount": 65},
                    "modelVersion": "gemini-2.5-pro",
                    "serviceTier": "standard",
                }
            return catalogue

    probe_on = Settings(api_key="x", free_only=True, min_request_interval=0.0,
                        max_zero_cost_performance=True,
                        probe_gemini_free_tier=True)
    _ProbedGemini.probed = []
    rows = _ProbedGemini(_ProviderOwner(probe_on), "gemini", "x",
                         "https://example.test").list_models()
    by_upstream = {m["upstream_id"]: m for m in rows}
    pro = by_upstream["models/gemini-2.5-pro"]
    assert pro["free_kind"] == "free_api", rows
    assert pro["probe"]["reachable"] is True, pro
    assert pro["probe"]["http_status"] == 200, pro
    assert pro["probe"]["service_tier"] == "standard", pro
    assert pro["probe"]["probe_output_truncated"] is True, pro
    assert pro["probe"]["model_version"] == "gemini-2.5-pro", pro
    # The probe must give thinking models room to answer (old budget was 8).
    assert all(b["generationConfig"]["maxOutputTokens"] >= 32
               for _u, b in _ProbedGemini.probed), _ProbedGemini.probed
    # Only the stable allow-listed 2.5 Pro id is probed; 3.1 Pro Preview stays
    # unknown-cost/excluded without official free-tier metadata.
    assert len(_ProbedGemini.probed) == 1, _ProbedGemini.probed
    assert "gemini-2.5-pro:generateContent" in _ProbedGemini.probed[0][0], \
        _ProbedGemini.probed
    assert by_upstream["models/gemini-3.1-pro-preview"]["free_kind"] == "unknown", rows
    assert by_upstream["models/gemini-2.5-flash"]["free_kind"] == "free_api", rows

    class _GeminiProClient(FakeClient):
        def list_models(self):
            return list(rows) + [
                {"id": "qwen/qwen3-coder:free", "provider": "openrouter",
                 "upstream_id": "qwen/qwen3-coder:free", "name": "Qwen Coder",
                 "context_length": 131072,
                 "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
            ]

    reg = ModelRegistry(probe_on)
    reg.load(_GeminiProClient())
    pro_id = canonical_model_id("gemini", "models/gemini-2.5-pro")
    ids = {m.id for m in reg.models}
    assert pro_id in ids, ids
    assert canonical_model_id("gemini", "models/gemini-3.1-pro-preview") not in ids, ids
    pro_info = next(m for m in reg.models if m.id == pro_id)
    assert free_classification(pro_info) == "free-tier / quota-limited", pro_info
    assert zero_cost_source_class(pro_info) == "confirmed_free_tier", pro_info
    assert reg.probe_reports.get(pro_id, {}).get("http_status") == 200, \
        reg.probe_reports
    summary = zero_cost_summary(reg, probe_on)
    assert summary["gemini_pro_brain"] == "active", summary
    assert summary["pro_brain_active"] is True, summary
    assert summary["gemini_pro_probe"]["http_status"] == 200, summary
    assert summary["gemini_pro_probe"]["service_tier"] == "standard", summary
    assert summary["gemini_pro_probe"]["probe_output_truncated"] is True, summary
    assert summary["pro_quota_strategy"] == "conserve", summary

    # Without the probe flag no probe request is made and Pro stays unknown.
    _ProbedGemini.probed = []
    rows_off = _ProbedGemini(_ProviderOwner(), "gemini", "x",
                             "https://example.test").list_models()
    assert not _ProbedGemini.probed, _ProbedGemini.probed
    off = {m["upstream_id"]: m for m in rows_off}["models/gemini-2.5-pro"]
    assert off["free_kind"] == "unknown", rows_off

    # A failed probe (quota/auth error) never activates the Pro brain.
    class _FailingProbeGemini(GeminiProvider):
        def _json_request(self, url, method="GET", body=None, headers=None,
                          timeout=None):
            if ":generateContent" in url:
                raise RateLimited("simulated 429: quota exhausted")
            return catalogue

    rows_fail = _FailingProbeGemini(_ProviderOwner(probe_on), "gemini", "x",
                                    "https://example.test").list_models()
    fail = {m["upstream_id"]: m for m in rows_fail}["models/gemini-2.5-pro"]
    assert fail["free_kind"] == "unknown", rows_fail
    assert fail["probe"]["reachable"] is False, rows_fail


def _check_gemini_pro_brain_team_roles():
    """Active 2.5 Pro brain leads planning/critique; Qwen keeps the code seat."""
    from .team import build_team, format_team

    pro_probe = {"reachable": True,
                 "status": "reachable (probe_output_truncated)",
                 "http_status": 200, "service_tier": "standard",
                 "model_version": "gemini-2.5-pro",
                 "finish_reason": "MAX_TOKENS",
                 "probe_output_truncated": True,
                 "usage_metadata_present": True}

    def free_row(mid, ctx=131072):
        return {"id": mid, "provider": "openrouter", "upstream_id": mid,
                "name": mid, "context_length": ctx,
                "pricing": {"prompt": "0", "completion": "0"},
                "free_tier": True, "free_kind": "zero"}

    class _MaxZeroClient(FakeClient):
        def list_models(self):
            return [
                {"id": canonical_model_id("gemini", "models/gemini-2.5-pro"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-pro",
                 "name": "Gemini 2.5 Pro", "context_length": 1048576,
                 "free_tier": True, "free_kind": "free_api",
                 "probe": dict(pro_probe)},
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-flash",
                 "name": "Gemini 2.5 Flash", "context_length": 1048576,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash-lite"),
                 "provider": "gemini",
                 "upstream_id": "models/gemini-2.5-flash-lite",
                 "name": "Gemini 2.5 Flash Lite", "context_length": 1048576,
                 "free_tier": True, "free_kind": "free_api"},
                free_row("qwen/qwen3-coder:free"),
                free_row("qwen/qwen3-next-80b-a3b-instruct:free"),
                free_row("deepseek/deepseek-r1-0528:free"),
                free_row("z-ai/glm-4.6:free", ctx=200000),
                free_row("minimax/minimax-m3:free", ctx=1000000),
                free_row("moonshotai/kimi-k2.6:free"),
                free_row("meta-llama/llama-3.3-70b-instruct:free"),
            ]

    settings = Settings(api_key="x", free_only=True, min_request_interval=0.0,
                        max_zero_cost_performance=True,
                        pro_quota_strategy="conserve")
    reg = ModelRegistry(settings)
    reg.load(_MaxZeroClient())
    team = build_team(reg, settings, size=10)
    by_role = {m.role: m for m in team.members}
    pro_id = canonical_model_id("gemini", "models/gemini-2.5-pro")

    assert by_role["Lead Planner"].model == pro_id, team.payload()
    assert by_role["Code Worker"].model == "qwen/qwen3-coder:free", team.payload()
    selected = {m.model for m in team.members}
    assert "qwen/qwen3-next-80b-a3b-instruct:free" in selected, selected
    # Critic/Verifier and Advisor rank the Pro brain first; the seats stay
    # with collaborators because the brain already holds Lead Planner.
    critic = by_role["Critic/Verifier"]
    advisor = by_role["Advisor (free)"]
    assert critic.model != pro_id and critic.fallbacks[0] == pro_id, team.payload()
    assert advisor.model != pro_id and advisor.fallbacks[0] == pro_id, team.payload()

    zc = team.payload()["zero_cost_status"]
    assert zc["gemini_pro_brain"] == "active", zc
    assert zc["pro_brain_active"] is True, zc
    assert zc["gemini_pro_probe"]["http_status"] == 200, zc
    assert zc["chinese_frontier_team_status"] == "ok", zc
    assert zc["chinese_frontier_selected"] >= 3, zc

    text = format_team(team)
    assert "Gemini Pro brain: active" in text, text
    assert "Gemini 2.5 Pro probe: HTTP 200, serviceTier standard" in text, text
    assert "Pro quota strategy: conserve" in text, text
    assert "Chinese/open frontier team: OK" in text, text
    assert "Chinese/open frontier selected:" in text, text
    assert "missing desired Chinese free routes:" in text, text
    assert "paid desired Chinese models excluded:" in text, text

    # Slow-advisor guard: measured-slow strong free models must not occupy the
    # Advisor seat while the Pro brain is reachable. The brain doubles up
    # (Lead Planner + Advisor) without counting as degradation, and the slow
    # models stay fallback/deep-review only.
    class _SlowAdvisorClient(FakeClient):
        def list_models(self):
            return ([r for r in _MaxZeroClient().list_models()
                     if "flash-lite" not in r["id"]]
                    + [free_row("openai/gpt-oss-120b:free")])

    slow_reg = ModelRegistry(settings)
    slow_reg.load(_SlowAdvisorClient())
    lb = Leaderboard(os.path.join(tempfile.mkdtemp(prefix="ofo_proadv_"),
                                  "lb.json"))
    for _ in range(3):
        lb.record("openai/gpt-oss-120b:free", ok=True, latency=112.0, tokens=300)
        lb.record("meta-llama/llama-3.3-70b-instruct:free", ok=True,
                  latency=95.0, tokens=300)
    slow_reg.leaderboard = lb
    slow_team = build_team(slow_reg, settings, size=10)
    slow_by_role = {m.role: m for m in slow_team.members}

    slow_advisor = slow_by_role["Advisor (free)"]
    assert slow_advisor.model == pro_id, slow_team.payload()
    assert "Pro brain advisor guard" in slow_advisor.reason, slow_advisor.reason
    assert slow_by_role["Lead Planner"].model == pro_id, slow_team.payload()
    assert slow_by_role["Code Worker"].model == "qwen/qwen3-coder:free", \
        slow_team.payload()
    # Deliberate brain reuse for the Advisor seat is not degradation.
    assert slow_team.degraded is False, slow_team.payload()
    # The slow strong model holds only the fallback/deep-review seat.
    gpt_members = [m for m in slow_team.members
                   if m.model == "openai/gpt-oss-120b:free"]
    assert gpt_members and gpt_members[0].role == "Fallback Worker", \
        slow_team.payload()
    assert "slow" in gpt_members[0].warning.lower(), gpt_members[0].warning
    assert not any(m.model == "meta-llama/llama-3.3-70b-instruct:free"
                   for m in slow_team.members
                   if m.role == "Advisor (free)"), slow_team.payload()
    zc_slow = slow_team.payload()["zero_cost_status"]
    assert zc_slow["chinese_frontier_selected"] >= 2, zc_slow


def _check_chinese_frontier_min_presence():
    """Top-N guarantees >=2 verified free Chinese/open-frontier seats when available."""
    from .team import build_team, format_team, zero_cost_summary

    def or_row(mid, ctx=131072, paid=False):
        price = ({"prompt": "0.000001", "completion": "0.000002"} if paid
                 else {"prompt": "0", "completion": "0"})
        return {"id": mid, "provider": "openrouter", "upstream_id": mid,
                "name": mid, "context_length": ctx, "pricing": price,
                "free_tier": not paid,
                "free_kind": "paid" if paid else "zero"}

    class _SwapClient(FakeClient):
        def list_models(self):
            return [
                {"id": canonical_model_id("gemini", "models/gemini-2.5-pro"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-pro",
                 "name": "Gemini 2.5 Pro", "context_length": 1048576,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-flash",
                 "name": "Gemini 2.5 Flash", "context_length": 1048576,
                 "free_tier": True, "free_kind": "free_api"},
                or_row("openai/gpt-oss-120b:free"),
                or_row("meta-llama/llama-3.3-70b-instruct:free"),
                # Weak-prior Chinese routes that lose every organic seat.
                or_row("deepseek/deepseek-lite-preview:free"),
                or_row("deepseek/deepseek-mini-preview:free"),
            ]

    max_zero = Settings(api_key="x", free_only=True, min_request_interval=0.0,
                        max_zero_cost_performance=True,
                        pro_quota_strategy="conserve")
    reg = ModelRegistry(max_zero)
    reg.load(_SwapClient())
    team = build_team(reg, max_zero, size=4)
    pro_id = canonical_model_id("gemini", "models/gemini-2.5-pro")
    chinese = [m for m in team.members if m.model.startswith("deepseek/")]
    assert len(chinese) == 2, team.payload()
    by_role = {m.role: m for m in team.members}
    assert by_role["Lead Planner"].model == pro_id, team.payload()  # brain protected
    assert any("minimum Chinese/open-frontier presence policy" in m.reason
               for m in chinese), team.payload()
    zc = team.payload()["zero_cost_status"]
    assert zc["chinese_frontier_team_status"] == "ok", zc
    assert zc["chinese_frontier_selected"] == 2, zc

    # The guarantee is a --max-zero-cost-performance policy, not a global one.
    plain = Settings(api_key="x", free_only=True, min_request_interval=0.0)
    plain_reg = ModelRegistry(plain)
    plain_reg.load(_SwapClient())
    plain_team = build_team(plain_reg, plain, size=4)
    assert not any(m.model.startswith("deepseek/") for m in plain_team.members), \
        plain_team.payload()

    class _OneChineseClient(FakeClient):
        def list_models(self):
            return [
                {"id": canonical_model_id("gemini", "models/gemini-2.5-pro"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-pro",
                 "name": "Gemini 2.5 Pro", "context_length": 1048576,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-flash",
                 "name": "Gemini 2.5 Flash", "context_length": 1048576,
                 "free_tier": True, "free_kind": "free_api"},
                or_row("qwen/qwen3-coder:free"),
                or_row("openai/gpt-oss-120b:free"),
                or_row("meta-llama/llama-3.3-70b-instruct:free"),
            ]

    one_reg = ModelRegistry(max_zero)
    one_reg.load(_OneChineseClient())
    one_team = build_team(one_reg, max_zero, size=4)
    zc_one = one_team.payload()["zero_cost_status"]
    assert zc_one["chinese_frontier_team_status"] == "degraded", zc_one
    assert zc_one["chinese_frontier_reason"] == \
        "only 1 verified free Chinese/open frontier routes available", zc_one
    one_by_role = {m.role: m for m in one_team.members}
    assert one_by_role["Code Worker"].model == "qwen/qwen3-coder:free", \
        one_team.payload()
    one_text = format_team(one_team)
    assert "Chinese/open frontier team: degraded (only 1 verified free" \
        in one_text, one_text

    # Paid hosted Chinese routes stay excluded under --free-only and are
    # reported, together with the still-missing desired :free routes.
    class _PaidChineseClient(FakeClient):
        def list_models(self):
            return [
                or_row("qwen/qwen3-coder:free"),
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-flash",
                 "name": "Gemini 2.5 Flash", "context_length": 1048576,
                 "free_tier": True, "free_kind": "free_api"},
                or_row("z-ai/glm-5.2", paid=True),
                or_row("moonshotai/kimi-k2.7-code", paid=True),
                or_row("deepseek/deepseek-v4", paid=True),
                or_row("minimax/minimax-m3", paid=True),
            ]

    paid_reg = ModelRegistry(max_zero)
    paid_reg.load(_PaidChineseClient())
    paid_ids = {m.id for m in paid_reg.models}
    for mid in ("z-ai/glm-5.2", "moonshotai/kimi-k2.7-code",
                "deepseek/deepseek-v4", "minimax/minimax-m3"):
        assert mid not in paid_ids, paid_ids
    paid_summary = zero_cost_summary(paid_reg, max_zero)
    excluded_ids = {row["id"]
                    for row in paid_summary["paid_desired_chinese_excluded"]}
    assert {"z-ai/glm-5.2", "moonshotai/kimi-k2.7-code",
            "deepseek/deepseek-v4", "minimax/minimax-m3"} <= excluded_ids, \
        paid_summary
    missing = set(paid_summary["missing_desired_chinese_free_routes"])
    assert "moonshotai/kimi-k2.6:free" in missing, paid_summary
    assert "deepseek/deepseek-r1-0528:free" in missing, paid_summary
    assert "minimax/*:free" in missing, paid_summary
    assert "z-ai/glm*:free" in missing, paid_summary
    assert not any("gpt-oss" in mid for mid in missing), paid_summary


def _check_compact_model_report():
    """Explain output previews only 8 paid desired exclusions by default."""
    from .team import format_free_candidates, format_zero_cost_sources

    paid_ids = (["z-ai/glm-paid-%02d" % i for i in range(6)]
                + ["minimax/minimax-paid-%02d" % i for i in range(6)])

    class _ManyPaidClient(FakeClient):
        def list_models(self):
            rows = [
                {"id": "qwen/qwen3-coder:free", "provider": "openrouter",
                 "upstream_id": "qwen/qwen3-coder:free", "name": "Qwen Coder",
                 "context_length": 131072,
                 "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
            ]
            for mid in paid_ids:
                rows.append({"id": mid, "provider": "openrouter",
                             "upstream_id": mid, "name": mid,
                             "context_length": 131072,
                             "pricing": {"prompt": "0.000001",
                                         "completion": "0.000002"},
                             "free_kind": "paid"})
            return rows

    strict = Settings(api_key="x", free_only=True, min_request_interval=0.0)
    reg = ModelRegistry(strict)
    reg.load(_ManyPaidClient())
    assert len([e for e in reg.excluded_models if e.get("family")]) == 12, \
        reg.excluded_models

    compact = format_free_candidates(reg, strict)
    assert paid_ids[0] in compact, compact
    assert paid_ids[7] in compact, compact
    assert paid_ids[8] not in compact, compact
    assert paid_ids[11] not in compact, compact
    assert ("... and 4 more (use --verbose-model-report for the full list)"
            in compact), compact

    verbose = Settings(api_key="x", free_only=True, min_request_interval=0.0,
                       verbose_model_report=True)
    full = format_free_candidates(reg, verbose)
    for mid in paid_ids:
        assert mid in full, (mid, full)
    assert "--verbose-model-report for the full list" not in full, full

    # The dedicated sources audit stays detailed (40-row cap unchanged).
    sources = format_zero_cost_sources(reg, strict)
    for mid in paid_ids:
        assert mid in sources, (mid, sources)


def _check_team_diversity_score_margin():
    """Vendor diversity must not override a much better role fit."""
    from .team import build_team

    class _DiversityClient(FakeClient):
        def list_models(self):
            return [
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-flash",
                 "name": "Gemini Flash", "context_length": 32000,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": canonical_model_id("gemini", "models/gemini-2.5-flash-lite"),
                 "provider": "gemini", "upstream_id": "models/gemini-2.5-flash-lite",
                 "name": "Gemini Flash Lite", "context_length": 32000,
                 "free_tier": True, "free_kind": "free_api"},
                {"id": "weak/general-chat:free", "provider": "openrouter",
                 "upstream_id": "weak/general-chat:free", "name": "Weak General",
                 "context_length": 32000, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
            ]

    settings = Settings(api_key="x", min_request_interval=0.0)
    reg = ModelRegistry(settings)
    reg.load(_DiversityClient())
    team = build_team(reg, settings, size=2)
    payload = team.payload()
    code_worker = [m for m in team.members if m.role == "Code Worker"][0]
    assert code_worker.model == canonical_model_id("gemini", "models/gemini-2.5-flash-lite"), \
        payload
    assert "role score" in code_worker.reason and "base" in code_worker.reason, payload


def _check_cli_candidate_flags():
    from .cli import _build_parser
    args = _build_parser().parse_args([
        "--show-free-candidates", "--explain-model-selection",
        "--show-zero-cost-sources", "--max-zero-cost-performance",
        "--probe-gemini-free-tier", "--show-gemini-free-tier",
        "--probe-provider-credits", "--probe-openrouter-free-families",
        "--allow-promo-credits", "--promo-credit-budget-usd", "1",
        "--promo-credit-max-calls", "2", "--promo-credit-max-tokens", "4096",
        "--promo-credit-provider", "openai,anthropic",
        "--pro-quota-strategy", "balanced", "--verbose-model-report"])
    assert args.show_free_candidates is True
    assert args.explain_model_selection is True
    assert args.verbose_model_report is True
    assert args.show_zero_cost_sources is True
    assert args.max_zero_cost_performance is True
    assert args.probe_gemini_free_tier is True
    assert args.show_gemini_free_tier is True
    assert args.probe_provider_credits is True
    assert args.probe_openrouter_free_families is True
    assert args.allow_promo_credits is True
    assert args.promo_credit_budget_usd == 1
    assert args.promo_credit_max_calls == 2
    assert args.promo_credit_max_tokens == 4096
    assert args.promo_credit_provider == "openai,anthropic"
    assert args.pro_quota_strategy == "balanced"


def _check_web_events():
    from .web import EventBus, WebUI
    bus = EventBus()
    sub = bus.subscribe()
    bus.publish({"type": "x", "n": 1})
    assert sub.get_nowait()["n"] == 1
    ui = WebUI(bus)
    ui.agent_step(1, "m", "thinking", "read_file", {"path": "a"})
    replay = bus.subscribe()                     # fresh tab replays history
    seen = []
    while not replay.empty():
        seen.append(replay.get_nowait())
    assert any(e.get("type") == "step" and e.get("tool") == "read_file"
               for e in seen), seen

    # approval blocks until the browser answers
    sub3 = bus.subscribe()
    result = {}
    t = threading.Thread(target=lambda: result.__setitem__("r", ui.confirm("do X?")))
    t.start()
    aid = None
    for _ in range(8):
        ev = sub3.get(timeout=2)
        if ev.get("type") == "approval":
            aid = ev["id"]
            break
    assert aid is not None, "no approval event emitted"
    assert ui.resolve_approval(aid, True)
    t.join(timeout=2)
    assert result.get("r") is True
    assert ui.confirm("auto", assume_yes=True) is True


def _check_web_server():
    import urllib.request
    import urllib.error
    from .web import build_app, serve
    settings = Settings(api_key="x", min_request_interval=0.0)
    reg = ModelRegistry(settings)
    reg.load(FakeClient())
    try:
        app = build_app(settings, FakeClient(), reg, os.getcwd())
        httpd = serve(app, host="127.0.0.1", port=0, open_browser=False)
    except OSError:
        return  # environment can't bind a socket; skip rather than fail
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        base = "http://127.0.0.1:%d" % port
        html = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert "Free-Tier AI" in html and "EventSource" in html, "index html broken"
        data = json.loads(urllib.request.urlopen(base + "/api/models", timeout=5).read())
        assert data["count"] >= 1, data
        assert "providers" in data and "routing" in data, data
        team = json.loads(urllib.request.urlopen(base + "/api/model-team", timeout=5).read())
        assert "members" in team and "selected_models" in team, team
        assert team["members"], team
        assert "selection_policy" in team and "classification_tiers" in team, team
        assert all("classification_tier" in m and "free_classification" in m
                   for m in team["members"]), team
        req = urllib.request.Request(
            base + "/api/models",
            headers={"Origin": "moz-extension://test-extension"},
        )
        resp = urllib.request.urlopen(req, timeout=5)
        assert resp.headers.get("Access-Control-Allow-Origin") == \
            "moz-extension://test-extension"
        bad = urllib.request.Request(
            base + "/api/auto",
            data=b'{"on":true}',
            headers={"Origin": "https://example.com",
                     "Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad, timeout=5)
            assert False, "cross-site POST should be blocked"
        except urllib.error.HTTPError as exc:
            assert exc.code == 403, exc.code
    finally:
        httpd.shutdown()


def _check_model_team():
    from .team import build_team, format_team

    class _TeamClient(FakeClient):
        def list_models(self):
            rows = []
            for i in range(12):
                rows.append({
                    "id": "vendor%d/free-model-%02d:free" % (i, i),
                    "provider": "openrouter",
                    "upstream_id": "vendor%d/free-model-%02d:free" % (i, i),
                    "name": "Free %02d" % i,
                    "context_length": 8000 + i,
                    "pricing": {"prompt": "0", "completion": "0"},
                    "free_tier": True,
                    "free_kind": "zero",
                })
            rows.append({
                "id": "openrouter:openrouter/free",
                "provider": "openrouter",
                "upstream_id": "openrouter/free",
                "name": "OpenRouter router fallback",
                "context_length": 128000,
                "pricing": {"prompt": "0", "completion": "0"},
                "free_tier": True,
                "free_kind": "zero",
            })
            rows.append({
                "id": "safe/content-safety-coder:free",
                "provider": "openrouter",
                "upstream_id": "safe/content-safety-coder:free",
                "name": "Content Safety Coder",
                "context_length": 200000,
                "pricing": {"prompt": "0", "completion": "0"},
                "free_tier": True,
                "free_kind": "zero",
            })
            rows.append({
                "id": canonical_model_id("openai", "gpt-5.5"),
                "provider": "openai",
                "upstream_id": "gpt-5.5",
                "name": "Paid frontier",
                "context_length": 400000,
                "free_tier": True,
                "free_kind": "credits",
            })
            return rows

    settings = Settings(api_key="x", min_request_interval=0.0)
    reg = ModelRegistry(settings)
    reg.load(_TeamClient())
    team = build_team(reg, settings, size=10)
    payload = team.payload()
    assert len(team.members) == 10, payload
    assert not any(m.model.startswith("openai:") for m in team.members), payload
    assert not any(m.model == "openrouter:openrouter/free" for m in team.members), \
        "router alias should not be primary when 10 concrete free models exist"
    forbidden_safety_roles = {"Code Worker", "Refactor Worker", "Test Worker",
                              "Docs/README Worker", "Firefox/UI Worker"}
    assert not any("safety" in m.model.lower() and m.role in forbidden_safety_roles
                   for m in team.members), payload
    assert all("fallback_order" in m for m in payload["members"]), payload
    assert all("free_classification" in m and "reason" in m for m in payload["members"]), payload
    assert payload["status"] == "ok", payload

    small = ModelRegistry(settings)
    small.load(FakeClient())
    degraded = build_team(small, settings, size=10)
    assert degraded.degraded and degraded.healthy_free < 10, degraded.payload()

    class _DegradedAliasClient(FakeClient):
        def list_models(self):
            rows = []
            for i in range(9):
                rows.append({
                    "id": "vendor%d/free-model-%02d:free" % (i, i),
                    "provider": "openrouter",
                    "upstream_id": "vendor%d/free-model-%02d:free" % (i, i),
                    "name": "Free %02d" % i,
                    "context_length": 8000 + i,
                    "pricing": {"prompt": "0", "completion": "0"},
                    "free_tier": True,
                    "free_kind": "zero",
                })
            rows.append({
                "id": "openrouter:openrouter/free",
                "provider": "openrouter",
                "upstream_id": "openrouter/free",
                "name": "OpenRouter router fallback",
                "context_length": 128000,
                "pricing": {"prompt": "0", "completion": "0"},
                "free_tier": True,
                "free_kind": "zero",
            })
            return rows

    alias_reg = ModelRegistry(settings)
    alias_reg.load(_DegradedAliasClient())
    alias_team = build_team(alias_reg, settings, size=10)
    alias_payload = alias_team.payload()
    alias_rows = [m for m in alias_payload["members"]
                  if m["model"] == "openrouter:openrouter/free"]
    assert alias_team.degraded and alias_rows, alias_payload
    assert "router fallback / degraded mode" in alias_rows[0]["reason"], alias_payload
    assert alias_rows[0]["warning"] == "router fallback / degraded mode", alias_payload
    assert alias_rows[0]["classification_tier"] == 5, alias_payload
    assert alias_rows[0]["free_classification"] == "router fallback / degraded mode", \
        alias_payload

    strict = Settings(api_key="x", min_request_interval=0.0, free_only=True,
                      advisor_mode="opt-in-frontier")
    strict_reg = ModelRegistry(strict)
    strict_reg.load(_TeamClient())
    strict_team = build_team(strict_reg, strict, size=10)
    strict_payload = strict_team.payload()
    assert strict_payload["advisor_mode"] == "free-only", strict_payload
    assert strict_payload["raw_advisor_mode"] == "opt-in-frontier", strict_payload
    assert strict_payload["free_only_active"] is True, strict_payload
    assert "blocked" in strict_payload["advisor_policy_note"], strict_payload
    assert "advisor: free-only" in format_team(strict_team), format_team(strict_team)


def _check_pro_licenses():
    from .pro import run_self_tests
    assert run_self_tests()


def _check_audio_mastering_tool():
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return
    root = tempfile.mkdtemp(prefix="ofo_audio_")
    try:
        src = os.path.join(root, "tone.wav")
        rate = 44100
        with wave.open(src, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            frames = []
            for n in range(rate):
                val = int(0.2 * 32767 * math.sin(2 * math.pi * 440 * n / rate))
                frames.append(struct.pack("<h", val))
            wf.writeframes(b"".join(frames))

        tb = ToolBox(Settings(api_key="x", max_tool_output=2000), _SilentUI(),
                     root=root, auto_approve=True, allow_bash=False)
        r = tb.run("master_audio", {
            "path": "tone.wav",
            "output": "tone_tunecore_master.wav",
            "profile": "tunecore",
        })
        assert r.ok, r.output
        out = os.path.join(root, "tone_tunecore_master.wav")
        assert os.path.isfile(out) and os.path.getsize(out) > 1000, r.output
        assert tb.undo().ok
        assert not os.path.exists(out), "undo should remove created master"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _check_agent_loop():
    root = tempfile.mkdtemp(prefix="ofo_agent_")
    try:
        settings = Settings(api_key="x", min_request_interval=0.0,
                            verify_finish=False, max_steps=5)
        client = _ScriptedClient([
            json.dumps({"thought": "create file", "tool": "write_file",
                        "args": {"path": "greeting.txt", "content": "hello"}}),
            json.dumps({"thought": "done", "tool": "finish",
                        "args": {"summary": "created greeting.txt"}}),
        ])
        reg = ModelRegistry(settings)
        reg.load(client)
        router = ModelRouter(settings, client, reg)
        tb = ToolBox(settings, _SilentUI(), root=root,
                     auto_approve=True, allow_bash=False)
        agent = Agent(settings, router, _SilentUI(), tb, root=root)
        summary = agent.handle("create greeting.txt containing hello")
        assert "created" in summary.lower(), summary
        path = os.path.join(root, "greeting.txt")
        assert os.path.isfile(path), "agent did not create the file"
        with open(path) as fh:
            assert fh.read() == "hello"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _check_full_pipeline():
    settings = Settings(api_key="x", min_request_interval=0.0,
                        ensemble_size=2, max_task_attempts=2, refine_passes=0)
    reg = ModelRegistry(settings)
    reg.load(FakeClient())
    orch = Orchestrator(settings, FakeClient(), reg, _SilentUI())
    result = orch.run("Explain something complex and write it up.")
    assert result["deliverable"], "empty deliverable"
    assert result["score"] == 95, result["score"]
    assert result["status"] == "GOAL ACHIEVED", result["status"]
    assert result["requests"] > 0
    assert len(result["plan"]) == 2


def _check_lenient_json():
    # Literal newline inside a JSON string (what models emit for file content)
    # must parse - this was the #1 cause of agent stalls.
    txt = '{"tool": "write_file", "args": {"path": "x.py", "content": "a\nb"}}'
    obj = agents.extract_json(txt)
    assert obj and obj["args"]["content"] == "a\nb", obj
    # trailing-comma repair
    assert agents.extract_json('{"a": 1,}') == {"a": 1}
    # fenced + prose around it
    assert agents.extract_json('sure:\n```json\n{"ok": true}\n```') == {"ok": True}


def _check_normalize_action():
    a = agents.normalize_action({"tool": "read_file", "args": {"path": "x"}})
    assert a["tool"] == "read_file" and a["args"]["path"] == "x"
    # alternate key names
    a = agents.normalize_action({"name": "write_file",
                                 "arguments": {"path": "a", "content": "hi"}})
    assert a["tool"] == "write_file" and a["args"]["content"] == "hi"
    # OpenAI-style function call with stringified arguments
    a = agents.normalize_action({"function": {"name": "run_bash",
                                              "arguments": '{"command": "ls"}'}})
    assert a["tool"] == "run_bash" and a["args"]["command"] == "ls"
    # args inlined at the top level
    a = agents.normalize_action({"tool": "write_file", "path": "a", "content": "x"})
    assert a["args"]["path"] == "a" and a["args"]["content"] == "x"
    a = agents.normalize_action({"tool": "consult_models", "prompt": "advise",
                                 "max_models": 3})
    assert a["args"]["prompt"] == "advise" and a["args"]["max_models"] == 3
    a = agents.normalize_action({"tool": "master_audio", "path": "in.wav",
                                 "output": "out.wav", "profile": "tunecore"})
    assert a["args"]["output"] == "out.wav" and a["args"]["profile"] == "tunecore"
    a = agents.normalize_action({"tool": "web_search", "query": "latest docs",
                                 "engine": "duckduckgo", "limit": 5})
    assert a["args"]["query"] == "latest docs" and a["args"]["limit"] == 5
    a = agents.normalize_action({"tool": "web_crawl", "url": "https://example.com",
                                 "max_pages": 2, "same_domain": True})
    assert a["args"]["url"] == "https://example.com" and a["args"]["max_pages"] == 2
    assert agents.normalize_action({"thought": "no tool here"}) is None


def _check_provider_failover():
    settings = Settings(api_key="x", min_request_interval=0.0)
    reg = ModelRegistry(settings)
    client = _FailProviderClient()
    reg.load(client)
    router = ModelRouter(settings, client, reg)
    text, model = router.call("reasoning", [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
    # Credit-backed Fireworks is not an automatic worker route anymore; the
    # router should go directly to the verified zero-price OpenRouter model.
    assert not model.startswith("fireworks:"), model
    assert text.startswith("ok from"), text
    assert client.request_count == 1, client.request_count


def _check_response_cache():
    settings = Settings(api_key="x", min_request_interval=0.0, use_cache=True)
    reg = ModelRegistry(settings)
    client = FakeClient()
    reg.load(client)
    router = ModelRouter(settings, client, reg)
    msgs = [{"role": "system", "content": "integrator"},
            {"role": "user", "content": "same request"}]
    t1, m1 = router.call("general", msgs, temperature=0.1)  # cacheable
    t2, m2 = router.call("general", msgs, temperature=0.1)  # should hit cache
    assert t1 == t2, (t1, t2)
    assert client.request_count == 1, "cache did not prevent a 2nd API call"
    assert router.cache_hits == 1 and m2.startswith("cache:"), (router.cache_hits, m2)
    # high-temperature calls must NOT be cached (preserve diversity)
    router.call("general", msgs, temperature=0.9)
    router.call("general", msgs, temperature=0.9)
    assert client.request_count == 3, client.request_count


def _check_godmode_fanout():
    settings = Settings(api_key="x", min_request_interval=0.0,
                        godmode_width=3, max_concurrency=3)
    client = FakeClient()
    reg = ModelRegistry(settings)
    reg.load(client)
    router = ModelRouter(settings, client, reg)
    result = GodMode(settings, router, reg).run(
        "Compare three options.", role="general", width=3, synthesize=True)
    assert len(result.answers) == 3, result.answers
    assert len(result.successful) == 3, result.answers
    assert result.synthesis, "missing synthesis"
    assert result.judge_model, "missing synthesis model"
    report = format_report(result)
    assert "GodMode Report" in report and "Model answers" in report, report


def _check_godmode_all_models_and_auth_isolation():
    settings = Settings(api_key="x", min_request_interval=0.0,
                        godmode_width=3, max_concurrency=3)
    all_client = _GodModeAllClient()
    reg = ModelRegistry(settings)
    reg.load(all_client)
    router = ModelRouter(settings, all_client, reg)
    result = GodMode(settings, router, reg).run(
        "ask all", role="all", width=3, synthesize=False)
    assert len(result.answers) == 3, [a.model_id for a in result.answers]
    assert len(result.successful) == 3, result.answers

    auth_settings = Settings(api_key="x", min_request_interval=0.0,
                             godmode_width=3, max_concurrency=1)
    auth_client = _AuthFailThenOkClient()
    reg = ModelRegistry(auth_settings)
    reg.load(auth_client)
    router = ModelRouter(auth_settings, auth_client, reg)
    result = GodMode(auth_settings, router, reg).run(
        "keep going", role="all", width=3, synthesize=False)
    assert len(result.answers) == 3, result.answers
    assert len(result.successful) == 1, result.answers
    assert any("auth failed" in a.error for a in result.answers if not a.ok), result.answers
    assert any("skipped" in a.error for a in result.answers if not a.ok), result.answers

    text, model = router.call("general", [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
    assert text.startswith("ok from"), (text, model)
    assert not model.startswith("huggingface:"), model


def _check_undo():
    root = tempfile.mkdtemp(prefix="ofo_undo_")
    try:
        tb = ToolBox(Settings(api_key="x"), _SilentUI(), root=root,
                     auto_approve=True, allow_bash=False)
        tb.run("write_file", {"path": "f.txt", "content": "v1"})
        tb.run("write_file", {"path": "f.txt", "content": "v2"})
        assert open(os.path.join(root, "f.txt")).read() == "v2"
        assert tb.undo().ok                       # back to v1
        assert open(os.path.join(root, "f.txt")).read() == "v1"
        assert tb.undo().ok                       # undo the create -> removed
        assert not os.path.exists(os.path.join(root, "f.txt"))
        assert not tb.undo().ok                   # nothing left
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _check_anti_stall():
    """A model that keeps trying to read the same file must NOT loop forever."""
    root = tempfile.mkdtemp(prefix="ofo_stall_")
    try:
        with open(os.path.join(root, "a.txt"), "w") as fh:
            fh.write("hello")
        read = json.dumps({"thought": "inspect", "tool": "read_file",
                           "args": {"path": "a.txt"}})
        settings = Settings(api_key="x", min_request_interval=0.0,
                            verify_finish=False, max_steps=12)
        # Plenty of repeats so the loop GUARD (not a queue running dry) is what
        # stops the run — even after the one advisor rescue on the first stall.
        client = _ScriptedClient([read] * 40)
        reg = ModelRegistry(settings)
        reg.load(client)
        router = ModelRouter(settings, client, reg)
        tb = ToolBox(settings, _SilentUI(), root=root,
                     auto_approve=True, allow_bash=False)
        agent = Agent(settings, router, _SilentUI(), tb, root=root)
        result = agent.handle("inspect a.txt")
        assert "Stopped" in result, result
        assert client.request_count < settings.max_steps, client.request_count
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _check_leaderboard():
    root = tempfile.mkdtemp(prefix="ofo_lb_")
    try:
        path = os.path.join(root, "lb.json")
        lb = Leaderboard(path)
        for _ in range(5):
            lb.record("good/model:free", ok=True, latency=2.0)
        for _ in range(5):
            lb.record("bad/model:free", ok=False)
        assert lb.bias("good/model:free") > lb.bias("bad/model:free")
        lb.save()
        reloaded = Leaderboard(path)          # persistence round-trip
        assert reloaded.top(1)[0][0] == "good/model:free", reloaded.top(2)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def _check_model_alias_recognition():
    """2026 open-frontier model ids are scored/tagged offline (no network)."""
    from .registry import (_base_score, _tags_for, DEFAULT_SCORE,
                           ROLE_CODER, ROLE_GENERAL, ROLE_REASONING)
    # Specific aliases beat the generic family score, in both the dot and the
    # Fireworks "p" spellings.
    expect = {
        "zai-org/GLM-5.2": 92,
        "accounts/fireworks/models/glm-5p2": 92,
        "z-ai/glm-4.5-air:free": 85,
        "qwen/qwen-coder-plus:free": 89,
        "qwen/qwen3-coder:free": 91,
        "moonshotai/kimi-k2.6:free": 90,
        "moonshotai/kimi-k2.7-code:free": 91,
        "moonshotai/Kimi-K2.7-Code": 91,
        "kimi-k2.7-preview": 91,
        "MiniMaxAI/MiniMax-M3": 90,
        "Qwen/Qwen3.7-Plus": 92,
        "accounts/fireworks/models/qwen3p7-plus": 92,
        "google/gemini-2.5-flash": 88,
        "google/gemini-2.5-flash-lite": 87,
        "google/gemini-3.0-flash-preview": 82,
    }
    for mid, score in expect.items():
        got = _base_score(mid)
        assert got == score, "%s -> %d != %d" % (mid, got, score)
        tags = _tags_for(mid)
        assert ROLE_REASONING in tags, (mid, sorted(tags))
        if mid != "google/gemini-3.0-flash-preview":
            assert ROLE_CODER in tags, (mid, sorted(tags))
    # Generic family is still recognised, and ranks below the specialised alias.
    assert _base_score("glm-5-air") == 88 < _base_score("glm-5.2")
    assert _base_score("kimi-k2-0905-preview") == 89 < _base_score("kimi-k2.7")
    # Unknown ids never hard-fail: still a usable score + a general tag.
    unknown = "some-brand-new-llm-2027"
    assert _base_score(unknown) == DEFAULT_SCORE
    assert ROLE_GENERAL in _tags_for(unknown)


def _check_call_telemetry():
    """Router accrues tokens + estimated frontier savings; tok/s throughput math."""
    import os
    import tempfile
    from .router import ModelRouter, _savings_usd, _estimate_tokens
    from .stats import Leaderboard

    # Throughput EMA: 100 output tokens in 2.0s == 50 tok/s.
    lb = Leaderboard(os.path.join(tempfile.mkdtemp(), "lb.json"))
    lb.record("m1", ok=True, latency=2.0, tokens=100)
    assert abs(lb.throughput("m1") - 50.0) < 0.05, lb.throughput("m1")

    # Router accounting for a free provider that reports usage.
    reg = ModelRegistry(Settings(api_key="x"))
    reg.load(FakeClient())
    router = ModelRouter(Settings(api_key="x"), FakeClient(), reg)
    router.call("general", [{"role": "system", "content": "x"},
                            {"role": "user", "content": "hello"}])
    tel = router.telemetry()
    assert tel["calls"] == 1 and tel["tokens_out"] == 40, tel
    assert tel["free_calls"] == 1 and tel["paid_calls"] == 0, tel
    assert abs(tel["saved_usd"] - _savings_usd(20, 40)) < 1e-9, tel

    # chars/4 estimation fallback when a provider omits usage.
    p_est, c_est = _estimate_tokens([{"role": "user", "content": "abcd" * 10}], "x" * 40)
    assert p_est == 10 and c_est == 10, (p_est, c_est)


def _check_advisor_policy():
    """Advisor escalation is free by default and NEVER silently uses a paid model."""
    from .router import ModelRouter
    from .registry import _is_paid_route

    class _AdvClient(FakeClient):
        def list_models(self):
            return [
                {"id": "openrouter/free-reasoner:free", "provider": "openrouter",
                 "upstream_id": "openrouter/free-reasoner:free", "name": "Free R1",
                 "context_length": 64000, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": canonical_model_id("openai", "gpt-5.5"), "provider": "openai",
                 "upstream_id": "gpt-5.5", "name": "GPT-5.5", "context_length": 400000,
                 "free_tier": True, "free_kind": "credits"},
            ]

    reg = ModelRegistry(Settings(api_key="x"))
    reg.load(_AdvClient())
    # default-free / free-only: advisor MUST be the free model even though the
    # paid GPT-5.5 scores higher.
    adv = reg.select_advisor(allow_paid=False)
    assert adv is not None and not _is_paid_route(adv), adv and adv.id
    # opt-in-frontier: the strongest (paid) model becomes eligible.
    adv2 = reg.select_advisor(allow_paid=True)
    assert adv2 is not None and _is_paid_route(adv2), adv2 and adv2.id

    # router.advise honours advisor_mode: default-free never calls the paid model.
    r1 = ModelRouter(Settings(api_key="x", advisor_mode="default-free"), _AdvClient(), reg)
    t1, m1 = r1.advise([{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}])
    assert t1 and not m1.startswith("openai:"), m1
    assert r1.advisor_consults == 1

    # free_only overrides opt-in-frontier: still no paid advisor (never silent).
    r2 = ModelRouter(Settings(api_key="x", advisor_mode="opt-in-frontier", free_only=True),
                     _AdvClient(), reg)
    t2, m2 = r2.advise([{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}])
    assert t2 and not m2.startswith("openai:"), m2

    # opt-in-frontier (no free_only): the paid advisor is allowed *explicitly*.
    r3 = ModelRouter(Settings(api_key="x", advisor_mode="opt-in-frontier"), _AdvClient(), reg)
    t3, m3 = r3.advise([{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}])
    assert t3 and m3.startswith("openai:"), m3

    # If ONLY paid models exist and paid isn't allowed, escalation is skipped
    # (None) instead of silently using a paid model.
    class _PaidOnly(FakeClient):
        def list_models(self):
            return [{"id": canonical_model_id("anthropic", "claude-opus-4-8"),
                     "provider": "anthropic", "upstream_id": "claude-opus-4-8",
                     "name": "Opus", "context_length": 200000,
                     "free_tier": True, "free_kind": "credits"}]

    regp = ModelRegistry(Settings(api_key="x"))
    regp.load(_PaidOnly())
    assert regp.select_advisor(allow_paid=False) is None


def _check_evals_and_batch():
    """Eval harness scores deterministically; batch runner is resumable — all offline."""
    import os
    import tempfile
    from .evals import EvalHarness, format_report, score_output
    from .batch import BatchRunner

    # (1) deterministic scoring primitives
    assert score_output({"type": "contains", "value": "4"}, "answer is 4")[0] is True
    assert score_output({"type": "regex", "value": r"\bREADY\b"}, "status: READY now")[0] is True
    assert score_output({"type": "regex", "value": r"\bREADY\b"}, "the system is offline")[0] is False
    assert score_output({"type": "json", "keys": ["a"]}, '{"a": 1}')[0] is True
    assert score_output({"type": "equals", "value": "hi"}, "  hi ")[0] is True

    # (2) eval harness over a fake client (no network); pass-rate + report render
    reg = ModelRegistry(Settings(api_key="x"))
    reg.load(FakeClient())
    harness = EvalHarness(Settings(api_key="x"), FakeClient(), reg, _SilentUI())
    tasks = [{"id": "t", "prompt": "say hi",
              "check": {"type": "contains", "value": "Worker output"}}]
    rep = harness.run(tasks, samples=2)
    assert rep["rows"] and rep["rows"][0]["pass_rate"] == 100.0, rep["rows"]
    assert rep["rows"][0]["samples"] == 2, rep["rows"]
    assert "Eval report" in format_report(rep)

    # (3) batch runner writes a report and RESUMES (skips finished ids)
    work = tempfile.mkdtemp(prefix="ofo_batch_")
    try:
        out = os.path.join(work, "report.json")
        fast = Settings(api_key="x", max_task_attempts=1, enable_ensemble=False,
                        refine_passes=0, verify_finish=False, advisor_escalation=False)
        runner = BatchRunner(fast, FakeClient(), reg, _SilentUI())
        jobs = [{"id": "j1", "goal": "do a thing"}, {"id": "j2", "goal": "do another"}]
        summ = runner.run(jobs, out, concurrency=1)
        assert summ["completed"] == 2, summ
        with open(out, encoding="utf-8") as fh:
            saved = json.load(fh)
        assert len(saved["results"]) == 2, saved
        # a second run with one new job resumes: j1/j2 preserved, only j3 runs
        summ2 = runner.run(jobs + [{"id": "j3", "goal": "third"}], out, concurrency=1)
        assert summ2["completed"] == 3, summ2
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _check_latency_aware_selection():
    """Measured-slow free models are demoted from PRIMARY worker roles when a
    faster suitable alternative exists, yet stay usable (and marked) for
    fallback/advisor; unmeasured latency never beats measured-healthy."""
    import os
    import tempfile
    from .stats import Leaderboard
    from .team import _role_score, _slow_status, _SLOW_TOLERANT_LABELS, build_team

    class _LatClient(FakeClient):
        def list_models(self):
            rows = [
                {"id": "va/coder:free", "provider": "openrouter", "upstream_id": "va/coder:free",
                 "name": "Fast Coder", "context_length": 64000,
                 "pricing": {"prompt": "0", "completion": "0"}, "free_tier": True, "free_kind": "zero"},
                {"id": "vb/coder:free", "provider": "openrouter", "upstream_id": "vb/coder:free",
                 "name": "Slow Coder", "context_length": 64000,
                 "pricing": {"prompt": "0", "completion": "0"}, "free_tier": True, "free_kind": "zero"},
            ]
            for tag in ("vc", "vd", "ve", "vf"):  # extra fast coders/generals to fill primary slots
                rows.append({"id": "%s/coder:free" % tag, "provider": "openrouter",
                             "upstream_id": "%s/coder:free" % tag, "name": tag,
                             "context_length": 32000, "pricing": {"prompt": "0", "completion": "0"},
                             "free_tier": True, "free_kind": "zero"})
            for tag in ("vg", "vh", "vi"):
                rows.append({"id": "%s/general-chat:free" % tag, "provider": "openrouter",
                             "upstream_id": "%s/general-chat:free" % tag, "name": tag,
                             "context_length": 32000, "pricing": {"prompt": "0", "completion": "0"},
                             "free_tier": True, "free_kind": "zero"})
            return rows

    settings = Settings(api_key="x", min_request_interval=0.0, max_primary_latency=30.0)
    reg = ModelRegistry(settings)
    reg.load(_LatClient())
    lb = Leaderboard(os.path.join(tempfile.mkdtemp(prefix="ofo_lat_"), "lb.json"))
    for _ in range(3):  # both reliable; only the latency differs (4s vs 120s)
        lb.record("va/coder:free", ok=True, latency=4.0, tokens=200)
        lb.record("vb/coder:free", ok=True, latency=120.0, tokens=200)
    reg.leaderboard = lb
    fast = next(m for m in reg.models if m.id == "va/coder:free")
    slow = next(m for m in reg.models if m.id == "vb/coder:free")

    # (a) primary coder scoring + selection demotes the measured-slow model.
    assert reg.score_primary(fast, "coder") > reg.score_primary(slow, "coder")
    assert reg.select("coder", n=1)[0].id == "va/coder:free", reg.select("coder", n=1)[0].id
    assert _slow_status(reg, slow)[0] and not _slow_status(reg, fast)[0]
    assert _role_score(reg, fast, "coder", "Code Worker") > \
        _role_score(reg, slow, "coder", "Code Worker")
    # unmeasured must NOT beat a measured-fast model (delta 0 vs +2).
    unmeasured = next(m for m in reg.models if m.id == "vc/coder:free")
    assert reg.score_primary(fast, "coder") > reg.score_primary(unmeasured, "coder")

    # (c) the latency penalty is role-scoped: a slow-tolerant slot (Fallback/Advisor)
    # scores the SAME slow model higher than a primary role does.
    assert _role_score(reg, slow, "general", "Fallback Worker") > \
        _role_score(reg, slow, "general", "Docs/README Worker")
    assert reg.score(slow, "general") > reg.score_primary(slow, "general")

    team = build_team(reg, settings, size=10)
    code_worker = [m for m in team.members if m.role == "Code Worker"]
    assert code_worker and code_worker[0].model != "vb/coder:free", team.payload()
    for member in team.members:  # wherever the slow model lands, it is clearly marked
        if member.model == "vb/coder:free":
            low = member.warning.lower()
            assert "slow" in low or "latency" in low, (member.role, member.warning)
            if member.role not in _SLOW_TOLERANT_LABELS:
                assert "role suitability" in low, member.warning


def _check_moonshot_kimi_diagnostics():
    """The Moonshot/Kimi absence note appears only when no free route exists;
    an OpenRouter moonshotai/*:free route counts, first-party paid Kimi never does."""
    from .registry import MOONSHOT_KIMI_ABSENT_NOTE, moonshot_kimi_free_ids
    from .team import format_free_candidates

    class _NoKimi(FakeClient):
        def list_models(self):
            return [{"id": "plain/general-chat:free", "provider": "openrouter",
                     "upstream_id": "plain/general-chat:free", "name": "G",
                     "context_length": 8000, "pricing": {"prompt": "0", "completion": "0"},
                     "free_tier": True, "free_kind": "zero"}]

    reg0 = ModelRegistry(Settings(api_key="x"))
    reg0.load(_NoKimi())
    assert moonshot_kimi_free_ids(reg0.models) == []
    assert MOONSHOT_KIMI_ABSENT_NOTE in format_free_candidates(reg0, Settings(api_key="x"))

    class _WithKimi(FakeClient):
        def list_models(self):
            return [
                {"id": "plain/general-chat:free", "provider": "openrouter",
                 "upstream_id": "plain/general-chat:free", "name": "G", "context_length": 8000,
                 "pricing": {"prompt": "0", "completion": "0"}, "free_tier": True, "free_kind": "zero"},
                {"id": "moonshotai/kimi-k2.7-code:free", "provider": "openrouter",
                 "upstream_id": "moonshotai/kimi-k2.7-code:free", "name": "Kimi K2.7 Code",
                 "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"},
                 "free_tier": True, "free_kind": "zero"},
                {"id": canonical_model_id("moonshot", "kimi-k2.7-code"), "provider": "moonshot",
                 "upstream_id": "kimi-k2.7-code", "name": "Kimi paid", "context_length": 128000,
                 "free_tier": True, "free_kind": "credits"},
            ]

    reg1 = ModelRegistry(Settings(api_key="x"))
    reg1.load(_WithKimi())
    ids = moonshot_kimi_free_ids(reg1.models)
    assert "moonshotai/kimi-k2.7-code:free" in ids, ids                     # (e) allowed
    assert canonical_model_id("moonshot", "kimi-k2.7-code") not in ids      # paid never counts
    assert MOONSHOT_KIMI_ABSENT_NOTE not in format_free_candidates(reg1, Settings(api_key="x"))


def _check_approval_policy():
    """Risk-based approval: writes/exec gated by class; legacy {on} == all-or-nothing."""
    import tempfile
    from .tools import ToolBox

    confirmed = []

    class _UI:
        def confirm(self, summary, assume_yes=False):
            confirmed.append(summary)
            return False              # deny anything that actually reaches a prompt

        def __getattr__(self, _name):
            def _noop(*_a, **_k):
                return None
            return _noop

    root = tempfile.mkdtemp(prefix="ofo_policy_")
    try:
        tb = ToolBox(Settings(api_key="x"), _UI(), root=root, allow_bash=True)
        # default = ask for every side effect; legacy auto_approve reads False
        assert tb.policy() == {"reads": False, "writes": False, "exec": False}
        assert tb.auto_approve is False
        assert tb._approve("w", risk="writes") is False
        assert tb._approve("e", risk="exec") is False

        # granular: auto-approve reads + writes, still gate exec
        tb.set_policy({"reads": True, "writes": True, "exec": False})
        assert tb._approve("w", risk="writes") is True
        assert tb._approve("e", risk="exec") is False
        assert tb.auto_approve is False   # not ALL classes -> legacy flag stays False

        # a real write is auto-approved under the writes class (no prompt)
        before = len(confirmed)
        res = tb.run("write_file", {"path": "a.txt", "content": "hi"})
        assert res.ok and len(confirmed) == before, (res.output, confirmed)
        # run_bash is exec -> gated -> confirm() is consulted and denies
        res2 = tb.run("run_bash", {"command": "echo hi"})
        assert (not res2.ok) and len(confirmed) > before, res2.output

        # legacy {on}: auto_approve=True flips every class on
        tb.auto_approve = True
        assert tb.policy() == {"reads": True, "writes": True, "exec": True}
        assert tb.auto_approve is True and tb._approve("e", risk="exec") is True
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_self_tests(ui) -> int:
    checks = [
        ("json extraction", _check_json_extraction),
        ("plan parsing", _check_plan_parsing),
        ("verdict parsing", _check_verdict_parsing),
        ("registry filter/select", _check_registry),
        ("model alias recognition (2026 open models)", _check_model_alias_recognition),
        ("multi-provider registry", _check_multi_provider_registry),
        ("openrouter zero-price filter", _check_openrouter_catalogue_filter),
        ("godmode api provider adapters", _check_godmode_api_provider_adapters),
        ("godmode provider catalog", _check_godmode_provider_catalog),
        ("model rotation on 429", _check_model_rotation),
        ("provider failover (404 -> working)", _check_provider_failover),
        ("kimi/moonshot provider wired", _check_moonshot_provider),
        ("login key store (add/replace/remove)", _check_login_env_update),
        ("non-chat model filter", _check_non_chat_filter),
        ("temperature/param negotiation", _check_temperature_adaptation),
        ("--free-only excludes paid models", _check_free_only),
        ("free candidate discovery/reporting", _check_free_candidate_discovery),
        ("Chinese/open frontier preference layer", _check_chinese_frontier_preference_layer),
        ("maximum zero-cost performance layer", _check_max_zero_cost_performance_layer),
        ("gemini 2.5 pro probe activates pro brain", _check_gemini_pro_probe_activation),
        ("gemini pro brain team role policy", _check_gemini_pro_brain_team_roles),
        ("chinese/open frontier minimum presence", _check_chinese_frontier_min_presence),
        ("compact model report (top-8 exclusion preview)", _check_compact_model_report),
        ("team diversity respects role score margin", _check_team_diversity_score_margin),
        ("latency-aware primary team selection", _check_latency_aware_selection),
        ("moonshot/kimi discovery diagnostics", _check_moonshot_kimi_diagnostics),
        ("free candidate CLI flags", _check_cli_candidate_flags),
        ("lenient json (multiline content)", _check_lenient_json),
        ("action normalization", _check_normalize_action),
        ("response cache", _check_response_cache),
        ("godmode fanout", _check_godmode_fanout),
        ("godmode all models/auth isolation", _check_godmode_all_models_and_auth_isolation),
        ("tools (sandbox/read/write/edit)", _check_tools),
        ("risk-based approval policy", _check_approval_policy),
        ("browser web tools", _check_browser_web_tools),
        ("browser host-access block stops agent", _check_browser_access_blocked_stops),
        ("model consultation tool", _check_consult_models_tool),
        ("godmode panel diversity", _check_godmode_diversity),
        ("consult_models default cap", _check_consult_default_cap),
        ("web ui events + approval", _check_web_events),
        ("web server (http/sse/api)", _check_web_server),
        ("autonomous free model team", _check_model_team),
        ("pro supporter licenses", _check_pro_licenses),
        ("audio mastering tool", _check_audio_mastering_tool),
        ("file undo", _check_undo),
        ("anti-stall loop guard", _check_anti_stall),
        ("model leaderboard persistence", _check_leaderboard),
        ("call telemetry (tokens/tok-s/savings)", _check_call_telemetry),
        ("advisor policy (free-first, no silent paid)", _check_advisor_policy),
        ("evals + batch runner (offline)", _check_evals_and_batch),
        ("agent loop (fake client)", _check_agent_loop),
        ("full pipeline (fake client)", _check_full_pipeline),
    ]
    failures = 0
    ui.rule("Self-tests (offline)")
    for name, fn in checks:
        try:
            fn()
            ui.note("PASS  " + name)
        except AssertionError as exc:
            failures += 1
            ui.error("FAIL  %s: %s" % (name, exc))
        except (OpenRouterError, Exception) as exc:  # noqa: BLE001
            failures += 1
            ui.error("ERROR %s: %s" % (name, exc))
    if failures:
        ui.error("%d/%d self-tests failed." % (failures, len(checks)))
        return 1
    ui.note("All %d self-tests passed." % len(checks))
    return 0
