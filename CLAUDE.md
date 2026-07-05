# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An autonomous, tool-using terminal agent ("ofo") powered by free/free-tier AI providers. One model router feeds three engines: the interactive ReAct **Agent** (default), the batch content **Orchestrator** pipeline (`--pipeline`), and **GodMode** parallel fanout (`--godmode`). A zero-dependency web UI (`--web`) streams agent activity over SSE, and a Firefox extension docks onto that local backend.

## Hard constraints

- **Standard library only.** The core must run with zero third-party dependencies (`pyproject.toml` declares none). `rich` is optional, only for nicer terminal output (`ui.py` has a plain fallback). Do not add dependencies.
- **Python 3.8+ compatibility.** Use `typing.List/Optional/...` (not `list[str]`), no `match` statements.
- **Free-first safety invariant.** Paid / credit-backed / unknown-cost model routes must never be selected silently. Workers and the Top-10 team use only verified free routes (`registry._is_paid_route`, `_is_free`); paid/frontier advisor use requires explicit `--advisor-mode opt-in-frontier`. Preserve this in any registry/team/router change.

## Commands

```bash
./run.sh "some goal"                 # = python3 -m orchestrator ... (ofo when installed)
python3 -m orchestrator --self-test  # run the offline test suite (no network, no API key)
python3 -m orchestrator --web        # web UI on http://127.0.0.1:8765
python3 -m orchestrator --list-models
python3 -m orchestrator --show-model-team
scripts/package_release.sh           # build dist tarball (excludes .env, .git, caches)
```

Run a single test (tests are plain functions, no pytest):

```bash
python3 -c "from orchestrator.selftest import _check_tools; _check_tools()"
```

Firefox extension development (only dev tool used is Mozilla's `web-ext`, no bundler):

```bash
web-ext run --source-dir firefox-extension    # dev Firefox with auto-reload
web-ext lint --source-dir firefox-extension
```

There is no linter or formatter configured for the Python code.

## Testing

- All tests live in `orchestrator/selftest.py` as `_check_*` functions raising `AssertionError`, registered in the `checks` list inside `run_self_tests()`. **A new test must be added to that list or it will not run.**
- Tests must be offline and deterministic: use the existing fakes (`FakeClient`, `_FAKE_CATALOGUE`) instead of network calls. Every feature is expected to have a self-test.
- Run the suite with `--self-test`; it prints PASS/FAIL per check and exits non-zero on failure.

## Architecture

Layering (lower layers never import higher ones):

```
config.py    settings dataclass, provider base URLs/env keys, .env loading
   ↓            (key precedence: env vars › ./.env › ~/.config/ofo/.env › ~/.ofo/.env)
client.py    ProviderAdapter subclasses behind one chat/list_models interface.
             OpenAI-compatible adapters (OpenAI/OpenRouter/Fireworks/Together/HF/
             Moonshot/Perplexity) + native ones (Anthropic Messages,
             Gemini generateContent, Replicate polling). Raises typed errors
             (RateLimited, AuthError, ModelUnavailable, TransientError,
             BudgetExceeded) that drive rotation decisions upstream.
   ↓
registry.py  model discovery/scoring/health. Provider catalogues are the source
             of truth for availability; QUALITY_TABLE is only a quality *prior*;
             the learned leaderboard (stats.py → ~/.ofo/leaderboard.json) biases
             selection across sessions. Free/paid classification lives here.
   ↓
router.py    per-role selection + rotation on failure (shared by all engines),
             deterministic response cache for low-temperature calls, latency &
             telemetry tracking (tok/s, estimated savings vs. frontier baseline).
   ↓
engines      agent.py (ReAct loop) · orchestrator.py (plan → ensemble → critic →
             integrate → verify) · godmode.py (parallel fanout + synthesis) ·
             team.py (dynamic Top-10 free team; roles in ROLE_SLOTS; flags
             `degraded` when fewer than N healthy free models exist)
   ↓
interfaces   cli.py (argparse + main dispatch) · repl.py (slash-commands) ·
             web.py · batch.py / evals.py (JSONL runners)
```

Key design points:

- **Model IDs are canonical `provider/upstream-id` strings** — always go through `canonical_model_id()` / `split_model_id()` in client.py.
- **JSON-action protocol, not native function calling** (agent.py): free models often lack tool-calling, so each turn the model emits one `{"thought", "tool", "args"}` object. Parsing is deliberately lenient (literal newlines in file content, alternate key names, OpenAI-style tool calls) — this leniency is load-bearing; weak models depend on it. The loop has anti-stall guards (no re-reading unchanged files, repeat detection) and a cross-model verification step before `finish` is accepted.
- **Tool safety lives in tools.py**: file access sandboxed to the working directory (path traversal blocked), writes/edits/shell need approval, the `_DANGEROUS` regex list always prompts even with `--auto`, all observations are size-capped, writes are backed up in-session for `/undo`.
- **web.py is fully self-contained**: stdlib `http.server` + Server-Sent Events on `127.0.0.1` only; the entire frontend (HTML/CSS/JS) is inline strings in that file. `EventBus` fans out agent events to SSE subscribers; approvals round-trip through `/api/approve`. CORS allows only the local UI and `moz-extension://` origins.
- **firefox-extension/ is a companion, not standalone** — it talks to the `--web` backend at `127.0.0.1:8765`; API keys never reach the browser. UI strings are bilingual EN/DE via `_locales/` and `lib/i18n.js`.
- **agents.py** holds the prompts and robust JSON/verdict parsers for the pipeline roles (planner/critic/judge/verifier); **pro.py** is the optional honour-system supporter-license code (see PRO.md).

## Releasing

The version lives in two places that must match: `orchestrator/__init__.py` (`__version__`, read by `package_release.sh`) and `pyproject.toml`.
