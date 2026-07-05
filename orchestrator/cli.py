"""Command-line interface.

Default mode is an interactive, tool-using agent (a Claude-Code-style REPL).
Pass a goal as an argument to run the agent once and exit. Use --pipeline for
the batch plan/ensemble/verify engine instead.

    ofo                          # interactive agent shell
    ofo "add a /health route"    # run the agent once on this goal
    ofo --pipeline "write a spec" # batch multi-model pipeline
    ofo --list-models            # show discovered free/free-tier models
    ofo --self-test              # offline tests, no key needed
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .agent import Agent
from .client import AuthError, BudgetExceeded, OpenRouterClient, OpenRouterError
from .config import (API_KEY_ENV, KEYLESS_PROVIDERS, PROVIDER_ENV,
                     PROVIDER_KEY_ENVS, Settings, load_dotenv)
from .godmode_catalog import format_godmode_catalog
from .godmode import GodMode, format_report
from .orchestrator import Orchestrator
from .registry import (MOONSHOT_KIMI_ABSENT_NOTE, ROLE_CODER, ROLE_GENERAL,
                       ROLE_REASONING, ModelRegistry, _is_paid_route,
                       moonshot_kimi_free_ids)
from .repl import run_repl
from .router import ModelRouter
from .tools import ToolBox
from .ui import UI


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ofo",
        description="Autonomous, tool-using agent powered by free/free-tier AI models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Set one or more provider keys in your environment or a .env file "
               "(OPENROUTER_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, "
               "PERPLEXITY_API_KEY, GEMINI_API_KEY, HUGGINGFACE_API_KEY, "
               "TOGETHER_API_KEY, FIREWORKS_API_KEY, REPLICATE_API_TOKEN).",
    )
    p.add_argument("goal", nargs="*", help="Goal to run once; omit for an interactive shell.")
    p.add_argument("--version", action="version", version="ofo " + __version__)
    p.add_argument("--web", action="store_true",
                   help="Launch the graphical web UI in your browser.")
    p.add_argument("--web-port", type=int, default=None,
                   help="Port for the web UI (default 8765).")
    p.add_argument("--donate", action="store_true",
                   help="Show the pay-what-you-want donation link.")
    p.add_argument("--pro", action="store_true",
                   help="Show PRO supporter status / how to support.")
    p.add_argument("--activate", default=None, metavar="KEY",
                   help="Activate a PRO supporter license key (from your donation email).")
    p.add_argument("--login", nargs="?", const="core", default=None, metavar="PROVIDERS",
                   help="Set up provider API keys interactively (default: openai, claude, "
                        "gemini, kimi + openrouter; also --login all or --login openai,gemini).")
    p.add_argument("--logout", default=None, metavar="PROVIDERS",
                   help="Remove stored API keys for the given provider(s).")
    p.add_argument("--list-models", action="store_true",
                   help="List discovered free/free-tier models and exit.")
    p.add_argument("--stats", action="store_true",
                   help="Show the learned model leaderboard and exit.")
    p.add_argument("--self-test", action="store_true",
                   help="Run offline self-tests (no key/network) and exit.")
    p.add_argument("--godmode-providers", action="store_true",
                   help="Show how smol-ai/GodMode providers map to CLI access.")

    a = p.add_argument_group("agent mode (default)")
    a.add_argument("--root", default=None,
                   help="Working directory the agent operates in (default: cwd).")
    a.add_argument("--auto", action="store_true",
                   help="Auto-approve file writes & shell commands (still blocks "
                        "obviously destructive commands).")
    a.add_argument("--no-bash", action="store_true",
                   help="Disable the run_bash tool entirely.")
    a.add_argument("--allow-outside", action="store_true",
                   help="Allow file access outside the working directory.")
    a.add_argument("--max-steps", type=int, default=None,
                   help="Max tool-actions per goal (default 200).")
    a.add_argument("--no-verify", action="store_true",
                   help="Don't run the cross-model check before finishing.")
    a.add_argument("--role", choices=[ROLE_REASONING, ROLE_CODER, ROLE_GENERAL],
                   default=None, help="Driver role for the agent (default reasoning).")
    a.add_argument("--advisor-mode",
                   choices=["default-free", "free-only", "opt-in-frontier"], default=None,
                   help="Where the escalation advisor may come from: default-free "
                        "(strongest FREE model, the default), free-only (strictly free), or "
                        "opt-in-frontier (a paid frontier model ONLY with a key and without "
                        "--free-only; never silent).")
    a.add_argument("--advisor-model", default=None, metavar="ID",
                   help="Prefer this model id (substring) as the advisor when available.")
    a.add_argument("--no-advisor", action="store_true",
                   help="Disable worker->advisor escalation entirely.")

    g = p.add_argument_group("godmode mode")
    g.add_argument("--godmode", action="store_true",
                   help="Ask several diverse models in parallel, show all answers, "
                        "and synthesize them.")
    g.add_argument("--godmode-width", type=int, default=None,
                   help="GodMode: number of diverse models to ask (default 4).")
    g.add_argument("--godmode-no-synthesis", action="store_true",
                   help="GodMode: show the parallel answers without merging them.")
    g.add_argument("--consult-cap", type=int, default=None,
                   help="Default panel size for the agent's consult_models tool "
                        "(default 8). The agent can still pass max_models to widen.")

    b = p.add_argument_group("pipeline mode (--pipeline)")
    b.add_argument("--pipeline", action="store_true",
                   help="Use the batch plan/ensemble/verify engine instead of the agent.")
    b.add_argument("--dry-run", action="store_true",
                   help="Pipeline: print the plan only, do not execute.")
    b.add_argument("--max-attempts", type=int, default=None,
                   help="Pipeline: critic retries per subtask (default 3).")
    b.add_argument("--threshold", type=int, default=None,
                   help="Acceptance score 0-100 (default 80).")
    b.add_argument("--ensemble", type=int, default=None,
                   help="Pipeline: models racing on hard subtasks (default 3).")
    b.add_argument("--no-ensemble", action="store_true", help="Disable ensembling.")
    b.add_argument("--refine", type=int, default=None,
                   help="Pipeline: deliverable refinement passes (default 1).")

    s = p.add_argument_group("safety / budgets")
    s.add_argument("--max-requests", type=int, default=None,
                   help="Hard cap on total API requests (default 200).")
    s.add_argument("--concurrency", type=int, default=None,
                   help="Max simultaneous requests (default 3).")
    s.add_argument("--timeout", type=float, default=None,
                   help="Per-request timeout in seconds (default 120).")
    s.add_argument("--no-cache", action="store_true",
                   help="Disable the deterministic response cache.")
    s.add_argument("--no-stats", action="store_true",
                   help="Don't read/write the cross-session model leaderboard.")
    s.add_argument("--providers", default=None,
                   help="Comma-separated provider allow-list (default: all keyed providers).")
    s.add_argument("--free-only", action="store_true",
                   help="Use ONLY zero-price / free-API-tier models — never spend paid credits.")
    s.add_argument("--max-zero-cost-performance", action="store_true",
                   help="Audit and prefer legitimate zero-cost sources: provider free tiers, "
                        "OpenRouter :free routes, and capped promo credits.")
    s.add_argument("--show-zero-cost-sources", action="store_true",
                   help="Show confirmed free-tier, OpenRouter :free, promo-credit, "
                        "and excluded paid desired routes, then exit.")
    s.add_argument("--probe-gemini-free-tier", action="store_true",
                   help="Inspect Gemini catalogue free-tier metadata and send one tiny "
                        "generateContent probe to stable Gemini 2.5 Pro; HTTP 200 "
                        "activates it as the quota-limited free-tier Pro brain.")
    s.add_argument("--show-gemini-free-tier", action="store_true",
                   help="Show Gemini free-tier and excluded Pro status, then exit.")
    s.add_argument("--probe-provider-credits", action="store_true",
                   help="Check configured promo-credit policy metadata without enabling spend.")
    s.add_argument("--probe-openrouter-free-families", action="store_true",
                   help="Target-probe desired OpenRouter :free families in addition to /models.")
    s.add_argument("--allow-promo-credits", action="store_true",
                   help="Allow explicitly capped promotional/trial credit routes. Requires "
                        "positive --promo-credit-* caps and provider allow-list.")
    s.add_argument("--promo-credit-budget-usd", type=float, default=None,
                   help="Hard promotional-credit budget cap in USD metadata (must be >0 to enable).")
    s.add_argument("--promo-credit-max-calls", type=int, default=None,
                   help="Hard maximum calls for promotional-credit providers (must be >0 to enable).")
    s.add_argument("--promo-credit-max-tokens", type=int, default=None,
                   help="Hard maximum reserved tokens for promotional-credit providers (must be >0).")
    s.add_argument("--promo-credit-provider", default=None,
                   help="Comma-separated promotional-credit provider allow-list: "
                        "openai,anthropic,deepseek,kimi.")
    s.add_argument("--pro-quota-strategy",
                   choices=["conserve", "balanced", "aggressive"], default=None,
                   help="How sparingly to use scarce Pro/free-tier brain models "
                        "(default conserve).")
    s.add_argument("--auto-free-team", action="store_true",
                   help="Build the dynamic Top-N free/free-tier collaboration team "
                        "(default behaviour; use with --show-model-team to inspect it).")
    s.add_argument("--team-size", type=int, default=None,
                   help="Free-model collaboration team size (default 10, max role slots 10).")
    s.add_argument("--refresh-model-team", action="store_true",
                   help="Run lightweight capability probes before ranking the free model team.")
    s.add_argument("--show-model-team", action="store_true",
                   help="Show the active dynamic free-model team and exit.")
    s.add_argument("--show-free-candidates", action="store_true",
                   help="Show all discovered verified free/free-tier candidates, sorted by "
                        "selection score, and exit.")
    s.add_argument("--explain-model-selection", action="store_true",
                   help="Explain why free/free-tier candidates were selected or excluded "
                        "from the Top-N team.")
    s.add_argument("--verbose-model-report", action="store_true",
                   help="Print the full paid/desired excluded-model list in team "
                        "reports instead of the compact top-8 preview.")
    s.add_argument("--dream-team", action="store_true",
                   help="Focus on the best GPT / Claude / Gemini / Kimi models and let them "
                        "collaborate; free routes first, paid only as fallback "
                        "(sticky default: set OFO_DREAM_TEAM=1).")

    e = p.add_argument_group("batch / eval")
    e.add_argument("--batch", default=None, metavar="FILE",
                   help="Run many goals from a JSONL file unattended (resumable, no side "
                        "effects). Writes a JSON report (report.json or --output).")
    e.add_argument("--eval", default=None, metavar="FILE",
                   help="Score models on your own JSONL task suite (multi-sample). "
                        "Writes markdown (eval-report.md or --output).")
    e.add_argument("--eval-samples", type=int, default=None,
                   help="Samples per (model, task) for --eval (default 3).")
    e.add_argument("--eval-models", type=int, default=None,
                   help="Candidate models evaluated by --eval (default 5).")
    e.add_argument("--batch-concurrency", type=int, default=None,
                   help="Parallel jobs for --batch (default 2).")

    o = p.add_argument_group("output")
    o.add_argument("-o", "--output", default=None, help="Write the final result to a file.")
    o.add_argument("-y", "--yes", action="store_true", help="Assume 'yes' for file writes.")
    o.add_argument("--no-color", action="store_true", help="Disable colour/rich output.")
    o.add_argument("--max-tokens", type=int, default=None, help="Max tokens/generation (2048).")
    o.add_argument("--temperature", type=float, default=None, help="Sampling temperature (0.4).")
    o.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p


def _settings_from_args(args) -> Settings:
    s = Settings()
    s.api_key = os.environ.get(API_KEY_ENV, "").strip()
    s.provider_api_keys = {
        provider: os.environ.get(env_name, "").strip()
        for provider, env_name in PROVIDER_KEY_ENVS.items()
        if os.environ.get(env_name, "").strip()
    }
    if s.api_key:
        s.provider_api_keys["openrouter"] = s.api_key
    if args.providers is not None:
        s.enabled_providers = args.providers
    else:
        s.enabled_providers = os.environ.get(PROVIDER_ENV, "")
    # agent
    if args.max_steps is not None:
        s.max_steps = max(1, args.max_steps)
    if args.no_verify:
        s.verify_finish = False
    if args.no_bash:
        s.allow_bash = False
    if args.allow_outside:
        s.allow_outside = True
    if args.auto:
        s.auto_approve = True
    if args.role is not None:
        s.agent_role = args.role
    if args.advisor_mode is not None:
        s.advisor_mode = args.advisor_mode
    if args.advisor_model is not None:
        s.advisor_model = args.advisor_model.strip()
    if args.no_advisor:
        s.advisor_escalation = False
    # godmode
    if args.godmode_width is not None:
        s.godmode_width = max(1, args.godmode_width)
    if args.godmode_no_synthesis:
        s.godmode_synthesize = False
    if args.consult_cap is not None:
        s.consult_default_models = max(1, args.consult_cap)
    # pipeline
    if args.max_attempts is not None:
        s.max_task_attempts = max(1, args.max_attempts)
    if args.threshold is not None:
        s.acceptance_threshold = max(0, min(100, args.threshold))
    if args.no_ensemble:
        s.enable_ensemble = False
    if args.ensemble is not None:
        s.ensemble_size = max(1, args.ensemble)
        s.enable_ensemble = args.ensemble > 1
    if args.refine is not None:
        s.refine_passes = max(0, args.refine)
    # safety / efficiency
    if args.max_requests is not None:
        s.max_total_requests = max(1, args.max_requests)
    if args.concurrency is not None:
        s.max_concurrency = max(1, args.concurrency)
    if args.timeout is not None:
        s.request_timeout = max(5.0, args.timeout)
    if args.no_cache:
        s.use_cache = False
    if args.no_stats:
        s.enable_stats = False
    if args.free_only:
        s.free_only = True
    if args.max_zero_cost_performance:
        s.max_zero_cost_performance = True
        s.probe_openrouter_free_families = True
        s.probe_gemini_free_tier = True
    if args.probe_gemini_free_tier:
        s.probe_gemini_free_tier = True
    if args.show_gemini_free_tier:
        s.show_gemini_free_tier = True
        s.probe_gemini_free_tier = True
    if args.probe_provider_credits:
        s.probe_provider_credits = True
    if args.probe_openrouter_free_families:
        s.probe_openrouter_free_families = True
    if args.allow_promo_credits or os.environ.get("OFO_ALLOW_PROMO_CREDITS", "").lower() in (
            "1", "true", "yes", "on"):
        s.allow_promo_credits = True
    budget = (args.promo_credit_budget_usd if args.promo_credit_budget_usd is not None
              else os.environ.get("OFO_PROMO_CREDIT_BUDGET_USD", "0"))
    calls = (args.promo_credit_max_calls if args.promo_credit_max_calls is not None
             else os.environ.get("OFO_PROMO_CREDIT_MAX_CALLS", "0"))
    tokens = (args.promo_credit_max_tokens if args.promo_credit_max_tokens is not None
              else os.environ.get("OFO_PROMO_CREDIT_MAX_TOKENS", "0"))
    try:
        s.promo_credit_budget_usd = max(0.0, float(budget or 0.0))
    except (TypeError, ValueError):
        s.promo_credit_budget_usd = 0.0
    try:
        s.promo_credit_max_calls = max(0, int(calls or 0))
    except (TypeError, ValueError):
        s.promo_credit_max_calls = 0
    try:
        s.promo_credit_max_tokens = max(0, int(tokens or 0))
    except (TypeError, ValueError):
        s.promo_credit_max_tokens = 0
    s.promo_credit_provider = (args.promo_credit_provider
                               if args.promo_credit_provider is not None
                               else os.environ.get("OFO_PROMO_CREDIT_PROVIDER", "")).strip()
    if args.pro_quota_strategy is not None:
        s.pro_quota_strategy = args.pro_quota_strategy
    if args.auto_free_team:
        s.auto_free_team = True
    if args.verbose_model_report:
        s.verbose_model_report = True
    if args.team_size is not None:
        s.team_size = max(1, min(10, args.team_size))
    if args.refresh_model_team:
        s.refresh_model_team = True
    if args.dream_team or os.environ.get("OFO_DREAM_TEAM", "").strip().lower() in ("1", "true", "yes", "on"):
        s.dream_team = True
    if args.eval_samples is not None:
        s.eval_samples = max(1, args.eval_samples)
    if args.eval_models is not None:
        s.eval_models = max(1, args.eval_models)
    if args.batch_concurrency is not None:
        s.batch_concurrency = max(1, args.batch_concurrency)
    # output
    if args.max_tokens is not None:
        s.max_tokens = max(256, args.max_tokens)
    if args.temperature is not None:
        s.temperature = max(0.0, min(2.0, args.temperature))
    s.output_path = args.output
    s.assume_yes = args.yes
    s.no_color = args.no_color
    s.verbose = args.verbose
    return s


def _stdin_goal() -> str:
    return "" if sys.stdin.isatty() else sys.stdin.read().strip()


def _allowed_keyless_only(providers: str) -> bool:
    raw = providers or os.environ.get(PROVIDER_ENV, "")
    selected = {p.strip().lower() for p in raw.split(",") if p.strip()}
    return bool(selected) and selected.issubset(set(KEYLESS_PROVIDERS))


def _require_key(ui: UI, providers: str = "") -> bool:
    if any(os.environ.get(env_name, "").strip()
           for env_name in PROVIDER_KEY_ENVS.values()):
        return True
    if _allowed_keyless_only(providers):
        return True
    ui.error("No API key found.")
    ui.note("Set at least one provider key in your environment or .env:")
    ui.note("  OPENROUTER_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY,")
    ui.note("  PERPLEXITY_API_KEY, GEMINI_API_KEY, HUGGINGFACE_API_KEY,")
    ui.note("  TOGETHER_API_KEY, FIREWORKS_API_KEY, REPLICATE_API_TOKEN")
    return False


def _maybe_write(ui: UI, settings: Settings, text: str) -> None:
    if not settings.output_path:
        return
    if ui.confirm("Write result to %s?" % settings.output_path, settings.assume_yes):
        try:
            with open(settings.output_path, "w", encoding="utf-8") as fh:
                fh.write((text or "").rstrip() + "\n")
            ui.note("Wrote %s" % settings.output_path)
        except OSError as exc:
            ui.error("Could not write file: %s" % exc)
    else:
        ui.note("Skipped writing file.")


def _setup_stats(settings, registry):
    """Attach the persistent leaderboard to the registry (best-effort)."""
    if not settings.enable_stats:
        return None
    try:
        from .stats import Leaderboard, default_path
        lb = Leaderboard(settings.stats_path or default_path())
        registry.leaderboard = lb
        return lb
    except Exception:
        return None


def _run_eval(args, settings, client, registry, ui) -> int:
    from .evals import EvalHarness, format_report, load_suite
    try:
        tasks = load_suite(args.eval)
    except OSError as exc:
        ui.error("Could not read eval suite: %s" % exc)
        return 2
    if not tasks:
        ui.error("No tasks found in %s (need JSONL lines with a 'prompt')." % args.eval)
        return 2
    harness = EvalHarness(settings, client, registry, ui)
    try:
        report = harness.run(tasks, samples=settings.eval_samples)
    except BudgetExceeded as exc:
        ui.error(str(exc))
        return 1
    except KeyboardInterrupt:
        ui.error("Interrupted.")
        return 130
    md = format_report(report)
    ui.plain(md)
    out = settings.output_path or "eval-report.md"
    try:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(md + "\n")
        ui.note("Wrote %s" % out)
    except OSError as exc:
        ui.warn("Could not write %s: %s" % (out, exc))
    return 0


def _run_batch(args, settings, client, registry, ui) -> int:
    from .batch import BatchRunner, load_jobs
    try:
        jobs = load_jobs(args.batch)
    except OSError as exc:
        ui.error("Could not read job file: %s" % exc)
        return 2
    if not jobs:
        ui.error("No jobs found in %s (need JSONL lines with a 'goal')." % args.batch)
        return 2
    out = settings.output_path or "report.json"
    ui.note("Running %d job(s) -> %s (concurrency %d, pipeline mode, no side effects)."
            % (len(jobs), out, settings.batch_concurrency))
    runner = BatchRunner(settings, client, registry, ui)
    try:
        summary = runner.run(jobs, out, concurrency=settings.batch_concurrency)
    except KeyboardInterrupt:
        ui.error("Interrupted; partial results saved to %s." % out)
        return 130
    ui.rule("Batch summary")
    ui.plain(json.dumps(summary, indent=2))
    ui.note("Report written to %s" % out)
    return 0 if summary.get("errors", 0) == 0 else 3


def _run_pipeline(args, settings, client, registry, ui) -> int:
    goal = " ".join(args.goal).strip() or _stdin_goal()
    if not goal:
        ui.error("No goal provided for pipeline mode.")
        return 2
    orch = Orchestrator(settings, client, registry, ui)
    if args.dry_run:
        ui.header(goal, registry.summary())
        ui.show_plan(orch._plan(goal))
        ui.note("Dry run: execution skipped.")
        return 0
    try:
        result = orch.run(goal)
    except AuthError as exc:
        ui.error("Authentication failed mid-run: %s" % exc)
        return 2
    except BudgetExceeded as exc:
        ui.error(str(exc))
        return 1
    except KeyboardInterrupt:
        ui.error("Interrupted by user.")
        return 130
    ui.deliverable(result["deliverable"])
    ui.summary(result["score"], result["requests"], result["elapsed"],
               result["models_used"], result["status"],
               tokens=result.get("tokens_out", 0), saved_usd=result.get("saved_usd", 0.0))
    if result.get("advisor_consults"):
        ui.note("Advisor escalations: %d (%s mode)" % (
            result["advisor_consults"], settings.advisor_mode))
    if result["missing"] and result["score"] < settings.acceptance_threshold:
        ui.warn("Not fully verified. Outstanding: " + result["missing"][:300])
    _maybe_write(ui, settings, result["deliverable"])
    return 0 if result["score"] >= settings.acceptance_threshold else 3


def _run_godmode(args, settings, client, registry, ui) -> int:
    prompt = " ".join(args.goal).strip() or _stdin_goal()
    if not prompt:
        ui.error("No prompt provided for GodMode mode.")
        return 2
    router = ModelRouter(settings, client, registry)
    godmode = GodMode(settings, router, registry)
    ui.header(prompt, registry.summary())
    try:
        result = godmode.run(prompt, role=settings.agent_role,
                             width=settings.godmode_width,
                             synthesize=settings.godmode_synthesize)
    except AuthError as exc:
        ui.error("Authentication failed: %s" % exc)
        return 2
    except BudgetExceeded as exc:
        ui.error(str(exc))
        return 1
    except OpenRouterError as exc:
        ui.error("GodMode synthesis failed: %s" % exc)
        return 1
    except KeyboardInterrupt:
        ui.error("Interrupted.")
        return 130
    ui.godmode_result(result)
    _maybe_write(ui, settings, format_report(result))
    return 0 if result.successful else 3


def _run_model_team(args, settings, client, registry, ui) -> int:
    from .team import build_team, format_free_candidates, format_team
    team = build_team(registry, settings, size=settings.team_size,
                      probe=settings.refresh_model_team, client=client, ui=ui)
    ui.plain(format_team(team))
    if getattr(args, "explain_model_selection", False):
        ui.plain(format_free_candidates(registry, settings, explain=True,
                                        size=settings.team_size))
    if not team.members:
        ui.error("No healthy free/free-tier model is available. Add a free provider "
                 "key, refresh provider access, or retry later.")
        return 1
    return 0 if not team.degraded else 3


def _run_free_candidates(args, settings, registry, ui) -> int:
    from .team import format_free_candidates
    ui.plain(format_free_candidates(
        registry, settings,
        explain=bool(args.explain_model_selection),
        size=settings.team_size,
    ))
    return 0


def _run_zero_cost_sources(args, settings, registry, ui) -> int:
    from .team import format_zero_cost_sources
    ui.plain(format_zero_cost_sources(registry, settings))
    return 0


def _build_model_consultant(settings, router, registry, ui):
    def consult(prompt: str, role: str = "all", max_models=None) -> str:
        role = role if role in (ROLE_REASONING, ROLE_CODER, ROLE_GENERAL, "all") else "all"
        total_models = len(registry.models)
        if total_models <= 0:
            return "No models are loaded for consultation."

        remaining = settings.max_total_requests - router.client.request_count
        if remaining <= 0:
            return "No request budget remains for model consultation."

        if role == "all":
            available = [m for m in registry.models if registry.available(m.id)]
            if not available:
                available = registry.models
        else:
            available = registry.select(role, n=max(1, total_models))
        requested = len(available)
        if max_models is not None:
            requested = min(requested, max(1, int(max_models)))
        else:
            # Default to a diverse, capped panel instead of every loaded model -
            # consulting hundreds of near-duplicate models burns the request
            # budget for almost no extra signal. The agent can pass max_models
            # (or the user --consult-cap) to widen it deliberately.
            requested = min(requested, max(1, settings.consult_default_models))

        # Reserve one request for synthesis when there is enough budget for it.
        budget_width = remaining - 1 if remaining > 1 else 1
        width = max(1, min(requested, budget_width))
        capped = width < requested

        ui.note("Consulting %d model(s) for collaboration%s." % (
            width, " (capped by request budget)" if capped else ""))
        result = GodMode(settings, router, registry).run(
            prompt, role=role, width=width, synthesize=True)

        lines = [
            "Model collaboration result:",
            "consulted %d model(s), %d succeeded, %.1fs elapsed" % (
                len(result.answers), len(result.successful), result.elapsed),
        ]
        if capped:
            lines.append("Note: not every loaded model was consulted because "
                         "--max-requests left only %d request(s)." % remaining)
        if result.judge_model:
            lines.append("synthesis model: " + result.judge_model)
        if result.synthesis:
            lines.extend(["", "SYNTHESIS:", result.synthesis.strip()])
        elif result.synthesis_error:
            lines.extend(["", "SYNTHESIS FAILED:", result.synthesis_error])

        model_ids = [a.model_id for a in result.successful]
        if model_ids:
            lines.extend(["", "Successful models:", ", ".join(model_ids[:24])])
            if len(model_ids) > 24:
                lines.append("... and %d more" % (len(model_ids) - 24))
        failed = [a for a in result.answers if not a.ok]
        if failed:
            lines.extend(["", "Failed/limited models:"])
            lines.extend("%s: %s" % (a.model_id, a.error) for a in failed[:12])
            if len(failed) > 12:
                lines.append("... and %d more" % (len(failed) - 12))
        return "\n".join(lines)
    return consult


def _run_agent(args, settings, client, registry, ui) -> int:
    router = ModelRouter(settings, client, registry)
    consultant = _build_model_consultant(settings, router, registry, ui)
    toolbox = ToolBox(settings, ui, root=os.path.abspath(args.root or os.getcwd()),
                      allow_outside=settings.allow_outside,
                      allow_bash=settings.allow_bash,
                      auto_approve=settings.auto_approve,
                      model_consultant=consultant)
    goal = " ".join(args.goal).strip() or _stdin_goal()
    if goal:
        agent = Agent(settings, router, ui, toolbox, root=toolbox.root)
        ui.header(goal, registry.summary())
        try:
            summary = agent.handle(goal)
        except AuthError as exc:
            ui.error("Authentication failed: %s" % exc)
            return 2
        except BudgetExceeded as exc:
            ui.error(str(exc))
            return 1
        except KeyboardInterrupt:
            ui.error("Interrupted.")
            return 130
        _maybe_write(ui, settings, summary)
        return 0
    if not sys.stdin.isatty():
        ui.error("No goal provided and no interactive terminal available.")
        return 2
    return run_repl(settings, router, registry, ui, toolbox)


def main(argv=None) -> int:
    load_dotenv()  # populate env from ./.env if present (real env wins)
    args = _build_parser().parse_args(argv)
    ui = UI(no_color=args.no_color, verbose=args.verbose)

    if args.self_test:
        from .selftest import run_self_tests
        return run_self_tests(ui)

    if args.donate or args.pro or args.activate is not None:
        from .pro import cli_handle
        return cli_handle(args, ui)

    if args.login is not None or args.logout:
        from .login import handle_login
        return handle_login(args, ui)

    if args.godmode_providers:
        ui.plain(format_godmode_catalog())
        return 0

    if not _require_key(ui, args.providers or ""):
        return 2

    settings = _settings_from_args(args)
    client = OpenRouterClient(settings)
    registry = ModelRegistry(settings)
    try:
        providers = ", ".join(client.enabled_provider_names()) or "<none>"
        ui.note("Discovering free/free-tier models on: %s" % providers)
        registry.load(client)
    except AuthError as exc:
        ui.error("Authentication failed: %s" % exc)
        return 2
    except (OpenRouterError, RuntimeError) as exc:
        ui.error("Could not load models: %s" % exc)
        return 1

    for provider, warning in sorted(client.provider_errors.items()):
        ui.warn("Provider %s catalogue warning: %s" % (provider, warning[:220]))

    leaderboard = _setup_stats(settings, registry)

    if args.show_zero_cost_sources or args.show_gemini_free_tier:
        return _run_zero_cost_sources(args, settings, registry, ui)

    free_routes = [m for m in registry.models if not _is_paid_route(m)]
    if not free_routes:
        ui.error("No verified no-cost/free-tier worker model is available. "
                 "Credit-backed or unknown-cost models are not used silently.")
        ui.note("Add an OpenRouter :free/zero-price model, Gemini free-tier key, "
                "or a local provider; paid/frontier advisor use remains explicit.")
        return 1
    if not any(registry.available(m.id) for m in free_routes):
        ui.error("No healthy free/free-tier worker model is available right now.")
        ui.note("Wait for provider cooldowns to clear, refresh the model team, or add "
                "another free provider.")
        return 1
    if not args.show_model_team and not moonshot_kimi_free_ids(registry.models):
        ui.note(MOONSHOT_KIMI_ABSENT_NOTE)  # no invented ids; OpenRouter moonshotai/*:free counts

    if args.list_models:
        ui.models_table(registry.models, registry,
                        [ROLE_REASONING, ROLE_CODER, ROLE_GENERAL])
        return 0
    if args.show_model_team:
        return _run_model_team(args, settings, client, registry, ui)
    if args.show_free_candidates or args.explain_model_selection:
        return _run_free_candidates(args, settings, registry, ui)
    if args.stats:
        ui.leaderboard_table(leaderboard.top(20) if leaderboard else [])
        return 0

    try:
        if args.eval:
            return _run_eval(args, settings, client, registry, ui)
        if args.batch:
            return _run_batch(args, settings, client, registry, ui)
        if args.web:
            from .web import serve_web
            root = os.path.abspath(args.root or os.getcwd())
            return serve_web(settings, client, registry, root,
                             port=args.web_port or 8765)
        if args.godmode:
            return _run_godmode(args, settings, client, registry, ui)
        if args.pipeline or args.dry_run:
            return _run_pipeline(args, settings, client, registry, ui)
        return _run_agent(args, settings, client, registry, ui)
    finally:
        if leaderboard is not None:
            leaderboard.save()
