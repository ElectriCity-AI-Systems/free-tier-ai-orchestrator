"""Configuration, constants and environment loading.

No third-party dependencies. The whole orchestrator runs on the Python
standard library; `rich` is used only for prettier output when present.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional

# Base URLs are overridable for official API gateways and compatible hosted APIs.
OPENROUTER_BASE_URL = os.environ.get(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")

OPENAI_BASE_URL = os.environ.get(
    "OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
ANTHROPIC_BASE_URL = os.environ.get(
    "ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1").rstrip("/")
PERPLEXITY_BASE_URL = os.environ.get(
    "PERPLEXITY_BASE_URL", "https://api.perplexity.ai").rstrip("/")
FIREWORKS_BASE_URL = os.environ.get(
    "FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1").rstrip("/")
TOGETHER_BASE_URL = os.environ.get(
    "TOGETHER_BASE_URL", "https://api.together.xyz/v1").rstrip("/")
HUGGINGFACE_BASE_URL = os.environ.get(
    "HUGGINGFACE_BASE_URL", "https://router.huggingface.co/v1").rstrip("/")
GEMINI_BASE_URL = os.environ.get(
    "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
REPLICATE_BASE_URL = os.environ.get(
    "REPLICATE_BASE_URL", "https://api.replicate.com/v1").rstrip("/")
# Moonshot / Kimi (OpenAI-compatible). Use api.moonshot.cn for China accounts.
MOONSHOT_BASE_URL = os.environ.get(
    "MOONSHOT_BASE_URL", "https://api.moonshot.ai/v1").rstrip("/")

# Sent to OpenRouter for attribution / leaderboard ranking. Harmless.
APP_REFERER = "https://github.com/local/openrouter-free-orchestrator"
APP_TITLE = "Free-Tier AI Orchestrator"

# Rough frontier-API reference prices (USD per 1M tokens), used ONLY for the
# best-effort "saved vs. frontier" estimate. These are deliberately coarse
# order-of-magnitude figures for a GPT-5.5 / Claude-Opus-class model — never
# provider-exact — so every figure derived from them is labelled "estimated".
FRONTIER_REF_INPUT_USD = 5.0
FRONTIER_REF_OUTPUT_USD = 15.0
FRONTIER_REF_NAME = "frontier (GPT-5.5 / Claude-Opus class)"

API_KEY_ENV = "OPENROUTER_API_KEY"
PROVIDER_KEY_ENVS = {
    "openrouter": API_KEY_ENV,
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "perplexity": "PERPLEXITY_API_KEY",
    "fireworks": "FIREWORKS_API_KEY",
    "together": "TOGETHER_API_KEY",
    "huggingface": "HUGGINGFACE_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "replicate": "REPLICATE_API_TOKEN",
}
PROVIDER_ORDER = (
    "openrouter", "openai", "anthropic", "gemini", "perplexity", "moonshot",
    "huggingface", "together", "fireworks", "replicate",
)
KEYLESS_PROVIDERS = ()
PROVIDER_ENV = "OFO_PROVIDERS"

OPENROUTER_DESIRED_FREE_IDS = (
    "moonshotai/kimi-k2.6:free",
    "moonshotai/kimi-k2.7-code:free",
    "deepseek/deepseek-r1-0528:free",
    "deepseek/deepseek-chat-v3-0324:free",
    "qwen/qwen3-coder:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "openai/gpt-oss-120b:free",
    "openai/gpt-oss-20b:free",
)
OPENROUTER_DESIRED_FREE_PATTERNS = (
    "minimax/*:free",
    "z-ai/glm*:free",
)


def config_home() -> str:
    """Global config dir: $XDG_CONFIG_HOME/ofo (default ~/.config/ofo)."""
    xdg = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
        os.path.expanduser("~"), ".config")
    return os.path.join(xdg, "ofo")


def _load_env_file(path: str) -> None:
    try:
        if not path or not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                val = val.strip().strip('"').strip("'")
                os.environ.setdefault(key.strip(), val)
    except OSError:
        pass


def load_dotenv(path: str = ".env") -> None:
    """Dependency-free .env loader that works from any directory.

    Real environment variables always win. Among files, the first to set a key
    wins, so precedence is:
        $OFO_ENV_FILE  >  ./.env  >  ~/.config/ofo/.env  >  ~/.ofo/.env
    This lets a globally-installed ``ofo`` find your keys no matter which folder
    you run it in, while a project-local ``.env`` still overrides the global one.
    """
    home = os.path.expanduser("~")
    candidates = [
        os.environ.get("OFO_ENV_FILE", ""),
        path,
        os.path.join(config_home(), ".env"),
        os.path.join(home, ".ofo", ".env"),
    ]
    seen = set()
    for cand in candidates:
        if not cand:
            continue
        absolute = os.path.abspath(os.path.expanduser(cand))
        if absolute in seen:
            continue
        seen.add(absolute)
        _load_env_file(absolute)


@dataclass
class Settings:
    """All tunable knobs for a run. Sensible, *safe* defaults."""

    api_key: str = ""  # OpenRouter key, kept for backwards compatibility.
    provider_api_keys: Dict[str, str] = field(default_factory=dict)
    enabled_providers: str = ""       # comma-separated, empty means all keyed providers
    provider_model_limit: int = 160   # per provider; keeps huge catalogues manageable
    free_only: bool = False           # strict zero-price / free-API-tier catalogue filtering
    dream_team: bool = False          # focus GPT/Claude/Gemini/Kimi; free routes first, paid fallback

    # --- networking / safety rails ---
    max_concurrency: int = 3          # simultaneous in-flight requests
    request_timeout: float = 120.0    # seconds per HTTP request
    max_retries: int = 4              # retries for transient errors (per model)
    min_request_interval: float = 0.25  # gentle pacing between request starts
    model_cooldown_seconds: float = 45.0  # bench a model after a 429/error

    # --- orchestration budgets (hard stops against runaway loops) ---
    max_task_attempts: int = 3        # critic-driven retries per subtask
    acceptance_threshold: int = 80    # critic score (0-100) needed to "pass"
    ensemble_size: int = 3            # models that race on a hard subtask
    enable_ensemble: bool = True
    refine_passes: int = 1            # whole-deliverable refinement rounds
    max_total_requests: int = 200     # global request budget for one goal
    max_wallclock_seconds: float = 1800.0  # global time budget (informational)

    # --- generation ---
    temperature: float = 0.4
    max_tokens: int = 2048
    prefer_fast: bool = False         # --fast: bias routing toward high tok/s models
    # Primary worker roles (planner/coder/critic/…) demote models whose *measured*
    # latency exceeds this; slow models stay usable for fallback/advisor/deep-review.
    max_primary_latency: float = 30.0

    # --- agent (interactive tool-use) mode ---
    agent_role: str = "reasoning"     # driver role for the agent loop
    max_steps: int = 200              # max tool-actions per goal (loop guard)
    verify_finish: bool = True        # cross-model check before accepting "finish"
    allow_bash: bool = True           # expose the run_bash tool
    allow_outside: bool = False       # allow file access outside the working dir
    auto_approve: bool = False        # skip confirmations for writes/commands
    bash_timeout: float = 60.0        # per-command timeout (seconds)
    max_tool_output: int = 4000       # cap on tool observation size (chars)

    # --- worker-advisor escalation ---
    # Workers are the free/open pool; a stronger "advisor" is consulted ONLY on
    # escalation (stall / critic-fail / verifier-incomplete). advisor_mode:
    #   default-free    -> advisor is the strongest FREE/open model (never paid)
    #   free-only       -> advisor strictly free; identical guarantee, explicit
    #   opt-in-frontier -> advisor MAY use a paid frontier model, but ONLY when a
    #                      key exists and --free-only is off (never silent)
    advisor_escalation: bool = True
    advisor_mode: str = "default-free"
    advisor_model: str = ""           # optional preferred advisor id (substring)
    max_advisor_consults: int = 2     # per run; keeps escalation cheap

    # --- autonomous free-model team ---
    auto_free_team: bool = True       # dynamically build the free worker team
    team_size: int = 10               # default Top-10 collaboration team
    refresh_model_team: bool = False  # run lightweight probes before ranking
    model_team_refresh_seconds: int = 900  # rebuild exposed team payloads periodically
    allow_paid_workers: bool = False  # internal safety rail: workers never go paid silently
    verbose_model_report: bool = False  # full excluded-model lists in team reports
    max_zero_cost_performance: bool = False
    probe_gemini_free_tier: bool = False
    show_gemini_free_tier: bool = False
    probe_provider_credits: bool = False
    probe_openrouter_free_families: bool = False
    allow_promo_credits: bool = False
    promo_credit_budget_usd: float = 0.0
    promo_credit_max_calls: int = 0
    promo_credit_max_tokens: int = 0
    promo_credit_provider: str = ""
    pro_quota_strategy: str = "conserve"  # conserve|balanced|aggressive

    # --- godmode fanout mode ---
    godmode_width: int = 4            # diverse models to ask in parallel
    godmode_synthesize: bool = True   # merge the panel answers by default
    consult_default_models: int = 8   # consult_models default panel size when the
                                      # agent doesn't pass max_models (was: ALL models)

    # --- efficiency & self-learning ---
    use_cache: bool = True            # dedupe identical deterministic calls
    cache_temp_threshold: float = 0.25  # only cache calls at/below this temp
    cache_max_entries: int = 512
    enable_stats: bool = True         # persist a cross-session model leaderboard
    stats_path: str = ""              # resolved to ~/.ofo/leaderboard.json if empty

    # --- batch / eval ---
    eval_samples: int = 3             # samples per (model, task) in --eval
    eval_models: int = 5              # candidate models evaluated in --eval
    batch_concurrency: int = 2        # parallel jobs in --batch

    # --- io / behaviour ---
    output_path: Optional[str] = None
    assume_yes: bool = False
    no_color: bool = False
    verbose: bool = False

    def redacted_key(self) -> str:
        if not self.api_key:
            return "<missing>"
        k = self.api_key
        return (k[:6] + "…" + k[-4:]) if len(k) > 14 else "<set>"

    def keyed_providers(self):
        keys = dict(self.provider_api_keys or {})
        if self.api_key:
            keys.setdefault("openrouter", self.api_key)
        return [p for p in PROVIDER_ORDER if keys.get(p)]
