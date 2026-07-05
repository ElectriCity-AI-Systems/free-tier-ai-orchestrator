"""Discovery, ranking, health-tracking and selection of free/free-tier models.

Provider model catalogues are the source of truth for *availability* where a
catalogue exists. The APIs do not expose "quality", so we layer a small curated
table on top to bias selection toward families known to be strong, then fall
back to sensible defaults for anything unknown. This keeps the selector working
even as new free-tier models appear.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set

from .config import PROVIDER_ORDER, Settings

ROLE_GENERAL = "general"
ROLE_CODER = "coder"
ROLE_REASONING = "reasoning"
ROLE_SAFETY = "safety"
# Not a per-model capability tag: the advisor is *selected* (best available model
# under the free/paid policy) via ModelRegistry.select_advisor(), so escalation
# gets a genuinely stronger second opinion than the workers.
ROLE_ADVISOR = "advisor"

# Curated quality priors, matched as substrings against the model id.
# (substring, base_score 0-100, capability tags)
QUALITY_TABLE = [
    ("gpt-5.5-codex", 98, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("gpt-5.5", 97, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("gpt-5.1", 96, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("gpt-5", 95, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("claude-opus-4-8", 97, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("claude-sonnet-4-6", 95, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("claude-haiku-4-5", 88, {ROLE_GENERAL, ROLE_CODER}),
    ("claude-3-5-sonnet", 91, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("deepseek-r1", 95, {ROLE_REASONING, ROLE_GENERAL, ROLE_CODER}),
    ("deepseek-v4", 94, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("deepseek-v3", 92, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("deepseek-chat", 90, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("gpt-4.1", 92, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("gpt-4o", 91, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("qwen3-coder", 91, {ROLE_CODER, ROLE_GENERAL, ROLE_REASONING}),
    # --- 2026 open-frontier families -------------------------------------- #
    # Recognition is soft substring matching and the FIRST match wins, so keep
    # specific ids ABOVE the generic ones. New models score via these aliases
    # with no network call; an id that turns out unavailable simply rotates out
    # (never a hard failure). Both dot ("glm-5.2") and Fireworks "p"
    # ("glm-5p2") spellings are covered.
    ("qwen3.7-plus", 92, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("qwen-3.7-plus", 92, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("qwen3p7-plus", 92, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("qwen3.7", 90, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("qwen3p7", 90, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("qwen3", 89, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("qwen-coder", 89, {ROLE_CODER, ROLE_GENERAL, ROLE_REASONING}),
    ("qwen-2.5-coder", 88, {ROLE_CODER, ROLE_GENERAL}),
    ("qwen2.5-coder", 88, {ROLE_CODER, ROLE_GENERAL}),
    ("glm-5.2", 92, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("glm-5p2", 92, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("glm-5", 88, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("glm-4.6", 86, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("glm-4.5", 85, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("z-ai", 84, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("kimi-k2.7-code", 91, {ROLE_CODER, ROLE_GENERAL, ROLE_REASONING}),
    ("kimi-k2p7-code", 91, {ROLE_CODER, ROLE_GENERAL, ROLE_REASONING}),
    ("kimi-k2.7", 91, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("kimi-k2p7", 91, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("kimi-k2.6-code", 90, {ROLE_CODER, ROLE_GENERAL, ROLE_REASONING}),
    ("kimi-k2p6-code", 90, {ROLE_CODER, ROLE_GENERAL, ROLE_REASONING}),
    ("kimi-k2.6", 90, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("kimi-k2p6", 90, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("kimi-k2", 89, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("kimi", 88, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("minimax-m3", 90, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("minimax", 84, {ROLE_GENERAL, ROLE_REASONING}),
    ("gpt-oss-120b", 87, {ROLE_GENERAL, ROLE_CODER, ROLE_REASONING}),
    ("llama-4", 88, {ROLE_GENERAL, ROLE_REASONING}),
    ("llama-3.3-70b", 86, {ROLE_GENERAL, ROLE_REASONING}),
    ("qwq", 87, {ROLE_REASONING}),
    ("gemini-2.5-pro", 93, {ROLE_GENERAL, ROLE_REASONING, ROLE_CODER}),
    ("gemini-2.5-flash-lite", 87, {ROLE_GENERAL, ROLE_REASONING, ROLE_CODER}),
    ("gemini-2.5-flash", 88, {ROLE_GENERAL, ROLE_REASONING, ROLE_CODER}),
    ("gemini-2.0-flash", 86, {ROLE_GENERAL}),
    ("gemini", 82, {ROLE_GENERAL, ROLE_REASONING}),
    ("llama-3.3", 85, {ROLE_GENERAL}),
    ("nemotron", 84, {ROLE_GENERAL, ROLE_REASONING}),
    ("sonar-deep-research", 90, {ROLE_GENERAL, ROLE_REASONING}),
    ("sonar-reasoning", 88, {ROLE_GENERAL, ROLE_REASONING}),
    ("sonar-pro", 84, {ROLE_GENERAL, ROLE_REASONING}),
    ("sonar", 80, {ROLE_GENERAL}),
    ("gemini-flash", 84, {ROLE_GENERAL}),
    ("mistral-small", 80, {ROLE_GENERAL, ROLE_CODER}),
    ("gemma-3", 78, {ROLE_GENERAL}),
    ("mistral-nemo", 76, {ROLE_GENERAL}),
    ("phi-3", 70, {ROLE_GENERAL}),
]

DEFAULT_SCORE = 60

# Dream-team mode: focus the pool on the four big labs and prefer free routes,
# escalating to paid only as a fallback.
DREAM_TEAM_FAMILIES = ("gpt", "claude", "gemini", "kimi", "moonshot")
_PAID_DIRECT_PROVIDERS = ("openai", "anthropic")
_PAID_DESIRED_PROVIDER_FAMILIES = {
    "openai": "OpenAI",
    "anthropic": "Claude/Anthropic",
    "gemini": "Gemini",
    "moonshot": "Kimi/Moonshot",
    "deepseek": "DeepSeek",
}
DREAM_TEAM_PAID_PENALTY = 15.0
FREE_TIER_SELECTION_POLICY = (
    "paid-provider free-tier preferred first, then verified free routes"
)
ROUTER_FALLBACK_IDS = {
    "openrouter/free", "openrouter/auto",
    "openrouter:openrouter/free", "openrouter:openrouter/auto",
}
FREE_CLASSIFICATION_TIERS = {
    1: "Tier 1 paid-provider free-tier / quota-limited",
    2: "Tier 2 verified free",
    3: "Tier 3 OpenRouter :free",
    4: "Tier 4 hosted open/no-cost routes",
    5: "Tier 5 router fallback / degraded",
}

CHINESE_FRONTIER_FAMILIES = [
    ("GLM", ("z-ai", "zai-org", "glm", "chatglm")),
    ("Qwen", ("qwen",)),
    ("DeepSeek", ("deepseek",)),
    ("Kimi/Moonshot", ("moonshot", "kimi")),
    ("MiniMax", ("minimax",)),
]

# Capability hints derived straight from the model id, so unknown but
# clearly-named models still get routed sensibly.
DERIVED_TAGS = [
    ("coder", ROLE_CODER), ("-code", ROLE_CODER), ("code-", ROLE_CODER),
    ("codex", ROLE_CODER), ("gpt-", ROLE_GENERAL), ("claude", ROLE_GENERAL),
    ("gemini-", ROLE_GENERAL), ("glm-", ROLE_GENERAL), ("qwen", ROLE_GENERAL),
    ("sonnet", ROLE_GENERAL), ("opus", ROLE_REASONING), ("sonar", ROLE_GENERAL),
    ("r1", ROLE_REASONING), ("reason", ROLE_REASONING),
    ("think", ROLE_REASONING), ("qwq", ROLE_REASONING),
    ("safety", ROLE_SAFETY), ("safe", ROLE_SAFETY), ("moderation", ROLE_SAFETY),
    ("policy", ROLE_SAFETY), ("guard", ROLE_SAFETY),
    ("instruct", ROLE_GENERAL), ("chat", ROLE_GENERAL), ("-it", ROLE_GENERAL),
]


@dataclass
class ModelInfo:
    id: str
    name: str
    context_length: int
    base_score: int
    tags: Set[str]
    provider: str = "openrouter"
    upstream_id: str = ""
    free_kind: str = "zero"

    @property
    def vendor(self) -> str:
        raw = self.upstream_id or self.id
        parts = raw.split("/")
        family = parts[0]
        if "models" in parts:
            idx = parts.index("models")
            if idx + 1 < len(parts):
                family = parts[idx + 1].split("-", 1)[0]
        elif len(parts) == 1:
            family = raw.split("-", 1)[0]
        return "%s/%s" % (self.provider or "openrouter", family)


@dataclass
class _Health:
    cooldown_until: float = 0.0
    failures: int = 0
    successes: int = 0


def _catalogue_free_kind(model: dict) -> str:
    kind = str(model.get("free_kind") or "").strip().lower()
    if kind:
        return kind
    mid = model.get("id", "")
    if mid.endswith(":free"):
        return "zero"
    pricing = model.get("pricing", {}) or {}
    if "prompt" not in pricing and "completion" not in pricing:
        return "free_api" if model.get("free_tier") else "unknown"
    try:
        prompt = float(pricing.get("prompt", "0") or 0)
        completion = float(pricing.get("completion", "0") or 0)
    except (TypeError, ValueError):
        return "unknown"
    if prompt == 0.0 and completion == 0.0:
        return "zero"
    return "paid"


def _is_free(model: dict) -> bool:
    return _catalogue_free_kind(model) in (
        "zero", "free_api", "open", "no_cost", "credits", "promo_credit")


def _is_paid_route(m) -> bool:
    """Best-effort: does actually *using* this model cost money?

    Unknown / credit-backed / frontier routes are treated as paid. Only explicit
    zero-price or free-API-tier routes are considered free for automatic
    worker/team selection. This is intentionally conservative: provider
    catalogues are the source of truth, and an unknown cost is not silently
    assumed to be free.
    """
    if m.provider in _PAID_DIRECT_PROVIDERS:
        return True
    kind = getattr(m, "free_kind", "") or ""
    if kind in ("zero", "free_api", "open", "no_cost"):
        return False
    if kind in ("credits", "promo_credit", "paid", "frontier", "unknown", "local", ""):
        return True
    return True


def _model_value(m, name: str) -> str:
    if isinstance(m, dict):
        return str(m.get(name, "") or "")
    return str(getattr(m, name, "") or "")


def is_router_fallback(m) -> bool:
    ids = {
        _model_value(m, "id").lower().strip(),
        _model_value(m, "upstream_id").lower().strip(),
    }
    return bool(ids & ROUTER_FALLBACK_IDS)


def free_classification_tier(m) -> int:
    """Conservative ordering tier for automatic free-model ranking."""
    if is_router_fallback(m):
        return 5
    kind = _model_value(m, "free_kind").lower()
    provider = _model_value(m, "provider").lower()
    if kind == "free_api":
        return 1
    if kind == "zero":
        return 3 if provider == "openrouter" else 2
    if kind in ("open", "no_cost"):
        return 4
    return 99


def zero_cost_source_class(m) -> str:
    """High-level source category for max-zero-cost reporting."""
    kind = _model_value(m, "free_kind").lower()
    provider = _model_value(m, "provider").lower()
    if kind == "free_api":
        return "confirmed_free_tier"
    if kind == "zero" and provider == "openrouter":
        return "openrouter_free"
    if kind == "promo_credit":
        return "promotional_credit"
    if _is_paid_route(m):
        return "paid_desired_excluded"
    if kind in ("zero", "open", "no_cost"):
        return "verified_free"
    return "unknown-cost"


def free_classification_tier_label(m) -> str:
    return FREE_CLASSIFICATION_TIERS.get(
        free_classification_tier(m), "unknown-cost")


def free_tier_preference_bonus(m) -> float:
    """Small tier nudge: role suitability can still outweigh it."""
    tier = free_classification_tier(m)
    return {
        1: 9.0,     # paid-provider free tier / quota-limited
        2: 6.0,     # verified zero-cost API route
        3: 4.0,     # OpenRouter :free / zero-price route
        4: 2.0,     # hosted open/no-cost route
        5: -1000.0, # emergency fallback only
    }.get(tier, 0.0)


def chinese_frontier_family(m) -> str:
    raw = ("%s %s %s" % (
        _model_value(m, "id"), _model_value(m, "upstream_id"),
        _model_value(m, "name"))).lower()
    for label, hints in CHINESE_FRONTIER_FAMILIES:
        if any(h in raw for h in hints):
            return label
    return ""


def is_glm52(m) -> bool:
    raw = ("%s %s" % (_model_value(m, "id"), _model_value(m, "upstream_id"))).lower()
    return any(h in raw for h in ("glm-5.2", "glm-5p2", "glm_5_2"))


def chinese_frontier_bonus(m, role: str) -> float:
    """Preference layer for verified-free Chinese/open frontier families."""
    family = chinese_frontier_family(m)
    if not family:
        return 0.0
    raw = ("%s %s" % (_model_value(m, "id"), _model_value(m, "upstream_id"))).lower()
    bonus = 3.0
    if family == "GLM":
        bonus = 8.0 if is_glm52(m) else 5.0
        if role in (ROLE_REASONING, ROLE_GENERAL):
            bonus += 3.0
        if role == ROLE_CODER:
            bonus += 2.0
    elif family == "Qwen":
        bonus = 5.0
        if "coder" in raw or role == ROLE_CODER:
            bonus += 4.0
    elif family == "DeepSeek":
        bonus = 5.0
        if "r1" in raw or "reason" in raw or role == ROLE_REASONING:
            bonus += 3.0
    elif family == "Kimi/Moonshot":
        bonus = 5.0
        if "code" in raw or role in (ROLE_CODER, ROLE_REASONING):
            bonus += 3.0
    elif family == "MiniMax":
        bonus = 5.0
        if "m3" in raw:
            bonus += 2.0
    return bonus


def latency_score_delta(latency: float, threshold: float) -> float:
    """Score delta from a model's MEASURED latency vs the primary threshold.

    Unmeasured latency returns 0 (neutral), so an unmeasured model never unfairly
    beats a measured-healthy one; a measured-fast model gets a small edge and a
    measured-slow model a capped penalty that demotes it from primary roles.
    """
    if not latency or threshold <= 0:
        return 0.0
    if latency <= threshold * 0.6:
        return 2.0                     # measured-fast: slight edge over unmeasured
    if latency <= threshold:
        return 0.0                     # measured within budget
    over = (latency - threshold) / threshold
    return -min(8.0 + over * 8.0, 25.0)  # measured-slow: capped demotion


_MOONSHOT_KIMI_HINTS = ("kimi", "moonshot")
MOONSHOT_KIMI_ABSENT_NOTE = (
    "No verified Moonshot/Kimi free route found in current catalogues")


def moonshot_kimi_free_ids(models) -> List[str]:
    """Ids of free (non-paid) Kimi/Moonshot routes, e.g. OpenRouter moonshotai/*:free.

    First-party Moonshot API models are credit-backed -> paid -> excluded here, so
    they never count as a free route (and stay out under --free-only)."""
    out = []
    for m in models:
        raw = ("%s %s" % (_model_value(m, "id"), _model_value(m, "upstream_id"))).lower()
        if any(h in raw for h in _MOONSHOT_KIMI_HINTS) and not _is_paid_route(m):
            out.append(_model_value(m, "id"))
    return out


def free_classification(m) -> str:
    """User-facing cost class for API/UI output."""
    if is_router_fallback(m):
        return "router fallback / degraded mode"
    provider = _model_value(m, "provider").lower()
    kind = _model_value(m, "free_kind").lower()
    if kind == "promo_credit":
        return "promotional credit / capped"
    if provider in _PAID_DIRECT_PROVIDERS:
        return "frontier/paid"
    if kind == "zero":
        return "openrouter :free" if provider == "openrouter" else "free"
    if kind == "free_api":
        return "free-tier / quota-limited"
    if kind in ("open", "no_cost"):
        return "open/free weights"
    if kind == "local":
        return "unknown-cost"
    if kind in ("credits", "paid"):
        return "paid"
    if kind == "frontier":
        return "frontier/paid"
    return "unknown-cost"


def _base_score(model_id: str) -> int:
    mid = model_id.lower()
    for needle, score, _tags in QUALITY_TABLE:
        if needle in mid:
            return score
    return DEFAULT_SCORE


def _tags_for(model_id: str) -> Set[str]:
    mid = model_id.lower()
    tags: Set[str] = set()
    for needle, _score, table_tags in QUALITY_TABLE:
        if needle in mid:
            tags |= table_tags
    for needle, tag in DERIVED_TAGS:
        if needle in mid:
            tags.add(tag)
    tags.add(ROLE_GENERAL)  # every chat model can attempt general work
    return tags


def _diversify(pool: Sequence[ModelInfo], n: int) -> List[ModelInfo]:
    """Pick up to n models, preferring distinct vendors first for diversity.

    Ensemble quality comes from *different* model families disagreeing, so we
    spread the picks across vendors before doubling up.
    """
    chosen: List[ModelInfo] = []
    seen_vendors: Set[str] = set()
    for m in pool:
        if m.vendor not in seen_vendors:
            chosen.append(m)
            seen_vendors.add(m.vendor)
        if len(chosen) >= n:
            return chosen
    for m in pool:  # backfill if we still need more
        if m not in chosen:
            chosen.append(m)
        if len(chosen) >= n:
            break
    return chosen


class ModelRegistry:
    """Holds the free-model catalogue plus live health state."""

    def __init__(self, settings: Settings):
        self.s = settings
        self._models: List[ModelInfo] = []
        self._excluded_models: List[dict] = []
        self._probe_reports: Dict[str, dict] = {}
        self._health: Dict[str, _Health] = {}
        self._lock = threading.Lock()
        self.leaderboard = None  # optional cross-session stats (stats.Leaderboard)

    # -- loading ----------------------------------------------------------- #
    def load(self, client) -> List[ModelInfo]:
        catalogue = client.list_models()
        free: List[ModelInfo] = []
        self._excluded_models = []
        self._probe_reports = {}
        for m in catalogue:
            free_kind = _catalogue_free_kind(m)
            mid = m.get("id", "")
            if not mid:
                continue
            probe = m.get("probe")
            if isinstance(probe, dict):
                self._probe_reports[mid] = dict(probe)
            ctx = m.get("context_length") or (m.get("top_provider", {}) or {}).get("context_length") or 0
            upstream = m.get("upstream_id") or mid
            prefix = mid.split(":", 1)[0] if ":" in mid else ""
            provider = m.get("provider") or (prefix if prefix in PROVIDER_ORDER else "openrouter")
            if not _is_free(m):
                self._record_excluded(m, provider, upstream, free_kind)
                continue
            if self.s.free_only and free_kind not in (
                    "zero", "free_api", "open", "no_cost", "promo_credit"):
                self._record_excluded(m, provider, upstream, free_kind)
                continue  # strict free mode: skip credit/unknown/paid models
            free.append(ModelInfo(
                id=mid,
                name=m.get("name", mid),
                context_length=int(ctx or 0),
                base_score=_base_score(upstream),
                tags=_tags_for(upstream),
                provider=provider,
                upstream_id=upstream,
                free_kind=free_kind,
            ))
        if not free:
            raise RuntimeError(
                "No free/free-tier models were discovered. Set at least one provider "
                "API key or check your account/region."
            )
        if self.s.dream_team:
            focused = [mi for mi in free
                       if any(fam in (mi.upstream_id or mi.id).lower() for fam in DREAM_TEAM_FAMILIES)]
            if focused:
                free = focused
        free.sort(key=lambda mi: (mi.base_score, mi.context_length), reverse=True)
        self._models = free
        return free

    @property
    def models(self) -> List[ModelInfo]:
        return list(self._models)

    @property
    def excluded_models(self) -> List[dict]:
        return list(self._excluded_models)

    @property
    def probe_reports(self) -> Dict[str, dict]:
        """Per-model reachability probe results captured during load()."""
        return dict(self._probe_reports)

    def _record_excluded(self, model: dict, provider: str, upstream: str,
                         free_kind: str) -> None:
        probe = {"id": model.get("id", ""), "upstream_id": upstream,
                 "name": model.get("name", "")}
        chinese_family = chinese_frontier_family(probe)
        family = chinese_family or _PAID_DESIRED_PROVIDER_FAMILIES.get(
            (provider or "").lower(), "")
        if not family:
            return
        if free_kind in ("paid", "credits", "frontier"):
            reason = ("desired Chinese frontier model excluded: paid hosted route"
                      if chinese_family
                      else "desired %s model excluded: paid hosted route" % family)
        elif free_kind == "unknown":
            reason = ("desired Chinese frontier model excluded: unknown-cost route"
                      if chinese_family
                      else "desired %s model excluded: unknown-cost route" % family)
        else:
            reason = ("desired Chinese frontier model excluded: not verified free"
                      if chinese_family
                      else "desired %s model excluded: not verified free" % family)
        self._excluded_models.append({
            "id": model.get("id", upstream),
            "provider": provider,
            "upstream_id": upstream,
            "name": model.get("name", upstream),
            "free_kind": free_kind,
            "family": family,
            "reason": reason,
        })

    def summary(self) -> str:
        providers = sorted({m.provider for m in self._models})
        return "%d free/free-tier models across %d provider(s): %s" % (
            len(self._models), len(providers), ", ".join(providers)
        )

    # -- scoring & health -------------------------------------------------- #
    def score(self, m: ModelInfo, role: str) -> float:
        sc = float(m.base_score)
        sc += chinese_frontier_bonus(m, role)
        sc += min(m.context_length / 10000.0, 12.0)  # up to +12 for big context
        if role in m.tags:
            sc += 8.0
        elif role != ROLE_GENERAL and ROLE_GENERAL in m.tags:
            sc += 2.0
        sc += free_tier_preference_bonus(m)
        if self.s.dream_team and _is_paid_route(m):
            sc -= DREAM_TEAM_PAID_PENALTY  # free routes drive; paid is the fallback
        h = self._health.get(m.id)
        if h:
            sc += min(h.successes, 5) * 0.5
            sc -= min(h.failures, 6) * 1.5
        if self.leaderboard is not None:
            sc += self.leaderboard.bias(m.id)  # learned cross-session prior
            if self.s.prefer_fast:
                ts = self.leaderboard.throughput(m.id)
                if ts:
                    sc += min(ts / 50.0, 6.0)  # --fast: reward high tok/s (up to +6)
        return sc

    def measured_latency(self, model_id: str) -> float:
        """Learned response latency (s), 0 if the leaderboard has no measurement."""
        return self.leaderboard.latency(model_id) if self.leaderboard is not None else 0.0

    def score_primary(self, m: ModelInfo, role: str) -> float:
        """Latency-aware score for PRIMARY worker roles (planner/coder/critic/…).

        Advisor/fallback/deep-review selection uses plain score() instead, so a
        strong-but-slow model stays usable there while being demoted from primary
        worker roles when a faster suitable alternative exists.
        """
        return self.score(m, role) + latency_score_delta(
            self.measured_latency(m.id),
            getattr(self.s, "max_primary_latency", 30.0))

    def available(self, model_id: str) -> bool:
        h = self._health.get(model_id)
        return (h is None) or (h.cooldown_until <= time.monotonic())

    def penalize(self, model_id: str, retry_after: float = None, hard: bool = False) -> None:
        with self._lock:
            h = self._health.setdefault(model_id, _Health())
            h.failures += 1
            cooldown = retry_after if retry_after else self.s.model_cooldown_seconds
            if hard:
                cooldown = max(cooldown, self.s.model_cooldown_seconds) * 2.0
            h.cooldown_until = time.monotonic() + min(cooldown, 600.0)
        if self.leaderboard is not None:
            self.leaderboard.record(model_id, ok=False)

    def reward(self, model_id: str, latency: float = None,
               tokens: int = None) -> None:
        with self._lock:
            h = self._health.setdefault(model_id, _Health())
            h.successes += 1
            h.failures = max(0, h.failures - 1)
        if self.leaderboard is not None:
            self.leaderboard.record(model_id, ok=True, latency=latency, tokens=tokens)

    # -- selection --------------------------------------------------------- #
    def select(self, role: str, n: int = 1, exclude: Sequence[str] = (),
               exclude_vendors: Sequence[str] = ()) -> List[ModelInfo]:
        """Return up to n best models for a role, honouring health/cooldowns.

        `exclude_vendors` lets the router skip whole provider/family groups that
        just failed, so one broken provider can't trap the retry loop.
        """
        ex = set(exclude)
        exv = set(exclude_vendors)
        allow_paid = bool(getattr(self.s, "allow_paid_workers", False))
        candidates = [m for m in self._models if m.id not in ex and self.available(m.id)]
        if not allow_paid:
            candidates = [m for m in candidates if not _is_paid_route(m)]
        if exv:
            filtered = [m for m in candidates if m.vendor not in exv]
            if filtered:  # only honour the vendor exclusion while options remain
                candidates = filtered
        if not candidates:  # last resort: everything is cooling down
            candidates = [m for m in self._models if m.id not in ex
                          and (allow_paid or not _is_paid_route(m))]
            if not candidates:
                return []

        tagged = [m for m in candidates if role in m.tags]
        general = [m for m in candidates if ROLE_GENERAL in m.tags]
        pool = tagged or general or candidates
        # Primary worker selection is latency-aware: a measured-slow model is
        # demoted when a faster suitable alternative exists.
        pool = sorted(pool, key=lambda m: self.score_primary(m, role), reverse=True)
        return _diversify(pool, max(1, n))

    def select_advisor(self, exclude: Sequence[str] = (),
                       allow_paid: bool = False):
        """Pick the single strongest model to act as the escalation advisor.

        Free-first and safe by construction: when `allow_paid` is False any
        paid/credit/frontier route is excluded, and if *no* free model exists
        this returns None rather than silently falling back to a paid one — the
        caller then simply skips escalation. `settings.advisor_model` (substring)
        is honoured when it matches an allowed candidate.
        """
        ex = set(exclude)
        pool = [m for m in self._models if m.id not in ex and self.available(m.id)]
        if not pool:
            pool = [m for m in self._models if m.id not in ex] or list(self._models)
        if not allow_paid:
            free_pool = [m for m in pool if not _is_paid_route(m)]
            if not free_pool:
                return None  # no free advisor available -> never use paid silently
            pool = free_pool
        if not pool:
            return None
        ranked = sorted(pool, key=lambda m: self.score(m, ROLE_REASONING), reverse=True)
        want = (self.s.advisor_model or "").strip().lower()
        if want:
            for m in ranked:
                if want in (m.upstream_id or m.id).lower():
                    return m
        return ranked[0]
