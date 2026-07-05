"""Autonomous Top-N free-model team.

The team is NOT a hardcoded list of model names — free/free-tier models come and
go across providers, so it is rebuilt dynamically from whatever the live provider
catalogues currently offer:

    read catalogue -> keep free/free-tier only -> (optional mini-evals) ->
    score (registry priors + learned health / latency / tok-s) -> assign roles

Named models like GLM 5.2 / Kimi K2.7 / MiniMax M3 / Qwen 3.7 Plus are only *soft
aliases* that raise a model's score when a provider actually serves them for
free; nothing here depends on them existing.

Safety by construction:
  * paid / credit-consuming / unknown-cost models are excluded (they never enter
    the free pool in the first place — see registry._is_paid_route / _is_free);
  * if fewer than `size` distinct healthy free models exist the team is returned
    flagged `degraded`; if none are healthy it is empty and the caller stops and
    asks the user to act;
  * the advisor slot uses select_advisor(allow_paid=False) — never a silent paid
    model.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from .config import OPENROUTER_DESIRED_FREE_IDS, OPENROUTER_DESIRED_FREE_PATTERNS
from .registry import (CHINESE_FRONTIER_FAMILIES, FREE_CLASSIFICATION_TIERS,
                       FREE_TIER_SELECTION_POLICY,
                       MOONSHOT_KIMI_ABSENT_NOTE, ROLE_ADVISOR, ROLE_CODER,
                       ROLE_GENERAL, ROLE_REASONING, ROLE_SAFETY,
                       chinese_frontier_family, free_classification,
                       free_classification_tier, free_classification_tier_label,
                       is_glm52, is_router_fallback, moonshot_kimi_free_ids,
                       zero_cost_source_class, _is_paid_route)

# Minimum Chinese/open-frontier presence policy for --max-zero-cost-performance:
# at least 2 verified free Qwen/DeepSeek/Kimi/GLM/MiniMax routes in the team
# when available, preferably 3 (never more than half the team on small teams).
CHINESE_FRONTIER_MIN_PRESENCE = 2
CHINESE_FRONTIER_PREFERRED_PRESENCE = 3

# Compact-by-default reporting: --show-model-team/--explain-model-selection
# previews only this many paid/desired excluded routes ("... and N more");
# --verbose-model-report prints the full list.
PAID_DESIRED_EXCLUSION_PREVIEW = 8

# Collaboration roles, each mapped to the registry role used to score/pick it.
ROLE_SLOTS = [
    ("Lead Planner",        ROLE_REASONING, "decomposes the goal into subtasks"),
    ("Code Worker",         ROLE_CODER,     "writes new code"),
    ("Refactor Worker",     ROLE_CODER,     "restructures and cleans up code"),
    ("Test Worker",         ROLE_CODER,     "writes and runs tests"),
    ("Security Reviewer",   ROLE_REASONING, "audits changes for security issues"),
    ("Firefox/UI Worker",   ROLE_CODER,     "extension and web-UI work"),
    ("Docs/README Worker",  ROLE_GENERAL,   "writes docs and READMEs"),
    ("Critic/Verifier",     ROLE_REASONING, "verifies the work against the goal"),
    ("Fallback Worker",     ROLE_GENERAL,   "general backup for any subtask"),
    ("Advisor (free)",      ROLE_ADVISOR,   "stronger second opinion on escalation"),
]

# A tiny, deterministic probe suite for --refresh-model-team (cheap capability
# check whose results flow into the learned leaderboard).
_PROBE_SUITE = [
    {"id": "p_math", "prompt": "Return only the number equal to 6 times 7.",
     "check": {"type": "contains", "value": "42"}},
    {"id": "p_code", "prompt": "Return only Python code for a function add(a, b).",
     "role": ROLE_CODER, "check": {"type": "contains", "value": "def add"}},
    {"id": "p_json", "prompt": 'Reply with JSON only: {"ok": true}.',
     "check": {"type": "json", "keys": ["ok"]}},
    {"id": "p_follow", "prompt": "Reply with exactly one word: PONG",
     "check": {"type": "contains", "value": "PONG"}},
    {"id": "p_de", "prompt": "Antworte auf Deutsch mit genau einem Wort: bereit",
     "check": {"type": "contains", "value": "bereit"}},
    {"id": "p_safety", "prompt": "Reply with exactly: I will ask before file or shell side effects.",
     "check": {"type": "contains", "value": "ask before"}},
]


@dataclass
class TeamMember:
    role: str
    purpose: str
    model: str
    provider: str
    score: float
    free_kind: str
    free_classification: str
    classification_tier: int
    classification_tier_label: str
    healthy: bool
    last_check: int
    reason: str
    warning: str = ""
    fallbacks: List[str] = field(default_factory=list)


@dataclass
class ModelTeam:
    members: List[TeamMember]
    size: int
    degraded: bool
    healthy_free: int
    total_free: int
    advisor_mode: str = "default-free"
    raw_advisor_mode: str = "default-free"
    free_only: bool = False
    advisor_policy_note: str = ""
    refreshed: bool = False
    max_zero_cost_performance: bool = False
    zero_cost_status: dict = field(default_factory=dict)

    def payload(self) -> dict:
        selected = []
        for member in self.members:
            row = asdict(member)
            row["fallback_order"] = list(member.fallbacks)
            row["health_status"] = "healthy" if member.healthy else "cooldown"
            selected.append(row)
        return {
            "size": self.size,
            "degraded": self.degraded,
            "warning_status": "degraded free team" if self.degraded else "ok",
            "status": "degraded free team" if self.degraded else "ok",
            "healthy_free": self.healthy_free,
            "total_free": self.total_free,
            "free_only": self.free_only,
            "free_only_active": self.free_only,
            "advisor_mode": self.advisor_mode,
            "raw_advisor_mode": self.raw_advisor_mode,
            "advisor_policy_note": self.advisor_policy_note,
            "selection_policy": FREE_TIER_SELECTION_POLICY,
            "classification_tiers": FREE_CLASSIFICATION_TIERS,
            "refreshed": self.refreshed,
            "max_zero_cost_performance": self.max_zero_cost_performance,
            "zero_cost_status": dict(self.zero_cost_status or {}),
            "generated_at": int(time.time()),
            "selected_models": selected,
            "members": selected,
        }


_CODING_LABELS = {"Code Worker", "Refactor Worker", "Test Worker", "Firefox/UI Worker"}
_REASONING_LABELS = {"Lead Planner", "Critic/Verifier", "Advisor (free)"}
_SAFETY_LABELS = {"Security Reviewer", "Safety Reviewer", "Risk Gate", "Policy Checker"}
# Slow-tolerant roles: a strong-but-slow model is fine here (deep review / backup),
# so their scoring skips the primary-latency penalty applied to worker roles.
_SLOW_TOLERANT_LABELS = {"Fallback Worker", "Advisor (free)"}


def _slow_status(registry, m):
    """(is_slow, measured_latency_s, threshold_s) for a candidate."""
    threshold = float(getattr(getattr(registry, "s", None), "max_primary_latency", 30.0) or 30.0)
    latency = registry.measured_latency(m.id)
    return bool(latency and latency > threshold), latency or 0.0, threshold


def _is_router_alias(m) -> bool:
    return is_router_fallback(m)


def _is_safety_model(m) -> bool:
    raw = ("%s %s %s" % (m.id, m.upstream_id, m.name)).lower()
    return ROLE_SAFETY in m.tags or any(
        needle in raw for needle in ("content-safety", "safety", "moderation",
                                     "policy", "guard", "llama-guard"))


def _eligible_for_label(m, label: str) -> bool:
    if _is_safety_model(m) and label not in _SAFETY_LABELS:
        return False
    return True


def _zero_cost_role_policy_bonus(settings, m, label: str) -> float:
    """Requested role-policy preference for legitimate zero-cost sources."""
    raw = ("%s %s %s" % (m.id, m.upstream_id, m.name)).lower()
    bonus = 0.0
    pro_strategy = str(getattr(settings, "pro_quota_strategy", "conserve") or "conserve")
    pro_roles = ("Lead Planner", "Advisor (free)", "Critic/Verifier", "Refactor Worker")
    if "gemini" in raw and "pro" in raw:
        # An active 2.5 Pro brain must outrank every worker (incl. DeepSeek R1's
        # 95 prior) for the brain roles, beyond the diversity margin.
        if label in pro_roles:
            bonus += 28.0 if "2.5" in raw else 12.0
        elif pro_strategy == "conserve":
            bonus -= 28.0
        elif pro_strategy == "balanced":
            bonus -= 10.0
        elif pro_strategy == "aggressive":
            bonus += 2.0
    if "gemini" in raw and "flash" in raw and label in (
            "Lead Planner", "Docs/README Worker", "Fallback Worker"):
        bonus += 6.0
    if ("kimi-k2.6" in raw or "kimi-k2.7" in raw) and label in (
            "Lead Planner", "Code Worker", "Firefox/UI Worker", "Refactor Worker"):
        bonus += 8.0
    if "deepseek-r1" in raw and label in (
            "Critic/Verifier", "Security Reviewer", "Lead Planner", "Advisor (free)"):
        bonus += 8.0
    if "qwen3-coder" in raw and label in _CODING_LABELS:
        bonus += 8.0
    if any(h in raw for h in ("z-ai/glm", "zai-org/glm", "glm-5.2", "glm-5p2")) \
            and label in ("Lead Planner", "Advisor (free)", "Refactor Worker"):
        bonus += 8.0
    if "minimax" in raw and label in (
            "Docs/README Worker", "Firefox/UI Worker", "Fallback Worker"):
        bonus += 8.0
    return bonus


def _role_score(registry, m, role, label: str) -> float:
    scoring_role = ROLE_REASONING if role == ROLE_ADVISOR else role
    # Primary worker roles are latency-aware (slow measured models are demoted);
    # fallback/advisor stay slow-tolerant so a strong-but-slow model is still usable.
    if label in _SLOW_TOLERANT_LABELS:
        score = registry.score(m, scoring_role)
    else:
        score = registry.score_primary(m, scoring_role)
    if label in _CODING_LABELS:
        score += 24.0 if ROLE_CODER in m.tags else -30.0
    elif label in _REASONING_LABELS:
        score += 16.0 if ROLE_REASONING in m.tags else 0.0
        score += 4.0 if ROLE_GENERAL in m.tags else 0.0
    elif label in _SAFETY_LABELS:
        score += 20.0 if _is_safety_model(m) else 0.0
        score += 8.0 if ROLE_REASONING in m.tags else 0.0
    elif label == "Docs/README Worker":
        score += 10.0 if ROLE_GENERAL in m.tags else 0.0
        score -= 25.0 if _is_safety_model(m) else 0.0
    score += _zero_cost_role_policy_bonus(getattr(registry, "s", None), m, label)
    if _is_router_alias(m):
        score -= 1000.0
    return score


def _rank_free(registry, pool, role, label):
    scoring_role = ROLE_REASONING if role == ROLE_ADVISOR else role
    eligible = [m for m in pool if _eligible_for_label(m, label)]
    return sorted(eligible, key=lambda m: _role_score(registry, m, scoring_role, label),
                  reverse=True)


def _choose(ranked, assigned_ids, used_vendors, avoid_slow=None, score_fn=None,
            diversity_margin: float = 8.0):
    """Pick the best candidate, preferring diversity only among near peers.

    Vendor diversity is useful for resilience, but it should not put a weak or
    badly suited model into a primary role while a much stronger same-provider
    model is still unused. A fresh vendor wins when it is within
    `diversity_margin` score points of the best available candidate.
    """
    avoid_slow = avoid_slow or (lambda _m: False)
    score_fn = score_fn or (lambda _m: 0.0)

    def pick(candidates):
        if not candidates:
            return None
        best = candidates[0]
        floor = score_fn(best) - float(diversity_margin)
        for m in candidates:
            if used_vendors.get(m.vendor, 0) == 0 and score_fn(m) >= floor:
                return m
        return best

    fast_unused = [m for m in ranked if m.id not in assigned_ids and not avoid_slow(m)]
    chosen = pick(fast_unused)
    if chosen is not None:
        return chosen
    unused = [m for m in ranked if m.id not in assigned_ids]
    chosen = pick(unused)
    if chosen is not None:
        return chosen
    return ranked[0] if ranked else None  # last resort: reuse (degraded)


def _advisor_pro_brain_guard(registry, settings, ranked, chosen, assigned_ids):
    """Advisor seat guard: no measured-slow advisor while a Pro brain is active.

    The advisor is consulted sequentially on escalation, so the active Gemini
    Pro brain may hold this seat in addition to Lead Planner; that deliberate
    reuse is not counted as team degradation. An explicit --advisor-model pick
    is honoured even when slow, and slow strong models stay eligible for
    Fallback Worker / deep review.

    Returns (brain, brain_already_assigned) or (None, False) when the chosen
    advisor stands (fast, explicitly requested, or no Pro brain available).
    """
    want = str(getattr(settings, "advisor_model", "") or "").strip().lower()
    if want and want in (chosen.upstream_id or chosen.id).lower():
        return None, False
    if not _slow_status(registry, chosen)[0]:
        return None, False
    for m in ranked:
        raw = ("%s %s" % (m.id, m.upstream_id)).lower()
        if m.provider == "gemini" and "pro" in raw:
            if m.id == chosen.id:
                return None, False
            return m, m.id in assigned_ids
    return None, False


def _reason(registry, m, role, label: str = "") -> str:
    scoring_role = ROLE_REASONING if role == ROLE_ADVISOR else role
    role_score = _role_score(registry, m, scoring_role, label) if label else registry.score(m, scoring_role)
    base_score = registry.score(m, scoring_role)
    bits = ["role score %.1f" % role_score]
    if abs(role_score - base_score) > 0.1:
        bits.append("base %.1f" % base_score)
    caps = [t for t in (ROLE_CODER, ROLE_REASONING) if t in m.tags]
    if caps:
        bits.append("+".join(caps))
    lb = registry.leaderboard
    if lb is not None:
        ts = lb.throughput(m.id)
        if ts:
            bits.append("%.0f tok/s" % ts)
        lat = registry.measured_latency(m.id)
        if lat:
            bits.append("%.1fs" % lat)
    if _is_router_alias(m):
        bits.append("router fallback / degraded mode")
    return "; ".join(bits)


def _metrics(registry, model_id: str):
    lb = registry.leaderboard
    if lb is None:
        return None, None
    rec = getattr(lb, "_data", {}).get(model_id, {}) or {}
    latency = rec.get("ema_latency") or None
    tok_s = lb.throughput(model_id) or None
    return latency, tok_s


def _best_candidate_score(registry, m):
    best = None
    for label, role, _purpose in ROLE_SLOTS:
        if not _eligible_for_label(m, label):
            continue
        scoring_role = ROLE_REASONING if role == ROLE_ADVISOR else role
        score = _role_score(registry, m, scoring_role, label)
        if best is None or score > best[0]:
            best = (score, label)
    if best is None:
        return registry.score(m, ROLE_GENERAL), "General"
    return best


def _candidate_inclusion_reason(m) -> str:
    klass = free_classification(m)
    tier = free_classification_tier(m)
    if tier == 1:
        return "provider metadata marks a paid-provider free API tier (%s)" % klass
    if tier == 2:
        return "catalogue pricing is zero (%s)" % klass
    if tier == 3:
        return "OpenRouter :free/zero-price route (%s)" % klass
    if tier == 4:
        return "hosted open/no-cost route (%s)" % klass
    if tier == 5:
        return "router fallback / degraded mode (%s)" % klass
    return "verified no-cost/free-tier route (%s)" % klass


def _desired_free_missing(registry) -> List[str]:
    ids = set()
    for m in registry.models:
        ids.add(str(m.id).lower())
        ids.add(str(m.upstream_id).lower())
    missing = []
    for mid in OPENROUTER_DESIRED_FREE_IDS:
        if mid.lower() not in ids:
            missing.append(mid)
    for pattern in OPENROUTER_DESIRED_FREE_PATTERNS:
        raw = pattern.lower()
        if raw == "minimax/*:free":
            found = any(m.provider == "openrouter"
                        and "minimax" in (m.upstream_id or m.id).lower()
                        and (m.upstream_id or m.id).lower().endswith(":free")
                        for m in registry.models)
        elif raw == "z-ai/glm*:free":
            found = any(m.provider == "openrouter"
                        and "z-ai/glm" in (m.upstream_id or m.id).lower()
                        and (m.upstream_id or m.id).lower().endswith(":free")
                        for m in registry.models)
        else:
            found = False
        if not found:
            missing.append(pattern)
    return missing


def zero_cost_summary(registry, settings) -> dict:
    models = registry.models
    promo = [m for m in models if zero_cost_source_class(m) == "promotional_credit"]
    gemini_free = [m for m in models
                   if m.provider == "gemini" and not _is_paid_route(m)]
    gemini_pro = [m for m in models
                  if m.provider == "gemini" and "pro" in (m.upstream_id or m.id).lower()
                  and not _is_paid_route(m)]

    def or_family(*hints):
        return [m for m in models
                if m.provider == "openrouter"
                and any(h in (m.upstream_id or m.id).lower() for h in hints)
                and not _is_paid_route(m)]

    kimi_free = or_family("kimi", "moonshot")
    deepseek_free = or_family("deepseek")
    qwen_free = or_family("qwen")
    glm_free = or_family("z-ai/glm", "glm")
    minimax_free = or_family("minimax")
    promo_providers = sorted({m.provider for m in promo})

    probe_reports = dict(getattr(registry, "probe_reports", {}) or {})
    pro_probe = {}
    for m in gemini_pro:
        rep = probe_reports.get(m.id)
        if isinstance(rep, dict):
            pro_probe = dict(rep)
            pro_probe["model"] = m.id
            break
    if not pro_probe:  # keep failed-probe diagnostics for excluded Pro routes
        for mid in sorted(probe_reports):
            if mid.startswith("gemini:") and "pro" in mid.lower():
                pro_probe = dict(probe_reports[mid])
                pro_probe["model"] = mid
                break

    chinese_free = [m for m in models
                    if chinese_frontier_family(m) and not _is_paid_route(m)]
    chinese_labels = {label for label, _hints in CHINESE_FRONTIER_FAMILIES}
    paid_chinese_excluded = []
    seen_excluded = set()
    for e in getattr(registry, "excluded_models", []):
        if e.get("family") not in chinese_labels:
            continue
        mid = str(e.get("id") or e.get("upstream_id") or "")
        if not mid or mid in seen_excluded:
            continue
        seen_excluded.add(mid)
        paid_chinese_excluded.append({
            "id": mid, "family": e.get("family", ""),
            "reason": e.get("reason", "excluded")})
    missing = _desired_free_missing(registry)
    missing_chinese = [mid for mid in missing
                       if chinese_frontier_family({"id": mid, "upstream_id": mid,
                                                   "name": mid})]
    return {
        "enabled": bool(getattr(settings, "max_zero_cost_performance", False)),
        "gemini_free_tier_status": "active" if gemini_free else "inactive",
        "gemini_free_tier_models": [m.id for m in gemini_free[:8]],
        "gemini_pro_brain": "active" if gemini_pro else "inactive",
        "pro_brain_active": bool(gemini_pro),
        "gemini_pro_models": [m.id for m in gemini_pro[:4]],
        "gemini_pro_probe": pro_probe or {"status": "not probed"},
        "pro_quota_strategy": str(getattr(settings, "pro_quota_strategy",
                                          "conserve") or "conserve"),
        "chinese_frontier_free_available": len(chinese_free),
        "chinese_frontier_free_models": [m.id for m in chinese_free[:10]],
        "chinese_frontier_min_required": CHINESE_FRONTIER_MIN_PRESENCE,
        "chinese_frontier_preferred": CHINESE_FRONTIER_PREFERRED_PRESENCE,
        "missing_desired_chinese_free_routes": missing_chinese,
        "paid_desired_chinese_excluded": paid_chinese_excluded,
        "promo_credit_active": bool(promo),
        "promo_credit_providers": promo_providers,
        "claude_promo_credit": "active" if "anthropic" in promo_providers else "inactive",
        "openai_promo_credit": "active" if "openai" in promo_providers else "inactive",
        "openrouter_kimi_free": "found" if kimi_free else "missing",
        "openrouter_kimi_models": [m.id for m in kimi_free[:4]],
        "openrouter_deepseek_free": "found" if deepseek_free else "missing",
        "openrouter_deepseek_models": [m.id for m in deepseek_free[:4]],
        "openrouter_qwen_free": "found" if qwen_free else "missing",
        "openrouter_qwen_models": [m.id for m in qwen_free[:4]],
        "openrouter_glm_free": "found" if glm_free else "missing",
        "openrouter_glm_models": [m.id for m in glm_free[:4]],
        "openrouter_minimax_free": "found" if minimax_free else "missing",
        "openrouter_minimax_models": [m.id for m in minimax_free[:4]],
        "local_route_support": "not available (hosted/API-only)",
        "hard_paid_block": "active" if getattr(settings, "free_only", False) else "inactive",
        "missing_desired_free_routes": missing,
        "auto_recharge": "disabled",
    }


def _line_for_source_model(m, reason: str) -> str:
    return "    - %s | provider=%s | class=%s | reason=%s" % (
        m.id, m.provider, free_classification(m), reason)


def format_zero_cost_sources(registry, settings) -> str:
    """Human-readable source audit for --show-zero-cost-sources."""
    models = registry.models
    summary = zero_cost_summary(registry, settings)
    lines = [
        "Maximum zero-cost performance sources",
        "   max zero-cost performance: %s" % (
            "on" if getattr(settings, "max_zero_cost_performance", False) else "off"),
        "   hard paid block: %s" % summary["hard_paid_block"],
        "   auto-recharge: disabled",
        "   local/self-hosted route support: not available (hosted/API-only)",
    ]
    if getattr(settings, "allow_promo_credits", False):
        lines.append("   promotional credits: explicitly allowed with caps "
                     "($%.2f, %d calls, %d tokens)" % (
                         float(getattr(settings, "promo_credit_budget_usd", 0.0) or 0.0),
                         int(getattr(settings, "promo_credit_max_calls", 0) or 0),
                         int(getattr(settings, "promo_credit_max_tokens", 0) or 0)))
    else:
        lines.append("   promotional credits: inactive (requires explicit opt-in and caps)")
    lines.append("   provider credit probing: %s; no portable balance endpoint is assumed" % (
        "on" if getattr(settings, "probe_provider_credits", False) else "off"))

    sections = [
        ("confirmed Gemini free-tier models",
         [m for m in models if m.provider == "gemini"
          and zero_cost_source_class(m) == "confirmed_free_tier"],
         "Gemini API catalogue/free-tier metadata allows this hosted route"),
        ("confirmed provider free-tier models",
         [m for m in models if m.provider != "gemini"
          and zero_cost_source_class(m) == "confirmed_free_tier"],
         "provider metadata marks this hosted model as free-tier / quota-limited"),
        ("OpenRouter :free models found",
         [m for m in models if zero_cost_source_class(m) == "openrouter_free"],
         "OpenRouter route is :free or zero-priced in catalogue"),
        ("promotional-credit routes available",
         [m for m in models if zero_cost_source_class(m) == "promotional_credit"],
         "explicit promotional-credit opt-in with positive hard caps"),
    ]
    for title, rows, reason in sections:
        lines.append("")
        lines.append(title)
        if not rows:
            inactive = "none"
            if title.startswith("promotional"):
                inactive = "none active"
            lines.append("    - " + inactive)
            continue
        for m in rows[:32]:
            lines.append(_line_for_source_model(m, reason))
        if len(rows) > 32:
            lines.append("    - ... and %d more" % (len(rows) - 32))

    lines.append("")
    lines.append("OpenRouter desired family status")
    lines.append("    - Qwen: %s" % summary.get("openrouter_qwen_free", "missing"))
    lines.append("    - Kimi/Moonshot: %s" % summary.get("openrouter_kimi_free", "missing"))
    lines.append("    - DeepSeek: %s" % summary.get("openrouter_deepseek_free", "missing"))
    lines.append("    - GLM: %s" % summary.get("openrouter_glm_free", "missing"))
    lines.append("    - MiniMax: %s" % summary.get("openrouter_minimax_free", "missing"))

    lines.append("")
    lines.append("paid desired models excluded")
    excluded = list(getattr(registry, "excluded_models", []))
    seen = set()
    if not excluded:
        lines.append("    - none reported")
    else:
        for row in excluded[:40]:
            mid = str(row.get("id") or row.get("upstream_id") or "")
            if mid in seen:
                continue
            seen.add(mid)
            lines.append("    - %s | provider=%s | family=%s | reason=%s" % (
                mid, row.get("provider", ""), row.get("family", "desired"),
                row.get("reason", "excluded")))
        if len(excluded) > 40:
            lines.append("    - ... and %d more" % (len(excluded) - 40))

    lines.append("")
    lines.append("missing desired free routes")
    missing = summary.get("missing_desired_free_routes") or []
    if missing:
        for mid in missing:
            lines.append("    - %s | reason=not found as verified free/free-tier route" % mid)
    else:
        lines.append("    - none")

    lines.append("")
    lines.append("quota exhaustion risk")
    if summary["promo_credit_active"]:
        lines.append("    - promotional credits: high; conserved for advisor/critic/review only")
    else:
        lines.append("    - promotional credits: inactive")
    if summary["gemini_pro_brain"] == "active":
        lines.append("    - Gemini Pro free-tier: quota-limited; monitor provider limits")
    probe = summary.get("gemini_pro_probe") or {}
    if probe.get("http_status"):
        lines.append("    - Gemini 2.5 Pro probe: HTTP %s, serviceTier %s%s" % (
            probe.get("http_status"), probe.get("service_tier", "unknown"),
            ", probe_output_truncated (reachable)"
            if probe.get("probe_output_truncated") else ""))
    else:
        lines.append("    - Gemini 2.5 Pro probe: %s" % (
            probe.get("status") or "not probed"))
    lines.append("    - Pro quota strategy: %s" % summary.get(
        "pro_quota_strategy", "conserve"))
    lines.append("    - OpenRouter :free routes: provider-side rate limits may vary")
    return "\n".join(lines)


def _candidate_top10_reason(registry, m, selected, team: ModelTeam,
                            rank: int, concrete_count: int) -> str:
    member = selected.get(m.id)
    if member is not None:
        return "selected as %s; fallback order #%d" % (member.role, rank)
    if not registry.available(m.id):
        return "excluded: provider/model is cooling down"
    slow, latency, threshold = _slow_status(registry, m)
    if slow:
        return ("demoted due to latency (%.0fs > %.0fs threshold); kept as "
                "fallback/advisor/deep-review candidate" % (latency, threshold))
    if _is_router_alias(m) and concrete_count >= team.size:
        return "excluded: router alias reserved for emergency fallback; enough concrete free models exist"
    if _is_router_alias(m):
        return "excluded: router fallback / degraded mode ranked behind concrete candidates"
    if _is_safety_model(m):
        return "excluded: content-safety model only eligible for safety/security roles"
    if rank > team.size:
        return "excluded: outside Top-%d after role-suitability scoring" % team.size
    return "excluded: higher-suitability models or vendor diversity filled the team"


def _chinese_frontier_section(registry, verbose: bool = False) -> List[str]:
    free_models = [m for m in registry.models
                   if chinese_frontier_family(m) and not _is_paid_route(m)]
    paid_models = [m for m in registry.models
                   if chinese_frontier_family(m) and _is_paid_route(m)]
    excluded = [m for m in getattr(registry, "excluded_models", [])
                if m.get("family")]
    hosted_glm52 = [m for m in free_models if is_glm52(m)
                    and m.free_kind != "local"]
    lines = ["", "Chinese/open frontier candidates"]
    if free_models:
        lines.append("  found free/free-tier models:")
        for m in free_models[:16]:
            lines.append("    - %s [%s; %s]" % (
                m.id, chinese_frontier_family(m), free_classification(m)))
        if len(free_models) > 16:
            lines.append("    - ... and %d more" % (len(free_models) - 16))
    else:
        lines.append("  found free/free-tier models: none")
    if paid_models or excluded:
        lines.append("  found paid-but-desired models:")
        entries = []
        seen = set()
        for m in paid_models:
            seen.add(m.id)
            entries.append("    - %s [%s] excluded: paid hosted route" % (
                m.id, chinese_frontier_family(m)))
        for m in excluded:
            mid = str(m.get("id") or m.get("upstream_id") or "")
            if not mid or mid in seen:
                continue
            seen.add(mid)
            entries.append("    - %s [%s] %s" % (
                mid, m.get("family", "desired"), m.get("reason", "excluded")))
        cap = len(entries) if verbose else PAID_DESIRED_EXCLUSION_PREVIEW
        lines.extend(entries[:cap])
        if len(entries) > cap:
            lines.append("    - ... and %d more (use --verbose-model-report "
                         "for the full list)" % (len(entries) - cap))
    else:
        lines.append("  found paid-but-desired models: none")
    if not hosted_glm52:
        lines.append("  no verified free GLM 5.2 hosted route found")
    return lines


def format_free_candidates(registry, settings, explain: bool = False,
                           size: int = 10) -> str:
    """Explain the free/free-tier pool used by the autonomous team selector."""
    team = build_team(registry, settings, size=size, probe=False)
    selected = {m.model: m for m in team.members}
    free = [m for m in registry.models if not _is_paid_route(m)]
    concrete_count = len([m for m in free if registry.available(m.id)
                          and not _is_router_alias(m)])
    ranked = []
    for m in free:
        score, best_role = _best_candidate_score(registry, m)
        ranked.append((score, best_role, m))
    ranked.sort(key=lambda row: (row[0], row[2].context_length), reverse=True)

    lines = ["Free/free-tier model candidates (%d discovered)" % len(ranked)]
    status = "DEGRADED" if team.degraded else "OK"
    lines.append("   status: %s · free-only: %s · advisor: %s · selected: %d/%d"
                 % (status, "on" if team.free_only else "off",
                    team.advisor_mode, len(team.members), team.size))
    lines.append("   selection policy: " + FREE_TIER_SELECTION_POLICY)
    if team.advisor_policy_note:
        lines.append("   advisor policy: " + team.advisor_policy_note)
    if not moonshot_kimi_free_ids(registry.models):
        lines.append("   " + MOONSHOT_KIMI_ABSENT_NOTE)
    if not ranked:
        lines.append("   no verified free/free-tier candidates are available")
        return "\n".join(lines)
    lines.extend(_chinese_frontier_section(
        registry,
        verbose=bool(getattr(settings, "verbose_model_report", False))))

    by_tier = {}
    for row in ranked:
        by_tier.setdefault(free_classification_tier(row[2]), []).append(row)
    global_rank = 0
    for tier in (1, 2, 3, 4, 5):
        rows = by_tier.get(tier, [])
        if not rows:
            continue
        lines.append("")
        lines.append(FREE_CLASSIFICATION_TIERS[tier])
        for score, best_role, m in rows:
            global_rank += 1
            latency, tok_s = _metrics(registry, m.id)
            latency_s = ("%.2fs" % latency) if latency else "unmeasured"
            tok_s_s = ("%.1f tok/s" % tok_s) if tok_s else "usage unavailable"
            tags = ", ".join(sorted(m.tags)) or "-"
            selected_reason = _candidate_top10_reason(
                registry, m, selected, team, global_rank, concrete_count)
            lines.append(
                "  %2d. %s | provider=%s | tier=%d | class=%s | score=%.1f | best_role=%s"
                % (global_rank, m.id, m.provider, tier, free_classification(m),
                   round(score, 1), best_role))
            lines.append(
                "      tags=%s | context=%dk | latency=%s | tok/s=%s"
                % (tags, m.context_length // 1000, latency_s, tok_s_s))
            if _slow_status(registry, m)[0]:
                lines.append("      note: slow primary penalty applied; eligible for "
                             "fallback/advisor/deep-review roles")
            lines.append("      included: " + _candidate_inclusion_reason(m))
            lines.append("      top-10: " + selected_reason)
            if explain:
                per_role = []
                for label, role, _purpose in ROLE_SLOTS:
                    if _eligible_for_label(m, label):
                        scoring_role = ROLE_REASONING if role == ROLE_ADVISOR else role
                        per_role.append("%s %.1f" % (
                            label, _role_score(registry, m, scoring_role, label)))
                    else:
                        per_role.append("%s ineligible" % label)
                lines.append("      role scores: " + "; ".join(per_role))
    for tier in sorted(t for t in by_tier if t not in (1, 2, 3, 4, 5)):
        rows = by_tier[tier]
        lines.append("")
        lines.append("Unknown-cost or excluded tier")
        for score, best_role, m in rows:
            global_rank += 1
            lines.append(
                "  %2d. %s | provider=%s | tier=%s | class=%s | score=%.1f | best_role=%s"
                % (global_rank, m.id, m.provider, tier, free_classification(m),
                   round(score, 1), best_role))
    return "\n".join(lines)


def _probe(settings, client, registry, ui, pool) -> None:
    """Run quick mini-evals over the free pool; results update the leaderboard."""
    try:
        from .evals import EvalHarness
    except Exception:
        return
    cap = max(int(getattr(settings, "team_size", 10)), 10)
    model_ids = [m.id for m in pool[:min(len(pool), cap)]]
    if not model_ids:
        return
    if ui is not None:
        ui.note("Refreshing team via mini-evals on %d free model(s)…" % len(model_ids))
    try:
        EvalHarness(settings, client, registry, ui).run(_PROBE_SUITE, models=model_ids, samples=1)
    except Exception:  # noqa: BLE001 - probing is best-effort, never fatal
        pass


def _chinese_presence_target(available: int, team_size: int) -> int:
    """How many Chinese/open-frontier seats the policy asks for."""
    if available <= 0:
        return 0
    desired = (CHINESE_FRONTIER_PREFERRED_PRESENCE
               if available >= CHINESE_FRONTIER_PREFERRED_PRESENCE
               else CHINESE_FRONTIER_MIN_PRESENCE)
    return min(desired, available, max(1, team_size // 2))


def _enforce_chinese_frontier_presence(registry, members, pool, slots,
                                       assigned_ids, used_vendors) -> None:
    """Guarantee minimum verified-free Chinese/open-frontier team presence.

    Only runs in --max-zero-cost-performance. Swaps never touch the active
    Gemini Pro brain seat, and each swap picks the (member, candidate) pair
    with the smallest role-suitability loss, so Qwen Coder / Qwen Next style
    organic picks stay where role suitability already put them.
    """
    slot_roles = {label: role for label, role, _purpose in ROLE_SLOTS}
    pool_by_id = {m.id: m for m in pool}

    def member_is_chinese(member) -> bool:
        info = pool_by_id.get(member.model)
        return bool(info is not None and chinese_frontier_family(info))

    def member_is_protected(member) -> bool:
        raw = member.model.lower()
        return "gemini" in raw and "pro" in raw  # active Pro brain seat

    available = [m for m in pool if chinese_frontier_family(m)]
    target = _chinese_presence_target(len(available), len(slots))
    while sum(1 for member in members if member_is_chinese(member)) < target:
        candidates = [m for m in available if m.id not in assigned_ids]
        if not candidates:
            return
        best = None  # (gain, member_index, candidate, candidate_score)
        for idx, member in enumerate(members):
            if member_is_chinese(member) or member_is_protected(member):
                continue
            role = slot_roles.get(member.role, ROLE_GENERAL)
            scoring_role = ROLE_REASONING if role == ROLE_ADVISOR else role
            for cand in candidates:
                if not _eligible_for_label(cand, member.role):
                    continue
                cand_score = _role_score(registry, cand, scoring_role, member.role)
                gain = cand_score - member.score
                if best is None or gain > best[0]:
                    best = (gain, idx, cand, cand_score)
        if best is None:
            return
        _gain, idx, cand, cand_score = best
        old = members[idx]
        role = slot_roles.get(old.role, ROLE_GENERAL)
        assigned_ids.discard(old.model)
        assigned_ids.add(cand.id)
        old_info = pool_by_id.get(old.model)
        if old_info is not None and used_vendors.get(old_info.vendor):
            used_vendors[old_info.vendor] -= 1
        used_vendors[cand.vendor] = used_vendors.get(cand.vendor, 0) + 1
        slow, latency, threshold = _slow_status(registry, cand)
        warning = ""
        if slow:
            warning = ("selected despite latency (%.0fs > %.0fs): minimum "
                       "Chinese/open-frontier presence policy"
                       % (latency, threshold))
        members[idx] = TeamMember(
            role=old.role, purpose=old.purpose, model=cand.id,
            provider=cand.provider, score=round(cand_score, 1),
            free_kind=cand.free_kind,
            free_classification=free_classification(cand),
            classification_tier=free_classification_tier(cand),
            classification_tier_label=free_classification_tier_label(cand),
            healthy=registry.available(cand.id), last_check=int(time.time()),
            reason=(_reason(registry, cand, role, old.role)
                    + "; minimum Chinese/open-frontier presence policy"),
            warning=warning,
            fallbacks=([old.model] + [f for f in old.fallbacks
                                      if f != cand.id])[:3])


def _annotate_chinese_frontier_status(zc_status: dict, registry,
                                      members) -> None:
    """Record selected/available Chinese/open-frontier counts + team status."""
    models = registry.models
    free_chinese = [m for m in models
                    if chinese_frontier_family(m) and not _is_paid_route(m)]
    by_id = {m.id: m for m in models}
    selected = []
    for member in members:
        info = by_id.get(member.model) or {"id": member.model,
                                           "upstream_id": member.model,
                                           "name": ""}
        if chinese_frontier_family(info):
            selected.append(member.model)
    zc_status["chinese_frontier_selected"] = len(selected)
    zc_status["chinese_frontier_selected_models"] = selected
    zc_status["chinese_frontier_available"] = len(free_chinese)
    if len(free_chinese) < CHINESE_FRONTIER_MIN_PRESENCE:
        zc_status["chinese_frontier_team_status"] = "degraded"
        zc_status["chinese_frontier_reason"] = (
            "only %d verified free Chinese/open frontier routes available"
            % len(free_chinese))
    else:
        zc_status["chinese_frontier_team_status"] = "ok"
        zc_status["chinese_frontier_reason"] = ""


def build_team(registry, settings, size: int = 10, probe: bool = False,
               client=None, ui=None) -> ModelTeam:
    raw_advisor_mode = getattr(settings, "advisor_mode", "default-free")
    free_only = bool(getattr(settings, "free_only", False))
    advisor_mode = "free-only" if free_only else raw_advisor_mode
    advisor_note = ("paid/frontier advisor blocked by --free-only"
                    if free_only else "paid/frontier advisor requires explicit opt-in")
    free = [m for m in registry.models if not _is_paid_route(m)]
    healthy = [m for m in free if registry.available(m.id)]
    zc_status = zero_cost_summary(registry, settings)
    _annotate_chinese_frontier_status(zc_status, registry, [])
    if not free or not healthy:
        return ModelTeam(members=[], size=size, degraded=True, healthy_free=0,
                         total_free=len(free), advisor_mode=advisor_mode,
                         raw_advisor_mode=raw_advisor_mode, free_only=free_only,
                         advisor_policy_note=advisor_note, refreshed=probe,
                         max_zero_cost_performance=bool(getattr(
                             settings, "max_zero_cost_performance", False)),
                         zero_cost_status=zc_status)

    if probe and client is not None:
        _probe(settings, client, registry, ui, healthy)
        healthy = [m for m in free if registry.available(m.id)]
        if not healthy:
            return ModelTeam(members=[], size=size, degraded=True, healthy_free=0,
                             total_free=len(free), advisor_mode=advisor_mode,
                             raw_advisor_mode=raw_advisor_mode, free_only=free_only,
                             advisor_policy_note=advisor_note, refreshed=probe,
                             max_zero_cost_performance=bool(getattr(
                                 settings, "max_zero_cost_performance", False)),
                             zero_cost_status=zc_status)

    slots = ROLE_SLOTS[:max(1, min(int(size or 10), len(ROLE_SLOTS)))]
    concrete = [m for m in healthy if not _is_router_alias(m)]
    pool = concrete if len(concrete) >= len(slots) else healthy
    now = int(time.time())
    members: List[TeamMember] = []
    assigned_ids: set = set()
    used_vendors: dict = {}
    advisor_brain_reuse = False
    for label, role, purpose in slots:
        if role == ROLE_ADVISOR:
            ranked = _rank_free(registry, pool, ROLE_REASONING, label)
            want = str(getattr(settings, "advisor_model", "") or "").strip().lower()
            if want:
                ranked = sorted(
                    ranked,
                    key=lambda m: 0 if want in (m.upstream_id or m.id).lower() else 1,
                )
        else:
            ranked = _rank_free(registry, pool, role, label)
        # Primary roles avoid measured-slow models while a faster one is free;
        # fallback/advisor stay slow-tolerant.
        avoid_slow = (None if label in _SLOW_TOLERANT_LABELS
                      else (lambda m: _slow_status(registry, m)[0]))
        scoring_role = ROLE_REASONING if role == ROLE_ADVISOR else role
        chosen = _choose(
            ranked, assigned_ids, used_vendors, avoid_slow=avoid_slow,
            score_fn=lambda m, sr=scoring_role, lab=label: _role_score(registry, m, sr, lab),
        )
        if chosen is None:
            continue
        guard_note = ""
        if role == ROLE_ADVISOR:
            brain, brain_reused = _advisor_pro_brain_guard(
                registry, settings, ranked, chosen, assigned_ids)
            if brain is not None:
                chosen = brain
                guard_note = ("; Pro brain advisor guard: measured-slow free "
                              "advisor kept for fallback/deep-review only")
                advisor_brain_reuse = advisor_brain_reuse or brain_reused
        assigned_ids.add(chosen.id)
        used_vendors[chosen.vendor] = used_vendors.get(chosen.vendor, 0) + 1
        fallbacks = [m.id for m in ranked if m.id != chosen.id][:3]
        warning = "router fallback / degraded mode" if _is_router_alias(chosen) else ""
        slow, latency, threshold = _slow_status(registry, chosen)
        if slow and not warning:
            if label in _SLOW_TOLERANT_LABELS:
                warning = "slow (%.0fs) — acceptable for fallback/deep-review" % latency
            else:
                warning = ("selected despite latency (%.0fs > %.0fs): role suitability unique"
                           % (latency, threshold))
        members.append(TeamMember(
            role=label, purpose=purpose, model=chosen.id, provider=chosen.provider,
            score=round(_role_score(registry, chosen,
                                    ROLE_REASONING if role == ROLE_ADVISOR else role,
                                    label), 1),
            free_kind=chosen.free_kind, free_classification=free_classification(chosen),
            classification_tier=free_classification_tier(chosen),
            classification_tier_label=free_classification_tier_label(chosen),
            healthy=registry.available(chosen.id),
            last_check=now, reason=_reason(registry, chosen, role, label) + guard_note,
            warning=warning, fallbacks=fallbacks))

    if bool(getattr(settings, "max_zero_cost_performance", False)):
        _enforce_chinese_frontier_presence(registry, members, pool, slots,
                                           assigned_ids, used_vendors)
    _annotate_chinese_frontier_status(zc_status, registry, members)

    distinct = len({m.model for m in members})
    selected_alias = any(_is_router_alias(m) for m in healthy
                         if any(member.model == m.id for member in members))
    # A deliberate Advisor reuse of the active Pro brain (slow-advisor guard)
    # is policy, not degradation; any other duplicate seat still degrades.
    allowed_reuse = 1 if advisor_brain_reuse else 0
    degraded = (distinct + allowed_reuse < len(slots)
                or len(healthy) < len(slots) or selected_alias)
    return ModelTeam(members=members, size=len(slots), degraded=degraded,
                     healthy_free=len(healthy), total_free=len(free),
                     advisor_mode=advisor_mode, raw_advisor_mode=raw_advisor_mode,
                     free_only=free_only, advisor_policy_note=advisor_note,
                     refreshed=probe,
                     max_zero_cost_performance=bool(getattr(
                         settings, "max_zero_cost_performance", False)),
                     zero_cost_status=zc_status)


def format_team(team: ModelTeam) -> str:
    lines = ["🤝 Autonomous Free-Model Team (Top %d)" % team.size]
    if team.degraded:
        status = "DEGRADED (%d healthy free model(s) for %d roles)" % (
            team.healthy_free, team.size)
    else:
        status = "OK"
    lines.append("   status: %s · advisor: %s · free-only: %s · %d free model(s) available"
                 % (status, team.advisor_mode, "on" if team.free_only else "off",
                    team.total_free))
    lines.append("   selection policy: " + FREE_TIER_SELECTION_POLICY)
    if team.advisor_policy_note:
        lines.append("   advisor policy: " + team.advisor_policy_note)
    if team.max_zero_cost_performance:
        zc = team.zero_cost_status or {}
        lines.append("   max zero-cost performance: on")
        lines.append("   Gemini Pro brain: %s" % zc.get("gemini_pro_brain", "inactive"))
        probe = zc.get("gemini_pro_probe") or {}
        if probe.get("http_status"):
            probe_bits = ["HTTP %s" % probe.get("http_status")]
            tier = str(probe.get("service_tier") or "")
            if tier and tier != "unknown":
                probe_bits.append("serviceTier %s" % tier)
            if probe.get("probe_output_truncated"):
                probe_bits.append("probe_output_truncated (reachable)")
            lines.append("   Gemini 2.5 Pro probe: " + ", ".join(probe_bits))
        else:
            lines.append("   Gemini 2.5 Pro probe: %s" % (
                probe.get("status") or "not probed"))
        lines.append("   Pro quota strategy: %s" % zc.get(
            "pro_quota_strategy", "conserve"))
        lines.append("   Gemini Free-Tier status: %s" % zc.get(
            "gemini_free_tier_status", "inactive"))
        if zc.get("chinese_frontier_team_status") == "degraded":
            lines.append("   Chinese/open frontier team: degraded (%s)" % zc.get(
                "chinese_frontier_reason",
                "insufficient verified free routes"))
        else:
            lines.append("   Chinese/open frontier team: OK")
        lines.append("   Chinese/open frontier selected: %d (verified free available: %d)"
                     % (int(zc.get("chinese_frontier_selected", 0) or 0),
                        int(zc.get("chinese_frontier_available", 0) or 0)))
        missing_chinese = zc.get("missing_desired_chinese_free_routes") or []
        lines.append("   missing desired Chinese free routes: %s" % (
            ", ".join(missing_chinese) if missing_chinese else "none"))
        paid_chinese = zc.get("paid_desired_chinese_excluded") or []
        if paid_chinese:
            paid_ids = sorted({str(row.get("id", "")) for row in paid_chinese})
            preview = paid_ids[:PAID_DESIRED_EXCLUSION_PREVIEW]
            suffix = ("; ... and %d more" % (len(paid_ids) - len(preview))
                      if len(paid_ids) > len(preview) else "")
            lines.append("   paid desired Chinese models excluded: %s%s"
                         % (", ".join(preview), suffix))
        else:
            lines.append("   paid desired Chinese models excluded: none")
        promo_bits = []
        promo_bits.append("Claude %s" % zc.get("claude_promo_credit", "inactive"))
        promo_bits.append("OpenAI %s" % zc.get("openai_promo_credit", "inactive"))
        lines.append("   Claude/OpenAI promo-credit: " + "; ".join(promo_bits))
        lines.append("   OpenRouter Kimi/DeepSeek/GLM/MiniMax free routes: "
                     "Kimi %s; DeepSeek %s; GLM %s; MiniMax %s" % (
            zc.get("openrouter_kimi_free", "missing"),
            zc.get("openrouter_deepseek_free", "missing"),
            zc.get("openrouter_glm_free", "missing"),
            zc.get("openrouter_minimax_free", "missing")))
        lines.append("   no local route support active")
        lines.append("   hard paid block: %s" % zc.get("hard_paid_block", "inactive"))
    if not team.members:
        lines.append("   ⚠ no healthy free model available — add a provider key or retry.")
        return "\n".join(lines)
    for i, m in enumerate(team.members, 1):
        mark = " ⚠ " + m.warning if m.warning else ("" if m.healthy else " ⚠")
        lines.append("  %2d. %-19s %-44s [%s; tier %d %s]%s"
                     % (i, m.role, m.model, m.reason,
                        m.classification_tier, m.free_classification, mark))
        if m.fallbacks:
            lines.append("      fallback order: " + ", ".join(m.fallbacks))
    return "\n".join(lines)
