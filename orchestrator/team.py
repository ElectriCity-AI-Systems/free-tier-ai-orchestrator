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

from .registry import (FREE_CLASSIFICATION_TIERS, FREE_TIER_SELECTION_POLICY,
                       MOONSHOT_KIMI_ABSENT_NOTE, ROLE_ADVISOR, ROLE_CODER,
                       ROLE_GENERAL, ROLE_REASONING, ROLE_SAFETY,
                       free_classification, free_classification_tier,
                       free_classification_tier_label, is_router_fallback,
                       moonshot_kimi_free_ids, _is_paid_route)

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
    if _is_router_alias(m):
        score -= 1000.0
    return score


def _rank_free(registry, pool, role, label):
    scoring_role = ROLE_REASONING if role == ROLE_ADVISOR else role
    eligible = [m for m in pool if _eligible_for_label(m, label)]
    return sorted(eligible, key=lambda m: _role_score(registry, m, scoring_role, label),
                  reverse=True)


def _choose(ranked, assigned_ids, used_vendors, avoid_slow=None):
    """Pick the best candidate. Vendor diversity is preferred, but for primary
    roles it does NOT override latency: a measured-slow model is not put in a
    primary slot while a faster suitable model is still free (even if that means
    reusing a vendor). Slow models are then acceptable as a later fallback."""
    avoid_slow = avoid_slow or (lambda _m: False)
    for m in ranked:  # 1. unused, fresh vendor, fast
        if (m.id not in assigned_ids and used_vendors.get(m.vendor, 0) == 0
                and not avoid_slow(m)):
            return m
    for m in ranked:  # 2. unused + fast (reuse a vendor before demoting to a slow primary)
        if m.id not in assigned_ids and not avoid_slow(m):
            return m
    for m in ranked:  # 3. unused, fresh vendor (slow now acceptable)
        if m.id not in assigned_ids and used_vendors.get(m.vendor, 0) == 0:
            return m
    for m in ranked:  # 4. any unused
        if m.id not in assigned_ids:
            return m
    return ranked[0] if ranked else None  # last resort: reuse (degraded)


def _reason(registry, m, role) -> str:
    scoring_role = ROLE_REASONING if role == ROLE_ADVISOR else role
    bits = ["score %.1f" % registry.score(m, scoring_role)]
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
        return "local/open no-cost route (%s)" % klass
    if tier == 5:
        return "router fallback / degraded mode (%s)" % klass
    return "verified no-cost/free-tier route (%s)" % klass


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


def build_team(registry, settings, size: int = 10, probe: bool = False,
               client=None, ui=None) -> ModelTeam:
    raw_advisor_mode = getattr(settings, "advisor_mode", "default-free")
    free_only = bool(getattr(settings, "free_only", False))
    advisor_mode = "free-only" if free_only else raw_advisor_mode
    advisor_note = ("paid/frontier advisor blocked by --free-only"
                    if free_only else "paid/frontier advisor requires explicit opt-in")
    free = [m for m in registry.models if not _is_paid_route(m)]
    healthy = [m for m in free if registry.available(m.id)]
    if not free or not healthy:
        return ModelTeam(members=[], size=size, degraded=True, healthy_free=0,
                         total_free=len(free), advisor_mode=advisor_mode,
                         raw_advisor_mode=raw_advisor_mode, free_only=free_only,
                         advisor_policy_note=advisor_note, refreshed=probe)

    if probe and client is not None:
        _probe(settings, client, registry, ui, healthy)
        healthy = [m for m in free if registry.available(m.id)]
        if not healthy:
            return ModelTeam(members=[], size=size, degraded=True, healthy_free=0,
                             total_free=len(free), advisor_mode=advisor_mode,
                             raw_advisor_mode=raw_advisor_mode, free_only=free_only,
                             advisor_policy_note=advisor_note, refreshed=probe)

    slots = ROLE_SLOTS[:max(1, min(int(size or 10), len(ROLE_SLOTS)))]
    concrete = [m for m in healthy if not _is_router_alias(m)]
    pool = concrete if len(concrete) >= len(slots) else healthy
    now = int(time.time())
    members: List[TeamMember] = []
    assigned_ids: set = set()
    used_vendors: dict = {}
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
        chosen = _choose(ranked, assigned_ids, used_vendors, avoid_slow=avoid_slow)
        if chosen is None:
            continue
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
            last_check=now, reason=_reason(registry, chosen, role),
            warning=warning, fallbacks=fallbacks))

    distinct = len({m.model for m in members})
    selected_alias = any(_is_router_alias(m) for m in healthy
                         if any(member.model == m.id for member in members))
    degraded = (distinct < len(slots) or len(healthy) < len(slots)
                or selected_alias)
    return ModelTeam(members=members, size=len(slots), degraded=degraded,
                     healthy_free=len(healthy), total_free=len(free),
                     advisor_mode=advisor_mode, raw_advisor_mode=raw_advisor_mode,
                     free_only=free_only, advisor_policy_note=advisor_note,
                     refreshed=probe)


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
