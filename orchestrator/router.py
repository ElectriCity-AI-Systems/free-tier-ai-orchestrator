"""Model routing: pick the best healthy free model for a role and rotate on
failure. Shared by both the agent loop and the batch pipeline so the
"autonomous, safe model selection" logic lives in exactly one place.

Adds two efficiency wins:
  * a deterministic response cache that dedupes identical low-temperature calls
    (verifier/critic/judge), cutting free-tier requests, and
  * latency tracking that feeds the cross-session leaderboard so faster models
    bubble up over time.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import List, Optional, Tuple

from .client import (AuthError, BudgetExceeded, ModelUnavailable,
                     OpenRouterError, RateLimited, TransientError)
from .config import FRONTIER_REF_INPUT_USD, FRONTIER_REF_OUTPUT_USD, Settings
from .registry import ModelRegistry, _is_paid_route

# Distinct models to try for one logical call before giving up. Higher than it
# looks necessary on purpose: with several providers, a couple may be broken
# (bad key, 404s, throttling) and we want to fall through to the working ones.
MAX_MODEL_TRIES = 8


def _cache_key(messages: List[dict], temperature: float, max_tokens: int) -> str:
    blob = json.dumps([messages, round(temperature, 3), max_tokens],
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _estimate_tokens(messages: List[dict], text: str) -> Tuple[int, int]:
    """Rough chars/4 token estimate, used only when a provider omits usage."""
    prompt_chars = sum(len(str(m.get("content", ""))) for m in (messages or []))
    return max(1, prompt_chars // 4), max(1, len(text or "") // 4)


def _savings_usd(prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated cost the same tokens WOULD have cost on a frontier API.

    Best-effort only (see config.FRONTIER_REF_*); every figure derived from it
    is surfaced as "estimated".
    """
    return (int(prompt_tokens or 0) / 1_000_000.0 * FRONTIER_REF_INPUT_USD
            + int(completion_tokens or 0) / 1_000_000.0 * FRONTIER_REF_OUTPUT_USD)


class ModelRouter:
    def __init__(self, settings: Settings, client, registry: ModelRegistry):
        self.s = settings
        self.client = client
        self.registry = registry
        self.models_used: List[str] = []
        self.cache_hits = 0
        self._cache: "OrderedDict[str, Tuple[str, str]]" = OrderedDict()
        # --- lightweight in-memory call telemetry (tokens / cost / savings) ---
        self._tel_lock = threading.Lock()
        self.calls = 0
        self.free_calls = 0
        self.paid_calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.saved_usd = 0.0        # estimated, vs a frontier baseline (free calls only)
        self.advisor_consults = 0   # times an escalation advisor answered
        self.call_log: List[dict] = []

    # -- telemetry --------------------------------------------------------- #
    @staticmethod
    def _tokens_from(usage: dict, messages: List[dict], text: str) -> Tuple[int, int]:
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if prompt is None or completion is None:
            est_p, est_c = _estimate_tokens(messages, text)
            prompt = est_p if prompt is None else prompt
            completion = est_c if completion is None else completion
        return int(prompt), int(completion)

    def _account(self, prompt_tokens: int, completion_tokens: int, paid: bool,
                 model_id: str = "", latency: float = 0.0) -> None:
        info = None
        if model_id:
            for m in self.registry.models:
                if m.id == model_id:
                    info = m
                    break
        tok_s = (completion_tokens / latency) if latency > 0 and completion_tokens else 0.0
        saved = 0.0 if paid else _savings_usd(prompt_tokens, completion_tokens)
        with self._tel_lock:
            self.calls += 1
            self.tokens_in += int(prompt_tokens or 0)
            self.tokens_out += int(completion_tokens or 0)
            if paid:
                self.paid_calls += 1  # never counted as "saved"; no invented cost
            else:
                self.free_calls += 1
                self.saved_usd += saved
            self.call_log.append({
                "model": model_id,
                "provider": getattr(info, "provider", ""),
                "free_kind": getattr(info, "free_kind", "unknown"),
                "latency": round(float(latency or 0.0), 3),
                "tokens_in": int(prompt_tokens or 0),
                "tokens_out": int(completion_tokens or 0),
                "tok_s": round(tok_s, 2) if tok_s else None,
                "paid": bool(paid),
                "saved_usd_estimated": round(saved, 6),
            })
            if len(self.call_log) > 100:
                self.call_log = self.call_log[-100:]

    def telemetry(self) -> dict:
        """Aggregated, best-effort session telemetry for the UIs / /api/stats."""
        with self._tel_lock:
            return {
                "requests": self.client.request_count,
                "calls": self.calls,
                "free_calls": self.free_calls,
                "paid_calls": self.paid_calls,
                "cache_hits": self.cache_hits,
                "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out,
                "saved_usd": round(self.saved_usd, 4),
                "advisor_consults": self.advisor_consults,
                "models_used": sorted({m.replace("cache:", "") for m in self.models_used}),
                "recent_calls": list(self.call_log[-20:]),
            }

    # -- cache helpers ----------------------------------------------------- #
    def _cacheable(self, temperature: Optional[float]) -> bool:
        eff = self.s.temperature if temperature is None else temperature
        return self.s.use_cache and eff <= self.s.cache_temp_threshold

    def _cache_get(self, key: str):
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            self.cache_hits += 1
        return hit

    def _cache_put(self, key: str, value: Tuple[str, str]) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.s.cache_max_entries:
            self._cache.popitem(last=False)

    # -- main call --------------------------------------------------------- #
    def call(self, role: str, messages: List[dict],
             tried: Optional[set] = None,
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> Tuple[str, str]:
        """Return (text, model_id). Rotates models on rate-limit/error.

        Raises BudgetExceeded immediately (fatal); raises OpenRouterError only
        if every candidate fails. Provider-specific AuthError is treated as a
        hard candidate/vendor failure so one bad key cannot stall other providers.
        """
        cacheable = self._cacheable(temperature)
        key = None
        if cacheable:
            key = _cache_key(messages, self.s.temperature if temperature is None
                             else temperature, max_tokens or self.s.max_tokens)
            hit = self._cache_get(key)
            if hit is not None:
                return hit[0], "cache:" + hit[1]

        tried = set(tried or [])
        dead_vendors: set = set()  # provider/family groups that just failed
        errors: List[str] = []
        for _ in range(MAX_MODEL_TRIES):
            candidates = self.registry.select(role, n=1, exclude=tried,
                                              exclude_vendors=dead_vendors)
            if not candidates:
                break
            model = candidates[0]
            tried.add(model.id)
            started = time.monotonic()
            try:
                usage: dict = {}
                text = self.client.chat(model.id, messages, temperature, max_tokens,
                                        usage=usage)
                latency = time.monotonic() - started
                p_tok, c_tok = self._tokens_from(usage, messages, text)
                self.registry.reward(model.id, latency=latency, tokens=c_tok)
                self._account(p_tok, c_tok, _is_paid_route(model), model.id, latency)
                self.models_used.append(model.id)
                if key is not None:
                    self._cache_put(key, (text, model.id))
                return text, model.id
            except RateLimited as exc:
                self.registry.penalize(model.id, exc.retry_after, hard=True)
                dead_vendors.add(model.vendor)
                errors.append("%s: rate-limited" % model.id)
            except ModelUnavailable:
                # 404/400: this model is broken; bench it and skip its whole group.
                self.registry.penalize(model.id, hard=True)
                dead_vendors.add(model.vendor)
                errors.append("%s: unavailable" % model.id)
            except TransientError as exc:
                self.registry.penalize(model.id)
                dead_vendors.add(model.vendor)
                errors.append("%s: %s" % (model.id, str(exc)[:60]))
            except AuthError as exc:
                self.registry.penalize(model.id, hard=True)
                dead_vendors.add(model.vendor)
                errors.append("%s: auth failed: %s" % (model.id, str(exc)[:60]))
            except BudgetExceeded:
                raise
            except OpenRouterError as exc:
                self.registry.penalize(model.id)
                dead_vendors.add(model.vendor)
                errors.append("%s: %s" % (model.id, str(exc)[:60]))
        raise OpenRouterError("All candidate models failed for role '%s': %s"
                              % (role, "; ".join(errors[-MAX_MODEL_TRIES:])))

    def safe_call(self, model_id: str, messages: List[dict]) -> Optional[str]:
        """Best-effort single call (used inside ensembles); returns None on
        non-fatal failure, re-raises only fatal budget errors. Not cached -
        ensembles deliberately want diverse, independent answers."""
        started = time.monotonic()
        try:
            usage: dict = {}
            text = self.client.chat(model_id, messages, usage=usage)
            latency = time.monotonic() - started
            p_tok, c_tok = self._tokens_from(usage, messages, text)
            self.registry.reward(model_id, latency=latency, tokens=c_tok)
            self._account(p_tok, c_tok, paid=False, model_id=model_id, latency=latency)  # ensembles draw the free pool
            self.models_used.append(model_id)
            return text
        except RateLimited as exc:
            self.registry.penalize(model_id, exc.retry_after, hard=True)
        except AuthError:
            self.registry.penalize(model_id, hard=True)
        except BudgetExceeded:
            raise
        except OpenRouterError:
            self.registry.penalize(model_id)
        return None

    def advise(self, messages: List[dict], temperature: float = 0.2,
               max_tokens: Optional[int] = None) -> Tuple[Optional[str], str]:
        """Consult the escalation advisor once; returns (text, model_id) or (None, "").

        Enforces the advisor policy: a paid/frontier model is tried ONLY in
        opt-in-frontier mode with a key present and --free-only off. Otherwise the
        advisor is the strongest FREE model, and if none is available escalation is
        skipped — there is never a silent paid call.
        """
        allow_paid = (self.s.advisor_mode == "opt-in-frontier") and not self.s.free_only
        tried: set = set()
        for _ in range(3):
            model = self.registry.select_advisor(exclude=tried, allow_paid=allow_paid)
            if model is None:
                return None, ""
            tried.add(model.id)
            started = time.monotonic()
            try:
                usage: dict = {}
                text = self.client.chat(model.id, messages, temperature, max_tokens,
                                        usage=usage)
                latency = time.monotonic() - started
                p_tok, c_tok = self._tokens_from(usage, messages, text)
                self.registry.reward(model.id, latency=latency, tokens=c_tok)
                self._account(p_tok, c_tok, _is_paid_route(model), model.id, latency)
                self.models_used.append(model.id)
                self.advisor_consults += 1
                return text, model.id
            except (AuthError, RateLimited, ModelUnavailable, TransientError) as exc:
                self.registry.penalize(model.id, getattr(exc, "retry_after", None), hard=True)
            except BudgetExceeded:
                raise
            except OpenRouterError:
                self.registry.penalize(model.id)
        return None, ""
