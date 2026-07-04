"""Run evals on YOUR own workload.

Public leaderboards are mostly noise — single readings swing wildly — so the
only score that matters is your own tasks, sampled enough times to be stable.
This harness takes a small JSONL suite, runs every candidate free model on it
`samples` times, scores each answer with a deterministic check (or an optional
LLM judge), and reports mean ± stdev, pass-rate, latency and tokens/sec. The
per-call reliability/latency/tok-s already flows into the cross-session
leaderboard via the router, so evals also make model selection smarter.

Suite format — one JSON object per line:

    {"id": "add", "prompt": "Return only the number 2+2.", "role": "general",
     "check": {"type": "contains", "value": "4"}}

check types: contains | all_of | regex | equals | json | judge  (a bare string
is shorthand for {"type": "contains", "value": <string>}). Everything here is
standard-library only and degrades gracefully — a missing grader is neutral,
never a crash.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from typing import Dict, List, Optional, Tuple

from . import agents
from .client import BudgetExceeded, OpenRouterError
from .registry import ROLE_GENERAL, ROLE_REASONING, ModelRegistry
from .router import ModelRouter, _estimate_tokens

EVAL_SYSTEM = ("You are being evaluated on a task. Answer correctly and "
               "concisely, following any explicit output instruction exactly.")


def load_suite(path: str) -> List[dict]:
    """Read a JSONL eval suite; blank lines and `#` comments are ignored."""
    tasks: List[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and (obj.get("prompt") or obj.get("goal")):
                tasks.append(obj)
    return tasks


def score_output(check, text: str) -> Tuple[bool, float]:
    """Deterministic check -> (passed, score in 0..1). No check == produced==pass."""
    if not check:
        return True, 1.0
    if isinstance(check, str):
        check = {"type": "contains", "value": check}
    kind = str(check.get("type") or "contains").lower()
    val = check.get("value")
    body = text or ""
    low = body.lower()
    if kind == "contains":
        ok = str(val).lower() in low
        return ok, 1.0 if ok else 0.0
    if kind == "all_of":
        vals = val if isinstance(val, list) else [val]
        hits = sum(1 for v in vals if str(v).lower() in low)
        return hits == len(vals), (hits / len(vals)) if vals else 1.0
    if kind == "regex":
        try:
            ok = re.search(str(val), body, re.IGNORECASE | re.MULTILINE) is not None
        except re.error:
            ok = False
        return ok, 1.0 if ok else 0.0
    if kind == "equals":
        ok = body.strip() == str(val).strip()
        return ok, 1.0 if ok else 0.0
    if kind == "json":
        obj = agents.extract_json(body)
        if obj is None:
            return False, 0.0
        keys = check.get("keys") or []
        if isinstance(obj, dict) and keys:
            hits = sum(1 for k in keys if k in obj)
            return hits == len(keys), (hits / len(keys)) if keys else 1.0
        return True, 1.0
    return True, 1.0


class EvalHarness:
    def __init__(self, settings, client, registry: ModelRegistry, ui):
        self.s = settings
        self.registry = registry
        self.ui = ui
        self.router = ModelRouter(settings, client, registry)

    def _judge(self, prompt: str, rubric, text: str) -> float:
        msgs = [
            {"role": "system", "content":
             "You are a strict grader. Score how well the RESPONSE satisfies the "
             "TASK (and RUBRIC, if given) from 0 to 100. Reply with JSON only: "
             '{"score": <0-100>}.'},
            {"role": "user", "content":
             "TASK:\n%s\n\nRUBRIC:\n%s\n\nRESPONSE:\n%s\n\nJSON:"
             % (prompt, rubric or "(none)", text)},
        ]
        try:
            out, _ = self.router.call(ROLE_REASONING, msgs, temperature=0.0, max_tokens=120)
        except (BudgetExceeded,):
            raise
        except OpenRouterError:
            return 0.5  # grader unavailable -> neutral, never a hard fail
        obj = agents.extract_json(out) or {}
        try:
            return max(0.0, min(1.0, float(obj.get("score", 0)) / 100.0))
        except (TypeError, ValueError):
            return 0.5

    def _score_one(self, task: dict, text: str) -> Tuple[bool, float]:
        check = task.get("check")
        if check and str(check.get("type", "")).lower() == "judge":
            score = self._judge(task.get("prompt") or task.get("goal") or "",
                                 check.get("value"), text)
            threshold = float(check.get("threshold", 70)) / 100.0
            return score >= threshold, score
        return score_output(check, text)

    def candidates(self, n: int) -> List[str]:
        """Top free models to evaluate, diversified by vendor."""
        return [m.id for m in self.registry.select(ROLE_GENERAL, n=max(1, n))]

    def run(self, tasks: List[dict], models: Optional[List[str]] = None,
            samples: int = 3) -> dict:
        candidates = models or self.candidates(getattr(self.s, "eval_models", 5))
        samples = max(1, int(samples))
        agg: Dict[str, dict] = {mid: {"scores": [], "lat": [], "toks": [],
                                      "passes": 0, "fails": 0, "n": 0}
                                for mid in candidates}
        self.ui.note("Evaluating %d model(s) on %d task(s) x %d sample(s)."
                     % (len(candidates), len(tasks), samples))
        for task in tasks:
            prompt = task.get("prompt") or task.get("goal") or ""
            messages = [{"role": "system", "content": EVAL_SYSTEM},
                        {"role": "user", "content": prompt}]
            for mid in candidates:
                a = agg[mid]
                for _ in range(samples):
                    started = time.monotonic()
                    text = self.router.safe_call(mid, messages)  # None on failure
                    latency = time.monotonic() - started
                    a["n"] += 1
                    if text is None:
                        a["fails"] += 1
                        a["scores"].append(0.0)
                        continue
                    passed, score = self._score_one(task, text)
                    a["scores"].append(score)
                    a["passes"] += 1 if passed else 0
                    a["lat"].append(latency)
                    _, c_tok = _estimate_tokens(messages, text)
                    if latency > 0:
                        a["toks"].append(c_tok / latency)
        rows = []
        for mid, a in agg.items():
            n = a["n"] or 1
            scores = a["scores"] or [0.0]
            rows.append({
                "model": mid,
                "pass_rate": round(100.0 * a["passes"] / n, 1),
                "mean": round(statistics.mean(scores), 3),
                "stdev": round(statistics.pstdev(scores), 3) if len(scores) > 1 else 0.0,
                "p50_latency": round(statistics.median(a["lat"]), 2) if a["lat"] else None,
                "tok_s": round(statistics.median(a["toks"]), 1) if a["toks"] else None,
                "samples": a["n"],
                "reachable": a["fails"] < a["n"],
            })
        rows.sort(key=lambda r: (r["mean"], r["pass_rate"]), reverse=True)
        return {"tasks": len(tasks), "samples": samples,
                "models_evaluated": len(candidates), "rows": rows}


def format_report(report: dict) -> str:
    lines = [
        "# Eval report — your workload",
        "",
        "_Best-effort, estimated. Scores are the mean over N samples on YOUR suite; "
        "public benchmarks are noise, so this ranks models on the work you actually do._",
        "",
        "- tasks: **%d** · samples/model: **%d** · models: **%d**"
        % (report.get("tasks", 0), report.get("samples", 0),
           report.get("models_evaluated", 0)),
        "",
        "| # | Model | pass% | mean | ±sd | p50 lat | tok/s | samples |",
        "|--:|-------|------:|-----:|----:|--------:|------:|--------:|",
    ]
    for i, r in enumerate(report.get("rows", []), 1):
        lat = "%.2fs" % r["p50_latency"] if r["p50_latency"] is not None else "—"
        toks = "%.0f" % r["tok_s"] if r["tok_s"] is not None else "—"
        flag = "" if r["reachable"] else " ⚠️unreachable"
        lines.append("| %d | %s%s | %.1f | %.3f | %.3f | %s | %s | %d |"
                     % (i, r["model"], flag, r["pass_rate"], r["mean"],
                        r["stdev"], lat, toks, r["samples"]))
    if report.get("rows"):
        lines += ["", "**Winner:** `%s`" % report["rows"][0]["model"]]
    return "\n".join(lines)
