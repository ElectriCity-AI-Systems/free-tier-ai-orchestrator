"""Unattended batch runner: many goals -> one JSON report.

For "tokens that can wait" — overnight backfills, synthetic data, eval fodder.
Each job runs through the batch pipeline (plan -> execute -> verify), which
produces a text deliverable and performs NO file / shell / browser side effects,
so a batch is safe to leave running unattended. Results are flushed to the
output file after every job, so a re-run resumes and skips already-finished ids.

Each job gets its own request budget via a fresh (cheap, network-free) client
built from the same settings, while the shared registry keeps health and the
learned leaderboard across the whole batch.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List

from .client import BudgetExceeded, OpenRouterClient, OpenRouterError
from .orchestrator import Orchestrator


def load_jobs(path: str) -> List[dict]:
    """Read a JSONL job file; blank lines and `#` comments are ignored."""
    jobs: List[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and (obj.get("goal") or obj.get("prompt")):
                jobs.append(obj)
    return jobs


def _atomic_write(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


class BatchRunner:
    def __init__(self, settings, client, registry, ui):
        self.s = settings
        self.client = client
        self.registry = registry
        self.ui = ui
        self._lock = threading.Lock()

    def _envelope(self, results, total_jobs, t_start) -> dict:
        ok = sum(1 for r in results if r.get("status") == "GOAL ACHIEVED")
        partial = sum(1 for r in results if str(r.get("status", "")).startswith("PARTIAL"))
        errors = sum(1 for r in results if r.get("status") in ("ERROR", "BUDGET"))
        saved = round(sum(float(r.get("saved_usd", 0) or 0) for r in results), 4)
        return {
            "summary": {
                "jobs_total": total_jobs,
                "completed": len(results),
                "goal_achieved": ok,
                "partial": partial,
                "errors": errors,
                "saved_usd_estimated": saved,
                "elapsed": round(time.monotonic() - t_start, 1),
            },
            "results": results,
        }

    def run(self, jobs: List[dict], out_path: str, concurrency: int = 2) -> dict:
        results: List[dict] = []
        done_ids = set()
        if os.path.exists(out_path):  # resume: keep prior results, skip finished ids
            try:
                with open(out_path, "r", encoding="utf-8") as fh:
                    prev = json.load(fh)
                for r in prev.get("results", []):
                    if isinstance(r, dict) and r.get("id") is not None:
                        results.append(r)
                        done_ids.add(str(r["id"]))
            except (OSError, ValueError):
                results, done_ids = [], set()

        pending = []
        for i, job in enumerate(jobs, 1):
            jid = str(job.get("id") or ("job%d" % i))
            if jid not in done_ids:
                pending.append((jid, job))
        if done_ids:
            self.ui.note("Resuming batch: %d done, %d to run." % (len(done_ids), len(pending)))

        t_start = time.monotonic()

        def run_one(item):
            jid, job = item
            goal = job.get("goal") or job.get("prompt") or ""
            t0 = time.monotonic()
            row = {"id": jid, "goal": goal[:400]}
            try:
                # Fresh, network-free client -> a fair per-job request budget;
                # registry (health/leaderboard) stays shared across the batch.
                job_client = OpenRouterClient(self.s)
                res = Orchestrator(self.s, job_client, self.registry, self.ui).run(goal)
                row.update({
                    "status": res["status"], "score": res["score"],
                    "deliverable": res["deliverable"],
                    "models_used": res["models_used"],
                    "elapsed": round(res["elapsed"], 1),
                    "saved_usd": round(res.get("saved_usd", 0.0), 4),
                    "advisor_consults": res.get("advisor_consults", 0),
                })
            except BudgetExceeded as exc:
                row.update({"status": "BUDGET", "error": str(exc)[:300]})
            except (OpenRouterError, Exception) as exc:  # noqa: BLE001 - keep batch alive
                row.update({"status": "ERROR", "error": "%s: %s" % (type(exc).__name__, exc)[:300]})
            row["seconds"] = round(time.monotonic() - t0, 1)
            with self._lock:
                results.append(row)
                _atomic_write(out_path, self._envelope(results, len(jobs), t_start))
            self.ui.note("[batch] %s -> %s" % (jid, row.get("status", "?")))
            return row

        workers = max(1, min(concurrency, len(pending) or 1))
        if pending:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(run_one, pending))
        env = self._envelope(results, len(jobs), t_start)
        _atomic_write(out_path, env)
        return env["summary"]
