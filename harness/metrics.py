"""Reliability metrics.

pass^k (from TAU-Bench) is the chance that an agent succeeds on a task in all k
of k independent tries. pass^1 is the ordinary success rate; as k grows,
pass^k shows how consistent the agent is. For a task with n trials and c
successes, the unbiased estimate is C(c, k) / C(n, k); the overall score is the
mean over tasks.

Confidence intervals come from a bootstrap over tasks (resampling tasks, not
trials), because tasks differ far more from each other than trials of one task do.
"""

from __future__ import annotations

import random
import statistics
from collections import Counter, defaultdict
from math import comb

Counts = dict[str, tuple[int, int]]  # task_id -> (n trials, c successes)


def per_task_counts(results: list[dict]) -> Counts:
    n: dict[str, int] = defaultdict(int)
    c: dict[str, int] = defaultdict(int)
    for r in results:
        n[r["task_id"]] += 1
        c[r["task_id"]] += int(r["success"])
    return {t: (n[t], c[t]) for t in n}


def pass_hat_k(counts: Counts, k: int) -> float:
    vals = [comb(c, k) / comb(n, k) for n, c in counts.values() if n >= k]
    return sum(vals) / len(vals) if vals else float("nan")


def bootstrap_ci(counts: Counts, k: int, iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    tasks = [t for t, (n, _) in counts.items() if n >= k]
    if not tasks:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        pick = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        samples.append(pass_hat_k({f"{i}": counts[t] for i, t in enumerate(pick)}, k))
    samples.sort()
    return (samples[int(0.025 * iters)], samples[int(0.975 * iters) - 1])


def _pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def _mean(values) -> float:
    values = list(values)
    return statistics.fmean(values) if values else float("nan")


def summarize(results: list[dict], price_in: float = 0.0, price_out: float = 0.0) -> dict:
    """price_in / price_out are USD per 1M agent tokens (input / output)."""
    infra = [r for r in results if r["failure"] == "infra_error"]
    valid = [r for r in results if r["failure"] != "infra_error"]
    counts = per_task_counts(valid)
    max_k = min((n for n, _ in counts.values()), default=0)

    def cost(r):
        return r["agent_tokens"]["prompt"] * price_in / 1e6 + r["agent_tokens"]["completion"] * price_out / 1e6

    total_cost = sum(cost(r) for r in valid)
    successes = sum(r["success"] for r in valid)
    walls = [r["wall_seconds"] for r in valid]
    models_seen: Counter = Counter()
    for r in valid:
        models_seen.update(r["models_seen"])

    return {
        "n_tasks": len(counts),
        "n_trials": len(results),
        "n_valid_trials": len(valid),
        "infra_errors": len(infra),
        "pass_hat_k": {
            str(k): {"value": pass_hat_k(counts, k), "ci95": bootstrap_ci(counts, k)} for k in range(1, max_k + 1)
        },
        "per_task": {t: {"n": n, "c": c, "rate": c / n} for t, (n, c) in sorted(counts.items())},
        "failures": dict(Counter(r["failure"] for r in valid if not r["success"]).most_common()),
        "policy_violation_rate": _mean(bool(r["checks"]["violations"]) for r in valid),
        "violations_by_rule": dict(
            Counter(v["rule"] for r in valid for v in r["checks"]["violations"]).most_common()
        ),
        "unconfirmed_write_rate": _mean(r["unconfirmed_writes"] > 0 for r in valid if r["writes"]),
        "mean_tool_calls": _mean(r["tool_calls"] for r in valid),
        "mean_tool_errors": _mean(r["tool_errors"] for r in valid),
        "mean_agent_turns": _mean(r["steps"] for r in valid),
        "mean_agent_prompt_tokens": _mean(r["agent_tokens"]["prompt"] for r in valid),
        "mean_agent_completion_tokens": _mean(r["agent_tokens"]["completion"] for r in valid),
        "mean_user_sim_tokens": _mean(r["user_tokens"]["prompt"] + r["user_tokens"]["completion"] for r in valid),
        "latency_seconds": {"mean": _mean(walls), "p50": _pct(walls, 0.5), "p90": _pct(walls, 0.9)},
        "mean_agent_llm_seconds": _mean(r["agent_llm_seconds"] for r in valid),
        "cost_usd": {
            "total": total_cost,
            "per_trial": total_cost / len(valid) if valid else float("nan"),
            "per_success": total_cost / successes if successes else float("nan"),
            "price_in_per_m": price_in,
            "price_out_per_m": price_out,
        },
        "models_seen": dict(models_seen.most_common()),
    }
