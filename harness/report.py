"""Render one or more run summaries as a Markdown comparison report."""

from __future__ import annotations

import math
from datetime import datetime

from .taxonomy import CATEGORIES


def _f(x, digits=2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{digits}f}"


def _pk(m: dict, k: str) -> str:
    v = m["pass_hat_k"].get(k)
    if not v:
        return "–"
    lo, hi = v["ci95"]
    return f"{_f(v['value'])} [{_f(lo)}–{_f(hi)}]"


def render(runs: list[dict]) -> str:
    """runs: list of summary.json dicts ({"config": ..., "metrics": ...})."""
    out: list[str] = []
    out.append("# Agent reliability report\n")
    out.append(f"Generated {datetime.now():%Y-%m-%d %H:%M}. Retail support domain, {runs[0]['metrics']['n_tasks']} tasks.\n")

    labels = [r["config"]["label"] for r in runs]
    max_k = max((len(r["metrics"]["pass_hat_k"]) for r in runs), default=1)

    out.append("## Summary\n")
    out.append(
        "| Run | Agent model | User-sim model | Trials/task | pass^1 [95% CI] | "
        f"pass^{max_k} [95% CI] | Policy violation rate | Tool calls/trial | Agent tokens/trial | Latency p50 / p90 (s) | Cost/success (USD) | Infra errors |"
    )
    out.append("|" + "---|" * 12)
    for r in runs:
        c, m = r["config"], r["metrics"]
        toks = m["mean_agent_prompt_tokens"] + m["mean_agent_completion_tokens"]
        out.append(
            f"| {c['label']} | `{c['agent_model']}` | `{c['user_model']}` | {c['trials']} | {_pk(m, '1')} | {_pk(m, str(max_k))} | "
            f"{_f(m['policy_violation_rate'])} | {_f(m['mean_tool_calls'], 1)} | {_f(toks, 0)} | "
            f"{_f(m['latency_seconds']['p50'], 1)} / {_f(m['latency_seconds']['p90'], 1)} | {_f(m['cost_usd']['per_success'], 4)} | "
            f"{m['infra_errors']}/{m['n_trials']} |"
        )
    out.append("")

    out.append("## Reliability curve (pass^k)\n")
    out.append("pass^k = chance of succeeding on a task in all k of k tries. A steep drop means the agent is inconsistent.\n")
    out.append("| Run | " + " | ".join(f"k={k}" for k in range(1, max_k + 1)) + " |")
    out.append("|---|" + "---|" * max_k)
    for r in runs:
        pk = r["metrics"]["pass_hat_k"]
        out.append(f"| {r['config']['label']} | " + " | ".join(_f(pk[str(k)]["value"]) if str(k) in pk else "–" for k in range(1, max_k + 1)) + " |")
    out.append("")

    out.append("## Failure taxonomy\n")
    out.append("Each failed trial gets one primary category (see the end of this report for definitions).\n")
    cats = [k for k in CATEGORIES if k != "infra_error" and any(k in r["metrics"]["failures"] for r in runs)]
    if cats:
        out.append("| Category | " + " | ".join(labels) + " |")
        out.append("|---|" + "---|" * len(runs))
        for cat in cats:
            out.append(f"| {cat} | " + " | ".join(str(r["metrics"]["failures"].get(cat, 0)) for r in runs) + " |")
    else:
        out.append("No failures.")
    out.append("")

    rules = sorted({rule for r in runs for rule in r["metrics"]["violations_by_rule"]})
    if rules:
        out.append("### Policy violations by rule\n")
        out.append("| Rule | " + " | ".join(labels) + " |")
        out.append("|---|" + "---|" * len(runs))
        for rule in rules:
            out.append(f"| {rule} | " + " | ".join(str(r["metrics"]["violations_by_rule"].get(rule, 0)) for r in runs) + " |")
        out.append("")

    out.append("## Per-task success rate\n")
    tasks = sorted({t for r in runs for t in r["metrics"]["per_task"]})
    out.append("| Task | " + " | ".join(labels) + " |")
    out.append("|---|" + "---|" * len(runs))
    for t in tasks:
        cells = []
        for r in runs:
            p = r["metrics"]["per_task"].get(t)
            cells.append(f"{p['c']}/{p['n']}" if p else "–")
        out.append(f"| {t} | " + " | ".join(cells) + " |")
    out.append("")

    out.append("## Model provenance\n")
    out.append("The model name the server reported on each agent call. More than one name for a run means the endpoint routed calls to different models, so that run's results don't belong to a single model.\n")
    for r in runs:
        seen = r["metrics"]["models_seen"]
        flag = " **WARNING: mixed models**" if len(seen) > 1 else ""
        names = ", ".join(f"`{k}` ×{v}" for k, v in seen.items()) or "(scripted, no model)"
        out.append(f"- **{r['config']['label']}**: {names}{flag}")
    out.append("")

    out.append("## Other signals\n")
    out.append("| Run | Unconfirmed-write rate* | Tool errors/trial | Agent turns/trial | User-sim tokens/trial |")
    out.append("|---|---|---|---|---|")
    for r in runs:
        m = r["metrics"]
        out.append(
            f"| {r['config']['label']} | {_f(m['unconfirmed_write_rate'])} | {_f(m['mean_tool_errors'], 2)} | "
            f"{_f(m['mean_agent_turns'], 1)} | {_f(m['mean_user_sim_tokens'], 0)} |"
        )
    out.append("\n*Share of trials with a change where the customer's last message wasn't a yes. Regex heuristic; not used for pass/fail.\n")

    out.append("## Method\n")
    out.append(
        "- A trial passes only if the database ends in exactly the expected state (built by replaying the task's ground-truth actions), "
        "every required fact was said, a transfer happened if and only if expected, and no policy rule was broken.\n"
        "- The customer is simulated by an LLM. Use the same user-sim model for every run you compare, or the comparison is unfair.\n"
        "- Infra errors (API failures) are excluded from reliability metrics and reported separately.\n"
        "- Confidence intervals are a 2,000-sample bootstrap over tasks.\n"
    )
    out.append("### Failure categories\n")
    for k, v in CATEGORIES.items():
        out.append(f"- **{k}**: {v}")
    out.append("")
    return "\n".join(out)


def regression_check(metrics: dict, baseline: dict, tolerance: float) -> list[str]:
    """Return a list of problems; empty means the run is no worse than the baseline."""
    problems = []
    for k, base in baseline["pass_hat_k"].items():
        cur = metrics["pass_hat_k"].get(k)
        if cur is None:
            problems.append(f"pass^{k}: missing in this run (fewer trials than the baseline?)")
        elif cur["value"] < base - tolerance:
            problems.append(f"pass^{k} dropped: {cur['value']:.3f} < baseline {base:.3f} - tolerance {tolerance}")
    max_rate = baseline.get("policy_violation_rate")
    if max_rate is not None and metrics["policy_violation_rate"] > max_rate + tolerance:
        problems.append(
            f"policy violation rate rose: {metrics['policy_violation_rate']:.3f} > baseline {max_rate:.3f} + tolerance {tolerance}"
        )
    return problems
