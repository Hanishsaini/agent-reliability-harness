"""Command line entry point: `harness <command>`."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from . import __version__
from .metrics import summarize
from .report import regression_check, render
from .runner import run_all
from .tasks import load_tasks


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")[:60]


def cmd_models(args) -> int:
    from .llm import make_client

    async def go():
        client = make_client()
        page = await client.models.list()
        for m in sorted(page.data, key=lambda m: m.id):
            print(m.id)

    asyncio.run(go())
    return 0


def cmd_run(args) -> int:
    import os

    tasks = load_tasks(args.tasks.split(",") if args.tasks else None)
    mode = args.model if args.model in ("oracle", "noop") else "llm"
    user_model = args.user_model or args.model
    label = args.label or (args.model if mode != "llm" else f"{args.model} t={args.temperature}")
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{_slug(label)}"
    out_dir = Path(args.out) / run_id

    base_url = os.environ.get("OPENAI_BASE_URL", "")
    config = {
        "run_id": run_id,
        "label": label,
        "harness_version": __version__,
        "mode": mode,
        "agent_model": args.model,
        "user_model": user_model if mode == "llm" else "-",
        "endpoint_host": urlparse(base_url).netloc or ("api.openai.com" if mode == "llm" else "-"),
        "temperature": args.temperature,
        "user_temperature": args.user_temperature,
        "trials": args.trials,
        "max_steps": args.max_steps,
        "agent_rpm": args.agent_rpm,
        "user_rpm": args.user_rpm,
        "task_ids": [t["id"] for t in tasks],
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta = {"run_id": run_id, "agent_model": args.model, "user_model": config["user_model"]}

    agent = user = None
    if mode == "llm":
        from .llm import ChatModel, make_client

        client = make_client()
        agent = ChatModel(client, args.model, args.temperature, rpm=args.agent_rpm)
        user = ChatModel(client, user_model, args.user_temperature, rpm=args.user_rpm)

    print(f"Run {run_id}: {len(tasks)} tasks x {args.trials} trials, mode={mode}")
    results = asyncio.run(
        run_all(tasks, args.trials, out_dir, meta, mode, agent, user, args.max_steps, args.concurrency, args.quiet)
    )
    metrics = summarize(results, args.price_in, args.price_out)
    config["finished_at"] = datetime.now().isoformat(timespec="seconds")
    (out_dir / "summary.json").write_text(json.dumps({"config": config, "metrics": metrics}, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render([{"config": config, "metrics": metrics}]), encoding="utf-8")

    if metrics["pass_hat_k"]:
        last_k = str(len(metrics["pass_hat_k"]))
        p1, pk = metrics["pass_hat_k"]["1"]["value"], metrics["pass_hat_k"][last_k]["value"]
        print(f"\npass^1 = {p1:.3f}   pass^{last_k} = {pk:.3f}   infra errors = {metrics['infra_errors']}/{metrics['n_trials']}")
    else:
        print(f"\nNo valid trials: infra errors = {metrics['infra_errors']}/{metrics['n_trials']}")
    print(f"failures: {metrics['failures'] or 'none'}")
    if len(metrics["models_seen"]) > 1:
        print(f"WARNING: the endpoint answered with several models: {metrics['models_seen']}")
    print(f"Saved to {out_dir}")
    return 0


def _load_summary(path: str) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "summary.json"
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_report(args) -> int:
    runs = [_load_summary(p) for p in args.runs]
    md = render(runs)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(md, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        sys.stdout.write(md)
    return 0


def cmd_baseline(args) -> int:
    s = _load_summary(args.run)
    m = s["metrics"]
    baseline = {
        "from_run": s["config"]["run_id"],
        "agent_model": s["config"]["agent_model"],
        "pass_hat_k": {k: v["value"] for k, v in m["pass_hat_k"].items()},
        "policy_violation_rate": m["policy_violation_rate"],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    print(f"Wrote baseline {args.output}: {baseline['pass_hat_k']}")
    return 0


def cmd_check(args) -> int:
    s = _load_summary(args.run)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    problems = regression_check(s["metrics"], baseline, args.tolerance)
    if problems:
        print("REGRESSION:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"OK: {s['config']['run_id']} is within {args.tolerance} of baseline {baseline['from_run']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="harness", description="Agent reliability harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="List models the endpoint offers").set_defaults(fn=cmd_models)

    r = sub.add_parser("run", help="Run tasks and save traces, summary and report")
    r.add_argument("--model", required=True, help="Agent model id, or 'oracle' / 'noop' for offline checks")
    r.add_argument("--user-model", help="Model that plays the customer (default: same as --model). Keep it fixed across runs you compare.")
    r.add_argument("--trials", type=int, default=5, help="Trials per task (default 5)")
    r.add_argument("--tasks", help="Comma-separated task ids (default: all)")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--user-temperature", type=float, default=0.0)
    r.add_argument("--max-steps", type=int, default=30, help="Max agent turns per trial")
    r.add_argument("--concurrency", type=int, default=3, help="Trials in flight at once; lower it if you hit rate limits")
    r.add_argument("--agent-rpm", type=float, help="Max agent-model requests per minute (paces calls to stay under free-tier limits)")
    r.add_argument("--user-rpm", type=float, help="Max user-sim requests per minute")
    r.add_argument("--price-in", type=float, default=0.0, help="USD per 1M agent input tokens")
    r.add_argument("--price-out", type=float, default=0.0, help="USD per 1M agent output tokens")
    r.add_argument("--label", help="Name for this run in reports")
    r.add_argument("--out", default="runs", help="Output folder (default runs/)")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(fn=cmd_run)

    rp = sub.add_parser("report", help="Compare one or more runs in a Markdown report")
    rp.add_argument("runs", nargs="+", help="Run folders or summary.json files")
    rp.add_argument("-o", "--output", help="Write to this file instead of stdout")
    rp.set_defaults(fn=cmd_report)

    b = sub.add_parser("baseline", help="Save a run's scores as the regression baseline")
    b.add_argument("run")
    b.add_argument("-o", "--output", default="baselines/baseline.json")
    b.set_defaults(fn=cmd_baseline)

    c = sub.add_parser("check", help="Exit 1 if a run is worse than the baseline")
    c.add_argument("run")
    c.add_argument("--baseline", default="baselines/baseline.json")
    c.add_argument("--tolerance", type=float, default=0.10)
    c.set_defaults(fn=cmd_check)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
