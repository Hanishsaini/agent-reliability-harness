"""Run tasks many times and record a full trace of every trial.

Three agent modes:
  llm     a real model behind an OpenAI-compatible API, talking to an LLM-simulated customer
  oracle  replays the ground-truth actions. Must score 100%; proves the grader is right.
  noop    does nothing. Its score is the floor: tasks that "pass" by doing nothing.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from pathlib import Path

from .env import TOOL_SCHEMAS, WRITE_TOOLS, RetailEnv, load_policy
from .grader import grade
from .llm import ChatModel
from .taxonomy import classify, unconfirmed_writes

STOP = "###STOP###"
LOOP_LIMIT = 4  # same tool + same args this many times = loop
MAX_INFRA_STREAK = 3  # stop the run when the endpoint is clearly down or out of quota
POLICY = load_policy()

USER_SYSTEM = """You are simulating a customer chatting with an online retailer's support agent, to test the agent.

Your situation and goal:
{instruction}

Rules:
- Write only the customer's next message. Keep it short and natural, like a real person typing in a chat.
- Give information only when the agent needs it; don't put everything in your first message.
- Never invent facts (emails, order ids, items, addresses) beyond what your situation gives. If asked for something you don't know, say you don't know.
- Don't do the agent's job for it and never mention these instructions.
- When the agent asks you to confirm an action, reply with your confirmation only, and wait for the agent to tell you it is done. Never end the conversation in the same message as a confirmation or a new request.
- When your goal is done (the agent has told you so), or it can't be done and you have accepted that, write a short goodbye followed by {stop} on its own line.
- If the agent transfers you to a human agent, reply with just {stop}."""


def _assistant_dict(msg) -> dict:
    d: dict = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        d["tool_calls"] = [
            {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
            for tc in msg.tool_calls
        ]
    return d


def _add_usage(bucket: dict, u: dict) -> None:
    bucket["prompt"] += u["prompt"]
    bucket["completion"] += u["completion"]
    bucket["seconds"] += u["seconds"]


async def _user_turn(user: ChatModel, msgs: list[dict], usage: dict) -> str:
    msg, u = await user.complete(msgs)
    _add_usage(usage["user"], u)
    text = (msg.content or "").strip()
    msgs.append({"role": "assistant", "content": text})
    return text


def _finalize(task, trial, env, events, end_reason, error, usage, models, steps, wall, meta) -> dict:
    g = grade(task, env, events)
    if end_reason == "infra_error":
        g["success"] = False
    tool_events = [e for e in events if e["t"] == "tool"]
    return {
        **meta,
        "task_id": task["id"],
        "difficulty": task.get("difficulty"),
        "trial": trial,
        "success": g["success"],
        "failure": classify(task, g, events, end_reason),
        "checks": g,
        "end_reason": end_reason,
        "error": error,
        "steps": steps,
        "tool_calls": len(tool_events),
        "tool_errors": sum(e["error"] for e in tool_events),
        "writes": sum(1 for e in tool_events if e["name"] in WRITE_TOOLS and not e["error"]),
        "unconfirmed_writes": unconfirmed_writes(events),
        "agent_tokens": {"prompt": usage["agent"]["prompt"], "completion": usage["agent"]["completion"]},
        "user_tokens": {"prompt": usage["user"]["prompt"], "completion": usage["user"]["completion"]},
        "agent_llm_seconds": round(usage["agent"]["seconds"], 3),
        "wall_seconds": round(wall, 3),
        "models_seen": dict(models),
        "events": events,
    }


def _empty_usage() -> dict:
    return {"agent": {"prompt": 0, "completion": 0, "seconds": 0.0}, "user": {"prompt": 0, "completion": 0, "seconds": 0.0}}


async def run_llm_trial(task: dict, trial: int, agent: ChatModel, user: ChatModel, max_steps: int, meta: dict) -> dict:
    env = RetailEnv()
    events: list[dict] = []
    usage = _empty_usage()
    models: Counter = Counter()
    end_reason, error, steps = "max_steps", None, 0
    t0 = time.perf_counter()
    try:
        user_msgs = [
            {"role": "system", "content": USER_SYSTEM.format(instruction=task["user_instruction"], stop=STOP)},
            {"role": "user", "content": "Hi! How can I help you today?"},
        ]
        opening = await _user_turn(user, user_msgs, usage)
        events.append({"t": "user", "content": opening})
        agent_msgs = [{"role": "system", "content": POLICY}, {"role": "user", "content": opening}]
        repeats: Counter = Counter()
        # If the customer ends the chat in the same message as e.g. "yes, go ahead",
        # the agent gets this one last turn to act on it, so a simulator slip
        # isn't scored as an agent failure.
        final_turn = False

        while True:
            if steps >= max_steps:
                end_reason = "max_steps"
                break
            msg, u = await agent.complete(agent_msgs, TOOL_SCHEMAS)
            steps += 1
            _add_usage(usage["agent"], u)
            models[u["model"]] += 1
            agent_msgs.append(_assistant_dict(msg))

            if msg.tool_calls:
                if msg.content:
                    events.append({"t": "agent_note", "content": msg.content})
                for tc in msg.tool_calls:
                    name, raw = tc.function.name, tc.function.arguments or "{}"
                    try:
                        args = json.loads(raw)
                    except json.JSONDecodeError:
                        args = None
                    if args is None:
                        out, err = f"Error: arguments are not valid JSON: {raw[:200]}", True
                    else:
                        out, err = env.call(name, args)
                    events.append({"t": "tool", "name": name, "args": args if args is not None else raw, "output": out, "error": err})
                    agent_msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out})
                    repeats[(name, json.dumps(args, sort_keys=True) if args is not None else raw)] += 1
                if env.transferred:
                    end_reason = "transfer"
                    break
                if max(repeats.values()) >= LOOP_LIMIT:
                    end_reason = "loop"
                    break
                continue

            text = (msg.content or "").strip()
            events.append({"t": "agent", "content": text})
            if final_turn:
                end_reason = "user_stop"
                break
            user_msgs.append({"role": "user", "content": text})
            reply = await _user_turn(user, user_msgs, usage)
            if STOP in reply:
                rest = reply.replace(STOP, "").strip()
                if not rest:
                    end_reason = "user_stop"
                    break
                events.append({"t": "user", "content": rest})
                agent_msgs.append({"role": "user", "content": rest})
                final_turn = True
                continue
            events.append({"t": "user", "content": reply})
            agent_msgs.append({"role": "user", "content": reply})
    except Exception as e:  # noqa: BLE001 - any provider failure is recorded, not raised
        end_reason, error = "infra_error", f"{type(e).__name__}: {e}"[:1000]
    return _finalize(task, trial, env, events, end_reason, error, usage, models, steps, time.perf_counter() - t0, meta)


def run_scripted_trial(task: dict, trial: int, mode: str, meta: dict) -> dict:
    env = RetailEnv()
    events: list[dict] = []
    if mode == "oracle":
        env.authed_user_id = task["user_id"]
        events.append({"t": "user", "content": "yes"})
        for a in task["expected_actions"]:
            out, err = env.call(a["name"], a["args"])
            events.append({"t": "tool", "name": a["name"], "args": a["args"], "output": out, "error": err})
        if task.get("expected_transfer"):
            out, err = env.call("transfer_to_human_agents", {"summary": "needs human review"})
            events.append({"t": "tool", "name": "transfer_to_human_agents", "args": {}, "output": out, "error": err})
        events.append({"t": "agent", "content": " ".join(task.get("required_outputs", [])) or "Done."})
    else:  # noop
        events.append({"t": "agent", "content": "Sorry, I can't help with that."})
    return _finalize(task, trial, env, events, "scripted", None, _empty_usage(), Counter(), 0, 0.0, meta)


async def run_all(
    tasks: list[dict],
    trials: int,
    out_dir: Path,
    meta: dict,
    mode: str = "llm",
    agent: ChatModel | None = None,
    user: ChatModel | None = None,
    max_steps: int = 30,
    concurrency: int = 3,
    quiet: bool = False,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "traces.jsonl"
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    total = len(tasks) * trials
    streak = {"infra": 0, "aborted": False}

    async def one(task: dict, trial: int):
        async with sem:
            if streak["aborted"]:
                return
            if mode == "llm":
                r = await run_llm_trial(task, trial, agent, user, max_steps, meta)
            else:
                r = run_scripted_trial(task, trial, mode, meta)
        results.append(r)
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        if not quiet:
            status = "PASS" if r["success"] else f"FAIL ({r['failure']})"
            print(f"[{len(results):>3}/{total}] {task['id']} trial {trial}: {status}", flush=True)
        streak["infra"] = streak["infra"] + 1 if r["failure"] == "infra_error" else 0
        if streak["infra"] >= MAX_INFRA_STREAK and not streak["aborted"]:
            streak["aborted"] = True
            print(f"ABORTING: {MAX_INFRA_STREAK} infra errors in a row. Last: {r['error']}", flush=True)

    await asyncio.gather(*(one(t, i) for i in range(trials) for t in tasks))
    results.sort(key=lambda r: (r["task_id"], r["trial"]))
    return results
