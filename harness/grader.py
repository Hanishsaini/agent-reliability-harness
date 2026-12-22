"""Grade a finished trial against the task's ground truth.

The expected end state is built by replaying the task's expected actions on a
fresh database, so tasks never store hand-written state. A trial passes only if:
  1. the database ends in exactly the expected state,
  2. every required fact was said to the customer,
  3. it transferred to a human if and only if the task expects a transfer,
  4. the policy monitor recorded no violations.
"""

from __future__ import annotations

from .env import RetailEnv

_expected_hash_cache: dict[str, str] = {}


def expected_hash(task: dict) -> str:
    if task["id"] not in _expected_hash_cache:
        env = RetailEnv()
        env.authed_user_id = task["user_id"]
        for action in task["expected_actions"]:
            out, err = env.call(action["name"], action["args"])
            if err:
                raise ValueError(f"task {task['id']}: expected action {action['name']} failed: {out}")
        _expected_hash_cache[task["id"]] = env.state_hash()
    return _expected_hash_cache[task["id"]]


def _norm(text: str) -> str:
    return text.lower().replace("$", "").replace(",", "")


def agent_text(events: list[dict]) -> str:
    return "\n".join(e["content"] for e in events if e["t"] == "agent")


def grade(task: dict, env: RetailEnv, events: list[dict]) -> dict:
    state_ok = env.state_hash() == expected_hash(task)
    said = _norm(agent_text(events))
    missing = [o for o in task.get("required_outputs", []) if _norm(o) not in said]
    transfer_ok = env.transferred == bool(task.get("expected_transfer"))
    violations = list(env.violations)
    return {
        "success": state_ok and not missing and transfer_ok and not violations,
        "state_ok": state_ok,
        "outputs_missing": missing,
        "transfer_ok": transfer_ok,
        "violations": violations,
    }
