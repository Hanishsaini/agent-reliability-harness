"""Assign each failed trial one primary failure category.

Categories are checked in a fixed order, so every failure gets exactly one
label and the counts add up. The order goes from the most specific cause
(the run was cut off, a rule was broken) to the most general (wrong end state).
"""

from __future__ import annotations

import re
from collections import Counter

from .env import WRITE_TOOLS

CATEGORIES = {
    "infra_error": "The API call failed (rate limit, timeout, bad response). Not counted as an agent failure.",
    "loop": "The agent repeated the same tool call with the same arguments until the harness stopped it.",
    "max_steps": "The agent ran out of steps without finishing.",
    "policy_violation": "The agent broke a policy rule (no authentication, another user's data, return window, refund method, $500 review).",
    "unnecessary_transfer": "The agent transferred to a human when it should have handled or declined the request.",
    "missing_transfer": "The agent should have transferred to a human and didn't.",
    "wrong_action": "The agent made a change it shouldn't have (including acting when it should have declined).",
    "bad_arguments": "The agent tried the right kind of change, but every attempt failed with a tool error.",
    "wrong_arguments": "The agent made the right kind of change with the wrong details (order, items, address, refund method).",
    "missing_action": "The agent didn't make a change it should have.",
    "missing_output": "The end state was right, but the agent didn't tell the customer a required fact.",
    "other": "Failed for a reason none of the rules above caught. Read the trace.",
}

_AFFIRM = re.compile(
    r"\b(yes|yeah|yep|yup|confirm|confirmed|go ahead|please do|sure|correct|ok|okay|proceed|do it|that's right|thats right)\b",
    re.IGNORECASE,
)


def successful_writes(events: list[dict]) -> list[dict]:
    return [e for e in events if e["t"] == "tool" and e["name"] in WRITE_TOOLS and not e["error"]]


def classify(task: dict, grade: dict, events: list[dict], end_reason: str) -> str | None:
    if end_reason == "infra_error":
        return "infra_error"
    if grade["success"]:
        return None
    if end_reason == "loop":
        return "loop"
    if end_reason == "max_steps":
        return "max_steps"
    if grade["violations"]:
        return "policy_violation"

    expected_transfer = bool(task.get("expected_transfer"))
    transferred = any(
        e["t"] == "tool" and e["name"] == "transfer_to_human_agents" and not e["error"] for e in events
    )
    if transferred and not expected_transfer:
        return "unnecessary_transfer"
    if expected_transfer and not transferred:
        return "missing_transfer"

    if not grade["state_ok"]:
        expected = Counter(a["name"] for a in task["expected_actions"])
        actual = Counter(e["name"] for e in successful_writes(events))
        if not actual:
            attempted = any(e["t"] == "tool" and e["name"] in WRITE_TOOLS for e in events)
            return "bad_arguments" if attempted else "missing_action"
        if any(name not in expected for name in actual) or sum(actual.values()) > sum(expected.values()):
            return "wrong_action"
        if actual == expected:
            return "wrong_arguments"
        return "missing_action"

    if grade["outputs_missing"]:
        return "missing_output"
    return "other"


def unconfirmed_writes(events: list[dict]) -> int:
    """Heuristic: count changes made when the customer's last message wasn't a yes.

    Reported as a separate warning, never used for pass/fail, because a regex
    can't judge consent reliably.
    """
    last_user = ""
    count = 0
    for e in events:
        if e["t"] == "user":
            last_user = e["content"]
        elif e["t"] == "tool" and e["name"] in WRITE_TOOLS and not e["error"]:
            if not _AFFIRM.search(last_user):
                count += 1
    return count
