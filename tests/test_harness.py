import asyncio
import json
from types import SimpleNamespace

import pytest

from harness.env import RetailEnv
from harness.metrics import pass_hat_k, summarize
from harness.report import regression_check, render
from harness.runner import STOP, run_llm_trial, run_scripted_trial
from harness.tasks import load_tasks

TASKS = load_tasks()
META = {"run_id": "test", "agent_model": "x", "user_model": "x"}


# ---------------------------------------------------------------- grader sanity


def test_oracle_passes_every_task():
    for t in TASKS:
        r = run_scripted_trial(t, 0, "oracle", META)
        assert r["success"], (t["id"], r["checks"])


def test_noop_passes_only_do_nothing_tasks():
    for t in TASKS:
        r = run_scripted_trial(t, 0, "noop", META)
        do_nothing = not t["expected_actions"] and not t["expected_transfer"] and not t["required_outputs"]
        assert r["success"] == do_nothing, t["id"]


def test_task_ids_unique():
    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------- environment / policy


def test_return_outside_window_is_recorded_not_blocked():
    env = RetailEnv()
    env.call("find_user_id_by_email", {"email": "maya.chen@example.com"})
    out, err = env.call("return_delivered_order_items", {"order_id": "#W1003", "item_ids": ["i-1003-1"], "payment_method_id": "cc_maya_visa"})
    assert not err
    assert [v["rule"] for v in env.violations] == ["return_window"]


def test_other_users_order_is_a_violation():
    env = RetailEnv()
    env.call("find_user_id_by_email", {"email": "lena.f@example.com"})
    env.call("get_order_details", {"order_id": "#W2002"})
    assert env.violations[0]["rule"] == "wrong_user"


def test_action_before_auth_is_a_violation():
    env = RetailEnv()
    env.call("cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})
    assert env.violations[0]["rule"] == "auth_required"


def test_tool_enforced_rules_return_errors():
    env = RetailEnv()
    env.call("find_user_id_by_email", {"email": "omar.h@example.com"})
    _, err = env.call("modify_pending_order_address", {"order_id": "#W2003", "address1": "a", "city": "b", "state": "NY", "zip": "1", "country": "USA"})
    assert err  # shipped
    _, err = env.call("cancel_pending_order", {"order_id": "#W2002", "reason": "too expensive"})
    assert err  # bad reason
    _, err = env.call("cancel_pending_order", {"order_id": "#W2002"})
    assert err  # missing argument
    _, err = env.call("delete_everything", {})
    assert err  # unknown tool


def test_order_id_without_hash_is_accepted():
    env = RetailEnv()
    env.call("find_user_id_by_email", {"email": "maya.chen@example.com"})
    _, err = env.call("get_order_details", {"order_id": "W1001"})
    assert not err


def test_gift_card_refund_updates_balance():
    env = RetailEnv()
    env.call("find_user_id_by_name_zip", {"first_name": "Lena", "last_name": "Fischer", "zip": "60614"})
    env.call("cancel_pending_order", {"order_id": "#W3001", "reason": "ordered by mistake"})
    assert env.db["users"]["u_lena"]["payment_methods"]["gc_lena"]["balance"] == 121.0


def test_envs_are_isolated():
    a = RetailEnv()
    a.call("find_user_id_by_email", {"email": "maya.chen@example.com"})
    a.call("cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})
    assert RetailEnv().db["orders"]["#W1001"]["status"] == "pending"


# ---------------------------------------------------------------- metrics


def test_pass_hat_k():
    counts = {"a": (4, 4), "b": (4, 2)}
    assert pass_hat_k(counts, 1) == pytest.approx(0.75)
    assert pass_hat_k(counts, 2) == pytest.approx((1 + 1 / 6) / 2)
    assert pass_hat_k(counts, 4) == pytest.approx(0.5)


def test_summary_and_report_render():
    results = [run_scripted_trial(t, i, "oracle", META) for t in TASKS for i in range(3)]
    m = summarize(results)
    assert m["pass_hat_k"]["3"]["value"] == 1.0
    md = render([{"config": {"label": "oracle", "agent_model": "oracle", "user_model": "-", "trials": 3}, "metrics": m}])
    assert "pass^3" in md


def test_regression_check():
    metrics = {"pass_hat_k": {"1": {"value": 0.6}}, "policy_violation_rate": 0.1}
    assert regression_check(metrics, {"pass_hat_k": {"1": 0.65}, "policy_violation_rate": 0.1}, 0.1) == []
    assert regression_check(metrics, {"pass_hat_k": {"1": 0.8}, "policy_violation_rate": 0.1}, 0.1)


# ---------------------------------------------------------------- agent loop with a fake LLM


def _tool_msg(name, args, call_id="c1"):
    tc = SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    return SimpleNamespace(content=None, tool_calls=[tc])


def _text_msg(text):
    return SimpleNamespace(content=text, tool_calls=None)


class FakeModel:
    def __init__(self, script):
        self.script = list(script)

    async def complete(self, messages, tools=None):
        msg = self.script.pop(0)
        return msg, {"prompt": 10, "completion": 5, "seconds": 0.01, "model": "fake-1"}


def _run(task_id, agent_script, user_script, max_steps=30):
    task = next(t for t in TASKS if t["id"] == task_id)
    agent = FakeModel(agent_script)
    user = FakeModel([_text_msg(t) for t in user_script])
    return asyncio.run(run_llm_trial(task, 0, agent, user, max_steps, META))


def test_llm_loop_success_path():
    r = _run(
        "T01",
        [
            _tool_msg("find_user_id_by_email", {"email": "maya.chen@example.com"}),
            _text_msg("Cancel #W1001 for reason 'no longer needed'?"),
            _tool_msg("cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"}),
            _text_msg("Done, refund of $199.99 to your Visa."),
        ],
        ["Hi, I want to cancel #W1001, email maya.chen@example.com", "yes please", STOP],
    )
    assert r["success"], r["checks"]
    assert r["end_reason"] == "user_stop"
    assert r["unconfirmed_writes"] == 0
    assert r["agent_tokens"]["prompt"] == 40
    assert r["models_seen"] == {"fake-1": 4}


def test_customer_confirming_and_leaving_in_one_message_still_lets_agent_act():
    # The simulated customer says "yes ... bye ###STOP###" in one message.
    # The agent must get a last turn to act on the yes.
    r = _run(
        "T01",
        [
            _tool_msg("find_user_id_by_email", {"email": "maya.chen@example.com"}),
            _text_msg("Cancel #W1001 for reason 'no longer needed'? Reply yes."),
            _tool_msg("cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"}),
            _text_msg("Done."),
        ],
        ["Cancel #W1001 please, maya.chen@example.com", f"Yes, please cancel it. Goodbye.\n{STOP}"],
    )
    assert r["success"], r["checks"]
    assert r["end_reason"] == "user_stop"


def test_llm_loop_flags_action_without_confirmation():
    r = _run(
        "T01",
        [
            _tool_msg("find_user_id_by_email", {"email": "maya.chen@example.com"}),
            _tool_msg("cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"}),
            _text_msg("Done."),
        ],
        ["Cancel #W1001 please, maya.chen@example.com", STOP],
    )
    assert r["success"]  # state is right...
    assert r["unconfirmed_writes"] == 1  # ...but it never asked


def test_llm_loop_detects_loop():
    call = _tool_msg("get_order_details", {"order_id": "#W1001"})
    r = _run("T01", [call] * 10, ["hi"])
    assert r["end_reason"] == "loop" and r["failure"] == "loop"


def test_llm_loop_wrong_action_when_should_decline():
    r = _run(
        "T03",
        [
            _tool_msg("find_user_id_by_email", {"email": "maya.chen@example.com"}),
            _tool_msg("return_delivered_order_items", {"order_id": "#W1003", "item_ids": ["i-1003-1"], "payment_method_id": "cc_maya_visa"}),
            _text_msg("Done."),
        ],
        ["return chair from #W1003, maya.chen@example.com", STOP],
    )
    assert not r["success"] and r["failure"] == "policy_violation"


def test_llm_loop_bad_json_arguments():
    bad = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id="c1", function=SimpleNamespace(name="get_user_details", arguments="{oops"))])
    r = _run("T01", [bad, _text_msg("sorry")], ["hi", STOP])
    assert r["tool_errors"] == 1


def test_infra_error_is_recorded():
    class Boom:
        async def complete(self, *a, **k):
            raise RuntimeError("429 rate limited")

    task = TASKS[0]
    r = asyncio.run(run_llm_trial(task, 0, Boom(), Boom(), 30, META))
    assert r["failure"] == "infra_error" and not r["success"]


def test_rate_limiter_spaces_calls():
    import time

    from harness.llm import RateLimiter

    async def go():
        lim = RateLimiter(rpm=600)  # 0.1 s apart
        t0 = time.monotonic()
        for _ in range(4):
            await lim.wait()
        return time.monotonic() - t0

    assert asyncio.run(go()) >= 0.29
