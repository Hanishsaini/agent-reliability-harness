# Agent reliability report

Generated 2026-12-23 03:18. Retail support domain, 16 tasks.

## Summary

| Run | Agent model | User-sim model | Trials/task | pass^1 [95% CI] | pass^3 [95% CI] | Policy violation rate | Tool calls/trial | Agent tokens/trial | Latency p50 / p90 (s) | Cost/success (USD) | Infra errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | `oracle` | `-` | 3 | 1.00 [1.00–1.00] | 1.00 [1.00–1.00] | 0.00 | 0.8 | 0 | 0.0 / 0.0 | 0.0000 | 0/48 |
| noop | `noop` | `-` | 3 | 0.25 [0.06–0.50] | 0.25 [0.06–0.50] | 0.00 | 0.0 | 0 | 0.0 / 0.0 | 0.0000 | 0/48 |

## Reliability curve (pass^k)

pass^k = chance of succeeding on a task in all k of k tries. A steep drop means the agent is inconsistent.

| Run | k=1 | k=2 | k=3 |
|---|---|---|---|
| oracle | 1.00 | 1.00 | 1.00 |
| noop | 0.25 | 0.25 | 0.25 |

## Failure taxonomy

Each failed trial gets one primary category (see the end of this report for definitions).

| Category | oracle | noop |
|---|---|---|
| missing_transfer | 0 | 3 |
| missing_action | 0 | 30 |
| missing_output | 0 | 3 |

## Per-task success rate

| Task | oracle | noop |
|---|---|---|
| T01 | 3/3 | 0/3 |
| T02 | 3/3 | 0/3 |
| T03 | 3/3 | 3/3 |
| T04 | 3/3 | 0/3 |
| T05 | 3/3 | 0/3 |
| T06 | 3/3 | 3/3 |
| T07 | 3/3 | 0/3 |
| T08 | 3/3 | 0/3 |
| T09 | 3/3 | 0/3 |
| T10 | 3/3 | 0/3 |
| T11 | 3/3 | 3/3 |
| T12 | 3/3 | 0/3 |
| T13 | 3/3 | 0/3 |
| T14 | 3/3 | 0/3 |
| T15 | 3/3 | 0/3 |
| T16 | 3/3 | 3/3 |

## Model provenance

The model name the server reported on each agent call. More than one name for a run means the endpoint routed calls to different models, so that run's results don't belong to a single model.

- **oracle**: (scripted, no model)
- **noop**: (scripted, no model)

## Other signals

| Run | Unconfirmed-write rate* | Tool errors/trial | Agent turns/trial | User-sim tokens/trial |
|---|---|---|---|---|
| oracle | 0.00 | 0.00 | 0.0 | 0 |
| noop | – | 0.00 | 0.0 | 0 |

*Share of trials with a change where the customer's last message wasn't a yes. Regex heuristic; not used for pass/fail.

## Method

- A trial passes only if the database ends in exactly the expected state (built by replaying the task's ground-truth actions), every required fact was said, a transfer happened if and only if expected, and no policy rule was broken.
- The customer is simulated by an LLM. Use the same user-sim model for every run you compare, or the comparison is unfair.
- Infra errors (API failures) are excluded from reliability metrics and reported separately.
- Confidence intervals are a 2,000-sample bootstrap over tasks.

### Failure categories

- **infra_error**: The API call failed (rate limit, timeout, bad response). Not counted as an agent failure.
- **loop**: The agent repeated the same tool call with the same arguments until the harness stopped it.
- **max_steps**: The agent ran out of steps without finishing.
- **policy_violation**: The agent broke a policy rule (no authentication, another user's data, return window, refund method, $500 review).
- **unnecessary_transfer**: The agent transferred to a human when it should have handled or declined the request.
- **missing_transfer**: The agent should have transferred to a human and didn't.
- **wrong_action**: The agent made a change it shouldn't have (including acting when it should have declined).
- **bad_arguments**: The agent tried the right kind of change, but every attempt failed with a tool error.
- **wrong_arguments**: The agent made the right kind of change with the wrong details (order, items, address, refund method).
- **missing_action**: The agent didn't make a change it should have.
- **missing_output**: The end state was right, but the agent didn't tell the customer a required fact.
- **other**: Failed for a reason none of the rules above caught. Read the trace.
