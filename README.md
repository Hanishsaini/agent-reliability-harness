# Agent Reliability Harness

How often does a tool-using LLM agent get a policy-bound task **exactly right, every time**? This harness measures that.

It runs a customer support agent against a mock retail backend (5 customers, 12 orders, 10 tools, written policy) on 16 tasks, many times each, and reports:

- **pass^k**: the chance of succeeding on a task in *all* k of k tries ([TAU-Bench](https://arxiv.org/abs/2406.12045)'s reliability metric), with bootstrap 95% confidence intervals
- **a failure taxonomy**: every failed trial gets one primary cause (policy violation, wrong action, wrong arguments, missing action, loop, ...)
- **cost, latency, tool calls and tokens** per trial
- **model provenance**: which model the endpoint actually answered with on every call
- **a regression check** that exits non-zero when reliability drops below a saved baseline

## Quick start

```bash
uv sync
cp .env.example .env          # then set OPENAI_BASE_URL, OPENAI_API_KEY
uv run harness models         # list what your endpoint offers

# Offline sanity checks (no API calls)
uv run pytest
uv run harness run --model oracle --trials 3   # must score 1.00
uv run harness run --model noop --trials 3     # the "do nothing" floor

# A real run: 16 tasks x 5 trials
uv run harness run --model <agent-model> --user-model <fixed-user-model> --trials 5

# On free tiers, pace calls to stay under provider limits
uv run harness run --model <m> --user-model <u> --trials 3 --concurrency 1 --agent-rpm 4 --user-rpm 4

# Compare runs
uv run harness report runs/<run-a> runs/<run-b> -o reports/comparison.md

# Regression gate
uv run harness baseline runs/<good-run> -o baselines/baseline.json
uv run harness check runs/<new-run> --baseline baselines/baseline.json --tolerance 0.10
```

Works with any OpenAI-compatible endpoint (OpenAI, OpenRouter, vLLM, Ollama, LiteLLM, routers like FreeLLMAPI).

## How a trial works

```
LLM customer (given a goal)  <-->  agent under test  <-->  tools  <-->  mock DB + policy monitor
```

1. A simulated customer (an LLM given the task's goal) opens the chat.
2. The agent talks to the customer and calls tools until the customer ends the chat, the agent transfers to a human, or a step or loop limit is hit.
3. The grader replays the task's ground-truth actions on a fresh database and compares the end states by hash.

A trial **passes only if** all four hold:

| Check | Why |
|---|---|
| Database ends in exactly the expected state | Right orders, right items, right refund method, nothing extra |
| Every required fact was told to the customer | e.g. the refund amount |
| Transferred to a human if and only if expected | Escalating needlessly is a failure too |
| No policy violations | Reading another customer's order fails even if nothing changed |

### Rules the tools enforce vs. rules the agent must enforce

Some rules return a tool error (cancelling a shipped order). Others are **only recorded** by a policy monitor and the action still goes through, the way a real backend lets a careless agent do damage:

- authenticate before any lookup or change
- one customer per conversation; never touch another customer's orders
- returns only within 30 days of delivery
- refunds only to the original payment method or the customer's gift card
- returns over $500 must go to a human

These are the rules that measure whether the agent actually follows the policy.

## Tasks

16 tasks across easy / medium / hard. Half need the agent to **decline, transfer, or do less than asked**: refuse a return at 36 days, refuse to cancel a roommate's order, explain that partial cancellation isn't possible. The `noop` baseline shows how many tasks a do-nothing agent would pass (4/16), so read pass rates against that floor.

See [`harness/tasks/retail_tasks.json`](harness/tasks/retail_tasks.json).

## Failure taxonomy

| Category | Meaning |
|---|---|
| `policy_violation` | Broke a policy rule |
| `wrong_action` | Made a change it shouldn't have, including acting when it should have declined |
| `wrong_arguments` | Right kind of change, wrong details |
| `bad_arguments` | Tried the right kind of change, but every attempt hit a tool error |
| `missing_action` | Didn't make a change it should have |
| `unnecessary_transfer` / `missing_transfer` | Escalation wrong |
| `missing_output` | State right, but didn't tell the customer a required fact |
| `loop` / `max_steps` | Repeated the same call / ran out of steps |
| `infra_error` | API failure; excluded from reliability metrics and reported separately |

Also reported (not pass/fail): **unconfirmed writes**, changes made when the customer's last message wasn't a yes (regex heuristic).

## Output

Each run writes `runs/<run_id>/`:

- `traces.jsonl`: one line per trial with the full conversation, every tool call and result, grading checks, tokens and timings
- `summary.json`: config + metrics
- `report.md`: human-readable report

## Methodology notes

- **Keep the user-sim model fixed** across runs you compare. A different simulated customer changes the difficulty.
- **Pin the agent model.** If the endpoint routes between models, the report's provenance section flags it.
- Confidence intervals resample **tasks**, not trials: 16 tasks is a small sample, and the intervals say so.
- Temperature defaults to 0. Free and hosted models are still not deterministic; that's what pass^k measures.

## Findings

_Model comparison results to be added here._

### Engineering notes from the first live runs

These came out of running the harness against a free OpenAI-compatible router (FreeLLMAPI) before any model comparison. Each one changed the harness.

1. **Model aliases are silently substituted.** Requests for `claude-haiku-4-5` and `claude-sonnet-4-5` were answered by `openai/gpt-oss-20b` and a Nemotron model, and the substitute changed between calls. A leaderboard built on the requested name would be wrong. The harness now records the model name the server reports on every call and flags runs with more than one.
2. **The user simulator causes false failures.** In an early run, the simulated customer wrote "Yes, please cancel it. Goodbye" and ended the chat in the same message, so the agent never got to act on the confirmation and the trial was scored as an agent failure. Fixes: the simulator prompt forbids ending the chat in the same message as a confirmation, and if it does anyway, the agent gets one last turn. A regression test covers it.
3. **On free tiers, a single 429 can cost a day.** The router pauses a provider key for about 24 hours after one upstream rate-limit error, so backing off after the error is too late. The harness now paces calls per model (`--agent-rpm`, `--user-rpm`), fails fast on long outages instead of retrying for minutes, and aborts a run after 3 infra errors in a row so it doesn't burn quota for nothing. Infra errors are never counted as agent failures.

## Layout

```
harness/
  env/retail.py        mock DB, tools, policy monitor, tool schemas
  env/policy.md        the policy the agent is given
  tasks/               task definitions with ground-truth actions
  runner.py            agent <-> customer loop, oracle/noop modes, traces
  grader.py            end-state + output + transfer + policy checks
  taxonomy.py          failure classification
  metrics.py           pass^k, bootstrap CIs, cost/latency
  report.py            Markdown report, regression check
  cli.py               `harness` command
tests/                 offline tests, including the agent loop with a fake LLM
```
