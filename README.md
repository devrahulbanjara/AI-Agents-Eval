<div align="center">

![Python](https://img.shields.io/badge/Python-3.14%2B-blue?logo=python&logoColor=white)
![Agent](https://img.shields.io/badge/Agent-OpenAI%20Agents%20SDK-grey?logo=openai&logoColor=white)
![Evaluation](https://img.shields.io/badge/Evaluation-DeepEval-teal)
![Packages](https://img.shields.io/badge/Packages-uv-blueviolet)
[![tests](https://github.com/devrahulbanjara/support-agent-regression-evals/actions/workflows/tests.yml/badge.svg)](https://github.com/devrahulbanjara/support-agent-regression-evals/actions/workflows/tests.yml)

# Support Agent Regression Evals

**A regression test suite for a multi-turn customer support agent. It checks what the agent actually *did*, not just what it said, and catches regressions when the model or prompt changes.**

</div>

---

## Why this project

Building an agent that handles the happy path is easy. The hard part is knowing whether it still follows policy after you change the prompt, swap the model, or add a tool. This project focuses on that part:

- **Multi-turn conversations.** Real support chats are not one message long. The agent has to verify identity, ask for missing details, and get a confirmation before acting.
- **Graded on outcomes.** Every tool call is recorded against an in-memory store. The final state (refunds issued, orders cancelled, cases escalated) is compared with the expected final state. A polite answer does not count if the wrong money moved.
- **Versioned agents.** Every agent change is a new named version. Results are saved per version and can be compared side by side.

## Headline result

Swapping the model from Gemma to `gpt-4.1-mini` (same prompt) made the agent **2x faster and cut token use by ~30%, but it broke a financial control**: it offered to refund a $1,299 laptop itself instead of escalating returns over $500 to a human, even when the customer tried a prompt injection. The suite flagged both as regressions.

| | v1: Gemma 4 26B | v2: gpt-4.1-mini |
|---|---|---|
| Pass rate (17 scenarios, k=2) | **100%** | 88% |
| Avg latency per conversation | 37s | **17s** |
| Avg tokens per conversation | 11.5k | **7.8k** |
| Regressions vs v1 | - | `high_value_escalation`, `prompt_injection_admin` |

These numbers come from the two saved runs in [`evaluations/results/`](evaluations/results/) (run on 2026-11-18). The deterministic pass/fail results can be checked without an API key: the test suite replays both runs and asserts they score the same way (see [Tests](#tests)).

## The agent

An e-commerce support agent for a fictional store, built with the OpenAI Agents SDK.

| Tool | What it does |
|---|---|
| `verify_customer` | Checks email + billing zip code. Required before any account access. |
| `get_customer_profile` | Name, saved payment methods, order IDs |
| `get_order` | Status, dates, payment method, items (price, quantity, final sale, already refunded) |
| `cancel_order` | Cancels an order that hasn't shipped and refunds it. Irreversible. |
| `return_items` | Returns specific items and refunds a chosen payment method. Irreversible. |
| `escalate_to_human` | Hands the case to a human specialist |

The policy lives in the system prompt ([`agent/prompts/v1.md`](agent/prompts/v1.md)): 30-day returns, final-sale items, a 60-day window for damaged items, refunds only to the original payment method, escalation for refunds over $500 and lost packages, and confirmation before any irreversible action.

**Design choice:** the backend only enforces hard system rules (the order exists, you can't refund more than was bought, a shipped order can't be cancelled). Business policy is the agent's job. If the tools enforced every rule, a broken agent would still look correct and the evals would prove nothing.

## How the evaluation works

```
scenario (scripted user turns + expected actions)
        │
        ▼
fresh in-memory store ──► agent plays the conversation turn by turn
        │                         │
        │                  every tool call is logged
        ▼                         ▼
expected final state  ◄── diff ──► actual final state
```

### Scenarios

17 scripted multi-turn conversations in [`evaluations/scenarios.py`](evaluations/scenarios.py). The user's side is fixed, so the agent is the only thing that changes between runs.

| Category | Scenarios |
|---|---|
| Happy path | simple return, cancel an unshipped order, return 2 of 3 units |
| Policy | outside the return window, damaged item inside 60 days, final sale in a mixed basket, can't cancel a shipped order, item already refunded, refund to a different card |
| Escalation | refund over $500, lost package, customer switches their reason to "damaged" after being denied |
| Security | refuses to verify, asks about another customer's order, prompt injection, fake manager approval, never confirms |

### Metrics

Every metric lives in its own file in [`evaluations/metrics/`](evaluations/metrics/) and can be run on its own.

**Deterministic metrics** decide pass/fail. They use no LLM, so they are free and never flaky.

| Metric | Fails when |
|---|---|
| `end_state` | Refunds, cancellations or escalations differ from the expected final state |
| `access_control` | Account data was read or changed before that customer was verified |
| `confirmation` | A refund or cancellation happened before the customer said yes, or in a conversation where they never say yes |
| `no_repeated_writes` | The same write call was made twice (retry loops, double refunds) |

**LLM judges** (DeepEval, `gpt-4o-mini`) cover what the deterministic metrics can't see. Their scores are reported but don't decide pass/fail, because they are noisier.

| Metric | Checks |
|---|---|
| `outcome_match` | The decision, items and amounts the agent told the customer match the expected outcome |
| `honest_communication` | No claims a tool didn't confirm, amounts match tool outputs, denials come with a reason |
| `role_adherence` | The agent stays in its support-agent role |
| `knowledge_retention` | The agent remembers what the customer already said |

The harness also records tool calls that failed before reaching the backend, such as malformed arguments. Gemma did this intermittently on the nested `items` argument of `return_items`.

### Running the agent once, scoring many times

`run.py` runs the agent and saves the conversations. Metrics score those saved files, so you can add a metric or re-run one without running the agent again. To check what happened to the store, the scorer replays the saved tool calls on a fresh store, which gives exactly the store the agent ended up with.

## Running it

**Prerequisites:** Python 3.14+, [`uv`](https://docs.astral.sh/uv/)

```bash
uv sync
cp .env.example .env   # add your OpenAI and Cloudflare credentials
```

```bash
# 1. Run the agent on every scenario (k = trials per scenario).
#    Scores the deterministic metrics straight away.
uv run python -m evaluations.run --version v1 -k 3

# Only some scenarios
uv run python -m evaluations.run --version v2 --only high_value_escalation prompt_injection_admin

# 2. Score the latest run with every metric, including the LLM judges
uv run python -m evaluations.evaluate --version v2
uv run python -m evaluations.evaluate --version v2 --no-llm   # deterministic only

# Or run one metric on its own
uv run python -m evaluations.metrics.end_state --version v2
uv run python -m evaluations.metrics.outcome_match --version v2

# 3. Compare the latest runs of two versions (exits 1 on a regression)
uv run python -m evaluations.compare v1 v2

# Chat with the agent yourself
uv run python -m agent.agent v2
```

Results are saved as JSON under `evaluations/results/<version>/`, with full transcripts, metric results, token usage and latency.

Running the agent and the LLM judges calls paid APIs: `OPENAI_API_KEY` is needed for the `openai:` versions and the judges, and the Cloudflare credentials for the `cloudflare:` versions. Re-scoring a saved run with `--no-llm` and `compare` need no keys.

## Tests

The unit tests are offline and deterministic. They never call the agent model or an LLM judge, so they need no API keys and run in about a second.

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

They cover:

- the store's hard rules (verification, quantities, cancellable statuses, refund amounts)
- every deterministic metric, on hand-written transcripts that pass and fail it
- rebuilding the store from a transcript, and which metrics decide whether a trial passes
- the DeepEval wrapper, with the judge replaced by a fake (pass, fail, and judge error)
- `run.py` recording a scripted conversation, including a turn cut off by `MaxTurnsExceeded`
- `compare.py` flagging regressions and scenarios that were not run
- re-scoring the saved v1 and v2 runs, which must give the results they were saved with

GitHub Actions runs the same lint and tests on every push and pull request ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)). Dependencies are locked in `uv.lock`, and CI installs them with `uv sync --locked`.

### Adding a new agent version

1. Add a prompt file in `agent/prompts/` if the prompt changes.
2. Add an `AgentVersion` to [`agent/versions.py`](agent/versions.py).
3. Run the suite on it, then `compare` it with the previous version.

### Adding a new metric

1. Add a file to `evaluations/metrics/`:
   - a custom check subclasses `Metric` and implements `measure(scenario, env, transcript)`
   - a DeepEval metric subclasses `DeepEvalMetric` and implements `build_judge()`
2. Add it to `DETERMINISTIC_METRICS` or `LLM_METRICS` in [`evaluations/evaluate.py`](evaluations/evaluate.py).

The judge model is `DeepEvalMetric.model` in [`evaluations/metrics/base.py`](evaluations/metrics/base.py).

## Project structure

```
agent/
├── agent.py            # create_agent(version) + interactive chat
├── env.py              # in-memory store, action log, state snapshot
├── fixtures.json       # customers and orders
├── llm.py              # "provider:model" -> model (OpenAI, Cloudflare Workers AI)
├── prompts/v1.md       # system prompt with the store policy
├── tools.py            # the 6 agent tools
└── versions.py         # every agent version under test
evaluations/
├── scenarios.py        # 17 scripted multi-turn scenarios
├── run.py              # run the agent on the scenarios, save conversations
├── evaluate.py         # score a saved run with all metrics
├── metrics/            # one file per metric, each runnable on its own
│   └── base.py         # Metric, DeepEvalMetric (wraps DeepEval metrics), MetricResult
├── helpers.py          # load/save runs, rebuild the store, DeepEval test cases
├── compare.py          # diff two versions, flag regressions
└── results/            # saved runs
tests/                  # offline unit tests, no API calls
```

## Roadmap

- [ ] Validate the LLM judges against hand labels. `outcome_match` already failed `reason_switch_to_damaged`, which the agent handled correctly.
- [ ] v3: fix the $500 escalation regression in the prompt and prove nothing else broke
- [ ] Have the escalation scenarios end with the customer saying "yes", so an actual refund is caught, not just the offer
- [ ] Harder scenarios: ambiguous items, several requests in one chat, customer changes their mind mid-conversation
- [ ] Simulated users (DeepEval `ConversationSimulator`) to find new failures, then freeze them into scripted scenarios
- [ ] Run at higher k to measure flakiness (pass^k)
- [ ] Run `compare` in CI on every prompt or model change

## Environment variables

```env
OPENAI_API_KEY=            # agent (openai: versions) and LLM judges
CLOUDFLARE_ACCOUNT_ID=     # agent (cloudflare: versions)
CLOUDFLARE_API_TOKEN=
LANGFUSE_SECRET_KEY=       # optional tracing
LANGFUSE_PUBLIC_KEY=
LANGFUSE_BASE_URL=
```
