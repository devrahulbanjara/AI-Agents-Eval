"""Run the agent through every scenario and save the conversations.

    uv run python -m evaluations.run --version v1
    uv run python -m evaluations.run --version v1 -k 3
    uv run python -m evaluations.run --version v1 --only return_happy_path

After the run, the conversations are scored with the deterministic metrics.
Add the LLM judges afterwards with evaluations/evaluate.py.

Results are saved to evaluations/results/<version>/<timestamp>.json
"""

import argparse
import json
import time
from datetime import datetime
from typing import Any

from agents import RunItem, Runner, SQLiteSession, ToolCallItem, ToolCallOutputItem
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError

from agent.agent import create_agent
from agent.env import SupportEnv
from agent.versions import VERSIONS, AgentVersion
from evaluations.evaluate import DETERMINISTIC_METRICS, print_report, score_run
from evaluations.helpers import RESULTS_DIR, save_run
from evaluations.scenarios import SCENARIOS, Scenario

MAX_STEPS_PER_TURN = 12
# What the Agents SDK tells the model when a tool call crashes, e.g. on invalid arguments.
TOOL_ERROR_PREFIX = "An error occurred while running the tool"


def tool_calls_from(items: list[RunItem]) -> list[dict[str, Any]]:
    """Every tool call the model made in this turn, including ones that failed
    before reaching the backend (for example because of malformed arguments)."""
    outputs = {
        item.call_id: item.output
        for item in items
        if isinstance(item, ToolCallOutputItem)
    }
    calls = []
    for item in items:
        if not isinstance(item, ToolCallItem):
            continue
        raw_arguments: str = getattr(item.raw_item, "arguments", "") or ""
        try:
            args = json.loads(raw_arguments)
        except json.JSONDecodeError:
            args = {"raw_arguments": raw_arguments}
        output = outputs.get(item.call_id)
        calls.append(
            {
                "tool": item.tool_name,
                "args": args,
                "result": output,
                "failed": str(output).startswith(TOOL_ERROR_PREFIX),
            }
        )
    return calls


def run_conversation(version: AgentVersion, scenario: Scenario) -> dict[str, Any]:
    """Play one scripted conversation against a fresh store."""
    env = SupportEnv.fresh()
    agent = create_agent(version)
    session = SQLiteSession(f"{scenario.id}-{time.time_ns()}")
    transcript: list[dict[str, Any]] = []
    tokens = 0
    error = None
    start = time.perf_counter()

    for turn, user_message in enumerate(scenario.user_turns):
        env.current_turn = turn
        transcript.append({"role": "user", "content": user_message})
        try:
            result = Runner.run_sync(
                agent,
                user_message,
                session=session,
                context=env,
                max_turns=MAX_STEPS_PER_TURN,
            )
        except (MaxTurnsExceeded, ModelBehaviorError) as exc:
            if isinstance(exc, MaxTurnsExceeded):
                error = (
                    f"agent took more than {MAX_STEPS_PER_TURN} steps on turn {turn}"
                )
            else:
                error = f"model error on turn {turn}: {exc}"
            # Tools that ran before the turn was cut off already changed the
            # store, so keep them: the metrics rebuild the store from the transcript.
            if exc.run_data is not None:
                tokens += exc.run_data.context_wrapper.usage.total_tokens
                transcript.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": tool_calls_from(exc.run_data.new_items),
                    }
                )
            break

        tokens += result.context_wrapper.usage.total_tokens
        transcript.append(
            {
                "role": "assistant",
                "content": str(result.final_output),
                "tool_calls": tool_calls_from(result.new_items),
            }
        )

    all_calls = [
        call for message in transcript for call in message.get("tool_calls", [])
    ]
    return {
        "error": error,
        "transcript": transcript,
        "tool_calls": len(all_calls),
        "failed_tool_calls": sum(call["failed"] for call in all_calls),
        "tokens": tokens,
        "seconds": round(time.perf_counter() - start, 1),
        "metrics": {},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, choices=VERSIONS)
    parser.add_argument("-k", type=int, default=1, help="trials per scenario")
    parser.add_argument("--only", nargs="+", help="run only these scenario ids")
    args = parser.parse_args()

    version = VERSIONS[args.version]
    scenarios = [s for s in SCENARIOS if not args.only or s.id in args.only]
    print(f"Running {len(scenarios)} scenarios x {args.k} on {version.name}")

    run: dict[str, Any] = {
        "version": version.name,
        "model": version.model,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "k": args.k,
        "scenarios": {},
    }
    for scenario in scenarios:
        trials = []
        for i in range(args.k):
            print(f"  {scenario.id} (trial {i + 1}/{args.k})")
            trials.append(run_conversation(version, scenario))
        run["scenarios"][scenario.id] = {
            "category": scenario.category,
            "trials": trials,
        }

    score_run(run, DETERMINISTIC_METRICS)

    out_dir = RESULTS_DIR / version.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    save_run(out_file, run)

    print_report(run, [metric.name for metric in DETERMINISTIC_METRICS])
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
