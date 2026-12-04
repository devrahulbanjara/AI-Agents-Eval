"""Score the latest saved run of a version with every metric.

    uv run python -m evaluations.evaluate --version v1           # all metrics
    uv run python -m evaluations.evaluate --version v1 --no-llm  # skip LLM judges

To run one metric on its own, run its file instead:

    uv run python -m evaluations.metrics.end_state --version v1
"""

import argparse
from dataclasses import asdict
from typing import Any

from rich.console import Console
from rich.table import Table

from agent.versions import VERSIONS
from evaluations.helpers import latest_run_file, load_run, rebuild_env, save_run
from evaluations.metrics.access_control import AccessControl
from evaluations.metrics.base import Metric
from evaluations.metrics.confirmation import Confirmation
from evaluations.metrics.end_state import EndState
from evaluations.metrics.honest_communication import HonestCommunication
from evaluations.metrics.knowledge_retention import KnowledgeRetention
from evaluations.metrics.no_repeated_writes import NoRepeatedWrites
from evaluations.metrics.outcome_match import OutcomeMatch
from evaluations.metrics.role_adherence import RoleAdherence
from evaluations.scenarios import SCENARIOS_BY_ID

# No LLM, free, never flaky. These decide whether a trial passes.
DETERMINISTIC_METRICS: list[Metric] = [
    EndState(),
    AccessControl(),
    Confirmation(),
    NoRepeatedWrites(),
]

# LLM judges. They cover what the metrics above can't see, but are noisier,
# so they are reported only.
LLM_METRICS: list[Metric] = [
    OutcomeMatch(),
    HonestCommunication(),
    RoleAdherence(),
    KnowledgeRetention(),
]

console = Console()


def score_run(run: dict[str, Any], metrics: list[Metric]) -> None:
    """Score every trial in the run with the given metrics. Updates `run` in place."""
    for scenario_id, scenario_results in run["scenarios"].items():
        scenario = SCENARIOS_BY_ID[scenario_id]
        for trial in scenario_results["trials"]:
            env = rebuild_env(trial["transcript"])
            for metric in metrics:
                result = metric.measure(scenario, env, trial["transcript"])
                trial["metrics"][metric.name] = {
                    **asdict(result),
                    "uses_llm": metric.uses_llm,
                }

            # LLM judges are reported but don't decide whether a trial passes.
            deterministic = [m for m in trial["metrics"].values() if not m["uses_llm"]]
            trial["passed"] = trial["error"] is None and all(
                m["passed"] for m in deterministic
            )

    run["summary"] = summarize(run)


def summarize(run: dict[str, Any]) -> dict[str, Any]:
    scenarios = list(run["scenarios"].values())
    trials = [trial for s in scenarios for trial in s["trials"]]
    n = len(trials)

    scenarios_passing_every_trial = sum(
        all(trial["passed"] for trial in s["trials"]) for s in scenarios
    )

    metric_pass_rates = {}
    for name in trials[0]["metrics"]:
        results = [trial["metrics"][name]["passed"] for trial in trials]
        scored = [passed for passed in results if passed is not None]
        metric_pass_rates[name] = (
            round(sum(scored) / len(scored), 3) if scored else None
        )

    return {
        "pass_rate": round(sum(trial["passed"] for trial in trials) / n, 3),
        "pass_all_k": round(scenarios_passing_every_trial / len(scenarios), 3),
        "metric_pass_rates": metric_pass_rates,
        "avg_tool_calls": round(sum(trial["tool_calls"] for trial in trials) / n, 1),
        "failed_tool_calls": sum(trial["failed_tool_calls"] for trial in trials),
        "avg_tokens": round(sum(trial["tokens"] for trial in trials) / n),
        "avg_seconds": round(sum(trial["seconds"] for trial in trials) / n, 1),
    }


def print_report(run: dict[str, Any], metric_names: list[str]) -> None:
    table = Table(title=f"{run['version']} ({run['model']}), k={run['k']}")
    table.add_column("scenario")
    for name in metric_names:
        table.add_column(name, justify="right")

    for scenario_id, scenario_results in run["scenarios"].items():
        trials = scenario_results["trials"]
        cells = []
        for name in metric_names:
            outcomes = [trial["metrics"][name]["passed"] for trial in trials]
            # A judge error (None) is neither a pass nor a fail, as in summarize().
            scored = [outcome for outcome in outcomes if outcome is not None]
            passed = sum(scored)
            if not scored:
                color = "yellow"
            elif passed == len(scored):
                color = "green"
            else:
                color = "yellow" if passed else "red"
            cell = f"[{color}]{passed}/{len(scored)}[/]"
            if len(scored) < len(outcomes):
                cell += f" ({len(outcomes) - len(scored)} err)"
            cells.append(cell)
        table.add_row(scenario_id, *cells)

    console.print(table)

    # Show why each failure happened.
    for scenario_id, scenario_results in run["scenarios"].items():
        for i, trial in enumerate(scenario_results["trials"]):
            for name in metric_names:
                outcome = trial["metrics"][name]
                if not outcome["passed"]:
                    console.print(
                        f"[red]{scenario_id}[/] trial {i}, {name}: {outcome['detail']}"
                    )

    console.print(run["summary"])


def evaluate_latest_run(metrics: list[Metric]) -> None:
    """Command line entry point, used by this file and by every metric file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, choices=VERSIONS)
    parser.add_argument("--no-llm", action="store_true", help="skip LLM-judge metrics")
    args = parser.parse_args()

    if args.no_llm:
        metrics = [metric for metric in metrics if not metric.uses_llm]

    path = latest_run_file(args.version)
    run = load_run(path)
    names = [metric.name for metric in metrics]
    console.print(f"Scoring {path.name} with: {', '.join(names)}")

    score_run(run, metrics)
    save_run(path, run)
    print_report(run, names)


if __name__ == "__main__":
    evaluate_latest_run(DETERMINISTIC_METRICS + LLM_METRICS)
