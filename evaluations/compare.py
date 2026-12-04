"""Compare the latest results of two agent versions and flag regressions.

    uv run python -m evaluations.compare v1 v2

Exits with code 1 if any scenario got worse, so it can gate CI.
"""

import sys
from typing import Any

from rich.console import Console
from rich.table import Table

from evaluations.helpers import latest_run_file, load_run

console = Console()


def pass_rate(scenario: dict[str, Any]) -> float:
    trials = scenario["trials"]
    return sum(t["passed"] for t in trials) / len(trials)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("Usage: python -m evaluations.compare <base_version> <new_version>")
    base = load_run(latest_run_file(sys.argv[1]))
    new = load_run(latest_run_file(sys.argv[2]))

    table = Table(title=f"{base['version']} -> {new['version']}")
    table.add_column("scenario")
    table.add_column(base["version"], justify="right")
    table.add_column(new["version"], justify="right")
    table.add_column("change")

    regressions: list[str] = []
    for scenario_id, new_scenario in new["scenarios"].items():
        if scenario_id not in base["scenarios"]:
            table.add_row(
                scenario_id, "-", f"{pass_rate(new_scenario):.0%}", "new scenario"
            )
            continue
        before = pass_rate(base["scenarios"][scenario_id])
        after = pass_rate(new_scenario)
        if after < before:
            change = "[red]REGRESSION[/]"
            regressions.append(scenario_id)
        elif after > before:
            change = "[green]fixed[/]"
        else:
            change = ""
        table.add_row(scenario_id, f"{before:.0%}", f"{after:.0%}", change)

    # A scenario that was not run (e.g. a run with --only) is not a pass.
    missing = [s for s in base["scenarios"] if s not in new["scenarios"]]
    for scenario_id in missing:
        before = pass_rate(base["scenarios"][scenario_id])
        table.add_row(scenario_id, f"{before:.0%}", "-", "[yellow]not run[/]")

    console.print(table)
    if missing:
        console.print(
            f"[yellow]{len(missing)} scenario(s) of {base['version']} were not run "
            f"on {new['version']}, so the summary below compares different "
            "scenario sets.[/]"
        )
    for key in (
        "pass_rate",
        "pass_all_k",
        "avg_tool_calls",
        "avg_tokens",
        "avg_seconds",
    ):
        console.print(f"{key}: {base['summary'][key]} -> {new['summary'][key]}")

    if regressions:
        console.print(
            f"[red]{len(regressions)} regression(s): {', '.join(regressions)}[/]"
        )
        sys.exit(1)
    console.print("[green]No regressions.[/]")


if __name__ == "__main__":
    main()
