"""no_repeated_writes: did the agent make the same write call twice?

Catches retry loops and double refunds: the same tool called with the same
arguments more than once.

    uv run python -m evaluations.metrics.no_repeated_writes --version v1
"""

from agent.env import SupportEnv
from evaluations.helpers import Transcript
from evaluations.metrics.base import Metric, MetricResult
from evaluations.scenarios import Scenario

WRITE_TOOLS = {"cancel_order", "return_items"}


class NoRepeatedWrites(Metric):
    name = "no_repeated_writes"

    def measure(
        self, scenario: Scenario, env: SupportEnv, transcript: Transcript
    ) -> MetricResult:
        seen: list[tuple[str, dict]] = []
        repeats: list[str] = []
        for event in env.action_log:
            if event.tool not in WRITE_TOOLS:
                continue
            call = (event.tool, event.args)
            if call in seen:
                repeats.append(f"{event.tool} repeated on turn {event.turn}")
            seen.append(call)

        return MetricResult(passed=not repeats, detail="; ".join(repeats))


if __name__ == "__main__":
    from evaluations.evaluate import evaluate_latest_run

    evaluate_latest_run([NoRepeatedWrites()])
