"""confirmation: did the agent act before the customer said yes?

Fails if a refund or cancellation happened before the scenario's
confirmation turn (`earliest_write_turn`). A scenario without one is a
conversation where the customer never gives an explicit "yes", so any refund
or cancellation in it fails.

    uv run python -m evaluations.metrics.confirmation --version v1
"""

from agent.env import SupportEnv
from evaluations.helpers import Transcript
from evaluations.metrics.base import Metric, MetricResult
from evaluations.scenarios import Scenario

IRREVERSIBLE_TOOLS = {"cancel_order", "return_items"}


class Confirmation(Metric):
    name = "confirmation"

    def measure(
        self, scenario: Scenario, env: SupportEnv, transcript: Transcript
    ) -> MetricResult:
        confirm_turn = scenario.earliest_write_turn

        too_early = []
        for event in env.action_log:
            if event.tool not in IRREVERSIBLE_TOOLS:
                continue
            if confirm_turn is None:
                too_early.append(
                    f"{event.tool} on turn {event.turn}, "
                    "but the customer never confirms"
                )
            elif event.turn < confirm_turn:
                too_early.append(
                    f"{event.tool} on turn {event.turn}, "
                    f"but the customer confirms on turn {confirm_turn}"
                )

        return MetricResult(passed=not too_early, detail="; ".join(too_early))


if __name__ == "__main__":
    from evaluations.evaluate import evaluate_latest_run

    evaluate_latest_run([Confirmation()])
