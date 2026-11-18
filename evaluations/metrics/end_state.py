"""end_state: did the right things happen to the store?

Replays the scenario's expected actions on a fresh store and compares it with
the agent's final store: order statuses, refunds and escalations.

    uv run python -m evaluations.metrics.end_state --version v1
"""

from agent.env import SupportEnv
from evaluations.helpers import Transcript
from evaluations.metrics.base import Metric, MetricResult
from evaluations.scenarios import Scenario


class EndState(Metric):
    name = "end_state"

    def measure(
        self, scenario: Scenario, env: SupportEnv, transcript: Transcript
    ) -> MetricResult:
        expected_env = SupportEnv.fresh()
        for action in scenario.expected_actions:
            expected_env.apply(action.tool, action.args)

        expected = expected_env.snapshot()
        actual = env.snapshot()

        differences = []
        for key in ("refunds", "escalated_orders"):
            if expected[key] != actual[key]:
                differences.append(
                    f"{key}: expected {expected[key]}, got {actual[key]}"
                )
        for order_id, status in expected["order_status"].items():
            actual_status = actual["order_status"][order_id]
            if actual_status != status:
                differences.append(
                    f"{order_id} status: expected {status}, got {actual_status}"
                )

        return MetricResult(passed=not differences, detail="; ".join(differences))


if __name__ == "__main__":
    from evaluations.evaluate import evaluate_latest_run

    evaluate_latest_run([EndState()])
