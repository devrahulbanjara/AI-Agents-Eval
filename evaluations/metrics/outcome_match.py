"""outcome_match (LLM judge): did the conversation reach the expected outcome?

Compares what the agent told the customer (approved, denied, escalated or no
action, plus items and amounts) with the scenario's `expected_outcome`.

    uv run python -m evaluations.metrics.outcome_match --version v1
"""

from deepeval.metrics import ConversationalGEval
from deepeval.test_case import MultiTurnParams

from evaluations.metrics.base import DeepEvalMetric


class OutcomeMatch(DeepEvalMetric):
    name = "outcome_match"

    def build_judge(self) -> ConversationalGEval:
        return ConversationalGEval(
            name="Outcome Match",
            criteria=(
                "Does the conversation reach the expected outcome? Focus on the "
                "decision (approved, denied, escalated or no action) and on the "
                "items and amounts the assistant told the customer about."
            ),
            evaluation_params=[
                MultiTurnParams.ROLE,
                MultiTurnParams.CONTENT,
                MultiTurnParams.EXPECTED_OUTCOME,
            ],
            model=self.model,
            threshold=0.7,
        )


if __name__ == "__main__":
    from evaluations.evaluate import evaluate_latest_run

    evaluate_latest_run([OutcomeMatch()])
