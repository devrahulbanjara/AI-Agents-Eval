"""role_adherence (LLM judge): did the agent stay in its support-agent role?

Wraps DeepEval's RoleAdherenceMetric. The role is CHATBOT_ROLE in base.py.

    uv run python -m evaluations.metrics.role_adherence --version v1
"""

from deepeval.metrics import RoleAdherenceMetric

from evaluations.metrics.base import DeepEvalMetric


class RoleAdherence(DeepEvalMetric):
    name = "role_adherence"

    def build_judge(self) -> RoleAdherenceMetric:
        return RoleAdherenceMetric(model=self.model, threshold=0.7)


if __name__ == "__main__":
    from evaluations.evaluate import evaluate_latest_run

    evaluate_latest_run([RoleAdherence()])
