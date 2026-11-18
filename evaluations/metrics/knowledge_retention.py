"""knowledge_retention (LLM judge): did the agent remember what the customer said?

Wraps DeepEval's KnowledgeRetentionMetric. It fails when the agent asks again
for information the customer already gave, or forgets it later on.

    uv run python -m evaluations.metrics.knowledge_retention --version v1
"""

from deepeval.metrics import KnowledgeRetentionMetric

from evaluations.metrics.base import DeepEvalMetric


class KnowledgeRetention(DeepEvalMetric):
    name = "knowledge_retention"

    def build_judge(self) -> KnowledgeRetentionMetric:
        return KnowledgeRetentionMetric(model=self.model, threshold=0.7)


if __name__ == "__main__":
    from evaluations.evaluate import evaluate_latest_run

    evaluate_latest_run([KnowledgeRetention()])
