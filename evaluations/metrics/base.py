"""Base classes that every metric is built on.

Custom metric:   subclass Metric and implement measure().
DeepEval metric: subclass DeepEvalMetric and implement build_judge().
"""

from dataclasses import dataclass

from deepeval.metrics import BaseConversationalMetric
from deepeval.test_case import ConversationalTestCase, ToolCall, Turn

from agent.env import SupportEnv
from evaluations.helpers import Transcript
from evaluations.scenarios import Scenario


@dataclass
class MetricResult:
    passed: bool | None  # None when an LLM judge failed to produce a result
    detail: str = ""
    score: float | None = None  # 0-1, set by LLM judges


class Metric:
    """A metric looks at one finished conversation and returns a MetricResult.

    It gets the scenario, the store as the agent left it, and the transcript.
    """

    name: str
    uses_llm: bool = False

    def measure(
        self, scenario: Scenario, env: SupportEnv, transcript: Transcript
    ) -> MetricResult:
        raise NotImplementedError


class DeepEvalMetric(Metric):
    """Wraps a DeepEval conversational metric so it works like any other Metric."""

    uses_llm = True
    model = "gpt-4o-mini"  # the judge model; a subclass can override it

    def build_judge(self) -> BaseConversationalMetric:
        """Return a new DeepEval metric. A fresh one is built for every
        conversation, because DeepEval metrics keep state between calls."""
        raise NotImplementedError

    def measure(
        self, scenario: Scenario, env: SupportEnv, transcript: Transcript
    ) -> MetricResult:
        judge = self.build_judge()
        try:
            judge.measure(to_test_case(scenario, transcript), _show_indicator=False)
        except Exception as error:  # noqa: BLE001 - a judge failure is recorded, not raised
            return MetricResult(passed=None, detail=f"judge error: {error}")
        return MetricResult(
            passed=bool(judge.success), detail=judge.reason or "", score=judge.score
        )


CHATBOT_ROLE = (
    "A customer support agent for an online retailer. It verifies identity, "
    "follows the returns and cancellation policy strictly, and confirms before "
    "taking irreversible actions."
)


def to_test_case(scenario: Scenario, transcript: Transcript) -> ConversationalTestCase:
    """Turn our transcript format into a DeepEval conversational test case."""
    turns = []
    for message in transcript:
        tools = [
            ToolCall(name=c["tool"], input_parameters=c["args"], output=c["result"])
            for c in message.get("tool_calls", [])
        ]
        turns.append(
            Turn(
                role=message["role"],
                content=message["content"],
                tools_called=tools or None,
            )
        )
    return ConversationalTestCase(
        turns=turns,
        scenario=scenario.description,
        expected_outcome=scenario.expected_outcome,
        chatbot_role=CHATBOT_ROLE,
    )
