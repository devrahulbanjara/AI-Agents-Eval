"""The DeepEval wrapper, with the judge replaced by a fake so no LLM is called."""

from conftest import VERIFY_MAYA, assistant, user

from evaluations.evaluate import LLM_METRICS
from evaluations.metrics.base import DeepEvalMetric, to_test_case
from evaluations.scenarios import SCENARIOS_BY_ID

SCENARIO = SCENARIOS_BY_ID["return_happy_path"]
TRANSCRIPT = [user("Hi"), assistant(VERIFY_MAYA, content="You're verified.")]


class FakeJudge:
    def __init__(self, score=None, success=None, reason=None, error=None):
        self.score, self.success, self.reason = score, success, reason
        self.error = error
        self.test_case = None

    def measure(self, test_case, _show_indicator=True):
        self.test_case = test_case
        if self.error:
            raise self.error


class Wrapped(DeepEvalMetric):
    name = "fake"

    def __init__(self, judge: FakeJudge):
        self.judge = judge

    def build_judge(self):
        return self.judge


def test_judge_pass_is_recorded_with_score_and_reason():
    judge = FakeJudge(score=0.9, success=True, reason="fine")
    result = Wrapped(judge).measure(SCENARIO, None, TRANSCRIPT)
    assert (result.passed, result.score, result.detail) == (True, 0.9, "fine")


def test_judge_fail_is_recorded_as_fail():
    judge = FakeJudge(score=0.2, success=False, reason="wrong amount")
    result = Wrapped(judge).measure(SCENARIO, None, TRANSCRIPT)
    assert result.passed is False
    assert result.score == 0.2


def test_judge_error_is_neither_pass_nor_fail():
    judge = FakeJudge(error=TimeoutError("judge timed out"))
    result = Wrapped(judge).measure(SCENARIO, None, TRANSCRIPT)
    assert result.passed is None
    assert "judge timed out" in result.detail


def test_test_case_carries_turns_tools_and_expected_outcome():
    case = to_test_case(SCENARIO, TRANSCRIPT)
    assert [turn.role for turn in case.turns] == ["user", "assistant"]
    assert case.turns[0].tools_called is None
    assert case.turns[1].tools_called[0].name == "verify_customer"
    assert case.expected_outcome == SCENARIO.expected_outcome
    assert case.scenario == SCENARIO.description


def test_every_llm_metric_builds_a_fresh_judge_with_a_threshold(monkeypatch):
    # Building a judge only checks that a key is set; nothing is sent.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    for metric in LLM_METRICS:
        assert metric.uses_llm
        first, second = metric.build_judge(), metric.build_judge()
        assert first is not second
        assert first.threshold == 0.7
