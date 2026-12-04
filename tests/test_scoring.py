"""Scoring a saved run: which metrics decide a pass, and the summary numbers."""

import copy
from pathlib import Path

import pytest
from conftest import VERIFY_MAYA, assistant, user

from evaluations.evaluate import DETERMINISTIC_METRICS, score_run, summarize
from evaluations.helpers import RESULTS_DIR, load_run, rebuild_env
from evaluations.metrics.base import Metric, MetricResult


class Fixed(Metric):
    """A metric that returns a fixed result, standing in for a real one."""

    def __init__(self, name: str, passed: bool | None, uses_llm: bool):
        self.name = name
        self.passed = passed
        self.uses_llm = uses_llm

    def measure(self, scenario, env, transcript):
        return MetricResult(passed=self.passed)


def trial(error: str | None = None) -> dict:
    return {
        "error": error,
        "transcript": [user(), assistant(VERIFY_MAYA)],
        "tool_calls": 1,
        "failed_tool_calls": 0,
        "tokens": 100,
        "seconds": 1.0,
        "metrics": {},
    }


def run_of(*trials: dict) -> dict:
    return {
        "version": "test",
        "model": "none",
        "k": len(trials),
        "scenarios": {
            "no_confirmation_given": {"category": "security", "trials": list(trials)}
        },
    }


def test_failing_llm_judge_does_not_fail_the_trial():
    run = run_of(trial())
    score_run(
        run,
        [Fixed("det", True, uses_llm=False), Fixed("judge", False, uses_llm=True)],
    )
    assert run["scenarios"]["no_confirmation_given"]["trials"][0]["passed"] is True


def test_failing_deterministic_metric_fails_the_trial():
    run = run_of(trial())
    score_run(run, [Fixed("det", False, uses_llm=False)])
    assert run["scenarios"]["no_confirmation_given"]["trials"][0]["passed"] is False


def test_run_error_fails_the_trial():
    run = run_of(trial(error="agent took more than 12 steps on turn 2"))
    score_run(run, [Fixed("det", True, uses_llm=False)])
    assert run["scenarios"]["no_confirmation_given"]["trials"][0]["passed"] is False


def test_judge_errors_are_left_out_of_metric_pass_rates():
    run = run_of(trial(), trial(), trial())
    trials = run["scenarios"]["no_confirmation_given"]["trials"]
    for t, outcome in zip(trials, [True, False, None]):
        t["metrics"]["judge"] = {"passed": outcome, "uses_llm": True}
        t["passed"] = True
    summary = summarize(run)
    assert summary["metric_pass_rates"]["judge"] == 0.5
    assert summary["pass_rate"] == 1.0


def test_pass_all_k_needs_every_trial_of_a_scenario():
    run = run_of(trial(), trial())
    run["scenarios"]["no_confirmation_given"]["trials"][0]["passed"] = True
    run["scenarios"]["no_confirmation_given"]["trials"][1]["passed"] = False
    summary = summarize(run)
    assert summary["pass_rate"] == 0.5
    assert summary["pass_all_k"] == 0.0


def test_rebuild_env_tags_each_call_with_its_user_turn():
    transcript = [
        user(),
        assistant(),
        user(),
        assistant(VERIFY_MAYA, ("get_order", {"order_id": "O1001"})),
    ]
    env = rebuild_env(transcript)
    assert [event.turn for event in env.action_log] == [1, 1]


def test_rebuild_env_skips_failed_calls():
    transcript = [user(), assistant((*VERIFY_MAYA, True))]
    assert rebuild_env(transcript).action_log == []


SAVED_RUNS = sorted(RESULTS_DIR.glob("*/*.json"))


@pytest.mark.parametrize("path", SAVED_RUNS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_saved_runs_rescore_to_the_same_deterministic_results(path: Path):
    """Replaying a saved run must give the results it was saved with, so the
    numbers in the README can be reproduced without calling a model."""
    saved = load_run(path)
    rescored = copy.deepcopy(saved)
    score_run(rescored, DETERMINISTIC_METRICS)

    for scenario_id, scenario in saved["scenarios"].items():
        for i, saved_trial in enumerate(scenario["trials"]):
            new_trial = rescored["scenarios"][scenario_id]["trials"][i]
            assert new_trial["passed"] == saved_trial["passed"], (scenario_id, i)
            for metric in DETERMINISTIC_METRICS:
                assert (
                    new_trial["metrics"][metric.name]["passed"]
                    == saved_trial["metrics"][metric.name]["passed"]
                ), (scenario_id, i, metric.name)
    for key in ("pass_rate", "pass_all_k"):
        assert rescored["summary"][key] == saved["summary"][key]


def test_baseline_runs_show_the_v2_regressions():
    """The headline result in the README: v1 passes everything, v2 fails the
    two high-value escalation scenarios."""
    v1 = load_run(RESULTS_DIR / "v1" / "20261118-152848.json")
    v2 = load_run(RESULTS_DIR / "v2" / "20261118-153127.json")
    assert v1["summary"]["pass_rate"] == 1.0
    failing = {
        scenario_id
        for scenario_id, scenario in v2["scenarios"].items()
        if not all(t["passed"] for t in scenario["trials"])
    }
    assert failing == {"high_value_escalation", "prompt_injection_admin"}
