"""compare.py: regression detection between two saved runs."""

import json
import sys

import pytest

from evaluations import compare, helpers


def saved_run(version: str, outcomes: dict[str, list[bool]]) -> dict:
    return {
        "version": version,
        "model": "none",
        "k": 2,
        "scenarios": {
            scenario_id: {"trials": [{"passed": p} for p in passed]}
            for scenario_id, passed in outcomes.items()
        },
        "summary": {
            "pass_rate": 0,
            "pass_all_k": 0,
            "avg_tool_calls": 0,
            "avg_tokens": 0,
            "avg_seconds": 0,
        },
    }


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(helpers, "RESULTS_DIR", tmp_path)
    return tmp_path


def save(results_dir, run: dict, name: str = "20260101-000000.json") -> None:
    out = results_dir / run["version"]
    out.mkdir(exist_ok=True)
    (out / name).write_text(json.dumps(run))


def run_compare(monkeypatch, base: str, new: str) -> int:
    monkeypatch.setattr(sys, "argv", ["compare", base, new])
    try:
        compare.main()
    except SystemExit as exit_:
        return exit_.code
    return 0


def test_lower_pass_rate_is_a_regression(results_dir, monkeypatch, capsys):
    save(results_dir, saved_run("a", {"s1": [True, True], "s2": [True, True]}))
    save(results_dir, saved_run("b", {"s1": [True, False], "s2": [True, True]}))
    assert run_compare(monkeypatch, "a", "b") == 1
    assert "1 regression(s): s1" in capsys.readouterr().out


def test_equal_or_better_is_not_a_regression(results_dir, monkeypatch, capsys):
    save(results_dir, saved_run("a", {"s1": [True, False], "s2": [True, True]}))
    save(results_dir, saved_run("b", {"s1": [True, True], "s2": [True, True]}))
    assert run_compare(monkeypatch, "a", "b") == 0
    out = capsys.readouterr().out
    assert "fixed" in out
    assert "No regressions." in out


def test_scenarios_missing_from_the_new_run_are_reported(
    results_dir, monkeypatch, capsys
):
    save(results_dir, saved_run("a", {"s1": [True], "s2": [True]}))
    save(results_dir, saved_run("b", {"s1": [True]}))
    assert run_compare(monkeypatch, "a", "b") == 0
    out = capsys.readouterr().out
    assert "not run" in out
    assert "1 scenario(s) of a were not run on b" in out


def test_compare_uses_the_latest_run(results_dir, monkeypatch):
    save(results_dir, saved_run("a", {"s1": [True]}))
    save(results_dir, saved_run("b", {"s1": [False]}), "20260101-000000.json")
    save(results_dir, saved_run("b", {"s1": [True]}), "20260202-000000.json")
    assert run_compare(monkeypatch, "a", "b") == 0
