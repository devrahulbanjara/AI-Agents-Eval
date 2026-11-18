"""Helpers for saved runs: load, save, and rebuild the store from a transcript."""

import json
from pathlib import Path
from typing import Any

from agent.env import SupportEnv

RESULTS_DIR = Path(__file__).parent / "results"

Transcript = list[dict[str, Any]]


def latest_run_file(version: str) -> Path:
    files = sorted((RESULTS_DIR / version).glob("*.json"))
    if not files:
        raise SystemExit(
            f"No saved runs for {version}. First run: "
            f"uv run python -m evaluations.run --version {version}"
        )
    return files[-1]


def load_run(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def save_run(path: Path, run: dict[str, Any]) -> None:
    path.write_text(json.dumps(run, indent=2, default=str))


def rebuild_env(transcript: Transcript) -> SupportEnv:
    """Rebuild the store the agent ended up with by replaying the transcript's
    tool calls on a fresh store. The backend is deterministic, so the result
    is exactly the same as during the real run."""
    env = SupportEnv.fresh()
    turn = -1
    for message in transcript:
        if message["role"] == "user":
            turn += 1
            continue
        env.current_turn = turn
        for call in message.get("tool_calls", []):
            if not call["failed"]:  # failed calls never reached the backend
                env.apply(call["tool"], call["args"])
    return env
