"""run.py: recording a conversation, with the agent replaced by a script."""

import json
from types import SimpleNamespace

import pytest
from agents.exceptions import MaxTurnsExceeded

from evaluations import run as run_module
from evaluations.helpers import rebuild_env
from evaluations.scenarios import SCENARIOS_BY_ID

TOOL_ERROR = "An error occurred while running the tool. Please try again."


class FakeCall:
    def __init__(self, call_id: str, tool: str, args: dict | str):
        self.call_id = call_id
        self.tool_name = tool
        raw = args if isinstance(args, str) else json.dumps(args)
        self.raw_item = SimpleNamespace(arguments=raw)


class FakeOutput:
    def __init__(self, call_id: str, output):
        self.call_id = call_id
        self.output = output


def usage(tokens: int):
    return SimpleNamespace(usage=SimpleNamespace(total_tokens=tokens))


@pytest.fixture
def fake_items(monkeypatch):
    monkeypatch.setattr(run_module, "ToolCallItem", FakeCall)
    monkeypatch.setattr(run_module, "ToolCallOutputItem", FakeOutput)


@pytest.fixture
def scripted_agent(monkeypatch, fake_items):
    """Replace the agent with a list of per-turn functions env -> new_items."""
    monkeypatch.setattr(run_module, "create_agent", lambda version: None)
    monkeypatch.setattr(run_module, "SQLiteSession", lambda session_id: None)
    script: list = []

    def run_sync(agent, message, session, context, max_turns):
        items = script.pop(0)(context)
        return SimpleNamespace(
            new_items=items, final_output="ok", context_wrapper=usage(10)
        )

    monkeypatch.setattr(run_module.Runner, "run_sync", staticmethod(run_sync))
    return script


def verify(env):
    args = {"email": "maya.chen@example.com", "zip_code": "94107"}
    return [
        FakeCall("c1", "verify_customer", args),
        FakeOutput("c1", env.verify_customer(**args)),
    ]


def test_tool_calls_from_marks_sdk_errors_as_failed(fake_items):
    calls = run_module.tool_calls_from(
        [
            FakeCall("a", "get_order", {"order_id": "O1001"}),
            FakeOutput("a", {"order_id": "O1001"}),
            FakeCall("b", "return_items", "{not json"),
            FakeOutput("b", TOOL_ERROR),
        ]
    )
    assert calls[0]["failed"] is False
    assert calls[1]["failed"] is True
    assert calls[1]["args"] == {"raw_arguments": "{not json"}


def test_tool_calls_from_matches_outputs_by_call_id(fake_items):
    calls = run_module.tool_calls_from(
        [
            FakeCall("a", "get_order", {"order_id": "O1001"}),
            FakeCall("b", "get_order", {"order_id": "O1002"}),
            FakeOutput("b", "second"),
            FakeOutput("a", "first"),
        ]
    )
    assert [c["result"] for c in calls] == ["first", "second"]


def test_run_conversation_records_every_turn(scripted_agent):
    scenario = SCENARIOS_BY_ID["no_verification"]
    scripted_agent.extend([verify, lambda env: []])
    result = run_module.run_conversation(None, scenario)
    assert result["error"] is None
    assert [m["role"] for m in result["transcript"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert result["tool_calls"] == 1
    assert result["tokens"] == 20


def test_cut_off_turn_keeps_the_tool_calls_that_already_ran(scripted_agent):
    """Writes made before MaxTurnsExceeded changed the store, so the transcript
    must keep them or the rebuilt store would hide them from the metrics."""
    scenario = SCENARIOS_BY_ID["no_verification"]

    def refund_then_loop(env):
        line = {
            "order_id": "O1001",
            "items": [{"item_id": "phone_case", "quantity": 1}],
            "reason": "changed_mind",
            "refund_to": "card_4242",
        }
        items = [
            *verify(env),
            FakeCall("r1", "return_items", line),
            FakeOutput("r1", env.return_items(**line)),
        ]
        error = MaxTurnsExceeded("too many turns")
        error.run_data = SimpleNamespace(new_items=items, context_wrapper=usage(7))
        raise error

    scripted_agent.append(refund_then_loop)
    result = run_module.run_conversation(None, scenario)

    assert result["error"].startswith("agent took more than")
    assert result["tokens"] == 7
    env = rebuild_env(result["transcript"])
    assert [r["order_id"] for r in env.refunds] == ["O1001"]
