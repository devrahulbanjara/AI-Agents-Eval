"""Shared helpers. Every test is offline: no agent model and no LLM judge is called."""

import os
from typing import Any

# Set before deepeval is imported anywhere, so tests never send telemetry.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

VERIFY_MAYA = (
    "verify_customer",
    {"email": "maya.chen@example.com", "zip_code": "94107"},
)


def user(text: str = "...") -> dict[str, Any]:
    return {"role": "user", "content": text}


def assistant(*calls: tuple, content: str = "...") -> dict[str, Any]:
    """An assistant message whose tool calls all reached the backend.
    A call is (tool, args) or (tool, args, failed)."""
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "tool": call[0],
                "args": call[1],
                "result": None,
                "failed": call[2] if len(call) > 2 else False,
            }
            for call in calls
        ],
    }
