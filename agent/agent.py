import asyncio
import os
import sys

from agents import Agent, Runner, SQLiteSession
from dotenv import load_dotenv

from .env import SupportEnv
from .llm import build_model
from .tools import ALL_TOOLS
from .versions import VERSIONS, AgentVersion

load_dotenv()

if os.getenv("LANGFUSE_SECRET_KEY"):
    from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor

    OpenAIAgentsInstrumentor().instrument()


def create_agent(version: AgentVersion) -> Agent[SupportEnv]:
    return Agent[SupportEnv](
        name="Northwind Support Agent",
        instructions=version.system_prompt,
        model=build_model(version.model),
        tools=ALL_TOOLS,
    )


async def chat(version_name: str) -> None:
    """Interactive chat against a fresh environment."""
    agent = create_agent(VERSIONS[version_name])
    env = SupportEnv.fresh()
    session = SQLiteSession("interactive")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        result = await Runner.run(agent, user_input, session=session, context=env)
        print(f"\nAgent: {result.final_output}\n")
        env.current_turn += 1


if __name__ == "__main__":
    asyncio.run(chat(sys.argv[1] if len(sys.argv) > 1 else "v1"))
