"""Model factory. A model spec is "<provider>:<model-name>"."""

import os

from agents import Model, OpenAIChatCompletionsModel
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()


def build_model(spec: str) -> Model | str:
    provider, _, name = spec.partition(":")
    if provider == "cloudflare":
        client = AsyncOpenAI(
            api_key=os.environ["CLOUDFLARE_API_TOKEN"],
            base_url=(
                "https://api.cloudflare.com/client/v4/accounts/"
                f"{os.environ['CLOUDFLARE_ACCOUNT_ID']}/ai/v1"
            ),
        )
        return OpenAIChatCompletionsModel(model=name, openai_client=client)
    if provider == "openai":
        return name  # The Agents SDK resolves plain names via OPENAI_API_KEY.
    raise ValueError(f"Unknown model provider in spec: {spec!r}")
