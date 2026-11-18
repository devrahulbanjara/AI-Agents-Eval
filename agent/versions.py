"""Every agent version under evaluation. Each version is a named, immutable
bundle of (model, system prompt). Changing the agent = adding a new version,
so every result in evaluations/results/ can be traced to exactly what ran."""

from dataclasses import dataclass
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class AgentVersion:
    name: str
    model: str
    prompt_file: str
    notes: str = ""

    @property
    def system_prompt(self) -> str:
        return (PROMPTS_DIR / self.prompt_file).read_text()


VERSIONS: dict[str, AgentVersion] = {
    v.name: v
    for v in [
        AgentVersion(
            name="v1",
            model="cloudflare:@cf/google/gemma-4-26b-a4b-it",
            prompt_file="v1.md",
            notes="Baseline: policy written as prose in the system prompt.",
        ),
        AgentVersion(
            name="v2",
            model="openai:gpt-4.1-mini",
            prompt_file="v1.md",
            notes="Same prompt as v1, OpenAI model instead of Gemma.",
        ),
    ]
}
