"""
A model per role.

The agent makes three kinds of LLM call: the planner splits the question, the
grader checks a worker's passages, the synthesizer writes the answer (and
answers closed-book). Each role names its model in settings
(PLANNER_MODEL, GRADER_MODEL, SYNTH_MODEL: "<provider>/<model>"), so a small
local model can plan and grade while a stronger one writes. A role left empty
uses the run's provider (--provider, else PRIMARY_PROVIDER) and its default
model. The eval judge is set the same way (JUDGE_MODEL), but isn't part of the
agent.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import settings
from src.models.llm import LLMClient
from src.models.providers import default_model, parse_spec

ROLES = ("planner", "grader", "synth")


def role_spec(role: str, provider: str | None = None) -> str:
    """The model for `role`: its own setting, else `provider`'s default model."""
    spec = getattr(settings, f"{role}_model")
    if spec:
        parse_spec(spec, what=f"{role.upper()}_MODEL")  # fail early on a typo
        return spec
    provider = provider or settings.primary_provider
    return f"{provider}/{default_model(provider)}"


def role_specs(provider: str | None = None) -> dict[str, str]:
    return {role: role_spec(role, provider) for role in ROLES}


def judge_spec() -> str:
    """JUDGE_MODEL, else the local Ollama model."""
    return settings.judge_model or f"ollama/{settings.ollama_model}"


@dataclass
class RoleModels:
    planner: LLMClient
    grader: LLMClient
    synth: LLMClient

    @classmethod
    def from_settings(cls, provider: str | None = None) -> RoleModels:
        """One client per distinct model; roles that share a model share a client."""
        specs = role_specs(provider)
        clients: dict[str, LLMClient] = {}
        for spec in specs.values():
            clients.setdefault(spec, LLMClient.from_spec(spec))
        return cls(*(clients[specs[role]] for role in ROLES))

    @classmethod
    def same(cls, llm: LLMClient) -> RoleModels:
        """One model for every role."""
        return cls(llm, llm, llm)

    def specs(self) -> dict[str, str]:
        return {role: getattr(self, role).spec for role in ROLES}

    def _distinct(self) -> list[LLMClient]:
        return list({id(c): c for c in (self.planner, self.grader, self.synth)}.values())

    async def preload(self) -> None:
        for llm in self._distinct():
            await llm.preload()

    async def aclose(self) -> None:
        for llm in self._distinct():
            await llm.aclose()
