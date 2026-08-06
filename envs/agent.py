from base import BaseEnvironment
from llm import LLM, Agent
from tools import Tool
from utils import ModelProvider

class ClinicalTriageEnv(BaseEnvironment):
    def __init__(self, model: str, provider: ModelProvider, tools: list[Tool], instruction: str | None = None):
        self.model = model
        self.provider = provider
        self.instruction = instruction
        self.tools = tools
        self.reset(instruction)

    def build_system_prompt(self, instruction: str | None) -> str:
        return """
You are an AI clinical triage assistant.

Rules:
- Always use the `think` tool first to analyze clinical presentations and differential diagnoses before giving medical advice.
- Use `search_clinical_guidelines` to check protocols for symptoms like high fever and severe headache.
- If required parameters for a tool (like patient ID or location) are missing, ask the user for them.
- Once triage is complete or a recommendation is made, always invoke `log_triage_outcome` to log the final disposition.
"""

    def reset(self, instruction: str | None = None):
        if instruction is not None:
            self.instruction = instruction

        self.agent = Agent(
            name="clinical_triage",
            system_prompt=self.build_system_prompt(self.instruction),
            llm=LLM(self.model, self.provider),
            tools=self.tools
        )
        return self.instruction

    def step(self, content: str) -> str:
        return self.agent.step(content)

    def get_total_cost(self) -> float:
        return self.agent.total_cost

    @property
    def traces(self) -> list[dict]:
        """Expose trace history from the underlying Agent instance."""
        return self.agent.traces