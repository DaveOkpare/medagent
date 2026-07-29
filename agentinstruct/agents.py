from dataclasses import dataclass

import llm


@dataclass
class Agent:
    name: str
    system_prompt: str
    model: str
    temperature: float = 0.7

    def run(self, user_input: str) -> str:
        return llm.complete(self.system_prompt, user_input, self.model, self.temperature)

    def run_json(self, user_input: str) -> dict:
        return llm.complete_json(self.system_prompt, user_input, self.model, self.temperature)


def agents_from_config(entries: list[dict], model: str, temperature: float) -> list[Agent]:
    return [
        Agent(
            name=entry["name"],
            system_prompt=entry["system_prompt"],
            model=entry.get("model", model),
            temperature=entry.get("temperature", temperature),
        )
        for entry in entries
    ]
