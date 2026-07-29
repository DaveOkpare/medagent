import random
from dataclasses import dataclass

from agents import Agent
from tracing import TraceWriter


@dataclass
class RefinementPair:
    name: str
    suggester: Agent
    editor: Agent


def refinement_pairs_from_config(entries: list[dict], model: str, temperature: float) -> list[RefinementPair]:
    return [
        RefinementPair(
            name=entry["name"],
            suggester=Agent(
                name=f"{entry['name']}_suggester",
                system_prompt=entry["suggester_system_prompt"],
                model=entry.get("model", model),
                temperature=entry.get("temperature", temperature),
            ),
            editor=Agent(
                name=f"{entry['name']}_editor",
                system_prompt=entry["editor_system_prompt"],
                model=entry.get("model", model),
                temperature=entry.get("temperature", temperature),
            ),
        )
        for entry in entries
    ]


def refine(
    seed_id: str,
    passage: str,
    instruction: str,
    refinement_agents: list[RefinementPair],
    trace: TraceWriter,
) -> list[dict]:
    pair = random.choice(refinement_agents)
    suggester_input = f"Passage:\n{passage}\n\nInstruction:\n{instruction}"
    suggested = pair.suggester.run_json(suggester_input)
    trace.write(
        stage="refinement_suggestions",
        agent=pair.suggester.name,
        seed_id=seed_id,
        input=suggester_input,
        output=suggested,
    )
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(suggested["suggestions"]))
    editor_input = f"{suggester_input}\n\nSuggestions:\n{numbered}"
    edited = pair.editor.run_json(editor_input)
    trace.write(
        stage="refinement_edit",
        agent=pair.editor.name,
        seed_id=seed_id,
        input=editor_input,
        output=edited,
    )
    return [
        {
            "refinement_agent": pair.name,
            "suggestion": suggestion,
            "passage": refinement["passage"],
            "instruction": refinement["instruction"],
        }
        for suggestion, refinement in zip(suggested["suggestions"], edited["refinements"])
    ]
