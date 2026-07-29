import argparse
import json
import random
from pathlib import Path

import yaml

from agents import Agent, agents_from_config
from refinement import refine, refinement_pairs_from_config
from tracing import TraceWriter

BASE_DIR = Path(__file__).resolve().parent


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_seeds(path: str | Path, limit: int | None = None) -> list[dict]:
    with open(path) as f:
        if Path(path).suffix == ".json":
            data = json.load(f)
            seeds = [{"id": key, **value} for key, value in data.items()] if isinstance(data, dict) else data
        else:
            seeds = [json.loads(line) for line in f if line.strip()]
    return seeds[:limit] if limit else seeds


def transform_seed(seed: dict, entries: list[dict], model: str, temperature: float, trace: TraceWriter) -> tuple[str, str]:
    entry = random.choice(entries)
    if entry.get("identity"):
        transformed = seed["text"]
    else:
        agent = Agent(
            name=entry["name"],
            system_prompt=entry["system_prompt"],
            model=entry.get("model", model),
            temperature=entry.get("temperature", temperature),
        )
        transformed = agent.run(seed["text"])
    trace.write(
        stage="content_transformation",
        agent=entry["name"],
        seed_id=seed["id"],
        input=seed["text"],
        output=transformed,
    )
    return entry["name"], transformed


def generate_instructions(
    seed_id: str,
    passage: str,
    instruction_agents: list[Agent],
    count: int,
    trace: TraceWriter,
) -> list[dict]:
    chosen = random.sample(instruction_agents, min(count, len(instruction_agents)))
    instructions = []
    for agent in chosen:
        result = agent.run_json(passage)
        trace.write(
            stage="seed_instruction",
            agent=agent.name,
            seed_id=seed_id,
            input=passage,
            output=result,
        )
        instructions.append({"agent": agent.name, "instruction": result["instruction"]})
    return instructions


def generate_response(seed_id: str, passage: str, instruction: str, responder: Agent, trace: TraceWriter) -> str:
    responder_input = f"Passage:\n{passage}\n\nInstruction:\n{instruction}"
    response = responder.run(responder_input)
    trace.write(
        stage="response",
        agent=responder.name,
        seed_id=seed_id,
        input=responder_input,
        output=response,
    )
    return response


def run_skill(config_path: str | Path, max_seeds: int | None = None, out_dir: str | Path | None = None) -> Path:
    config = load_config(config_path)
    model, temperature = config["model"], config["temperature"]
    out_dir = Path(out_dir) if out_dir else BASE_DIR / "output"

    instruction_agents = agents_from_config(config["instruction_agents"], model, temperature)
    refinement_pairs = refinement_pairs_from_config(config.get("refinement_agents", []), model, temperature)
    responder = None
    if "response_agent" in config:
        responder = agents_from_config([config["response_agent"]], model, temperature)[0]
    seeds = load_seeds(BASE_DIR / config["seeds"], max_seeds)

    trace = TraceWriter(out_dir / "traces")
    data = TraceWriter(out_dir / "data", run_id=trace.run_id)

    for seed in seeds:
        transformer_name, passage = transform_seed(
            seed, config["transformation_agents"], model, temperature, trace
        )
        instructions = generate_instructions(
            seed["id"], passage, instruction_agents, config["instructions_per_seed"], trace
        )
        records = []
        for item in instructions:
            records.append({
                "skill": config["skill"],
                "seed_id": seed["id"],
                "transformation_agent": transformer_name,
                "instruction_agent": item["agent"],
                "passage": passage,
                "instruction": item["instruction"],
                "refined": False,
            })
            if refinement_pairs:
                for refined in refine(seed["id"], passage, item["instruction"], refinement_pairs, trace):
                    records.append({
                        "skill": config["skill"],
                        "seed_id": seed["id"],
                        "transformation_agent": transformer_name,
                        "instruction_agent": item["agent"],
                        "passage": refined["passage"],
                        "instruction": refined["instruction"],
                        "refined": True,
                        "refinement_agent": refined["refinement_agent"],
                        "suggestion": refined["suggestion"],
                    })
        for record in records:
            if responder:
                record["response"] = generate_response(
                    seed["id"], record["passage"], record["instruction"], responder, trace
                )
            data.write(**record)

    print(f"traces: {trace.path}")
    print(f"data:   {data.path}")
    return data.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one AgentInstruct skill pipeline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-seeds", type=int, default=None)
    args = parser.parse_args()
    run_skill(args.config, args.max_seeds)
