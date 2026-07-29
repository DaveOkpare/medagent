import argparse
import importlib.util
import json
import random
from pathlib import Path

import llm
from agents import Agent, agents_from_config
from pipeline import BASE_DIR, load_config, load_seeds
from refinement import RefinementPair, refinement_pairs_from_config
from tracing import TraceWriter


def to_tools(apis: list[dict]) -> list[dict]:
    return [{"type": "function", "function": api} for api in apis]


def load_tools_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transcript(conversation: list[dict]) -> str:
    lines = []
    for m in conversation[1:]:
        if m.get("tool_calls"):
            calls = ", ".join(f"{c['function']['name']}({c['function']['arguments']})" for c in m["tool_calls"])
            lines.append(f"ASSISTANT CALLS: {calls}")
        elif m["role"] == "tool":
            lines.append(f"TOOL RESULT: {m['content']}")
        elif m["content"]:
            lines.append(f"{m['role'].upper()}: {m['content']}")
    return "\n\n".join(lines)


def reconstruct_library(seed: dict, library_agent: Agent, trace: TraceWriter) -> list[dict]:
    result = library_agent.run_json(json.dumps(seed["api"], indent=2))
    trace.write(
        stage="library_reconstruction",
        agent=library_agent.name,
        seed_id=seed["id"],
        input=seed["api"],
        output=result,
    )
    return [seed["api"]] + result["apis"]


def build_jobs(config: dict, max_seeds: int | None, trace: TraceWriter) -> list[tuple[str, list[dict], str | None]]:
    """One job = (seed_id, apis, scenario). Scenario seeds only apply with a fixed tools_file."""
    if "tools_file" in config:
        with open(BASE_DIR / config["tools_file"]) as f:
            apis = [tool["function"] for tool in json.load(f)]
        if "seeds" in config:
            seeds = load_seeds(BASE_DIR / config["seeds"], max_seeds)
            return [(seed["id"], apis, json.dumps(seed, indent=2)) for seed in seeds]
        return [(Path(config["tools_file"]).stem, apis, None)]
    library_agent = agents_from_config([config["library_agent"]], config["model"], config["temperature"])[0]
    seeds = load_seeds(BASE_DIR / config["seeds"], max_seeds)
    return [(seed["id"], reconstruct_library(seed, library_agent, trace), None) for seed in seeds]


def generate_tasks(
    seed_id: str,
    apis: list[dict],
    task_agents: list[Agent],
    count: int,
    trace: TraceWriter,
    scenario: str | None = None,
) -> list[dict]:
    chosen = random.sample(task_agents, min(count, len(task_agents)))
    agent_input = json.dumps(apis, indent=2)
    if scenario:
        agent_input = f"Available tools (JSON):\n{agent_input}\n\nScenario source material (JSON):\n{scenario}"
    tasks = []
    for agent in chosen:
        result = agent.run_json(agent_input)
        trace.write(stage="seed_task", agent=agent.name, seed_id=seed_id, input=agent_input, output=result)
        tasks.append({"agent": agent.name, "task": result["task"], "final_state": result.get("final_state")})
    return tasks


def refine_tasks(seed_id: str, item: dict, apis: list[dict], pairs: list[RefinementPair], trace: TraceWriter) -> list[dict]:
    pair = random.choice(pairs)
    base = (
        f"Available tools (JSON):\n{json.dumps(apis, indent=2)}\n\n"
        f"Task:\n{item['task']}\n\nTarget final state:\n{item.get('final_state') or 'not specified'}"
    )
    suggested = pair.suggester.run_json(base)
    trace.write(stage="refinement_suggestions", agent=pair.suggester.name, seed_id=seed_id, input=base, output=suggested)
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(suggested["suggestions"]))
    edited = pair.editor.run_json(f"{base}\n\nSuggestions:\n{numbered}")
    trace.write(stage="refinement_edit", agent=pair.editor.name, seed_id=seed_id, input=numbered, output=edited)
    return [
        {
            "agent": item["agent"],
            "task": task["task"],
            "final_state": task.get("final_state") or item.get("final_state"),
            "refined": True,
            "refinement_agent": pair.name,
            "suggestion": suggestion,
        }
        for suggestion, task in zip(suggested["suggestions"], edited["tasks"])
    ]


NUDGE = "The conversation must continue. Do not reply DONE: follow up naturally on your scenario or on what the assistant just told you."


def user_turn(user_sim: Agent, conversation: list[dict], seed_id: str, trace: TraceWriter, note: str | None = None) -> str:
    labels = {"user": "YOU (the user)", "assistant": "ASSISTANT"}
    texts = [m for m in conversation[1:] if m["role"] in labels and m.get("content")]
    prompt = "\n\n".join(f"{labels[m['role']]}: {m['content']}" for m in texts)
    prompt = prompt or "The conversation has not started. Send your opening request."
    if note:
        prompt = f"{prompt}\n\n[Direction for your next message: {note}]"
    reply = user_sim.run(prompt)
    trace.write(stage="simulation_turn", agent=user_sim.name, seed_id=seed_id, message=reply)
    return reply


def is_done(reply: str) -> bool:
    return reply.strip().strip('".').upper() == "DONE"


def direct_next(director: RefinementPair, task: str, final_state: str, conversation: list[dict], seed_id: str, trace: TraceWriter) -> str | None:
    """Returns None once the final state is reached, else a steering note for the user simulator."""
    progress = (
        f"Task (the user's scenario):\n{task}\n\nTarget final state:\n{final_state}\n\n"
        f"Transcript so far:\n{transcript(conversation)}"
    )
    verdict = director.suggester.run_json(progress)
    trace.write(stage="direction_suggestion", agent=director.suggester.name, seed_id=seed_id, input=progress, output=verdict)
    if verdict["reached"]:
        return None
    note = director.editor.run(f"{progress}\n\nSuggestion:\n{verdict['suggestion']}")
    trace.write(stage="direction_edit", agent=director.editor.name, seed_id=seed_id, input=verdict["suggestion"], output=note)
    return note


def assistant_turn(conversation: list[dict], tools: list[dict], model: str, temperature: float, seed_id: str, trace: TraceWriter, tool_choice: str = "auto") -> dict:
    message = llm.chat_with_tools(conversation, tools, model, temperature, tool_choice)
    entry = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        entry["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in message.tool_calls
        ]
    trace.write(stage="simulation_turn", agent="assistant", seed_id=seed_id, message=entry)
    return entry


def execute_call(call: dict, executor: Agent, tools_module, conversation: list[dict], seed_id: str, trace: TraceWriter) -> str:
    name, arguments = call["function"]["name"], call["function"]["arguments"]
    if tools_module:
        try:
            result = json.dumps(getattr(tools_module, name)(**json.loads(arguments)))
        except Exception as error:
            result = json.dumps({"error": str(error)})
    else:
        result = executor.run(f"{transcript(conversation)}\n\nExecute this call:\n{name}({arguments})")
    trace.write(stage="simulation_turn", agent="tool", seed_id=seed_id, message={"call": f"{name}({arguments})", "result": result})
    return result


def simulate_conversation(
    seed_id: str,
    task: str,
    final_state: str | None,
    apis: list[dict],
    sim: dict,
    model: str,
    temperature: float,
    tools_module,
    director: RefinementPair | None,
    trace: TraceWriter,
) -> tuple[list[dict], bool | None]:
    tools = to_tools(apis)
    converged = None if not (director and final_state) else False
    user_sim = Agent("user_simulator", sim["user_system_prompt"].replace("{task}", task), model, temperature)
    executor = Agent("environment_executor", sim["executor_system_prompt"].replace("{api_list}", json.dumps(apis, indent=2)), model, temperature)
    conversation = [{"role": "system", "content": sim["assistant_system_prompt"]}]
    conversation.append({"role": "user", "content": user_turn(user_sim, conversation, seed_id, trace)})

    # max_messages is a soft cap; the loop always closes on an assistant text turn
    while True:
        entry = assistant_turn(conversation, tools, model, temperature, seed_id, trace)
        conversation.append(entry)
        if entry.get("tool_calls"):
            for call in entry["tool_calls"]:
                result = execute_call(call, executor, tools_module, conversation, seed_id, trace)
                conversation.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            if len(conversation) >= sim["max_messages"]:
                conversation.append(assistant_turn(conversation, tools, model, temperature, seed_id, trace, tool_choice="none"))
                break
            continue
        if len(conversation) >= sim["max_messages"]:
            break
        note = None
        if director and final_state:
            note = direct_next(director, task, final_state, conversation, seed_id, trace)
            if note is None:
                converged = True
                if len(conversation) >= sim.get("min_messages", 0):
                    break
                note = NUDGE
        user_reply = user_turn(user_sim, conversation, seed_id, trace, note)
        if is_done(user_reply) and note:
            user_reply = user_turn(user_sim, conversation, seed_id, trace, f"Do not reply DONE. {note}")
        if is_done(user_reply) and len(conversation) < sim.get("min_messages", 0):
            user_reply = user_turn(user_sim, conversation, seed_id, trace, NUDGE)
        if is_done(user_reply):
            break
        conversation.append({"role": "user", "content": user_reply})
    return conversation, converged


def run_tool_use(config_path: str | Path, max_seeds: int | None = None) -> Path:
    config = load_config(config_path)
    model, temperature = config["model"], config["temperature"]
    task_agents = agents_from_config(config["task_agents"], model, temperature)
    refinement_pairs = refinement_pairs_from_config(config.get("refinement_agents", []), model, temperature)
    director = None
    if "director" in config["simulation"]:
        director = refinement_pairs_from_config([config["simulation"]["director"]], model, temperature)[0]
    tools_module = load_tools_module(BASE_DIR / config["tools_module"]) if "tools_module" in config else None

    trace = TraceWriter(BASE_DIR / "output" / "traces")
    data = TraceWriter(BASE_DIR / "output" / "data", run_id=trace.run_id)

    for seed_id, apis, scenario in build_jobs(config, max_seeds, trace):
        tasks = generate_tasks(seed_id, apis, task_agents, config["tasks_per_seed"], trace, scenario)
        for item in tasks:
            variants = [dict(item, refined=False)]
            if refinement_pairs:
                variants += refine_tasks(seed_id, item, apis, refinement_pairs, trace)
            for variant in variants:
                messages, converged = simulate_conversation(
                    seed_id, variant["task"], variant.get("final_state"), apis,
                    config["simulation"], model, temperature, tools_module, director, trace,
                )
                record = {
                    "skill": config["skill"],
                    "seed_id": seed_id,
                    "task_agent": variant["agent"],
                    "task": variant["task"],
                    "final_state": variant.get("final_state"),
                    "converged": converged,
                    "refined": variant["refined"],
                    "tools": to_tools(apis),
                    "messages": messages,
                }
                if variant["refined"]:
                    record["refinement_agent"] = variant["refinement_agent"]
                    record["suggestion"] = variant["suggestion"]
                data.write(**record)

    print(f"traces: {trace.path}")
    print(f"data:   {data.path}")
    return data.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the AgentInstruct tool use flow")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-seeds", type=int, default=None)
    args = parser.parse_args()
    run_tool_use(args.config, args.max_seeds)
