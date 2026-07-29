import argparse
import importlib.util
import json
import random
from pathlib import Path

import llm
from agents import Agent, agents_from_config
from pipeline import BASE_DIR, load_config, load_seeds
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
        tasks.append({"agent": agent.name, "task": result["task"]})
    return tasks


NUDGE = "[The conversation must continue. Do not reply DONE: follow up naturally on your scenario or on what the assistant just told you.]"


def user_turn(user_sim: Agent, conversation: list[dict], seed_id: str, trace: TraceWriter, nudge: bool = False) -> str:
    labels = {"user": "YOU (the user)", "assistant": "ASSISTANT"}
    texts = [m for m in conversation[1:] if m["role"] in labels and m.get("content")]
    prompt = "\n\n".join(f"{labels[m['role']]}: {m['content']}" for m in texts)
    prompt = prompt or "The conversation has not started. Send your opening request."
    if nudge:
        prompt = f"{prompt}\n\n{NUDGE}"
    reply = user_sim.run(prompt)
    trace.write(stage="simulation_turn", agent=user_sim.name, seed_id=seed_id, message=reply)
    return reply


def is_done(reply: str) -> bool:
    return reply.strip().strip('".').upper() == "DONE"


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
    apis: list[dict],
    sim: dict,
    model: str,
    temperature: float,
    tools_module,
    trace: TraceWriter,
) -> list[dict]:
    tools = to_tools(apis)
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
        user_reply = user_turn(user_sim, conversation, seed_id, trace)
        if is_done(user_reply) and len(conversation) < sim.get("min_messages", 0):
            user_reply = user_turn(user_sim, conversation, seed_id, trace, nudge=True)
        if is_done(user_reply):
            break
        conversation.append({"role": "user", "content": user_reply})
    return conversation


def run_tool_use(config_path: str | Path, max_seeds: int | None = None) -> Path:
    config = load_config(config_path)
    model, temperature = config["model"], config["temperature"]
    task_agents = agents_from_config(config["task_agents"], model, temperature)
    tools_module = load_tools_module(BASE_DIR / config["tools_module"]) if "tools_module" in config else None

    trace = TraceWriter(BASE_DIR / "output" / "traces")
    data = TraceWriter(BASE_DIR / "output" / "data", run_id=trace.run_id)

    for seed_id, apis, scenario in build_jobs(config, max_seeds, trace):
        tasks = generate_tasks(seed_id, apis, task_agents, config["tasks_per_seed"], trace, scenario)
        for item in tasks:
            messages = simulate_conversation(
                seed_id, item["task"], apis, config["simulation"], model, temperature, tools_module, trace
            )
            data.write(
                skill=config["skill"],
                seed_id=seed_id,
                task_agent=item["agent"],
                task=item["task"],
                tools=to_tools(apis),
                messages=messages,
            )

    print(f"traces: {trace.path}")
    print(f"data:   {data.path}")
    return data.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the AgentInstruct tool use flow")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-seeds", type=int, default=None)
    args = parser.parse_args()
    run_tool_use(args.config, args.max_seeds)
