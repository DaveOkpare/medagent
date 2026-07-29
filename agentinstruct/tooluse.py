import argparse
import json
import random
import re
from pathlib import Path

import llm
from agents import Agent, agents_from_config
from pipeline import BASE_DIR, load_config, load_seeds
from tracing import TraceWriter

ACTION_RE = re.compile(r"ACTION_TYPE\s*:\s*(API_CALL|STOP)", re.IGNORECASE)


def parse_action(text: str) -> str | None:
    match = ACTION_RE.search(text)
    return match.group(1).upper() if match else None


def transcript(conversation: list[dict]) -> str:
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in conversation[1:])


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


def generate_tasks(
    seed_id: str,
    apis: list[dict],
    task_agents: list[Agent],
    count: int,
    trace: TraceWriter,
) -> list[dict]:
    chosen = random.sample(task_agents, min(count, len(task_agents)))
    api_list = json.dumps(apis, indent=2)
    tasks = []
    for agent in chosen:
        result = agent.run_json(api_list)
        trace.write(stage="seed_task", agent=agent.name, seed_id=seed_id, input=api_list, output=result)
        tasks.append({"agent": agent.name, "task": result["task"]})
    return tasks


def user_turn(user_sim: Agent, conversation: list[dict], seed_id: str, trace: TraceWriter) -> str:
    labels = {"user": "YOU (the user)", "assistant": "ASSISTANT"}
    prompt = "\n\n".join(f"{labels[m['role']]}: {m['content']}" for m in conversation[1:])
    reply = user_sim.run(prompt or "The conversation has not started. Send your opening request.")
    trace.write(stage="simulation_turn", agent=user_sim.name, seed_id=seed_id, message=reply)
    return reply


def simulate_conversation(
    seed_id: str,
    task: str,
    apis: list[dict],
    sim: dict,
    model: str,
    temperature: float,
    trace: TraceWriter,
) -> list[dict]:
    api_list = json.dumps(apis, indent=2)
    user_sim = Agent("user_simulator", sim["user_system_prompt"].replace("{task}", task), model, temperature)
    executor = Agent("environment_executor", sim["executor_system_prompt"].replace("{api_list}", api_list), model, temperature)
    conversation = [{"role": "system", "content": sim["assistant_system_prompt"].replace("{api_list}", api_list)}]
    conversation.append({"role": "user", "content": user_turn(user_sim, conversation, seed_id, trace)})

    while True:
        reply = llm.chat(conversation, model, temperature)
        trace.write(stage="simulation_turn", agent="assistant", seed_id=seed_id, message=reply)
        conversation.append({"role": "assistant", "content": reply})
        if len(conversation) >= sim["max_messages"]:
            break
        if parse_action(reply) == "API_CALL":
            result = executor.run(transcript(conversation))
            trace.write(stage="simulation_turn", agent=executor.name, seed_id=seed_id, message=result)
            conversation.append({"role": "user", "content": result})
        else:
            user_reply = user_turn(user_sim, conversation, seed_id, trace)
            if user_reply.strip().strip('".').upper() == "DONE":
                break
            conversation.append({"role": "user", "content": user_reply})
    return conversation


def run_tool_use(config_path: str | Path, max_seeds: int | None = None) -> Path:
    config = load_config(config_path)
    model, temperature = config["model"], config["temperature"]
    library_agent = agents_from_config([config["library_agent"]], model, temperature)[0]
    task_agents = agents_from_config(config["task_agents"], model, temperature)
    seeds = load_seeds(BASE_DIR / config["seeds"], max_seeds)

    trace = TraceWriter(BASE_DIR / "output" / "traces")
    data = TraceWriter(BASE_DIR / "output" / "data", run_id=trace.run_id)

    for seed in seeds:
        apis = reconstruct_library(seed, library_agent, trace)
        tasks = generate_tasks(seed["id"], apis, task_agents, config["tasks_per_seed"], trace)
        for item in tasks:
            messages = simulate_conversation(
                seed["id"], item["task"], apis, config["simulation"], model, temperature, trace
            )
            data.write(
                skill=config["skill"],
                seed_id=seed["id"],
                task_agent=item["agent"],
                task=item["task"],
                api_list=apis,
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
