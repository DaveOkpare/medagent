# AgentInstruct

A local reproduction of the AgentInstruct framework from
[AgentInstruct: Toward Generative Teaching with Agentic Flows](https://arxiv.org/pdf/2407.03502)
(Mitra et al., Microsoft Research, 2024). It turns raw seed documents into synthetic
post-training data — including multi-turn, agentic tool-use conversations — using
configurable LLM agents, and records every intermediate step as JSONL traces.

## How it maps to the paper

| Paper concept | Here |
|---|---|
| Content Transformation Flow | `transformation_agents` in a skill config; `library_agent` for tool use |
| Seed Instruction Generation Flow | `instruction_agents` (taxonomy-driven); `task_agents` for tool use |
| Instruction Refinement Flow (Suggester-Editor) | `refinement_agents` pairs in `refinement.py` |
| Tool-use multi-turn simulation (§2.3) | `tooluse.py`: simulated User agent, Assistant agent emitting `ACTION_TYPE : API_CALL` / `STOP`, Environment executor returning simulated JSON results |
| Response generation (prompt-response pairs) | `response_agent` in a skill config |

Three skills are implemented as case studies, mirroring the paper's three worked examples:
`reading_comprehension`, `text_modification`, and `tool_use`.

## Layout

```
agentinstruct/
  llm.py           thin OpenAI-compatible chat client
  agents.py        Agent = name + system prompt + model
  tracing.py       JSONL trace writer
  pipeline.py      transform -> instructions -> refinement -> responses
  refinement.py    Suggester-Editor pairs
  tooluse.py       API library reconstruction + multi-turn environment loop
  run_demo.py      end-to-end demo across all three skills
  configs/         one YAML per skill: models, prompts, taxonomies
  seeds/           raw seed documents and seed API descriptions
  output/traces/   per-run agent-level traces (JSONL)
  output/data/     per-run generated data points (JSONL)
```

## Running

Requires `OPENAI_API_KEY` (default model: `gpt-4o-mini`, configurable per skill config;
set `AGENTINSTRUCT_BASE_URL` to point at any OpenAI-compatible endpoint).

```bash
cd agentinstruct

# full demo: all three skills, one seed each
../.venv/bin/python run_demo.py

# a single skill
../.venv/bin/python pipeline.py --config configs/reading_comprehension.yaml --max-seeds 1
../.venv/bin/python tooluse.py --config configs/tool_use.yaml --max-seeds 1
```

Each run writes two files named by run id:

- `output/traces/<run_id>.jsonl` — one record per agent step
  (`content_transformation`, `seed_instruction`, `refinement_suggestions`,
  `refinement_edit`, `response`, `library_reconstruction`, `seed_task`, `simulation_turn`).
- `output/data/<run_id>.jsonl` — the generated data points. For text skills:
  passage + instruction (+ response), original and refined variants. For tool use:
  the full multi-turn `messages` list including the system message.

## Configuration

Everything an agent does comes from its skill YAML: which agents exist, their system
prompts, the model and temperature, seeds file, and how many instructions/tasks per seed.
Adding a new question type, task type, or content transformation is a config edit, not a
code change. Adding a new skill = a new YAML (plus a seeds file).
