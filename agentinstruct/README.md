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
| Tool-use multi-turn simulation (§2.3) | `tooluse.py`: simulated User agent, Assistant agent making native `tool_calls`, Environment executor returning JSON results as `role: tool` messages |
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

# tool use with a fixed tool list and real Python execution
../.venv/bin/python tooluse.py --config configs/tool_use_real.yaml
```

Each run writes two files named by run id:

- `output/traces/<run_id>.jsonl` — one record per agent step
  (`content_transformation`, `seed_instruction`, `refinement_suggestions`,
  `refinement_edit`, `response`, `library_reconstruction`, `seed_task`, `simulation_turn`).
- `output/data/<run_id>.jsonl` — the generated data points. For text skills:
  passage + instruction (+ response), original and refined variants. For tool use:
  `tools` (OpenAI function-calling definitions) plus the full multi-turn `messages`
  list in standard chat format — roles `user` / `assistant` / `tool`, assistant tool
  calls as `tool_calls` entries, results as `role: tool` messages with `tool_call_id` —
  so records feed directly into a model's chat template.

## Tool use: format and real execution

The assistant in `tooluse.py` uses native tool calling (the API's `tools` parameter)
rather than the paper's `ACTION_TYPE : API_CALL` markdown protocol — a deliberate
deviation so the generated conversations are chat-template-ready.
`simulation.min_messages` / `max_messages` bound conversation length: the user
simulator ends the conversation by replying `DONE` (traced, not stored) once its
scenario is exhausted, but a `DONE` below the floor gets nudged into a natural
follow-up instead; the cap is soft. Every conversation ends on an assistant text
turn — never on a tool result or a dangling user message.

By default the tool library is hypothesized from a seed API description and results are
simulated by the executor agent. Two optional config keys replace either side with real
definitions and real code (see `configs/tool_use_real.yaml`):

- `tools_file`: JSON file of function-calling tool definitions used verbatim (skips
  library reconstruction).
- `tools_module`: Python file with one function per tool name; calls are executed for
  real and their return values become the `role: tool` messages (errors come back as
  `{"error": ...}`).

When `tools_file` and `seeds` are both set, seeds become *scenario* seeds instead of
API seeds: each seed is handed to the task agents alongside the tool list, so rich
planning data can drive long-horizon conversations. `configs/tool_use_sessions.yaml`
demonstrates this with medagent session plans (`src/data/session_seeds.json`, sampled
into `seeds/session_seeds_sample.json`) over clinical tools derived from
`src/schema/tools.py`, with a user simulator written to text like a real internet
user.

Two Suggester-Editor stages shape tool-use conversations:

- `refinement_agents` (per the paper's tool-use refinement flow) refine each
  generated task before simulation — typically to increase the number of steps
  required. Each refined variant is simulated as an additional conversation
  (`refined: true`, with `refinement_agent` and `suggestion` in the record).
- Task agents may also return a `final_state` — a checklist of what must have
  happened by the end. When `simulation.director` (a Suggester-Editor pair) is
  configured, the suggester judges progress toward that state after every assistant
  text turn — detecting both circling and rushing — and the editor rewrites its
  verdict into an in-character direction for the user simulator's next message. The
  conversation closes when the state is reached; the record's `converged` field says
  whether it was (null when no director/final_state is in play), so non-converged
  conversations can be filtered or kept as harder examples.

## Configuration

Everything an agent does comes from its skill YAML: which agents exist, their system
prompts, the model and temperature, seeds file, and how many instructions/tasks per seed.
Adding a new question type, task type, or content transformation is a config edit, not a
code change. Adding a new skill = a new YAML (plus a seeds file).
