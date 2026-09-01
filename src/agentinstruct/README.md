# `agentinstruct`

`agentinstruct` is the domain-free conversation simulator. It alternates two
agents through scripted segments, optionally has judges revise their turns, and
writes a trace. It does not load task files or provide a command line; a domain
adapter supplies the live cast and script.

## Get started

Install the project dependencies from the repository root:

```bash
uv sync
```

Create a provider, two agents, a task, and a runner in your domain adapter:

```python
from pathlib import Path

from agentinstruct.agents import Agent
from agentinstruct.llm import LLM, OPENAI
from agentinstruct.runner import Runner
from agentinstruct.task import Segment, Task

model = LLM(model="YOUR_MODEL_ID", provider=OPENAI)
user = Agent(name="user", system="You are a customer.", llm=model)
assistant = Agent(name="assistant", system="You are a support agent.", llm=model)

task = Task(
    seed_id="demo/001",
    segments=[Segment("opening", 2, "Ask about a billing problem.")],
    user=user,
    assistant=assistant,
)

trace = Runner(task, output_dir=Path("simulation_traces")).run()
```

Set the selected provider's credential environment variable first—for example,
`OPENAI_API_KEY` for `OPENAI`. Attach domain tools through `Agent(tools=..., deps=...)`
and a `JudgeAgent` when a participant needs turn-by-turn review.

For a complete runnable domain adapter, see [`clinical`](../clinical/README.md).
