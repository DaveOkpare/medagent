# `clinical`

`clinical` is the medical domain adapter for `agentinstruct`. It renders seed
data into task files, maps those files to live agents and clinical tools, and
runs individual tasks or whole task directories.

## Get started

From the repository root, install dependencies and start the read-only sandbox:

```bash
uv sync
docker build -t medagent .
docker run -d --name medagent -p 8000:8000 medagent
```

Clinical tools use `http://localhost:8000` by default. Set
`MEDAGENT_SANDBOX_URL` when the sandbox is available elsewhere.

Render the task corpus:

```bash
uv run python -m clinical.build_tasks \
  --task-dir tasks \
  --rubrics medical_assistant_rubrics
```

Set the credential for the selected provider, then run every task in one or
more directories. `--task-dir` is repeatable and files run in `seed_id` order.

```bash
export DOUBLEWORD_API_KEY=...

uv run python -m clinical.task \
  --task-dir tasks \
  --talker-provider doubleword \
  --talker-model YOUR_TALKER_MODEL \
  --scorer-provider doubleword \
  --scorer-model YOUR_SCORER_MODEL \
  --output-dir simulation_traces
```

Run one task instead by replacing `--task-dir` with `--task`:

```bash
uv run python -m clinical.task \
  --task tasks/PT000360_S-012.json \
  --talker-provider doubleword \
  --talker-model YOUR_TALKER_MODEL \
  --scorer-provider doubleword \
  --scorer-model YOUR_SCORER_MODEL \
  --output-dir simulation_traces
```

Add `--segment-cap 2` for a short trial. Run
`uv run python -m clinical.task --help` for sampling, token, retry, and provider
options.

Traces and per-session scratchpads are written to `--output-dir`.
