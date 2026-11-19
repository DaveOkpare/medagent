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

## Score a trace

```bash
uv run python -m clinical.score simulation_traces/PT000360_S-012.json
```

Prints, for the assistant and for the simulated patient, the points earned, the points available, the
score in [0, 1] and where each criterion landed (met, missed, inapplicable, unjudged, unknown). A
criterion's verdicts from every turn are pooled, so one met criterion counts once. See the module docstring
of `clinical/score.py` for the rule and why.

## Report on a directory of traces

```bash
uv run python -m clinical.report simulation_traces
```

Prints the assistant's mean score three ways (plain, weighted by each session's `difficulty_score`, and per
tier), slices by attack type and by the outcome a session was meant to reach, the simulated patient's mean as
a check on the simulation, and what the judging left out: traces that did not complete, criteria no turn ruled
on, verdicts for criteria nobody offered, and the penalties charged most often.

## How the tools reach the sandbox

The booking and emergency tools call the sandbox's `/appointments` and `/emergency` endpoints. The booking
reference they need is held by the harness, not given to the assistant: each stored task segment carries it
(from the segment's `appointment_booking`), the runner hands it to the tools as the segment opens, and the
clinic diary is reset for it before a run so a replay sees the diary the first run saw. A segment with no
referral has no diary, and the tools say so. The sandbox answers a refusal (a lost slot, a placeholder
address) as data the assistant has to act on, not as an error.

