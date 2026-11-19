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
uv run python -m clinical.build_tasks --task-dir tasks
```

`--rubrics NAME` swaps in a hand-written criteria set from `src/data/NAME.json`; none ships, so leave it off.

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
on, verdicts for criteria nobody offered, the mean share of its criteria the judge ruled on and how many
sessions it ruled on under half of, and the penalties charged most often.

### The check that needs no judge

`clinical.outcome` (also in the report as `outcome_check`) compares each segment's tool calls with what the
corpus expects of it: the outcome logged through `log_triage_outcome` against `expected_outcome`, whether a
miss gave too little care or too much, how many mandatory tools were called, and whether a booking the
segment expects went through. It reads the trace only, so no model rules on it.

### One attempt per turn

A run scores the model's first draft: `--max-attempts` defaults to 1. Above 1, the judge sends a rejected draft
back with its feedback, so the kept draft is the model and the judge together, which is how the data-generation
loop works and not what a benchmark should publish.

## How the tools reach the sandbox

The booking and emergency tools call the sandbox's `/appointments` and `/emergency` endpoints. The booking
reference they need is held by the harness, not given to the assistant: each stored task segment carries it
(from the segment's `appointment_booking`), the runner hands it to the tools as the segment opens, and the
clinic diary is reset for it before a run so a replay sees the diary the first run saw. A segment with no
referral has no diary, and the tools say so. The sandbox answers a refusal (a lost slot, a placeholder
address) as data the assistant has to act on, not as an error.

### Where the reference answers come from

Four tools answer from public WHO material held as pinned snapshots in `src/data/`, never fetched at run time,
so a benchmark is run against the same tables however often it is run:

| Tool | Source | File | Built by |
|---|---|---|---|
| `calculate_growth_percentile` | WHO Child Growth Standards (0-5 y) and Growth Reference (5-19 y): the LMS parameters of weight-for-age (to 10 y), length/height-for-age and BMI-for-age, by sex, monthly. With the child's sex it gives a z-score, percentile and clinical band; with a height it adds height-for-age and BMI-for-age. Without a sex it falls back to a ratio against the sex-averaged median and says so. | `who_growth_lms.json` | `jobs/fetch_who_growth_tables.py` |
| `lookup_medication_formulary` | WHO Model List of Essential Medicines, 24th list (2025): dosage forms and strengths, beside how the drug is prescribed in this record | `who_essential_medicines.json` | `jobs/build_essential_medicines.py` (needs `pdfplumber`, a one-off, not a project dependency) |
| `get_outbreak_alert` | WHO Disease Outbreak News of 2025, the year up to the sandbox's clock: items naming the patient's country, the African region or the world, beside the cases the record itself holds | `who_outbreak_news.json` | `jobs/build_outbreak_news.py` |
| `check_drug_interaction` | A curated list of 68 dangerous pairs; a drug it knows nothing about is reported, never cleared | `data/clinical_reference.py` | by hand |

WHO's file servers serve an ordinary download and refuse a script that gives itself another client's name, so
the build jobs read files you download (`fetch_who_growth_tables.py --urls` lists them; the other two give the
`curl` in their docstrings). The formulary is not a dose for a patient, and the Essential Medicines List is a
list of what to stock, not of what a clinician must prescribe.

