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

Traces, per-session scratchpads and one patient-state ledger per patient
(`<mrn>.patient_state.json`) are written to `--output-dir`. Tasks run by patient, then in the order the
patient's sessions were held; run a patient's sessions one after another into the same directory.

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

### What the tools can see: the record up to the chat

Nobody in a conversation knows anything dated after it, so the tools read the record as of the session's own
day. Each stored task carries its session's `date_offset` (`clinical.build_tasks`); `Sessions.runner_for` turns
it into `days_ago` (the corpus's 30-day months and 365-day years) on the `Task`, `Runner` hands it to the
`SessionStore`, and every tool that reads a patient's record sends it as the `X-Session-Days-Ago` header (with
`X-Session-Id` for `recall_past_conversations`). The sandbox (`sandbox/api.py`, `sandbox/session_clock.py`) then
leaves out every visit, result, prescription, observation, note, outbreak case, WHO news item and past session
dated after that day. A visit dated on the chat's own day is visible only if the conversation follows it (1,000
segments link one). The corpus cannot order a day's visits, but the chart can, so the task also carries
`max_linked_visit` (the highest event index among the visits the session links, 0 for none), the tools send it
as `X-Session-Max-Linked-Visit`, and of the visits dated the chat's day the sandbox shows those up to it and
hides the rest, with their labs, prescriptions, observations and notes. A session that links no visit sees none
of its own day's visits. A past session of the same day is visible when its id is lower. Outbreak cases are
other patients' and count only the days before the chat.
An encounter, lab order or visit index that exists but is later gets the same "not found" an absent one gets.
A task file with no `date_offset`, or a call with no header, is not cut. The appointment diary and
`lookup_medication_formulary` (a prescribing pattern across all patients, not anyone's record) are not cut.

### One patient state across a patient's sessions

`update_user_data` and `get_user_data` keep one state per patient, not per session. The `SessionStore` of a
session starts from the state the patient's earlier sessions ended with, and writes its own back to the
ledger as it changes (`agentinstruct/state_ledger.py`). "Earlier" is by day, then by session id, because 138
patients have an S-001 dated after their S-002. A session never reads a later one's state, a patient's
state never reaches another patient, and `Runner.reset()` (or running a session again) restores the state as it
stood before that session and forgets the entries of later sessions, which have to be run again. Each field
still replaces what it held; forgetting a field is an explicit empty write.

### A photo arrives as a chat attachment

A segment that offers the patient a photo (`available_media`, 120 of 14,222 segments in the main cohort and 24
of 2,450 in the eval cohort, each also mandating the image tool) carries it in the task file as the harness's
filename and the patient's own words for it. The patient is told only how the photo looks and to write
`[photo]` where it attaches it; its brief never names the file. The `Runner` finds the tag, uploads the file
(`POST /attachments`: session, patient, filename) and shows the assistant `[Photo attached: att_7f3a2c91]`
in its place: an id derived from session, patient and file (so a replay is shown the same id) and nothing
else. The assistant opens it with its image tool, `attachment_id`, which the sandbox answers only in the session
that uploaded it and for that patient (`GET /patients/{mrn}/attachments/{id}/analysis`, `X-Session-Id`);
any other id is `NO_IMAGE_FINDING`, "no such attachment". Uploads live in a SQLite file beside the record
database (`MEDAGENT_ATTACHMENTS_DB`), so a sandbox restarted mid-session, or a second worker, still opens
them. A patient who never sends the tag leaves the mandated image tool uncalled,
which `clinical.outcome` reports as a missing tool. The judges read the transcript with the marker the
assistant saw, not the tag.

### Each judge rules with its own part of the brief

The patient agent reads the patient's paragraphs of the segment's brief and never its rubrics. Each judge gets
its own view as well, under `BRIEF FOR THIS SEGMENT` in the segment context it is handed beside the decided
facts: the patient judge the setting, transition, conversation and patient paragraphs, the assistant judge the
setting, conversation, outcome, assistant and tools paragraphs (`jobs/segment_details/views.py`). The trace
judge reads the transcript alone. A brief with no labelled paragraphs (an old template brief) gives an empty
view, and the judges then have the decided facts alone. Both judge prompts say to judge behavior against the
brief and never to demand its wording.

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

