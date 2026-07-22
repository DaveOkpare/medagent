# jobs

Batch-generation pipeline for the two stages after patient personas exist
(`data/patients.json`): planning each patient's encounter history, then
expanding that plan into full EMR notes. Uses the [OpenAI Batch API](https://platform.openai.com/docs/guides/batch)
so a run of thousands of requests costs less and doesn't need to hold a
synchronous connection open.

```
jobs/
  common/                   # shared plumbing, no stage-specific logic
    config.py               # BatchJobConfig -- model, base_url, temperature, etc.
    openai_batch_client.py  # thin OpenAI SDK wrapper (submit/poll/download)
    pipeline.py             # generic submit_stage()/collect_stage()
    prompt_utils.py         # splits "System: .. / User: .." templates; JSON-array wrap helper
    patient_fields.py       # flattens a patients.json record for prompt .format()
    io_utils.py             # JSONL read/write, timestamped run directories
  eventplan/                # Stage 1: PatientBiodata -> List[EncounterPlanItem]
    build_batch_input.py
    parse_batch_output.py
    run.py                  # CLI: submit | collect
  event_timeline/           # Stage 2: EncounterPlanItem + PatientBiodata -> EMRTimelineEvent
    build_batch_input.py
    parse_batch_output.py
    run.py                  # CLI: submit | collect
```

Each stage's `run.py` is a two-command CLI, matching the Batch API's
submit-now-collect-later shape:

```sh
python src/jobs/eventplan/run.py submit
# -> [eventplan] Submitted batch batch_abc123 (253 requests). State saved to
#    src/jobs/eventplan/runs/20260719T120000Z/batch_state.json

python src/jobs/eventplan/run.py collect src/jobs/eventplan/runs/20260719T120000Z
# -> [eventplan] Batch batch_abc123 status: in_progress
# (run again later, or pass --wait to block and poll until it finishes)

python src/jobs/eventplan/run.py collect src/jobs/eventplan/runs/20260719T120000Z --wait
# -> [eventplan] Batch batch_abc123 status: completed
# -> [eventplan] Merged 253 validated result(s). 0 parse/validation error(s).
```

Once `eventplan` has filled in `expected_event_timeline` for the patients you
want, run `event_timeline` the same way -- it reads `expected_event_timeline`
+ `data/emr.json` to find which planned encounters don't have a generated
note yet, and only requests those:

```sh
python src/jobs/event_timeline/run.py submit
python src/jobs/event_timeline/run.py collect <run_dir> --wait
```

Both stages are safe to re-run: `eventplan` only targets patients with an
empty `expected_event_timeline`, and `event_timeline` only targets encounters
missing from `data/emr.json` (matched by `metadata.event_index`), so a
partially-failed batch can just be submitted again for the remainder.

## Configuration

`jobs.common.config.BatchJobConfig` — pass an instance into `submit()`/`collect()`
to override any field; defaults shown:

```python
class BatchJobConfig(BaseModel):
    model: str = "gpt-5.5"
    base_url: Optional[str] = None  # point at Azure OpenAI / OpenRouter / a self-hosted
                                     # OpenAI-compatible gateway instead of api.openai.com
    api_key_env: str = "API_KEY"    # which env var holds the key for that endpoint
    temperature: float = 0.9
    max_output_tokens: int = 4000
    completion_window: Literal["24h"] = "24h"
    response_format: Optional[dict] = {"type": "json_object"}  # set None if the target
                                                                 # provider doesn't support JSON mode
```

Set `API_KEY` (or whatever `api_key_env` points at) before running `submit`/`collect`. A repo-root
`.env` file works too -- `jobs.common.openai_batch_client.get_client()` loads it automatically via
`python-dotenv` (a real environment variable, if already set, takes precedence over `.env`'s value).
See `.env.example` for the expected variable name.

`base_url` is how this reaches "other platforms": the OpenAI Python SDK is a
plain HTTP client, so any endpoint that implements `/v1/files`, `/v1/batches`,
and `/v1/chat/completions` with OpenAI-shaped payloads works as a drop-in --
Azure OpenAI, OpenRouter, or a self-hosted gateway in front of another model.
If your target only exposes synchronous chat completions (no batch endpoint),
this submit/collect flow won't work there; call
`jobs.common.openai_batch_client.build_chat_request(...)["body"]` per record
through a normal synchronous client loop instead.

## Design notes

- **Structured output, pragmatically.** Full OpenAI Structured Outputs
  (`json_schema` + `strict: true`) would need every Pydantic model here
  (deeply nested, several `Union`s, many `Optional` fields) converted into an
  OpenAI-strict-compatible schema -- a real engineering project on its own,
  and unlikely to be honored identically by a non-OpenAI endpoint anyway.
  Instead: prompts carry the schema contract in plain instructions, requests
  use plain `json_object` mode (broadly supported) for "must be valid JSON,"
  and each stage's `parse_batch_output.py` is the actual enforcement layer --
  every response is validated against the real Pydantic model
  (`EncounterPlanItem` / `EMRTimelineEvent`) before being merged, and
  anything that fails validation is reported, not silently accepted.
- **`event_timeline` requests are independent, not chained.** A Batch API
  request can't see another request's output, so per-encounter continuity
  (medication carried forward, no diagnosis reversals) is carried by handing
  every request the patient's *entire* encounter plan up front (already fully
  known from Stage 1) with items above/below the current `event_index`
  labeled PAST / FUTURE-for-context-only -- see
  `event_timeline/build_batch_input.py:build_prior_summary`. This trades a
  little exactness (an exact prior lab value) for full parallelism. For
  tighter continuity, submit one `event_index` at a time across the whole
  cohort and feed each round's downloaded notes into the next round's
  prior-summary text instead of running the whole plan in one submission.
- **Prompts are the single source of truth in `src/prompts/prompts.py`,
  not duplicated here.** `ENCOUNTER_PLAN_PROMPT` and `EMR_ENCOUNTER_NOTE_PROMPT`
  live there; this package only supplies the values that fill them in
  (`jobs/common/patient_fields.py`) and the request/response plumbing.
- **`EncounterPlanItem.severity` (`SeverityLevel`) is the explicit dial behind
  `care_setting`.** `AcuityLevel` says what *kind* of presentation an encounter
  is (new/subacute/chronic-stable/chronic-decompensated); `severity` says how
  sick the patient is at it, and is what actually justifies Outpatient vs.
  Emergency vs. Inpatient vs. ICU (STABLE/MILD -> Outpatient; SEVERE ->
  Emergency/Inpatient; LIFE_THREATENING -> Emergency/ICU). The prompt also
  requires any Inpatient/ICU entry to either chain directly off a same-condition
  Emergency (or Inpatient/ICU) entry within ~3 days -- one hospitalization
  episode compressed into 2-3 tightly-clustered `EncounterPlanItem`s, not one
  row per hospital day -- or be explicitly framed as an elective admission.
- **`eventplan/parse_batch_output.py:validate_plan_sequence` is a second,
  list-level validation pass** beyond per-item Pydantic validation (which can't
  see across items). It checks `event_index` contiguity, `planned_date_offset`
  monotonicity (parsed via regex into a comparable day count), `linked_condition`
  provenance, severity/care_setting plausibility, and the escalation-chain rule
  above. A plan that fails any of these is reported alongside per-item parse
  errors and not merged into `patients.json` -- same "report, don't silently
  accept" pattern as schema validation.
