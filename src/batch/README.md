# batch

The batch package runs any of the generation stages under `jobs/` on
[Doubleword's Batch API](https://docs.doubleword.ai/inference-api/batch-inference)
instead of OpenAI's own. It reuses the stage's own request builder and result
parser, so the only thing that changes is the provider. The stage decides what
one request is and where the results go. For `event_timeline`, one request is
one planned encounter and one result is one `EMRTimelineEvent` merged into
`data/emr.json`.

```
batch/
  run.py                # CLI: build | submit | collect
  stage.py              # finds a stage's build_requests() and parse_and_merge()
  response_format.py    # turns a Pydantic model into a strict JSON schema
  batch_input.py        # builds the request lines and writes them as JSONL files
  doubleword_api.py     # every call to the inference API
  reasoning.py          # saves reasoning traces to data/<stage>_reasoning.json
  send_one_request.py   # sends a single request, without the batch queue
```

## Running it

Set `DOUBLEWORD_API_KEY` in your environment or in the repo root `.env`, then run
from `src/`:

```sh
# Write the JSONL only, so you can look at it before spending anything.
uv run python -m batch.run build --limit 5
# -> Wrote 5 event_timeline requests across 1 file(s) in .../data/batch_runs/20260811T120000Z:
#       batch_input_00.jsonl: 0.3 MB

# Build, upload, and start one batch per input file.
uv run python -m batch.run submit
# -> Submitted 2 batch(es). Collect with:
#       uv run python -m batch.run collect .../data/batch_runs/20260811T120000Z --wait

# Download the results and merge them in.
uv run python -m batch.run collect .../data/batch_runs/20260811T120000Z
# -> [batch_input_00.jsonl] IN_PROGRESS -- skipped; collect again later, or pass --wait.
```

Submit and collect are separate because a batch can take hours. The batch ids
are saved to `batch_state.json` in the run directory as each batch starts, so
you can collect from a fresh shell days later. Add `--wait` to collect to poll
until the batches finish.

Every run has its own timestamped directory under `data/batch_runs/`, holding
the input files, the batch ids, the downloaded results, and any per-request
errors the API reported.

## Choosing the stage and the schema

`build` and `submit` default to the `event_timeline` stage and the
`GeneratedEncounterNote` schema. Pass `--stage` and `--schema` to run a
different generation task:

```sh
uv run python -m batch.run submit --stage rubrics --schema schema.rubrics:SessionRubricSet
uv run python -m batch.run submit --stage eventplan --schema schema.EMR:EncounterPlanItem
```

`--stage` accepts any directory under `jobs/` that has a `build_batch_input.py`,
and `--help` lists the ones you have. The runner then calls `build_requests()`
from that file and `parse_and_merge()` from the stage's `parse_batch_output.py`,
which is the naming every stage already follows.

`--schema` names the Pydantic model the reply must match, written as
`module:ClassName`. The model is converted to a strict JSON schema, which the
API enforces during generation. Pick the model the stage's parser validates
against, or the two will disagree.

`collect` takes no `--stage`, because it reads the stage back from
`batch_state.json` in the run directory. A collect can't be pointed at the
wrong stage.

## Notes

Requests are split across several input files because Together caps an input
file at 100 MB, and the full `event_timeline` cohort of about 2800 requests is
larger than that. The cap used here is 40 MB, since uploads near the limit time
out on a slow connection.

Reasoning traces are stored in `data/<stage>_reasoning.json`, keyed by
`custom_id`, so the file the stage writes holds only the generated data.

When a batch stays at 0% and you want to know whether the model, the parameters
or the schema is the problem, send one request on its own:

```sh
uv run python -m batch.send_one_request --index 0
uv run python -m batch.send_one_request --stage rubrics --schema schema.rubrics:SessionRubricSet
uv run python -m batch.send_one_request --index 0 --plain-json  # skip the strict schema
```
