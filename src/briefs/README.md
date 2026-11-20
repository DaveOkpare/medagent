# briefs

Rewrites every chat segment's director's brief on Anthropic's
[Message Batches API](https://platform.claude.com/docs/en/build-with-claude/batch-processing),
and keeps the rewritten briefs in a file of their own until they are joined into the corpus.

```
briefs/
  run.py             # CLI: build | submit | collect | apply | split | join
  batch_messages.py  # one request per segment: model, cached system prompt, reply schema, chunking
  batches.py         # every call to the Message Batches API -- the only module that needs a key
  quoted_recap.py    # the one span a rewritten brief has to hand back word for word
```

The prompt, the context blocks and the `custom_id` are the ones `jobs/segment_details` already
writes. What is new here is the provider, the cached system prompt, the quoted-recap contract, and
a briefs file the rewrite lands in before the corpus changes.

## Why the briefs get a file of their own

A segment's `details` is 39.8M characters over 16,672 segments -- 60% of `session_seeds.json` and
57% of `session_seeds_eval.json`. Rewriting each brief into a unique full story makes both files
bigger, not smaller, and `session_seeds.json` is already 54.9 MB against GitHub's 50 MB
recommendation. Measured, the split is what fixes that:

    session_seeds.json        54.9 ->  22.4 MB   segment_details.json       33.2 MB  (14,222)
    session_seeds_eval.json    9.2 ->   4.0 MB   segment_details_eval.json   5.3 MB  (2,450)

So `collect` stores the accepted briefs in `data/segment_details.json` and
`data/segment_details_eval.json`, keyed by the segment's own address:

    "PT000017|S-019|SEG-01": "SETTING: ...\n\nTRANSITION: ..."

The triple is the only safe address. `segment_id` takes four distinct values across the main
cohort's 14,222 segments, 8,544 of them `SEG-01`, and `session_id` forty-five, so neither names a
segment on its own; the triple is distinct for all 16,672. `data/segment_details.py` builds and
reads an address, takes the briefs out of a cohort's conversations and puts them back, and the
pair round-trips.

`split` and `join` move the briefs between the two files without rewriting anything, and are each
other's inverse. They are offered rather than applied: 452 sites in `src`, `tests` and `viz` read
a segment's `details` directly, and they would read it through `data.segment_details.read` once
the briefs live apart. Until those sites are migrated, split only to measure, and `join` after --
`split` reads the corpus back through `read` and refuses if the briefs it took out do not come
back unchanged.

`apply`, by contrast, joins only the *rewritten* briefs in, and re-attaches each segment's
addenda as it goes.

## Running it

Set `ANTHROPIC_API_KEY` in the environment or in the repo root `.env`, then run from `src/`:

```sh
# Write the requests and price them. Calls nothing, needs no key.
uv run python -m briefs.run build --limit 5

# Build and start one batch per 2,000 requests.
uv run python -m briefs.run submit

# Check every reply and store the briefs that pass.
uv run python -m briefs.run collect ../src/data/brief_runs/20261111T120000Z --wait

# Join the stored briefs into the conversations.
uv run python -m briefs.run apply

# Move every brief out of the conversations into the briefs file, and back again.
uv run python -m briefs.run split
uv run python -m briefs.run join
```

`submit` and `collect` are separate because a batch runs for up to 24 hours; the batch ids are
written to `batch_state.json` in the run directory as each one starts, so a collect from a fresh
shell days later finds them. Results come back in no particular order and are read by `custom_id`,
never by position.

`collect` and `apply` are separate because 39.8M characters of new prose is the input to every
other pass and to the whole verifier suite. Landing it in a file of its own first means a
half-finished batch, a rejected brief or a second run costs nothing, and the corpus changes once,
in one step, when the rewrite is complete and has been read.

## What a brief is rejected for

A reply is stored only if it is usable, and rejected otherwise, so a bad generation costs coverage
rather than quietly corrupting the corpus. `jobs/segment_details/parse_batch_output.brief_problems`
owns most of the rules -- the six paragraphs present, in order and each inside its word range (the model returns them as six JSON fields, `setting` to `tools`, which `brief_from_fields` joins into the labelled paragraphs stored above); no app,
platform or product; no ambulance or emergency-number language on a segment whose escalation does
not call for it; no reference forward to a session or segment that has not happened yet. On top of
those, `collect` rejects a reply that is not the JSON object it was constrained to, one that
answers for a different segment than the request asked about, and one that fails the quoted-recap
rule below.

Rejections are written to `rejected.json` in the run directory, by `custom_id`, which is what a
retry run resends.

## The quoted-recap contract

5,265 briefs quote an earlier visit's `encounter_summary` word for word, under one of three
openers -- `Back then:`, `what actually happened then:`, `Context:` -- and
`let_a_brief_quote_the_visit_it_cites` keeps that quote equal to the visit the segment cites.

A rewrite that paraphrased the visit instead would not break anything loudly. It would retire that
invariant by construction, and `test_a_brief_quotes_the_visit_it_cites` would begin failing by
design rather than by fault. So the contract is settled before the job runs rather than discovered
after 16,672 briefs come back: **where a segment cites a visit, the rewritten brief quotes that
visit's recap verbatim under one of the three openers.** The rule is in the system prompt and
checked on the way back, because a rule only told is a rule only hoped for.

A recap carrying double quotes of its own is quoted with those inner quotes written as single
quotes, which is how 161 briefs already read and how the verifier decides staleness.

The alternative -- paraphrase, and replace the verifier with one that checks the paraphrase against
the chart -- was not taken. The quote is what makes a brief checkable against a record by string
equality, and nothing cheaper grades 5,265 briefs.

## Addenda

A brief may end with a block another pass appended: cultural grounding, a hard-case design note,
financial-pressure framing, or the photo the patient can share. These are hand-written and carry
facts nothing else states, so they are never trusted to a model: `apply` re-attaches them with
`sampling/segment_addenda.details_with_addenda`, which also rewrites the photo block from the
segment's current `available_media` so it can never describe a withdrawn photo. 221 briefs carry
at least one addendum; three carry two.
