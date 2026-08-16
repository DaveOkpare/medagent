# Cohort graph viewer / editor

A node/edge view of the generated cohort — one graph per patient — for eyeballing
coherence across `patients.json`, `emr.json` and `session_seeds.json` (and their
`*_eval` counterparts), with in-place editing of what you find.

## Run

```bash
python viz/server.py            # http://localhost:4173 — view and edit
```

The server loads the cohort files once (they are large), serves the page, and
writes edits back to `src/data`. It runs `build_graph.py` for you if there is no
graph data yet; rerun `python viz/build_graph.py` by hand after regenerating a
cohort outside the app. Stdlib only — no build step, no dependencies.

Serving the folder statically instead (`python -m http.server --directory viz`)
still works and gives you the read-only viewer; the editing controls stay hidden.

## What you see

The left gutter holds the patient and their conditions; everything else sits on a
shared time axis (date offsets, `now` on the right) in four lanes:

| lane | source |
| --- | --- |
| planned timeline | `patients.json → expected_event_timeline` |
| EMR encounters | `emr.json` |
| chat sessions | `session_seeds.json → sessions` |
| segments | `sessions[].segments` |

Edges are the cross-file references: `event → encounter` (the planned event was
realised), `segment → encounter` (`linked_emr_event_indices`), `segment → session`
(`linked_past_session_ids`), and `→ condition` (`linked_condition`,
`specific_condition_name`). A red edge is a reference that points forward in time —
a chat citing something that hasn't happened yet.

Conditions drawn as dashed outlines are intercurrent illnesses: mentioned by an
event or segment but not in the patient's chronic `medical_conditions` list. That
is expected for acute events, so it is styled rather than flagged.

Click a node for its full record; click a patient row or use ↑/↓ to sweep the cohort.

The **discussion-type** dropdown filters on `segments[].discussion_type`: the patient
list narrows to patients who have that type, and inside the selected patient the
matching segments, the sessions containing them, and the conditions those segments
are about stay lit while everything else dims. Planned events and EMR encounters are
never dimmed — they are the timeline you read the conversation against. Tick **hide
non-matching** to drop the dimmed nodes entirely.

## Editing

Selecting a segment, session, planned event, EMR encounter or the patient opens a
form on its underlying record. Enum-ish fields (discussion type, category, acuity,
severity, outcome, triage, tools, care setting…) suggest values already used
elsewhere in the cohort; list fields take one value per line; nested structures
(vitals, notes, labs, medications, key highlights) are edited as JSON and are
validated before they can be queued.

Nothing is written when you press **queue change** or **queue delete** — edits pile
up in a queue at the bottom of the panel, and the affected nodes are outlined in the
graph (blue for an edit, dashed red for a delete). The queue survives a page reload
and is kept per patient, so you can queue work on several patients before applying
any of it.

- **preview** — dry-runs the whole queue on the server and reports exactly what would
  change, cascades included. Nothing is written.
- **apply** — asks for confirmation, then writes. Each touched file is copied to
  `viz/backups/<timestamp>-<cohort>/` first, the change is appended to
  `viz/edits/audit.jsonl`, and the patient's graph and coherence checks are rebuilt
  immediately so you see the result of the edit.
- **discard** — drops the queue.

Both `viz/backups/` and `viz/edits/` are gitignored; the last 15 backups are kept.
If a cohort file changes on disk behind the server's back, apply refuses with a 409
rather than overwriting — restart the server to pick up the new file.

### Cascades

Deletes are not surgical removals; the engine keeps the three files consistent:

| you delete | it also does |
| --- | --- |
| a segment | renumbers the remaining `SEG-` ids, recomputes `total_turns`, prunes `tool_list` to what the remaining segments need |
| the last segment of a session | deletes the session too, strips it from every `linked_past_session_ids`, promotes another session to `is_current` if that one was current |
| a session | the same reference stripping and `is_current` repair |
| a planned event | deletes the matching EMR encounter, strips the index from every `linked_emr_event_indices`, resyncs `expected_num_encounters` |
| an EMR encounter | leaves the planned event in place; flips `has_clinical_notes` to false if that was the last encounter |

`event_index` is deliberately never renumbered — segments cite events by that
number, so renumbering would silently repoint every citation. Segment ids carry no
references, so they are renumbered.

A field can only be written if it already exists on the record, so a mistyped key is
reported as rejected rather than quietly adding a new field to the data.

## Checks

`build_graph.py` runs these while flattening; each becomes a badge on the patient
row, a ring on the node and an entry in the right-hand panel. Filter the cohort by
code with the header dropdown.

| code | severity | meaning |
| --- | --- | --- |
| `encounter_without_event` | error | EMR encounter with no matching `event_index` |
| `event_without_encounter` | warn/info | planned event never made it into the EMR |
| `event_dates_unordered` | error | planned dates run backwards against `event_index` |
| `event_index_duplicate` | error | repeated `event_index` |
| `dangling_emr_ref` / `dangling_session_ref` | error | segment cites something that does not exist |
| `future_emr_ref` / `future_session_ref` | error | segment cites an encounter/session dated after its own session |
| `self_session_ref` | error | segment lists its own session as a past session |
| `missing_emr` / `unexpected_emr` | error/warn | `has_clinical_notes` disagrees with the EMR |
| `date_drift` | warn | planned vs recorded date more than 45 days apart |
| `setting_mismatch` / `condition_mismatch` / `severity_mismatch` | warn/info | plan and EMR disagree about the same encounter |
| `count_mismatch` | warn/info | `expected_num_encounters` vs actual |
| `vitals_drift` | warn | encounter weight/height far from the patient's baseline (height only for adults) |
| `vitals_jump` | warn | weight moves >10 kg between encounters less than 3 months apart |
| `current_session` | error/warn | not exactly one `is_current` session |
| `empty_session` | error | session with no segments |
| `session_dates_unordered` | warn | session `date_offset`s out of order |
| `tool_list_gap` | warn | a segment needs a tool the session's `tool_list` omits |
| `turn_count_mismatch` | info | `total_turns` vs the sum of `estimated_turns` |
| `theme_mismatch` | info | session themes match no segment `discussion_type` |

Date comparisons allow 3 days of slack so that equivalent spellings (`-2 years`
vs `-24 months`) do not register as regressions.
