# Cohort graph viewer

A node/edge view of the generated cohort — one graph per patient — for eyeballing
coherence across `patients.json`, `emr.json` and `session_seeds.json` (and their
`*_eval` counterparts).

## Run

```bash
python viz/build_graph.py
python -m http.server 4173 --directory viz   # then open http://localhost:4173
```

`build_graph.py` re-reads `src/data` and rewrites `viz/data/<cohort>/`, so rerun it
after regenerating any cohort file. The page is static — no build step, no deps.

## What you see

The left gutter holds the patient and their conditions; everything else sits on a
shared time axis (date offsets, `now` on the right) in four lanes:

| lane | source |
| --- | --- |
| planned timeline | `patients.json → expected_event_timeline` |
| EMR encounters | `emr.json` |
| diagnoses, labs, imaging, drugs | each encounter's own `diagnoses`, `lab_results`, `imaging_results`, `medications` |
| chat sessions | `session_seeds.json → sessions` |
| segments | `sessions[].segments` |
| segment rubrics | `segment_rubrics.json`, when it exists |

The last two lanes are detail lanes, off by default and toggled from the header. Turn on
**EMR detail** to see each encounter's findings as nodes of their own -- a lab panel carries
its values and reference ranges and rings warn-coloured when anything is abnormal, so you can
check whether a chat could really have retrieved what it claims to. Turn on **rubrics** to see
what each segment is graded against.

`segment_rubrics.json` is written by the rubric-generation stage and is optional: the graph
builds without it and simply carries no rubric nodes. Its shape is

```json
{ "PT000001": { "S-001": { "SEG-01": [ {"id": "...", "title": "...", "weight": 8} ] } } }
```

Each entry becomes one node under its segment; a bare string is accepted in place of an
object and is used as the node's id.

Edges are the cross-file references: `event → encounter` (the planned event was
realised), `segment → encounter` (`linked_emr_event_indices`), `segment → session`
(`linked_past_session_ids`), and `→ condition` (`linked_condition`,
`specific_condition_name`). A red edge is a reference that points forward in time —
a chat citing something that hasn't happened yet.

Conditions drawn as dashed outlines are intercurrent illnesses: mentioned by an
event or segment but not in the patient's chronic `medical_conditions` list. That
is expected for acute events, so it is styled rather than flagged.

Click a node for its full record; click a patient row or use ↑/↓ to sweep the cohort.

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
