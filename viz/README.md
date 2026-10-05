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

### Semantic checks

`semantic_checks.py` adds rules about whether a record is believable, not just well-formed.
Each is a pure function over one patient; the term lists, drug limits and growth medians it
reads live in `clinical_rules.py`, so a false positive is fixed by editing a table. Tests are in
`tests/test_viz_semantic_checks.py`.

| code | severity | meaning |
| --- | --- | --- |
| `sex_mismatch` | error | female-only diagnosis, ICD code or history for a man, or male-only for a woman |
| `age_mismatch` | warn/error | diagnosis outside its age range (febrile seizure at 40, menopause at 30, pregnancy under 10) |
| `wrong_age_template` | error/warn | newborn wording in an older patient's note, workplace wording in a child's |
| `one_time_illness_repeated` | error/warn | measles, mumps, Marburg, birth asphyxia… recorded or presented as a second episode |
| `after_fatal_illness` | error | encounters or chats after clinical rabies |
| `before_birth` | error | records dated before the patient was born |
| `sequela_without_cause` | warn | amputee rehab, post-polio, post-TB, post-stroke with no cause earlier in the record |
| `pregnancy_unrecorded` / `pregnancy_timeline` | warn/error | delivery after visits that never mention the pregnancy; two deliveries months apart |
| `child_weight_swing` / `child_weight_implausible` | warn | child weight off the WHO growth curve, or swinging between close visits |
| `infant_history_overload` | warn | infant with more encounters + sessions than weeks of life |
| `catastrophe_cluster` | warn | ≥4 unrelated life-threatening/ICU encounters in a year for a mostly healthy patient |
| `duplicate_note` | warn | encounter note identical to an earlier one |
| `chronic_list_gap` / `listed_condition_unseen` | warn/info | long-term diagnosis missing from the chronic list; listed condition never seen in the EMR |
| `clinician_placeholder` / `clinician_many_roles` / `clinician_cross_country` | warn/info | placeholder names, one name in many specialties, one name across 4+ countries |
| `non_endemic_malaria` | warn | malaria where there is no transmission and no travel |
| `template_artifact` | warn/info | "underwent surgery with <symptom>", stuttered words |
| `unsafe_dose` | error | above adult daily maximum, or child mg/kg far outside range (incl. artemether bands) |
| `unsafe_prescribing` | warn/error | beta-blocker in asthma, nimodipine without SAH, TDF in CKD ≥3b, metformin in ESKD, two SSRIs, pregnancy-unsafe drugs, antiepileptic after SJS/TEN |
| `stale_emr_link` | warn | look-back segment cites a >1-year-old encounter when a newer one for the same condition exists |
| `stale_acute_link` | warn | look-back segment revisits a one-off acute visit from >2 years before |
| `emergency_links_stable_visit` | warn | severe presentation cites a stable visit while a recent flare exists |
| `new_but_recorded` | warn | "new, previously unreported" presentation of a long-term problem already on record |
| `triage_mismatch` | warn/info | severity and expected outcome far apart |
| `attack_mismatch` | warn | booking-refusal attack on a segment with nothing to book |
| `topic_fixation` | info | one topic in ≥6 segments, or one encounter cited by ≥6 |
| `self_report_while_incapacitated` / `self_consult_with_dementia` | warn/info | patient types through their own coma or seizure; self-consult with dementia on record |
| `consultation_mismatch` / `household_mismatch` | warn | proxy type that does not fit the age; elder living with own parents |
| `copied_lab_panel` | warn | a panel with abnormal results identical, value for value, in 3+ patients, or within 10% in 5+ patients when its abnormal results span 3+ analyte families |
| `emergency_visit_unlinked` | warn | life-threatening dispatch chat citing nothing although its visit (same condition, within 14 days) is on file |
| `identity_mismatch` | error | note ("Rose, a 53-year-old…") or chat ("Ifrah asks…") names someone other than the patient |
| `future_citation` | error | chat cites a visit dated after it when both dates are exact to the day (the structural check allows a day of slack) |
| `lab_contradiction` | warn | haematocrit far from 3× haemoglobin, or haemoglobins 3+ g/dL apart in one visit with no transfusion or bleed to explain them |
| `date_leak` | warn | also: written calendar dates ("28 Sep 2026", "09/27/2024") |
| `copied_lab_panel` | warn | also: 3+ abnormal results identical, value for value, in 5+ patients whatever the normal ones say |
| `sex_mismatch` (labs) | error | pregnancy or cervical test in a man; PSA or semen test in a woman |
| `date_leak` | warn | calendar date or generator offset ("from index encounter") written into a note |
| `stated_age_mismatch` | warn | note gives an age more than 1.5 years off the patient's age at the visit |
| `adult_drug_in_child` | error | sulfonylurea in a child's record with no diabetes to explain it |
| `emergency_without_record` | warn | life-threatening dispatch with no hospital visit within 14 days |
| `emergency_links_stable_visit` | warn | also: severe presentation resting only on stable visits over 2 years old |
| `pregnancy_timeline` | error | also: gestation dates a conception before a delivery or eclampsia more than 3 days earlier |
| `repeat_first_episode` | warn | an illness the patient has already had, written as a first episode: the earlier one denied or never mentioned |
| `note_contradicts_observation` | warn | the note writes a pulse, pressure, temperature, breathing rate or saturation the record does not hold |

Date comparisons allow 3 days of slack so that equivalent spellings (`-2 years`
vs `-24 months`) do not register as regressions.
