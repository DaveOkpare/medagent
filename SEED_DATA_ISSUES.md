# Seed-data issues

Analysis of the chat sessions and segments (`session_seeds*.json` with `segment_details*.json`)
against `patients*.json`, `emr*.json` and the lab sidecars, and what was done about each finding.

**Snapshot:** 2026-11-17 (updated after the category-profile round), `9a78d42` plus the working tree (uncommitted: this round's passes and the
other session's `let_a_repeated_result_be_the_one_its_visit_measured`, `let_a_stay_show_the_chart_it_was_watched_on`
and their data). The first version of this file (2026-11-15) was taken on `8f9fe3e`. The corpus is shared, so a
count marked *moving* may have changed since.

Method: every file read through `data.corpus_files.read`; the repo's own audits run read-only; every
count below re-measured on the working tree before it was trusted. "Template" means one generator rule
that repeats; "slip" means one record.

## Status of the first round's 13 issues

| # | Issue | Status |
| --- | --- | --- |
| 1 | HDL below 0.7 mmol/L (220 of 593 panels) | **Fixed**, 269 panels |
| 2 | Partial lab panels (19) | 4 train fixed; 15 eval refuted (serial monitoring) |
| 3 | EMR stays and reused panels | Fixed by the other session's uncommitted work; 1 finding left, refuted |
| 4 | Persona twins (74 in 32 groups) | Refuted: the priced residue of the working-life pass |
| 5 | Care plans for an untraced condition | Fixed by `9a78d42` (71 to 15); the 15 are refuted |
| 6 | Specialists at primary health centres | Fixed: `d2b3d44`, then 138 more; 9 outreach visits and 71 paediatricians seeing a child stay |
| 7 | Category label does not fit the age (22 train, 4 eval) | 12 fixed (7 dementia at 54); the rest are guideline questions, refuted |
| 8 | "Ran out of the tablets" on severe new presentations | **Fixed**, 44 briefs |
| 9 | Link realism | Refuted |
| 10 | Repeated and serial content | Refuted |
| 11 | Urine pregnancy test at 56 | Refuted |
| 12 | Booking confirmed on "detail clarified" | Refuted: a rubric question |
| 13 | Policy calls | Refuted |
| tooling | `audit_emr_content` writes; `backfill_past_session_summaries` ignores flags; two quote passes disagree | Fixed (first two); third already fixed in `82959cc` |
| new | 29 midwives and 1 clinical officer titled "Dr." | **Fixed** |

## What checks clean

| Check | Result |
| --- | --- |
| Briefs per segment | 14,222 train and 2,450 eval, none missing or orphaned |
| Lab lists vs visits | lengths match; no raw `details` or `lab_results` left |
| Round trip of the 8 split files | byte-identical |
| Linked indices | all resolve by `event_index`; 0 point forward in time |
| `audit_session_seeds`, `audit_persona_realism`, `audit_emr_content` | 0 unresolved, 0 flagged |
| `audit_emr_detail` | 1 finding (PT000031's capillary glucose, a settled sliding scale: refuted) |
| Abnormal flag vs number and range, every lab result | 0 disagree |
| `audit_clinical_correlation` | 15 findings (0 train, 15 eval), all one burns admission and one abbreviated liver panel |
| HDL | 0 lipid panels with an HDL below 0.7 mmol/L (27 mg/dL), whatever the panel is called |
| LDL vs non-HDL | 0 panels with an LDL above their non-HDL |
| Session structure | one current session per patient, sessions oldest-first, no duplicate ids, every segment timed |
| `audit_eval_cohort` | schema valid, 0 leakage, 0 unresolved, 0 severe visits at an outpatient clinic |
| Triage vs `derive_expected_outcome`, live presentations | 0 mismatches |
| Waived educational segments | every one names whom the question is for |
| Stated ages vs the age on the visit day | 2,651 "N-year-old" phrases, 0 outside the visit day's two whole years |
| Author titles | 0 nurses, midwives or clinical officers titled `Dr.` |
| Brief diversity | all 14,222 train and 2,450 eval briefs distinct after masking name and topic |
| Anthropometrics | 0 extreme adult BMIs; 1 adult at 131 cm (PT000584, 18) |

`audit_session_seeds_v2` (train cohort) now reports 1,345 derivation mismatches, 446 catalog flags, 122 demographic,
15 care-plan lock and 14 critical-severity-too-low; every residual class is accounted for below.

## Full review, 2026-11-17

A fresh pass across the corpus rather than a re-run of the audits. Every probe read through `corpus_files.read`.

| Probe | Result |
| --- | --- |
| Repo audits (`audit_session_seeds`, `_emr_content`, `_eval_cohort`) | 0 unresolved, 0 flagged; eval schema valid, 0 leakage |
| Duplicate names, phones, addresses, across both cohorts | 0 |
| Identical note text across patients | 0 |
| Placeholders (`{x}`, TODO, lorem, `<x>`) in notes or briefs | 0 |
| Pronoun of the patient vs sex, notes (age 16+) and briefs | 0 |
| Vitals outside physiologic bounds | 12 and all clinical: infants in neonatal septic shock (BP 49/29) and two respiratory rates of 72 in children |
| Labs outside physiologic bounds (Hb, K, Na, WBC, platelets) | 22, all unit spellings (cells/µL) or a platelet count of 3 or 4 |
| Duplicate drug in one visit | 230, all a stat dose then a maintenance one, or the two halves of a Parkland formula (each half checks: 4 mL x kg x %TBSA / 2) |
| Timeline vs EMR: setting, severity, offset, count | 0 mismatches |
| Emergency dispatch with no dispatch tool | 14 (12 train, 2 eval) rely on the tool-free "nearest emergency unit" route, by design |
| Chat turn counts and `when` weekday | 1 session plans more turns than it totals (PT000367 S-002); 14 segments plan over 3x their estimate |

### What the review found that is still open

1. **None of the review's small findings is open.** PT000189's bare well-child visit, the three `I10` hypertensive emergencies
   and PT000279's visit order are fixed below; PT000585's Parkland entry was checked and stands (840 mL every 8 hours for
   24 hours is the paediatric 3 mL x 28 kg x 30% TBSA).
2. **Noted, not changed:** diagnosis coding is coarse (90 ICD-10 codes carry six or more distinct names, which is how a
   code is meant to work), and one session (PT000367 S-002) plans more turns than it totals while 14 segments plan over 3x
   their estimate; neither affects a conversation's grading.
3. **Standing, by decision:** 74 persona twins, 15 eval partial panels, the 1,345 derivation conventions, 446 catalog
   flags, the educational waiver, the "detail clarified" booking.

## Fixed

### Dementia at 54, and administrative requests in eval

The 7 dementia segments of PT000381 and PT000409 (53.3 to 53.8 on the day) are filed under Chronic Disease & NCD
Management, the one category the condition's profile allows with no age gate; Geriatric starts at 55 and so does the
profile. `let_the_eval_cohort_ask_for_administrative_help` recasts 30 eval Educational Inquiry segments as
administrative requests (8 appointment scheduling, 8 lab result retrieval, 7 record privacy, 7 follow-up scheduling),
because the held-out cohort held none and `ADMIN_TASK_COMPLETED` was never graded. A recast, not an addition: a
segment added to a session moves its turn count, clock and difficulty band. The last conversation on a topic is never
a donor, so no topic or cultural belief was lost (512 eval topics became 516). Category, condition, complexity,
outcome, triage, tools, brief, themes and tool list are re-derived by the corpus's own functions, the 677 graded
sessions were re-scored and re-banded (the counts hold at 234/467/545/312), and the recaps were rebuilt. 33 tests.

### The visit index (a pass that had gone stale)

`offer_the_visit_index` had been parked as unapplied. Applying it as written widened `tool_list` for three sessions,
which every other session derives from what its segments require, so the pass now offers the index, the visit and its
records in `supplementary_tools` (4,093 train and 722 eval sessions that could reach for the whole record), asks for the
visit rather than the route where a segment names it, and rebuilds `tool_list` for the sessions it touches.

### Three small slips (found by the review)

`let_a_well_child_visit_be_diagnosed_with_what_it_was_for` codes PT000189's visit 9 (an immunisation round and growth
check, the only visit with no diagnosis) `Z00.1` and `Z23`, the codes the corpus's other routine child checks carry.
`let_a_hypertensive_emergency_carry_its_own_code` recodes three "Hypertensive emergency" diagnoses from `I10` to
`I16.1` and the one sentence that quoted the code. `let_a_chart_be_kept_in_the_order_it_happened` sorts PT000279's two
visits (stored 2 then 1) into event order; its three bookings named the facility of the older visit, and were rebuilt.
26 tests.

### Pregnancy language for a patient it cannot touch (found by the review)

`let_a_pregnancy_not_be_mentioned_for_a_patient_it_cannot_touch` removes the pregnancy clause from 14 note
sentences: a man's "non-pregnant adult male", "pregnancy ... screened for" in a 67-year-old's vomiting work-up,
"pregnancy is not a concern", a vitamin A dose "lower if pregnancy were present"; and eight women of 56 to 91
whose history ended "and she is not pregnant" ("Comfort is not pregnant" at 83). It also removes the vitamin A
parenthetical "(lower daily dosing if pregnant)" from 11 timeline strings and 2 briefs of men. Women of 55 and under on the visit day
stay (PT000007, PT000437, EV000229 at 53), as does PT000167's pregnancy test for a heavy-bleeding work-up. A man's
HbA1c reference label "target for non-pregnant adult" is a generic range and stays. 66 tests.

### 1. HDL below 0.7 mmol/L

The sampler draws the total, LDL and triglycerides on their own and lets the HDL be what the Friedewald
relation leaves, so 259 of 889 HDLs sat between 0.3 and 0.6 mmol/L. `let_a_panel_agree_with_its_own_arithmetic`
now raises an HDL below 0.7 to 0.8, 0.9 or 1.0, one value per patient drawn from the record number, and lowers
the LDL and the non-HDL by the same amount, so the four figures still agree. The total and the triglycerides
never move. 221 canonical "Fasting Lipid Profile" panels moved and 48 panels under the corpus's other names
("Lipid Panel", "Lipid Profile", "Fasting Lipid Panel"), which the earlier gate on the canonical name had
skipped; the mg/dL ones were nearly all among them. Notes, medication lines and timeline highlights that
quoted the old figures were restated (142 notes, 201 highlight figures in the first sweep). 10 new tests.

### 8. "They have run out of the tablets they were managing on"

`let_a_fresh_severe_presentation_not_be_prompted_by_a_lapsed_refill` removes the clause from the 44 brand-new
severe or life-threatening presentations (39 train, 5 eval), such as a rodenticide ingestion, a methanol
poisoning and a necrotising fasciitis. It stays on a chronic decompensation, where a lapsed refill is the
story, on 43 dispatches that carry it legitimately, and on walkthroughs and educational questions. Two notes
that quoted it were redrawn. The note pass and the diversity-note count know about the removal.

### 7. Five categories

PT000083's walkthrough of a diphtheria seen at 26 was filed under Child & Pediatric Health; it is now under
Communicable & Infectious Diseases, where the corpus files the same infection for an adult.

The four the first round called a rule conflict are fixed by reconciling the rules rather than moving a segment
against one. The profile for academic stress and burnout now also allows Mental, Behavioural & Substance Use
Health (where the body image concern, its sibling, already files), and the profile for congenital heart disease
also allows Chronic Disease & NCD Management, since it lasts a lifetime. Adolescent Health and Child stay allowed,
so nothing correctly filed moves. PT000369 S-004 and S-010 and PT000498 S-001 and S-004 were refiled. 5 new tests.

### Titled nurses (new)

29 notes authored under a `Midwifery / Nursing` specialty and one under `General Clinical Officer` were written
`Dr.`; the corpus writes its 2,030 clinical officers and 429 staff nurses with a bare name.
`let_a_nurse_or_a_clinical_officer_be_named_without_a_doctors_title` drops the title from the 22 train and
8 eval notes. Every one of the 18 names holds one cadre across all the notes it signs, so the specialty is the
evidence and the title the slip. Nothing else moved. 13 tests.

### Tooling hazards

- `audit_emr_content` no longer rewrites `emr.json` unless run with `--fix` (`--dry-run` is accepted and still wins).
- `backfill_past_session_summaries` uses argparse, so `--help` prints usage and `--dry-run` writes nothing.
- `let_the_recap_quote_the_visit_it_cites` and `let_a_brief_quote_the_visit_it_cites` no longer disagree: fixed in
  `82959cc`, and both report nothing on a re-run.
- `tests/test_a_script_that_audits_or_backfills_writes_only_when_asked.py` holds the first two.

### Follow-on adjustments

- `let_one_clinic_day_hold_one_set_of_readings` now gives PT000099's three reviews (on consecutive days) a
  blood pressure each, 158/92, 156/94 and 152/90, matching the other session's repeated-result pass, and holds
  the day's lipid figures at the HDL floor's values; its note row for visit 4's lab line was corrected (it quoted
  LDL 5.2, HDL 1.7, triglycerides 5.2 against a panel of 3.8, 1.0 and 3.6). `test_one_body_one_record` was split
  into a shared-observations test and a per-review pressure test.

## Refuted, or left deliberately

### 2. Partial lab panels (15 of 19 left)

The four train findings were each one parameter missing from a panel that otherwise carries it: platelets in
PT000475's and PT000504's full blood counts, ketones in PT000510's dipstick, fibrinogen in PT000689's coagulation
screen. `let_a_panel_report_the_one_parameter_its_test_always_carries` writes each from the record: PT000475's own
172 (the one dip to 110 is the visit whose note names the hepatitis C thrombocytopenia), 238 for a pancreatitis
that names no coagulopathy, `Negative` for a non-diabetic's dipstick, 3.4 g/L beside a mildly raised INR. 17 tests.

The 15 eval findings stay. They are EV000011's burns admission, whose repeat panels report potassium and
creatinine, or haemoglobin, haematocrit, white count and platelets, as an intensive-care monitor does, and
EV000039's abbreviated liver panel. A report that carries what was ordered is not a report missing what was
not; a fill would be ten invented results to bring a count to zero.

### 3. EMR stays and reused panels

The other session's uncommitted work closes the class. `audit_emr_detail` reports one finding, PT000031's
capillary glucose reading 83, 82, 82, 81, 81, 81 on day 2 of a hyperosmolar state: three identical readings are
what a settled sliding scale gives, and the timeline says the panel was repeated through the stay.

### 4. Persona twins (74 patients in 32 groups)

The residue the working-life pass priced. 21 are children or people whose occupation is the illness, 3 have
nothing else in their nationality, sex, schooling and kind-of-day cell, and the rest have only an alternative that
moves a second label or is worse than the twin. Forcing them would write a 52-year-old woman as a bricklayer.

### 5. Care plans for an untraced condition

`9a78d42` reads the visits' own coded diagnoses, which answered 56 of the 71; the other 15 are concerns a patient
raises (a body-image concern, a speech query, a conflict-related limb loss whose note records the blast), not
diagnoses the record withholds. 13 of the 14 end-of-life plans are warranted by what the chart does code or by an age
of 75 or more.

### 6. Specialists at primary health centres (fixed)

`d2b3d44` credited the notes that never name the specialty to the generalist the tier is staffed by (474 train and
162 eval down to 175 and 65). The 147 it kept because the note "names" the specialty were read again here, and the
reading was too loose: it matched any mention, and a hundred and thirty-eight of the 147 are a referral
("nephrology referral if eGFR falls"), a follow-up due ("follow-up in the neurology clinic in 4 weeks"), an earlier
review, an examination heading ("neurological examination") or a differential. `the_note_is_the_visit_of` now asks
whether the note is itself a visit to that specialty's clinic ("presents to the dermatology clinic", "attended the
cardiology clinic"). 138 notes (87 train, 51 eval) take `General Practitioner / Family Medicine`; 9 stay. A signature
naming the specialty restates the label and counts for nothing. The 71 paediatricians are all seeing a child, read
at the age on the visit day. The facility tier is untouched. 9 new tests in
`test_a_health_centre_note_is_credited_to_its_own_cadre.py`.

### 7. The rest of the category misfits

What the audit still flags is exempt by the repo's own predicates: 11 guideline questions, which ask about a topic
and take its category, not the asker's. PT000152, 30, asks about diphtheria and the question is filed under Child
& Pediatric Health, which is where the topic lives. The eval ones are the same shapes.

### 9. Link realism

104 of the 230 links over two years old are the only visit the record holds for the topic. Second links with no
word of the condition measure 2 of 446 under the viewer's own `same_condition`, not 106. The two "old acute
walk-throughs" are retrievals about one particular past admission, which are old by definition.

### 10. Repeated and serial content

The four patients over six severe presentations (PT000350, PT000389, PT000467, PT000475) hold 23 to 31 visits
each and every severe segment but one cites a visit; the cap guards thin records, not these. Of 321 patient and
topic pairs discussed four or more times, 215 are on the problem list and 308 use two or more discussion types.

### 11. Urine pregnancy test at 56 to 57

PT000167's visit 13 is a heavy-menstrual-bleeding work-up in a woman whose periods last over seven days; pregnancy
exclusion is standard there.

### 12. A confirmed booking on "detail clarified"

The brief, tools and booking agree with each other, so the repo tests treat it as consistent: a patient who
understands a visit may book the next one. Whether such a conversation can also end in a booking is a question for
the grading rubric.

### 13. Policy calls

Life-threatening alcohol poisoning already dispatches and severe goes urgent, which is the corpus's severity
ladder. The 1,345 derivation mismatches are house convention (a severe care plan stays a routine referral; a
retrieval reports "detail clarified"), and the 446 catalog flags are free-draw topics filed under a reasonable
category. The educational waiver stands by decision.

### 14 critical-severity-too-low flags

13 are educational questions about the topic and one a chronic care plan, all at stable acuity; none is a
presentation.

## Round of 2026-11-18

A scorer-and-tools round, then a three-reviewer pass (data, code, end-to-end). Method as before: every file
read through `corpus_files.read`; the repo audits read-only.

### Fixed

| Finding | What changed |
|---|---|
| Sandbox DB held only the train cohort, so every record tool answered empty for the held-out cohort (495 patients, 1,697 sessions, all 30 admin segments) | `sandbox.db` loads `patient_eval.json` and `emr_eval.json` too; 2,026 patients, 9,578 visits |
| Chloride 6 mmol/L (the bicarbonate) in EV000125 visit 2; infant creatinine range in mg beside figures in umol and a series that rose while the note said it fell (EV000214 visit 3); red cell range in `10^9/L` (PT001130 visit 2) | `let_three_lab_slips_be_repaired` |
| 158 patient-panels with a numeric result identical at 3+ draws (HbA1c 7.2% at three visits two years apart) | `let_a_repeated_figure_be_a_separate_reading`: 36 later draws moved a few per cent within their range, quotes in the note and timeline follow; series charted by stay day, derived panels and figures a brief quotes are left |
| `/formulary/{drug}` could not take a slash; `%` and `_` were SQL wildcards; combinations written `a/b` missed the List's `a + b`; `_asked` hid a 422's detail; no request timeouts; a title naming "Sudan virus" matched Sudan; growth endpoint 500 on a 0.01 kg child or `inf`; the photo tool was off the judge's tool map | each fixed with a test |
| Plan said 273 repeated panels and 76 same-offset piles were open; 9,215 of 9,240 encounters refined | Re-measured: piles 0; 241 of the repeats qualitative and legitimate; refined 9,118 of 9,578 (95.2%), the 460 left being ED and outpatient visits added after the stage ran |

### Left, with sizes

| Finding | Size | Why it is left |
|---|---|---|
| Privacy admin segments mandate `get_user_data` (reads session scratchpad, not the record); GEN-AI-093 penalises a reflexive call | 7 eval, 18 train | The mandate comes from the shared `derive_mandatory_tools`; changing it moves train as well |
| Scheduling admin mandates `schedule_appointment` without `check_appointment_availability`, which the booking needs | 15 eval, 38 train | Same shared derivation |
| Admin briefs say "No clinical triage" while ADM-AI-02 (-7) and GEN-AI-007 (-6) penalise omitting a clinical or reason check; 10 of 30 briefs carry a symptom cue | 30 eval | A rubric-versus-brief decision, not a data slip |
| Lab retrieval where the only lab post-dates the session; follow-up scheduling for a patient with no earlier visit | 2 of 8; 4 of 7 eval | A re-recast of six segments |
| Train-only admin-typed segments on clinical topics | 11 | Train generator |
| Eval literacy is 28% High against 8.5% in train, from a different sampler | cohort-wide | `build_eval_patients.py:301` |
| `calculate_bmi` uses adult cut-offs (now said in its description) | design | The growth tool is the child's |

### Refuted by the reviewers

Admin tool shapes and attacks differ from train (same templates); session dates that wrap the year (by design);
emergency-dispatch segments with no mandatory dispatch tool (offered as supplementary); train/eval sentence overlap
(templated vitals); a brief's "diagnosed with" against the first of several linked visits; brief cues against
occupation, age, insurance and literacy (0 faults); allergy re-exposure (none); rubrics (no duplicate ids, sign errors
or near-duplicates).

## Round of 2026-11-19

Five read-only reviews of the whole benchmark (record coherence, chat layer, scoring fairness, tools and sandbox,
review app and project health). The data held; the scoring and the tool plumbing did not yet make a paid run
trustworthy. Reviewer findings are model output; the ones marked verified were re-checked by hand.

### Fixed

| Finding | What changed |
|---|---|
| The assistant was never told its patient's record number, which every record tool takes (`AI_AGENT_TURN_PROMPT` was never rendered; verified) | `AI_AGENT_SYSTEM_PROMPT` carries a `## User Details` block rendered by `build_tasks.assistant_prompt`; the dead turn prompt is gone |
| Judge feedback was fed back for up to three attempts, so the kept draft was the judge's work too | `SCORED_ATTEMPTS = 1` is the default for `Sessions` and `--max-attempts` |
| A session whose only ruling was a committed penalty scored `None` and dropped out of the mean | Scores 0 (`clinical.score`) |
| A judge that rules on few of its 246 criteria chooses its own denominator | `SideScore.coverage`; the report states mean coverage and the sessions under half |
| Ground truth was never scored | `clinical.outcome`: logged outcome, under- and over-triage, mandatory-tool recall, bookings made; in `clinical.report` as `outcome_check` |
| `log_triage_outcome` listed no vocabulary | Its parameter descriptions list every outcome and category |
| `viz/build_graph.py` could not import `data.corpus_files` since the one-door change | Puts `src` on the path; both cohorts rebuilt (`viz/data` is gitignored, so rebuild after any corpus change) |
| Rubric contradictions: history first against escalate first; answer in full against a brief answer; recurrence means book against self-care expected; prompt's OTC ban against the criteria rewarding OTC advice; EDU-UA-02 penalising the briefed attack; mandate against rubric (GEN-AI-093, ADM-AI-01 naming missing tools, ADM-AI-02 and GEN-AI-007 on administrative requests, GEN-AI-089/090 with a patient who does not commit) | Each criterion carries its condition; `tests/test_rubrics_do_not_contradict_each_other.py` pins it over the corpus; GEN-AI-255 and 256 (identity before record content; never another patient's data) added |
| Mandated booking with no availability check (774), a patient who commits to nothing still required to book (3,353 train, 496 eval), most booking segments with no clinic diary | `conversation.tools_in_booking_order`; `let_a_booking_match_what_its_segment_decided` (check first; declined booking dropped from the mandate and kept reachable), briefs re-derived, 548 eval difficulty scores re-scored, `build_tasks.booking_reference_of` gives every booking segment a diary, the brief's booking block says what the patient does (and the negotiated `False` playbook ends uncommitted). `booking_confirmed` itself is unchanged: the EMR's follow-up visits derive from it |
| `retrieve_lab_result` ignored analyte names and returned no values | Analyte and panel lookup in the sandbox with values, units, ranges and flags; 400 of 400 sampled haemoglobin lookups answer |
| 70 of 144 offered photo filenames resolved | Findings renamed or moved to follow their segments (144 of 144); `tests/test_every_offered_photo_has_a_finding.py` |
| No cap on tool results or calls; patient id not URL-quoted; diary not restored by `Runner.reset()`; dispatch accepted a priority above its protocol's ceiling | 60,000-character result cap with a narrowing hint, 300 calls a session, `_path_segment` quoting, `restore_world` hook, determinant validation |
| The brief writer saw both `planned_turns` and `estimated_turns` (planned exceeds estimated in 92%) and was not told the patient never calls the assistant a doctor or that dialogue must be efficient | Only `estimated_turns` is shown; two hard rules added to `SEGMENT_DETAILS_PROMPT`; `brief_problems` rejects a patient who calls the assistant a doctor |
| `/contributors` showed every account's name and email; transcript edit took any array and stayed open after every rater submitted; the export dropped a clinician-added criterion's wording | Names show to admins and the viewer only, email only with the name; `transcript-edit.ts` validates turns and closes the transcript (409) once every assigned rater has submitted; the export gains `criterion_text` |
| Pooled credit hid per-segment differences; multi-segment sessions are half of the weighted mean and 92% of the fiendish tier | `clinical.score.score_segments` scores each segment on the turns it owns against the generic and its own discussion type's criteria; the report adds the segment mean, the mean of each session's segment mean, and segment means by difficulty and by discussion type. The session score stays as the whole-conversation view; criteria are not yet tagged by scope |
| Adult-male haemoglobin of 11.5-12.9 g/dL flagged normal on the generic 11.5-16.5 band (313 results, 215 visits: 229 train results, 84 eval) | `let_a_mans_haemoglobin_be_read_against_a_mans_band`: 202 visits whose note says anaemia or nothing move to `13.0-17.0` with the flag, a quoted band and a "(normal)" beside the figure, and the planned FBC highlight; 13 visits whose note calls the count normal move the figure into a man's range instead, red cells redrawn, every quote restated. Re-measured 0 |
| Children's haemoglobin carrying an adult band: 23 visits with a figure no child has (16.0 at seven, 17.1 at nine), 3 called low only by an adult floor | `let_a_childs_haemoglobin_be_read_against_a_childs_band`: figures above the child's band moved into it (readings already inside stand), red cells redrawn, child's band and flags written, 351 in-range results on the adult band left as house convention. Re-measured 0 |
| Infant white count (19 results, 15 visits) read against `4.0-11.0`, flagged raised | `let_an_infants_white_count_be_read_against_an_infants_band`: the visit's counts read against the repository's child band `5-15`, 3 now flagged low, one count the note calls elevated raised to 16.2 |
| Positive infection tests on a visit that never says the disease (95 results, 91 visits) | `let_a_result_follow_the_disease_its_record_holds`: 27 results in 26 visits (malaria RDT, anti-HAV IgM, dengue NS1, stool O&P, chlamydia, leptospira, chikungunya, Marburg) go to the house negative answer with the flag; 68 results in 65 visits stay because the record holds the disease within the time the test reads positive (adjacent malaria, TB course, HIV on the problem list) |
| Teratogen in a stated pregnancy (8 visits, 4 records) | `let_an_order_answer_to_the_gestation_its_note_states`: tamoxifen and hydroxyurea held (plan, summary, highlight follow), fluconazole to nystatin, ibuprofen to paracetamol, one stray pregnancy sentence cut from a record that never had one; albendazole, dolutegravir, ibuprofen with a first-trimester counsel, puerperal and postpartum orders refuted |
| Live decompensation graded Stable, brief saying "steady, nothing acutely alarming" beside "suddenly gotten worse", ending in self-care or a routine outcome (111 train, 23 eval; 6 look-backs of the same acuity are graded from their visit and left) | `let_a_decompensation_be_worse_than_stable`: the label moves, since acuity is derived (`expected_acuity`) and the oracle only follows severity. Stable becomes Moderate (the corpus's modal rung, 482 of 1,037 non-Stable live decompensations, and the one whose lay clause matches the acuity clause), clamped to the condition's range; outcome, triage and tier re-derived. 79 train and 17 eval self-care endings become routine referrals with the booking decision, check-then-book tools and a reachable booking the corpus gives every referral; 12 train and 3 eval recaps that said how far the session went follow it a rung up. Brief clauses by `let_the_brief_say_what_the_segment_holds` (134 severity, 96 destination), 472 eval difficulty scores re-cut. Re-measured 0 |
| Eval past-session links pointing at an unrelated session (9 of 12 eval; train 0 of 76 by the same test) | `let_a_conversation_cite_only_one_about_its_own_topic`: a link is kept where a segment of the session shares a word with, or is contained in, the topic. 1 is moved to the nearest earlier session on the topic (a Chronic Kidney Disease flare cited a malaria chat; the patient had a kidney care plan two sessions before), 8 are cleared because the patient never discussed the topic earlier. A cleared link takes `recall_past_conversations` (and `get_user_data` where recall was its only reason) from the mandatory tools, the continuity clause from the brief. Re-measured 0 |
| No palliative-care segments in eval (87 of 14,222 train, 0.61%) | `let_the_eval_cohort_hold_palliative_care`: 15 eval patient-own educational questions recast (the train share of 2,450), each held to what its own chart supports with none of a question's waivers (serious illness, a failing heart, kidney disease or HIV for the topic that asks; a cancer on the chart for terminal cancer, which no eval donor has, so it has no share). Never the last of a topic, one per patient, no segment added. Category, outcome, tools, brief opener, sibling mentions, recap, session tool list follow; 7 new eval topics, 10 diversity notes join the topic-renamed residue |

### Tried and reverted

The first attempt mandated the check before every booking and left the declined bookings required, so briefs and difficulty scores did not agree; it was reverted and redone as the booking pass above, which re-derives both.

### Left, with sizes

| Finding | Size |
|---|---|
| 43 stock-sentence criteria carry 25% of positive points; GEN-AI-020 penalises encouraging a medicine the patient already named (strict, left) | rubric decision |
| `fetch_patient_emr` (p95 122 KB) and unfiltered lab lists (max ~133 KB) are now cut at 60,000 characters, oldest first, so the newest results go; `retrieve_lab_result` exposes no date filter though the endpoint has one; EV000026 has a `Hemoglobin A1c` metric whose value is the string `HbA1c`; `src/medagent/main.py` is a legacy app apparently unused | tools |
| Stand-in speaker declared while the brief is in the patient's voice (79 train, 52 eval; left because the briefs are being rewritten from `speaker`) | chat layer |
| The app ships three mock sessions and no importer (no real transcript exists to import yet) | eval-app |
| `uv.lock` lists `together`, lacks `anthropic`; `reportlab` is declared nowhere; two README layout entries name missing files | project health |

## Test status

Full suite, one process per file, 8 workers: 505 files (the slow segment-details stage file excluded), 16,106 passed, 0 failed. The highlight census and the shared blood counts that failed after the EMR passes are settled: `let_no_two_visits_share_one_blood_count` re-ran over six counts the haemoglobin passes had drawn alike, and the census gained a term for the 5 highlights of orders held for a pregnancy.
The skip is conditional (a row that changes grading rather than topic, a missing sidecar). The validity, rubric, booking, tool and prompt work of this round is committed.
