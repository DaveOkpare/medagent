# Refining the EMR into records a clinician would recognise

## 1. How the EMR was generated

Four stages, patient-first, each one seeded by the last. The shape is in `src/README.md` and
`src/jobs/README.md`; this is what actually ran.

| Stage | Code | In | Out |
|---|---|---|---|
| 0. Personas | `src/sampling/` | prevalence and language priors | `data/patients.json` — biodata, sociocultural context, background conditions, `expected_num_encounters` |
| 1. Encounter plan | `src/jobs/eventplan/` | one patient | `expected_event_timeline`: an `EncounterPlanItem` per visit — date offset, setting, severity, acuity, linked condition, a two-to-five sentence `encounter_summary`, and `key_highlights` naming the decisive diagnosis/vitals/lab/imaging/medication facts |
| 2. Encounter notes | `src/jobs/event_timeline/` | one plan item + the patient + the whole plan for continuity | `data/emr.json`: an `EMRTimelineEvent` per encounter — diagnoses, vitals, note, labs, imaging, medications |
| 3. Chat sessions | `src/jobs/segment_details/` | the finished EMR | `data/session_seeds.json` — segments carrying `linked_emr_event_indices` back into the EMR |

Planning the whole history as an outline *before* writing any note is what keeps a twenty-year
record coherent — medication continuity, monotonic labs, diagnoses that follow one another. The
templates in `src/data/encounter_templates/` back-fill encounters deterministically where a model
call was not needed, and the `src/sampling/fix_*.py` and `repair_*.py` correctors have been
repairing the result ever since.

**Why the records are thin.** Not a prompting failure — a schema limit. `EMRTimelineEvent` had one
`VitalSigns` and one flat `lab_results` list. There was nowhere to put a second set of observations,
so an admission was recorded as though it were an instant. `Inpatient_ICU.observations` is a *string*
described as "fluid balance charts and intensive vitals tracking", so the generator did the only
thing it could and wrote a sentence *asserting* that a chart existed.

## 2. What is wrong now

From `src/sampling/audit_emr_detail.py` (counts across both cohorts):

| n | Defect |
|---|---|
| 3,491 | note author has no facility tier |
| 1,660 | admission carries a single vitals snapshot, no chart |
| 1,624 | admission labs are a single point in time, not a series |
| 1,139 | identical lab panel *and values* reused 3+ times for one patient |
| 1,020 | multi-day stay whose notes name no day |
| 886 | discharge summary with no observations at discharge |
| 841 | discharge summary that never says how long the stay was |
| 603 | identical vitals reused across a patient's encounters |
| 515 | note asserts observations were charted but shows none |
| 326 | three or more encounters on the same date offset |
| 191 | one drug written with two capitalisations (`Paracetamol`/`paracetamol`) |
| 107 | discharge summary with no observations at admission |
| 83 | duration phrase reads ungrammatically (`for since this morning`) |
| 6 | two names for one investigation (`Full Blood Count` 2,453 vs `Complete Blood Count` 544) |

## 3. Schema extension

Added to `src/schema/EMR.py`, all optional so nothing already stored becomes invalid:

- `ObservationRound` — day, ward-clock time, vitals, pain score, consciousness, early-warning score,
  nursing note. One per set of observations taken.
- `FluidBalance` — a day's oral and intravenous intake, urine output, other losses, balance.
- `LabInvestigationReport.day` / `.clock_time` / `.indication` — without a day, the same panel drawn
  on day 1 and day 3 is two indistinguishable entries and the trend cannot be read back.
- `ImagingInvestigationReport.day` / `.indication`.
- `EMRTimelineEvent.length_of_stay_days` / `.observation_chart` / `.fluid_balance`.

## 4. Seed data

`src/data/emr_refinement_seeds.py`. It decides cadence, depth and register — never clinical content.

- **`OBSERVATION_TIMES`** — rounds per day by setting and severity. Intensive care four-hourly, a
  moderate ward patient three times a day, a resuscitation room on arrival then at 15 and 30 minutes.
- **`STAY_NIGHTS` + `SHORT_STAY_CONDITIONS`** — nights in the bed, with the condition overriding the
  setting where the problem resolves overnight however bad it looked. Anaphylaxis is one night, not
  the three-to-nine an ICU bed would otherwise imply.
- **`MONITORING_PROTOCOLS`** — 18 protocols covering 64% of admissions: what gets repeated, how
  often, which way the series should move, and what the team was watching. DKA gets hourly glucose
  and ketones with potassium before insulin; sepsis gets daily counts, 48-hourly CRP and a lactate
  that clears; burns get six-hourly electrolytes through resuscitation and urine output against the
  calculated requirement. The remaining 36% fall back to general monitoring rather than being forced
  into a protocol that does not fit.
- **`CADRE_HABITS`** — how each cadre writes. A nurse records observations, teaching and handover and
  defers the diagnosis; a clinical officer is protocol-shaped and names the referral threshold; an
  intensivist writes system by system with the day's targets.
- **`CANONICAL_PANELS`** — one name per investigation.

## 4a. What the deterministic sweeps already fixed

`src/sampling/standardize_emr.py`, idempotent, no model call. Measured before and after:

| Defect | before | after |
|---|---|---|
| note author has no facility tier | 3,491 | **0** |
| one drug, two capitalisations | 191 | **0** |
| two names for one investigation | 6 | **0** |
| `for since this morning` | 83 | **0** |
| identical vitals across patients/encounters | 603 | **0** |
| identical lab panel and values 3+ times | 1,139 | **1** (a stable capillary glucose, day 2 of one stay); see "Measured again" below |
| 3+ encounters on one date offset | 326 | **0** (a later pass moved the year-offset piles; re-measured 2026-11-18) |
| planned dates running backwards against `event_index` | 200 | **5** (the date is right and the index is the odd thing out) |
| segment brief contradicting its own discussion type | 1,070 | **0** |
| session advertising a theme no segment of it holds | 288 | **0** |
| laboratory value stored under a misspelt field name | 46 | **0** |

Spreading a pile-up moves the *leading* visits earlier and leaves the last at the offset, so the
dates keep running in `event_index` order; moving the later one instead is what put 200 timelines
backwards. A visit stamped months away from the two it sits between is pulled into their window,
earlier only, because a visit nudged later can land after the conversation that cites it -- and an
obstetric visit is left alone, since `fix_pregnancy_timeline` owns its date.

### Measured again (2026-11-18)

The two figures this table once gave as open (273 repeated panels, 76 same-offset piles) were re-measured
against the current files rather than carried forward.

* **Piles.** Counted by converted day, no patient has three encounters on one day in either cohort.
* **Repeated panels.** 274 patient-panels (219 train, 55 eval) still hold one result at three or more
  draws. 241 of them are qualitative (an HIV rapid test non-reactive, a malaria RDT negative, a blood
  culture that grew the same organism) and read the same at every draw by nature. The other 33 carry
  a number, and an HbA1c of 7.2% at three visits two years apart is not a measurement.
  `let_a_repeated_figure_be_a_separate_reading` moves 36 later draws a few per cent, within their range,
  with the note and timeline that quote each figure following it. It leaves the rest: 14 draws whose figure a chat brief or summary also quotes, 3 whose figures are
  worked out from one another (eGFR from creatinine, INR from prothrombin time), and 30 in a series
  charted by the day of a stay, where a plateau is what a stable chart reads like.
* **Refined encounters.** The commit that finished the stage said 9,215 of 9,240. The same predicate
  (`already_refined`: flagged, an admission with a chart, or a visit with dated or indicated labs) now
  holds for 9,118 of 9,578 encounters, 95.2%. The 460 that do not are ED and outpatient visits added
  after the stage ran (`is_refined` is false on 464 of them). They were never sent, which is why the
  figure moved: `run.py build --cohort both --scope visits` selects exactly them.

Plus two things the audit had not looked for:

* **Chat-to-EMR linkage.** Train rose from 4,523 links (31.9% of segments) to 5,847 (41.2%); eval from
  673 to 728. 1,081 segments filed as a *new case* for a problem the record already held were
  reclassified as "New Presentation Contextually Grounded in a Past EMR Visit", which is what they
  are — and which makes the task harder, since the assistant now has to find and reconcile the
  earlier visit. Eval gains less because its patients have a median of 2 encounters against train's
  14: raising eval linkage materially needs more eval encounters, which is generation work, not
  linking work.
* **Link chronology.** A link may only point at a visit at or before the conversation, and a one-off
  acute visit more than a year old is passed over rather than dredged up. Long-term conditions may be
  cited at any age, because they are still the patient's problem.

Drug capitalisation was settled on the spelling the corpus already uses most often for each drug,
which is lowercase generic (`paracetamol` 1,409 against `Paracetamol` 62) — the prescribing
convention. `preferred_spellings` is the one place to change if you want Title Case instead.

Laboratory values were varied deterministically rather than by a model: which metrics were sent and
whether each was abnormal are clinical facts, and a numeric nudge inside a band that cannot change
the abnormal flag is safer than asking a model to re-invent them. Each later draw is computed from
the *first* draw, so the sweep is a fixed point instead of walking values further on every run. The
serial results an admission should carry are a different matter, and those come from the batch.

## 5. Modification plan

**The invariant: `event_index` never changes.** Chat segments point at encounters by index, so
enrichment happens in place. Nothing is inserted, split or renumbered, and all 4,523 existing links
stay valid without remapping. If a future pass ever does need to split an admission, the safe order
is: append the new encounters at fresh indices, repoint the segments that referenced the original,
and only then retire it — never renumber in place.

**What is fixed and what is added.** Fixed: diagnoses, medication orders, the arrival observations,
and every laboratory and imaging value already recorded. Added: the observation chart, the fluid
balance, the repeat investigations with the day and the reason, the length of stay, and a note
rewritten to the depth and in the voice of its author.

**Order of work**

1. `--scope admissions` (1,676 encounters, including all 961 discharge summaries) — where the
   structural gap is. Run first, verify, commit.
2. `--scope visits` (7,469) — depth and voice only; no chart applies to a single visit.
3. Deterministic sweeps — **already done**, see section 4a.
4. Re-run `audit_emr_detail.py`, the `viz/` cohort checks, and the four `fix_*.py` correctors to
   convergence.

## 6. The batch stage

`src/jobs/emr_refinement/`, in the same submit/collect shape as the existing stages, on
`src/jobs/common/doubleword_batch_client.py`. Doubleword implements OpenAI's own `/v1/batches`
contract, so the OpenAI SDK reaches it unchanged at `https://api.doubleword.ai/v1` with
`DOUBLEWORD_API_KEY` in the environment. Two differences are worth knowing: a job's answers are
readable while it is still running, which is what makes a job that dies partway worth collecting and
lets a validator rule be checked against real answers before the rest arrive; and progress has to be
counted off `request_counts`, because there is no single progress number.

```sh
python src/jobs/emr_refinement/run.py build --scope admissions
python src/jobs/emr_refinement/run.py submit
python src/jobs/emr_refinement/run.py status
python src/jobs/emr_refinement/run.py collect
```

`build` skips anything already refined, so every stage is safe to run twice -- an outpatient visit
with no laboratory panels carries `is_refined` to say so, since it has nothing else that would show
it. `collect` sets that flag. `collect` checks each
answer against the record it refines and keeps the original on any failure: a renamed or emptied note
field, a note shorter than the one it replaces, a changed or dropped result, a metric
with no observed value, a dropped imaging study,
a chart that stops before the stay does, fluid charted for a day the stay never had, or an
observation no patient could have. A discharge summary is additionally refused unless it carries
observations at admission, observations at discharge, and how long the stay was.

A result is compared by its metric name with both names and values folded: typographic hyphens, thin
spaces and the British clinical spellings all fold away, because the note rules ask for the British
forms and a model that returns `Haemoglobin A1c` for `Hemoglobin A1c` has changed a spelling, not a
result. `settle_panel_names` is what settles the panel's own name.

A stay of N nights is charted across N+1 calendar days: admitted on day 1, discharged on day N+1.

**The expected timeline is refreshed with the record.** Once an encounter grows a stay and a chart,
`refresh_plan_item` appends the nights and the range the observations moved through to that patient's
`expected_event_timeline` entry, and lists the serially-repeated panels under `lab_highlights`. The
plan item is what the chat segments quote, so leaving it behind would have the outline and the record
disagreeing about how long the patient was in hospital.

Measured on three live admissions: 3,500–6,200 completion tokens each, producing 12–18 observation
rounds, a day-by-day fluid balance and 5–21 dated laboratory entries. Input is 16.3 MB for the
admissions run and 57.1 MB for the visits run, both inside the 100 MB and 50,000-request limits.
