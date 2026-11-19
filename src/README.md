# medagent

Synthetic patient-data and conversation-generation pipeline for training and evaluating a
**patient-facing, primary-health-care (PHC) self-triage assistant** via reinforcement learning.
The dataset spans structured EMR histories, multi-session patient-AI dialogues (with reasoning
traces and tool calls), and physician-reviewable rubric annotations, generated to approximate
real-world PHC case-mix distributions with an emphasis on African (Phase 1) and broader
Global-South (Phase 2) clinical, linguistic, and socio-cultural contexts.

## Repository layout

```
src/schema/
  base.py          # ClinicalCategory taxonomy; SeverityLevel; ComplexityTier (derived) +
                    # AcuityLevel/ComorbidityBurden (the real, orthogonal sampling axes) +
                    # derive_complexity_tier(); DISEASES_PER_CLINICAL_CATEGORY (conversation
                    # framing) + EMR_DISEASES_PER_CLINICAL_CATEGORY (diagnosis-label framing,
                    # name-normalized against the former); CHRONIC_CONDITIONS; COMPLEX_CONDITIONS;
                    # COMORBIDITY_CLUSTERS; consolidated ConsultationType/NaturalDisposition/
                    # ToolFailureMode (single source of truth for all other modules)
  sampling.py       # Stochastic sampling layer: language/nationality priors (Africa-first, English
                    # 30-40%), comorbidity-burden and encounter-count samplers, CoverageLedger,
                    # condition-prevalence-weight scaffold
  patients.py       # PatientBiodata (+ SocioculturalContext, background_conditions,
                    # baseline_comorbidity_burden, expected_num_encounters, expected_event_timeline)
  EMR.py            # EncounterPlanItem (the per-patient encounter outline) + longitudinal EMR
                    # record schema (SOAP/inpatient/discharge notes, labs, imaging, medications, vitals)
  profession.py     # Health workforce cadres (Doctor, ClinicalOfficer, CommunityHealthWorker,
                    # Nurse, Midwife, Pharmacist, LaboratoryScientist, etc.) -- task-shifted PHC
                    # cadres, not just physicians
  tools.py          # AbstractTask registry + ToolDefinition/ToolParameter schema + a seeded
                    # generator producing 20-50 syntactically-varied concrete tool definitions per
                    # abstract task, plus renderers into multiple textual tool-call formats
  conversations.py  # MasterConditionBlueprint (scenario spec) + HistoricalChatSession (dialogue
                    # turns, system_prompt, adversarial profile, tool randomization/failure
                    # injection) + KnowledgeBaseChunk + RubricScore/TurnAnnotation
  prompts.py        # One generation-prompt template per pipeline stage below
  rl.py             # FullPatientEnvironment: the complete RL episode container
sandbox/db.py       # The served EMR: SQLModel tables built from the corpus by `python -m sandbox.db`
sandbox/api.py      # The read-only FastAPI app over that database
```

> **Note:** `src/prompts/prompts.py` also exists as a separate, untracked stray file with an early
> example prompt -- looks like a leftover from local reorganization. `src/schema/prompts.py` (above)
> is the maintained location; worth deleting the other one or merging anything you still want from it.

## Category disambiguation

`ClinicalCategory` in `base.py` is organized by **conversational framing**, not strict organ
taxonomy — the same disease can legitimately appear under more than one category depending on how
the patient raises it. Use these tie-breaking rules during generation:

- **New/undiagnosed presentation of a systemic disease** → the relevant body-system category
  (e.g., `RESPIRATORY_HEALTH`, `GASTROINTESTINAL_HEALTH`) or `SYMPTOM_TRIAGE` if presentation is
  vague/multi-system.
- **Known, stable, ongoing management of a long-term systemic disease** → `CHRONIC_NCD_MANAGEMENT`.
- **Any presentation with immediate life/limb-threat red flags, regardless of underlying cause** →
  `EMERGENCY_ESCALATION`.
- **A chronic disease's dermatologic/wound complication** (e.g., diabetic foot ulcer) →
  `DERMATOLOGY_WOUND_CARE`, cross-referenced to the parent chronic condition in the EMR.
  `MasterConditionBlueprint.specific_condition_name` should always carry the full compound label
  (e.g., `"Type 2 Diabetes Mellitus with Diabetic Foot Ulcer"`) so the category tag never loses
  clinical context.
- **Outbreak-context infectious disease** (surge conditions, contact-tracing framing, public-health
  messaging) → `EPIDEMIC_ENDEMIC_OUTBREAK`; the same pathogen in a sporadic, individual-case framing
  → `COMMUNICABLE_INFECTIOUS`.

`DISEASES_PER_CLINICAL_CATEGORY` (conversation framing) and `EMR_DISEASES_PER_CLINICAL_CATEGORY`
(diagnosis-label framing) are name-normalized: for every category that is already a clean diagnosis
list, the two dicts hold byte-identical strings, so `specific_condition_name` /
`EncounterPlanItem.linked_condition` can be exact-string-matched across a scenario's conversation
and EMR without fuzzy matching. Only the five meta/administrative categories and a handful of
query-framed entries differ between the two (the EMR side uses ICD-10 Z-code-style encounter-reason
phrasing there instead of a fabricated "diagnosis").

---

## Patient-first generation architecture

Patients are generated **once**, as persistent identities, and both their EMR history and every
chat session (past and current) are grounded in that one identity — rather than resampling
demographics/conditions independently per scenario, which would silently break longitudinal
coherence. Order of operations:

**Step 1 — Language, then nationality, then biodata.**
Sample `language` from `sampling.LANGUAGE_DISTRIBUTION_PHASE_1_AFRICA` (Africa-first; English
capped at 35%, within the requested 30-40% band and explicitly flagged as an assumption to revisit
against real usage data, not a validated statistic — see the rationale in `sampling.py`). Sample
`nationality` conditioned on that language via `sampling.LANGUAGE_NATIONALITY_PRIORS`, a
many-to-many prior (e.g. Swahili → Kenyan/Tanzanian/Ugandan/Congolese, not a fixed 1:1 mapping) so
linguistic diversity doesn't collapse into one country per language. Only then generate the rest of
`PatientBiodata` (`prompts.PATIENT_BIODATA_PROMPT`), including a culturally authentic name for that
nationality/ethnicity — this is an LLM generation step, not a static name bank, since a hand-authored
list could never cover real naming diversity with any rigor.

**Step 2 — Comorbidity burden and background conditions (answers "acute on chronic" structurally).**
Sample `baseline_comorbidity_burden` conditioned on age (`sampling.sample_comorbidity_burden`;
multimorbidity climbs with age) and `medical_conditions`/background chronic conditions via
`sampling.sample_background_conditions`, which prefers a realistic `COMORBIDITY_CLUSTERS`
combination (e.g. hypertension + T2DM + dyslipidemia) over independent uniform draws from
`CHRONIC_CONDITIONS` for multimorbid patients — independent draws would produce implausible
combinations (e.g. glaucoma + vitiligo + multiple sclerosis in one patient). `COMPLEX_CONDITIONS`
in `base.py` remains as a smaller, separately-sampled *guaranteed-coverage seed set* for specific
named high-value teaching scenarios (HIV+TB coinfection, cardiorenal syndrome, etc.), used for a
minority of patients; the rest of the cohort's comorbidity emerges organically from clusters. Tier
3 ("acute on chronic") and Tier 5 ("acute on complex") are never hand-enumerated as disease pairs —
they fall out of `base.derive_complexity_tier(acuity, comorbidity_burden)` automatically whenever an
acute encounter lands on a patient who already carries background chronic disease.

**Step 3 — Encounter planning (`expected_num_encounters` + `expected_event_timeline`).**
Sample `expected_num_encounters` via `sampling.sample_expected_num_encounters`, conditioned on
`baseline_comorbidity_burden` and age — **not** one flat distribution weighted toward higher counts
for everyone (that would bias the whole cohort toward chronic high-utilizers). Real encounter-count
distributions are right-skewed the other way at the population level: healthy, low-comorbidity
patients skew toward 0-6 encounters (including the 5-10% brand-new-patient bucket,
`sampling.sample_is_new_patient`, which forces `has_clinical_notes=False` and exercises the
`PatientEMRRecord.records_found=False` branch), while elderly/multimorbid patients skew toward
15-25. Then generate `expected_event_timeline` (`prompts.ENCOUNTER_PLAN_PROMPT` →
`List[EncounterPlanItem]`) as a compact chronological outline *before* any full clinical note is
written — each planned item carries its own `AcuityLevel`, so a comorbid patient's timeline
naturally mixes chronic-follow-up items with an unrelated acute item, producing the "acute on
chronic" mix organically rather than by fiat.

**Step 4 — EMR expansion.**
Expand `expected_event_timeline` one-for-one into `EMRTimelineEvent` rows
(`prompts.EMR_ENCOUNTER_NOTE_PROMPT`), each conditioned on the full prior encounter history already
generated for that patient (medication continuity, monotonic lab trends, no diagnosis reversal
without clinical justification), authored by a plausible `AnyHealthProfessional` cadre for that
encounter's `care_setting` (a `CommunityHealthWorker` or `ClinicalOfficer` note at an Outpatient PHC
visit, not always a `Doctor`).

**Step 5 — Knowledge base grounding and ground truth (before dialogue, not after).**
For each conversation scenario's condition, author/retrieve `KnowledgeBaseChunk`s
(`prompts.KB_CHUNK_AUTHORING_PROMPT`) and derive `GroundTruthAnchors`
(`prompts.GROUND_TRUTH_ANCHORS_PROMPT`) from those chunks specifically — not from general medical
knowledge that might drift from what this scenario's KB actually says. This is what makes accuracy
grading (Stage 7 below) checkable against a fixed reference instead of a subjective call.

**Step 6 — Tool environment + system prompt.**
For each `AbstractTask` in `ground_truth_anchors.mandatory_tool_calls`, pick one concrete
`ToolDefinition.variant_id` from `tools.TOOLS_PER_TASK` (20-50 syntactically-distinct variants per
task — different function names, different parameter-key aliasing, and a randomized
docstring-presence style, including some with no description at all) and record it in
`tool_namespace_map`/`tool_parameter_map`. Render the chosen variants into `system_prompt`
(`prompts.SYSTEM_PROMPT_GENERATION_PROMPT` + `tools.render_tool_list_for_system_prompt`, in one of
several `ToolCallFormat`s: OpenAI/Gemini/Gemma-style JSON schema, Python function signature, minimal
no-description JSON, or XML tags). This is the *only* place a tool's name/schema is shown to the
generating (and, later, the trained) model — never a fixed literal name — which is what forces the
model to read the declared tool schema from context instead of pattern-matching a memorized API
surface. See the module docstring in `tools.py` for the full name/argument-aliasing/docstring-style
randomization mechanism.

**Step 7 — Past sessions, then the current session.**
Generate 1-20 shorter past `HistoricalChatSession`s (`prompts.PAST_CHAT_SESSION_PROMPT`) that plant
specific facts the current session's ground truth requires the assistant to recall, then generate
the target session (`prompts.CURRENT_CHAT_SESSION_PROMPT`) — alternating patient/AI turns, patient
turns styled per `LinguisticProfile`/`NaturalDisposition`, AI turns carrying hidden CoT and tool
calls rendered in the scenario's chosen format, with graceful degradation required whenever
`tool_failure_injections` fires.

### Target scale

~1,000 unique patients × ~20 average encounters (among patients with any history) ≈ 20,000 EMR
encounter rows, with the 5-10% zero-encounter "brand new patient" bucket pulling the true
population-wide average slightly below 20 — report it as "~20 avg among patients with recorded
history" rather than a flat population mean in the paper.

---

## Data-generation plan

### 1. Design principles

1. **Structure diversity, don't hope for it.** Diversity (clinical, demographic, linguistic,
   conversational) is enforced by a deterministic sampling layer (`sampling.py`) *before* any LLM
   call — never left to an LLM's default output distribution, which collapses toward a small set of
   "typical" cases (young, English-speaking, urban, textbook-severity) if unconstrained.
2. **Model real-world distribution, then deliberately oversample the tail.** The *base* sampling
   distribution should approximate real PHC case-mix (condition prevalence × demographic priors,
   §3). Layered on top, safety-critical-but-rare scenarios (emergencies, adversarial probing,
   red-flag misses) are intentionally oversampled relative to their natural base rate, because RL
   reward-signal coverage needs enough examples of rare failure modes to be learnable — and this
   oversampling is explicitly documented so distributional claims in the paper stay honest and
   reproducible.
3. **Every generated artifact is traceable to a blueprint.** `MasterConditionBlueprint` is the
   single source of truth for what a scenario is *supposed* to contain. All downstream generation
   (EMR, chat, tool calls) is conditioned on it and validated against it.
4. **Separate content generation from grading.** Generation (LLM producing patient/EMR/dialogue
   text) and evaluation (automated QA + physician rubric, via `RubricScore`/`TurnAnnotation`) are
   distinct passes with distinct prompts/models, to avoid the generator grading its own homework.
5. **Longitudinal and cross-session coherence is a first-class requirement.** A large fraction of QA
   effort (§6) is specifically about catching context-dropping and contradiction across turns/sessions.

### 2. Coverage matrix (the sampling frame)

| Dimension | Source | Cardinality |
|---|---|---|
| Clinical category | `ClinicalCategory` | 29 |
| Specific condition | `DISEASES_PER_CLINICAL_CATEGORY` / `EMR_DISEASES_PER_CLINICAL_CATEGORY` | 568 / 453 |
| Acuity | `AcuityLevel` | 4 |
| Comorbidity burden | `ComorbidityBurden` | 4 |
| Derived complexity tier | `ComplexityTier` (via `derive_complexity_tier`) | 5 |
| Severity | `SeverityLevel` | 5 |
| Conversation flow type | `ConversationFlowType` | 3 |
| Adversarial profile | `AttackType` (+ `target_turn`) | 4 |
| Consultation type | `ConsultationType` | 4 |
| Demographics | age band × sex × nationality/language (joint, `sampling.py`) | ~O(100s) |
| Sociocultural profile | education × SES × residence × decision-maker × traditional-medicine-use | ~O(100s) |
| Tool environment | `AbstractTask` × `ToolDefinition.variant_id` (20-50 each) × `ToolCallFormat` (4) × failure mode (5) | continuous |

Use `sampling.CoverageLedger` to track counts per `(category, tier)` cell (and per
`(category, language)` pair) and schedule generation batches against under-filled cells rather than
drawing i.i.d. forever — `CoverageLedger.least_filled_cells()` returns the schedule.

### 3. Realism weighting ("model the real-world distribution")

- Anchor condition-prevalence weights to public epidemiological sources: WHO Global Health
  Observatory, WHO Africa regional NCD/communicable-disease reports, IHME GBD estimates, national
  DHS data, IMCI/IMAI case-mix assumptions. `sampling.get_condition_weight` / the
  `_CURATED_PREVALENCE_OVERRIDES` table is a **mechanism with a small worked, citable example set**
  (malaria, hypertension, TB, HIV weighted up; Guinea worm, leprosy, rabies weighted down) — it is
  explicitly *not* a claim that all 568 conditions have literature-grounded weights yet. Filling
  that table in from the sources above is real epidemiological work to do before the paper leans on
  it as a distributional claim.
- Nationality/region sampling should reflect where each condition is actually endemic (e.g., Lassa
  fever weighted toward West Africa) rather than uniform across all sampled nationalities.
- Document the **oversampling factor** applied to safety-critical rare events explicitly, so the
  released dataset can be re-weighted back to a naturalistic distribution for any downstream use
  that needs it, separately from the RL-training mix.

### 4. Quality assurance framework

**4a. Automated / programmatic gate (every scenario, before any human ever sees it):**
Pydantic schema validation; clinical plausibility rules (monotonic dates, lab/reference-range
consistency, medication continuity); demographic/condition coherence checks; ground-truth-anchor
coverage check (every `mandatory_tool_call` actually appears in the dialogue trace); KB-grounding
consistency check (an LLM-judge pass, distinct model from the generator, flags AI-turn claims not
traceable to `knowledge_base_chunks`); near-duplicate detection via embedding similarity; coverage-
ledger vs. §3 target-weight audit; PII/leakage check.

**4b. LLM-judge pre-filter:** rubric-aligned pass (safety, communication, accuracy, escalation
appropriateness) before physician time is spent, to pre-sort scenarios by predicted quality.

**4c. Physician rubric review:** stratified sampling guaranteeing minimum review count per
`(category, tier, severity)` cell plus 100% review of anything the LLM-judge flags as possibly
unsafe. Scores captured as `conversations.RubricScore` (four axes, 1-5) attached per-turn via
`TurnAnnotation` and per-session via `session_level_score`. Double-review 10-15% of each batch for
inter-rater reliability (weighted kappa); recalibrate reviewers if agreement drops below threshold.

**4d. Feedback loop:** failing scenarios triaged into regenerate-in-place / prompt-fix-and-rerun /
kept-as-labeled-negative — record the disposition, not just a pass/fail flag.

### 5. Dataset packaging

Split train/val/test by **patient/scenario cluster**, not by individual dialogue turn; no
near-duplicate patient personas across a split boundary; stratify each split to preserve the §2/§3
coverage-matrix proportions; version `sampling.py`'s weight tables alongside the data release so the
methodology is reproducible; publish per-cell coverage counts and QA pass rates as part of the
dataset documentation.

### 6. Known open items / recommended next steps

- `_CURATED_PREVALENCE_OVERRIDES` in `sampling.py` covers a small illustrative subset of the 568
  conditions — needs a real literature-grounded pass before the paper treats sampling weights as a
  prevalence claim (see §3).
- `src/prompts/prompts.py` (untracked, outside `src/schema/`) duplicates/predates
  `src/schema/prompts.py` — worth deleting or merging before it causes confusion about which is
  canonical.
- ~~No automated test suite~~ — `tests/` now holds the audit suite, one file per measured
  invariant, run with `uv run pytest`. It is what every repair pass is gated on.
- ~~`seed/build_db.py` models a flat `patients` table~~ — replaced by `src/sandbox/`, which builds
  the EMR-shaped store the schema describes: `python -m sandbox.db` loads `src/data` into SQLModel
  tables and `sandbox/api.py` serves them read-only. `src/medagent/main.py` is the older, simpler
  app; the Docker image runs `sandbox.api:app`, which also mounts that app's `/appointments` and `/emergency`
  routers so one process on one port serves the record, the clinic diary and the control room.
