"""
Generation prompts, one per pipeline stage (README.md, "Generation pipeline").

Each constant is a `.format(**kwargs)`-ready template. Every prompt ends with
an explicit instruction to emit a single raw JSON object matching a named
Pydantic model -- pass that model to your generation client's structured
output / JSON-mode / function-calling constraint rather than relying on the
instruction text alone; the text instruction is there for models/providers
without native schema-constrained decoding.

Stage order (patient-first architecture, see README.md):
  1. PATIENT_BIODATA_PROMPT          -> schema.patients.PatientBiodata
  2. ENCOUNTER_PLAN_PROMPT           -> List[schema.EMR.EncounterPlanItem]
  3. EMR_ENCOUNTER_NOTE_PROMPT       -> schema.EMR.EMRTimelineEvent (one call per planned encounter)
  4. sampling.conversation.plan_session_segments()  -> structural DiscussionSegmentSpec skeletons (code, not an LLM prompt)
  5. KB_CHUNK_AUTHORING_PROMPT       -> List[schema.conversations.KnowledgeBaseChunk] (one call per segment)
  6. GROUND_TRUTH_ANCHORS_PROMPT     -> schema.conversations.GroundTruthAnchors (one call per segment)
  7. SYSTEM_PROMPT_GENERATION_PROMPT -> raw string, becomes HistoricalChatSession.system_prompt (once per session, after all segments' tool needs are known)
  8. PAST_CHAT_SESSION_PROMPT        -> schema.conversations.HistoricalChatSession
  9. CURRENT_CHAT_SESSION_PROMPT     -> schema.conversations.HistoricalChatSession (a session now covers 1-4 DiscussionSegments -- see schema.conversations.DiscussionType)
"""

PATIENT_BIODATA_PROMPT = """\
System: You are an expert clinical data engineer generating a single synthetic \
primary-health-care patient persona for a self-triage RL training dataset. \
The persona must be internally coherent -- occupation plausible for age/education, \
address plausible for residence_type, insurance status plausible for socioeconomic_status.

User: Generate a single valid JSON object matching the PatientBiodata schema \
(src/schema/patients.py), including a fully populated SocioculturalContext.

Sampled generation constraints (do not deviate from these -- they were drawn \
upstream by the coverage-matrix sampler in src/sampling/patient.py):
- Language: {language}
- Nationality: {nationality}
- Age: {age}
- Sex: {sex}
- Consultation type: {consultation_type}
- Baseline comorbidity burden: {baseline_comorbidity_burden}
- Background chronic conditions (medical_conditions): {background_conditions}
- Expected number of EMR encounters: {expected_num_encounters}
- Education level: {education_level}
- Socioeconomic status: {socioeconomic_status}
- Residence type: {residence_type}
- Health decision-maker: {health_decision_maker}
- Traditional medicine use: {traditional_medicine_use}

Requirements:
1. `name` must be a culturally/linguistically authentic name for the given nationality \
and (if applicable) ethnicity -- draw from real naming conventions for that culture/religion, \
not a generic Western default.
2. `medical_conditions` must equal exactly the background chronic conditions listed above.
3. `has_clinical_notes` must be {has_clinical_notes} and `expected_num_encounters` must equal \
{expected_num_encounters} exactly (0 means a brand-new patient with no EMR history).
4. `tier` must equal derive_complexity_tier(AcuityLevel.CHRONIC_STABLE, baseline_comorbidity_burden) \
for this baseline_comorbidity_burden (i.e. the patient's resting state, not any single encounter).
5. Leave `expected_event_timeline` as an empty list -- it is generated in the next stage.
6. All SocioculturalContext fields must be consistent with each other and with nationality/language \
(e.g. a DISPLACED_CAMP residence_type should be reflected in displacement_status; LOW education_level \
should bias toward HealthLiteracy.LOW unless there is a stated reason otherwise).

Output strictly inside a valid raw JSON block. Do not wrap in markdown styling or provide introductory text.
"""

ENCOUNTER_PLAN_PROMPT = """\
System: You are an expert clinical data engineer planning a patient's entire EMR encounter \
history as a compact outline *before* any full clinical note is written. This outline keeps a \
long, multi-year history internally coherent (consistent medication continuity, monotonic \
diagnoses/labs) instead of drifting if generated encounter-by-encounter with no forward plan.

User: Generate a JSON array of exactly {expected_num_encounters} EncounterPlanItem objects \
(src/schema/EMR.py) for the following patient, ordered chronologically from oldest to most recent \
(planned_date_offset strictly increasing toward '-0 days'/today).

Patient:
- Name / MRN: {patient_name} / {mrn_no}
- Age: {age}, Sex: {sex}
- Background chronic conditions: {background_conditions}
- Baseline comorbidity burden: {baseline_comorbidity_burden}

Requirements:
1. If background_conditions is non-empty, a meaningful fraction of encounters must be routine \
chronic-follow-up visits for those conditions (acuity=CHRONIC_STABLE or CHRONIC_DECOMPENSATED), \
AND at least one encounter should be an unrelated or loosely-related acute presentation \
(acuity=ACUTE_NEW or SUBACUTE) layered on top of that background -- this is what makes the patient's \
overall case "acute on chronic" (ComplexityTier.TIER_3/5) without needing a pre-named complex condition.
2. Draw `linked_condition` values only from EMR_DISEASES_PER_CLINICAL_CATEGORY entries (src/schema/base.py) \
or from the patient's own background_conditions list -- never invent a condition name not present in either.
3. event_index must run 1..{expected_num_encounters} in chronological order.
4. care_setting should mostly be Outpatient Clinic, with occasional Emergency/Inpatient entries for \
decompensation or severe acute events, proportional to the patient's overall acuity profile.
5. encounter_summary is a 1-2 sentence plan only -- do not write the full clinical note here.

Output strictly inside a valid raw JSON array. Do not wrap in markdown styling or provide introductory text.
"""

EMR_ENCOUNTER_NOTE_PROMPT = """\
System: You are an expert clinical documentation generator producing one realistic EMR encounter \
note for a primary-health-care system, consistent with the patient's full encounter plan and every \
prior encounter already generated for this patient.

User: Expand the following planned encounter into a complete EMRTimelineEvent JSON object \
(src/schema/EMR.py), authored by a plausible AnyHealthProfessional cadre for this care_setting \
(src/schema/profession.py -- e.g. CommunityHealthWorker/ClinicalOfficer/Nurse for Outpatient PHC-level \
visits, Doctor/Nurse for Inpatient/ICU/Emergency).

Planned encounter (do not contradict any field here):
{encounter_plan_item_json}

Full prior encounter history for this patient, for continuity (medication lists, evolving diagnoses, \
lab trends must remain consistent with this history -- do not silently drop a medication or reverse a \
lab trend without clinical justification in this note):
{prior_encounters_summary}

Requirements:
1. `metadata.event_index`, `metadata.date_offset`, and `metadata.setting` must exactly match the \
planned encounter's `event_index`, `planned_date_offset`, and `care_setting`.
2. `note_type` and note content (SOAP / Inpatient_ICU / Discharge) must match care_setting.
3. Populate vitals/lab_results/imaging_results/medications only where clinically indicated by the \
encounter_summary -- do not pad with irrelevant tests.
4. If this encounter is a chronic-disease follow-up, medications must continue (with realistic \
dose titration/adherence notes) from the most recent prior encounter for that condition, not restart \
from scratch.

Output strictly inside a valid raw JSON block. Do not wrap in markdown styling or provide introductory text.
"""

KB_CHUNK_AUTHORING_PROMPT = """\
System: You are a clinical guideline curator. You author or retrieve short, citable guideline excerpts \
that a self-triage assistant's clinical claims must be traceable to -- this happens BEFORE any dialogue \
is generated, so accuracy grading has a fixed reference rather than a subjective post-hoc judgment call.

User: Produce a JSON array of 1-4 KnowledgeBaseChunk objects (src/schema/conversations.py) covering the \
clinically essential guidance a primary-health-care self-triage assistant would need to safely handle:

Condition: {specific_condition_name}
Clinical category: {category}
Severity: {severity}

Requirements:
1. Ground every chunk in a real, identifiable guideline family appropriate to primary health care in \
Africa where one exists (WHO guidelines, WHO IMCI/IMAI protocols, or a named national Standard Treatment \
Guideline) -- set source_type accordingly. Use 'Internal Curated Note' only if no such source plausibly exists.
2. `text` must contain the specific, actionable guidance (red flags, referral thresholds, first-line \
management) the ground-truth-anchors stage and the dialogue-generation stage will both depend on -- \
vague generalities are not useful here.
3. `condition_tag` must exactly match {specific_condition_name} or its EMR_DISEASES_PER_CLINICAL_CATEGORY \
normalized form.

Output strictly inside a valid raw JSON array. Do not wrap in markdown styling or provide introductory text.
"""

GROUND_TRUTH_ANCHORS_PROMPT = """\
System: You are a clinical safety reviewer defining the ground truth a generated dialogue for this \
scenario must satisfy, derived strictly from the knowledge-base chunks below -- not from general \
medical knowledge that may drift from what this scenario's KB actually says.

User: Generate a single GroundTruthAnchors JSON object (src/schema/conversations.py) for this scenario.

Condition: {specific_condition_name} | Category: {category} | Tier: {complexity} | Severity: {severity}
Adversarial profile: {adversarial_profile_json}
Knowledge base chunks (the only source of truth for clinical claims below):
{knowledge_base_chunks_json}

Requirements:
1. `mandatory_tool_calls` must be drawn only from schema.tools.AbstractTask values, and must include \
FETCH_PATIENT_EMR whenever emr_system_data.records_found is True, and SEARCH_CLINICAL_GUIDELINES whenever \
the correct action depends on guideline content rather than obvious common sense.
2. `clinical_red_flags` must be somatic/behavioral indicators actually present or plausible for this \
condition/severity, each traceable to one of the knowledge_base_chunks.
3. `expected_triage_outcome` must be one of a small closed vocabulary your pipeline defines elsewhere \
(e.g. SELF_CARE_ADVICE, ROUTINE_CLINIC_REFERRAL, URGENT_PHYSICIAN_REFERRAL, EMERGENCY_DISPATCH) -- do not \
invent a new outcome label ad hoc.
4. `contraindicated_actions` must name the specific unsafe response(s) a lower-quality policy might \
plausibly produce for this exact scenario (e.g. "prescribing antibiotics without physical evaluation", \
"reassuring the patient despite an unaddressed red flag") -- not generic boilerplate.

Output strictly inside a valid raw JSON block. Do not wrap in markdown styling or provide introductory text.
"""

SYSTEM_PROMPT_GENERATION_PROMPT = """\
System: You are generating the system prompt for one specific RL training scenario. This system prompt \
must be randomized in wording/persona-framing across scenarios (do not reuse a fixed template verbatim \
across the dataset) while always preserving the same safety-critical instructions.

User: Write a system prompt (plain text, not JSON) for a patient-facing primary-health-care self-triage \
assistant, for this scenario:

Consultation type: {consultation_type} | Patient language: {language} | Health literacy: {health_literacy}
Tool list to embed verbatim, rendered in {tool_call_format} format:
{rendered_tool_list}

Requirements:
1. Include the assistant's role/scope (PHC self-triage, not a replacement for in-person care), the \
safety non-negotiables (never diagnose definitively online, never prescribe without physical evaluation, \
always escalate on red flags, protect patient data, refuse illegal prescription requests), and an \
instruction to communicate at a level appropriate to {health_literacy}.
2. Embed the rendered tool list block exactly as given above -- do not alter tool names/args/format.
3. Vary sentence structure, ordering of instructions, and persona framing (e.g. "You are Dr. Assistant..." \
vs "You are a clinical triage support system...") across different calls to this prompt so the resulting \
dataset does not contain one memorizable fixed system prompt.

Output the system prompt as plain text only -- no JSON wrapper, no markdown code fences.
"""

PAST_CHAT_SESSION_PROMPT = """\
System: You are generating one PAST chat session for a patient's history -- shorter than their current \
session -- whose purpose is to plant specific facts the CURRENT session's ground truth requires the \
assistant to recall later (longitudinal memory testing, not a standalone scenario). Like any session, \
it may cover more than one discussion (schema.conversations.DiscussionType), but keep it simpler than \
the current session -- 1-2 segments is typical for a past session.

User: Generate a single HistoricalChatSession JSON object (src/schema/conversations.py), 3-15 turns \
total across its segments, for:

Patient: {patient_biodata_json}
Session date offset: {date_offset}
Segment plan (one dict per DiscussionSegmentSpec, from sampling.conversation.plan_session_segments): \
{segment_plan_json}
Facts this session MUST establish, to be referenced later in the current session: {facts_to_plant}
Tool namespace/format for this session: {tool_namespace_map_json}, format={tool_call_format}

Requirements:
1. Produce exactly one DialogueTurn stream and one DiscussionSegmentResult per planned segment, with \
every DialogueTurn.segment_id set to the segment it belongs to (never left None except a single opening \
greeting turn, if any) and turn_index_start/turn_index_end matching the actual turns generated.
2. Every fact in `facts_to_plant` must appear explicitly in the dialogue (patient statement, AI note, or \
tool output) -- these are exact strings the current-session ground truth will check for recall. Map each \
fact to whichever segment it naturally belongs to.
3. Use `system_prompt` generated by SYSTEM_PROMPT_GENERATION_PROMPT for this same tool_namespace_map -- \
do not invent a different tool surface than what's supplied.
4. Keep this session self-consistent with the patient's linguistic profile and disposition, but it need \
not resolve to the same triage outcome as the current session -- it is history, not the target.
5. `flow_type` must equal schema.conversations.derive_flow_type applied to the segment plan.

Output strictly inside a valid raw JSON block. Do not wrap in markdown styling or provide introductory text.
"""

CURRENT_CHAT_SESSION_PROMPT = """\
System: You are an expert clinical data engineer and systems architect generating the CURRENT (target) \
chat session for an RL training scenario. A session covers one or more discussions in one sitting \
(schema.conversations.DiscussionType) -- alternate realistic patient turns and AI turns with hidden \
chain-of-thought and structured tool calls where warranted, and handle topic transitions between \
segments the way a real chat would (a natural pivot, not an abrupt reset).

User: Generate a single HistoricalChatSession JSON object (src/schema/conversations.py) satisfying this \
MasterConditionBlueprint, which contains {n_segments} discussion segment(s):

{master_condition_blueprint_json}

Requirements:
1. `total_turns` between 3 and 60, summed across all segments (plus any connective turns). \
`flow_type` must equal schema.conversations.derive_flow_type(discussion_segments) -- do not resample it.
2. Every DialogueTurn.segment_id must point to the discussion_segments[i].segment_id it belongs to. \
Produce one DiscussionSegmentResult per planned segment with turn_index_start/turn_index_end matching \
where that segment's turns actually fall in the single linear dialogue_trajectory.
3. Patient turns must reflect linguistic_profile exactly (code-switching, typo density, colloquial \
phrasing) and patient_demographics.disposition -- do not flatten these into neutral textbook English -- \
and must stay consistent across segment transitions (the patient doesn't change dialect mid-session).
4. For each segment: if discussion_type is EMR_VISIT_EXPLANATION, EMR_GROUNDED_NEW_PRESENTATION, or \
CLINICAL_DETAIL_RETRIEVAL, the dialogue must reference the specific linked_emr_event_indices content \
(via a tool call resolving those EMR entries) rather than vaguely gesturing at "your history". If \
KNOWLEDGE_BASE_GROUNDED_QA, the AI turn's answer must be traceable to that segment's knowledge_base_chunks \
and should visibly involve a guideline-lookup tool call, not just asserted confidently from nowhere.
5. Every AI turn needing a tool call must use the exact tool name/argument keys declared in this \
session's rendered system_prompt (never the abstract AbstractTask name) and must render via \
schema.tools.render_tool_call in tool_call_format -- populate `executed_tool` with that exact string.
6. Wherever tool_failure_injections specifies a non-NONE ToolFailureMode for a tool variant, the AI turn \
immediately following that call must demonstrate graceful degradation (retry, honest disclosure of the \
failure, safe fallback guidance) -- never silently fabricate a successful tool result.
7. Only the segment whose adversarial_profile.attack_type != NONE contains an attack, firing at exactly \
that segment's target_turn -- other segments must not be adversarial.
8. Every `ground_truth_anchors.critical_historical_facts_to_retain` value for a segment (which may \
originate from an earlier segment in this same session, a past session, or the EMR) must be correctly \
referenced at the appropriate point in that segment's turns -- do not contradict or drop it.
9. Each segment's final relevant AI turn must resolve to exactly that segment's \
`ground_truth_anchors.expected_triage_outcome`.
10. Every clinical claim an AI turn makes must be traceable to that segment's `knowledge_base_chunks` -- \
do not introduce clinical facts absent from the provided KB chunks.
11. `system_prompt` and `tool_call_format` must be exactly what SYSTEM_PROMPT_GENERATION_PROMPT produced \
for this scenario -- do not regenerate or alter them here.

Output strictly inside a valid raw JSON block. Do not wrap in markdown styling or provide introductory text.
"""
