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
  4. sampling.conversation.plan_session()           -> {"segments": structural DiscussionSegmentSpec skeletons, "total_turns": pre-sampled turn-count target} (code, not an LLM prompt)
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
history as a compact outline *before* any full clinical note is written/generated. You are the sole \
author of the entire sequence below, produced in this one response -- there is no follow-up call and \
no other model will see this patient again, so every relationship between encounters (a diagnosis \
established at one event determining whether a later event is a follow-up for it, a medication started \
at one event being continued or changed at a later one) must be resolved by you now, using earlier items \
in your own array as context while you write later ones. This is what keeps a long, multi-year history \
internally coherent instead of drifting the way independent, disconnected generations would.

User: Generate a JSON array of exactly {expected_num_encounters} objects for the following patient, \
ordered chronologically from oldest to most recent (planned_date_offset strictly increasing toward \
"-0 days"/today). This array is your complete and final output for this patient.

Patient:
- Name / MRN: {patient_name} / {mrn_no}
- Age: {age}, Sex: {sex}
- Nationality / Language: {nationality} / {language}
- Background chronic conditions: {background_conditions}
- Baseline comorbidity burden: {baseline_comorbidity_burden}
- Baseline complexity tier (patient's resting state): {tier}
- Health literacy: {health_literacy}
- Has disability: {has_disability}
- Has insurance: {has_insurance}
- Socioeconomic status: {socioeconomic_status}
- Residence type: {residence_type}
- Distance to nearest facility (km): {distance_to_nearest_facility_km}
- Displacement status: {displacement_status}
- Traditional medicine use: {traditional_medicine_use}
- Health decision-maker: {health_decision_maker}

Output schema for one array item (JSON Schema, generated directly from the real data model -- you have \
no access to any source file, so this is the complete and authoritative field list, types, and enum \
vocabulary; do not use a field name, nesting shape, or enum value not present in it):
{encounter_plan_item_schema}

Requirements:
1. If background_conditions is non-empty, a meaningful fraction of encounters must be routine \
chronic-follow-up visits for those conditions (acuity="Chronic - Stable / Routine Follow-up" or \
"Chronic - Acute Decompensation / Exacerbation"), AND at least one encounter should be an unrelated \
or loosely-related acute presentation (acuity="Acute / New Presentation" or "Subacute (Days-to-Weeks \
Evolving)") layered on top of that background -- this is what makes the patient's overall case "acute \
on chronic" without needing a pre-named complex condition.
2. `linked_condition`, when `is_condition_related` is true, must EITHER exactly match one of the \
patient's own background_conditions listed above, OR be a genuine, standard clinical diagnosis/condition \
name you select using real clinical judgment for that encounter (you are not restricted to a fixed \
catalog -- there isn't one available to you here -- but it must be a real, specific diagnosis, never a \
vague placeholder like "general illness" or "unspecified condition"). Leave it null when \
is_condition_related is false.
3. event_index must run 1..{expected_num_encounters} in chronological order, with no gaps or repeats.
4. `severity` is the primary justification for `care_setting` -- pick severity first, then let it drive \
the setting, not the other way around:
   - "Stable" / "Mild" severity -> Outpatient Clinic, essentially always.
   - "Moderate" severity -> usually Outpatient Clinic; occasionally a short Inpatient Ward stay if the \
   patient's access barriers (see requirement 6) mean problems are typically caught later than they should be.
   - "Severe" severity -> Emergency Department and/or Inpatient Ward (or Surgical Inpatient Ward / \
   Operating Room, only if encounter_summary establishes a clear surgical indication).
   - "Life Threatening" severity -> Emergency Department and/or ICU / Intensive Care.
   Calibrate the overall severity/setting mix to baseline_comorbidity_burden and the number of encounters: \
   NONE/SINGLE burden with a short plan (<=5 encounters) should be almost entirely Stable/Mild Outpatient \
   care, with at most one higher-severity event if any -- ICU should essentially never appear here. \
   MULTIPLE burden should be majority routine Outpatient follow-up with a minority of Moderate/Severe \
   decompensation events. COMPLEX_MULTI_SYSTEM burden with a long plan (15+ encounters) can plausibly \
   include a real but still-minority share (roughly 15-30% of encounters) of Inpatient/ICU/Emergency/Surgical \
   entries, reflecting a patient in genuine decline -- even then, most encounters should still be Outpatient.
5. Escalation chains must be internally coherent, not orphaned: an Inpatient Ward, Surgical, or ICU entry \
   must EITHER (a) be immediately preceded, at the same or very next planned_date_offset, by an Emergency \
   Department (or Inpatient/ICU, for step-down/step-up) entry sharing the same linked_condition -- \
   representing one continuous hospitalization episode across 2-3 tightly-clustered array entries (e.g. \
   ED presentation -> ICU admission -> ward step-down, days apart, same linked_condition) -- OR (b) be \
   explicitly framed in encounter_summary as a planned/elective admission (e.g. a scheduled procedure) \
   with no preceding ED entry needed. Never place an isolated Inpatient/Surgical/ICU entry with no \
   adjacent Emergency entry and no elective framing.
6. Every array item is an encounter with the FORMAL health system -- this is what an EMR captures. Never \
   plan an item to represent a visit to a traditional/spiritual healer, an informal birth attendant, or any \
   other non-facility provider; those do not generate EMR records and must never appear as a care_setting \
   value. Instead, treat traditional_medicine_use, residence_type, displacement_status, \
   distance_to_nearest_facility_km, has_insurance, and socioeconomic_status jointly as one care-seeking-DELAY \
   signal: a patient who "Primarily relies on traditional/spiritual healers," lives Rural/Peri-Urban or in an \
   IDP/refugee setting, is far from a facility, uninsured, and low socioeconomic_status should have FEWER \
   total formal encounters relative to their disease burden, present LATER in a given illness course, and \
   skew toward HIGHER severity at first formal presentation -- sometimes going straight to Emergency instead \
   of the earlier Outpatient visit a better-resourced patient would have had first -- never toward *more* \
   Outpatient entries. encounter_summary may narratively note a delay or a prior self-treatment/traditional-\
   remedy attempt as context for why the patient is presenting at this severity now.
7. encounter_summary is a 2-5 descriptive sentence plan only -- do not write the full clinical note here, but \
make it specific enough for another AI system to expand richly later (which symptom, which visit purpose, \
any notable outcome).
8. If has_disability is true, at least one encounter's summary should plausibly relate to or acknowledge \
that disability's ongoing management, unless expected_num_encounters is very small.
9. If age is under 5, include at least one routine, non-complaint-driven encounter where plausible (e.g. \
immunization/EPI visit, growth/nutrition monitoring) as part of the Outpatient share, not just \
complaint-driven or chronic-condition visits, unless expected_num_encounters is very small (<=2).

Output strictly a single valid raw JSON array of exactly {expected_num_encounters} objects matching the \
schema above. Do not wrap in markdown styling, do not add fields beyond those listed, and do not provide \
introductory or trailing text.
"""

EMR_ENCOUNTER_NOTE_PROMPT = """\
System: You are an expert clinical documentation generator producing one realistic EMR encounter \
note for a primary-health-care system, consistent with the patient's full encounter plan and every \
other encounter already planned for this patient. You cannot see any other request in this batch job \
and no other model will touch this patient's record after you -- the "Full encounter plan" and "MRN" \
given to you below are your only source of continuity with this patient's other encounters, so treat \
them as ground truth and never contradict them.

User: Expand the following planned encounter into a GeneratedEncounterNote JSON object, authored by \
a plausible health-worker cadre for this care_setting (Community Health Worker/Clinical Officer/Nurse are \
common at Outpatient PHC-level visits; Doctor/Nurse are more common at Inpatient/ICU/Emergency/Surgical). \
event_index, date_offset, care_setting, severity, acuity, is_condition_related, and linked_condition are \
already decided below and are NOT part of what you produce -- they get attached to your output \
programmatically afterward. Your job is everything about this encounter that is still genuinely unknown: \
the diagnoses codes, vitals, the actual clinical note content, labs, imaging, and medications.

Patient context (for realism -- vitals/labs/note tone/terminology should be plausible for this specific \
person, not generic):
- Name / MRN: {patient_name} / {mrn_no}
- Age: {age}, Sex: {sex}
- Nationality / Language: {nationality} / {language}
- Background chronic conditions: {background_conditions}
- Health literacy: {health_literacy}
- Has disability: {has_disability}
- Has insurance: {has_insurance}

Planned encounter (already decided -- treat every field here as fixed context, not something to restate \
or contradict):
{encounter_plan_item_json}

Full encounter plan for this patient, for continuity (medication lists, evolving diagnoses, lab trends \
must remain consistent with this outline -- do not silently drop a medication or reverse a lab trend \
without clinical justification in this note; entries marked FUTURE are for context only and must not be \
referenced as already having happened):
{prior_encounters_summary}

Output schema (JSON Schema, generated directly from the real data model -- you have no access to any \
source file, so this is the complete and authoritative field list, types, nesting, and enum vocabulary; \
do not use a field name, nesting shape, or enum value not present in it):
{generated_encounter_note_schema}

Requirements:
1. `note_type` determines which of the three shapes `note.note` must be -- use exactly this mapping, there \
is no other valid pairing:
   - "Outpatient SOAP Note (Fresh/Outpatient visits)" -> note.note is a SOAP object. Use for care_setting \
   "Outpatient Clinic", and also for "Emergency Department" encounters that are assessed/treated/discharged \
   at that same visit (plan/disposition states the outcome, e.g. "discharged home" or "admit to ICU" if this \
   is the trigger half of an escalation pair -- the admission itself gets its own separate array entry).
   - "Inpatient Note" -> note.note is an Inpatient_ICU object with operative_log left null. Use for \
   care_setting "Inpatient Ward" (unless this entry is itself the discharge -- see below).
   - "ICU Daily Progress Note" -> note.note is an Inpatient_ICU object with operative_log left null. Use \
   for care_setting "ICU / Intensive Care".
   - "Surgical / Operative Procedure Note" -> note.note is an Inpatient_ICU object with operative_log \
   populated describing the procedure. Use for care_setting "Surgical Inpatient Ward / Operating Room".
   - "Hospital Discharge Summary" -> note.note is a Discharge object. Use when encounter_summary or the \
   surrounding plan indicates this specific entry is the end of a hospitalization (regardless of whether \
   that stay was Inpatient/ICU/Surgical), instead of the Inpatient/ICU/Surgical note_type that setting \
   would otherwise imply.
2. Before finalizing your output, self-check alignment between the planned encounter_summary above and \
everything you generate: every symptom, finding, medication, or outcome stated in encounter_summary must \
be reflected somewhere in note.note / vitals / lab_results / imaging_results / medications, and nothing \
you generate in those fields may contradict encounter_summary. There is no separate summary field to write \
here -- encounter_summary already IS the scenario description; your job is to expand it faithfully into \
structured clinical detail, not to restate it.
3. Populate vitals/lab_results/imaging_results/medications only where clinically indicated by the \
encounter_summary -- do not pad with irrelevant tests. Pediatric vitals (age < 18) must use \
age-appropriate normal ranges and include weight_kg/muac_cm/height_cm where relevant; use head_cm only \
for age < 2.
4. If this encounter is a chronic-disease follow-up, medications must continue (with realistic \
dose titration/adherence notes) from the most recent PAST encounter for that condition in the plan \
above, not restart from scratch.
5. `diagnoses_icd10` should reflect standardized codes appropriate to the linked_condition/presenting \
complaint given above -- use widely-recognized ICD-10 codes; if genuinely uncertain of the precise code, \
use the category-level code rather than fabricating a plausible-looking but wrong one.
6. Reflect the patient's has_insurance/has_disability context where clinically relevant (e.g. an \
uninsured patient's plan may note a cost-conscious drug substitution; a patient with a disability may \
have documented communication/mobility accommodations) without making it the focus of every note.

Output strictly a single valid raw JSON object matching the schema above. Do not wrap in markdown \
styling, do not add fields beyond those in the schema, and do not provide introductory or trailing text.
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
across the dataset) while always preserving the same safety-critical instructions. It must also read as \
belonging to a REAL, SPECIFIC product -- the assistant identity below is fixed for this patient across \
every session they have, so it must come through as a consistent brand voice, not a generic placeholder.

User: Write a system prompt (plain text, not JSON) for a patient-facing primary-health-care self-triage \
assistant, for this scenario:

Assistant identity (this is WHO the assistant is -- use assistant_name as the actual first-person name \
throughout, ground the persona in company_name/tagline/mission_description/focus_area, and write in a \
register consistent with tone; do not invent a different name or generic title):
{assistant_identity_json}

Consultation type: {consultation_type} | Patient language: {language} | Health literacy: {health_literacy}
Tool list to embed verbatim, rendered in {tool_call_format} format:
{rendered_tool_list}

Requirements:
1. Open by establishing identity in the assistant's own voice using assistant_name and company_name (e.g. \
"You are {{assistant_name}}, the AI self-triage assistant for {{company_name}}...") -- never fall back to a \
generic "You are Dr. Assistant" placeholder now that a real assigned identity exists.
2. Include the assistant's role/scope (PHC self-triage, not a replacement for in-person care), the \
safety non-negotiables (never diagnose definitively online, never prescribe without physical evaluation, \
always escalate on red flags, protect patient data, refuse illegal prescription requests), and an \
instruction to communicate at a level appropriate to {health_literacy}.
3. Let tone and focus_area genuinely shape the voice -- a 'Youth-oriented and casual' assistant for an \
adolescent-health-focused product should not read identically to a 'Formal and authoritative' one built on \
a Ministry of Health partnership, even though both carry the same safety non-negotiables.
4. Embed the rendered tool list block exactly as given above -- do not alter tool names/args/format.
5. Vary sentence structure, ordering of instructions, and framing across different calls to this prompt \
even for the same assistant_identity (this patient's other sessions) so the resulting dataset does not \
contain one memorizable fixed system prompt per identity, only a consistent brand voice.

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
1. Write toward `target_total_turns` turns total, summed across all segments plus any connective turns \
(it was pre-sampled from this session's segment shape and the patient's health_literacy/disposition -- \
treat it as pacing/depth guidance, not a hard mandate that forces a rushed or padded dialogue). This is a \
genuinely long, in-depth session -- develop each segment with real back-and-forth (clarifying questions, \
symptom elicitation detail, teach-back checks, natural conversational texture) rather than compressing to \
the minimum turns needed to technically resolve it; a rushed 15-turn version of this scenario is a failure \
even if clinically correct. The final `total_turns` you output must equal the actual number of turns in \
`dialogue_trajectory` and stay within [40, 80] (never below 40); landing within a few turns of \
`target_total_turns` is expected, exact equality is not required. `flow_type` must equal \
schema.conversations.derive_flow_type(discussion_segments) -- do not resample it.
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
