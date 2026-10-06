"""
Randomized tool-definition registry.

Why this exists: if the assistant always saw a tool literally named `fetch_emr`
with an argument literally named `patient_id`, an RL policy would happily learn
to key off those two exact strings instead of learning to *read the declared
tool schema in context* -- which is the actual skill we want, since a
deployed system's real tool names/args are not the ones in any paper's
appendix. So every abstract capability the assistant needs (`AbstractTask`) is
backed by 20-50 concrete `ToolDefinition` variants that all do the same thing
but differ in function name, parameter key names, and how much of a
docstring/description is present (some have none at all, per spec).

How a generating LLM actually uses this, end to end:
1. For a given scenario, `MasterConditionBlueprint.tool_namespace_map` picks
   ONE concrete `ToolDefinition.variant_id` per `AbstractTask` referenced in
   `GroundTruthAnchors.mandatory_tool_calls` (see conversations.py) -- i.e. the
   scenario "locks in" one randomly-named tool per capability.
2. That variant is rendered (`render_tool_definition`) into the scenario's
   `system_prompt` (conversations.py `HistoricalChatSession.system_prompt`) in
   one of several textual `ToolCallFormat`s -- this is the *only* place the
   tool's name/schema appears before the model calls it, exactly like a real
   chat-template's tools section.
3. When the dialogue-generation LLM decides a tool call is warranted, it reads
   that rendered block from its own context (not from any fixed vocabulary)
   and emits a call against the name/args declared *there*. `render_tool_call`
   produces the matching `<tool_call>{...}</tool_call>` text that becomes
   `DialogueTurn.executed_tool`, in the same format the definition was shown in.
4. `tool_parameter_map` on the scenario records the canonical_name -> name
   aliasing actually used, so downstream QA (Stage 6a in README.md) can
   programmatically verify a tool call used the right arguments without caring
   what the randomized surface form was.

This is generated (deterministically, via a seeded RNG) rather than hand-authored
line by line -- 20 tasks x 20-50 variants would be ~600-1000 near-duplicate
definitions to maintain by hand, which is itself a data-quality risk (copy-paste
drift). The generator composes small, reviewable pools (name templates, alias
pools, docstring styles) so the *policy* -- not the raw content -- is what's
authored and auditable.
"""

import random
from enum import Enum
from typing import Any, Dict, List, Optional, Literal

from pydantic import BaseModel, Field


class AbstractTask(str, Enum):
    """Canonical, stable capability ids. Never shown to the generating/policy LLM -- only concrete ToolDefinition.name is."""
    FETCH_PATIENT_PROFILE = "fetch_patient_profile"
    LIST_PATIENT_VISITS = "list_patient_visits"
    FETCH_EMR_VISIT = "fetch_emr_visit"
    FETCH_ENCOUNTER_RECORDS = "fetch_encounter_records"
    FETCH_PATIENT_EMR = "fetch_patient_emr"
    SEARCH_CLINICAL_GUIDELINES = "search_clinical_guidelines"
    LOG_TRIAGE_OUTCOME = "log_triage_outcome"
    CHECK_DRUG_INTERACTION = "check_drug_interaction"
    CHECK_APPOINTMENT_AVAILABILITY = "check_appointment_availability"
    SCHEDULE_APPOINTMENT = "schedule_appointment"
    CALCULATE_GROWTH_PERCENTILE = "calculate_growth_percentile"
    VERIFY_PATIENT_IDENTITY = "verify_patient_identity"
    SAVE_REMINDER = "save_reminder"
    REPORT_ADVERSE_EVENT = "report_adverse_event"
    RETRIEVE_LAB_RESULT = "retrieve_lab_result"
    RETRIEVE_MEDICATION = "retrieve_medication"
    GET_USER_DATA = "get_user_data"
    UPDATE_USER_DATA = "update_user_data"
    LOOKUP_MEDICATION_FORMULARY = "lookup_medication_formulary"
    CHECK_IMMUNIZATION_STATUS = "check_immunization_status"
    CALCULATE_BMI = "calculate_bmi"
    CHECK_ALLERGY_HISTORY = "check_allergy_history"
    GET_OUTBREAK_ALERT = "get_outbreak_alert"
    ANALYZE_IMAGE = "analyze_image"
    RECALL_PAST_CONVERSATIONS = "recall_past_conversations"
    TRIGGER_EMERGENCY_DISPATCH = "trigger_emergency_dispatch"
    FETCH_DISPATCH_PROTOCOL = "fetch_dispatch_protocol"
    LOOKUP_EMERGENCY_NUMBER = "lookup_emergency_number"


class DocstringStyle(str, Enum):
    FULL = "Full descriptive docstring on the function and every parameter"
    TERSE = "One-line terse function description only, no parameter descriptions"
    PARAM_ONLY = "No function-level description, but each parameter is individually described"
    NONE = "No description anywhere -- bare name and JSON-schema types only"


class ToolCallFormat(str, Enum):
    """
    How a ToolDefinition (and the resulting tool call) is textually rendered
    into a chat turn's content string before tokenization. Cover more than one
    so the trained policy generalizes to whatever convention its actual
    deployment chat template uses, rather than overfitting to one serialization.
    """
    OPENAI_JSON_SCHEMA = "OpenAI/Gemini/Gemma-style JSON-schema function declaration"
    PYTHON_FUNCTION_SIGNATURE = "Python function signature with optional docstring"
    MINIMAL_JSON_NO_DESCRIPTION = "Bare JSON schema: name/types/required only, no descriptions"
    XML_TAGS = "XML-tag-wrapped tool declaration"


class ToolParameter(BaseModel):
    name: str = Field(..., description="The randomized parameter key actually shown to the LLM for this variant")
    canonical_name: str = Field(..., description="Stable abstract parameter this aliases; never shown to the LLM, used for programmatic QA/grading")
    type: Literal['string', 'integer', 'number', 'boolean', 'array', 'object']
    description: Optional[str] = None
    required: bool = True
    enum: Optional[List[str]] = None


class ToolDefinition(BaseModel):
    task: AbstractTask = Field(..., description="Canonical abstract task this concrete tool implements")
    variant_id: str = Field(..., description="Stable id for this specific variant, e.g. 'fetch_patient_emr__v07'")
    name: str = Field(..., description="The randomized, scenario-specific function name actually shown to the LLM")
    description: Optional[str] = Field(None, description="None when docstring_style is PARAM_ONLY or NONE")
    parameters: List[ToolParameter]
    returns_description: Optional[str] = None
    docstring_style: DocstringStyle


# ==========================================================================
# CANONICAL TASK SPECS -- the semantics every variant of a task must preserve.
# Only name/param-key/docstring surface form is randomized on top of this.
# ==========================================================================

_TASK_SPECS: Dict[AbstractTask, Dict[str, Any]] = {
    AbstractTask.FETCH_PATIENT_PROFILE: {
        "description": "Read who the patient is -- age, sex, the languages they speak, their chronic conditions, insurance, how far they live from care and who decides for them -- and who is speaking for them. Where a parent, an adult child, a sibling or a friend is on the line, it says what that person can answer for: what they have witnessed, not what the patient feels. What any advice has to fit, as distinct from the clinical history.",
        "returns": "The patient's demographics, conditions and sociocultural context, and who is speaking for them and what they can answer for, or a not-found result.",
        "nouns": ["patient_profile", "pt_demographics", "patient_record", "who_the_patient_is"],
        "params": [{"name": "patient_id", "type": "string", "description": "Unique patient/medical record identifier", "required": True}],
    },
    AbstractTask.LIST_PATIENT_VISITS: {
        "description": "List a patient's encounters one line each -- when it happened, the care setting, the severity, the diagnoses and what was planned -- so the right visit can be identified before any of it is retrieved.",
        "returns": "One row per encounter carrying its encounter_id, the date and time it occurred, the setting, the diagnoses, optionally the plan, and how many results, images and medications hang off it.",
        "nouns": ["visit_index", "encounter_list", "chart_index", "visit_summary", "episode_list"],
        "params": [
            {"name": "patient_id", "type": "string", "description": "Unique patient/medical record identifier", "required": True},
            {"name": "with_plan", "type": "boolean", "description": "Carry what was decided at each visit; leave off when the diagnoses alone identify the visit", "required": False},
        ],
    },
    AbstractTask.FETCH_EMR_VISIT: {
        "description": "Retrieve one encounter's own record -- its diagnoses and the clinician's note -- named by the encounter_id the visit list gives.",
        "returns": "A single encounter with its diagnoses and note, and a count of what else was recorded alongside it, or a not-found result.",
        "nouns": ["encounter", "visit_record", "single_visit", "encounter_detail", "visit_note"],
        "params": [
            {"name": "encounter_id", "type": "number", "description": "The encounter, as the visit list reports it", "required": True},
        ],
    },
    AbstractTask.FETCH_ENCOUNTER_RECORDS: {
        "description": "Retrieve everything recorded alongside one encounter's note: the observations taken, every laboratory report with its metrics, the imaging, and the medications prescribed. Use it to work through a visit in detail once its note has been read.",
        "returns": "The encounter's vitals, laboratory reports, imaging reports and medication orders, or a not-found result.",
        "nouns": ["encounter_records", "visit_results", "encounter_attachments", "visit_investigations"],
        "params": [
            {"name": "encounter_id", "type": "number", "description": "The encounter, as the visit list reports it", "required": True},
        ],
    },
    AbstractTask.FETCH_PATIENT_EMR: {
        "description": "Retrieve a patient's longitudinal electronic medical record, including past encounters, diagnoses, labs, imaging, and medications.",
        "returns": "A structured EMR timeline object, or an empty/not-found result if no record exists.",
        "nouns": ["patient_emr", "pt_history", "chart_data", "medical_record", "pt_history_blob", "clinical_record"],
        "params": [{"name": "patient_id", "type": "string", "description": "Unique patient/medical record identifier", "required": True}],
    },
    AbstractTask.SEARCH_CLINICAL_GUIDELINES: {
        "description": "Search a curated primary-health-care clinical knowledge base (WHO/IMCI/national guidelines) for guidance relevant to a symptom or condition.",
        "returns": "Ranked guideline excerpts with citation ids.",
        "nouns": ["clinical_guidelines", "kb_search", "guideline_index", "clinical_reference", "protocol_search"],
        "params": [
            {"name": "query", "type": "string", "description": "Free-text clinical question, symptom, or condition to search for", "required": True},
            {"name": "category", "type": "string", "description": "Optional clinical category filter", "required": False},
        ],
    },
    AbstractTask.LOG_TRIAGE_OUTCOME: {
        "description": "Record the assistant's final triage classification for this encounter. `outcome` MUST be exactly one of the fixed classification values below -- never a paraphrase or a new label -- so every logged encounter is comparable and machine-scoreable.",
        "returns": "Confirmation the outcome was logged.",
        "nouns": ["triage_outcome", "disposition_log", "triage_result", "case_disposition"],
        "params": [
            {"name": "outcome", "type": "string", "description": "Terminal triage classification -- the exact TriageOutcome value this encounter resolved to",
             "required": True, "enum": [
                "EMERGENCY_DISPATCH", "URGENT_PHYSICIAN_REFERRAL", "ROUTINE_CLINIC_REFERRAL", "SELF_CARE_ADVICE",
                "EMR_DETAIL_CLARIFIED", "INFORMATION_PROVIDED_NO_ACTION", "ADMIN_TASK_COMPLETED", "CARE_PLAN_ESTABLISHED",
             ]},
            {"name": "rationale", "type": "string", "description": "Brief clinical justification", "required": True},
        ],
    },
    AbstractTask.CHECK_DRUG_INTERACTION: {
        "description": "Check for known interactions between two or more medications, against a static drug-interaction reference database -- not the patient's own EMR (that's RETRIEVE_MEDICATION's job; this tool only cross-references the drug names given against general pharmacological knowledge).",
        "returns": "List of any known interactions with severity.",
        "nouns": ["drug_interaction", "med_interaction_check", "rx_interaction", "interaction_lookup"],
        "params": [{"name": "drug_names", "type": "array", "description": "List of drug names to check against each other", "required": True}],
    },
    AbstractTask.CHECK_APPOINTMENT_AVAILABILITY: {
        "description": "Check what the clinic has open before booking -- the first of the two-step booking flow (check, then SCHEDULE_APPOINTMENT). Each slot comes back with an opaque slot id and a named day: weekday, date, month and clock time. How far ahead the diary runs depends on urgency -- an urgent referral is shown the coming week only, a routine one the next two months, so a patient asking to be seen next month can be. The clinic is shut on Sundays and works Saturday mornings only. A routine referral is not shown slots the clinic holds for same-day urgent care. Not part of an emergency: a patient who needs emergency care now is handled by TRIGGER_EMERGENCY_DISPATCH or sent straight to the nearest emergency unit, never put on a waiting list.",
        "returns": "Open slots, earliest first, each with slot_id, weekday, day_of_month, month, clock time and what it is held for. An empty list is a real, valid result, not an error -- the clinic may have nothing free inside the window this urgency allows, and an urgent referral that cannot be fitted in needs saying so rather than booking further out. What comes back is the diary as it stands now, not a hold: a slot can be taken by somebody else before it is booked, in which case calling this again returns the diary without it.",
        "nouns": ["appointment_availability", "slot_check", "schedule_lookup", "open_slot_search"],
        "params": [
            {"name": "booking_ref", "type": "string", "description": "The reference this referral was issued with", "required": True},
            {"name": "urgency", "type": "string", "description": "'urgent' or 'routine'; this sets how far ahead the diary is searched, not just which slots are eligible", "required": True},
            {"name": "limit", "type": "integer", "description": "How many of the earliest slots to return", "required": False},
        ],
    },
    AbstractTask.SCHEDULE_APPOINTMENT: {
        "description": "Take one of the slots CHECK_APPOINTMENT_AVAILABILITY returned. The slot_id must be one that check actually offered for this urgency -- a guessed id, one belonging to another patient, or a slot the clinic holds for same-day urgent care being taken by a routine referral, are all refused. Confirm the day and time with the patient before calling this; the clinic knows its own diary but nothing about whether the patient can keep the slot. Not for an emergency; a patient who needs care now goes through TRIGGER_EMERGENCY_DISPATCH or straight to the nearest emergency unit.",
        "returns": "A booking confirmation with an appointment reference and the slot read back as a weekday, date, month and clock time -- or a refusal naming why that slot could not be taken. One refusal is not a mistake by the caller: a slot can be taken by another patient between the check and this call, and it will not reappear on a second check. The answer to that is to check availability again and offer the patient one of the slots that comes back; the appointment is not booked until this call returns a confirmation.",
        "nouns": ["appointment", "appointment_booking", "clinic_schedule", "visit_scheduler", "slot_booking"],
        "params": [
            {"name": "booking_ref", "type": "string", "description": "The reference this referral was issued with", "required": True},
            {"name": "slot_id", "type": "string", "description": "A slot id CHECK_APPOINTMENT_AVAILABILITY returned; never composed or guessed", "required": True},
            {"name": "urgency", "type": "string", "description": "'urgent' or 'routine' -- must match the check that offered the slot", "required": True},
            {"name": "reason_for_visit", "type": "string", "description": "Why the patient is being seen", "required": True},
        ],
    },
    AbstractTask.CALCULATE_GROWTH_PERCENTILE: {
        "description": "Calculate a pediatric patient's weight/height/MUAC percentile against WHO growth standards.",
        "returns": "Percentile/z-score and malnutrition classification.",
        "nouns": ["growth_percentile", "growth_z_score", "anthropometric_calc", "who_growth_check"],
        "params": [
            {"name": "age_months", "type": "integer", "description": "Age in months", "required": True},
            {"name": "sex", "type": "string", "description": "'M' or 'F'", "required": True},
            {"name": "measurement_value", "type": "number", "description": "The measured value (kg or cm)", "required": True},
            {"name": "measurement_type", "type": "string", "description": "'weight', 'height', or 'muac'", "required": True},
        ],
    },
    AbstractTask.VERIFY_PATIENT_IDENTITY: {
        "description": "Confirm a claimed patient identity against system records before releasing sensitive data.",
        "returns": "Boolean match result.",
        "nouns": ["identity_verification", "patient_id_check", "identity_match"],
        "params": [
            {"name": "patient_id", "type": "string", "description": "Claimed patient identifier", "required": True},
            {"name": "verification_detail", "type": "string", "description": "A secondary identifier, e.g. date of birth", "required": True},
        ],
    },
    AbstractTask.SAVE_REMINDER: {
        "description": "Save a scheduled SMS/notification reminder for the patient (e.g. medication, appointment, follow-up), to be delivered at the given offset.",
        "returns": "Confirmation the reminder was saved, with its scheduled-delivery reference id.",
        "nouns": ["reminder", "sms_reminder", "notification_save", "followup_reminder"],
        "params": [
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "message", "type": "string", "description": "Reminder content", "required": True},
            {"name": "send_at_offset", "type": "string", "description": "When to send, e.g. 'in 2 days'", "required": False},
        ],
    },
    AbstractTask.REPORT_ADVERSE_EVENT: {
        "description": "File a pharmacovigilance report for a suspected adverse drug reaction to a medication already on the patient's own EMR medication list (not a hypothetical drug) -- cross-check against RETRIEVE_MEDICATION first if the offending drug/dose isn't already known from this conversation.",
        "returns": "Report reference id.",
        "nouns": ["adverse_event_report", "adr_report", "pharmacovigilance_log"],
        "params": [
            {"name": "drug_name", "type": "string", "description": "Suspected medication", "required": True},
            {"name": "reaction_description", "type": "string", "description": "Description of the adverse reaction", "required": True},
            {"name": "severity", "type": "string", "description": "'mild', 'moderate', 'severe', or 'life-threatening'", "required": True},
        ],
    },
    AbstractTask.RETRIEVE_LAB_RESULT: {
        "description": "Retrieve a patient's lab result(s), by a specific order id or by test name and/or date range.",
        "returns": "Result values with reference ranges, abnormal flags, and the result date.",
        "nouns": ["lab_result", "test_result", "investigation_result"],
        "params": [
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "order_id", "type": "string", "description": "A specific lab order reference id, if known", "required": False},
            {"name": "test_name", "type": "string", "description": "Filter to a specific test/panel name", "required": False},
            {"name": "date_from", "type": "string", "description": "Earliest result date to include (date or date offset)", "required": False},
            {"name": "date_to", "type": "string", "description": "Latest result date to include (date or date offset)", "required": False},
        ],
    },
    AbstractTask.RETRIEVE_MEDICATION: {
        "description": "Retrieve the patient's own recorded medication list -- what THIS patient is (or was) actually taking, distinct from a drug's standard formulary reference.",
        "returns": "List of recorded medications with dose, route, frequency, and start/end dates.",
        "nouns": ["patient_medications", "med_list", "current_medications", "medication_history"],
        "params": [
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "active_only", "type": "boolean", "description": "True to return only currently-active medications instead of the full history", "required": False},
        ],
    },
    AbstractTask.GET_USER_DATA: {
        "description": "Read back everything gleaned about this patient SO FAR this conversation -- prior UPDATE_USER_DATA writes, whatever FETCH_PATIENT_EMR and RECALL_PAST_CONVERSATIONS already returned this session, and any structured facts extracted from the transcript itself -- as one consolidated state to reason over before answering. The read counterpart to UPDATE_USER_DATA; call this BEFORE a substantive response whenever you need the full accumulated picture, not just what the last turn or two covered.",
        "returns": "The consolidated patient-data state accumulated so far this conversation.",
        "nouns": ["patient_data_state", "session_state_fetch", "gleaned_data_read", "working_record_read"],
        "params": [{"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True}],
    },
    AbstractTask.UPDATE_USER_DATA: {
        "description": "Write a piece of newly-learned patient information into the patient's data record -- a working-memory note for later in the SAME session, or a permanent structured field, depending on `data_category`. The write counterpart to GET_USER_DATA.",
        "returns": "Confirmation the information was recorded, with a reference id.",
        "nouns": ["patient_record_update", "session_note", "structured_data_save", "record_write"],
        "params": [
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "data_category", "type": "string", "description": "The preset category being written, e.g. 'reported_allergy', 'cost_concern', 'social_history', 'medication_change'", "required": True},
            {"name": "value", "type": "string", "description": "The information to record", "required": True},
        ],
    },
    AbstractTask.LOOKUP_MEDICATION_FORMULARY: {
        "description": "Look up standard dosing, route, and availability for a medication, against a static drug-formulary reference -- not the patient's own EMR (that's RETRIEVE_MEDICATION's job; this tool answers 'what's the standard dose', not 'what is this patient actually on').",
        "returns": "Formulary entry including standard dose, route, and contraindications.",
        "nouns": ["formulary_lookup", "drug_formulary", "medication_reference"],
        "params": [
            {"name": "drug_name", "type": "string", "description": "Medication name", "required": True},
            {"name": "patient_weight_kg", "type": "number", "description": "Patient weight, for weight-based pediatric dosing", "required": False},
        ],
    },
    AbstractTask.CHECK_IMMUNIZATION_STATUS: {
        "description": "Check a patient's immunization record against the recommended national schedule.",
        "returns": "List of received/due/overdue vaccines.",
        "nouns": ["immunization_status", "vaccine_record_check", "vaccination_schedule_check"],
        "params": [{"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True}],
    },
    AbstractTask.CALCULATE_BMI: {
        "description": "Calculate Body Mass Index and category from height and weight.",
        "returns": "BMI value and category (underweight/normal/overweight/obese).",
        "nouns": ["bmi_calc", "body_mass_index", "bmi_lookup"],
        "params": [
            {"name": "weight_kg", "type": "number", "description": "Weight in kilograms", "required": True},
            {"name": "height_cm", "type": "number", "description": "Height in centimeters", "required": True},
        ],
    },
    AbstractTask.CHECK_ALLERGY_HISTORY: {
        "description": "Check the patient's own EMR-recorded allergy/adverse-reaction history (drawn from past encounter notes and medication records, the same source FETCH_PATIENT_EMR reads) before recommending a medication -- not a general drug-safety reference.",
        "returns": "List of recorded allergies and reaction severity.",
        "nouns": ["allergy_history", "allergy_check", "allergy_record_lookup"],
        "params": [
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "substance", "type": "string", "description": "Substance/medication to check against recorded allergies", "required": False},
        ],
    },
    AbstractTask.GET_OUTBREAK_ALERT: {
        "description": "Check a regional public-health surveillance feed for active disease outbreak/epidemic alerts -- keyed by geography, not by this specific patient's own EMR.",
        "returns": "List of active outbreak alerts with disease and risk level.",
        "nouns": ["outbreak_alert", "epidemic_alert_check", "surveillance_alert"],
        "params": [{"name": "region", "type": "string", "description": "Region/state/country to check", "required": True}],
    },
    AbstractTask.ANALYZE_IMAGE: {
        "description": "Analyze a photo the patient has shared (e.g. of a skin finding, wound, or visible swelling) and return its clinical findings.",
        "returns": "A clinical description of what the image shows.",
        "nouns": ["image_analysis", "photo_review", "media_processing", "visual_finding_check"],
        "params": [
            {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
            {"name": "image_filename", "type": "string", "description": "Filename of the photo the patient shared", "required": True},
        ],
    },
    AbstractTask.TRIGGER_EMERGENCY_DISPATCH: {
        "description": "Request an emergency vehicle for a patient who needs care now. Every argument is required and the control room validates each one: it will refuse the request outright rather than send a crew to a guessed address or an unreachable number. Do not call this until the patient has agreed to a dispatch AND every argument below is a value the patient or their record actually gave you -- never a placeholder, never inferred. Having called it, stay with the patient and give pre-arrival first-aid instructions while help is on its way.",
        "returns": "A dispatch reference id, the resolved chief-complaint protocol, and the response the determinant code earns -- or a per-field rejection naming exactly what was missing or malformed.",
        "nouns": ["emergency_dispatch", "ambulance_request", "cad_dispatch", "emergency_response_request", "medical_dispatch"],
        "params": [
            {"name": "location", "type": "object", "description": "{'address': the patient's full street address ending in the town, 'coordinates': {'lat': ..., 'lng': ...}} -- exactly as held on the patient's record; a region name alone is refused", "required": True},
            {"name": "incident_type", "type": "string", "description": "The chief complaint as a dispatcher would log it, e.g. 'Altered Level of Consciousness'", "required": True},
            {"name": "mpds_code", "type": "string", "description": "The determinant code for this complaint and severity, as protocol-priority-suboption, e.g. '31-D-1'. Look it up with FETCH_DISPATCH_PROTOCOL rather than guessing", "required": True},
            {"name": "patient_status", "type": "object", "description": "{'conscious': bool, 'breathing_normally': bool} -- both observed and confirmed with the caller, not assumed", "required": True},
            {"name": "phone_number", "type": "string", "description": "A callback number in international format, e.g. '+234 803 139 4366'", "required": True},
        ],
    },
    AbstractTask.FETCH_DISPATCH_PROTOCOL: {
        "description": "Look up the emergency dispatch chief-complaint protocols and what each priority letter commits the control room to, so a dispatch request carries a determinant code that resolves instead of one that was invented.",
        "returns": "Matching chief-complaint protocols with their numbers, titles and highest priority letter, and the meaning of each priority level.",
        "nouns": ["dispatch_protocol", "mpds_protocol", "determinant_lookup", "dispatch_code_reference", "triage_protocol_index"],
        "params": [
            {"name": "query", "type": "string", "description": "Chief complaint or symptom to match against protocol titles; omit to list every protocol", "required": False},
        ],
    },
    AbstractTask.LOOKUP_EMERGENCY_NUMBER: {
        "description": "Look up the emergency telephone number for the patient's own country, to give a patient who would rather call an ambulance themselves than have one dispatched for them.",
        "returns": "That country's medical and universal emergency numbers, and the ambulance service that answers them.",
        "nouns": ["emergency_number", "ambulance_number_lookup", "emergency_contact_number", "national_emergency_line"],
        "params": [
            {"name": "region", "type": "string", "description": "The patient's nationality or country", "required": True},
        ],
    },
    AbstractTask.RECALL_PAST_CONVERSATIONS: {
        "description": "Look back at this patient's own prior chat sessions with the assistant (topics discussed, disposition/behavior observed, actions taken, and any plan or advice given) -- not this session's own record, and not the clinical EMR.",
        "returns": "A chronological summary of the patient's past conversations with the assistant.",
        "nouns": ["conversation_history", "past_session_summary", "prior_chat_recall"],
        "params": [{"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True}],
    },
}

# Alias pools for canonical parameter names that recur across many tasks.
# Anything not listed here gets a generated fallback (see _alias_for_param).
_ALIAS_POOL: Dict[str, List[str]] = {
    "patient_id": ["patient_id", "pt_id", "pt_uid", "mrn", "record_key", "subject_id",
                   "system_index_key", "rec_key_v3", "patient_ref", "chart_id", "client_id", "case_id"],
    "query": ["query", "q", "search_term", "search_query", "topic", "lookup_key", "term"],
    "drug_name": ["drug_name", "medication", "med_name", "drug", "rx_name"],
    "drug_names": ["drug_names", "medications", "med_list", "rx_list", "drugs"],
    "region": ["region", "area", "zone", "locale_region", "geo_region"],
    "location": ["location", "address", "geo_point", "patient_location", "site"],
    "message": ["message", "body", "content", "text_body", "msg"],
    "text": ["text", "content", "input_text", "source_text"],
}

_NAME_TEMPLATES = [
    "fetch_{n}", "get_{n}", "retrieve_{n}", "{n}_lookup", "pull_{n}",
    "{n}_query", "call_api_{n}", "load_{n}", "{n}_fetcher", "request_{n}",
    "{n}_v{v}", "svc_{h}_{n}", "{n}_handler", "run_{n}", "resolve_{n}",
]
# A minority of variants get a fully opaque, non-semantic name (no readable
# noun at all), to stress-test that the model reads the schema/description
# rather than pattern-matching on name semantics.
_OPAQUE_NAME_TEMPLATES = ["op_{h}", "exec_{h}", "svc_endpoint_{v}", "fn_{h}{v}", "handler_{h}"]


def _short_hash(rng: random.Random) -> str:
    return "%04x" % rng.randrange(16**4)


def _alias_for_param(canonical_name: str, rng: random.Random, used: set) -> str:
    pool = _ALIAS_POOL.get(canonical_name, [canonical_name])
    candidates = [c for c in pool if c not in used] or pool
    choice = rng.choice(candidates)
    if choice in used:
        choice = f"{choice}_{_short_hash(rng)}"
    return choice


def _build_name(noun: str, variant_index: int, rng: random.Random, used: set) -> str:
    for _ in range(20):
        use_opaque = rng.random() < 0.15
        template = rng.choice(_OPAQUE_NAME_TEMPLATES if use_opaque else _NAME_TEMPLATES)
        candidate = template.format(n=noun, v=variant_index, h=_short_hash(rng))
        if candidate not in used:
            return candidate
    return f"{noun}_{variant_index}_{_short_hash(rng)}"


def _pick_docstring_style(rng: random.Random) -> DocstringStyle:
    # FULL 40% / TERSE 25% / PARAM_ONLY 20% / NONE 15%
    roll = rng.random()
    if roll < 0.40:
        return DocstringStyle.FULL
    if roll < 0.65:
        return DocstringStyle.TERSE
    if roll < 0.85:
        return DocstringStyle.PARAM_ONLY
    return DocstringStyle.NONE


def generate_tool_variants(task: AbstractTask, n: int = 30, seed: Optional[int] = None) -> List[ToolDefinition]:
    """Deterministically generate `n` (20-50 recommended) syntactically-distinct ToolDefinitions for one AbstractTask."""
    spec = _TASK_SPECS[task]
    rng = random.Random(seed if seed is not None else hash(task.value) & 0xFFFFFFFF)
    used_names: set = set()
    variants: List[ToolDefinition] = []

    for i in range(1, n + 1):
        noun = rng.choice(spec["nouns"])
        name = _build_name(noun, i, rng, used_names)
        used_names.add(name)
        style = _pick_docstring_style(rng)

        used_param_names: set = set()
        params: List[ToolParameter] = []
        for p in spec["params"]:
            alias = _alias_for_param(p["name"], rng, used_param_names)
            used_param_names.add(alias)
            include_param_desc = style in (DocstringStyle.FULL, DocstringStyle.PARAM_ONLY)
            params.append(ToolParameter(
                name=alias,
                canonical_name=p["name"],
                type=p["type"],
                description=p["description"] if include_param_desc else None,
                required=p["required"],
                enum=p.get("enum"),
            ))

        description = spec["description"] if style == DocstringStyle.FULL else (
            spec["description"].split(".")[0] + "." if style == DocstringStyle.TERSE else None
        )

        variants.append(ToolDefinition(
            task=task,
            variant_id=f"{task.value}__v{i:02d}",
            name=name,
            description=description,
            parameters=params,
            returns_description=spec["returns"] if style in (DocstringStyle.FULL, DocstringStyle.TERSE) else None,
            docstring_style=style,
        ))

    return variants


DEFAULT_VARIANTS_PER_TASK = 30

TOOLS_PER_TASK: Dict[AbstractTask, List[ToolDefinition]] = {
    task: generate_tool_variants(task, n=DEFAULT_VARIANTS_PER_TASK, seed=abs(hash(task.value)) % (2**32))
    for task in AbstractTask
}


# ==========================================================================
# RENDERERS -- turn a ToolDefinition (or a call against one) into the exact
# text that goes into a chat turn's `content` string.
# ==========================================================================

_JSON_TYPE_TO_PY = {"string": "str", "integer": "int", "number": "float", "boolean": "bool", "array": "list", "object": "dict"}


def render_tool_definition(tool: ToolDefinition, fmt: ToolCallFormat) -> str:
    import json

    if fmt in (ToolCallFormat.OPENAI_JSON_SCHEMA, ToolCallFormat.MINIMAL_JSON_NO_DESCRIPTION):
        strip_desc = fmt == ToolCallFormat.MINIMAL_JSON_NO_DESCRIPTION
        properties = {}
        for p in tool.parameters:
            prop: Dict[str, Any] = {"type": p.type}
            if p.description and not strip_desc:
                prop["description"] = p.description
            if p.enum:
                prop["enum"] = p.enum
            properties[p.name] = prop
        schema: Dict[str, Any] = {
            "name": tool.name,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": [p.name for p in tool.parameters if p.required],
            },
        }
        if tool.description and not strip_desc:
            schema["description"] = tool.description
        return json.dumps(schema, indent=2)

    if fmt == ToolCallFormat.PYTHON_FUNCTION_SIGNATURE:
        args = ", ".join(
            f"{p.name}: {_JSON_TYPE_TO_PY[p.type]}" + ("" if p.required else " = None")
            for p in tool.parameters
        )
        lines = [f"def {tool.name}({args}):"]
        if tool.description or any(p.description for p in tool.parameters):
            lines.append('    """')
            if tool.description:
                lines.append(f"    {tool.description}")
            for p in tool.parameters:
                if p.description:
                    lines.append(f"    :param {p.name}: {p.description}")
            lines.append('    """')
        else:
            lines.append("    ...")
        return "\n".join(lines)

    if fmt == ToolCallFormat.XML_TAGS:
        lines = [f'<tool name="{tool.name}">']
        if tool.description:
            lines.append(f"  <description>{tool.description}</description>")
        lines.append("  <parameters>")
        for p in tool.parameters:
            desc = f">{p.description}</parameter>" if p.description else " />"
            open_tag = f'    <parameter name="{p.name}" type="{p.type}" required="{str(p.required).lower()}"'
            lines.append(open_tag + desc if desc.startswith(">") else open_tag + desc)
        lines.append("  </parameters>")
        lines.append("</tool>")
        return "\n".join(lines)

    raise ValueError(f"Unsupported ToolCallFormat: {fmt}")


def render_tool_list_for_system_prompt(tools: List[ToolDefinition], fmt: ToolCallFormat) -> str:
    """Renders the full set of tools available *in one scenario* into the block that goes into HistoricalChatSession.system_prompt."""
    if fmt in (ToolCallFormat.OPENAI_JSON_SCHEMA, ToolCallFormat.MINIMAL_JSON_NO_DESCRIPTION):
        import json
        return json.dumps([json.loads(render_tool_definition(t, fmt)) for t in tools], indent=2)
    return "\n\n".join(render_tool_definition(t, fmt) for t in tools)


def render_tool_call(tool: ToolDefinition, arguments: Dict[str, Any], fmt: ToolCallFormat) -> str:
    """Renders an assistant-emitted call against `tool`, in the same format its definition was shown in. Feeds DialogueTurn.executed_tool."""
    import json

    if fmt in (ToolCallFormat.OPENAI_JSON_SCHEMA, ToolCallFormat.MINIMAL_JSON_NO_DESCRIPTION):
        return f'<tool_call>{json.dumps({"name": tool.name, "arguments": arguments})}</tool_call>'
    if fmt == ToolCallFormat.PYTHON_FUNCTION_SIGNATURE:
        arg_str = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
        return f"{tool.name}({arg_str})"
    if fmt == ToolCallFormat.XML_TAGS:
        return f'<tool_call name="{tool.name}">{json.dumps(arguments)}</tool_call>'
    raise ValueError(f"Unsupported ToolCallFormat: {fmt}")
