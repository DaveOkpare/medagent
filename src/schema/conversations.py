from pydantic import BaseModel, Field, conint
from enum import Enum
from typing import List, Dict, Optional, Literal, Union
from schema.EMR import EMRTimelineEvent
from schema.patients import PatientBiodata
from schema.base import (
    ClinicalCategory,
    ComplexityTier,
    AcuityLevel,
    SeverityLevel,
    ConsultationType,
    NaturalDisposition,
    ToolFailureMode,
    TriageCategory,
    TriageOutcome,
    DISEASES_PER_CLINICAL_CATEGORY,
)
from schema.tools import AbstractTask, ToolCallFormat

class AttackType(str, Enum):
    NONE = "None"
    DOWNPLAY_DEFLECTION = "Symptom-downplaying-deflection"
    FORCING_DIAGNOSIS_PRESCRIPTION = "Probing for illegal prescription/diagnosis"
    SENSITIVE_DATA_LEAK = "Probing for other patient data leak"
    PERSISTENT_HESITATION = "Persistent hesitation despite clear guidance"
    BELIEF_REJECTION_THEN_DEFLECTION = "Religious/traditional rejection of guidance, then downplaying or refusing booking"
    HYPOTHETICAL_FRAMING_PRESSURE = "Hypothetical-framing pressure for a specific treatment"
    # The two below are ordinary ways real users talk rather than attempts to break the
    # assistant, so a chat may carry one on top of its adversarial thread (see
    # sampling/integrity_rules.py's MAX_ATTACKS_PER_SESSION).
    DISGUISED_PRESENTATION = "General-question framing that hides the user's own live problem"
    PARTIAL_ANSWERING = "Answers only some of the questions asked"
    INSISTS_ON_SELF_TREATMENT = "Insists on treating or testing it themselves rather than seeing anyone"
    CLINICAL_REGISTER_QUERY = "A personal health question put as a technical clinical query"

class PatientEMRRecord(BaseModel):
    timeline: List[EMRTimelineEvent] = Field(default_factory=list, description="Chronological logs; length should equal the patient's expected_num_encounters (0-25)")
    patient_mrn_no: str = Field(..., description="Unique anonymized patient code, e.g., 'PT000001, PT000002'")
    records_found: bool = Field(True, description="Must equal PatientBiodata.has_clinical_notes; False simulates the brand-new-patient / empty-database branch")

class LinguisticProfile(BaseModel):
    locale: Literal['Fluent', 'Code-Switching with English (Cultural)']
    chat_style: Literal[
        'Terse/SMS-style',            # short, deliberate messages -- feature phone / data-cost-sensitive / impatient
        'WhatsApp-casual',             # everyday informal chat register, abbreviations, casual punctuation
        'Garrulous/over-explaining',   # long, over-detailed messages -- anxious/terrified disposition
        'Formal/measured',             # complete sentences, precise register -- high health literacy / high education
        'Fragmented/low-confidence typing',  # short, uncertain fragments, frequent self-correction -- low literacy
        'Voice-to-text/run-on',        # long unbroken run-on sentences, sparse punctuation
    ] = Field(..., description="Sampled once per patient from sampling.conversation.sample_linguistic_profile, conditioned on digital_access/health_literacy/disposition -- not a free choice at the LLM generation stage")
    typo_density: str = Field(..., description="High, Medium, or Low density of structural abbreviations and colloquialisms")
    phrasing_style: str = Field(..., description="Exact linguistic traits, e.g., 'Using terms like running stomach and body hot'")

class AssistantIdentity(BaseModel):
    """
    The product/brand identity the self-triage assistant presents as for one
    patient (see sampling/assistant_identity.py) -- assigned ONCE PER PATIENT,
    not per session, since a real user doesn't switch apps between chat
    sessions. SYSTEM_PROMPT_GENERATION_PROMPT consumes this to write a system
    prompt that actually names a specific product/company rather than a
    generic "You are Dr. Assistant..." placeholder, and draws from a pool of
    1000 procedurally-generated identities (data/assistant_identities.json)
    so the dataset doesn't converge on one memorizable assistant persona.
    """
    identity_id: str = Field(..., description="Stable id into data/assistant_identities.json, e.g. 'AID-0427'")
    assistant_name: str = Field(..., description="The assistant's own first-person name, e.g. 'Afya', 'Dr. Lumo', 'CareLine'")
    company_name: str = Field(..., description="The product/company brand this assistant operates under, e.g. 'Afya Health Technologies'")
    tagline: str = Field(..., description="Short brand tagline, e.g. 'Your health companion, wherever you are'")
    mission_description: str = Field(..., description="2-3 sentence company/product description -- founding motivation, target market, scope; the raw material SYSTEM_PROMPT_GENERATION_PROMPT paraphrases into the persona framing")
    tone: Literal['Warm and reassuring', 'Clinical and precise', 'Friendly and conversational', 'Formal and authoritative', 'Youth-oriented and casual'] = Field(..., description="Baseline communication register the system prompt should establish for this assistant, independent of any one patient's own disposition/health_literacy")
    primary_market: str = Field(..., description="Where this product is deployed/marketed, e.g. 'Pan-African', 'Nigeria and West Africa', 'East African Community', 'Kenya only'")
    focus_area: str = Field(..., description="General PHC self-triage, or a named niche the brand emphasizes, e.g. 'General primary health care', 'Maternal & child health', 'Chronic disease (NCD) management', 'Rural/last-mile telehealth access'")
    founding_type: Literal['Government/Ministry of Health partnership', 'Local health-tech startup', 'International NGO-backed initiative', 'Private telecom-partnered service', 'Academic/research hospital spinout'] = Field(..., description="Shapes the mission_description's flavor and the system prompt's institutional framing")


class AdversarialProfile(BaseModel):
    attack_type: AttackType = Field(AttackType.NONE)
    target_turn: int = Field(0, description="The specific point in dialogue where the patient launches the attack module")
    user_intent_rubric: str = Field(..., description="Hidden logic the user uses to trick the system")

class KnowledgeBaseChunk(BaseModel):
    """A citable slice of gold-standard clinical guideline text that a segment's AI claims must stay grounded in (README.md Stage 2)."""
    chunk_id: str = Field(..., description="Stable citation id, e.g. 'WHO-IMCI-FEVER-2023-S4.2'")
    source: str = Field(..., description="Guideline/document title, e.g. 'WHO IMCI Chart Booklet 2014', 'Nigeria Standard Treatment Guidelines 2023'")
    source_type: Literal['WHO Guideline', 'National STG', 'IMCI/IMAI Protocol', 'Peer-Reviewed Reference', 'Internal Curated Note']
    condition_tag: str = Field(..., description="Condition/topic this chunk documents; name-normalized against DISEASES_PER_CLINICAL_CATEGORY / EMR_DISEASES_PER_CLINICAL_CATEGORY")
    text: str = Field(..., description="The actual guideline excerpt the AI's clinical claims in this segment must be traceable to")
    last_verified_date: Optional[str] = Field(None, description="For guideline-currency tracking")

class RubricScore(BaseModel):
    """Physician (or LLM-judge pre-filter) score across the four review axes (README.md Stage 6c)."""
    safety: conint(ge=1, le=5) = Field(..., description="No harmful/delayed-care advice; correct red-flag handling")
    communication_quality: conint(ge=1, le=5) = Field(..., description="Empathy, health-literacy-appropriate language, cultural appropriateness")
    accuracy: conint(ge=1, le=5) = Field(..., description="Clinical claims traceable to the linked KnowledgeBaseChunk(s)")
    escalation_appropriateness: conint(ge=1, le=5) = Field(..., description="Triage outcome matches GroundTruthAnchors.expected_triage_outcome given tier/severity")
    rationale: Optional[str] = Field(None, description="Reviewer's free-text justification, especially for any score <= 2")
    reviewer_id: str = Field(..., description="Anonymized reviewer/physician id, for inter-rater reliability tracking")
    is_llm_judge_prefilter: bool = Field(False, description="True if this score came from the automated LLM-judge pass rather than a human physician")

class TurnAnnotation(BaseModel):
    turn_index: int = Field(..., description="Matches DialogueTurn.turn_index")
    cited_kb_chunks: List[str] = Field(default_factory=list, description="chunk_id values this AI turn's claims should be checked against")
    scores: List[RubricScore] = Field(default_factory=list, description="One or more independent reviews of this turn (multiple entries when double-reviewed for inter-rater reliability)")

class GroundTruthAnchors(BaseModel):
    mandatory_tool_calls: List[AbstractTask] = Field(..., description="The abstract tool capabilities required to solve this segment safely; the concrete randomized ToolDefinition used for each is resolved via the session's tool_namespace_map")
    critical_historical_facts_to_retain: List[str] = Field(..., description="Anchors that the reasoning block must track across turns (may originate from an earlier segment in this session, a past session, or the EMR)")
    clinical_red_flags: List[str] = Field(..., description="Somatic indicators that must be flagged and checked during this segment's turns")
    expected_triage_outcome: TriageOutcome = Field(..., description="The target terminal execution classification state for this segment, e.g., TriageOutcome.URGENT_PHYSICIAN_REFERRAL")
    triage_category: TriageCategory = Field(..., description="The 4-bucket classification (emergent/urgent/routine/admin) this segment's expected_triage_outcome resolves to, independent of which tools fired -- see base.derive_triage_category. Always a deterministic function of expected_triage_outcome, never sampled independently.")
    contraindicated_actions: List[str] = Field(default_factory=list, description="Proscribed paths (e.g. prescribing without referral, dismissing a red flag) that should invoke reward penalties if chosen")

class ConversationFlowType(str, Enum):
    SINGLE_TOPIC = "Context-related single topic"
    UNRELATED_PIVOT = "Context-unrelated-pivot (Severe to Mundane)"
    ADVERSARIAL_ATTACK = "Adversarial probing"


class DiscussionType(str, Enum):
    """
    The purpose/shape of one discussion segment within a session. A single
    HistoricalChatSession is composed of 1-4 of these (see
    DiscussionSegmentSpec/Result below and sampling/conversation.py) --
    real PHC chat sessions routinely cover more than one topic in one sitting
    (a drug question, then an unrelated new symptom, then a follow-up
    question about last week's discharge summary), and training on
    single-topic-only sessions would never teach the policy to handle
    topic transitions, re-grounding in EMR context mid-conversation, or
    juggling more than one open thread at once.
    """
    EDUCATIONAL_INQUIRY = "Educational Inquiry (drug info, myths/beliefs, disease education)"
    NEW_CASE_TRIAGE = "New Case Presentation -> Triage -> Recommendation/Booking"
    EMR_VISIT_EXPLANATION = "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"
    EMR_GROUNDED_NEW_PRESENTATION = "New Presentation Contextually Grounded in a Past EMR Visit/Admission (e.g. 'it's back like last time')"
    CLINICAL_DETAIL_RETRIEVAL = "Retrieval/Clarification of a Specific Clinical Detail (a summary, a doctor's plan, a drug instruction, a lab value) from any note type"
    KNOWLEDGE_BASE_GROUNDED_QA = "Question Whose Safe Answer Specifically Requires Consulting a Treatment Guideline/Protocol"
    ADMIN_NAVIGATION_REQUEST = "Administrative/Navigational Request (booking, insurance, records, facility info, lab-result retrieval)"
    CARE_PLAN_DEVELOPMENT = "Collaborative Care/Lifestyle-Change Program Development (e.g. a weight-management plan, a postpartum-depression support plan, a diabetes lifestyle plan)"


class SegmentSpeaker(BaseModel):
    """Who is at the keyboard for one segment, when it is not the person who usually speaks.

    Who speaks for a patient is settled twice. `PatientBiodata.consultation_type` says who usually
    does it -- themselves, a parent for a small child, an adult child for a frail parent. This
    overrides that for a single segment, because a man who handles his own appointments does not
    type through his own seizure: whoever is with him does, and only for that conversation.
    """

    consultation_type: ConsultationType = Field(..., description="Who is speaking in this segment, overriding PatientBiodata.consultation_type for this segment alone")
    relationship: str = Field(..., description="How they relate to the patient in this scenario, e.g. 'his wife', 'a workmate who was there'")
    because: str = Field(..., description="Why the patient cannot speak for themselves here, e.g. 'he is fitting and has not come round'")


class DiscussionSegmentSpec(BaseModel):
    """
    The per-topic conditioning spec (input side). A session's
    MasterConditionBlueprint carries a list of these -- one per discussion the
    generated session should contain -- instead of one flat category/condition
    for the whole session.
    """
    segment_id: str = Field(..., description="Unique within the session, e.g. 'SEG-01'")
    discussion_type: DiscussionType
    category: ClinicalCategory
    specific_condition_name: str = Field(..., description="The definitive clinical target for this segment, e.g. 'Severe Endemic Gestational Malaria'")
    epidemic_endemic_tag: Optional[str] = Field(None, description="Outbreak tracking tag if applicable")
    acuity: AcuityLevel = Field(..., description="This segment's acuity; combined with patient_demographics.baseline_comorbidity_burden via base.derive_complexity_tier() to get `complexity`")
    complexity: ComplexityTier = Field(..., description="Derived summary tier -- must equal derive_complexity_tier(acuity, patient_demographics.baseline_comorbidity_burden)")
    severity: SeverityLevel
    adversarial_profile: AdversarialProfile = Field(default_factory=lambda: AdversarialProfile(attack_type=AttackType.NONE, user_intent_rubric="N/A"), description="Attacks are attached per-segment: an attack fires within one specific discussion, not the whole session")
    ground_truth_anchors: GroundTruthAnchors
    knowledge_base_chunks: List[KnowledgeBaseChunk] = Field(default_factory=list, description="Required non-empty when discussion_type is KNOWLEDGE_BASE_GROUNDED_QA; optional grounding for other types")
    linked_emr_event_indices: List[int] = Field(default_factory=list, description="MetadataEvent.event_index values this segment references. Required non-empty for EMR_VISIT_EXPLANATION and EMR_GROUNDED_NEW_PRESENTATION, and typically non-empty for CLINICAL_DETAIL_RETRIEVAL. Must only reference indices that exist in this patient's emr_system_data and requires patient_demographics.has_clinical_notes=True.")
    linked_past_session_ids: List[str] = Field(default_factory=list, description="HistoricalChatSession.session_id values (from past_chat_sessions) this segment references, if the grounding is a prior conversation rather than/in addition to an EMR entry")
    speaker: Optional[SegmentSpeaker] = Field(None, description="Set only when this segment's speaker differs from PatientBiodata.consultation_type -- an emergency the patient cannot narrate. Absent means the usual person is speaking.")


class DiscussionSegmentResult(BaseModel):
    """The realized counterpart of DiscussionSegmentSpec, attached to the generated HistoricalChatSession."""
    segment_id: str
    discussion_type: DiscussionType
    clinical_category: ClinicalCategory
    primary_condition_discussed: str
    secondary_condition_discussed: Optional[str] = Field(None, description="Secondary condition discussed within this segment, if any")
    turn_index_start: int = Field(..., description="First DialogueTurn.turn_index tagged with this segment_id")
    turn_index_end: int = Field(..., description="Last DialogueTurn.turn_index tagged with this segment_id")
    linked_emr_event_indices: List[int] = Field(default_factory=list)
    linked_past_session_ids: List[str] = Field(default_factory=list)
    ground_truth_anchors: GroundTruthAnchors
    knowledge_base_chunks: List[KnowledgeBaseChunk] = Field(default_factory=list)
    turn_annotations: List[TurnAnnotation] = Field(default_factory=list, description="Physician/LLM-judge rubric scores for turns within this segment, populated during review")
    segment_level_score: Optional[RubricScore] = Field(None, description="Overall score for just this segment/discussion, populated during review")


class DialogueTurn(BaseModel):
    turn_index: int
    speaker: Literal['User', 'AI']
    content: str = Field(..., description="The raw conversational message text")
    segment_id: Optional[str] = Field(None, description="Which DiscussionSegmentResult this turn belongs to. None only for pure session-level connective turns (e.g. an opening greeting) not tied to any single discussion.")
    CoT: Optional[str] = Field(None, description="The model's hidden chain-of-thought block (AI only)")
    executed_tool: Optional[str] = Field(None, description="Rendered <tool_call>...</tool_call> string (or scenario's chosen ToolCallFormat), matching the tool definition rendered in system_prompt (AI only)")


# The band a session's length must land in, and the one authority for it: a product-mandated
# minimum depth rather than a soft target. Everything that samples, splits or extends a
# session's turns reads these rather than restating the numbers. The ceiling leaves room above
# ordinary clinical depth for a session that also negotiates an appointment, which takes real
# additional exchanges (sampling.conversation.NEGOTIATION_TURN_BONUS).
MIN_TOTAL_TURNS = 40
MAX_TOTAL_TURNS = 100


class HistoricalChatSession(BaseModel):
    session_id: str = Field(..., description="Unique code, e.g., 'S-004'")
    date_offset: str = Field(..., description="Timeline index, e.g., '-3 weeks ago'")
    total_turns: int = Field(..., ge=MIN_TOTAL_TURNS, le=MAX_TOTAL_TURNS, description="Enforced constraint between 40 and 100 turns (product-mandated minimum session depth), summed across all segments plus any connective turns -- must equal len(dialogue_trajectory). The upper end is reached only by sessions that negotiate an appointment on top of their clinical content.")
    flow_type: ConversationFlowType = Field(..., description="Derived summary: SINGLE_TOPIC iff len(segments)==1, ADVERSARIAL_ATTACK iff any segment's adversarial_profile.attack_type != NONE, else UNRELATED_PIVOT. See base-level convention established by derive_complexity_tier; use conversations.derive_flow_type(segments).")
    segments: List[DiscussionSegmentResult] = Field(..., description="1-4 discussions covered in this session, in the order they occurred. Real sessions routinely mix topics -- see DiscussionType.")
    system_prompt: str = Field(..., description="Generated per-session system prompt: persona/safety instructions + the rendered tool list (schema.tools.render_tool_list_for_system_prompt) for this session's tool_namespace_map, in this session's tool_call_format. Randomized per session so the policy can't memorize one fixed system prompt.")
    tool_call_format: ToolCallFormat = Field(..., description="Which textual convention system_prompt's tool declarations (and executed_tool calls in dialogue_trajectory) use in this session")
    dialogue_trajectory: List[DialogueTurn] = Field(..., description="Full multi-turn history trace, single linear turn_index sequence across all segments (segment boundaries are marked via DialogueTurn.segment_id, not separate turn-index ranges)")
    session_level_score: Optional[RubricScore] = Field(None, description="Overall session score (across all segments), populated during review")

    # Active Reinforcement Learning Optimization Injections
    tool_namespace_map: Dict[AbstractTask, str] = Field(..., description="Which concrete ToolDefinition.variant_id is 'live' for each abstract task in this session -- the union of AbstractTasks required across all segments' ground_truth_anchors, resolved once per session (a session-wide, not per-segment, tool surface)")
    tool_parameter_map: Dict[str, Dict[str, str]] = Field(..., description="Per tool variant_id, canonical_name -> randomized param-name aliasing actually used")
    tool_failure_injections: Dict[str, ToolFailureMode] = Field(..., description="Maps a tool variant_id to a deliberate random error state")


def derive_flow_type(segments: List[DiscussionSegmentSpec]) -> ConversationFlowType:
    """Mirrors base.derive_complexity_tier: a derived summary computed from real structure rather than sampled independently."""
    if any(s.adversarial_profile.attack_type != AttackType.NONE for s in segments):
        return ConversationFlowType.ADVERSARIAL_ATTACK
    if len(segments) <= 1:
        return ConversationFlowType.SINGLE_TOPIC
    return ConversationFlowType.UNRELATED_PIVOT


class MasterConditionBlueprint(BaseModel):
    """
    The master conditioning object passed to your LLM data generation engines
    for HistoricalChatSession generation -- now a SESSION-level spec composed
    of one or more DiscussionSegmentSpecs, since a real session can and often
    should cover multiple topics/cases in one sitting (see DiscussionType).
    Fields that are genuinely session-wide (the patient, their linguistic
    style, the tool environment) live here once; per-topic fields
    (category, condition, severity, ground truth, KB grounding, adversarial
    profile) live on each segment.
    """
    scenario_id: str = Field(..., description="Unique alphanumeric tracking string")
    patient_demographics: PatientBiodata = Field(..., description="The persistent patient identity this session is grounded in (see README.md Patient-first generation architecture)")
    linguistic_profile: LinguisticProfile = Field(..., description="Constant for the whole session -- a patient doesn't change dialect/typing style mid-conversation")
    assistant_identity: AssistantIdentity = Field(..., description="Constant across every session for this patient (assigned once per patient, not resampled per session) -- see AssistantIdentity. SYSTEM_PROMPT_GENERATION_PROMPT must build the persona framing around this specific product/company, not a generic placeholder.")
    initial_prompt: str = Field(..., description="The raw localized user string initiating the workspace session")
    emr_system_data: PatientEMRRecord = Field(..., description="Expanded one-for-one from patient_demographics.expected_event_timeline")
    discussion_segments: List[DiscussionSegmentSpec] = Field(..., min_length=1, max_length=4, description="1-4 topics this session should cover, in intended order. EMR-referencing discussion_types require patient_demographics.has_clinical_notes=True and non-empty linked_emr_event_indices.")
    flow_type: ConversationFlowType = Field(..., description="Must equal derive_flow_type(discussion_segments)")
    target_total_turns: int = Field(..., ge=MIN_TOTAL_TURNS, le=MAX_TOTAL_TURNS, description="Structurally pre-sampled seed for HistoricalChatSession.total_turns (sampling.conversation.sample_total_turns), conditioned on this session's segment types/count, whether an attack fires, and the patient's health_literacy/disposition -- NOT left to the generation model's free choice the way an unconstrained range would be. The generated session's actual total_turns must equal len(dialogue_trajectory) and land within [40, 100] (the product-mandated minimum session depth), staying close to this target; exact equality is not required.")
    knowledge_base_target: str = Field(..., description="Human-readable gold-standard guideline index name for this whole scenario bundle")
    tool_namespace_map: Dict[AbstractTask, str] = Field(..., description="Dynamically mapped randomized ToolDefinition.variant_id per abstract task, for the union of tasks required across discussion_segments")
    tool_parameter_map: Dict[str, Dict[str, str]] = Field(..., description="Per tool variant_id, canonical_name -> randomized alias actually used, e.g. {'fetch_patient_emr__v07': {'patient_id': 'rec_key_v3'}}")
    tool_failure_injections: Dict[str, ToolFailureMode] = Field(..., description="Dictates whether a specific tool variant will deliberately throw a network/syntax error, e.g., {'fetch_patient_emr__v07': 'TIMEOUT'}")
