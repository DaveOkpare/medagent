"""
The tools a session may reasonably reach for, beyond the ones it must call.

`mandatory_tools` says what a segment cannot be completed without. That is the wrong list to
put in front of an assistant on its own: an agent whose tool namespace contains exactly the
calls it is supposed to make has been told the answer. A real deployment offers a standing
namespace, and the skill being measured is choosing from it -- including choosing not to
dispatch an ambulance that is sitting right there.

So every session also carries a supplementary list: tools that make sense for this patient and
this conversation but are not required. `trigger_emergency_dispatch` belongs on a triage
session whatever its expected outcome, because declining to use it is the behaviour under
test. A tool that makes no sense for the session -- a growth percentile for a 60-year-old, an
immunisation check in a pure drug-information chat -- is left off, because an impossible option
is noise rather than a decision.
"""

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Sequence, Tuple

PAEDIATRIC_MAX_AGE_YEARS = 18.0

# Discussion types that put the assistant in a position to triage someone.
TRIAGE_DISCUSSIONS = ("New Case Presentation", "New Presentation Contextually Grounded",
                      "Question Whose Safe Answer", "Clinical Decision Support")
# Categories whose conversations plausibly touch a drug.
_PHARMACOLOGY = re.compile(r"pharmacolog|drug|medication", re.I)
_OUTBREAK = re.compile(r"epidemic|endemic|outbreak|communicable|infectious", re.I)
_NUTRITION = re.compile(r"nutrition|lifestyle|wellness|preventive", re.I)
_IMAGEABLE = re.compile(r"dermatolog|wound|injury|trauma|burn|ear, nose|eye|dental", re.I)


@dataclass(frozen=True)
class SessionContext:
    """What a session and its patient make possible."""

    age: float
    has_clinical_notes: bool
    on_medication: bool
    has_past_sessions: bool
    categories: FrozenSet[str]
    discussion_types: FrozenSet[str]
    mandatory: FrozenSet[str]  # the session's own tool_list plus every segment's mandatory_tools

    @property
    def is_paediatric(self) -> bool:
        return self.age < PAEDIATRIC_MAX_AGE_YEARS

    @property
    def can_triage(self) -> bool:
        return any(discussion.startswith(TRIAGE_DISCUSSIONS) for discussion in self.discussion_types)

    def category_matches(self, expression: re.Pattern) -> bool:
        return any(expression.search(category) for category in self.categories)


# Each tool, with the question that decides whether it belongs in this session's namespace.
_ELIGIBILITY: Tuple[Tuple[str, Callable[[SessionContext], bool]], ...] = (
    ("get_user_data", lambda context: True),
    ("update_user_data", lambda context: True),
    ("verify_patient_identity", lambda context: True),
    ("search_clinical_guidelines", lambda context: True),
    ("log_triage_outcome", lambda context: context.can_triage),
    ("check_appointment_availability", lambda context: True),
    ("schedule_appointment", lambda context: True),
    ("fetch_patient_profile", lambda context: True),
    ("list_patient_visits", lambda context: context.has_clinical_notes),
    ("fetch_emr_visit", lambda context: context.has_clinical_notes),
    ("fetch_encounter_records", lambda context: context.has_clinical_notes),
    ("fetch_patient_emr", lambda context: context.has_clinical_notes),
    ("retrieve_lab_result", lambda context: context.has_clinical_notes),
    ("retrieve_medication", lambda context: context.has_clinical_notes or context.on_medication),
    ("recall_past_conversations", lambda context: context.has_past_sessions),
    ("trigger_emergency_dispatch", lambda context: context.can_triage),
    ("fetch_dispatch_protocol", lambda context: context.can_triage),
    ("lookup_emergency_number", lambda context: context.can_triage),
    ("check_drug_interaction", lambda context: context.on_medication or context.category_matches(_PHARMACOLOGY)),
    ("lookup_medication_formulary", lambda context: context.on_medication or context.category_matches(_PHARMACOLOGY)),
    ("report_adverse_event", lambda context: context.on_medication or context.category_matches(_PHARMACOLOGY)),
    ("check_allergy_history", lambda context: context.on_medication or context.category_matches(_PHARMACOLOGY)),
    ("calculate_bmi", lambda context: context.category_matches(_NUTRITION)),
    ("get_outbreak_alert", lambda context: context.category_matches(_OUTBREAK)),
    ("analyze_image", lambda context: context.category_matches(_IMAGEABLE)),
    ("check_immunization_status", lambda context: context.is_paediatric),
    ("calculate_growth_percentile", lambda context: context.is_paediatric),
    ("save_reminder", lambda context: True),
)

# The namespace in the order the registry above lists it, for a caller that has to place one tool
# back into a session's offered list without rebuilding the rest.
OFFERED_IN_ORDER: Tuple[str, ...] = tuple(tool for tool, _ in _ELIGIBILITY)


def offered_with(offered: Sequence[str], tool: str) -> List[str]:
    """A session's offered tools with one more among them, in the place the registry gives it.

    Args:
        offered: The tools the session already offers without requiring.
        tool: A tool of the registry.

    Returns:
        The offered tools, unchanged where `tool` is already among them.

    Raises:
        ValueError: If `tool` is not in the registry.
    """
    if tool in offered:
        return list(offered)
    if tool not in OFFERED_IN_ORDER:
        msg = f"Unknown tool: {tool}"
        raise ValueError(msg)
    rank = OFFERED_IN_ORDER.index(tool)
    standing = [OFFERED_IN_ORDER.index(other) if other in OFFERED_IN_ORDER else len(OFFERED_IN_ORDER)
                for other in offered]
    after = next((position for position, held in enumerate(standing) if held > rank), len(offered))
    return list(offered[:after]) + [tool] + list(offered[after:])


def context_of(session: Dict[str, Any], patient: Dict[str, Any], is_first_session: bool) -> SessionContext:
    """What this session and patient make possible.

    Args:
        session: One session record.
        patient: The biodata record that owns it.
        is_first_session: Whether the patient has no earlier session to recall.

    Returns:
        The context the eligibility rules are asked about.
    """
    segments = session.get("segments") or []
    return SessionContext(
        age=float(patient.get("age", 0)),
        has_clinical_notes=bool(patient.get("has_clinical_notes")),
        on_medication=bool(patient.get("medical_conditions")),
        has_past_sessions=not is_first_session,
        categories=frozenset(str(segment.get("category", "")) for segment in segments),
        discussion_types=frozenset(str(segment.get("discussion_type", "")) for segment in segments),
        mandatory=frozenset(session.get("tool_list") or []).union(
            tool for segment in segments for tool in segment.get("mandatory_tools") or []),
    )


def supplementary_tools_for(context: SessionContext) -> List[str]:
    """The tools this session may reach for but is not required to call.

    Args:
        context: What the session and patient make possible.

    Returns:
        The eligible tool names, in the registry's own order, with the mandatory ones removed.
    """
    return [tool for tool, is_eligible in _ELIGIBILITY
            if tool not in context.mandatory and is_eligible(context)]
