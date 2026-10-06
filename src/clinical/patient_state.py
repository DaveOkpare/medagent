"""
What the assistant knows about the person it is talking to, in the shape it needs to reason from.

A consultation turns on a handful of things: what they came with, what they are allergic to, what
they already take, what they have had before, what their circumstances allow. The assistant learns
these across a conversation, and has to hold them somewhere it can read back whole before it
answers -- not as a transcript of its own tool calls, but as a state it keeps current.

The field names say what they hold. An abbreviation saves a few tokens per read and costs a reader --
a clinician checking a transcript, somebody writing the next tool -- the moment it takes to remember
whether `pgh` was gynaecological or general. The saving is a rounding error against a consultation;
the confusion is not. Each field holds whatever shape that fact needs: a string for the complaint, a
list for the allergies, a mapping for a drug and its dose. Nothing is required, because a
consultation that never turned to surgical history should not carry an empty one.
"""

from typing import Any, Dict, Optional, Tuple

# Every field this state holds, and what belongs in it. The assistant is shown this list, so each
# line has to say plainly what the field is for.
THE_PATIENT_STATE: Dict[str, str] = {
    "complaint": "what the patient came with, in their own terms",
    "complaint_history": "onset, course, and what makes the complaint better or worse",
    "red_flags": "the serious causes asked about for this complaint, found or ruled out",
    "allergies": "what the patient reacts to, and what each reaction was",
    "medications": "what is being taken now, with dose and how it is actually taken",
    "drug_history": "what was taken before, how it was tolerated, and adherence",
    "past_medical_history": "illnesses the patient has had",
    "past_surgical_history": "operations the patient has had, with when",
    "obstetric_gynaecological_history": "pregnancies, deliveries, periods and gynaecological history",
    "family_history": "illness in the family, where it bears on this complaint",
    "social_history": "tobacco, alcohol, occupation, and living circumstances",
    "chronic_conditions": "long-term conditions the patient carries, and how controlled each is",
    "investigations": "recent tests and what they showed",
    "immunisations": "vaccines given or due",
    "pregnancy": "whether the patient is pregnant, and the gestation if so",
    "social_determinants": "income, insurance, distance to care, literacy, and who decides",
    "preferences": "what the patient wants, and what constrains them -- cost, travel, language, belief",
    "plan": "what has been agreed with the patient so far this consultation",
}
EVERY_FIELD = "all"
# What a write that empties a field reports, as against one that fills it.
FORGOTTEN = "forgotten"


def known_field(field: str) -> Optional[str]:
    """The state field a name refers to, or `None` when this state holds no such thing.

    Args:
        field: The field name, as the assistant wrote it.

    Returns:
        The canonical short name, or `None`.
    """
    wanted = (field or "").strip().lower()
    return wanted if wanted in THE_PATIENT_STATE else None


def recalled(state: Dict[str, Any], field: str) -> Tuple[Dict[str, Any], Optional[str]]:
    """The part of the state a read asks for, and what to say when it asks for nothing known.

    Args:
        state: Everything held for this patient.
        field: One field, or `all` for the whole state.

    Returns:
        (what to return, a refusal to explain where the field is not one this state holds).
    """
    wanted = (field or EVERY_FIELD).strip().lower()
    if wanted in (EVERY_FIELD, "", "*"):
        return dict(state), None
    known = known_field(wanted)
    if known is None:
        return {}, f"no such field: {field}. This state holds: {', '.join(THE_PATIENT_STATE)}"
    return ({known: state[known]} if known in state else {}), None


def remembered(state: Dict[str, Any], field: str, value: Any) -> Optional[str]:
    """Put one fact into the state, in place.

    A field written again replaces what it held: this is a state the assistant keeps current, not a
    log of everything it has ever been told. Writing nothing to a field forgets it, which is what a
    patient correcting themselves means.

    Args:
        state: Everything held for this patient, written in place.
        field: Which field to write.
        value: What to hold there.

    Returns:
        `FORGOTTEN` where the write emptied the field, a refusal to explain where the field is not
        one this state holds, or `None` where it was filled.
    """
    known = known_field(field)
    if known is None:
        return f"no such field: {field}. This state holds: {', '.join(THE_PATIENT_STATE)}"
    if value in (None, "", [], {}):
        state.pop(known, None)
        return FORGOTTEN
    state[known] = value
    return None
