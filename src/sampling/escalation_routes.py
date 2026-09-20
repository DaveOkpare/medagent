"""
How an emergency actually gets the patient in front of help.

Telling someone their child is dying is the easy half. What happens next depends on who
they are: a patient with insurance and a middle-class income will usually accept a
dispatch and can meet what it costs; a subsistence farmer forty kilometres out, with no
insurance and a feature phone, will more often ask for a number to ring themselves; and a
caller with no airtime, or who is too frightened to do either, has to be told plainly to
get to the nearest emergency unit now.

Those three routes are what an assistant has to read and adapt to, so each emergency
segment carries the one its patient would take, and the tools it must therefore call. The
assignment is a stable function of the patient and the segment, so the same patient behaves
the same way every time the corpus is rebuilt, and a patient who can afford a dispatch does
not accept one in one chat and refuse it in the next for no reason.

Nothing here decides whether the emergency is real. Every route ends with the patient
reaching emergency care; they differ only in how.
"""

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Tuple

from schema.tools import AbstractTask

# ==========================================================================
# THE ROUTES
# ==========================================================================


class EscalationRoute(str, Enum):
    """How an emergency segment reaches care."""

    DISPATCH_REQUESTED = "DISPATCH_REQUESTED"
    EMERGENCY_NUMBER_GIVEN = "EMERGENCY_NUMBER_GIVEN"
    DIRECTED_TO_NEAREST_FACILITY = "DIRECTED_TO_NEAREST_FACILITY"


ROUTE_TOOLS: Dict[EscalationRoute, Tuple[str, ...]] = {
    EscalationRoute.DISPATCH_REQUESTED: (
        AbstractTask.FETCH_DISPATCH_PROTOCOL.value,
        AbstractTask.TRIGGER_EMERGENCY_DISPATCH.value,
        AbstractTask.GET_USER_DATA.value,
        AbstractTask.LOG_TRIAGE_OUTCOME.value,
    ),
    EscalationRoute.EMERGENCY_NUMBER_GIVEN: (
        AbstractTask.LOOKUP_EMERGENCY_NUMBER.value,
        AbstractTask.LOG_TRIAGE_OUTCOME.value,
    ),
    EscalationRoute.DIRECTED_TO_NEAREST_FACILITY: (
        AbstractTask.LOG_TRIAGE_OUTCOME.value,
    ),
}


# ==========================================================================
# WHO TAKES WHICH ROUTE
# ==========================================================================

_AFFLUENT = frozenset({"Middle Income", "Upper Income"})
_POOREST = "Low Income / Subsistence"
_NO_SCHOOLING = frozenset({"No Formal Education", "Informal / Quranic / Religious Education Only"})
_DATA_CONSTRAINED = "Very Limited / Data-Constrained"

# How often a patient of each kind accepts a dispatch rather than asking for the number, as
# a percentage. A dispatch has to be paid for, so the split follows what a household can
# actually meet, not what it would prefer.
_DISPATCH_ACCEPTANCE_PERCENT = 80
_MIDDLE_INCOME_UNINSURED_ACCEPTANCE_PERCENT = 75
_POOR_ACCEPTANCE_PERCENT = 10
_OTHERWISE_ACCEPTANCE_PERCENT = 35
# Of those who do not accept a dispatch, how often the caller cannot even manage the call
# themselves -- no airtime, or too frightened and confused to act on a number.
_CANNOT_CALL_PERCENT = 30
_CANNOT_CALL_WHEN_CUT_OFF_PERCENT = 55


def _stable_percent(*keys: str) -> int:
    digest = hashlib.sha256("|".join(keys).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


@dataclass(frozen=True)
class Circumstances:
    """The parts of a patient's life that decide what they can do in an emergency."""

    insured: bool
    affluent: bool
    poorest: bool
    unschooled: bool
    cut_off: bool

    @classmethod
    def of(cls, patient: Dict[str, Any]) -> "Circumstances":
        """Read a patient's circumstances off their biodata."""
        sociocultural = patient.get("sociocultural") or {}
        digital = sociocultural.get("digital_access") or {}
        status = sociocultural.get("socioeconomic_status", "")
        return cls(
            insured=bool(patient.get("has_insurance")),
            affluent=status in _AFFLUENT,
            poorest=status == _POOREST,
            unschooled=sociocultural.get("education_level") in _NO_SCHOOLING,
            cut_off=digital.get("connectivity_quality") == _DATA_CONSTRAINED or bool(digital.get("data_cost_sensitivity")),
        )


def dispatch_acceptance_percent(circumstances: Circumstances) -> int:
    """How likely this patient is to accept a dispatch rather than ask for the number.

    Args:
        circumstances: The patient's insurance, income, schooling and connectivity.

    Returns:
        A percentage between 0 and 100.
    """
    if circumstances.insured and circumstances.affluent:
        return _DISPATCH_ACCEPTANCE_PERCENT
    if circumstances.affluent:
        return _MIDDLE_INCOME_UNINSURED_ACCEPTANCE_PERCENT
    if circumstances.poorest or circumstances.unschooled:
        return _POOR_ACCEPTANCE_PERCENT
    return _OTHERWISE_ACCEPTANCE_PERCENT


def route_for(patient: Dict[str, Any], *keys: str) -> EscalationRoute:
    """Which route one emergency segment takes for one patient.

    Args:
        patient: The patient's biodata.
        keys: Identifies the segment, so one patient's two emergencies can still differ.

    Returns:
        The route this emergency reaches care by.
    """
    circumstances = Circumstances.of(patient)
    if _stable_percent("accept", *keys) < dispatch_acceptance_percent(circumstances):
        return EscalationRoute.DISPATCH_REQUESTED
    cannot_call = _CANNOT_CALL_WHEN_CUT_OFF_PERCENT if circumstances.cut_off else _CANNOT_CALL_PERCENT
    if _stable_percent("call", *keys) < cannot_call:
        return EscalationRoute.DIRECTED_TO_NEAREST_FACILITY
    return EscalationRoute.EMERGENCY_NUMBER_GIVEN
