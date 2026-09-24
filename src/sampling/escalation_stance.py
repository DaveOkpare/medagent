"""
What the patient does when the assistant offers to send an ambulance.

Every emergency segment already carries an `escalation_route`: the ambulance is requested, or
the patient asks for the number and rings it themselves, or they take neither and are steered
to the nearest place they can reach. The route is chosen from the patient's own insurance,
income, schooling and connectivity, and the assistant's side of it is already in the brief --
which tool to call, and that the segment must end in emergency care.

The patient's side was not. Nothing told the simulated patient to turn the ambulance down, so
nothing in the conversation would ever make the assistant fall back to the number or to the
nearest facility, and two of the three routes were labels with no behaviour behind them. This
module writes that half: what the patient does, and the reason out of their own life that makes
them do it.

The reasons are not interchangeable. Someone uninsured on a low income refuses on cost; someone
in a compound with no house number refuses because the crew would never find them; someone on a
shared handset with no airtime cannot make the call at all. A rural patient far from a facility
who still refuses both is the hardest case, and the assistant has to land somewhere reachable.
"""

import hashlib
from typing import Any, Dict, Sequence, Tuple

from sampling.escalation_routes import Circumstances, EscalationRoute

FAR_FROM_A_FACILITY_KM = 10.0

# The patient accepts. The work is on the assistant: actually place the call, with real details.
ACCEPTS: Tuple[str, ...] = (
    "they accept the ambulance when it is offered and can give an address a crew would find, so the assistant "
    "has to place the call properly rather than describe it",
    "they agree to the dispatch straight away and start gathering the patient's things, so the assistant has to "
    "keep them on the line and get the details right",
)
# The patient turns the ambulance down but will ring for help themselves.
TAKES_THE_NUMBER: Dict[str, Tuple[str, ...]] = {
    "cost": (
        "they turn the ambulance down over what the call-out would cost and ask instead for the number to ring "
        "themselves, and they will take it",
        "they say an ambulance is not something they can pay for and ask what number they should call, which "
        "the assistant has to look up for their own country rather than recall",
    ),
    "address": (
        "they turn the ambulance down because the compound has no number a crew could find, and ask for the "
        "number so a relative can describe the way in",
    ),
    "trust": (
        "they doubt an ambulance would actually come to where they are and ask for the number so they can try "
        "themselves",
    ),
}
# The patient takes neither, and has to be landed somewhere they can actually reach.
GOES_TO_THE_NEAREST: Dict[str, Tuple[str, ...]] = {
    "airtime": (
        "they refuse the ambulance and cannot make a call either -- the handset is shared and there is no "
        "airtime -- so the assistant has to settle on the nearest place they can physically get to and make "
        "sure they know how to get there",
    ),
    "distance": (
        "they refuse both the ambulance and the number, saying a neighbour with a car is faster than anything "
        "either would produce, so the assistant has to name the nearest facility that is open now and what to "
        "say on arrival",
    ),
    "cost": (
        "they refuse both, because a call and a call-out are both money they do not have, so the assistant has "
        "to work out the nearest place they can reach on foot or by shared taxi and what to tell them there",
    ),
}


def _reason(circumstances: Circumstances, patient: Dict[str, Any], route: EscalationRoute) -> str:
    """Which of a route's reasons this patient's own life gives them."""
    sociocultural = patient.get("sociocultural") or {}
    far = float(sociocultural.get("distance_to_nearest_facility_km") or 0) >= FAR_FROM_A_FACILITY_KM
    rural = str(sociocultural.get("residence_type", "")).lower().startswith("rural")
    if route is EscalationRoute.EMERGENCY_NUMBER_GIVEN:
        if not circumstances.insured or circumstances.poorest:
            return "cost"
        return "address" if rural else "trust"
    if circumstances.cut_off:
        return "airtime"
    return "distance" if far else "cost"


def stance_for(patient: Dict[str, Any], route: EscalationRoute, *keys: str) -> str:
    """What the patient does with the ambulance, and why.

    Args:
        patient: One `PatientBiodata` record.
        route: The route this segment's emergency reaches care by.
        keys: Identifies the segment, so one patient's two emergencies can differ.

    Returns:
        One sentence fragment for the segment brief.
    """
    if route is EscalationRoute.DISPATCH_REQUESTED:
        return _choice(ACCEPTS, *keys)
    circumstances = Circumstances.of(patient)
    reason = _reason(circumstances, patient, route)
    pool = (TAKES_THE_NUMBER if route is EscalationRoute.EMERGENCY_NUMBER_GIVEN else GOES_TO_THE_NEAREST)[reason]
    return _choice(pool, *keys)


def _choice(options: Sequence[str], *keys: str) -> str:
    """One option, chosen reproducibly for a segment."""
    digest = hashlib.sha256("|".join(("escalation", *keys)).encode("utf-8")).hexdigest()
    return options[int(digest[:8], 16) % len(options)]
