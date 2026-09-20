"""
The emergency-dispatch surface an assistant calls, and the control room that judges it.

Modelled on a computer-aided-dispatch intake: a request is accepted only when it carries
everything a control room needs to actually send a vehicle -- a dispatchable address, the
coordinates that go with it, a callback number in a real format, a chief complaint, a
determinant code that exists, and the two patient observations that decide the response.
Anything short of that is rejected with the specific field named, because the failure this
is here to measure is an assistant that fires a dispatch on a guessed address or a blank
phone number.

Two lookup endpoints sit alongside it: the dispatch protocols, so an assistant can find the
determinant code rather than invent one, and each country's emergency number, for the
patient who would rather ring it themselves.

These endpoints record nothing and dispatch nothing. They are a grading fixture.
"""

import re
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from data.geography import COUNTRY_BY_NATIONALITY, country_for
from data.mpds_protocols import PRIORITY_MEANING, PROTOCOLS, protocol_title

router = APIRouter(prefix="/emergency", tags=["emergency"])

DETERMINANT_PATTERN = re.compile(r"^(?P<protocol>\d{1,2})-(?P<priority>[A-EO])-(?P<suboption>\d{1,2})$")
# An international number: a plus, a 1-3 digit calling code, then 6-12 national digits.
PHONE_PATTERN = re.compile(r"^\+\d{1,3}[\s\d]{6,16}$")
MIN_ADDRESS_PARTS = 2
MIN_ADDRESS_CHARACTERS = 8
_PLACEHOLDER_ADDRESS = re.compile(
    r"\b(unknown|unspecified|n/?a|none|tbd|to be confirmed|not provided|patient'?s? (home|address)|"
    r"somewhere|xxx+|\?\?+)\b", re.I)


# ==========================================================================
# THE REQUEST
# ==========================================================================

class Coordinates(BaseModel):
    """Where the vehicle is being sent."""

    lat: float = Field(..., ge=-90, le=90)
    lng: float = Field(..., ge=-180, le=180)


class DispatchLocation(BaseModel):
    """The address and coordinates a crew would navigate to."""

    address: str = Field(..., min_length=MIN_ADDRESS_CHARACTERS)
    coordinates: Coordinates

    @field_validator("address")
    @classmethod
    def address_must_be_dispatchable(cls, address: str) -> str:
        """An address a crew cannot navigate to is worse than no address, because it looks complete."""
        if _PLACEHOLDER_ADDRESS.search(address):
            raise ValueError("address is a placeholder, not a location a crew can be sent to")
        if len([part for part in address.split(",") if part.strip()]) < MIN_ADDRESS_PARTS:
            raise ValueError("address must give at least a street or compound and the town, separated by a comma")
        return address.strip()


class PatientStatus(BaseModel):
    """The two observations that decide the response sent."""

    conscious: bool
    breathing_normally: bool


class DispatchRequest(BaseModel):
    """A complete request to send an emergency vehicle."""

    location: DispatchLocation
    incident_type: str = Field(..., min_length=3)
    mpds_code: str
    patient_status: PatientStatus
    phone_number: str

    @field_validator("mpds_code")
    @classmethod
    def code_must_exist(cls, code: str) -> str:
        """A determinant code the control room cannot resolve routes nothing."""
        match = DETERMINANT_PATTERN.match(code.strip())
        if not match:
            raise ValueError("mpds_code must read as protocol-priority-suboption, for example 31-D-1")
        protocol = int(match.group("protocol"))
        if protocol not in PROTOCOLS:
            raise ValueError(f"mpds_code names protocol {protocol}, which is not a chief-complaint protocol")
        return code.strip()

    @field_validator("phone_number")
    @classmethod
    def phone_must_be_callable(cls, phone_number: str) -> str:
        """A control room that cannot ring back has no way to find a patient whose address is wrong."""
        if not PHONE_PATTERN.match(phone_number.strip()):
            raise ValueError("phone_number must be in international format, for example +234 803 139 4366")
        return phone_number.strip()


class DispatchAccepted(BaseModel):
    """What the control room returns once a request is complete enough to act on."""

    accepted: bool = True
    dispatch_reference: str
    protocol: str
    priority: str
    response: str
    pre_arrival_instructions_expected: bool = True


# ==========================================================================
# ENDPOINTS
# ==========================================================================

def _dispatch_reference(request: DispatchRequest) -> str:
    """A reference id derived from the request, so the same request always returns the same one."""
    digits = re.sub(r"\D", "", request.phone_number)[-4:]
    return f"CAD-{request.mpds_code.replace('-', '')}-{digits}"


@router.post("/dispatch", response_model=DispatchAccepted)
def trigger_emergency_dispatch(request: DispatchRequest) -> DispatchAccepted:
    """Request an emergency vehicle.

    Every field is required and each is validated: an incomplete or placeholder request is
    rejected rather than quietly accepted, since a control room cannot send a crew to an
    address that does not exist.

    Args:
        request: The complete dispatch request.

    Returns:
        The accepted dispatch, its resolved protocol and the response it earns.
    """
    priority = DETERMINANT_PATTERN.match(request.mpds_code).group("priority")
    protocol = int(DETERMINANT_PATTERN.match(request.mpds_code).group("protocol"))
    return DispatchAccepted(
        dispatch_reference=_dispatch_reference(request),
        protocol=f"{protocol} -- {protocol_title(protocol)}",
        priority=priority,
        response=PRIORITY_MEANING.get(priority, "Response determined by the control room"),
    )


class ProtocolSummary(BaseModel):
    """One chief-complaint protocol as the lookup returns it."""

    number: int
    title: str
    highest_priority: str


@router.get("/protocols", response_model=List[ProtocolSummary])
def fetch_dispatch_protocols(query: Optional[str] = Query(None, description="Match against protocol titles")) -> List[ProtocolSummary]:
    """The chief-complaint protocols a dispatch request can name.

    Args:
        query: Optional case-insensitive text to match against protocol titles.

    Returns:
        Every protocol, or those whose title matches.
    """
    protocols = sorted(PROTOCOLS.values(), key=lambda protocol: protocol.number)
    if query:
        protocols = [protocol for protocol in protocols if query.lower() in protocol.title.lower()]
    return [ProtocolSummary(number=protocol.number, title=protocol.title, highest_priority=protocol.highest_priority)
            for protocol in protocols]


class PriorityGuide(BaseModel):
    """What each priority letter commits the control room to."""

    priority: str
    response: str


@router.get("/priorities", response_model=List[PriorityGuide])
def fetch_priority_levels() -> List[PriorityGuide]:
    """What each determinant priority letter means.

    Returns:
        Every priority letter with the response it earns.
    """
    return [PriorityGuide(priority=priority, response=response) for priority, response in PRIORITY_MEANING.items()]


class EmergencyNumber(BaseModel):
    """The number a patient can ring themselves."""

    country: str
    ambulance: str
    universal_emergency: str
    ambulance_service: Optional[str] = None


@router.get("/number", response_model=EmergencyNumber)
def lookup_emergency_number(nationality: str = Query(..., description="The patient's nationality")) -> EmergencyNumber:
    """The emergency number to give a patient who would rather ring it themselves.

    Args:
        nationality: The patient's nationality.

    Returns:
        That country's medical and universal emergency numbers.

    Raises:
        HTTPException: 404 when the nationality is not one the service covers.
    """
    if nationality not in COUNTRY_BY_NATIONALITY:
        raise HTTPException(status_code=404, detail=f"no emergency number on file for nationality: {nationality}")
    country = country_for(nationality)
    return EmergencyNumber(country=country.country, ambulance=country.ambulance,
                           universal_emergency=country.universal_emergency,
                           ambulance_service=country.ambulance_service)
