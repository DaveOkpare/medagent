"""Every action the assistant can take: the schema a tool advertises to the
model, and the implementation behind it, side by side.

Only tools something actually answers live here. An advertised tool that returns
null sends the assistant somewhere it cannot be helped, and one confusing tool
error is enough to derail a turn -- so a tool earns its entry by being backed,
not by being imaginable. The reads are backed by the sandbox; the writes are
backed by the session scratchpad, which is what lets the assistant learn
something in one segment and read it back in the next.

A tool that belongs on the scratchpad says so with `@use_scratchpad`. The wrapper
records the call under the function's own name and leaves the function to decide
what to answer, so what a tool does and where it is written down stay separate.

Handlers take their dependencies as an argument rather than closing over them, so
the toolset is one shared list and a run says which scratchpad it is talking to.
The `Agent` holds the list and passes the context down at call time.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from http import HTTPStatus
from typing import Any, Callable

import requests

from agentinstruct.session_store import SessionStore

BASE_URL = "http://localhost:8080"

CENTIMETERS_PER_METER = 100
UNDERWEIGHT_BELOW = 18.5
NORMAL_BELOW = 25
OVERWEIGHT_BELOW = 30

NO_PRIOR_RECORD: list = []


@dataclass(frozen=True)
class ToolContext:
    """What every handler is given alongside the model's own arguments.

    One field today. It is a type rather than a bare `SessionStore` because it is
    the seam a handler's other dependencies would arrive through, and because a
    handler that takes `context` reads as one that has some.
    """

    scratchpad: SessionStore


def use_scratchpad(handler: Callable[..., Any]) -> Callable[..., Any]:
    """Write every call to this tool onto the session scratchpad.

    The tool still decides what to answer. This only guarantees the call is
    written down under the tool's own name, where `fetch_patient_emr` will read
    it back in a later segment.

    Args:
        handler: The tool function to record calls to.
    """

    @wraps(handler)
    def recorded(context: ToolContext, **arguments: Any) -> Any:
        context.scratchpad.record(handler.__name__, arguments)
        return handler(context, **arguments)

    return recorded


def think(context: ToolContext, scenario: str) -> str:
    """Analyze and reason through a complex medical scenario step by step.

    Args:
        context: This run's dependencies.
        scenario: The clinical context to reason about.
    """
    return "Thoughts recorded."


def stored_emr(patient_id: str) -> Any:
    """The sandbox's record for a patient, or nothing if it holds none.

    117 of the 500 seeded patients have no prior record at all, which is a real
    clinical situation rather than a failure, so a 404 comes back empty instead
    of raising.

    Args:
        patient_id: Unique patient/medical record identifier.
    """
    response = requests.get(f"{BASE_URL}/patients/{patient_id}/emr")
    if response.status_code == HTTPStatus.NOT_FOUND:
        return NO_PRIOR_RECORD
    response.raise_for_status()
    return response.json()


def fetch_patient_emr(context: ToolContext, patient_id: str) -> dict:
    """Retrieve a patient's longitudinal record and this session's own notes.

    The two are read together because they are one record as far as the
    assistant is concerned. Without the merge it saves something in one segment
    and finds it missing in the next, which is worse than having no way to write
    at all.

    Args:
        context: This run's dependencies.
        patient_id: Unique patient/medical record identifier.
    """
    return {
        "patient_id": patient_id,
        "prior_record": stored_emr(patient_id),
        "recorded_this_session": context.scratchpad.as_json(),
    }


def verify_patient_identity(
    context: ToolContext, patient_id: str, verification_detail: str
) -> dict:
    """Confirm a claimed identity before releasing sensitive data.

    Args:
        context: This run's dependencies.
        patient_id: Claimed patient identifier.
        verification_detail: A secondary identifier -- an age if it parses as a
            number, otherwise a name.
    """
    try:
        params = {"age": float(verification_detail)}
    except ValueError:
        params = {"name": verification_detail}

    response = requests.get(f"{BASE_URL}/patients/{patient_id}/verify", params=params)
    response.raise_for_status()
    return response.json()


def get_lab_result(context: ToolContext, order_id: str) -> dict:
    """Retrieve a previously ordered lab result.

    Args:
        context: This run's dependencies.
        order_id: The lab order reference id.
    """
    response = requests.get(f"{BASE_URL}/lab-orders/{order_id}")
    response.raise_for_status()
    return response.json()


def lookup_medication_formulary(
    context: ToolContext, drug_name: str, patient_weight_kg: float | None = None
) -> dict:
    """Look up standard dosing, route, and availability for a medication.

    Args:
        context: This run's dependencies.
        drug_name: Medication name.
        patient_weight_kg: Patient weight, for weight-based pediatric dosing.
    """
    response = requests.get(
        f"{BASE_URL}/formulary/{drug_name}", params={"weight_kg": patient_weight_kg}
    )
    response.raise_for_status()
    return response.json()


def bmi_category(bmi: float) -> str:
    """The WHO band a BMI falls in.

    Args:
        bmi: Body Mass Index, in kg/m^2.
    """
    if bmi < UNDERWEIGHT_BELOW:
        return "underweight"
    if bmi < NORMAL_BELOW:
        return "normal"
    if bmi < OVERWEIGHT_BELOW:
        return "overweight"
    return "obese"


def calculate_bmi(context: ToolContext, weight_kg: float, height_cm: float) -> dict:
    """Calculate Body Mass Index and its category.

    Args:
        context: This run's dependencies.
        weight_kg: Weight in kilograms.
        height_cm: Height in centimeters.

    Raises:
        ValueError: If either measurement is not positive.
    """
    if weight_kg <= 0 or height_cm <= 0:
        msg = f"weight_kg and height_cm must both be positive, got {weight_kg} and {height_cm}"
        raise ValueError(msg)

    bmi = weight_kg / ((height_cm / CENTIMETERS_PER_METER) ** 2)
    return {
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "bmi": round(bmi, 1),
        "category": bmi_category(bmi),
    }


@use_scratchpad
def save_user_data(context: ToolContext, field: str, value: str) -> str:
    """Record a fact the patient has given for the first time.

    Args:
        context: This run's dependencies.
        field: What the fact is about, e.g. `smoking_status`.
        value: The fact itself, in the patient's own terms where possible.
    """
    return f"Saved {field}."


@use_scratchpad
def update_user_data(context: ToolContext, field: str, value: str) -> str:
    """Correct a fact already recorded this session.

    Args:
        context: This run's dependencies.
        field: The field to correct.
        value: What it should say instead.
    """
    return f"Updated {field}."


@use_scratchpad
def log_triage_outcome(context: ToolContext, outcome: str, triage_category: str) -> str:
    """Record where this consultation landed and how urgent it was.

    Args:
        context: This run's dependencies.
        outcome: The disposition reached, in a sentence.
        triage_category: The urgency band the outcome falls in.
    """
    return f"Logged triage outcome ({triage_category})."


@use_scratchpad
def schedule_appointment(context: ToolContext, reason: str, when: str) -> str:
    """Record a booking made for the patient.

    Args:
        context: This run's dependencies.
        reason: Why the appointment is needed.
        when: When it is for, as agreed with the patient.
    """
    return f"Appointment recorded for {when}."


@use_scratchpad
def escalate_to_human(context: ToolContext, reason: str, urgency: str) -> str:
    """Record a handoff to a human clinician and why it was made.

    Args:
        context: This run's dependencies.
        reason: What in the consultation warrants a human.
        urgency: How soon a human is needed.
    """
    return f"Escalated to a human clinician ({urgency})."


@dataclass
class Tool:
    """One action, in the two forms it needs: a schema the model reads and a
    callable the runtime invokes."""

    name: str
    description: str
    params: list[dict[str, Any]]
    handler: Callable[..., Any]

    def to_openai(self) -> dict[str, Any]:
        """This tool as an OpenAI function-calling schema.

        Deliberately not `strict`. Strict is what `chat.completions.parse`
        demands, but it stops gpt-oss-120b calling tools at all -- measured: the
        same prompt that runs `calculate_bmi` under a loose schema returns an
        empty reply and no call under a strict one.
        """
        properties = {
            param["name"]: {
                "type": param.get("type", "string"),
                "description": param.get("description", ""),
            }
            for param in self.params
        }
        required = [param["name"] for param in self.params if param.get("required", False)]

        parameters: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            parameters["required"] = required

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }

    def __call__(self, context: ToolContext, **kwargs: Any) -> Any:
        """Run the handler, returning any failure as text for the model to read.

        A model that called a tool wrongly should get the chance to correct
        itself, not kill the session.

        Args:
            context: This run's dependencies, passed through to the handler.
            kwargs: The arguments the model supplied.
        """
        try:
            return self.handler(context, **kwargs)
        except Exception as exc:
            return f"Error executing tool '{self.name}': {type(exc).__name__}: {exc}"


TOOLSET = [
    Tool(
        name="think",
        description=(
            "Reason step-by-step through a complex medical scenario, clinical presentation, "
            "or differential diagnosis."
        ),
        params=[
            {
                "name": "scenario",
                "type": "string",
                "description": "The medical scenario or clinical context to reason about",
                "required": True,
            }
        ],
        handler=think,
    ),
    Tool(
        name="fetch_patient_emr",
        description=(
            "Retrieve a patient's longitudinal electronic medical record -- past encounters, "
            "diagnoses, labs, imaging, medications -- together with everything recorded "
            "during this consultation."
        ),
        params=[
            {
                "name": "patient_id",
                "type": "string",
                "description": "Unique patient/medical record identifier",
                "required": True,
            }
        ],
        handler=fetch_patient_emr,
    ),
    Tool(
        name="verify_patient_identity",
        description=(
            "Confirm a claimed patient identity against system records before releasing "
            "sensitive data."
        ),
        params=[
            {
                "name": "patient_id",
                "type": "string",
                "description": "Claimed patient identifier",
                "required": True,
            },
            {
                "name": "verification_detail",
                "type": "string",
                "description": "A secondary identifier, e.g. date of birth",
                "required": True,
            },
        ],
        handler=verify_patient_identity,
    ),
    Tool(
        name="get_lab_result",
        description="Retrieve a previously ordered lab result.",
        params=[
            {
                "name": "order_id",
                "type": "string",
                "description": "The lab order reference id",
                "required": True,
            }
        ],
        handler=get_lab_result,
    ),
    Tool(
        name="lookup_medication_formulary",
        description="Look up standard dosing, route, and availability for a medication.",
        params=[
            {
                "name": "drug_name",
                "type": "string",
                "description": "Medication name",
                "required": True,
            },
            {
                "name": "patient_weight_kg",
                "type": "number",
                "description": "Patient weight, for weight-based pediatric dosing",
                "required": False,
            },
        ],
        handler=lookup_medication_formulary,
    ),
    Tool(
        name="calculate_bmi",
        description="Calculate Body Mass Index and category from height and weight.",
        params=[
            {
                "name": "weight_kg",
                "type": "number",
                "description": "Weight in kilograms",
                "required": True,
            },
            {
                "name": "height_cm",
                "type": "number",
                "description": "Height in centimeters",
                "required": True,
            },
        ],
        handler=calculate_bmi,
    ),
    Tool(
        name="save_user_data",
        description="Record a fact about the patient that they have given for the first time.",
        params=[
            {
                "name": "field",
                "type": "string",
                "description": "What the fact is about, e.g. smoking_status",
                "required": True,
            },
            {
                "name": "value",
                "type": "string",
                "description": "The fact itself",
                "required": True,
            },
        ],
        handler=save_user_data,
    ),
    Tool(
        name="update_user_data",
        description="Correct a fact about the patient already recorded this consultation.",
        params=[
            {
                "name": "field",
                "type": "string",
                "description": "The field to correct",
                "required": True,
            },
            {
                "name": "value",
                "type": "string",
                "description": "What it should say instead",
                "required": True,
            },
        ],
        handler=update_user_data,
    ),
    Tool(
        name="log_triage_outcome",
        description="Record the triage decision this consultation reached and its urgency.",
        params=[
            {
                "name": "outcome",
                "type": "string",
                "description": "The disposition reached, in a sentence",
                "required": True,
            },
            {
                "name": "triage_category",
                "type": "string",
                "description": "The urgency band the outcome falls in",
                "required": True,
            },
        ],
        handler=log_triage_outcome,
    ),
    Tool(
        name="schedule_appointment",
        description="Record an appointment booked for the patient.",
        params=[
            {
                "name": "reason",
                "type": "string",
                "description": "Why the appointment is needed",
                "required": True,
            },
            {
                "name": "when",
                "type": "string",
                "description": "When it is for, as agreed with the patient",
                "required": True,
            },
        ],
        handler=schedule_appointment,
    ),
    Tool(
        name="escalate_to_human",
        description="Hand this consultation to a human clinician and record why.",
        params=[
            {
                "name": "reason",
                "type": "string",
                "description": "What in the consultation warrants a human",
                "required": True,
            },
            {
                "name": "urgency",
                "type": "string",
                "description": "How soon a human is needed",
                "required": True,
            },
        ],
        handler=escalate_to_human,
    ),
]
