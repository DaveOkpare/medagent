"""Every action the assistant can take: the schema a tool advertises to the
model, and the implementation behind it, side by side.

Only tools the sandbox actually answers live here. An advertised tool that
returns null sends the assistant somewhere it cannot be helped, and one
confusing tool error is enough to derail a turn -- so a tool earns its entry by
being backed, not by being imaginable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import requests

BASE_URL = "http://localhost:8080"

CENTIMETERS_PER_METER = 100
UNDERWEIGHT_BELOW = 18.5
NORMAL_BELOW = 25
OVERWEIGHT_BELOW = 30


def think(scenario: str) -> str:
    """Analyze and reason through a complex medical scenario step by step.

    Args:
        scenario: The clinical context to reason about.
    """
    return "Thoughts recorded."


def fetch_patient_emr(patient_id: str) -> dict:
    """Retrieve a patient's longitudinal record.

    Args:
        patient_id: Unique patient/medical record identifier.
    """
    response = requests.get(f"{BASE_URL}/patients/{patient_id}/emr")
    response.raise_for_status()
    return response.json()


def verify_patient_identity(patient_id: str, verification_detail: str) -> dict:
    """Confirm a claimed identity before releasing sensitive data.

    Args:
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


def get_lab_result(order_id: str) -> dict:
    """Retrieve a previously ordered lab result.

    Args:
        order_id: The lab order reference id.
    """
    response = requests.get(f"{BASE_URL}/lab-orders/{order_id}")
    response.raise_for_status()
    return response.json()


def lookup_medication_formulary(drug_name: str, patient_weight_kg: float | None = None) -> dict:
    """Look up standard dosing, route, and availability for a medication.

    Args:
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


def calculate_bmi(weight_kg: float, height_cm: float) -> dict:
    """Calculate Body Mass Index and its category.

    Args:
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

    def __call__(self, **kwargs: Any) -> Any:
        """Run the handler, returning any failure as text for the model to read.

        A model that called a tool wrongly should get the chance to correct
        itself, not kill the session.
        """
        try:
            return self.handler(**kwargs)
        except Exception as exc:
            return f"Error executing tool '{self.name}': {type(exc).__name__}: {exc}"


toolset = [
    Tool(
        name="think",
        description=(
            "Reason step-by-step through a complex medical scenario, clinical "
            "presentation, or differential diagnosis."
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
            "Retrieve a patient's longitudinal electronic medical record, including past "
            "encounters, diagnoses, labs, imaging, and medications."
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
]
