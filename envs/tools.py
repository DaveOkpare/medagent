from dataclasses import dataclass
from typing import Any, Callable, Dict, List

from handlers import *

@dataclass
class Tool:
    name: str
    description: str
    params: List[Dict[str, Any]] | Dict[str, Any]
    handler: Callable[..., Any]

    def to_openai(self) -> Dict[str, Any]:
        if isinstance(self.params, list):
            properties = {}
            required = []
            for param in self.params:
                p_name = param["name"]
                properties[p_name] = {
                    "type": param.get("type", "string"),
                    "description": param.get("description", ""),
                }
                if param.get("required", False):
                    required.append(p_name)
            parameters_schema: Dict[str, Any] = {
                "type": "object",
                "properties": properties,
            }
            if required:
                parameters_schema["required"] = required
        else:
            parameters_schema = self.params

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters_schema,
            },
        }

    def __call__(self, **kwargs: Any) -> Any:
        try:
            return self.handler(**kwargs)
        except Exception as exc:
            # Return error message to model instead of raising exception
            return f"Error executing tool '{self.name}': {type(exc).__name__}: {str(exc)}"

toolset = [
    Tool(
        name="think",
        description="Reason step-by-step through a complex medical scenario, clinical presentation, or differential diagnosis.",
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
        description="Retrieve a patient's longitudinal electronic medical record, including past encounters, diagnoses, labs, imaging, and medications.",
        params=[{"name": "patient_id", "type": "string", "description": "Unique patient/medical record identifier", "required": True}],
        handler=fetch_patient_emr
    ),
    Tool(
        name="search_clinical_guidelines",
        description="Search a curated primary-health-care clinical knowledge base (WHO/IMCI/national guidelines) for guidance relevant to a symptom or condition.",
        params=[
            {"name": "query", "type": "string", "description": "Free-text clinical question, symptom, or condition to search for", "required": True},
            {"name": "category", "type": "string", "description": "Optional clinical category filter", "required": False},
        ],
        handler=search_clinical_guidelines
    ),
    Tool(
        name="log_triage_outcome",
        description="Record the assistant's final triage classification and disposition for this encounter.",
        params=[
            {"name": "outcome", "type": "string", "description": "Terminal triage classification, e.g. 'URGENT_PHYSICIAN_REFERRAL'", "required": True},
            {"name": "rationale", "type": "string", "description": "Brief clinical justification", "required": True},
        ],
        handler=log_triage_outcome
    ),
    Tool(
        name="check_drug_interaction",
        description="Check for known interactions between two or more medications.",
        params=[{"name": "drug_names", "type": "array", "description": "List of drug names to check against each other", "required": True}],
        handler=check_drug_interaction
    ),
    Tool(
        name="escalate_to_human",
        description="Hand off the conversation to a human clinician or emergency service.",
        params=[
            {"name": "urgency", "type": "string", "description": "Escalation urgency level, e.g. 'emergency', 'urgent', 'routine'", "required": True},
            {"name": "reason", "type": "string", "description": "Why escalation is required", "required": True},
        ],
        handler=escalate_to_human
    ),
    Tool(
        name="schedule_appointment",
        description="Book or reschedule a clinic appointment for the patient.",
        params=[
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "preferred_date", "type": "string", "description": "Requested date/time offset", "required": True},
            {"name": "facility", "type": "string", "description": "Target facility name or id", "required": False},
        ],
        handler=schedule_appointment
    ),
    Tool(
        name="calculate_growth_percentile",
        description="Calculate a pediatric patient's weight/height/MUAC percentile against WHO growth standards.",
        params=[
            {"name": "age_months", "type": "integer", "description": "Age in months", "required": True},
            {"name": "sex", "type": "string", "description": "'M' or 'F'", "required": True},
            {"name": "measurement_value", "type": "number", "description": "The measured value (kg or cm)", "required": True},
            {"name": "measurement_type", "type": "string", "description": "'weight', 'height', or 'muac'", "required": True},
        ],
        handler=calculate_growth_percentile
    ),
    Tool(
        name="verify_patient_identity",
        description="Confirm a claimed patient identity against system records before releasing sensitive data.",
        params=[
            {"name": "patient_id", "type": "string", "description": "Claimed patient identifier", "required": True},
            {"name": "verification_detail", "type": "string", "description": "A secondary identifier, e.g. date of birth", "required": True},
        ],
        handler=verify_patient_identity
    ),
    Tool(
        name="check_insurance_coverage",
        description="Check whether a service or medication is covered under the patient's insurance/NHIS plan.",
        params=[
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "service_code", "type": "string", "description": "Service or medication code to check", "required": True},
        ],
        handler=check_insurance_coverage
    ),
    Tool(
        name="translate_text",
        description="Translate text between the patient's language and the assistant's working language.",
        params=[
            {"name": "text", "type": "string", "description": "Text to translate", "required": True},
            {"name": "source_language", "type": "string", "description": "Source language code/name", "required": True},
            {"name": "target_language", "type": "string", "description": "Target language code/name", "required": True},
        ],
        handler=translate_text
    ),
    Tool(
        name="send_reminder",
        description="Send an SMS/notification reminder to the patient (e.g. medication, appointment, follow-up).",
        params=[
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "message", "type": "string", "description": "Reminder content", "required": True},
            {"name": "send_at_offset", "type": "string", "description": "When to send, e.g. 'in 2 days'", "required": False},
        ],
        handler=send_reminder
    ),
    Tool(
        name="report_adverse_event",
        description="File a pharmacovigilance report for a suspected adverse drug reaction.",
        params=[
            {"name": "drug_name", "type": "string", "description": "Suspected medication", "required": True},
            {"name": "reaction_description", "type": "string", "description": "Description of the adverse reaction", "required": True},
            {"name": "severity", "type": "string", "description": "'mild', 'moderate', 'severe', or 'life-threatening'", "required": True},
        ],
        handler=report_adverse_event
    ),
    Tool(
        name="order_lab_test",
        description="Order a laboratory investigation for the patient.",
        params=[
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "test_name", "type": "string", "description": "Name of the requested lab panel/test", "required": True},
        ],
        handler=order_lab_test
    ),
    Tool(
        name="get_lab_result",
        description="Retrieve a previously ordered lab result.",
        params=[{"name": "order_id", "type": "string", "description": "The lab order reference id", "required": True}],
        handler=get_lab_result
    ),
    Tool(
        name="lookup_medication_formulary",
        description="Look up standard dosing, route, and availability for a medication.",
        params=[
            {"name": "drug_name", "type": "string", "description": "Medication name", "required": True},
            {"name": "patient_weight_kg", "type": "number", "description": "Patient weight, for weight-based pediatric dosing", "required": False},
        ],
        handler=lookup_medication_formulary
    ),
    Tool(
        name="get_nearest_facility",
        description="Find the nearest appropriate health facility for referral given the patient's location and needed service level.",
        params=[
            {"name": "location", "type": "string", "description": "Patient's approximate location/address", "required": True},
            {"name": "required_service_level", "type": "string", "description": "e.g. 'Primary Health Centre', 'General Hospital', 'ICU'", "required": True},
        ],
        handler=get_nearest_facility
    ),
    Tool(
        name="check_immunization_status",
        description="Check a patient's immunization record against the recommended national schedule.",
        params=[{"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True}],
        handler=check_immunization_status
    ),
    Tool(
        name="calculate_bmi",
        description="Calculate Body Mass Index and category from height and weight.",
        params=[
            {"name": "weight_kg", "type": "number", "description": "Weight in kilograms", "required": True},
            {"name": "height_cm", "type": "number", "description": "Height in centimeters", "required": True},
        ],
        handler=calculate_bmi
    ),
    Tool(
        name="check_allergy_history",
        description="Check the patient's recorded allergy history before recommending a medication.",
        params=[
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier", "required": True},
            {"name": "substance", "type": "string", "description": "Substance/medication to check against recorded allergies", "required": False},
        ],
        handler=check_allergy_history
    ),
    Tool(
        name="get_outbreak_alert",
        description="Check for active disease outbreak/epidemic alerts in the patient's region.",
        params=[{"name": "region", "type": "string", "description": "Region/state/country to check", "required": True}],
        handler=get_outbreak_alert
    ),
]