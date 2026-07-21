"""
Stage 1: EncounterPlanItem generation.

Input: data/patients.json records with expected_num_encounters > 0 and an
still-empty expected_event_timeline. Output (after collect): each such
patient's expected_event_timeline filled with exactly expected_num_encounters
EncounterPlanItem objects -- see schema/EMR.py and README.md
("Patient-first generation architecture").

One request per patient. The prompt (prompts.ENCOUNTER_PLAN_PROMPT) asks for
a JSON *array*; OpenAI's `response_format: json_object` mode requires a
top-level JSON *object* when enabled, so we append a wrap-instruction asking
for {"encounters": [...]} and unwrap it again in parse_batch_output.py. This
only fires when config.response_format is set (see jobs/common/config.py).
"""

from pathlib import Path
from typing import Any, Dict, List

from data.patients_store import load_patients
from jobs.common.config import BatchJobConfig
from jobs.common.openai_batch_client import build_chat_request
from jobs.common.patient_fields import flatten_patient_for_prompt
from jobs.common.prompt_utils import ARRAY_WRAP_INSTRUCTION, render_json_schema_for_prompt, split_system_user
from prompts.prompts import ENCOUNTER_PLAN_PROMPT
from schema.EMR import EncounterPlanItem

STAGE_DIR = Path(__file__).parent

# Static (EncounterPlanItem's shape doesn't vary per patient) -- computed once at import,
# not per request. The dynamic per-patient part (event_index must run 1..N for THIS
# patient's expected_num_encounters, since the schema's own ge=1/le=25 bound is only a
# global cap) is covered separately in the prompt's numbered requirements, not here.
_ENCOUNTER_PLAN_ITEM_SCHEMA = render_json_schema_for_prompt(EncounterPlanItem)


def patients_needing_plan(patients: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [p for p in patients if p["expected_num_encounters"] > 0 and not p["expected_event_timeline"]]


def build_requests_from_patients(patients: List[Dict[str, Any]], config: BatchJobConfig) -> List[Dict[str, Any]]:
    system_prompt, user_template = split_system_user(ENCOUNTER_PLAN_PROMPT)

    requests = []
    for patient in patients:
        fields = flatten_patient_for_prompt(patient)
        fields["encounter_plan_item_schema"] = _ENCOUNTER_PLAN_ITEM_SCHEMA
        user_prompt = user_template.format(**fields)
        # Appended AFTER .format(), not before: the wrap instruction's literal
        # {"encounters": [...]} braces would otherwise be parsed as format
        # placeholders and raise a KeyError.
        if config.response_format:
            user_prompt += ARRAY_WRAP_INSTRUCTION
        requests.append(build_chat_request(
            custom_id=f"eventplan::{patient['mrn_no']}",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            config=config,
        ))
    return requests


def build_requests(config: BatchJobConfig) -> List[Dict[str, Any]]:
    """Entry point submit_stage() calls: load current patients.json, filter, build."""
    targets = patients_needing_plan(load_patients())
    return build_requests_from_patients(targets, config)
