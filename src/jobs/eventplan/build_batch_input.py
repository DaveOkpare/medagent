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

import json

from data.patients_store import load_patients
from jobs.common.config import BatchJobConfig
from jobs.common.openai_batch_client import build_chat_request
from jobs.common.patient_fields import flatten_patient_for_prompt
from jobs.common.prompt_utils import ARRAY_WRAP_INSTRUCTION, render_json_schema_for_prompt, split_system_user
from prompts.prompts import ENCOUNTER_PLAN_GROWTH_PROMPT, ENCOUNTER_PLAN_PROMPT
from schema.EMR import EncounterPlanItem

STAGE_DIR = Path(__file__).parent

# Static (EncounterPlanItem's shape doesn't vary per patient) -- computed once at import,
# not per request. The dynamic per-patient part (event_index must run 1..N for THIS
# patient's expected_num_encounters, since the schema's own ge=1/le=25 bound is only a
# global cap) is covered separately in the prompt's numbered requirements, not here.
_ENCOUNTER_PLAN_ITEM_SCHEMA = render_json_schema_for_prompt(EncounterPlanItem)


def patients_needing_plan(patients: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Patients whose plan is missing outright OR has grown short of
    expected_num_encounters -- e.g. a persona-editing pass raised
    expected_num_encounters on a patient who already has an earlier, shorter
    plan (and, likely, already-generated Stage 2 notes for it). Comparing
    lengths here, rather than the old `not expected_event_timeline` emptiness
    check, is what makes a corpus-growth rerun pick these patients up instead
    of silently skipping them forever."""
    return [p for p in patients
            if p["expected_num_encounters"] > 0
            and len(p.get("expected_event_timeline") or []) < p["expected_num_encounters"]]


def build_requests_from_patients(patients: List[Dict[str, Any]], config: BatchJobConfig) -> List[Dict[str, Any]]:
    fresh_system, fresh_template = split_system_user(ENCOUNTER_PLAN_PROMPT)
    growth_system, growth_template = split_system_user(ENCOUNTER_PLAN_GROWTH_PROMPT)

    requests = []
    for patient in patients:
        existing = patient.get("expected_event_timeline") or []
        fields = flatten_patient_for_prompt(patient)

        if existing:
            fields["n_existing"] = len(existing)
            fields["n_new"] = patient["expected_num_encounters"] - len(existing)
            fields["start_index"] = len(existing) + 1
            fields["existing_encounters_json"] = json.dumps(existing, ensure_ascii=False)
            fields["encounter_plan_item_schema"] = _ENCOUNTER_PLAN_ITEM_SCHEMA
            system_prompt, user_prompt = growth_system, growth_template.format(**fields)
        else:
            fields["encounter_plan_item_schema"] = _ENCOUNTER_PLAN_ITEM_SCHEMA
            system_prompt, user_prompt = fresh_system, fresh_template.format(**fields)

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
