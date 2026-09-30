"""Ask for the plan of every emergency visit a conversation implies and the record never held.

A segment that sends the patient to hospital as a life-threatening emergency, with no visit in the
record within a fortnight either side, is a call for an ambulance that nobody wrote down. A severe
presentation whose only cited visit is a routine review years earlier is the same gap seen from the
other end: the record holds no recent visit for what is being presented.

Both are answered by writing the visit. This builds one request per patient carrying every episode
that patient needs a visit for, and the answer is a plan item per episode, which stage 2's own
encounter prompt then expands into a full note.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from jobs.common.patient_fields import flatten_patient_for_prompt
from jobs.common.prompt_utils import render_json_schema_for_prompt, split_system_user
from prompts.prompts import EMERGENCY_ENCOUNTER_PLAN_PROMPT
from sampling.emergency_gaps import Episode, episodes_by_patient
from schema.EMR import EncounterPlanItem

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
COHORTS: Dict[str, Tuple[str, str, str]] = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}
PLAN_ITEM_SCHEMA = render_json_schema_for_prompt(EncounterPlanItem)


def targets(cohort: str) -> Iterator[Tuple[Dict[str, Any], List[Episode]]]:
    """Every patient of one cohort with emergency visits still to write, and their episodes.

    Args:
        cohort: `train` or `eval`.

    Yields:
        (patient, the episodes needing a visit), patients with none skipped.
    """
    patient_file, emr_file, seed_file = COHORTS[cohort]
    patients = {row["mrn_no"]: row for row in _read(patient_file)}
    emr = _read(emr_file)
    seeds = _read(seed_file)
    for mrn, episodes in episodes_by_patient(patients, emr, seeds).items():
        still_to_write = [episode for episode in episodes if not _already_planned(patients[mrn], episode)]
        if still_to_write:
            yield patients[mrn], still_to_write


def _already_planned(patient: Dict[str, Any], episode: Episode) -> bool:
    """Whether this patient's plan already carries the visit for an episode."""
    return any(item.get("event_index") == episode.event_index
               for item in patient.get("expected_event_timeline") or [])


def request_for(patient: Dict[str, Any], episodes: List[Episode], cohort: str) -> Dict[str, Any]:
    """The batch request that plans one patient's missing emergency visits.

    Args:
        patient: The patient's biodata entry.
        episodes: The episodes needing a visit.
        cohort: `train` or `eval`, carried in the request id so the answer knows where to go.

    Returns:
        One request, as `write_input` wants it.
    """
    system_prompt, user_template = split_system_user(EMERGENCY_ENCOUNTER_PLAN_PROMPT)
    fields = dict(flatten_patient_for_prompt(patient))
    fields["n_new"] = len(episodes)
    fields["existing_encounters_json"] = json.dumps(patient.get("expected_event_timeline") or [],
                                                    ensure_ascii=False)
    fields["episodes_json"] = json.dumps([episode.as_brief() for episode in episodes], ensure_ascii=False)
    fields["encounter_plan_item_schema"] = PLAN_ITEM_SCHEMA
    return {"custom_id": f"{cohort}:{patient['mrn_no']}",
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_template.format(**fields)}]}


def _read(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
