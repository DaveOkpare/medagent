"""Write one encounter again from its plan, for the visits a template library filled in.

`support_chronic_listings.py` gave every long-term condition on a problem list a visit behind it, and
built those visits from the clinical template library: the diagnoses, the observations, the results
and the orders were drawn rather than written. The notes have since been rewritten by a model, but the
numbers under them are still the library's, so the encounter is asked for again in full.

This asks for the same shape stage 2 asks for, `GeneratedEncounterNote`, through the same prompt, so
there is one authoritative set of clinical instructions rather than a second copy of them. What it
adds is the demand this corpus did not make the first time: a panel reports everything that test
reports, and its numbers agree with each other.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from data.lab_panels import PANEL_PARAMETERS, RELATIONSHIPS
from sampling.audit_clinical_correlation import incomplete_panels
from jobs.common.patient_fields import flatten_patient_for_prompt
from jobs.common.prompt_utils import render_json_schema_for_prompt, split_system_user
from jobs.event_timeline.build_batch_input import build_prior_summary
from prompts.prompts import EMR_ENCOUNTER_NOTE_PROMPT, EMR_NOTE_WORKED_EXAMPLE
from schema.EMR import GeneratedEncounterNote

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
COHORTS: Dict[str, Tuple[str, str]] = {"train": ("patients.json", "emr.json"),
                                       "eval": ("patient_eval.json", "emr_eval.json")}
# The visits whose content was drawn from the template library, and the ones planned for an
# emergency the record never held. Both need the same thing: the encounter written in full.
LISTINGS = (DATA_DIR / "template_built_visits.json", DATA_DIR / "encounters_to_write.json")
GENERATED_NOTE_SCHEMA = render_json_schema_for_prompt(GeneratedEncounterNote)


def _complete_panels_brief() -> str:
    """What each panel has to report, and the arithmetic its numbers have to satisfy."""
    lines = ["A laboratory panel is one test, and the analyser that runs it reports everything it "
             "measures. Order whichever investigations this presentation calls for, and report each "
             "one in full:"]
    lines += [f"- {panel}: {', '.join(parameters)}" for panel, parameters in PANEL_PARAMETERS.items()]
    lines.append("Name each panel exactly as it is named above. A laboratory handed one serum sample "
                 "runs the whole panel on it, so ordering `Electrolytes and Renal Function` reports the "
                 "electrolytes as well as the renal function -- there is no shorter version of it.")
    lines.append("Every parameter carries its own value, its own reference range and its own abnormal "
                 "flag, and the flag agrees with whether the value falls outside the range. Every value "
                 "is a string, with its unit inside the quotes: \"29.3 pg\", not 29.3 pg.")
    lines.append("The numbers are measured from one sample, so they have to agree with each other:")
    lines += [f"- {relationship.says}"
              for relationships in RELATIONSHIPS.values() for relationship in relationships]
    lines.append("And they have to agree with the illness: the results are what led to the diagnoses "
                 "recorded at this visit, so a diagnosis the numbers do not support is wrong.")
    return "\n".join(lines)


COMPLETE_PANELS = _complete_panels_brief()


def _load(cohort: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """One cohort's patients, keyed by MRN, and its EMR."""
    patients_file, emr_file = COHORTS[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    return {entry["mrn_no"]: entry for entry in patients}, emr


def already_written(events: List[Dict[str, Any]], event_index: int) -> bool:
    """Whether this visit has been written again already.

    A rewrite is only stored once every panel it reports is complete, and a template-built visit never
    was, so a complete report is the mark of one that has been through this stage. A visit written for
    an emergency gap is taken off its own list once stored, so it is not asked for twice either.

    Args:
        events: The patient's encounters.
        event_index: The visit in question.

    Returns:
        Whether the visit's report is complete.
    """
    event = next((item for item in events if item["metadata"]["event_index"] == event_index), None)
    return event is not None and not next(iter(incomplete_panels(event)), None)


def targets(cohort: str) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every visit of one cohort still to be written again.

    The two listings mean different things. `template_built_visits.json` is a standing list of visits
    whose numbers came from the template library, so whether one still needs writing has to be tested
    -- a complete report is the mark of one that has been through this stage. `encounters_to_write.json`
    is a work queue: a row in it says write this visit, and a written visit is taken off it, so asking
    whether it is already done would refuse the one job it was put there for.

    Args:
        cohort: `train` or `eval`.

    Yields:
        (patient, the plan item for the visit).
    """
    patients, emr = _load(cohort)
    for row, queued in _listed(cohort):
        patient = patients.get(row["mrn_no"])
        if patient is None:
            continue
        if not queued and already_written(emr.get(row["mrn_no"]) or [], row["event_index"]):
            continue
        item = next((entry for entry in patient.get("expected_event_timeline") or []
                     if entry.get("event_index") == row["event_index"]), None)
        if item is not None:
            yield patient, item


def _listed(cohort: str) -> Iterator[Tuple[Dict[str, Any], bool]]:
    """Every listed visit of one cohort, and whether it came off the work queue."""
    for path in LISTINGS:
        if not path.exists():
            continue
        queued = path == LISTINGS[1]
        for row in json.loads(path.read_text(encoding="utf-8")).get(cohort) or []:
            yield row, queued


def request_for(patient: Dict[str, Any], item: Dict[str, Any], cohort: str) -> Dict[str, Any]:
    """The batch request that writes one encounter again.

    Args:
        patient: The patient's biodata entry.
        item: The plan item for the visit being written.
        cohort: `train` or `eval`, carried in the request id so the answer knows where to go.

    Returns:
        One request, as `write_input` wants it.
    """
    system_prompt, user_template = split_system_user(EMR_ENCOUNTER_NOTE_PROMPT)
    fields = dict(flatten_patient_for_prompt(patient))
    fields["encounter_plan_item_json"] = json.dumps(item, ensure_ascii=False)
    fields["prior_encounters_summary"] = build_prior_summary(patient["expected_event_timeline"],
                                                            item["event_index"])
    fields["generated_encounter_note_schema"] = GENERATED_NOTE_SCHEMA
    fields["worked_example"] = EMR_NOTE_WORKED_EXAMPLE
    return {"custom_id": f"{cohort}:{patient['mrn_no']}:{item['event_index']}",
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_template.format(**fields) + "\n\n" + COMPLETE_PANELS}]}
