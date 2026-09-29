"""Ask for every laboratory panel in full, for the visits whose panels carry a few of their parameters.

A full blood count reporting a haemoglobin, a white count and a platelet count is three lines off an
analyser printout, not a test a laboratory ran. 21,675 panels in this corpus are short like that, and
the parameters absent from them are not decoration: a microcytic anaemia is a mean cell volume, a
bacterial infection is a neutrophil percentage, and neither can be read off a panel that omits them.

What is already recorded is established and is handed over as given. What is asked for is the rest of
the printout, with numbers that agree with each other and with the illness the visit describes.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from data.emr_refinement_seeds import canonical_panel
from data.lab_panels import PANEL_PARAMETERS, RELATIONSHIPS, missing_from
from sampling.audit_clinical_correlation import incomplete_panels

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
COHORTS: Dict[str, Tuple[str, str]] = {"train": ("patients.json", "emr.json"),
                                       "eval": ("patient_eval.json", "emr_eval.json")}

# How many short reports one request asks for. A monitored admission can hold forty, and asking for
# them all at once makes a reply no model finishes: the answer is truncated and the whole visit is
# lost. Each report's arithmetic is self-contained, so splitting them costs nothing.
MAX_REPORTS_PER_REQUEST = 4

SYSTEM_PROMPT = (
    "You are the laboratory reporting a sample that has already been drawn and partly reported. The "
    "results already on the report are final and are not yours to change; what is missing is the rest "
    "of what the analyser measured. Reply with one JSON object and nothing else: no prose around it, "
    "no code fence."
)


def _arithmetic() -> List[str]:
    """The relationships a panel's own numbers have to satisfy, as instructions."""
    return [f"- {relationship.says}"
            for relationships in RELATIONSHIPS.values() for relationship in relationships]


FIXED_RULES = (
    "Rules that cannot be broken:",
    "1. Every result already on the report comes back exactly as it is -- the same name, the same "
    "value, the same reference range, the same abnormal flag. Add to the report; do not revise it.",
    "2. Return every report listed below and no others, each carrying back its own report_id, and "
    "for each one every parameter named under MISSING as well as the ones already reported, each with "
    "its own observed_value, reference_range and is_abnormal. Reports this visit holds that are not "
    "listed are already complete and are not your concern.",
    "3. `is_abnormal` is true when and only when the value falls outside the reference range you give.",
    "4. The numbers come from one sample, so they have to agree with each other:",
    *_arithmetic(),
    "5. They also have to agree with the illness. These results are what led to the diagnoses recorded "
    "at this visit, so a value that would rule the diagnosis out is wrong. Where the visit describes a "
    "patient who is well, the values that are not the point of the test read as normal.",
    "6. Use the units this corpus already uses for each parameter, and keep British clinical spelling.",
    "7. Reference ranges are the adult ranges, or the paediatric ones where the patient is a child, and "
    "the sex-specific ones where they differ.",
)

RETURN_SHAPE = (
    '"lab_results": [{"report_id": int, "panel_name": str, "specimen": str, "day": int or omitted, '
    '"indication": str or omitted, "metrics": [{"name": str, "observed_value": str, '
    '"reference_range": str, "is_abnormal": bool}]}]'
)


def _load(cohort: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """One cohort's patients, keyed by MRN, and its EMR."""
    patients_file, emr_file = COHORTS[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    return {entry["mrn_no"]: entry for entry in patients}, emr


def targets(cohort: str) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every visit of one cohort holding a panel that reports fewer parameters than the test has.

    Args:
        cohort: `train` or `eval`.

    Yields:
        (patient, encounter).
    """
    patients, emr = _load(cohort)
    for mrn, events in emr.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        for event in events:
            if next(iter(incomplete_panels(event)), None):
                yield patient, event


def _panel_block(panel: Dict[str, Any], report_id: int) -> Dict[str, Any]:
    """One panel as it stands, with the parameters it does not yet report named.

    Args:
        panel: The laboratory report.
        report_id: Where it sits among the visit's reports, so the answer can be matched back to it.

    Returns:
        The block to put in the request.
    """
    named = canonical_panel(str(panel.get("panel_name") or ""))
    recorded = tuple(str(metric.get("name")) for metric in panel.get("metrics") or [])
    return {"report_id": report_id, "panel_name": named, "specimen": panel.get("specimen"),
            "day": panel.get("day"), "indication": panel.get("indication"),
            "already_reported": panel.get("metrics") or [],
            "MISSING": list(missing_from(recorded, named)),
            "the whole test reports": list(PANEL_PARAMETERS.get(named, ()))}


def short_reports(event: Dict[str, Any]) -> List[Tuple[int, Dict[str, Any]]]:
    """The visit's reports that carry fewer parameters than their test has, with their places.

    An admission is monitored, so one visit can hold five full blood counts and five electrolyte
    panels. Asking for the complete ones back as well made a reply no model could finish, and the
    single-analyte tests among them were complete the moment they were taken.

    Args:
        event: The encounter.

    Returns:
        (place among the visit's reports, the report).
    """
    return [(place, panel) for place, panel in enumerate(event.get("lab_results") or [])
            if missing_from(tuple(str(metric.get("name")) for metric in panel.get("metrics") or []),
                            canonical_panel(str(panel.get("panel_name") or "")))]


def requests_for(patient: Dict[str, Any], event: Dict[str, Any], cohort: str) -> Iterator[Dict[str, Any]]:
    """The batch requests that complete one visit's reports, a few reports at a time.

    Args:
        patient: The patient's biodata entry.
        event: The encounter whose reports are short.
        cohort: `train` or `eval`, carried in the request id so the answer knows where to go.

    Yields:
        One request per group of reports, as `write_input` wants them.
    """
    short = short_reports(event)
    for group in range(0, len(short), MAX_REPORTS_PER_REQUEST):
        yield _request(patient, event, short[group: group + MAX_REPORTS_PER_REQUEST], cohort)


def _request(patient: Dict[str, Any], event: Dict[str, Any],
             asked: List[Tuple[int, Dict[str, Any]]], cohort: str) -> Dict[str, Any]:
    """One request for one group of a visit's short reports."""
    meta, note = event["metadata"], event["note"]
    blocks = [
        "PATIENT\n" + json.dumps({"age": patient.get("age"), "sex": patient.get("sex"),
                                  "weight_kg": patient.get("weight_kg"),
                                  "pregnancy_status": patient.get("pregnancy_status"),
                                  "problem_list": patient.get("medical_conditions")},
                                 ensure_ascii=False, indent=1),
        "THE VISIT THESE SAMPLES WERE TAKEN AT\n" + json.dumps(
            {"when": meta.get("date_offset"), "setting": meta.get("setting"),
             "severity": meta.get("severity"), "acuity": meta.get("acuity"),
             "condition": meta.get("linked_condition"), "diagnoses": meta.get("diagnoses"),
             "observations_on_arrival": event.get("vitals"),
             "medication_orders": event.get("medications")}, ensure_ascii=False, indent=1),
        "THE CLINICIAN'S NOTE (what the results have to be consistent with)\n"
        + json.dumps(note.get("note") or {}, ensure_ascii=False, indent=1),
        "THE REPORTS THAT ARE SHORT\n" + json.dumps(
            [_panel_block(panel, place) for place, panel in asked], ensure_ascii=False, indent=1),
        "RETURN\n- " + RETURN_SHAPE,
        "\n".join(FIXED_RULES),
    ]
    return {"custom_id": f"{cohort}:{meta['mrn_no']}:{meta['event_index']}:{asked[0][0]}",
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": "\n\n".join(blocks)}]}
