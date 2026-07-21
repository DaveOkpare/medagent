"""Validates each event_timeline batch response against GeneratedEncounterNote, assembles
the full EMRTimelineEvent by attaching the already-known plan metadata programmatically
(see assemble_timeline_event), and merges the results into data/emr.json, keyed by mrn_no.

Patient linkage is entirely custom_id-driven ("eventtimeline::{mrn}::{event_index}", set by
us at request-build time) -- the model is never asked to self-report mrn_no or event_index,
so there is no drift/mismatch class of error to detect here; if the plan lookup for a given
custom_id fails, that's a bookkeeping bug (e.g. patients.json changed between submit and
collect), not a model output-quality problem."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from data.emr_store import merge_events
from data.patients_store import load_patients
from jobs.common.io_utils import read_jsonl
from schema.EMR import EMRTimelineEvent, GeneratedEncounterNote


def _planned_items_by_mrn_and_index() -> Dict[str, Dict[int, Dict[str, Any]]]:
    lookup: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for p in load_patients():
        lookup[p["mrn_no"]] = {item["event_index"]: item for item in (p.get("expected_event_timeline") or [])}
    return lookup


def assemble_timeline_event(mrn: str, event_index: int, planned: Dict[str, Any],
                             generated: GeneratedEncounterNote) -> EMRTimelineEvent:
    """Combines what Stage 1 already decided (planned) with what the model just generated
    (generated) into the final, stored EMRTimelineEvent -- the metadata fields that would
    otherwise be an echo-and-verify round trip are just copied directly, so they can never
    drift from the plan."""
    return EMRTimelineEvent(
        metadata={
            "mrn_no": mrn,
            "event_index": event_index,
            "date_offset": planned["planned_date_offset"],
            "setting": planned["care_setting"],
            "severity": planned["severity"],
            "acuity": planned["acuity"],
            "is_condition_related": planned["is_condition_related"],
            "linked_condition": planned.get("linked_condition"),
            "diagnoses_icd10": generated.diagnoses_icd10,
        },
        vitals=generated.vitals,
        note=generated.note,
        lab_results=generated.lab_results,
        imaging_results=generated.imaging_results,
        medications=generated.medications,
    )


def _parse_custom_id(custom_id: str) -> Tuple[str, Optional[int]]:
    parts = custom_id.split("::")
    mrn = parts[1] if len(parts) > 1 else "UNKNOWN"
    try:
        event_index = int(parts[2]) if len(parts) > 2 else None
    except ValueError:
        event_index = None
    return mrn, event_index


def parse_output_file(path: Path) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Tuple[str, str]]]:
    by_patient: Dict[str, List[Dict[str, Any]]] = {}
    errors: List[Tuple[str, str]] = []
    planned_lookup = _planned_items_by_mrn_and_index()

    for line in read_jsonl(path):
        custom_id = line.get("custom_id", "")
        mrn, event_index = _parse_custom_id(custom_id)

        if line.get("error"):
            errors.append((custom_id, str(line["error"])))
            continue

        if event_index is None:
            errors.append((custom_id, "could not parse event_index from custom_id -- not merged"))
            continue

        planned = planned_lookup.get(mrn, {}).get(event_index)
        if planned is None:
            errors.append((custom_id, f"no matching planned EncounterPlanItem for mrn={mrn!r} event_index={event_index} -- not merged"))
            continue

        try:
            content = line["response"]["body"]["choices"][0]["message"]["content"]
            generated = GeneratedEncounterNote.model_validate(json.loads(content))
            event = assemble_timeline_event(mrn, event_index, planned, generated)
        except (ValidationError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            errors.append((custom_id, f"{type(e).__name__}: {e}"))
            continue

        by_patient.setdefault(mrn, []).append(event.model_dump(mode="json"))

    return by_patient, errors


def parse_and_merge(path: Path) -> Tuple[int, List[Tuple[str, str]]]:
    by_patient, errors = parse_output_file(path)
    merged = 0

    for mrn, events in by_patient.items():
        try:
            merge_events(mrn, events)
            merged += len(events)
        except ValidationError as e:
            errors.append((mrn, f"merge validation failed: {e}"))

    return merged, errors
