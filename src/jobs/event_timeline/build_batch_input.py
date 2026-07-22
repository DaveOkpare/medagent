"""
Stage 2: EMRTimelineEvent generation, one request per planned encounter.

Input: data/patients.json records whose expected_event_timeline is populated
(output of the eventplan stage) crossed with data/emr.json to find which
event_index values are still missing a generated note. Output (after
collect): data/emr.json[mrn_no] gains one validated EMRTimelineEvent per
planned encounter -- see schema/EMR.py.

Each request only asks the model for GeneratedEncounterNote, not the full
EMRTimelineEvent: event_index/date_offset/care_setting/severity/acuity/
is_condition_related/linked_condition are already decided by Stage 1 and get
assembled into the final MetadataEvent programmatically in
parse_batch_output.py:assemble_timeline_event, rather than being regenerated
as output tokens and cross-checked for drift after the fact.

Each request is independent (a Batch API requirement -- requests can't see
each other's output), so continuity across a patient's encounters is carried
by handing every request the patient's FULL encounter plan (already fully
known from Stage 1, not generated encounter-by-encounter) rather than by
chaining on previously-generated notes. Items with a lower event_index are
marked PAST, higher ones FUTURE-for-context-only -- see build_prior_summary().
This trades a small amount of note-to-note continuity (an exact lab value
carried forward) for full parallelizability; if you need tighter continuity,
run this stage in event_index-ordered rounds instead of one submission for
the whole plan, feeding each round's downloaded notes into the next round's
prior-summary text.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from data.emr_store import load_emr
from data.patients_store import load_patients
from jobs.common.config import BatchJobConfig
from jobs.common.openai_batch_client import build_chat_request
from jobs.common.patient_fields import flatten_patient_for_prompt
from jobs.common.prompt_utils import render_json_schema_for_prompt, split_system_user
from prompts.prompts import EMR_ENCOUNTER_NOTE_PROMPT, EMR_NOTE_WORKED_EXAMPLE
from schema.EMR import GeneratedEncounterNote

STAGE_DIR = Path(__file__).parent

# Static (GeneratedEncounterNote's shape doesn't vary per request) -- computed once at import.
# Deliberately NOT EMRTimelineEvent's full schema -- event_index/date_offset/care_setting/
# severity/acuity/is_condition_related/linked_condition are already known from Stage 1 and
# get assembled programmatically in parse_batch_output.py, not asked of the model here.
_GENERATED_ENCOUNTER_NOTE_SCHEMA = render_json_schema_for_prompt(GeneratedEncounterNote)


def _highlights_summary(item: Dict[str, Any]) -> str:
    """Condenses key_highlights' lab/imaging findings into one short clause for prior-encounter
    context -- the specific continuity-relevant facts (e.g. 'azotemia', 'DKA') a later encounter
    needs to know actually happened before, not just that a visit occurred."""
    kh = item.get("key_highlights") or {}
    parts = list(kh.get("lab_highlights") or []) + list(kh.get("imaging_highlights") or [])
    if not parts:
        return ""
    return " (key findings: " + "; ".join(parts) + ")"


def build_prior_summary(plan_items: List[Dict[str, Any]], current_event_index: int) -> str:
    others = [it for it in plan_items if it["event_index"] != current_event_index]
    if not others:
        return "No other encounters in this patient's history."

    lines = []
    for it in sorted(others, key=lambda x: x["event_index"]):
        marker = "PAST" if it["event_index"] < current_event_index else "FUTURE (context only -- do not reference as already happened)"
        condition = f" [condition: {it['linked_condition']}]" if it.get("linked_condition") else ""
        severity = f", severity={it['severity']}" if it.get("severity") else ""
        highlights = _highlights_summary(it)
        lines.append(f"[{marker}] Event #{it['event_index']} ({it['planned_date_offset']}, {it['care_setting']}{severity}): {it['encounter_summary']}{condition}{highlights}")
    return "\n".join(lines)


def patients_needing_notes(patients: List[Dict[str, Any]], existing_emr: Dict[str, List[Dict[str, Any]]]
                            ) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Returns [(patient, [missing EncounterPlanItem dicts])] for patients with at least one un-generated encounter."""
    targets = []
    for p in patients:
        plan = p.get("expected_event_timeline") or []
        if not plan:
            continue
        have_indices = {e["metadata"]["event_index"] for e in existing_emr.get(p["mrn_no"], [])}
        missing = [item for item in plan if item["event_index"] not in have_indices]
        if missing:
            targets.append((p, missing))
    return targets


def build_requests_from_targets(targets: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]],
                                 config: BatchJobConfig) -> List[Dict[str, Any]]:
    system_prompt, user_template = split_system_user(EMR_ENCOUNTER_NOTE_PROMPT)

    requests = []
    for patient, missing_items in targets:
        base_fields = flatten_patient_for_prompt(patient)
        full_plan = patient["expected_event_timeline"]
        for item in missing_items:
            fields = dict(base_fields)
            fields["encounter_plan_item_json"] = json.dumps(item, ensure_ascii=False)
            fields["prior_encounters_summary"] = build_prior_summary(full_plan, item["event_index"])
            fields["generated_encounter_note_schema"] = _GENERATED_ENCOUNTER_NOTE_SCHEMA
            fields["worked_example"] = EMR_NOTE_WORKED_EXAMPLE
            user_prompt = user_template.format(**fields)
            requests.append(build_chat_request(
                custom_id=f"eventtimeline::{patient['mrn_no']}::{item['event_index']}",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                config=config,
            ))
    return requests


def build_requests(config: BatchJobConfig) -> List[Dict[str, Any]]:
    """Entry point submit_stage() calls: load current patients.json + emr.json, diff, build."""
    targets = patients_needing_notes(load_patients(), load_emr())
    return build_requests_from_targets(targets, config)
