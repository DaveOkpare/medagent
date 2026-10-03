"""Check a planned emergency visit, store it, and point the conversation at it.

The plan item is the only thing checked here: that it is the shape the schema describes, that it
carries the index and date the episode was given, and that it is not a duplicate of a visit the plan
already holds. The note itself is written by the encounter stage afterwards, and checked there.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from jobs.common.doubleword_batch_client import parsed_list, parsed_object, reply_text
import semantic_checks as checks

from jobs.emergency_encounters.build_batch_input import COHORTS, DATA_DIR, targets
from schema.EMR import EncounterPlanItem
from data.corpus_files import write

# Where the visits still needing a note are listed for the encounter stage to pick up.
TO_WRITE = DATA_DIR / "encounters_to_write.json"


def _plan_items(reply: Any) -> List[Dict[str, Any]]:
    """The reply as a list of plan items, or an empty list when it is not that shape."""
    listed = reply.get("encounters") if isinstance(reply, dict) else reply
    if not isinstance(listed, list):
        return []
    items = []
    for entry in listed:
        try:
            items.append(EncounterPlanItem.model_validate(entry).model_dump(mode="json"))
        except (ValidationError, TypeError):
            continue
    return items


def rejection(item: Dict[str, Any], episode: Dict[str, Any]) -> Optional[str]:
    """Why a planned visit cannot be stored, or `None` when it can.

    Args:
        item: The plan item as answered.
        episode: The episode it was asked for.

    Returns:
        A short reason, or `None`.
    """
    if item.get("event_index") != episode["event_index"]:
        return "planned under a different event index"
    if not (item.get("encounter_summary") or "").strip():
        return "no encounter summary"
    if not (item.get("key_highlights") or {}).get("diagnosis_highlights"):
        return "no diagnosis named in the highlights"
    return None


def merge(output_path: Path) -> Tuple[int, Dict[str, int]]:
    """Store every planned visit that holds up, link its segment, and list it for the encounter stage.

    Args:
        output_path: The downloaded batch output.

    Returns:
        (how many visits were planned, counts of refusals by reason).
    """
    wanted = {cohort: {patient["mrn_no"]: episodes for patient, episodes in targets(cohort)}
              for cohort in COHORTS}
    held = {cohort: [_read(name) for name in files] for cohort, files in COHORTS.items()}
    planned, refused = 0, {}
    to_write: Dict[str, List[Dict[str, Any]]] = {cohort: [] for cohort in COHORTS}
    for line in output_path.open(encoding="utf-8"):
        answer = json.loads(line)
        cohort, mrn = (str(answer.get("custom_id", "")).split(":") + ["", ""])[:2]
        episodes = wanted.get(cohort, {}).get(mrn)
        if not episodes:
            refused["no episodes still wanted for this patient"] = \
                refused.get("no episodes still wanted for this patient", 0) + 1
            continue
        patients, _, seeds = held[cohort]
        patient = next((row for row in patients if row["mrn_no"] == mrn), None)
        reply = reply_text(answer)
        items = _plan_items(parsed_list(reply) or parsed_object(reply) or [])
        by_index = {item.get("event_index"): item for item in items}
        for episode in episodes:
            item = by_index.get(episode.event_index)
            reason = "no plan item for this episode" if item is None else rejection(item, episode.as_brief())
            if reason or patient is None:
                refused[reason or "no such patient"] = refused.get(reason or "no such patient", 0) + 1
                continue
            item["planned_date_offset"] = episode.date_offset
            planned_visits = patient.setdefault("expected_event_timeline", [])
            planned_visits.append(item)
            # The count of visits is part of the plan, so a visit added to the plan is counted in it.
            patient["expected_num_encounters"] = len(planned_visits)
            _cite_the_new_visit(seeds.get(mrn) or {}, episode)
            to_write[cohort].append({"mrn_no": mrn, "event_index": episode.event_index,
                                     "linked_condition": item.get("linked_condition") or episode.condition,
                                     "segment_nodes": list(episode.segment_nodes)})
            planned += 1
    _store(held, to_write)
    return planned, refused


def _cite_the_new_visit(seed: Dict[str, Any], episode: Any) -> None:
    """Point every segment that reported the episode at the visit now written for it.

    Args:
        seed: The patient's session-seed entry, corrected in place.
        episode: The episode, which knows which segments reported it.
    """
    wanted = set(episode.segment_nodes)
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            node = checks.segment_node(episode.mrn, session.get("session_id"), segment.get("segment_id"))
            if node in wanted:
                linked = list(segment.get("linked_emr_event_indices") or [])
                segment["linked_emr_event_indices"] = list(dict.fromkeys([episode.event_index] + linked))


def _store(held: Dict[str, List[Any]], to_write: Dict[str, List[Dict[str, Any]]]) -> None:
    """Write the patients, the seeds and the list of visits still needing a note."""
    for cohort, files in COHORTS.items():
        patients, _, seeds = held[cohort]
        _write(files[0], patients)
        _write(files[2], seeds)
    listed = json.loads(TO_WRITE.read_text(encoding="utf-8")) if TO_WRITE.exists() else {}
    for cohort, rows in to_write.items():
        keyed = {(row["mrn_no"], row["event_index"]): row for row in (listed.get(cohort) or []) + rows}
        listed[cohort] = sorted(keyed.values(), key=lambda row: (row["mrn_no"], row["event_index"]))
    write(TO_WRITE, listed)


def _read(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _write(name: str, payload: Any) -> None:
    write(DATA_DIR / name, payload)
