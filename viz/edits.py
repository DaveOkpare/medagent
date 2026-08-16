"""Mutation engine for the cohort editor.

Every change the UI can make is an *op* against one patient. Ops are applied to
in-memory cohort data by `apply_ops`, which also performs the cascades that keep
the three files consistent with each other, and returns a summary of everything
it touched — the same function backs the dry-run preview, so what the reviewer
sees before applying is what actually happens.

Op shapes (all carry `target`; ids identify the object inside the patient):

    {"op": "update", "target": "segment",   "session_id": "S-001",
     "segment_id": "SEG-01", "fields": {"details": "...", "metadata.x": 1}}
    {"op": "delete", "target": "segment",   "session_id": "S-001", "segment_id": "SEG-01"}
    {"op": "update", "target": "session",   "session_id": "S-001", "fields": {...}}
    {"op": "delete", "target": "session",   "session_id": "S-001"}
    {"op": "update", "target": "event",     "event_index": 3, "fields": {...}}
    {"op": "delete", "target": "event",     "event_index": 3}
    {"op": "update", "target": "encounter", "event_index": 3, "fields": {...}}
    {"op": "delete", "target": "encounter", "event_index": 3}
    {"op": "update", "target": "patient",   "fields": {...}}

Field keys may be dotted paths (`metadata.setting`, `note.note.subjective`).
A key is only writable if it already exists on the object, so a typo creates a
rejection rather than a new field.

Deliberate non-cascade: `event_index` is never renumbered. Segments reference
events by that number, so renumbering would silently repoint every citation.
Segment ids carry no references and are renumbered.
"""

from __future__ import annotations

import copy
from typing import Any

SEGMENT_EXTRA_KEYS = {"linked_emr_event_indices", "linked_past_session_ids", "mandatory_tools", "themes"}


class EditError(Exception):
    """A malformed or unappliable op — nothing is written when this is raised."""


class Summary:
    """Human-readable record of what a batch of ops did."""

    def __init__(self) -> None:
        self.changes: list[str] = []      # direct effects the reviewer asked for
        self.cascades: list[str] = []     # knock-on edits the engine made
        self.rejected: list[str] = []     # field keys that were not writable
        self.files: set[str] = set()      # 'patients' | 'emr' | 'seeds'

    def as_dict(self) -> dict:
        return {
            "changes": self.changes,
            "cascades": self.cascades,
            "rejected": self.rejected,
            "files": sorted(self.files),
        }


# ---------------------------------------------------------------------------
# field helpers
# ---------------------------------------------------------------------------

def set_path(obj: dict, path: str, value: Any, summary: Summary, label: str) -> bool:
    """Write a dotted path, refusing keys that do not already exist."""
    parts = path.split(".")
    cur = obj
    for i, part in enumerate(parts[:-1]):
        if not isinstance(cur, dict) or part not in cur:
            summary.rejected.append(f"{label}: no such field '{path}'")
            return False
        cur = cur[part]
    leaf = parts[-1]
    if not isinstance(cur, dict) or (leaf not in cur and leaf not in SEGMENT_EXTRA_KEYS):
        summary.rejected.append(f"{label}: no such field '{path}'")
        return False
    before = cur.get(leaf)
    if before == value:
        return False
    cur[leaf] = value
    summary.changes.append(f"{label}: {path} = {short(value)} (was {short(before)})")
    return True


def short(v: Any, n: int = 60) -> str:
    s = "∅" if v is None else str(v)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def seg_number(seg: dict) -> str:
    return str(seg.get("segment_id") or "")


# ---------------------------------------------------------------------------
# lookups
# ---------------------------------------------------------------------------

def find_session(seed: dict, session_id: str) -> dict:
    for s in seed.get("sessions") or []:
        if s.get("session_id") == session_id:
            return s
    raise EditError(f"session {session_id} not found")


def find_segment(session: dict, segment_id: str) -> dict:
    for seg in session.get("segments") or []:
        if seg.get("segment_id") == segment_id:
            return seg
    raise EditError(f"segment {segment_id} not found in {session.get('session_id')}")


def find_event(patient: dict, index: int) -> dict:
    for ev in patient.get("expected_event_timeline") or []:
        if ev.get("event_index") == index:
            return ev
    raise EditError(f"planned event {index} not found")


def find_encounter(encounters: list, index: int) -> dict:
    for enc in encounters:
        if (enc.get("metadata") or {}).get("event_index") == index:
            return enc
    raise EditError(f"EMR encounter {index} not found")


# ---------------------------------------------------------------------------
# cascades
# ---------------------------------------------------------------------------

def resync_session(session: dict, summary: Summary) -> None:
    """Renumber segment ids and bring the session's roll-ups back in line."""
    segments = session.get("segments") or []
    sid = session.get("session_id")

    for i, seg in enumerate(segments, start=1):
        want = f"SEG-{i:02d}"
        if seg.get("segment_id") != want:
            summary.cascades.append(f"{sid}: {seg.get('segment_id')} renumbered to {want}")
            seg["segment_id"] = want

    turns = [seg.get("estimated_turns") for seg in segments]
    if turns and all(isinstance(t, int) for t in turns):
        total = sum(turns)
        if session.get("total_turns") != total:
            summary.cascades.append(f"{sid}: total_turns {session.get('total_turns')} → {total}")
            session["total_turns"] = total

    needed = {t for seg in segments for t in (seg.get("mandatory_tools") or [])}
    tools = session.get("tool_list")
    if isinstance(tools, list):
        kept = [t for t in tools if t in needed]
        added = [t for t in sorted(needed) if t not in tools]
        if kept + added != tools:
            summary.cascades.append(f"{sid}: tool_list {tools} → {kept + added}")
            session["tool_list"] = kept + added


def drop_session_refs(seed: dict, session_id: str, summary: Summary) -> None:
    """Remove every linked_past_session_ids pointer at a session that is gone."""
    for s in seed.get("sessions") or []:
        for seg in s.get("segments") or []:
            refs = seg.get("linked_past_session_ids")
            if isinstance(refs, list) and session_id in refs:
                seg["linked_past_session_ids"] = [r for r in refs if r != session_id]
                summary.cascades.append(
                    f"{s.get('session_id')}/{seg.get('segment_id')}: dropped past-session ref {session_id}")


def drop_event_refs(seed: dict, index: int, summary: Summary) -> None:
    """Remove every linked_emr_event_indices pointer at an event that is gone."""
    for s in seed.get("sessions") or []:
        for seg in s.get("segments") or []:
            refs = seg.get("linked_emr_event_indices")
            if isinstance(refs, list) and index in refs:
                seg["linked_emr_event_indices"] = [r for r in refs if r != index]
                summary.cascades.append(
                    f"{s.get('session_id')}/{seg.get('segment_id')}: dropped EMR ref {index}")


def ensure_one_current(seed: dict, summary: Summary) -> None:
    """A patient needs exactly one is_current session; promote the latest if not."""
    sessions = seed.get("sessions") or []
    if not sessions or any(s.get("is_current") for s in sessions):
        return
    last = sessions[-1]
    last["is_current"] = True
    summary.cascades.append(f"{last.get('session_id')}: promoted to is_current")


def delete_session(seed: dict, session_id: str, summary: Summary, reason: str = "") -> None:
    sessions = seed.get("sessions") or []
    seed["sessions"] = [s for s in sessions if s.get("session_id") != session_id]
    (summary.cascades if reason else summary.changes).append(
        f"deleted session {session_id}{reason}")
    drop_session_refs(seed, session_id, summary)
    ensure_one_current(seed, summary)


# ---------------------------------------------------------------------------
# the ops
# ---------------------------------------------------------------------------

def apply_ops(patient: dict, encounters: list, seed: dict, ops: list[dict]) -> Summary:
    """Apply ops in order to one patient's three slices. Mutates in place."""
    s = Summary()
    for op in ops:
        kind, target = op.get("op"), op.get("target")
        fields = op.get("fields") or {}

        if kind == "update":
            if target == "segment":
                session = find_session(seed, op["session_id"])
                seg = find_segment(session, op["segment_id"])
                label = f"{op['session_id']}/{op['segment_id']}"
                touched = [set_path(seg, k, v, s, label) for k, v in fields.items()]
                if any(touched):
                    s.files.add("seeds")
                    resync_session(session, s)
            elif target == "session":
                session = find_session(seed, op["session_id"])
                if any([set_path(session, k, v, s, op["session_id"]) for k, v in fields.items()]):
                    s.files.add("seeds")
                    ensure_one_current(seed, s)
            elif target == "event":
                ev = find_event(patient, op["event_index"])
                if any([set_path(ev, k, v, s, f"E{op['event_index']}") for k, v in fields.items()]):
                    s.files.add("patients")
            elif target == "encounter":
                enc = find_encounter(encounters, op["event_index"])
                if any([set_path(enc, k, v, s, f"X{op['event_index']}") for k, v in fields.items()]):
                    s.files.add("emr")
            elif target == "patient":
                if any([set_path(patient, k, v, s, patient.get("mrn_no", "patient"))
                        for k, v in fields.items()]):
                    s.files.add("patients")
            else:
                raise EditError(f"unknown update target '{target}'")

        elif kind == "delete":
            if target == "segment":
                session = find_session(seed, op["session_id"])
                seg = find_segment(session, op["segment_id"])
                session["segments"] = [x for x in session["segments"] if x is not seg]
                s.changes.append(f"deleted segment {op['session_id']}/{op['segment_id']}")
                s.files.add("seeds")
                if session["segments"]:
                    resync_session(session, s)
                else:
                    delete_session(seed, op["session_id"], s, " (no segments left)")
            elif target == "session":
                find_session(seed, op["session_id"])  # existence check
                delete_session(seed, op["session_id"], s)
                s.files.add("seeds")
            elif target == "event":
                idx = op["event_index"]
                find_event(patient, idx)
                patient["expected_event_timeline"] = [
                    ev for ev in patient["expected_event_timeline"] if ev.get("event_index") != idx]
                s.changes.append(f"deleted planned event {idx}")
                s.files.add("patients")
                before = len(encounters)
                encounters[:] = [e for e in encounters if (e.get("metadata") or {}).get("event_index") != idx]
                if len(encounters) != before:
                    s.cascades.append(f"deleted the matching EMR encounter {idx}")
                    s.files.add("emr")
                drop_event_refs(seed, idx, s)
                if any("dropped EMR ref" in c for c in s.cascades):
                    s.files.add("seeds")
                resync_expected_count(patient, s)
            elif target == "encounter":
                idx = op["event_index"]
                find_encounter(encounters, idx)
                encounters[:] = [e for e in encounters if (e.get("metadata") or {}).get("event_index") != idx]
                s.changes.append(f"deleted EMR encounter {idx}")
                s.files.add("emr")
                if not encounters and patient.get("has_clinical_notes"):
                    patient["has_clinical_notes"] = False
                    s.cascades.append("has_clinical_notes → false (no EMR encounters left)")
                    s.files.add("patients")
            else:
                raise EditError(f"unknown delete target '{target}'")
        else:
            raise EditError(f"unknown op '{kind}'")
    return s


def resync_expected_count(patient: dict, summary: Summary) -> None:
    """Keep expected_num_encounters aligned with the timeline it describes."""
    n = len(patient.get("expected_event_timeline") or [])
    if patient.get("expected_num_encounters") != n:
        summary.cascades.append(
            f"expected_num_encounters {patient.get('expected_num_encounters')} → {n}")
        patient["expected_num_encounters"] = n


def preview(patient: dict, encounters: list, seed: dict, ops: list[dict]) -> dict:
    """Run the ops against copies and report the outcome without touching anything."""
    p, e, sd = copy.deepcopy(patient), copy.deepcopy(encounters), copy.deepcopy(seed)
    return apply_ops(p, e, sd, ops).as_dict()
