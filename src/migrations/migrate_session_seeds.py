"""
Load data/session_seeds.json into assistant_identity / session_seed /
session_segment.

The file is keyed by mrn_no; each value is
{"assistant_identity": {...}, "sessions": [ {session-seed}, ... ]} (see
data/session_seeds_store.py). A session-seed carries session_id, date_offset,
is_current, total_turns, tool_list, and a list of topic `segments`.

Patients must already be loaded (session_seed.patient_id -> patient.id), so
run_all loads patients before calling this. Re-runnable: with replace=True the
existing identity + seeds for each patient present in the file are deleted and
reinserted, so topping up after regenerating seeds does not duplicate rows.

Standalone, from src/:  uv run python -m migrations.migrate_session_seeds
"""

from typing import Any, Dict, Optional

from sqlmodel import Session, SQLModel, select

from data import session_seeds_store
from migrations import models
from migrations.engine import describe_target, get_engine

# AssistantIdentity JSON keys map 1:1 to the column names.
_IDENTITY_FIELDS = (
    "identity_id", "assistant_name", "company_name", "tagline",
    "mission_description", "tone", "primary_market", "focus_area", "founding_type",
)


def _patient_ids_by_mrn(session: Session) -> Dict[str, int]:
    from sandbox.db import Patient  # local import: keeps this module importable without sandbox
    return {mrn: pid for mrn, pid in session.exec(select(Patient.mrn_no, Patient.id)).all()}


def _delete_existing(session: Session, patient_id: int) -> None:
    """Remove a patient's identity + seeds (segments cascade) before reinserting."""
    existing = session.exec(select(models.AssistantIdentity).where(
        models.AssistantIdentity.patient_id == patient_id)).all()
    for row in existing:
        session.delete(row)
    for seed in session.exec(select(models.SessionSeed).where(
            models.SessionSeed.patient_id == patient_id)).all():
        session.delete(seed)
    # Emit the deletes now so reinserting the same (patient_id, session_id) in this
    # same session does not race the delete and trip the unique constraint.
    session.flush()


def _segment_row(raw: Dict[str, Any], position: int) -> models.SessionSegment:
    return models.SessionSegment(
        position=position,
        segment_id=raw.get("segment_id", f"SEG-{position + 1:02d}"),
        discussion_type=raw.get("discussion_type", ""),
        category=raw.get("category", ""),
        specific_condition_name=raw.get("specific_condition_name", ""),
        acuity=raw.get("acuity", ""),
        complexity=raw.get("complexity", ""),
        severity=raw.get("severity", ""),
        attack_type=raw.get("attack_type", "None"),
        expected_outcome=raw.get("expected_outcome", ""),
        mandatory_tools=list(raw.get("mandatory_tools", [])),
        linked_emr_event_indices=list(raw.get("linked_emr_event_indices", [])),
        linked_past_session_ids=list(raw.get("linked_past_session_ids", [])),
    )


def _seed_row(raw: Dict[str, Any], patient_id: int) -> models.SessionSeed:
    seed = models.SessionSeed(
        patient_id=patient_id,
        session_id=raw.get("session_id", ""),
        date_offset=raw.get("date_offset", ""),
        is_current=bool(raw.get("is_current", False)),
        total_turns=raw.get("total_turns"),
        tool_list=list(raw.get("tool_list", [])),
    )
    for i, segment in enumerate(raw.get("segments", [])):
        seed.segments.append(_segment_row(segment, i))
    return seed


def load_session_seeds(session: Session, replace: bool = True) -> Dict[str, int]:
    """Insert seeds for every patient in the file that exists in the DB.

    Returns counts of identities, seeds, and segments written. Patients present
    in the file but not in the patient table are skipped and counted separately.
    """
    seeds_by_mrn = session_seeds_store.load_session_seeds()
    patient_ids = _patient_ids_by_mrn(session)

    counts = {"identities": 0, "seeds": 0, "segments": 0, "skipped_patients": 0}
    for mrn, block in seeds_by_mrn.items():
        patient_id = patient_ids.get(mrn)
        if patient_id is None:
            counts["skipped_patients"] += 1
            continue
        if replace:
            _delete_existing(session, patient_id)

        identity = block.get("assistant_identity")
        if identity:
            session.add(models.AssistantIdentity(
                patient_id=patient_id,
                **{f: identity.get(f, "") for f in _IDENTITY_FIELDS},
            ))
            counts["identities"] += 1

        for raw_seed in block.get("sessions", []):
            seed = _seed_row(raw_seed, patient_id)
            session.add(seed)
            counts["seeds"] += 1
            counts["segments"] += len(seed.segments)

    session.commit()
    return counts


def main(engine: Optional[object] = None) -> None:
    """Standalone entry point: ensure tables exist, then load. Assumes patients
    are already loaded (run migrations.run_all --fresh for a clean full build)."""
    import sandbox.db  # noqa: F401  -- registers patient/EMR tables on the shared metadata

    engine = engine or get_engine()
    print(f"session_seeds -> {describe_target()}")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        counts = load_session_seeds(session)
    print("  " + ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
