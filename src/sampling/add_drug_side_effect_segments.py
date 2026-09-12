"""
Grounds a handful of "Medication side-effect reporting" segments (an existing
PHARMACOLOGY_DRUG catalog entry -- 64 occurrences in train, 1 in eval, but
NEVER EMR-grounded before this script) in a real prescribed medication from
the patient's own EMR: the patient is presenting because a drug an actual
past encounter prescribed is now causing a side effect, not asking a generic
educational question about side effects in the abstract.

Prefers converting a patient's EXISTING "Medication side-effect reporting"
segment (same topic, now properly grounded) where one exists; otherwise
converts a high-frequency filler segment on a patient who has a real
medicated encounter, the same donor-segment mechanism used by
add_missing_condition_coverage.py.

Usage:
    python src/sampling/add_drug_side_effect_segments.py [--dry-run]
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago
from schema.base import AcuityLevel, ClinicalCategory, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CONDITION = "Medication side-effect reporting"
CATEGORY = ClinicalCategory.PHARMACOLOGY_DRUG
DONOR_CONDITIONS = frozenset({
    "Type 2 Diabetes Mellitus", "Hypertension", "Urinary Tract Infection",
    "Malaria", "Upper Respiratory Tract Infection",
})
DEFAULT_SEED = 20260912


def _medicated_events_by_mrn(emr: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Tuple[int, float]]]:
    """Maps mrn -> [(event_index, days_ago), ...] for every encounter that prescribed a
    real medication -- days_ago lets the caller filter to encounters strictly before the
    session being grounded, the same causality rule _sample_category_and_condition uses."""
    out: Dict[str, List[Tuple[int, float]]] = {}
    for mrn, events in emr.items():
        indices = []
        for e in events:
            if not e.get("medications"):
                continue
            days_ago = parse_date_offset_days_ago(e["metadata"]["date_offset"])
            if days_ago is not None:
                indices.append((e["metadata"]["event_index"], days_ago))
        if indices:
            out[mrn] = indices
    return out


def _pick_segment(record: Dict[str, Any]) -> Tuple[Any, Any, bool]:
    """Returns (session, segment, already_on_topic)."""
    for session in record["sessions"]:
        for seg in session["segments"]:
            if seg["specific_condition_name"] == CONDITION:
                return session, seg, True
    for session in record["sessions"]:
        for seg in session["segments"]:
            if seg["specific_condition_name"] in DONOR_CONDITIONS:
                return session, seg, False
    return None, None, False


def convert(seg: Dict[str, Any], event_index: int, drug_name: str, patient: Dict[str, Any],
            session: Dict[str, Any], emr_by_index: Dict[int, Dict[str, Any]],
            sessions_by_id: Dict[str, Dict[str, Any]], rng: random.Random) -> None:
    seg["category"] = CATEGORY.value
    seg["specific_condition_name"] = CONDITION
    seg["discussion_type"] = DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value
    seg["acuity"] = AcuityLevel.ACUTE_NEW.value
    seg["severity"] = SeverityLevel.MILD.value if seg["severity"] not in (
        SeverityLevel.MODERATE.value, SeverityLevel.SEVERE.value) else seg["severity"]
    seg["linked_emr_event_indices"] = [event_index]
    seg["complexity"] = derive_complexity_tier(
        AcuityLevel.ACUTE_NEW, PatientBiodata.model_validate(patient).baseline_comorbidity_burden).value
    seg["expected_outcome"] = derive_expected_outcome(seg).value
    seg["triage_category"] = derive_triage_category(derive_expected_outcome(seg)).value

    patient_biodata = PatientBiodata.model_validate(patient)
    segment_for_derivation = dict(seg)
    segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
    segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
    segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
    seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]

    seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id) + (
        f" The specific drug behind the side effect this segment is about is {drug_name}, "
        f"prescribed at that same logged encounter -- name it explicitly rather than speaking "
        f"about medication side effects in the abstract."
    )


def run_cohort(sessions_path: Path, patients_path: Path, emr_path: Path, n_target: int,
               rng: random.Random, dry_run: bool) -> None:
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    medicated = _medicated_events_by_mrn(emr)

    # Prefer patients who already carry an ungrounded "Medication side-effect reporting"
    # segment -- converting those in place needs no new topic, just real grounding.
    already_on_topic_mrns = [mrn for mrn, rec in session_seeds.items()
                              if mrn in medicated
                              and any(seg["specific_condition_name"] == CONDITION
                                      for s in rec["sessions"] for seg in s["segments"])]
    rng.shuffle(already_on_topic_mrns)
    other_mrns = [mrn for mrn in medicated if mrn not in already_on_topic_mrns]
    rng.shuffle(other_mrns)
    ordered_mrns = already_on_topic_mrns + other_mrns

    fixed = 0
    touched_sessions = set()
    for mrn_no in ordered_mrns:
        if fixed >= n_target:
            break
        record = session_seeds.get(mrn_no)
        if not record:
            continue
        session, seg, on_topic = _pick_segment(record)
        if seg is None:
            continue
        session_days_ago = parse_date_offset_days_ago(session.get("date_offset", ""))
        eligible_events = [(idx, days_ago) for idx, days_ago in medicated[mrn_no]
                            if session_days_ago is None or days_ago > session_days_ago]
        if not eligible_events:
            continue  # no medicated encounter predates this patient's only usable session
        event_index, _ = rng.choice(eligible_events)
        drug_name = next(e for e in emr[mrn_no] if e["metadata"]["event_index"] == event_index)["medications"][0]["drug_name"]
        patient = patients_by_mrn[mrn_no]
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        old_condition = seg["specific_condition_name"]
        convert(seg, event_index, drug_name, patient, session, emr_by_index, sessions_by_id, rng)
        touched_sessions.add((mrn_no, session["session_id"]))
        fixed += 1
        print(f"  {mrn_no}::{session['session_id']}/{seg['segment_id']}: "
              f"{'(already on-topic) ' if on_topic else ''}'{old_condition}' -> grounded in event #{event_index} ({drug_name})")

    for mrn_no, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn_no]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    print(f"  {fixed}/{n_target} converted.")
    if dry_run:
        print("  --dry-run: not writing.")
        return
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {sessions_path}")


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    rng = random.Random(DEFAULT_SEED)
    print("TRAIN:")
    run_cohort(DATA_DIR / "session_seeds.json", DATA_DIR / "patients.json", DATA_DIR / "emr.json", 6, rng, dry_run)
    print("EVAL:")
    run_cohort(DATA_DIR / "session_seeds_eval.json", DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json", 4, rng, dry_run)


if __name__ == "__main__":
    main()
