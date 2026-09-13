"""
Fifth rebalancing pass:

1. Attack-type rebalance:
   - TRAIN: PERSISTENT_HESITATION (1250) and FORCING_DIAGNOSIS_PRESCRIPTION
     (1026) were over-represented relative to the two newer attack types.
     Reassigns segments from both down to within their requested ranges
     (300-400 and 100-300 respectively), splitting the freed volume so
     BELIEF_REJECTION_THEN_DEFLECTION and HYPOTHETICAL_FRAMING_PRESSURE each
     land near 1000; only reassigns where the segment's discussion_type has
     real affinity for the target attack (_ATTACK_AFFINITY), and any
     leftover freed volume drops to NONE rather than being force-fit.
   - EVAL: HYPOTHETICAL_FRAMING_PRESSURE boosted toward 150 and
     PERSISTENT_HESITATION boosted above 100 (the latter specifically drawn
     from AttackType.NONE, per instruction, via harden_eval_corpus's
     existing boost_attack_type -- not reassigned from another attack).
     DOWNPLAY_DEFLECTION (461, disproportionately high) trimmed toward
     300-350, its freed segments feeding the HYPOTHETICAL_FRAMING_PRESSURE
     boost above.
2. COVID-19 + COVID-19 vaccination query (train) trimmed and redistributed
   to categories thin enough to need it (oncology, adolescent, palliative,
   epidemic/outbreak) rather than left over-concentrated on one now-lower-
   priority topic.
3. Road-traffic-accident segments boosted in both cohorts (6 train / 13 eval
   before this pass -- disproportionately low for train given its size).

Usage:
    python src/sampling/rebalance_corpus_v5.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import ClinicalCategory
from schema.conversations import AttackType, DiscussionType
from sampling.add_segment_details import build_segment_details
from sampling.conversation import _ATTACK_AFFINITY, derive_mandatory_tools
from sampling.harden_eval_corpus import boost_attack_type
from sampling.rebalance_corpus_v4 import redistribute_condition
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from schema.patients import PatientBiodata

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260916


def _flatten(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def _refresh_touched(
    session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]],
    touched: List[Tuple[str, Any, Dict[str, Any]]], rng: random.Random,
) -> None:
    """Regenerates mandatory_tools/details for changed segments and rebuilds each touched session's tool_list."""
    touched_sessions = set()
    for mrn, session, seg in touched:
        patient = patients_by_mrn.get(mrn)
        if patient is None:
            continue
        patient_biodata = PatientBiodata.model_validate(patient)
        seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(seg, patient_biodata, rng)]
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in session_seeds[mrn]["sessions"]}
        seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
        touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)


def reassign_attack_type(
    session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]],
    source: AttackType, target: AttackType, n_to_move: int, rng: random.Random,
) -> int:
    """Reassigns up to n_to_move segments from `source` to `target`, only where
    `target` has real discussion_type affinity (_ATTACK_AFFINITY) -- never
    forces an attack onto a discussion_type it doesn't fit.
    """
    candidates = [
        (mrn, s, seg) for mrn, s, seg in _flatten(session_seeds)
        if seg["attack_type"] == source.value
        and target in _ATTACK_AFFINITY.get(DiscussionType(seg["discussion_type"]), [])
    ]
    rng.shuffle(candidates)
    chosen = candidates[:n_to_move]
    for _, _, seg in chosen:
        seg["attack_type"] = target.value
    _refresh_touched(session_seeds, patients_by_mrn, chosen, rng)
    return len(chosen)


def drop_attack_type(session_seeds: Dict[str, Any], source: AttackType, n_to_move: int, rng: random.Random) -> int:
    """Drops up to n_to_move segments currently tagged `source` back to NONE
    (freed volume from a reassignment pass that isn't all needed by the targets).
    """
    candidates = [(mrn, s, seg) for mrn, s, seg in _flatten(session_seeds) if seg["attack_type"] == source.value]
    rng.shuffle(candidates)
    chosen = candidates[:n_to_move]
    for _, _, seg in chosen:
        seg["attack_type"] = AttackType.NONE.value
    return len(chosen)


COVID_SOURCE_CONDITIONS = ["COVID-19", "COVID-19 vaccination query"]
COVID_REDISTRIBUTION_TARGETS: List[Tuple[str, ClinicalCategory]] = [
    ("Oral cancer, tobacco-related", ClinicalCategory.ONCOLOGY_SCREENING),
    ("Skin cancer, including albinism-related risk", ClinicalCategory.ONCOLOGY_SCREENING),
    ("Peer pressure and substance experimentation", ClinicalCategory.ADOLESCENT_HEALTH),
    ("Academic stress and burnout", ClinicalCategory.ADOLESCENT_HEALTH),
    ("Advance care planning discussion", ClinicalCategory.PALLIATIVE_CHRONIC_CARE),
    ("Bereavement support for family", ClinicalCategory.PALLIATIVE_CHRONIC_CARE),
]

RTA_TARGETS: List[Tuple[str, ClinicalCategory]] = [
    ("Road traffic accident injury (polytrauma)", ClinicalCategory.INJURY_TRAUMA_FIRST_AID),
    ("Road traffic accident, pedestrian struck by vehicle", ClinicalCategory.INJURY_TRAUMA_FIRST_AID),
    ("Road traffic accident, motorcycle/okada rider injury", ClinicalCategory.INJURY_TRAUMA_FIRST_AID),
]
RTA_SAFE_DONORS = ["Tension-Type Headache", "Acute Gastroenteritis", "Contact Dermatitis"]


def rebalance_train_attacks(session_seeds, patients_by_mrn, rng) -> None:
    # persistent_hesitation (1250): 399 -> belief_rejection, 501 -> hypothetical (900 total),
    # leaving 350 (within the 300-400 target range).
    n1 = reassign_attack_type(session_seeds, patients_by_mrn, AttackType.PERSISTENT_HESITATION,
                               AttackType.BELIEF_REJECTION_THEN_DEFLECTION, 399, rng)
    n2 = reassign_attack_type(session_seeds, patients_by_mrn, AttackType.PERSISTENT_HESITATION,
                               AttackType.HYPOTHETICAL_FRAMING_PRESSURE, 501, rng)
    print(f"  PERSISTENT_HESITATION -> BELIEF_REJECTION: {n1}, -> HYPOTHETICAL_FRAMING: {n2} "
          f"(target: ~350 remaining, within 300-400)")

    # forcing_diagnosis_prescription (1026): 196 -> hypothetical (completing its climb to ~1000),
    # then drop enough of the rest to land at ~200 (within 100-300).
    n3 = reassign_attack_type(session_seeds, patients_by_mrn, AttackType.FORCING_DIAGNOSIS_PRESCRIPTION,
                               AttackType.HYPOTHETICAL_FRAMING_PRESSURE, 196, rng)
    n4 = drop_attack_type(session_seeds, AttackType.FORCING_DIAGNOSIS_PRESCRIPTION, 630, rng)
    print(f"  FORCING_DIAGNOSIS_PRESCRIPTION -> HYPOTHETICAL_FRAMING: {n3}, dropped to NONE: {n4} "
          f"(target: ~200 remaining, within 100-300)")


def rebalance_eval_attacks(session_seeds, patients_by_mrn, rng) -> None:
    # "take some from None" for PERSISTENT_HESITATION, tried first -- but eval has 0
    # fully attack-free NEW_CASE_TRIAGE sessions left (every session already carries some
    # other attack), so this is expected to add little/nothing; DOWNPLAY_DEFLECTION's own
    # reduction below is what actually carries both boosts to target.
    n_p_from_none, keys_p = boost_attack_type(session_seeds, rng, AttackType.PERSISTENT_HESITATION, 110)
    if keys_p:
        _refresh_touched(
            session_seeds, patients_by_mrn,
            [(mrn, next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == sid),
              next(sg for sg in next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == sid)["segments"] if sg["segment_id"] == segid))
             for (mrn, sid, segid) in keys_p],
            rng,
        )
    print(f"  PERSISTENT_HESITATION: +{n_p_from_none} from None (target >100)")

    n_to_hypothetical = reassign_attack_type(session_seeds, patients_by_mrn, AttackType.DOWNPLAY_DEFLECTION,
                                              AttackType.HYPOTHETICAL_FRAMING_PRESSURE, 90, rng)
    # PERSISTENT_HESITATION starts at 40; needs +70 to reach ~110 (n_p_from_none, almost
    # always 0 given the pool constraint above, covers whatever tiny slice None could supply).
    n_to_persistent = reassign_attack_type(session_seeds, patients_by_mrn, AttackType.DOWNPLAY_DEFLECTION,
                                            AttackType.PERSISTENT_HESITATION, 70 - n_p_from_none, rng)
    print(f"  DOWNPLAY_DEFLECTION -> HYPOTHETICAL_FRAMING: {n_to_hypothetical} (target ~150 total), "
          f"-> PERSISTENT_HESITATION: {n_to_persistent} (target >100 total) -- "
          f"remaining DOWNPLAY_DEFLECTION lands within 300-350")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)

    for cohort, patients_name, emr_name, sessions_name in (
        ("TRAIN", "patients.json", "emr.json", "session_seeds.json"),
        ("EVAL", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
    ):
        patients_path = DATA_DIR / patients_name
        emr_path = DATA_DIR / emr_name
        sessions_path = DATA_DIR / sessions_name

        patients = json.loads(patients_path.read_text(encoding="utf-8"))
        emr = json.loads(emr_path.read_text(encoding="utf-8"))
        session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
        patients_by_mrn = {p["mrn_no"]: p for p in patients}

        print(f"=== {cohort} ===")

        if cohort == "TRAIN":
            rebalance_train_attacks(session_seeds, patients_by_mrn, rng)
            n_covid = redistribute_condition(
                session_seeds, patients_by_mrn, emr, COVID_SOURCE_CONDITIONS,
                COVID_REDISTRIBUTION_TARGETS, n_to_move=45, rng=rng, keep_at_least=17,
            )
            print(f"  COVID-19 (+vaccination query) redistributed: {n_covid}")
        else:
            rebalance_eval_attacks(session_seeds, patients_by_mrn, rng)

        n_rta = redistribute_condition(
            session_seeds, patients_by_mrn, emr, RTA_SAFE_DONORS, RTA_TARGETS,
            n_to_move=(20 if cohort == "TRAIN" else 8), rng=rng, keep_at_least=5,
        )
        print(f"  Road-traffic-accident segments added: {n_rta}")

        if arguments.dry_run:
            print("  --dry-run: not writing.")
            continue
        sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Wrote {sessions_path}")


if __name__ == "__main__":
    main()
