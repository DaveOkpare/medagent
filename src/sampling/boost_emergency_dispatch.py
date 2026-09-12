"""
Raises EMERGENCY_DISPATCH from 1,783 toward >= 2,000 in train, drawn from
URGENT_PHYSICIAN_REFERRAL (per explicit instruction) -- selects Severe-
severity presenting segments (NEW_CASE_TRIAGE / EMR_GROUNDED_NEW_PRESENTATION
only, never an educational/steady-state-framed one) whose condition is
either already Emergency/Poisoning-category or a real decompensation risk
(chronic heart failure, COPD, pneumonia, asthma, cirrhosis, sickle cell
crisis, kidney injury, sepsis...), bumps severity to Life-Threatening, and
re-derives every dependent field. `details` gets a short addendum framing
the acute deterioration so the narrative matches the new severity.

Usage:
    python src/sampling/boost_emergency_dispatch.py [--target 2000] [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import SeverityLevel, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260913
PRESENTING_TYPES = {
    DiscussionType.NEW_CASE_TRIAGE.value,
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value,
}
DECOMPENSATION_KEYWORDS = (
    "heart failure", "copd", "chronic obstructive", "pneumonia", "asthma", "cirrhosis",
    "sickle cell crisis", "sickle cell disease", "severe malaria", "dehydration", "sepsis",
    "kidney injury", "decompensat", "hepatic encephalopathy", "variceal", "respiratory distress",
    "malaria", "intestinal obstruction", "atrial fibrillation", "diabetic",
)


def _eligible(seg: Dict[str, Any]) -> bool:
    if seg["expected_outcome"] != "URGENT_PHYSICIAN_REFERRAL" or seg["severity"] != "Severe":
        return False
    if seg["discussion_type"] not in PRESENTING_TYPES:
        return False
    name = seg["specific_condition_name"].lower()
    if name.startswith(("myth:", "belief that", "misconception")):
        return False
    if seg["category"] in ("Emergency & Red-Flag Escalation", "Poisoning, Envenomation & Environmental Exposure"):
        return True
    return any(k in name for k in DECOMPENSATION_KEYWORDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rng = random.Random(DEFAULT_SEED)

    sessions_path = DATA_DIR / "session_seeds.json"
    patients_path = DATA_DIR / "patients.json"
    emr_path = DATA_DIR / "emr.json"
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in json.loads(patients_path.read_text(encoding="utf-8"))}
    emr = json.loads(emr_path.read_text(encoding="utf-8"))

    current = sum(1 for rec in session_seeds.values() for s in rec["sessions"] for seg in s["segments"]
                  if seg["expected_outcome"] == "EMERGENCY_DISPATCH")
    n_needed = max(0, args.target - current)
    print(f"Current EMERGENCY_DISPATCH: {current}; need +{n_needed} to reach {args.target}.")

    candidates = [(mrn, s, seg) for mrn, rec in session_seeds.items() for s in rec["sessions"]
                  for seg in s["segments"] if _eligible(seg)]
    rng.shuffle(candidates)
    candidates = candidates[:n_needed]

    touched_sessions = set()
    for mrn, session, seg in candidates:
        patient = patients_by_mrn[mrn]
        seg["severity"] = SeverityLevel.LIFE_THREATENING.value
        seg["expected_outcome"] = derive_expected_outcome(seg).value
        seg["triage_category"] = derive_triage_category(derive_expected_outcome(seg)).value

        patient_biodata = PatientBiodata.model_validate(patient)
        segment_for_derivation = dict(seg)
        segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
        segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
        segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
        seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]

        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in session_seeds[mrn]["sessions"]}
        seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id) + (
            " This presentation has acutely worsened to a life-threatening degree since it was first "
            "planned -- portray it as more severe/unstable than a routine urgent case, warranting "
            "immediate emergency dispatch, not just a same-day clinic referral."
        )
        touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    new_total = current + len(candidates)
    print(f"Bumped {len(candidates)} segments to EMERGENCY_DISPATCH (Life-Threatening) -- new total: {new_total}.")
    if args.dry_run:
        print("--dry-run: not writing.")
        return
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {sessions_path}")


if __name__ == "__main__":
    main()
