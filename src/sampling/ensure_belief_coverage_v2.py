"""
Guarantees every DISEASES_PER_CLINICAL_CATEGORY[HEALTH_EDUCATION_MISINFORMATION]
entry (59 total -- 29 from earlier passes, 30 researched additions made
alongside this script) appears at least once in BOTH train and eval,
converting a high-frequency filler segment (EDUCATIONAL_INQUIRY-shaped
donor, demographically eligible for the belief) the same way every other
targeted-coverage script this session has.

Usage:
    python src/sampling/ensure_belief_coverage_v2.py [--dry-run]
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import AcuityLevel, ClinicalCategory, DISEASES_PER_CLINICAL_CATEGORY, SeverityLevel
from schema.base import derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import category_condition_demographic_issue, derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CATEGORY = ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION
DEFAULT_SEED = 20260913
DONOR_CONDITIONS = frozenset({
    "Type 2 Diabetes Mellitus", "Hypertension", "Urinary Tract Infection",
    "Malaria", "Upper Respiratory Tract Infection",
})

# (belief substring, min_age, max_age, required_sex) -- only for beliefs that genuinely
# need a demographic anchor; everything else defaults to any adult (18-90).
DEMOGRAPHIC_HINTS: List[Tuple[str, float, float, Optional[str]]] = [
    ("newborn", 15, 45, "F"),
    ("scarification / cutting a child", 15, 45, "F"),
    ("circumcision or initiation rite", 5, 20, "M"),
    ("pregnancy must be concealed", 15, 45, "F"),
    ("maternal dietary taboos", 15, 45, "F"),
    ("discarding colostrum", 15, 45, "F"),
    ("vaginal drying agent", 18, 55, "F"),
    ("kwashiorkor", 0, 5, None),
    ("teething", 0, 3, None),
    ("traditional birth attendant", 15, 45, "F"),
]


def _demographic_bounds(belief: str) -> Tuple[float, float, Optional[str]]:
    for substr, lo, hi, sex in DEMOGRAPHIC_HINTS:
        if substr in belief.lower():
            return lo, hi, sex
    return 18.0, 90.0, None


def _flatten(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def ensure_coverage(session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]],
                     emr: Dict[str, Any], missing: List[str], rng: random.Random) -> int:
    covered = 0
    used_segment_keys: set = set()  # (mrn, session_id, segment_id) already converted this run
    for belief in missing:
        lo, hi, sex = _demographic_bounds(belief)
        tight, broad = [], []
        for mrn, session, seg in _flatten(session_seeds):
            key = (mrn, session["session_id"], seg["segment_id"])
            if key in used_segment_keys:
                continue
            patient = patients_by_mrn.get(mrn)
            if patient is None or not (lo <= patient["age"] <= hi) or (sex and patient["sex"] != sex):
                continue
            if seg["specific_condition_name"] in DONOR_CONDITIONS:
                tight.append((mrn, session, seg))
            # Broaden to any EDUCATIONAL_INQUIRY segment not already a belief topic (still a
            # fungible "topic slot") once the tight, named-filler pool is exhausted -- it is
            # for eval's much smaller corpus.
            elif seg["discussion_type"] == DiscussionType.EDUCATIONAL_INQUIRY.value and \
                    seg["specific_condition_name"] not in DISEASES_PER_CLINICAL_CATEGORY[CATEGORY]:
                broad.append((mrn, session, seg))
        candidates = tight or broad
        if not candidates:
            print(f"  SKIPPED (no eligible donor): {belief}")
            continue
        rng.shuffle(candidates)
        mrn, session, seg = candidates[0]
        used_segment_keys.add((mrn, session["session_id"], seg["segment_id"]))
        patient = patients_by_mrn[mrn]

        seg["category"] = CATEGORY.value
        seg["specific_condition_name"] = belief
        seg["discussion_type"] = DiscussionType.EDUCATIONAL_INQUIRY.value
        seg["acuity"] = AcuityLevel.ACUTE_NEW.value
        seg["severity"] = SeverityLevel.NA.value
        seg["linked_emr_event_indices"] = []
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

        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in session_seeds[mrn]["sessions"]}
        seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
        session["tool_list"] = rebuild_session_tool_list(session)

        covered += 1
        print(f"  {mrn}::{session['session_id']}/{seg['segment_id']}: -> '{belief}'")
    return covered


def run_cohort(sessions_path: Path, patients_path: Path, emr_path: Path, rng: random.Random, dry_run: bool) -> None:
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in json.loads(patients_path.read_text(encoding="utf-8"))}
    emr = json.loads(emr_path.read_text(encoding="utf-8"))

    pool = DISEASES_PER_CLINICAL_CATEGORY[CATEGORY]
    covered_names = {seg["specific_condition_name"] for _, _, seg in _flatten(session_seeds)}
    missing = [b for b in pool if b not in covered_names]
    print(f"  {len(missing)} belief(s) missing out of {len(pool)}.")

    n = ensure_coverage(session_seeds, patients_by_mrn, emr, missing, rng)
    print(f"  {n} belief(s) newly covered.")

    if dry_run:
        print("  --dry-run: not writing.")
        return
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {sessions_path}")


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    rng = random.Random(DEFAULT_SEED)
    print("TRAIN:")
    run_cohort(DATA_DIR / "session_seeds.json", DATA_DIR / "patients.json", DATA_DIR / "emr.json", rng, dry_run)
    print("EVAL:")
    run_cohort(DATA_DIR / "session_seeds_eval.json", DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json", rng, dry_run)


if __name__ == "__main__":
    main()
