"""
Grows eval's most under-represented categories -- Health Education, Myths &
Traditional Medicine Interactions (84 segments), Child & Pediatric Health (14),
and Geriatric & Elderly Care (3), out of 1816 eval segments total -- per
explicit request to increase chat-segment volume in these areas beyond the
"at least one occurrence" guarantee ensure_belief_coverage_v2.py already gives.

Two different mechanisms, chosen per category based on what the data actually
supports:

1. Health Education/Myths: reuses redistribute_condition() (rebalance_corpus_v4.py)
   against the same safe, demographically-flexible donor conditions used
   throughout this corpus's rebalancing passes (Tension-Type Headache, Acute
   Gastroenteritis) -- no category is demographically gated here, so any
   eval segment on those conditions is a fair donor.

2. Child & Pediatric Health: RECLASSIFIES existing segments rather than
   converting them. A pediatric-age patient's segment on "Kwashiorkor,"
   "Vitamin D deficiency / rickets," "Severe Acute Malnutrition (SAM)," etc.
   is already substantively a child-health topic -- it was only ever filed
   under Nutrition, Lifestyle & Wellness because that's where the malnutrition
   catalog entries live. Changing just `category` (condition name, severity,
   discussion_type, and therefore expected_outcome/complexity/mandatory_tools
   all stay exactly as sampled) is a correction, not a topic swap.

3. Geriatric & Elderly Care: the same reclassification opportunity barely
   exists here -- inspection found only a handful of segments whose condition
   name is unambiguously elderly-specific by itself, and they're already
   correctly filed. Growth here instead uses the same safe-donor conversion
   as (1), restricted to geriatric-age (55+) patients so
   category_condition_demographic_issue's age gate is satisfiable, and is
   correspondingly the smallest of the three -- the data honestly doesn't
   support a bigger boost here without touching genuinely distinct clinical
   content (e.g. this patient's own Chronic Kidney Disease or Diabetic
   Ketoacidosis segments), which was intentionally left alone.

Usage:
    python src/sampling/grow_eval_underrepresented_categories.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import ClinicalCategory
from sampling.add_segment_details import build_segment_details
from sampling.rebalance_corpus_v4 import redistribute_condition
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260914

SAFE_GENERIC_DONORS = ["Tension-Type Headache", "Acute Gastroenteritis"]

# Belief-catalog targets not already saturated by ensure_belief_coverage_v2.py's
# one-per-topic guarantee -- picking randomly among these spreads the extra
# volume rather than stacking it all onto a single myth.
HEALTH_BELIEF_TARGETS: List[tuple] = [
    ("Myth: malaria is caused by eating oily/fatty food or getting rained on", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Preference for herbal concoctions (e.g. 'agbo') as first-line treatment for malaria or typhoid instead of formal care", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Belief that antibiotics cure viral illnesses (colds/flu)", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Belief that an injection is always more effective than the equivalent tablets", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Belief that a course of medicine can stop once the main symptom has resolved", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Belief that traditional bone-setting is preferable to a hospital cast for a fracture", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Belief that a persistent, unexplained illness reflects ancestral displeasure or a curse", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Belief that HIV medication can be paused once the patient feels healthy again", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
]

# Pediatric-age patients' segments whose condition name is already, by itself,
# a child-health topic -- just filed under a generic Nutrition/Gastro category.
PEDIATRIC_RECLASSIFY_CONDITIONS = frozenset({
    "Malnutrition risk assessment in a child",
    "Scurvy (Vitamin C deficiency)",
    "Vitamin D deficiency / rickets",
    "Severe Acute Malnutrition (SAM)",
    "Moderate Acute Malnutrition (MAM)",
    "Kwashiorkor",
    "Marasmus",
    "Vitamin A deficiency (night blindness)",
})

GERIATRIC_TARGETS: List[tuple] = [
    ("Polypharmacy review", ClinicalCategory.GERIATRIC_HEALTH),
    ("Falls risk assessment in the elderly", ClinicalCategory.GERIATRIC_HEALTH),
    ("Age-related frailty", ClinicalCategory.GERIATRIC_HEALTH),
    ("Urinary incontinence in the elderly", ClinicalCategory.GERIATRIC_HEALTH),
    ("Presbycusis (age-related hearing loss)", ClinicalCategory.GERIATRIC_HEALTH),
    ("Caregiver burnout support", ClinicalCategory.GERIATRIC_HEALTH),
    ("End-of-life care planning", ClinicalCategory.GERIATRIC_HEALTH),
    ("Osteoporosis and fracture prevention", ClinicalCategory.GERIATRIC_HEALTH),
]


def reclassify_pediatric_segments(
    session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]],
) -> int:
    """Re-files pediatric-age patients' malnutrition/deficiency segments under
    Child & Pediatric Health instead of Nutrition, Lifestyle & Wellness.

    Args:
        session_seeds: Eval session-seed store, mutated in place.
        patients_by_mrn: Eval biodata store, keyed by MRN.

    Returns:
        Number of segments reclassified.
    """
    reclassified = 0
    touched_sessions = set()
    for mrn, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn)
        if patient is None or not (0 <= patient["age"] <= 14):
            continue
        for session in record["sessions"]:
            for seg in session["segments"]:
                if (
                    seg["specific_condition_name"] not in PEDIATRIC_RECLASSIFY_CONDITIONS
                    or seg["category"] == ClinicalCategory.CHILD_PEDIATRIC.value
                ):
                    continue
                seg["category"] = ClinicalCategory.CHILD_PEDIATRIC.value
                emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
                sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
                seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
                reclassified += 1
                touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)
    return reclassified


def main() -> None:
    """Grow eval's health-belief, pediatric, and geriatric segment counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)

    patients_path = DATA_DIR / "patient_eval.json"
    emr_path = DATA_DIR / "emr_eval.json"
    sessions_path = DATA_DIR / "session_seeds_eval.json"

    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}

    # Geriatric conversion runs first: it draws from the same scarce donor pool
    # as the belief boost below, but only ~11 of those candidates are even
    # demographically eligible (55+), so spending them first (before the
    # larger, unrestricted belief pass can claim them) is the only way to get
    # any geriatric growth at all out of this donor pool.
    n_geri = redistribute_condition(
        session_seeds, patients_by_mrn, emr, SAFE_GENERIC_DONORS, GERIATRIC_TARGETS,
        n_to_move=999, rng=rng, keep_at_least=0,
    )
    print(f"  Geriatric & Elderly Care: +{n_geri} segments.")

    n_belief = redistribute_condition(
        session_seeds, patients_by_mrn, emr, SAFE_GENERIC_DONORS, HEALTH_BELIEF_TARGETS,
        n_to_move=40, rng=rng, keep_at_least=10,
    )
    print(f"  Health Education/Myths: +{n_belief} segments.")

    n_peds = reclassify_pediatric_segments(session_seeds, patients_by_mrn)
    print(f"  Child & Pediatric Health: +{n_peds} segments (reclassified, no topic change).")

    if arguments.dry_run:
        print("  --dry-run: not writing.")
        return
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {sessions_path}")


if __name__ == "__main__":
    main()
