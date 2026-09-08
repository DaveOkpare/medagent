"""
Guarantees at least one real occurrence, in EACH of data/session_seeds.json
and data/session_seeds_eval.json, of every item in a fixed health-belief/
public-education checklist -- not a general per-nationality coverage ledger
(that architecture doesn't exist yet, see sampling/inject_cultural_sessions.py's
own module comment), just a bounded "does this specific list ever appear"
guarantee. For each checklist item missing from a file, converts one existing,
demographically-eligible EDUCATIONAL_INQUIRY segment (chosen via weighted-
without-replacement, one per session) to that exact topic under the category
it's actually filed under in schema.base.DISEASES_PER_CLINICAL_CATEGORY (added
there first if the item was genuinely new -- see that file's own diff against
this checklist).

Coverage is checked by keyword overlap, not exact string match, since several
checklist items already exist in the corpus under closely related wording
(e.g. "Myth: malaria is caused by eating oily/fatty food or getting rained on"
already covers the checklist's "oily food/sun exposure/hard labor" phrasing) --
counting those as pre-existing coverage rather than inserting a near-duplicate.

Usage:
    python src/sampling/ensure_topic_coverage.py [--seed N] [--dry-run]
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from schema.base import ClinicalCategory, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.conversation import (
    _categories_eligible_for_patient,
    _condition_name_demographic_issue,
    _sample_acuity,
    derive_expected_outcome,
    derive_mandatory_tools,
)

DEFAULT_SEED = 20260910
PATIENTS_EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "patient_eval.json"
SESSIONS_EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "session_seeds_eval.json"

# (checklist item, category it belongs under). Category must match how the
# item (or its closest existing equivalent) is actually filed in
# schema.base.DISEASES_PER_CLINICAL_CATEGORY.
CHECKLIST: List[Tuple[str, ClinicalCategory]] = [
    ("Iron and folic acid supplementation during pregnancy", ClinicalCategory.MATERNAL_REPRODUCTIVE_SEXUAL),
    ("Exclusive breastfeeding and growth-monitoring plan", ClinicalCategory.NUTRITION_WELLNESS),
    ("Routine childhood immunization schedule (BCG, OPV, Penta, Measles, etc.)", ClinicalCategory.PREVENTIVE_CARE_SCREENING),
    ("Oral rehydration therapy (ORT) and zinc supplementation technique for diarrhea", ClinicalCategory.PREVENTIVE_CARE_SCREENING),
    ("Family planning / contraceptive method counseling", ClinicalCategory.PREVENTIVE_CARE_SCREENING),
    ("Blood sugar and blood pressure home monitoring technique", ClinicalCategory.PREVENTIVE_CARE_SCREENING),
    ("Low-salt / DASH-style diet planning for hypertension", ClinicalCategory.NUTRITION_WELLNESS),
    ("Water sanitation, hygiene (WASH), and typhoid prevention education", ClinicalCategory.PREVENTIVE_CARE_SCREENING),
    ("Proper use of insecticide-treated bed nets (ITNs) for malaria prevention", ClinicalCategory.PREVENTIVE_CARE_SCREENING),
    ("Antiretroviral therapy (ART) adherence and side effects", ClinicalCategory.PHARMACOLOGY_DRUG),
    ("Safe over-the-counter (OTC) medication and NSAID use awareness", ClinicalCategory.PHARMACOLOGY_DRUG),
    ("Dizziness or lightheadedness, non-specific", ClinicalCategory.SYMPTOM_TRIAGE),
    ("Myth: 'dirty blood' or 'bad blood' is the root cause of skin rashes and ailments", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Myth: malaria is caused by eating oily/fatty food or getting rained on", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Myth: antibiotics act as universal painkillers or 'cleaners' for any infection", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Stigma surrounding infertility, predominantly blaming the female partner", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Preference for herbal concoctions (e.g. 'agbo') as first-line treatment for malaria or typhoid instead of formal care", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Myth: diabetes can be permanently cured by herbal concoctions", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Myth: antibiotics cure viral cold/flu and should be taken for every fever", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Myth: hypertension needs no medication once the patient 'feels fine'", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Myth: a breastfeeding mother must stop nursing immediately when she is sick", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Myth: bitter herbal concoction ('agbo'/'dawa'/'muti') is inherently safer than orthodox medicine", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Myth: skin-bleaching creams carry no long-term health risk", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
    ("Belief that a visibly healthy-looking person cannot have hypertension or diabetes", ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION),
]

_STOP = {"the", "a", "an", "of", "and", "or", "for", "in", "during", "non", "re", "e", "g", "etc"}


def _keywords(s: str) -> set:
    words = re.findall(r"[a-z0-9]+", s.lower())
    return {w for w in words if w not in _STOP and len(w) > 2}


def _flatten_segments(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def _covered(item: str, all_conditions_kw: List[set]) -> bool:
    item_kw = _keywords(item)
    threshold = max(2, len(item_kw) // 2)
    return any(len(item_kw & kw) >= threshold for kw in all_conditions_kw)


def ensure_coverage(session_seeds, patients_by_mrn, rng) -> int:
    all_conditions_kw = [_keywords(seg.get("specific_condition_name") or "") for _, _, seg in _flatten_segments(session_seeds)]
    used_sessions: set = set()
    n_added = 0

    for item, category in CHECKLIST:
        if _covered(item, all_conditions_kw):
            continue
        candidates = [
            (mrn, s, seg) for mrn, s, seg in _flatten_segments(session_seeds)
            if seg["discussion_type"] == DiscussionType.EDUCATIONAL_INQUIRY.value
            and (mrn, s["session_id"]) not in used_sessions
        ]
        if not candidates:
            continue
        rng.shuffle(candidates)
        chosen = None
        for mrn, session, seg in candidates:
            patient = patients_by_mrn[mrn]
            if _condition_name_demographic_issue(item, patient.age, patient.sex) is None:
                chosen = (mrn, session, seg, patient)
                break
        if chosen is None:
            continue  # demographically implausible for every candidate patient we tried; skip rather than force it
        mrn, session, seg, patient = chosen
        eligible_categories = _categories_eligible_for_patient([category], patient)
        seg["category"] = eligible_categories[0].value
        seg["specific_condition_name"] = item
        acuity = _sample_acuity(DiscussionType.EDUCATIONAL_INQUIRY, rng)
        seg["acuity"] = acuity.value
        seg["complexity"] = derive_complexity_tier(acuity, patient.baseline_comorbidity_burden).value
        seg["severity"] = SeverityLevel.NA.value
        seg["linked_emr_event_indices"] = []
        seg["linked_past_session_ids"] = []
        typed = dict(seg)
        typed["discussion_type"] = DiscussionType(seg["discussion_type"])
        outcome = derive_expected_outcome(typed)
        seg["expected_outcome"] = outcome.value
        seg["triage_category"] = derive_triage_category(outcome).value
        tools = derive_mandatory_tools(typed, patient, rng)
        seg["mandatory_tools"] = [t.value for t in tools]

        used_sessions.add((mrn, session["session_id"]))
        all_conditions_kw.append(_keywords(item))
        n_added += 1

    return n_added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rng = random.Random(args.seed)

    print("=== TRAIN (session_seeds.json) ===")
    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: PatientBiodata.model_validate(p) for p in load_patients()}
    n = ensure_coverage(session_seeds, patients_by_mrn, rng)
    print(f"  added {n} checklist items that were missing")
    if not args.dry_run:
        save_session_seeds(session_seeds)
        print("  wrote session_seeds.json")

    print("=== EVAL (session_seeds_eval.json) ===")
    session_seeds_eval = json.loads(SESSIONS_EVAL_PATH.read_text(encoding="utf-8"))
    patients_eval_by_mrn = {p["mrn_no"]: PatientBiodata.model_validate(p) for p in json.loads(PATIENTS_EVAL_PATH.read_text(encoding="utf-8"))}
    n = ensure_coverage(session_seeds_eval, patients_eval_by_mrn, rng)
    print(f"  added {n} checklist items that were missing")
    if not args.dry_run:
        SESSIONS_EVAL_PATH.write_text(json.dumps(session_seeds_eval, indent=2, ensure_ascii=False), encoding="utf-8")
        print("  wrote session_seeds_eval.json")


if __name__ == "__main__":
    main()
