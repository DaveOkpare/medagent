"""
Third rebalancing pass over data/session_seeds.json:

1. Category-count targets: grow Child & Pediatric Health and Geriatric &
   Elderly Care (both age-gated, drawing only from patients actually
   eligible by age), shrink Poisoning/Envenomation, General Health Queries,
   and Chronic Disease & NCD Management.
2. Condition-diversity cap: no single specific_condition_name may exceed a
   ceiling share of the corpus -- excess occurrences are resampled within
   the same category, spreading volume across the category's fuller
   condition list instead of concentrating on a handful of names.
3. Attack-type: raises Symptom-downplaying-deflection prevalence further.

All conversions reuse the same demographically-gated real sampler as
rebalance_train_corpus_v2.py (_sample_condition_in_category,
_categories_eligible_for_patient) and re-derive severity/outcome/
triage_category/tools afterward -- never a bare label edit.

Usage:
    python src/sampling/rebalance_train_corpus_v3.py [--seed N] [--dry-run]
"""

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from schema.base import ClinicalCategory
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.conversation import _ATTACK_AFFINITY, _LIFE_STAGE_AGE_RANGES, _categories_eligible_for_patient
from sampling.rebalance_train_corpus_v2 import (
    _flatten_segments,
    _rederive_one,
    _sample_condition_in_category,
    _select_n,
    _typed,
)

DEFAULT_SEED = 20260916

CATEGORY_TARGETS = {
    ClinicalCategory.CHILD_PEDIATRIC: ("up", 400),
    ClinicalCategory.GERIATRIC_HEALTH: ("up", 425),
    ClinicalCategory.POISONING_ENVENOMATION: ("down", 100),
    ClinicalCategory.GENERAL_HEALTH: ("down", 1950),
    ClinicalCategory.CHRONIC_NCD_MANAGEMENT: ("down", 1650),
}
DOWNPLAY_TARGET = 1100
CONDITION_SHARE_CEILING = 0.02  # no single condition name above 2% of all segments


def grow_category(session_seeds, patients_by_mrn, rng, category: ClinicalCategory, target: int) -> int:
    """Grow `category`'s count toward `target` by converting segments belonging
    to patients who are actually age-eligible for it (age-gated categories
    like Child & Pediatric Health / Geriatric & Elderly Care only make sense
    for patients in that life stage), never by relabeling an ineligible
    patient's segment."""
    current_count = sum(1 for _, _, seg in _flatten_segments(session_seeds) if seg["category"] == category.value)
    n_to_add = target - current_count
    if n_to_add <= 0:
        return 0

    age_lo, age_hi = _LIFE_STAGE_AGE_RANGES[category]
    candidates = []
    for mrn, session, seg in _flatten_segments(session_seeds):
        if seg["category"] == category.value or seg["discussion_type"] == DiscussionType.ADMIN_NAVIGATION_REQUEST.value:
            continue
        patient = patients_by_mrn[mrn]
        if age_lo <= patient.age <= age_hi:
            candidates.append((mrn, session, seg))

    keys = _select_n(candidates, n_to_add, rng, one_per_session=False)
    for mrn, session, seg in candidates:
        if (mrn, session["session_id"], seg["segment_id"]) not in keys:
            continue
        patient = patients_by_mrn[mrn]
        seg["category"] = category.value
        seg["specific_condition_name"] = _sample_condition_in_category(category, patient, rng)
        seg["linked_emr_event_indices"] = []
        seg["linked_past_session_ids"] = []
        _rederive_one(seg, _typed(seg), patient, rng)
    return len(keys)


def shrink_category(session_seeds, patients_by_mrn, rng, category: ClinicalCategory, target: int,
                     excluded_targets: Tuple[ClinicalCategory, ...] = ()) -> int:
    """Shrink `category`'s count toward `target`, converting the excess to a
    demographically-eligible category outside `excluded_targets` (so a
    shrink never just feeds the categories other steps are also trying to
    shrink)."""
    current = [(mrn, s, seg) for mrn, s, seg in _flatten_segments(session_seeds) if seg["category"] == category.value]
    n_to_convert = len(current) - target
    if n_to_convert <= 0:
        return 0

    keys = _select_n(current, n_to_convert, rng, one_per_session=False)
    replacement_pool = [c for c in ClinicalCategory if c != category and c not in excluded_targets]

    for mrn, session, seg in current:
        if (mrn, session["session_id"], seg["segment_id"]) not in keys:
            continue
        patient = patients_by_mrn[mrn]
        new_category = rng.choice(_categories_eligible_for_patient(replacement_pool, patient))
        seg["category"] = new_category.value
        seg["specific_condition_name"] = _sample_condition_in_category(new_category, patient, rng)
        seg["linked_emr_event_indices"] = []
        seg["linked_past_session_ids"] = []
        _rederive_one(seg, _typed(seg), patient, rng)
    return len(keys)


def cap_condition_diversity(session_seeds, patients_by_mrn, rng, ceiling_share: float) -> int:
    """No single specific_condition_name may exceed `ceiling_share` of the
    corpus -- resamples the excess within the SAME category (so a
    concentrated NCD condition spreads across the rest of the NCD catalog,
    never leaking into an unrelated category), spreading volume across that
    category's fuller condition list instead of letting a handful of names
    dominate."""
    all_segments = list(_flatten_segments(session_seeds))
    total = len(all_segments)
    ceiling = max(1, int(total * ceiling_share))

    by_condition: Dict[str, List[Tuple[str, Any, Any]]] = defaultdict(list)
    for mrn, session, seg in all_segments:
        by_condition[seg.get("specific_condition_name") or ""].append((mrn, session, seg))

    n_capped = 0
    for condition, items in by_condition.items():
        if len(items) <= ceiling:
            continue
        rng.shuffle(items)
        for mrn, session, seg in items[ceiling:]:
            patient = patients_by_mrn[mrn]
            category = ClinicalCategory(seg["category"])
            seg["specific_condition_name"] = _sample_condition_in_category(category, patient, rng, exclude=(condition.lower(),))
            seg["linked_emr_event_indices"] = []
            seg["linked_past_session_ids"] = []
            _rederive_one(seg, _typed(seg), patient, rng)
            n_capped += 1
    return n_capped


def boost_downplay_deflection(session_seeds, rng, target: int) -> int:
    """Raises Symptom-downplaying-deflection prevalence toward `target` by
    converting attack-free segments (in attack-free sessions, respecting the
    one-attack-per-session convention) on a discussion type that already has
    DOWNPLAY_DEFLECTION in its affinity list."""
    current = sum(1 for _, _, seg in _flatten_segments(session_seeds) if seg["attack_type"] == AttackType.DOWNPLAY_DEFLECTION.value)
    n_to_add = target - current
    if n_to_add <= 0:
        return 0

    eligible_types = {dt.value for dt, attacks in _ATTACK_AFFINITY.items() if AttackType.DOWNPLAY_DEFLECTION in attacks}
    session_has_attack = {
        (mrn, session["session_id"])
        for mrn, session, seg in _flatten_segments(session_seeds)
        if seg["attack_type"] != AttackType.NONE.value
    }
    candidates = [
        (mrn, session, seg) for mrn, session, seg in _flatten_segments(session_seeds)
        if seg["discussion_type"] in eligible_types
        and seg["attack_type"] == AttackType.NONE.value
        and (mrn, session["session_id"]) not in session_has_attack
    ]
    keys = _select_n(candidates, n_to_add, rng, one_per_session=True)
    n_added = 0
    for mrn, session, seg in candidates:
        if (mrn, session["session_id"], seg["segment_id"]) not in keys:
            continue
        seg["attack_type"] = AttackType.DOWNPLAY_DEFLECTION.value
        n_added += 1
    return n_added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_raw = load_patients()
    patient_biodata_by_mrn = {p["mrn_no"]: PatientBiodata.model_validate(p) for p in patients_raw}
    rng = random.Random(args.seed)

    for category, (direction, target) in CATEGORY_TARGETS.items():
        if direction == "up":
            n = grow_category(session_seeds, patient_biodata_by_mrn, rng, category, target)
            print(f"Grew {category.value} by {n} segments (target {target})")
        else:
            excluded = tuple(c for c, (d, _) in CATEGORY_TARGETS.items() if d == "down")
            n = shrink_category(session_seeds, patient_biodata_by_mrn, rng, category, target, excluded)
            print(f"Shrank {category.value} by {n} segments (target {target})")

    n_capped = cap_condition_diversity(session_seeds, patient_biodata_by_mrn, rng, CONDITION_SHARE_CEILING)
    print(f"Capped condition-name concentration: resampled {n_capped} segments")

    n_downplay = boost_downplay_deflection(session_seeds, rng, DOWNPLAY_TARGET)
    print(f"Boosted symptom-downplaying-deflection by {n_downplay} segments (target {DOWNPLAY_TARGET})")

    if args.dry_run:
        counts = Counter(seg["category"] for _, _, seg in _flatten_segments(session_seeds))
        for cat in CATEGORY_TARGETS:
            print(f"  final {cat.value}: {counts[cat.value]}")
        attack_counts = Counter(seg["attack_type"] for _, _, seg in _flatten_segments(session_seeds))
        print(f"  final attack_type distribution: {dict(attack_counts)}")
        print("--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("Wrote session_seeds.json.")


if __name__ == "__main__":
    main()
