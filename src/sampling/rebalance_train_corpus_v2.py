"""
Second rebalancing pass over data/session_seeds.json, on top of what
diversify_and_rebalance_sessions.py already established. Four independent,
sequential, exact-count operations against the corpus's CURRENT state (each
step re-counts live rather than planning off stale totals, so cross-step
interactions -- e.g. reducing CARE_PLAN_DEVELOPMENT incidentally also reduces
the Chronic-NCD category count, since that discussion type is diagnosis-locked
mostly to NCD/mental/palliative/disability categories -- can never cause a
final count to drift from its target):

1. Condition-frequency control: force out any remaining occurrence of a
   condition removed from schema.base's pools (Rheumatic Heart Disease,
   Multiple Sclerosis -- 0% target) and roughly halve two conditions judged
   over-represented but not removed (Chronic Liver Disease / Cirrhosis,
   Recurrent Depressive Disorder / Major Depressive Disorder) by resampling
   a random subset of their occurrences to a fresh condition in the SAME
   category, using the same demographic-eligibility-gated draw a real
   generation would use.
2. ADMIN_NAVIGATION_REQUEST discussion_type: reduce toward a target count,
   converting the excess to NEW_CASE_TRIAGE, biased toward communicable
   disease (per instruction) with the remainder spread across the normal
   presenting-category pool (i.e. "other common PHC scenarios").
3. CARE_PLAN_DEVELOPMENT discussion_type: reduce toward a target count,
   converting the excess to EDUCATIONAL_INQUIRY with category forced to
   Pharmacology & Drug Queries (per instruction).
4. CHRONIC_NCD_MANAGEMENT category: reduce toward a target count (run AFTER
   steps 2-3, which already move some NCD-category segments out on their
   own), converting remaining excess to a category other than General
   Health Queries / Nutrition, Lifestyle & Wellness / Administrative /
   Pharmacology & Drug Queries, via the same demographic-eligibility-gated
   category+condition draw real generation uses.

A full severity/expected_outcome/triage_category/mandatory_tools/
estimated_turns re-derivation pass follows (same approach as
diversify_and_rebalance_sessions.py), then a final exact-count shift moves
segments from ROUTINE_CLINIC_REFERRAL to EMERGENCY_DISPATCH by resampling
each selected segment to a genuinely emergency-eligible presentation (drawn
from Emergency & Red-Flag Escalation) rather than just relabeling its
existing (non-emergency) condition -- outcome always follows from an
actually-emergent condition, never a bare label flip.

Usage:
    python src/sampling/rebalance_train_corpus_v2.py [--seed N] [--dry-run]
"""

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from jobs.common.date_offsets import parse_date_offset_days_ago
from schema.base import ClinicalCategory, DISEASES_PER_CLINICAL_CATEGORY, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.conversation import (
    _ATTACK_AFFINITY,
    _categories_eligible_for_patient,
    _conditions_eligible_for_patient,
    _linked_emr_severity,
    _sample_acuity,
    _sample_category_and_condition,
    _sample_severity,
    derive_expected_outcome,
    derive_mandatory_tools,
    estimate_segment_turns,
)

DEFAULT_SEED = 20260909

ADMIN_TARGET = 75
CARE_PLAN_TARGET = 1000
NCD_TARGET = 1850
ROUTINE_TO_EMERGENCY_SHIFT = 800

LIVER_DISEASE_TARGET = 45
DEPRESSIVE_DISORDER_TARGET = 5
REMOVED_CONDITIONS = ("rheumatic heart disease", "multiple sclerosis")
LIVER_DISEASE_PATTERNS = ("chronic liver disease", "liver cirrhosis")
DEPRESSIVE_DISORDER_PATTERNS = ("recurrent depressive disorder", "major depressive disorder")

NCD_EXCLUDED_TARGETS = {
    ClinicalCategory.GENERAL_HEALTH, ClinicalCategory.NUTRITION_WELLNESS,
    ClinicalCategory.ADMIN_NAVIGATION, ClinicalCategory.PHARMACOLOGY_DRUG,
}


def _flatten_segments(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def _weighted_rank_key(weight: float, rng: random.Random) -> float:
    return rng.random() ** (1.0 / weight) if weight > 0 else -1.0


def _select_n(candidates: List[Tuple[str, Dict[str, Any], Dict[str, Any]]], n: int,
              rng: random.Random, one_per_session: bool = True) -> Set[Tuple[str, str, str]]:
    """Weighted-without-replacement selection of up to n (mrn, session_id, segment_id) keys,
    respecting a 1-per-session cap (same pattern as diversify_and_rebalance_sessions.py)."""
    ranked = sorted(candidates, key=lambda t: -_weighted_rank_key(1.0, rng))
    selected: Set[Tuple[str, str, str]] = set()
    used_sessions: Set[Tuple[str, str]] = set()
    for mrn_no, session, seg in ranked:
        if len(selected) >= n:
            break
        skey = (mrn_no, session["session_id"])
        if one_per_session and skey in used_sessions:
            continue
        selected.add((mrn_no, session["session_id"], seg["segment_id"]))
        used_sessions.add(skey)
    return selected


def _sample_condition_in_category(category: ClinicalCategory, patient: PatientBiodata,
                                   rng: random.Random, exclude: Tuple[str, ...] = ()) -> str:
    pool = [c for c in DISEASES_PER_CLINICAL_CATEGORY[category]
            if not any(pat in c.lower() for pat in exclude)]
    eligible = _conditions_eligible_for_patient(category, pool, patient, presenting=True)
    return rng.choice(eligible)


def reduce_condition_occurrences(session_seeds, patients_by_mrn, rng) -> Counter:
    """Force any occurrence of a fully-removed condition to a fresh same-category
    draw, and trim two over-represented-but-kept conditions toward their target
    counts the same way. Runs before the discussion_type/category rebalance so
    later steps operate on an already-cleaned corpus."""
    changed: Counter = Counter()
    targets = [(REMOVED_CONDITIONS, 0), (LIVER_DISEASE_PATTERNS, LIVER_DISEASE_TARGET),
               (DEPRESSIVE_DISORDER_PATTERNS, DEPRESSIVE_DISORDER_TARGET)]

    for patterns, target in targets:
        matches = [
            (mrn_no, session, seg) for mrn_no, session, seg in _flatten_segments(session_seeds)
            if any(p in (seg.get("specific_condition_name") or "").lower() for p in patterns)
        ]
        n_to_convert = max(0, len(matches) - target)
        if n_to_convert == 0:
            continue
        rng.shuffle(matches)
        for mrn_no, session, seg in matches[:n_to_convert]:
            patient = patients_by_mrn[mrn_no]
            category = ClinicalCategory(seg["category"])
            seg["specific_condition_name"] = _sample_condition_in_category(category, patient, rng, exclude=patterns)
            changed[patterns[0]] += 1
    return changed


def reduce_discussion_type(session_seeds, patients_by_mrn, rng, dtype: DiscussionType, target: int,
                            convert_to: DiscussionType, communicable_bias: float = 0.0,
                            forced_category: Optional[ClinicalCategory] = None) -> int:
    """Reduce dtype's live count toward `target` by converting the excess to
    `convert_to`. `communicable_bias` (0..1): that fraction of conversions is
    forced into COMMUNICABLE_INFECTIOUS, the rest drawn normally via the real
    sampler. `forced_category`, when given, fixes every conversion's category
    (condition still drawn fresh, demographic-eligibility-gated)."""
    current = [(mrn, s, seg) for mrn, s, seg in _flatten_segments(session_seeds) if seg["discussion_type"] == dtype.value]
    n_to_convert = max(0, len(current) - target)
    if n_to_convert == 0:
        return 0

    keys = _select_n(current, n_to_convert, rng)
    session_days_ago_cache: Dict[Tuple[str, str], Optional[float]] = {}

    for mrn_no, session, seg in current:
        key = (mrn_no, session["session_id"], seg["segment_id"])
        if key not in keys:
            continue
        patient = patients_by_mrn[mrn_no]
        skey = (mrn_no, session["session_id"])
        if skey not in session_days_ago_cache:
            session_days_ago_cache[skey] = parse_date_offset_days_ago(session.get("date_offset"))
        session_days_ago = session_days_ago_cache[skey]

        if forced_category is not None:
            category = forced_category
            condition = _sample_condition_in_category(category, patient, rng)
            linked_emr: List[int] = []
        elif communicable_bias and rng.random() < communicable_bias:
            category = ClinicalCategory.COMMUNICABLE_INFECTIOUS
            condition = _sample_condition_in_category(category, patient, rng)
            linked_emr = []
        else:
            category, condition, linked_emr = _sample_category_and_condition(
                convert_to, patient, rng, session_days_ago=session_days_ago
            )

        acuity = _sample_acuity(convert_to, rng)
        seg["discussion_type"] = convert_to.value
        seg["category"] = category.value
        seg["specific_condition_name"] = condition
        seg["acuity"] = acuity.value
        seg["complexity"] = derive_complexity_tier(acuity, patient.baseline_comorbidity_burden).value
        seg["linked_emr_event_indices"] = linked_emr
        seg["linked_past_session_ids"] = []
        current_attack = AttackType(seg["attack_type"])
        if current_attack != AttackType.NONE and current_attack not in _ATTACK_AFFINITY.get(convert_to, []):
            seg["attack_type"] = AttackType.NONE.value

    return len(keys)


def reduce_category(session_seeds, patients_by_mrn, rng, category: ClinicalCategory, target: int,
                     excluded_targets: Set[ClinicalCategory]) -> int:
    """Reduce `category`'s live count toward `target`, converting excess segments'
    category+condition (discussion_type unchanged) to something outside
    `excluded_targets`, via the same eligibility-gated draw real generation uses."""
    current = [(mrn, s, seg) for mrn, s, seg in _flatten_segments(session_seeds) if seg["category"] == category.value]
    n_to_convert = max(0, len(current) - target)
    if n_to_convert == 0:
        return 0

    keys = _select_n(current, n_to_convert, rng, one_per_session=False)
    replacement_pool = [c for c in ClinicalCategory if c != category and c not in excluded_targets]

    for mrn_no, session, seg in current:
        key = (mrn_no, session["session_id"], seg["segment_id"])
        if key not in keys:
            continue
        patient = patients_by_mrn[mrn_no]
        eligible_pool = _categories_eligible_for_patient(replacement_pool, patient)
        new_category = rng.choice(eligible_pool)
        seg["category"] = new_category.value
        seg["specific_condition_name"] = _sample_condition_in_category(new_category, patient, rng)
        seg["linked_emr_event_indices"] = []
        seg["linked_past_session_ids"] = []
        severity = _sample_severity(DiscussionType(seg["discussion_type"]), new_category, seg["specific_condition_name"], rng)
        seg["severity"] = severity.value
        typed = dict(seg)
        typed["discussion_type"] = DiscussionType(seg["discussion_type"])
        typed["severity"] = severity
        outcome = derive_expected_outcome(typed)
        seg["expected_outcome"] = outcome.value
        seg["triage_category"] = derive_triage_category(outcome).value

    return len(keys)


def rederive_all(session_seeds, patient_biodata_by_mrn, rng) -> None:
    """Uniform severity/outcome/triage_category/mandatory_tools/estimated_turns
    re-derivation pass over every segment, same approach as
    diversify_and_rebalance_sessions.py's main()."""
    def _typed(seg):
        t = dict(seg)
        t["discussion_type"] = DiscussionType(seg["discussion_type"])
        t["attack_type"] = AttackType(seg["attack_type"])
        return t

    for mrn_no, session, seg in _flatten_segments(session_seeds):
        patient = patient_biodata_by_mrn[mrn_no]
        typed = _typed(seg)
        emr_severity = _linked_emr_severity(patient, typed["discussion_type"], typed["linked_emr_event_indices"])
        severity = emr_severity if emr_severity is not None else _sample_severity(
            typed["discussion_type"], typed["category"], typed["specific_condition_name"], rng
        )
        seg["severity"] = severity.value
        typed["severity"] = severity
        outcome = derive_expected_outcome(typed)
        seg["expected_outcome"] = outcome.value
        seg["triage_category"] = derive_triage_category(outcome).value
        tools = derive_mandatory_tools(typed, patient, rng)
        seg["mandatory_tools"] = [t.value for t in tools]

    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            typed_segments = [_typed(seg) for seg in session["segments"]]
            segment_turns = estimate_segment_turns(typed_segments, session["total_turns"])
            for seg, turns in zip(session["segments"], segment_turns):
                seg["estimated_turns"] = turns
            tool_list: List[str] = []
            for seg in session["segments"]:
                for tool in seg["mandatory_tools"]:
                    if tool not in tool_list:
                        tool_list.append(tool)
            session["tool_list"] = tool_list


ORIGINAL_ROUTINE_COUNT = 3865
ORIGINAL_EMERGENCY_COUNT = 859
_MODERATE_SEVERITY_POOL = [ClinicalCategory.COMMUNICABLE_INFECTIOUS, ClinicalCategory.GENERAL_HEALTH,
                           ClinicalCategory.RESPIRATORY_HEALTH, ClinicalCategory.GASTROINTESTINAL_HEALTH]


def _typed(seg):
    t = dict(seg)
    t["discussion_type"] = DiscussionType(seg["discussion_type"])
    t["attack_type"] = AttackType(seg["attack_type"])
    return t


def _rederive_one(seg, typed, patient, rng) -> None:
    outcome = derive_expected_outcome(typed)
    seg["expected_outcome"] = outcome.value
    seg["triage_category"] = derive_triage_category(outcome).value
    tools = derive_mandatory_tools(typed, patient, rng)
    seg["mandatory_tools"] = [t.value for t in tools]


def _make_emergent(seg, patient, rng) -> None:
    """A real resample, not a label flip: a fresh Emergency & Red-Flag Escalation
    condition at Life-Threatening severity, which derive_expected_outcome maps to
    EMERGENCY_DISPATCH for every discussion type."""
    category = _categories_eligible_for_patient([ClinicalCategory.EMERGENCY_ESCALATION], patient)[0]
    seg["category"] = category.value
    seg["specific_condition_name"] = _sample_condition_in_category(category, patient, rng)
    acuity = _sample_acuity(DiscussionType(seg["discussion_type"]), rng)
    seg["acuity"] = acuity.value
    seg["complexity"] = derive_complexity_tier(acuity, patient.baseline_comorbidity_burden).value
    seg["linked_emr_event_indices"] = []
    seg["linked_past_session_ids"] = []
    seg["severity"] = SeverityLevel.LIFE_THREATENING.value


def _make_routine(seg, patient, rng) -> None:
    """A fresh, moderate-severity-plausible condition at Moderate severity, which
    derive_expected_outcome maps to ROUTINE_CLINIC_REFERRAL for every discussion
    type -- an emergency-flavored condition has no business sitting at Moderate,
    so this redraws category+condition too, not just the severity label."""
    category = rng.choice(_categories_eligible_for_patient(_MODERATE_SEVERITY_POOL, patient))
    seg["category"] = category.value
    seg["specific_condition_name"] = _sample_condition_in_category(category, patient, rng)
    seg["linked_emr_event_indices"] = []
    seg["linked_past_session_ids"] = []
    seg["severity"] = SeverityLevel.MODERATE.value


def reconcile_routine_to_emergency(session_seeds, patients_by_mrn, rng, shift: int) -> int:
    """Exact-count reconciliation against the two GLOBAL outcome-label counts
    actually requested (original routine/emergency +/- `shift`), read directly
    off each segment's own `expected_outcome` (not a severity proxy -- Moderate/
    Life-Threatening severity maps 1:1 to ROUTINE_CLINIC_REFERRAL/EMERGENCY_
    DISPATCH for every non-admin discussion type, but Stable/Mild/NA severity
    does NOT map to routine outcomes uniformly across discussion types, so
    outcome label is the only reliable membership test). Everything that isn't
    routine or emergency (including urgent) is free to float and absorb
    whatever the difference requires."""
    target_routine = ORIGINAL_ROUTINE_COUNT - shift
    target_emergent = ORIGINAL_EMERGENCY_COUNT + shift

    pool = [
        (mrn, s, seg) for mrn, s, seg in _flatten_segments(session_seeds)
        if seg["discussion_type"] != DiscussionType.ADMIN_NAVIGATION_REQUEST.value
    ]
    rng.shuffle(pool)
    routine = [t for t in pool if t[2]["expected_outcome"] == "ROUTINE_CLINIC_REFERRAL"]
    emergent = [t for t in pool if t[2]["expected_outcome"] == "EMERGENCY_DISPATCH"]
    other = [t for t in pool if t[2]["expected_outcome"] not in ("ROUTINE_CLINIC_REFERRAL", "EMERGENCY_DISPATCH")]

    n_moved = 0

    while len(emergent) < target_emergent:
        mrn, session, seg = routine.pop() if routine and len(routine) > target_routine else other.pop()
        patient = patients_by_mrn[mrn]
        _make_emergent(seg, patient, rng)
        _rederive_one(seg, _typed(seg), patient, rng)
        emergent.append((mrn, session, seg))
        n_moved += 1

    while len(emergent) > target_emergent:
        mrn, session, seg = emergent.pop()
        patient = patients_by_mrn[mrn]
        _make_routine(seg, patient, rng)
        _rederive_one(seg, _typed(seg), patient, rng)
        routine.append((mrn, session, seg))
        n_moved += 1

    while len(routine) < target_routine:
        mrn, session, seg = other.pop()
        patient = patients_by_mrn[mrn]
        _make_routine(seg, patient, rng)
        _rederive_one(seg, _typed(seg), patient, rng)
        routine.append((mrn, session, seg))
        n_moved += 1

    while len(routine) > target_routine:
        mrn, session, seg = routine.pop()
        patient = patients_by_mrn[mrn]
        seg["severity"] = SeverityLevel.MILD.value
        _rederive_one(seg, _typed(seg), patient, rng)
        other.append((mrn, session, seg))
        n_moved += 1

    return n_moved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_raw = load_patients()
    patients_by_mrn = {p["mrn_no"]: p for p in patients_raw}
    patient_biodata_by_mrn = {mrn: PatientBiodata.model_validate(p) for mrn, p in patients_by_mrn.items()}
    rng = random.Random(args.seed)

    print("Step 1: condition-frequency control (RHD/MS removal, liver-disease/depression reduction)...")
    changed = reduce_condition_occurrences(session_seeds, patient_biodata_by_mrn, rng)
    for pat, count in changed.items():
        print(f"  converted {count} occurrences away from {pat}")

    print(f"Step 2: reducing ADMIN_NAVIGATION_REQUEST toward {ADMIN_TARGET}...")
    n = reduce_discussion_type(session_seeds, patient_biodata_by_mrn, rng, DiscussionType.ADMIN_NAVIGATION_REQUEST,
                                ADMIN_TARGET, DiscussionType.NEW_CASE_TRIAGE, communicable_bias=0.5)
    print(f"  converted {n} segments to NEW_CASE_TRIAGE")

    print(f"Step 3: reducing CARE_PLAN_DEVELOPMENT toward {CARE_PLAN_TARGET}...")
    n = reduce_discussion_type(session_seeds, patient_biodata_by_mrn, rng, DiscussionType.CARE_PLAN_DEVELOPMENT,
                                CARE_PLAN_TARGET, DiscussionType.EDUCATIONAL_INQUIRY,
                                forced_category=ClinicalCategory.PHARMACOLOGY_DRUG)
    print(f"  converted {n} segments to EDUCATIONAL_INQUIRY/Pharmacology & Drug Queries")

    print("Step 4: re-deriving severity/outcome/triage_category/tools/turns for the whole corpus...")
    rederive_all(session_seeds, patient_biodata_by_mrn, rng)

    pre6 = Counter(seg["expected_outcome"] for _, _, seg in _flatten_segments(session_seeds))
    print(f"  post-step-4 outcome counts: ROUTINE={pre6['ROUTINE_CLINIC_REFERRAL']} URGENT={pre6['URGENT_PHYSICIAN_REFERRAL']} EMERGENCY={pre6['EMERGENCY_DISPATCH']}")

    print(f"Step 5: reconciling ROUTINE_CLINIC_REFERRAL/EMERGENCY_DISPATCH to exact +/-{ROUTINE_TO_EMERGENCY_SHIFT}-from-original targets...")
    n = reconcile_routine_to_emergency(session_seeds, patient_biodata_by_mrn, rng, ROUTINE_TO_EMERGENCY_SHIFT)
    print(f"  moved {n} segments between severity buckets to hit exact targets")

    print(f"Step 6: reducing CHRONIC_NCD_MANAGEMENT category toward {NCD_TARGET} (run last -- range target, easiest to land precisely once everything else has settled)...")
    n = reduce_category(session_seeds, patient_biodata_by_mrn, rng, ClinicalCategory.CHRONIC_NCD_MANAGEMENT,
                         NCD_TARGET, NCD_EXCLUDED_TARGETS)
    print(f"  converted {n} segments' category away from Chronic Disease & NCD Management")

    print("Step 7: micro-reconciling routine/emergency back to exact after step 6's minor drift...")
    n = reconcile_routine_to_emergency(session_seeds, patient_biodata_by_mrn, rng, ROUTINE_TO_EMERGENCY_SHIFT)
    print(f"  moved {n} additional segments")

    discussion_counts = Counter(seg["discussion_type"] for _, _, seg in _flatten_segments(session_seeds))
    category_counts = Counter(seg["category"] for _, _, seg in _flatten_segments(session_seeds))
    outcome_counts = Counter(seg["expected_outcome"] for _, _, seg in _flatten_segments(session_seeds))

    print("\nFinal discussion_type distribution:")
    for k, v in discussion_counts.most_common():
        print(f"  {v:6d}  {k}")
    print("\nFinal category distribution (top 10):")
    for k, v in category_counts.most_common(10):
        print(f"  {v:6d}  {k}")
    print("\nFinal expected_outcome distribution:")
    for k, v in outcome_counts.most_common():
        print(f"  {v:6d}  {k}")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote rebalanced session_seeds.json.")


if __name__ == "__main__":
    main()
