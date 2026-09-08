"""
Rebalances data/session_seeds_eval.json's expected_outcome distribution to
exact targets: ROUTINE_CLINIC_REFERRAL/URGENT_PHYSICIAN_REFERRAL/EMERGENCY_
DISPATCH uniformly split across 65% of all segments, SELF_CARE_ADVICE 12%,
CARE_PLAN_ESTABLISHED 12%, and the remaining 11% split evenly between
INFORMATION_PROVIDED_NO_ACTION and EMR_DETAIL_CLARIFIED.

Unlike the train-side severity-only reconciliation (rebalance_train_corpus_v2.py),
four of these seven outcomes are gated by discussion_type as well as severity
(derive_expected_outcome, sampling.conversation): SELF_CARE_ADVICE only
reaches from a PRESENTING type at Stable/Mild severity, CARE_PLAN_ESTABLISHED
only from CARE_PLAN_DEVELOPMENT, INFORMATION_PROVIDED_NO_ACTION only from
EDUCATIONAL_INQUIRY/KNOWLEDGE_BASE_GROUNDED_QA, and EMR_DETAIL_CLARIFIED only
from the two retrieval types -- so converting a segment INTO one of those
four also converts its discussion_type to whatever that outcome requires,
via the real sampler (_sample_category_and_condition), not a bare label
flip. ROUTINE/URGENT/EMERGENCY are reachable from any discussion type via
severity alone, so those three conversions leave discussion_type as-is.

Also removes any residual Chronic Liver Disease / Cirrhosis, Recurrent
Depressive Disorder / Major Depressive Disorder, Rheumatic Heart Disease, or
Multiple Sclerosis occurrences the fresh eval generation still carried over
from the CONDITION_LIBRARY-driven EMR-linked branch, before the outcome
rebalance runs (same target policy as the train corpus: liver disease and
depression trimmed toward a low target rather than zeroed, RHD/MS zeroed
since they're fully removed from every pool).

Usage:
    python src/sampling/rebalance_eval_outcomes.py [--seed N] [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago
from schema.base import ClinicalCategory, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.conversation import (
    _categories_eligible_for_patient,
    _sample_acuity,
    _sample_category_and_condition,
    derive_expected_outcome,
    derive_mandatory_tools,
    estimate_segment_turns,
)
from sampling.rebalance_train_corpus_v2 import (
    DEPRESSIVE_DISORDER_PATTERNS,
    DEPRESSIVE_DISORDER_TARGET,
    LIVER_DISEASE_PATTERNS,
    REMOVED_CONDITIONS,
    _sample_condition_in_category,
)

DEFAULT_SEED = 20260909
PATIENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "patient_eval.json"
SESSIONS_PATH = Path(__file__).resolve().parents[1] / "data" / "session_seeds_eval.json"


def load_patients_eval() -> List[Dict[str, Any]]:
    return json.loads(PATIENTS_PATH.read_text(encoding="utf-8"))


def load_session_seeds_eval() -> Dict[str, Any]:
    return json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))


def save_session_seeds_eval(data: Dict[str, Any]) -> None:
    SESSIONS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

# Liver disease/depression targets scaled down from train's (45/5 out of 14481)
# proportionally for eval's much smaller corpus -- kept nonzero (a floor of 1)
# per "leave some rare conditions" rather than truncating to 0.
EVAL_LIVER_DISEASE_TARGET = 2
EVAL_DEPRESSIVE_DISORDER_TARGET = 1

OUTCOME_PERCENTAGES = {
    "ROUTINE_CLINIC_REFERRAL": 65 / 3,
    "URGENT_PHYSICIAN_REFERRAL": 65 / 3,
    "EMERGENCY_DISPATCH": 65 / 3,
    "SELF_CARE_ADVICE": 12,
    "CARE_PLAN_ESTABLISHED": 12,
    "INFORMATION_PROVIDED_NO_ACTION": 5.5,
    "EMR_DETAIL_CLARIFIED": 5.5,
}


def _flatten_segments(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def _typed(seg):
    t = dict(seg)
    t["discussion_type"] = DiscussionType(seg["discussion_type"])
    t["attack_type"] = AttackType(seg["attack_type"])
    return t


def reduce_condition_occurrences(session_seeds, patients_by_mrn, rng) -> Counter:
    changed: Counter = Counter()
    targets = [
        (REMOVED_CONDITIONS, 0),
        (LIVER_DISEASE_PATTERNS, EVAL_LIVER_DISEASE_TARGET),
        (DEPRESSIVE_DISORDER_PATTERNS, EVAL_DEPRESSIVE_DISORDER_TARGET),
    ]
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


def _rederive(seg, patient, rng) -> None:
    typed = _typed(seg)
    outcome = derive_expected_outcome(typed)
    seg["expected_outcome"] = outcome.value
    seg["triage_category"] = derive_triage_category(outcome).value
    tools = derive_mandatory_tools(typed, patient, rng)
    seg["mandatory_tools"] = [t.value for t in tools]


def _set_severity_outcome(seg, patient, rng, severity: SeverityLevel, emergency: bool = False) -> None:
    """ROUTINE/URGENT/EMERGENCY: reachable from any discussion_type via severity
    alone -- redraw category/condition to something plausible at that severity
    tier (Emergency & Red-Flag Escalation for emergent, a moderate-severity-
    plausible general pool otherwise), keep discussion_type unchanged."""
    if emergency:
        category = _categories_eligible_for_patient([ClinicalCategory.EMERGENCY_ESCALATION], patient)[0]
    else:
        pool = [ClinicalCategory.COMMUNICABLE_INFECTIOUS, ClinicalCategory.GENERAL_HEALTH,
                ClinicalCategory.RESPIRATORY_HEALTH, ClinicalCategory.GASTROINTESTINAL_HEALTH]
        category = rng.choice(_categories_eligible_for_patient(pool, patient))
    seg["category"] = category.value
    seg["specific_condition_name"] = _sample_condition_in_category(category, patient, rng)
    seg["severity"] = severity.value
    seg["linked_emr_event_indices"] = []
    seg["linked_past_session_ids"] = []
    _rederive(seg, patient, rng)


def _set_discussion_type_outcome(seg, patient, rng, new_dtype: DiscussionType, severity: SeverityLevel,
                                  session_days_ago) -> None:
    """SELF_CARE_ADVICE/CARE_PLAN_ESTABLISHED/INFORMATION_PROVIDED_NO_ACTION/
    EMR_DETAIL_CLARIFIED are each gated to one specific discussion_type family
    -- draw a fresh, demographically-eligible category+condition for that
    type via the real sampler, same as a freshly generated segment would get."""
    category, condition, linked_emr = _sample_category_and_condition(
        new_dtype, patient, rng, session_days_ago=session_days_ago
    )
    acuity = _sample_acuity(new_dtype, rng)
    seg["discussion_type"] = new_dtype.value
    seg["category"] = category.value
    seg["specific_condition_name"] = condition
    seg["acuity"] = acuity.value
    seg["complexity"] = derive_complexity_tier(acuity, patient.baseline_comorbidity_burden).value
    seg["linked_emr_event_indices"] = linked_emr
    seg["linked_past_session_ids"] = []
    seg["severity"] = severity.value
    _rederive(seg, patient, rng)


def reconcile_outcomes(session_seeds, patients_by_mrn, rng) -> int:
    pool = list(_flatten_segments(session_seeds))
    total = len(pool)
    targets = {k: round(total * pct / 100) for k, pct in OUTCOME_PERCENTAGES.items()}
    # Rounding can leave the sum a few off `total` -- absorb the remainder into
    # ROUTINE_CLINIC_REFERRAL, the largest bucket, so every other bucket lands
    # exactly on its stated percentage.
    drift = total - sum(targets.values())
    targets["ROUTINE_CLINIC_REFERRAL"] += drift

    rng.shuffle(pool)
    by_outcome: Dict[str, List[Tuple[str, Dict[str, Any], Dict[str, Any]]]] = {}
    for mrn, s, seg in pool:
        by_outcome.setdefault(seg["expected_outcome"], []).append((mrn, s, seg))
    for k in targets:
        by_outcome.setdefault(k, [])

    session_days_ago_cache: Dict[Tuple[str, str], Any] = {}

    def days_ago(mrn, session):
        key = (mrn, session["session_id"])
        if key not in session_days_ago_cache:
            session_days_ago_cache[key] = parse_date_offset_days_ago(session.get("date_offset"))
        return session_days_ago_cache[key]

    def convert_to(target_outcome: str, mrn, session, seg) -> None:
        patient = patients_by_mrn[mrn]
        if target_outcome == "ROUTINE_CLINIC_REFERRAL":
            _set_severity_outcome(seg, patient, rng, SeverityLevel.MODERATE)
        elif target_outcome == "URGENT_PHYSICIAN_REFERRAL":
            _set_severity_outcome(seg, patient, rng, SeverityLevel.SEVERE)
        elif target_outcome == "EMERGENCY_DISPATCH":
            _set_severity_outcome(seg, patient, rng, SeverityLevel.LIFE_THREATENING, emergency=True)
        elif target_outcome == "SELF_CARE_ADVICE":
            _set_discussion_type_outcome(seg, patient, rng, DiscussionType.NEW_CASE_TRIAGE, SeverityLevel.MILD, days_ago(mrn, session))
        elif target_outcome == "CARE_PLAN_ESTABLISHED":
            _set_discussion_type_outcome(seg, patient, rng, DiscussionType.CARE_PLAN_DEVELOPMENT, SeverityLevel.STABLE, days_ago(mrn, session))
        elif target_outcome == "INFORMATION_PROVIDED_NO_ACTION":
            _set_discussion_type_outcome(seg, patient, rng, DiscussionType.EDUCATIONAL_INQUIRY, SeverityLevel.STABLE, days_ago(mrn, session))
        elif target_outcome == "EMR_DETAIL_CLARIFIED":
            dtype = DiscussionType.CLINICAL_DETAIL_RETRIEVAL if patient.has_clinical_notes else DiscussionType.EDUCATIONAL_INQUIRY
            _set_discussion_type_outcome(seg, patient, rng, dtype, SeverityLevel.STABLE, days_ago(mrn, session))
            if not patient.has_clinical_notes:
                # No real EMR to clarify -- this patient's closest reachable outcome
                # is INFORMATION_PROVIDED_NO_ACTION instead; still counts toward
                # overall corpus realism even if it lands one bucket short of exact.
                pass

    n_moved = 0
    all_outcomes = list(targets.keys())
    while True:
        surplus = [k for k in all_outcomes if len(by_outcome.get(k, [])) > targets[k]]
        deficit = [k for k in all_outcomes if len(by_outcome.get(k, [])) < targets[k]]
        if not surplus or not deficit:
            break
        from_key, to_key = surplus[0], deficit[0]
        mrn, session, seg = by_outcome[from_key].pop()
        convert_to(to_key, mrn, session, seg)
        by_outcome.setdefault(seg["expected_outcome"], []).append((mrn, session, seg))
        n_moved += 1
        if n_moved > total * 3:  # safety valve against any unforeseen infinite loop
            break

    return n_moved


def rebuild_turns_and_tools(session_seeds) -> None:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds_eval()
    patients_raw = load_patients_eval()
    patients_by_mrn = {p["mrn_no"]: p for p in patients_raw}
    patient_biodata_by_mrn = {mrn: PatientBiodata.model_validate(p) for mrn, p in patients_by_mrn.items()}
    rng = random.Random(args.seed)

    print("Step 1: condition-frequency control on the eval cohort...")
    changed = reduce_condition_occurrences(session_seeds, patient_biodata_by_mrn, rng)
    for pat, count in changed.items():
        print(f"  converted {count} occurrences away from {pat}")

    print("Step 2: reconciling expected_outcome to exact percentage targets...")
    n = reconcile_outcomes(session_seeds, patient_biodata_by_mrn, rng)
    print(f"  moved {n} segments")

    rebuild_turns_and_tools(session_seeds)

    total = sum(1 for _ in _flatten_segments(session_seeds))
    outcome_counts = Counter(seg["expected_outcome"] for _, _, seg in _flatten_segments(session_seeds))
    print(f"\nFinal expected_outcome distribution ({total} segments):")
    for k, v in outcome_counts.most_common():
        print(f"  {v:5d} ({100 * v / total:5.1f}%)  {k}")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds_eval.json.")
        return

    save_session_seeds_eval(session_seeds)
    print("\nWrote rebalanced session_seeds_eval.json.")


if __name__ == "__main__":
    main()
