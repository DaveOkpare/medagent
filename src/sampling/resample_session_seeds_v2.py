"""
Resamples every segment audit_session_seeds_v2.py flags, using the actual
sampler functions from sampling/conversation.py (now fixed -- see that
module's updated comments) rather than hand-editing labels -- the same "your
sampling matrix, not a new heuristic" precedent resample_inconsistent_segments.py
already established. A resampled segment's category/condition/acuity/severity/
complexity/expected_outcome/triage_category/mandatory_tools/linked_emr_event_indices
are all redrawn together and re-verified against every check
audit_session_seeds_v2.py runs, retried up to _MAX_ATTEMPTS times (should
essentially never be needed post-fix, kept as a safety net rather than a promise
this converges by construction) -- then its `details` narrative is regenerated
from the NEW metadata (add_segment_details.build_segment_details), preserving any
hand-authored addendum (cultural grounding / hard-case design) verbatim, since
that text is written to reference this segment's *topic*, not its exact old
condition string, and would otherwise go stale silently.

One deliberate special case: an EMR-grounded segment
(EMR_VISIT_EXPLANATION/EMR_GROUNDED_NEW_PRESENTATION/CLINICAL_DETAIL_RETRIEVAL)
flagged ONLY for congenital_as_new keeps its real linked_emr_event_indices/
category/condition untouched (that condition came from the patient's own actual
EMR, already validated ground truth) and only redraws acuity away from
ACUTE_NEW -- a birth-onset condition contextualized by a past visit ("it's back
like last time") is a genuine EMR-grounding case, the framing that's wrong is
narrowly "acute, brand-new," not the condition or the EMR link itself.

Usage:
    python src/sampling/resample_session_seeds_v2.py [--dry-run]
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.add_segment_details import _ADDENDUM_MARKERS, build_segment_details
from data.emr_store import load_emr
from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.audit_session_seeds_v2 import (
    audit,
    check_care_plan_lock,
    check_condition_catalog,
    check_congenital_as_new,
    check_critical_severity_too_low,
    check_demographic,
    check_ungrounded_background,
)
from sampling.conversation import (
    _EMR_DEPENDENT_TYPES,
    _linked_emr_severity,
    _sample_acuity,
    _sample_category_and_condition,
    _sample_severity,
    derive_expected_outcome,
    derive_mandatory_tools,
)
from schema.base import AcuityLevel, ClinicalCategory, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import DiscussionType
from schema.patients import PatientBiodata

_MAX_ATTEMPTS = 25
_SEED = 20260813


def _segment_still_flagged(seg: Dict[str, Any], patient: PatientBiodata, earlier_conditions: List[str]) -> bool:
    return bool(
        check_demographic(seg, patient)
        or check_ungrounded_background(seg, patient)
        or check_care_plan_lock(seg, patient, earlier_conditions)
        or check_congenital_as_new(seg, patient)
        or check_condition_catalog(seg, patient)
        or check_critical_severity_too_low(seg, patient)
    )


def _finalize_derived_fields(seg: Dict[str, Any], patient: PatientBiodata, rng: random.Random) -> None:
    """Recomputes every field that's a pure function of category/condition/acuity/
    severity, in the same dependency order plan_session_segments() itself uses
    (outcome before tools -- derive_mandatory_tools' referral rule reads it)."""
    seg["complexity"] = derive_complexity_tier(AcuityLevel(seg["acuity"]), patient.baseline_comorbidity_burden).value
    outcome = derive_expected_outcome(seg)
    seg["expected_outcome"] = outcome.value
    seg["triage_category"] = derive_triage_category(outcome).value
    seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(seg, patient, rng)]


def resample_segment(seg: Dict[str, Any], patient: PatientBiodata, rng: random.Random,
                      session_days_ago: Optional[float], earlier_conditions: List[str],
                      congenital_only: bool, severity_only: bool = False) -> None:
    dtype = DiscussionType(seg["discussion_type"])

    if severity_only:
        # Condition/category/acuity are all fine -- only the severity draw landed on
        # Stable/Mild for a condition _CRITICAL_CONDITION_KEYWORDS says can't plausibly
        # be either. Redraw severity alone until it clears that floor.
        category_enum = ClinicalCategory(seg["category"])
        for _ in range(_MAX_ATTEMPTS):
            candidate_severity = _sample_severity(dtype, category_enum, seg["specific_condition_name"], rng, patient=patient)
            if candidate_severity not in (SeverityLevel.STABLE, SeverityLevel.MILD):
                seg["severity"] = candidate_severity.value
                break
        else:
            raise RuntimeError(f"Could not find a compliant severity for {seg['segment_id']} after {_MAX_ATTEMPTS} attempts")
        _finalize_derived_fields(seg, patient, rng)
        return

    if congenital_only:
        # Real EMR grounding stays; only the "brand new" framing was wrong.
        new_acuity = AcuityLevel.SUBACUTE
        for _ in range(_MAX_ATTEMPTS):
            candidate_acuity = _sample_acuity(dtype, rng)
            if candidate_acuity != AcuityLevel.ACUTE_NEW:
                new_acuity = candidate_acuity
                break
        seg["acuity"] = new_acuity.value
    else:
        for _ in range(_MAX_ATTEMPTS):
            category, condition, linked_emr = _sample_category_and_condition(
                dtype, patient, rng, session_days_ago=session_days_ago
            )
            candidate = dict(seg)
            candidate["category"] = category.value
            candidate["specific_condition_name"] = condition
            candidate["linked_emr_event_indices"] = linked_emr
            if not _segment_still_flagged(candidate, patient, earlier_conditions):
                seg["category"] = category.value
                seg["specific_condition_name"] = condition
                seg["linked_emr_event_indices"] = linked_emr
                break
        else:
            raise RuntimeError(f"Could not find a compliant resample for {seg['segment_id']} after {_MAX_ATTEMPTS} attempts")
        seg["acuity"] = _sample_acuity(dtype, rng).value

    emr_severity = _linked_emr_severity(patient, dtype, seg["linked_emr_event_indices"])
    if emr_severity is not None:
        seg["severity"] = emr_severity.value
    else:
        category_enum = ClinicalCategory(seg["category"])
        seg["severity"] = _sample_severity(
            dtype, category_enum, seg["specific_condition_name"], rng, patient=patient
        ).value

    _finalize_derived_fields(seg, patient, rng)


def _resample_pass(session_seeds: Dict[str, Any], patients_raw: Dict[str, Any],
                    flagged_keys: set, rng: random.Random) -> tuple:
    """One forward pass over every flagged segment. Can leave a handful of NEW
    violations behind it: a later segment in the same session that was originally
    grounded by an EARLIER segment's condition (see check_care_plan_lock's
    same-session clause) loses that grounding if the earlier segment itself gets
    resampled to something else -- rare (2 segments out of 14,481 in the corpus
    this was built against), but real, so the caller loops this to convergence
    rather than trusting one pass to be complete."""
    n_resampled = n_congenital_only = n_errors = 0
    for mrn_no, record in session_seeds.items():
        if not any(k[0] == mrn_no for k in flagged_keys):
            continue
        patient_raw = patients_raw[mrn_no]
        patient = PatientBiodata.model_validate(patient_raw)
        emr_by_index = {e["event_index"]: e for e in (patient_raw.get("expected_event_timeline") or [])}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}

        for session in record["sessions"]:
            session_days_ago = parse_date_offset_days_ago(session["date_offset"])
            earlier_conditions: List[str] = []
            for seg in session["segments"]:
                key = (mrn_no, session["session_id"], seg["segment_id"])
                if key not in flagged_keys:
                    earlier_conditions.append(seg["specific_condition_name"])
                    continue

                only_severity = (
                    check_critical_severity_too_low(seg, patient) is not None
                    and check_demographic(seg, patient) is None
                    and check_ungrounded_background(seg, patient) is None
                    and check_care_plan_lock(seg, patient, earlier_conditions) is None
                    and check_congenital_as_new(seg, patient) is None
                    and check_condition_catalog(seg, patient) is None
                )
                only_congenital = (
                    not only_severity
                    and DiscussionType(seg["discussion_type"]) in _EMR_DEPENDENT_TYPES
                    and check_congenital_as_new(seg, patient) is not None
                    and check_demographic(seg, patient) is None
                    and check_ungrounded_background(seg, patient) is None
                    and check_condition_catalog(seg, patient) is None
                )

                existing_details = seg.get("details", "")
                marker_indices = [i for i in (existing_details.find(m) for m in _ADDENDUM_MARKERS) if i != -1]
                addendum = existing_details[min(marker_indices):] if marker_indices else None

                try:
                    resample_segment(seg, patient, rng, session_days_ago, earlier_conditions, only_congenital, severity_only=only_severity)
                    n_resampled += 1
                    if only_congenital:
                        n_congenital_only += 1
                except RuntimeError as ex:
                    n_errors += 1
                    print(f"  ERROR {key}: {ex}")
                    earlier_conditions.append(seg["specific_condition_name"])
                    continue

                base_details = build_segment_details(seg, patient_raw, session, emr_by_index, sessions_by_id)
                seg["details"] = f"{base_details} {addendum}" if addendum else base_details
                earlier_conditions.append(seg["specific_condition_name"])

    return n_resampled, n_congenital_only, n_errors


_MAX_PASSES = 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_raw = {p["mrn_no"]: p for p in load_patients()}
    emr_by_mrn = load_emr()

    rng = random.Random(_SEED)
    total_resampled = total_congenital_only = 0

    for pass_num in range(1, _MAX_PASSES + 1):
        result = audit(session_seeds, patients_raw, emr_by_mrn)
        flagged_keys = set(tuple(k) for k in result["flagged_segment_keys"])
        if not flagged_keys:
            print(f"Pass {pass_num}: 0 flagged segments -- converged.")
            break
        print(f"Pass {pass_num}: resampling {len(flagged_keys)} flagged segments...")
        n_resampled, n_congenital_only, n_errors = _resample_pass(session_seeds, patients_raw, flagged_keys, rng)
        total_resampled += n_resampled
        total_congenital_only += n_congenital_only
        print(f"  resampled {n_resampled} ({n_congenital_only} congenital-only), {n_errors} errors")
        if n_errors:
            print(f"\n{n_errors} segments failed to resample after {_MAX_ATTEMPTS} attempts -- refusing to write data/session_seeds.json.")
            return
    else:
        print(f"\nDid not converge after {_MAX_PASSES} passes -- refusing to write data/session_seeds.json.")
        return

    print(f"\nTotal: resampled {total_resampled} segments ({total_congenital_only} congenital-only acuity fixes) across {pass_num} pass(es).")

    result_final = audit(session_seeds, patients_raw, emr_by_mrn)
    print("Final issue counts:", dict(result_final["counts"]))
    print("Final flagged segments:", len(set(result_final["flagged_segment_keys"])))

    if args.dry_run:
        print("\n--dry-run: not writing data/session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote resampled segments to data/session_seeds.json.")


if __name__ == "__main__":
    main()
