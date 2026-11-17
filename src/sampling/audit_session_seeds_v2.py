"""
Comprehensive re-audit of data/session_seeds.json against data/patients.json /
data/emr.json as the singular source of truth -- written after audit_session_seeds.py
(structural/referential checks only) and three rounds of "all clear" verdicts all
missed real, user-found problems: a 12-year-old boy given Parkinson's disease, gout,
and two separate breast-cancer-evaluation segments; a healthy 28-year-old given
hepatocellular carcinoma, cardiomyopathy, and cerebral-palsy rehabilitation with zero
supporting background; a gunshot wound resolving to self-care advice.

Root cause (see sampling/conversation.py's updated module comments): a reactive,
keyword-blocklist approach to age/sex/background plausibility can only ever catch
conditions whose *name* happens to contain a signal word the blocklist already
knows about -- "Parkinson's disease" and "Gout" carry no such word at all, so no
amount of finding-and-patching individual instances converges. This script re-checks
EVERY segment against the now-broadened rule set in sampling/conversation.py
(category_condition_demographic_issue, _condition_requires_ungrounded_background,
_CARE_PLAN_DIAGNOSIS_LOCKED_CATEGORIES, _BIRTH_ONSET_KEYWORDS), plus several checks
that were never encoded as a reusable rule anywhere:

1. demographic_issue -- age/sex plausibility (the same canonical rule the sampler
   itself now enforces at generation time).
2. ungrounded_background -- a condition that presupposes an existing diagnosis
   (ART, insulin, oral hypoglycemic agent, anticoagulant monitoring, steroid
   tapering, hepatocellular carcinoma, Kaposi sarcoma) with no support in
   patient.medical_conditions.
3. care_plan_diagnosis_lock -- a CARE_PLAN_DEVELOPMENT segment in one of the four
   diagnosis-locked categories (chronic NCD, mental/substance, palliative,
   disability/rehab) whose condition doesn't word-overlap any of the patient's
   real medical_conditions.
4. congenital_as_new -- a birth-onset/congenital condition framed as a brand-new
   presentation (NEW_CASE_TRIAGE/EMR_GROUNDED_NEW_PRESENTATION, acuity=ACUTE_NEW)
   for a patient old enough that "new" is a contradiction in terms.
5. outcome_mismatch / complexity_mismatch / triage_category_mismatch -- these three
   fields are pure, deterministic functions of already-stored fields
   (derive_expected_outcome / derive_complexity_tier / derive_triage_category); any
   disagreement means the stored value predates the current derivation logic.
6. condition_not_in_catalog -- specific_condition_name isn't in this category's
   DISEASES_PER_CLINICAL_CATEGORY list, isn't one of the patient's own
   medical_conditions, and isn't a real EMR-linked_condition/diagnosis -- only
   checked for the free-draw discussion types (EMR-linked segments legitimately
   carry a freeform clinical diagnosis with no catalog entry, per
   EncounterPlanItem.linked_condition's own docstring).
7. emr_link_invalid -- referential integrity + causality for
   linked_emr_event_indices / linked_past_session_ids (audit_session_seeds.py's
   original checks, re-run here so this script is a complete replacement rather
   than something to run alongside the old one).
8. zero_emr_severe_load -- report-only: a patient with expected_num_encounters==0
   whose session history nonetheless racks up an implausible number of
   Severe/Life-Threatening segments (the "eleven independent severe episodes,
   zero EMR history" pattern the severity-history dampening in
   sampling/conversation.py was built to reduce but not eliminate).

Fix policy: everything in (1)-(4), (6) gets RESAMPLED (not just relabeled) via
resample_session_seeds_v2.py, reusing the actual sampler functions so the
replacement is drawn under the exact same rules real generation now follows --
including a fresh severity/outcome/complexity/tools/triage_category derivation and
a cleared `details` field (the narrative text references the OLD condition by name
and would otherwise silently go stale). (5) alone is auto-corrected in place here
(recompute and overwrite -- there's exactly one correct value, no judgment call).
(7) reuses audit_session_seeds.py's existing drop-the-invalid-reference fix. (8) is
report-only -- there's no single "correct" fix, just a signal for how aggressively
to resample that patient's severe segments down.

Usage:
    python src/sampling/audit_session_seeds_v2.py [--report PATH] [--examples N]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))  # -> semantic_checks

import semantic_checks as checks

from data.emr_store import load_emr
from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.conversation import (
    _BIRTH_ONSET_KEYWORDS,
    _CARE_PLAN_DIAGNOSIS_LOCKED_CATEGORIES,
    _CARE_PLAN_SITUATIONAL_EXEMPTIONS,
    _CRITICAL_CONDITION_KEYWORDS,
    _condition_requires_ungrounded_background,
    _condition_words,
    _matches_condition_keywords,
    category_condition_demographic_issue,
    derive_expected_outcome,
)
from schema.base import (
    AcuityLevel,
    ClinicalCategory,
    ComorbidityBurden,
    DISEASES_PER_CLINICAL_CATEGORY,
    SeverityLevel,
    TriageOutcome,
    derive_complexity_tier,
    derive_triage_category,
)
from schema.conversations import DiscussionType
from schema.patients import PatientBiodata

_EMR_DEPENDENT = {
    DiscussionType.EMR_VISIT_EXPLANATION.value,
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value,
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL.value,
}
_FREE_DRAW_TYPES = {
    DiscussionType.EDUCATIONAL_INQUIRY.value,
    DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA.value,
    DiscussionType.NEW_CASE_TRIAGE.value,
    DiscussionType.ADMIN_NAVIGATION_REQUEST.value,
}
_CATEGORY_BY_VALUE = {c.value: c for c in ClinicalCategory}
_PRESENTING_TYPES = {DiscussionType.NEW_CASE_TRIAGE.value, DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value}


def check_demographic(seg: Dict[str, Any], patient: PatientBiodata) -> Optional[str]:
    return category_condition_demographic_issue(seg["category"], seg["specific_condition_name"], patient.age, patient.sex)


def check_ungrounded_background(seg: Dict[str, Any], patient: PatientBiodata) -> Optional[str]:
    if _condition_requires_ungrounded_background(seg["specific_condition_name"], patient):
        return f"'{seg['specific_condition_name']}' presupposes a diagnosis not in patient.medical_conditions {patient.medical_conditions}"
    return None


def diagnoses_the_record_codes(emr_events: List[Dict[str, Any]]) -> List[str]:
    """Every diagnosis name the chart codes, visit by visit.

    A care plan is grounded by what the record diagnoses, not only by the problem list the
    patient carries into it: a visit that coded "infertility under evaluation" or "vitamin B12
    deficiency anaemia" holds that diagnosis whether or not `medical_conditions` repeats it.

    Args:
        emr_events: The patient's visits.

    Returns:
        The coded names, in the order the visits code them.
    """
    coded: List[str] = []
    for event in emr_events:
        for entry in (event.get("metadata") or {}).get("diagnoses") or ():
            name = entry.get("name") if isinstance(entry, dict) else entry
            if name:
                coded.append(str(name))
    return coded


def check_care_plan_lock(seg: Dict[str, Any], patient: PatientBiodata, grounding: List[str]) -> Optional[str]:
    if seg["discussion_type"] != DiscussionType.CARE_PLAN_DEVELOPMENT.value:
        return None
    if seg["specific_condition_name"] in _CARE_PLAN_SITUATIONAL_EXEMPTIONS:
        return None
    category = _CATEGORY_BY_VALUE.get(seg["category"])
    if category not in _CARE_PLAN_DIAGNOSIS_LOCKED_CATEGORIES:
        return None
    cond_words = _condition_words(seg["specific_condition_name"])
    if not cond_words:
        return None
    for mc in patient.medical_conditions:
        if cond_words & _condition_words(mc):
            return None
    # Grounding is wider than the problem list. A diagnosis this same session established
    # earlier (a NEW_CASE_TRIAGE segment revealing it, then a CARE_PLAN_DEVELOPMENT segment
    # planning around it -- the shape every hand-authored pair in build_hard_eval_sessions.py
    # uses) grounds a plan, and so does one the chart itself codes at a visit.
    for earlier in grounding:
        # Two tests, because neither alone is enough. The word overlap reads a spelling the
        # corpus varies ("Bipolar disorder, type II"); `same_condition` reads a name the record
        # gives differently altogether, which is how "Gonorrhea / chlamydia" meets the
        # "gonococcal and chlamydial co-infection" its own visit codes.
        if cond_words & _condition_words(earlier) or checks.same_condition(
                seg["specific_condition_name"], earlier):
            return None
    return f"CARE_PLAN_DEVELOPMENT on diagnosis-locked category '{seg['category']}' but '{seg['specific_condition_name']}' matches nothing in {patient.medical_conditions}, in the record's own coded diagnoses, or in this session's earlier segments"


def check_congenital_as_new(seg: Dict[str, Any], patient: PatientBiodata) -> Optional[str]:
    if seg["discussion_type"] not in _PRESENTING_TYPES or seg["acuity"] != AcuityLevel.ACUTE_NEW.value:
        return None
    if patient.age <= 1.0:
        return None
    cond_lower = seg["specific_condition_name"].lower()
    if "congenital" in cond_lower or any(k in cond_lower for k in _BIRTH_ONSET_KEYWORDS):
        return f"birth-onset condition '{seg['specific_condition_name']}' framed as a brand-new presentation at age {patient.age}"
    return None


def check_derivation_mismatches(seg: Dict[str, Any], patient: PatientBiodata) -> List[str]:
    issues = []
    try:
        correct_complexity = derive_complexity_tier(AcuityLevel(seg["acuity"]), patient.baseline_comorbidity_burden).value
        if correct_complexity != seg["complexity"]:
            issues.append(f"complexity '{seg['complexity']}' should be '{correct_complexity}'")
    except ValueError:
        pass
    # Reuses the real derive_expected_outcome rather than a hand-maintained copy of its
    # rules -- a prior duplicated copy here drifted out of sync with a fix to that
    # function (the Severe-critical-condition emergency-escalation rule), causing this
    # audit to flag freshly-corrected segments as wrong.
    severity, dtype = seg["severity"], seg["discussion_type"]
    correct_outcome = derive_expected_outcome(seg).value
    if correct_outcome != seg["expected_outcome"]:
        issues.append(f"expected_outcome '{seg['expected_outcome']}' should be '{correct_outcome}' (severity={severity}, type={dtype})")
        correct_triage_cat = derive_triage_category(TriageOutcome(correct_outcome)).value
    else:
        correct_triage_cat = derive_triage_category(TriageOutcome(seg["expected_outcome"])).value
    if correct_triage_cat != seg.get("triage_category"):
        issues.append(f"triage_category '{seg.get('triage_category')}' should be '{correct_triage_cat}'")
    return issues


def check_critical_severity_too_low(seg: Dict[str, Any], patient: PatientBiodata) -> Optional[str]:
    """A condition matching _CRITICAL_CONDITION_KEYWORDS (necrotizing fasciitis, cardiac
    arrest, gunshot wound, ...) should never land on Stable/Mild severity --
    _CRITICAL_CONDITION_SEVERITY_WEIGHTS assigns those two exactly zero probability going
    forward, but this check is what catches an EXISTING segment sampled before that rule
    existed/covered this keyword (found via critical re-audit: a "Gunshot wound" segment
    at Mild severity, which then deterministically drove a SELF_CARE_ADVICE outcome --
    the fixed forward sampler prevents new instances, this catches the ones already in
    the corpus)."""
    if seg["discussion_type"] == DiscussionType.ADMIN_NAVIGATION_REQUEST.value:
        return None
    cond_lower = seg["specific_condition_name"].lower()
    if not _matches_condition_keywords(cond_lower, _CRITICAL_CONDITION_KEYWORDS):
        return None
    if seg["severity"] in (SeverityLevel.STABLE.value, SeverityLevel.MILD.value):
        return f"'{seg['specific_condition_name']}' matches a critical-condition keyword but severity is only '{seg['severity']}'"
    return None


def check_condition_catalog(seg: Dict[str, Any], patient: PatientBiodata) -> Optional[str]:
    if seg["discussion_type"] not in _FREE_DRAW_TYPES:
        return None
    category = _CATEGORY_BY_VALUE.get(seg["category"])
    if category is None:
        return f"category '{seg['category']}' is not a recognized ClinicalCategory value"
    catalog = DISEASES_PER_CLINICAL_CATEGORY.get(category, [])
    cond = seg["specific_condition_name"]
    if cond in catalog or cond in patient.medical_conditions:
        return None
    return f"'{cond}' is not in category '{seg['category']}''s catalog and not in patient.medical_conditions (discussion_type={seg['discussion_type']})"


def _emr_event_fields(event: Dict[str, Any]) -> Tuple[Any, Optional[str]]:
    meta = event.get("metadata")
    if meta:
        return meta.get("event_index"), meta.get("date_offset")
    return event.get("event_index"), event.get("planned_date_offset")


def audit(session_seeds: Dict[str, Dict[str, Any]], patients_by_mrn: Dict[str, Dict[str, Any]],
          emr_by_mrn: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    counts: Counter = Counter()
    flagged: Dict[str, List[str]] = defaultdict(list)
    flagged_segment_keys: List[Tuple[str, str, str]] = []  # (mrn, session_id, segment_id) with >=1 fixable issue
    severe_load: Dict[str, int] = defaultdict(int)

    for mrn_no, record in session_seeds.items():
        patient_raw = patients_by_mrn.get(mrn_no)
        if patient_raw is None:
            continue
        patient = PatientBiodata.model_validate(patient_raw)
        emr_events = emr_by_mrn.get(mrn_no) or []
        coded_in_the_record = diagnoses_the_record_codes(emr_events)
        valid_emr_index_dates = {}
        for e in emr_events:
            idx, offset = _emr_event_fields(e)
            if idx is not None:
                valid_emr_index_dates[idx] = parse_date_offset_days_ago(offset) if offset else None
        session_ids = {s["session_id"] for s in record["sessions"]}

        for i, session in enumerate(record["sessions"]):
            this_days_ago = parse_date_offset_days_ago(session["date_offset"])
            earlier_conditions_this_session: List[str] = []
            for seg in session["segments"]:
                loc = f"{mrn_no}::{session['session_id']}/{seg['segment_id']}"
                seg_fixable = False

                for check_fn in (check_demographic, check_ungrounded_background, check_congenital_as_new, check_condition_catalog, check_critical_severity_too_low):
                    issue = check_fn(seg, patient)
                    if issue:
                        key = check_fn.__name__.removeprefix("check_")
                        counts[key] += 1
                        flagged[mrn_no].append(f"{loc}: [{key}] {issue}")
                        seg_fixable = True
                issue = check_care_plan_lock(seg, patient,
                                             earlier_conditions_this_session + coded_in_the_record)
                if issue:
                    counts["care_plan_lock"] += 1
                    flagged[mrn_no].append(f"{loc}: [care_plan_lock] {issue}")
                    seg_fixable = True
                earlier_conditions_this_session.append(seg["specific_condition_name"])

                for issue in check_derivation_mismatches(seg, patient):
                    counts["derivation_mismatch"] += 1
                    flagged[mrn_no].append(f"{loc}: [derivation_mismatch] {issue}")
                    seg_fixable = True  # auto-corrected in place, not resampled

                for idx in seg["linked_emr_event_indices"]:
                    if idx not in valid_emr_index_dates:
                        counts["emr_link_invalid"] += 1
                        flagged[mrn_no].append(f"{loc}: [emr_link_invalid] event_index {idx} does not exist for this patient")
                        seg_fixable = True
                    else:
                        idx_days_ago = valid_emr_index_dates[idx]
                        if this_days_ago is not None and idx_days_ago is not None and idx_days_ago < this_days_ago:
                            counts["emr_link_invalid"] += 1
                            flagged[mrn_no].append(f"{loc}: [emr_link_invalid] event_index {idx} dated after this session")
                            seg_fixable = True
                for sid in seg["linked_past_session_ids"]:
                    if sid not in session_ids:
                        counts["emr_link_invalid"] += 1
                        flagged[mrn_no].append(f"{loc}: [emr_link_invalid] linked_past_session_ids '{sid}' does not exist for this patient")
                        seg_fixable = True

                if seg["severity"] in (SeverityLevel.SEVERE.value, SeverityLevel.LIFE_THREATENING.value):
                    severe_load[mrn_no] += 1

                if seg_fixable:
                    flagged_segment_keys.append((mrn_no, session["session_id"], seg["segment_id"]))

    zero_emr_high_load = {
        mrn: n for mrn, n in severe_load.items()
        if n >= 6 and not (patients_by_mrn.get(mrn, {}).get("has_clinical_notes", True))
    }

    return {
        "counts": counts,
        "flagged": flagged,
        "flagged_segment_keys": flagged_segment_keys,
        "zero_emr_high_severe_load": zero_emr_high_load,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=str, default=None)
    parser.add_argument("--examples", type=int, default=15)
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    emr_by_mrn = load_emr()

    n_segments = sum(len(s["segments"]) for r in session_seeds.values() for s in r["sessions"])
    print(f"Auditing {sum(len(r['sessions']) for r in session_seeds.values())} sessions / {n_segments} segments across {len(session_seeds)} patients...")

    result = audit(session_seeds, patients_by_mrn, emr_by_mrn)
    print("\nIssue counts:")
    for k, v in result["counts"].most_common():
        print(f"  {k}: {v}")

    n_flagged_patients = len(result["flagged"])
    n_flagged_segments = len(set(result["flagged_segment_keys"]))
    print(f"\n{n_flagged_patients}/{len(session_seeds)} patients have >=1 flagged segment.")
    print(f"{n_flagged_segments}/{n_segments} distinct segments flagged for at least one issue.")
    print(f"\nZero-EMR patients with a high severe/life-threatening segment load (>=6): {len(result['zero_emr_high_severe_load'])}")
    for mrn, n in sorted(result["zero_emr_high_severe_load"].items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {mrn}: {n} severe/life-threatening segments, 0 EMR encounters")

    if args.examples:
        print(f"\nExample flagged patients (first {args.examples}):")
        for mrn_no, issues in list(result["flagged"].items())[:args.examples]:
            print(f"  {mrn_no}:")
            for line in issues[:6]:
                print(f"    - {line}")
            if len(issues) > 6:
                print(f"    ... and {len(issues) - 6} more")

    if args.report:
        Path(args.report).write_text(json.dumps({
            "counts": dict(result["counts"]),
            "flagged": result["flagged"],
            "flagged_segment_keys": result["flagged_segment_keys"],
            "zero_emr_high_severe_load": result["zero_emr_high_severe_load"],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFull report written to {args.report}")


if __name__ == "__main__":
    main()
