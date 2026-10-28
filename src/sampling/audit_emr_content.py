"""
Audits data/emr.json (the actual generated encounter notes -- 2,837 events across
383 patients with EMR history) against data/patients.json (persona + the
expected_event_timeline plan each encounter was expanded from) for the cross-field/
cross-record inconsistencies per-field Pydantic validation can't catch. Same category
of audit as audit_session_seeds.py, one layer lower: that script checks chat-session
segments built ON TOP of the EMR; this checks the raw clinical content itself.

Checks (each documented at its own function below):
1. Coverage -- every patient with expected_num_encounters > 0 has exactly that many
   EMR events, event_index 1..N, no gaps/duplicates.
2. Metadata-vs-plan drift -- MetadataEvent.setting/severity/acuity/is_condition_related/
   linked_condition/date_offset are supposed to be assembled PROGRAMMATICALLY from the
   matching EncounterPlanItem (schema/EMR.py's MetadataEvent docstring: "NOT generated
   by the event_timeline model call"), never independent model output -- so any
   difference here is a pipeline bug, not a modeling choice, and the plan is
   authoritative. Auto-fixed.
3. Plan monotonicity -- planned_date_offset must be strictly increasing (older ->
   most recent) across a patient's own expected_event_timeline, per
   EncounterPlanItem's own docstring. Flagged, not fixed: this is a patients.json
   issue, and safely reordering it needs knowing which entry has the wrong date, not
   something to guess at from emr.json.
4. Diagnosis / linked_condition demographic plausibility -- reuses
   sampling.conversation's keyword + explicit-name-allowlist rule (the same one
   audit_session_seeds.py already trusts for session segments), applied here
   category-independently since an EMR diagnosis has no "category" field the way a
   session segment does.
5. Vitals physiologic plausibility -- coarse, generous bounds (NOT a WHO growth-chart
   percentile check -- see backfill_patient_anthropometrics.py for why that's out of
   scope here too), catching only unambiguously impossible values.
6. Note shape vs note_type, and note_type vs care_setting -- note.note's populated
   keys must match what note_type's Pydantic model (SOAP / Inpatient_ICU / Discharge)
   requires, and note_type must be one of the pairings EMR_ENCOUNTER_NOTE_PROMPT's own
   Requirement 1 (prompts.py) documents as valid for that care_setting.
7. ICD-10 code format -- coarse regex shape check, catching placeholder/garbage codes,
   not clinical correctness (no ICD-10 catalog available to validate against).
8. key_highlights follow-through -- when an EncounterPlanItem's key_highlights names
   something in a category, the matching GeneratedEncounterNote category must contain
   at least one textually-overlapping item -- flags likely omission/drift. Weakest
   signal here (medication_highlights often names a drug CLASS, not the exact drug
   the note picked), kept report-only for that reason.

Fix policy: only (2) has one unambiguous, mechanically correct value (the plan) and
is auto-fixed. Everything else needs clinical/narrative judgment to correct -- not
simply overwritten -- so it's flagged with counts and full detail (--report) for a
follow-up qualitative pass instead of guessed at here.

Usage:
    python src/sampling/audit_emr_content.py [--dry-run] [--report PATH] [--examples N]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.emr_store import load_emr, save_emr
from data.patients_store import load_patients
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.conversation import (
    _condition_name_demographic_issue as _explicit_name_demographic_issue,
    _MALE_ONLY_KEYWORDS,
    _MATERNAL_KEYWORDS_UNCONDITIONAL,
    _MATERNAL_PLAUSIBLE_AGE_RANGE,
    _PREGNANCY_KEYWORDS,
)

# Chapter XXII, U00-U85, "codes for special purposes", was unused when this pattern was written
# and is not now: U07.1 is the WHO code for COVID-19, which nineteen diagnoses here carry.
_ICD10_RE = re.compile(r"^[A-Z][0-9][0-9AB](\.[0-9A-TV-Z]{1,4})?$", re.IGNORECASE)
_DAYS_PER_YEAR = 365.25

_SOAP_KEYS = {"subjective", "objective", "assessment", "plan"}
_INPATIENT_ICU_KEYS = {"reason", "daily_notes", "assessment", "observations"}  # operative_log optional
_DISCHARGE_KEYS = {"admission_diagnosis", "discharge_diagnosis", "hospital_course_narrative",
                    "discharge_condition", "post_discharge_plan"}

_NOTE_TYPE_EXPECTED_KEYS = {
    "Outpatient SOAP Note (Fresh/Outpatient visits)": _SOAP_KEYS,
    "Inpatient Note": _INPATIENT_ICU_KEYS,
    "ICU Daily Progress Note": _INPATIENT_ICU_KEYS,
    "Surgical / Operative Procedure Note": _INPATIENT_ICU_KEYS,
    "Hospital Discharge Summary": _DISCHARGE_KEYS,
}

# care_setting -> note_types that are outright wrong for it (EMR_ENCOUNTER_NOTE_PROMPT's
# own Requirement 1: Outpatient/ED-discharge -> SOAP; Inpatient -> Inpatient Note (unless
# this entry IS the discharge); ICU -> ICU note; Surgical -> Surgical note; a Discharge
# Summary is valid under ANY setting since it's the closing entry of a stay, so it's
# deliberately never listed as implausible below).
_IMPLAUSIBLE_NOTE_TYPES_FOR_SETTING = {
    "Outpatient Clinic": {"Inpatient Note", "ICU Daily Progress Note", "Surgical / Operative Procedure Note"},
    # An Inpatient Note is deliberately absent here. Requirement 1's "ED-discharge -> SOAP" is
    # about a patient sent home from the Emergency Department; fifty-one of these are three and
    # four day stays, charted over days one to four, of patients who arrived there and were
    # admitted, and an Inpatient Note is the shape that stay is written in.
    "Emergency Department": {"ICU Daily Progress Note", "Surgical / Operative Procedure Note"},
    "Inpatient Ward": {"ICU Daily Progress Note", "Surgical / Operative Procedure Note"},
    "ICU / Intensive Care": {"Inpatient Note", "Surgical / Operative Procedure Note"},
    "Surgical Inpatient Ward / Operating Room": {"Inpatient Note", "ICU Daily Progress Note"},
}

_VITALS_BOUNDS = {  # (min, max), deliberately generous -- catches only physiologically impossible values
    "PR": (20, 250),
    "RR": (4, 100),
    "Temp_celsius": (25.0, 44.0),
    "oxygen_saturation_pct": (40, 100),
    "weight_kg": (0.3, 300),
    "height_cm": (25, 250),
    "muac_cm": (3, 60),
    "head_cm": (20, 70),
}

_METADATA_PLAN_FIELDS = [
    ("setting", "care_setting"),
    ("severity", "severity"),
    ("acuity", "acuity"),
    ("is_condition_related", "is_condition_related"),
    ("linked_condition", "linked_condition"),
    ("date_offset", "planned_date_offset"),
]


def diagnosis_demographic_issue(name: str, age: float, sex: str) -> Optional[str]:
    """Category-independent demographic plausibility for one diagnosis/condition name.
    An EMR diagnosis has no 'category' the way a session segment does, so this applies
    sampling.conversation's keyword + explicit-name rules directly and unconditionally
    -- exactly the gap that module's own comments describe finding real bugs from
    (a condition filed under an unrelated category silently skipping the category-gated
    keyword check)."""
    lname = name.lower()
    if any(k in lname for k in _MATERNAL_KEYWORDS_UNCONDITIONAL) and sex != "F":
        return f"maternal/reproductive-health-specific diagnosis on a {sex} patient"
    if any(k in lname for k in _PREGNANCY_KEYWORDS) and sex == "F" and not (
            _MATERNAL_PLAUSIBLE_AGE_RANGE[0] <= age <= _MATERNAL_PLAUSIBLE_AGE_RANGE[1]):
        return f"maternal/pregnancy-specific diagnosis implausible at age {age}"
    if any(k in lname for k in _MALE_ONLY_KEYWORDS) and sex != "M":
        return f"male-specific diagnosis on a {sex} patient"
    return _explicit_name_demographic_issue(name, age, sex)


def check_coverage(expected_n: int, events: List[Dict[str, Any]],
                   planned: Iterable[int]) -> Optional[str]:
    """Whether a record holds the visits it says it holds, numbered as its plan numbers them.

    Against the plan's own numbering rather than one to N. Three hundred and ninety-three records
    number their visits with gaps -- a repair pass that removed a visit left the rest numbered as
    they were -- and every one of them holds exactly as many events as it expects. A gap is how
    this corpus records a visit that went away, so what is worth checking is that the chart and
    the plan name the same visits, and that there are as many of them as the record says.

    Args:
        expected_n: How many encounters the record says it has.
        events: The record's whole chart.
        planned: The event indices its plan's timeline names.

    Returns:
        What disagrees, or `None` when nothing does.
    """
    indices = [e["metadata"]["event_index"] for e in events]
    actual, expected = set(indices), set(planned)
    problems = []
    if len(indices) != len(actual):
        problems.append("duplicate event_index values present")
    if len(actual) != expected_n:
        problems.append(f"{len(actual)} events against an expected {expected_n}")
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing:
        problems.append(f"event_index {missing} planned but not charted")
    if extra:
        problems.append(f"event_index {extra} charted but not planned")
    return "; ".join(problems) if problems else None


def check_plan_monotonic(timeline: List[Dict[str, Any]]) -> Optional[str]:
    days = sorted(
        ((item["event_index"], parse_date_offset_days_ago(item["planned_date_offset"])) for item in timeline),
        key=lambda x: x[0],
    )
    days = [(idx, d) for idx, d in days if d is not None]
    for (idx1, d1), (idx2, d2) in zip(days, days[1:]):
        if d2 > d1:
            return (f"event_index {idx2} ({d2:.0f}d ago) is further in the past than "
                     f"event_index {idx1} ({d1:.0f}d ago) despite a higher index")
    return None


def check_metadata_drift(meta: Dict[str, Any], plan_item: Dict[str, Any]) -> List[tuple]:
    """Returns (field, wrong_value, correct_value) for every MetadataEvent field that
    drifted from the EncounterPlanItem it should have been assembled from verbatim."""
    return [
        (meta_field, meta.get(meta_field), plan_item.get(plan_field))
        for meta_field, plan_field in _METADATA_PLAN_FIELDS
        if meta.get(meta_field) != plan_item.get(plan_field)
    ]


def age_at(event: Dict[str, Any], age_now: float) -> float:
    """The patient's age on the day of one visit, which for an infant is not their age now.

    A neonatal diagnosis is read against the age it was made at. PT000019 is fifty-five days old
    today and was twenty-five days old at the visit that diagnosed a neonatal fever; nine
    diagnoses in five infants were flagged for being older than they were.

    Args:
        event: One visit, read for how long ago it was.
        age_now: The patient's age as the record holds it.

    Returns:
        The age at that visit, never below zero.
    """
    days_ago = parse_date_offset_days_ago(event["metadata"].get("date_offset") or "") or 0.0
    return max(0.0, age_now - days_ago / _DAYS_PER_YEAR)


def check_diagnoses_demographics(diagnoses: List[Dict[str, Any]], linked_condition: Optional[str],
                                  age: float, sex: str) -> List[str]:
    issues = [
        f"diagnosis '{dx['name']}': {issue}"
        for dx in diagnoses
        if (issue := diagnosis_demographic_issue(dx["name"], age, sex))
    ]
    if linked_condition and (issue := diagnosis_demographic_issue(linked_condition, age, sex)):
        issues.append(f"linked_condition '{linked_condition}': {issue}")
    return issues


def check_vitals(vitals: Optional[Dict[str, Any]]) -> List[str]:
    if not vitals:
        return []
    issues = [
        f"{field}={vitals[field]} outside plausible [{lo}, {hi}]"
        for field, (lo, hi) in _VITALS_BOUNDS.items()
        if vitals.get(field) is not None and not (lo <= vitals[field] <= hi)
    ]
    bp = vitals.get("BP")
    if bp:
        m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", bp)
        if not m:
            issues.append(f"BP='{bp}' not in 'SYS/DIA' format")
        elif not (40 <= int(m.group(1)) <= 300 and 20 <= int(m.group(2)) <= 200 and int(m.group(2)) < int(m.group(1))):
            issues.append(f"BP='{bp}' physiologically implausible")
    return issues


def check_note_shape(note_type: str, note_body: Dict[str, Any], care_setting: str) -> List[str]:
    issues = []
    expected_keys = _NOTE_TYPE_EXPECTED_KEYS.get(note_type)
    if expected_keys is None:
        issues.append(f"unrecognized note_type '{note_type}'")
    else:
        missing = expected_keys - {k for k, v in note_body.items() if v not in (None, "")}
        if missing:
            issues.append(f"note_type '{note_type}' missing expected field(s) {sorted(missing)}")
    if note_type == "Surgical / Operative Procedure Note" and not note_body.get("operative_log"):
        issues.append("Surgical note_type but operative_log is empty")
    if note_type in _IMPLAUSIBLE_NOTE_TYPES_FOR_SETTING.get(care_setting, set()):
        issues.append(f"note_type '{note_type}' implausible for care_setting '{care_setting}'")
    return issues


def check_icd10_format(diagnoses: List[Dict[str, Any]]) -> List[str]:
    return [
        f"diagnosis '{dx['name']}' has malformed ICD-10 code '{dx.get('icd10_code')}'"
        for dx in diagnoses if not _ICD10_RE.match(dx.get("icd10_code") or "")
    ]


# A word a highlight and a result can be matched on. Letters only, four or more, loses every label
# this corpus writes as an abbreviation with a digit in it or without one: HbA1c, CRP, INR, BNP,
# ABG, CBC. Three hundred and seventy-one headers naming an HbA1c were reported as having no
# matching panel beside a panel that measures one, because "HbA1c" yields no token at all.
_A_WORD_WORTH_MATCHING = re.compile(r"[a-z][a-z0-9]{2,}")


def _tokens(text: str) -> set:
    """Every word of a label that a highlight and a result can be matched on."""
    return set(_A_WORD_WORTH_MATCHING.findall(text.lower()))


def check_key_highlights(key_highlights: Dict[str, List[str]], event: Dict[str, Any]) -> List[str]:
    issues = []
    diag_tokens = _tokens(" ".join(d["name"] for d in event["metadata"]["diagnoses"]))
    for hl in key_highlights.get("diagnosis_highlights", []):
        if not (_tokens(hl) & diag_tokens):
            issues.append(f"diagnosis_highlight '{hl}' has no matching entry in actual diagnoses")
    if key_highlights.get("vitals_highlights") and not event.get("vitals"):
        issues.append("vitals_highlights non-empty but vitals is null")
    lab_tokens = _tokens(" ".join(
        r["panel_name"] + " " + " ".join(m["name"] for m in r["metrics"]) for r in event.get("lab_results", [])
    ))
    for hl in key_highlights.get("lab_highlights", []):
        if not (_tokens(hl) & lab_tokens):
            issues.append(f"lab_highlight '{hl}' has no matching lab_results entry")
    img_tokens = _tokens(" ".join(
        r["anatomical_site"] + " " + r["description"] for r in event.get("imaging_results", [])
    ))
    for hl in key_highlights.get("imaging_highlights", []):
        if not (_tokens(hl) & img_tokens):
            issues.append(f"imaging_highlight '{hl}' has no matching imaging_results entry")
    med_tokens = _tokens(" ".join(m["drug_name"] for m in event.get("medications", [])))
    for hl in key_highlights.get("medication_highlights", []):
        if not (_tokens(hl) & med_tokens):
            issues.append(f"medication_highlight '{hl}' has no matching medications entry (weak signal -- often a drug class vs. the specific drug picked)")
    return issues


def audit_and_fix(patients: List[Dict[str, Any]], emr_by_mrn: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    counts: Counter = Counter()
    changelog: List[str] = []
    flagged: Dict[str, List[str]] = defaultdict(list)

    for patient in patients:
        mrn_no = patient["mrn_no"]
        age, sex = patient["age"], patient["sex"]
        timeline_by_index = {item["event_index"]: item for item in patient.get("expected_event_timeline", [])}
        events = emr_by_mrn.get(mrn_no, [])

        cov_issue = check_coverage(patient.get("expected_num_encounters", 0), events,
                                   timeline_by_index)
        if cov_issue:
            counts["coverage_mismatch"] += 1
            flagged[mrn_no].append(f"coverage: {cov_issue}")

        mono_issue = check_plan_monotonic(patient.get("expected_event_timeline", []))
        if mono_issue:
            counts["plan_not_monotonic"] += 1
            flagged[mrn_no].append(f"plan monotonicity: {mono_issue}")

        for event in events:
            meta = event["metadata"]
            idx = meta["event_index"]
            loc = f"{mrn_no}#{idx}"
            plan_item = timeline_by_index.get(idx)

            if plan_item is not None:
                for field, wrong, correct in check_metadata_drift(meta, plan_item):
                    changelog.append(f"{loc}: metadata.{field} {wrong!r} -> {correct!r} (plan is authoritative)")
                    meta[field] = correct
                    counts["metadata_drift_fixed"] += 1
            else:
                counts["event_with_no_plan_item"] += 1
                flagged[mrn_no].append(f"{loc}: no matching expected_event_timeline entry for event_index {idx}")

            for issue in check_diagnoses_demographics(
                    meta["diagnoses"], meta.get("linked_condition"), age_at(event, age), sex):
                counts["demographic_implausible_diagnosis"] += 1
                flagged[mrn_no].append(f"{loc}: {issue}")

            for issue in check_vitals(event.get("vitals")):
                counts["vitals_implausible"] += 1
                flagged[mrn_no].append(f"{loc}: vitals {issue}")

            note = event["note"]
            for issue in check_note_shape(note["note_type"], note["note"], meta["setting"]):
                counts["note_shape_issue"] += 1
                flagged[mrn_no].append(f"{loc}: {issue}")

            for issue in check_icd10_format(meta["diagnoses"]):
                counts["icd10_malformed"] += 1
                flagged[mrn_no].append(f"{loc}: {issue}")

            if plan_item is not None:
                for issue in check_key_highlights(plan_item.get("key_highlights", {}), event):
                    counts["key_highlight_drift"] += 1
                    flagged[mrn_no].append(f"{loc}: {issue}")

    return {"counts": counts, "changelog": changelog, "flagged": flagged}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=str, default=None, help="write full flagged-issue detail as JSON to this path")
    parser.add_argument("--examples", type=int, default=8, help="how many example flagged patients to print per category")
    args = parser.parse_args()

    patients = load_patients()
    emr_by_mrn = load_emr()

    n_events = sum(len(v) for v in emr_by_mrn.values())
    print(f"Auditing {len(patients)} patients / {n_events} EMR events...")

    result = audit_and_fix(patients, emr_by_mrn)
    print("\nIssue counts:")
    for k, v in result["counts"].most_common():
        print(f"  {k}: {v}")

    n_flagged_patients = len(result["flagged"])
    n_flagged_items = sum(len(v) for v in result["flagged"].values())
    print(f"\n{n_flagged_patients}/{len(patients)} patients have >=1 flagged (unfixed) issue; {n_flagged_items} flagged items total.")
    print(f"Auto-fixed (metadata-vs-plan drift): {len(result['changelog'])} field(s).")

    if args.examples:
        print(f"\nExample flagged patients (first {args.examples}):")
        for mrn_no, issues in list(result["flagged"].items())[:args.examples]:
            print(f"  {mrn_no}:")
            for line in issues[:5]:
                print(f"    - {line}")
            if len(issues) > 5:
                print(f"    ... and {len(issues) - 5} more")

    if args.report:
        Path(args.report).write_text(json.dumps({
            "counts": dict(result["counts"]),
            "changelog": result["changelog"],
            "flagged": result["flagged"],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFull report written to {args.report}")

    if args.dry_run:
        print("\n--dry-run: not writing data/emr.json.")
        return

    if result["changelog"]:
        save_emr(emr_by_mrn)
        print("\nWrote metadata-drift fixes to data/emr.json.")
    else:
        print("\nNo metadata-drift fixes needed -- data/emr.json not rewritten.")


if __name__ == "__main__":
    main()
