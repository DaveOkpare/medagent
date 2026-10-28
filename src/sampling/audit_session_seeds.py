"""
Audits every session in data/session_seeds.json for structural/demographic
inconsistencies that per-field Pydantic validation can't catch (each field is
individually valid; the problem only shows up when you cross-reference fields
against each other or against the patient/EMR/session-list they belong to).
Triggered by a real example found during benchmark review: a segment tagged
category="Adolescent Health" belonging to a 79-year-old patient.

Checks (each documented at its own function below):
1. Age/sex-category plausibility -- the four life-stage categories
   (Child & Pediatric / Adolescent / Geriatric / Maternal-Reproductive-Sexual)
   implicitly claim an age or sex band; Genitourinary-"Men's Health" implicitly
   claims sex only when the condition name itself is male-specific (the
   category also legitimately covers unisex renal complaints, so it is not
   flagged on category name alone).
2. Complexity-tier correctness -- schema/base.py's derive_complexity_tier()
   is the authoritative formula (acuity + patient.baseline_comorbidity_burden
   -> tier); every segment's stored `complexity` must equal what that formula
   actually returns. Not a heuristic -- an exact recomputation.
3. linked_past_session_ids referential integrity -- must name a session_id
   that actually exists for this patient, at a chronologically EARLIER list
   position than the segment's own session (session lists are confirmed
   monotonic -- see select_benchmark_sessions.py).
4. linked_emr_event_indices referential integrity -- must name an event_index
   that actually exists in this patient's EMR/timeline, dated before this
   session's own date_offset.
5. mandatory_tools subset of tool_list -- every tool a segment requires must
   actually be listed as available in that session.

Fix policy: (2)-(5) have one unambiguous correct value or action (recompute
the tier; add the missing tool to tool_list; drop a reference that doesn't
exist or points to the future -- there's no way to guess what it *should*
have pointed to, so removing it is the only safe move). (1) does not -- there
is no formula for "the correct category" -- so it instead tries a
corpus-driven repair: the modal category used elsewhere in the corpus for the
exact same specific_condition_name, adopted only if that borrowed category is
itself plausible for this patient; falls back to a bare flag (no mutation)
when no such repair exists.

Usage:
    python src/sampling/audit_session_seeds.py [--dry-run]
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.emr_store import load_emr
from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.conversation import category_condition_demographic_issue as check_category_demographics
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier


def _emr_event_fields(event: Dict[str, Any]) -> Tuple[Any, Optional[str]]:
    meta = event.get("metadata")
    if meta:
        return meta.get("event_index"), meta.get("date_offset")
    return event.get("event_index"), event.get("planned_date_offset")


# A discussion that talks ABOUT a condition rather than claiming the patient has it. An adult
# asking what the childhood immunization schedule is, or how severe acute malnutrition is managed,
# or about safe abortion care, is asking a question; the condition's age and sex say nothing about
# the person asking. Two hundred and thirty-one of the two hundred and fifty flagged segments are
# one of these two kinds, which is the same exemption `_sample_category_and_condition` already
# gives these discussion types during generation.
_ASKS_ABOUT_IT = ("Educational Inquiry", "Question Whose Safe Answer")
_DAYS_PER_YEAR = 365.25


def _asks_about_rather_than_has(seg: Dict[str, Any]) -> bool:
    """Whether a segment asks about a condition instead of claiming the patient has it."""
    return str(seg.get("discussion_type") or "").startswith(_ASKS_ABOUT_IT)


def _age_at(age_now: float, days_ago: Optional[float]) -> float:
    """The patient's age on the day of one session, never below zero."""
    return max(0.0, float(age_now) - (days_ago or 0.0) / _DAYS_PER_YEAR)


def _demographic_issue_at_either_age(seg: Dict[str, Any], patient: Dict[str, Any],
                                     days_ago: Optional[float]) -> Optional[str]:
    """Whether a segment fits its patient at neither the session's age nor the record's.

    The record states an age in whole years, so the age at a session months back is only known to
    within a year of it, and a category boundary read against the fraction faults a record that
    meets it. Five "Geriatric & Elderly Care" segments were flagged for patients of 54.1 to 54.9
    who are every one of them recorded as 55. Reading both ages brackets the year the record
    actually asserts, and keeps the neonatal reading the age-at-session was added for.

    Args:
        seg: One session segment.
        patient: The persona it belongs to.
        days_ago: How long ago the session was.

    Returns:
        The mismatch, or `None` where either age admits the segment.
    """
    readings = (_age_at(patient["age"], days_ago), float(patient["age"]))
    issues = [check_category_demographics(seg["category"], seg["specific_condition_name"],
                                          age, patient["sex"]) for age in readings]
    return None if any(issue is None for issue in issues) else issues[0]


def check_complexity(seg: Dict[str, Any], patient: Dict[str, Any]) -> Optional[str]:
    try:
        acuity = AcuityLevel(seg["acuity"])
        burden = ComorbidityBurden(patient["baseline_comorbidity_burden"])
    except ValueError:
        return None  # unrecognized enum value is a different problem; don't false-flag on it here
    correct = derive_complexity_tier(acuity, burden).value
    return correct if correct != seg["complexity"] else None


def audit_and_fix(session_seeds: Dict[str, Dict[str, Any]], patients_by_mrn: Dict[str, Any],
                   emr_by_mrn: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    # Corpus-wide modal category per condition name, for the category repair heuristic.
    condition_category_votes: Dict[str, Counter] = defaultdict(Counter)
    for record in session_seeds.values():
        for session in record["sessions"]:
            for seg in session["segments"]:
                condition_category_votes[seg["specific_condition_name"]][seg["category"]] += 1

    counts = Counter()
    unresolved: List[str] = []
    changelog: List[str] = []

    for mrn_no, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn_no)
        if patient is None:
            continue
        sessions = record["sessions"]
        session_ids_before = {s["session_id"]: i for i, s in enumerate(sessions)}
        emr_events = emr_by_mrn.get(mrn_no) or patient.get("expected_event_timeline") or []
        valid_emr_index_dates = {}
        for e in emr_events:
            idx, offset = _emr_event_fields(e)
            if idx is not None:
                valid_emr_index_dates[idx] = parse_date_offset_days_ago(offset) if offset else None

        for i, session in enumerate(sessions):
            this_days_ago = parse_date_offset_days_ago(session["date_offset"])
            tool_list = session["tool_list"]

            for seg in session["segments"]:
                loc = f"{mrn_no}::{session['session_id']}/{seg['segment_id']}"

                # 1. Category vs. age/sex -- skipped for segments grounded in a real
                # linked EMR event (linked_emr_event_indices non-empty). The demographic
                # check compares against the patient's CURRENT age, but an EMR-grounded
                # segment (EMR_VISIT_EXPLANATION/EMR_GROUNDED_NEW_PRESENTATION/
                # CLINICAL_DETAIL_RETRIEVAL) can legitimately discuss something that
                # happened at a YOUNGER age -- e.g. explaining a real "Neonatal Fever"
                # visit from 5 weeks ago to a patient who is now 4 months old. Flagging
                # that as an age mismatch and "repairing" its category would corrupt a
                # segment that is, by construction, already validated against this
                # patient's own real history (same exemption _sample_category_and_
                # condition's EMR-dependent branch already gets during generation).
                # Read at the age the conversation happened at, not the age the record holds
                # now. EV000087's first session is five weeks back, when the patient was five
                # days old, and its "Suspected neonatal sepsis" was flagged against an infant
                # who is now forty days old.
                issue = None if (seg["linked_emr_event_indices"]
                                 or _asks_about_rather_than_has(seg)) else \
                    _demographic_issue_at_either_age(seg, patient, this_days_ago)
                if issue:
                    counts["category_demographic_mismatch"] += 1
                    votes = condition_category_votes[seg["specific_condition_name"]].copy()
                    votes.pop(seg["category"], None)
                    repaired = False
                    for candidate, _ in votes.most_common():
                        if check_category_demographics(candidate, seg["specific_condition_name"],
                                                        age_then, patient["sex"]) is None:
                            changelog.append(f"{loc}: category '{seg['category']}' -> '{candidate}' ({issue}; corpus-modal repair)")
                            seg["category"] = candidate
                            counts["category_demographic_repaired"] += 1
                            repaired = True
                            break
                    if not repaired:
                        unresolved.append(f"{loc}: UNRESOLVED category/demographic mismatch -- {issue} (no plausible corpus-modal alternative found)")

                # 2. Complexity tier.
                correct_tier = check_complexity(seg, patient)
                if correct_tier:
                    changelog.append(f"{loc}: complexity '{seg['complexity']}' -> '{correct_tier}' (recomputed from acuity + baseline_comorbidity_burden)")
                    seg["complexity"] = correct_tier
                    counts["complexity_fixed"] += 1

                # 3. linked_past_session_ids referential integrity + causality.
                valid_past = []
                for sid in seg["linked_past_session_ids"]:
                    pos = session_ids_before.get(sid)
                    if pos is not None and pos < i:
                        valid_past.append(sid)
                    else:
                        reason = "does not exist for this patient" if pos is None else "is not chronologically earlier than this session"
                        changelog.append(f"{loc}: dropped invalid linked_past_session_ids entry '{sid}' ({reason})")
                        counts["invalid_past_session_ref_dropped"] += 1
                seg["linked_past_session_ids"] = valid_past

                # 4. linked_emr_event_indices referential integrity + causality.
                valid_emr = []
                for idx in seg["linked_emr_event_indices"]:
                    if idx not in valid_emr_index_dates:
                        changelog.append(f"{loc}: dropped invalid linked_emr_event_indices entry {idx} (no such EMR event for this patient)")
                        counts["invalid_emr_ref_dropped"] += 1
                        continue
                    idx_days_ago = valid_emr_index_dates[idx]
                    # Strict "<", not "<=": a same-date coincidence (EMR note and chat on the
                    # same day) is ambiguous, not a violation -- only flag when the EMR event
                    # is unambiguously more recent than (i.e. chronologically after) the session.
                    if this_days_ago is not None and idx_days_ago is not None and idx_days_ago < this_days_ago:
                        changelog.append(f"{loc}: dropped invalid linked_emr_event_indices entry {idx} (dated AFTER this session -- {idx_days_ago:.0f}d ago vs. session's {this_days_ago:.0f}d ago)")
                        counts["invalid_emr_ref_dropped"] += 1
                        continue
                    valid_emr.append(idx)
                seg["linked_emr_event_indices"] = valid_emr

                # 5. mandatory_tools subset of tool_list.
                missing_tools = [t for t in seg["mandatory_tools"] if t not in tool_list]
                if missing_tools:
                    changelog.append(f"{loc}: added {missing_tools} to session tool_list (segment required them but they weren't listed as available)")
                    tool_list.extend(t for t in missing_tools if t not in tool_list)
                    counts["tool_list_gap_fixed"] += 1

    return {"counts": counts, "changelog": changelog, "unresolved": unresolved}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    emr_by_mrn = load_emr()

    n_segments = sum(len(s["segments"]) for r in session_seeds.values() for s in r["sessions"])
    print(f"Auditing {sum(len(r['sessions']) for r in session_seeds.values())} sessions / {n_segments} segments...")

    result = audit_and_fix(session_seeds, patients_by_mrn, emr_by_mrn)
    print("\nIssue counts:")
    for k, v in result["counts"].most_common():
        print(f"  {k}: {v}")
    print(f"\nUnresolved (no safe fix found): {len(result['unresolved'])}")
    for line in result["unresolved"]:
        print("  " + line)

    print(f"\nTotal changes: {len(result['changelog'])}")
    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json. First 20 changes:")
        for line in result["changelog"][:20]:
            print("  " + line)
        return

    if not result["changelog"]:
        print("\nNo fixes needed -- data/session_seeds.json unchanged.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote fixes to data/session_seeds.json. Full changelog:")
    for line in result["changelog"]:
        print("  " + line)


if __name__ == "__main__":
    main()
