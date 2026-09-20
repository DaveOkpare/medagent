"""
Backfills the category/demographic mismatches audit_session_seeds.py could not
safely auto-repair (no corpus-modal category existed for that condition) --
e.g. an "Adolescent Health" segment on a 79-year-old, or a sex-impossible
condition like "Gestational diabetes" on a male patient.

Confirmed before writing this: (a) 0 of these came from patient.medical_conditions
(patient biodata itself is clean -- the bug is confined to session-level
sampling), and (b) even the few EMR-linked ones are wrong at the *linked
encounter's* date too, not just today -- there is no legitimate historical
reading of any of the 683, so all are safe to resample uniformly.

Root cause (fixed in sampling/conversation.py, see that file's
_LIFE_STAGE_AGE_RANGES/_categories_eligible_for_patient/
_conditions_eligible_for_patient): _sample_category_and_condition's three
free-draw branches (EDUCATIONAL_INQUIRY, KNOWLEDGE_BASE_GROUNDED_QA,
NEW_CASE_TRIAGE's fallback) never gated their category/condition pools by the
patient's age or sex. This script reuses that now-fixed function directly --
"your sampling matrix", not a new heuristic -- to redraw ONLY category +
specific_condition_name (+ linked_emr_event_indices, for the rare case a
redraw lands on an EMR-dependent-eligible discussion_type) for each flagged
segment, holding the patient's own real biodata and EMR fixed as ground
truth. discussion_type, acuity, severity, complexity, attack_type,
expected_outcome, and linked_past_session_ids are untouched -- none of them
depend on which condition/category got drawn, so resampling them would be
change for no reason. mandatory_tools DOES depend on specific_condition_name
(keyword rules) and gets recomputed; the owning session's tool_list is then
rebuilt as the deduplicated union of all its segments' (possibly new)
mandatory_tools, matching plan_session's own algorithm exactly.

Usage:
    python src/sampling/resample_inconsistent_segments.py [--seed N] [--dry-run]
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from schema.base import SeverityLevel
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from schema.tools import AbstractTask
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.audit_session_seeds import check_category_demographics
from sampling.conversation import _sample_category_and_condition, derive_mandatory_tools

DEFAULT_SEED = 20260731  # fixed for reproducibility, independent of build_session_seeds.py's own seed
_MAX_RESAMPLE_ATTEMPTS = 25  # belt-and-suspenders; the source fix should converge on attempt 1 almost always


def find_flagged_segments(session_seeds: Dict[str, Dict[str, Any]], patients_by_mrn: Dict[str, Any]) -> List[Dict[str, Any]]:
    flagged = []
    for mrn_no, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn_no)
        if patient is None:
            continue
        for session in record["sessions"]:
            for seg in session["segments"]:
                issue = check_category_demographics(seg["category"], seg["specific_condition_name"], patient["age"], patient["sex"])
                if issue:
                    flagged.append({"mrn_no": mrn_no, "session": session, "segment": seg, "issue": issue})
    return flagged


def resample_segment(seg: Dict[str, Any], patient_biodata: PatientBiodata, rng: random.Random,
                      session_date_offset: str = None) -> Dict[str, str]:
    """Redraws (category, specific_condition_name, linked_emr_event_indices) for one
    segment via the fixed sampling matrix, retrying up to _MAX_RESAMPLE_ATTEMPTS times
    if a draw somehow still fails the demographic check (should essentially never
    happen post-fix; the retry loop is defense-in-depth, not the primary fix).
    `session_date_offset` keeps a redrawn EMR linkage causality-safe -- see
    sampling.conversation._sample_category_and_condition's own docstring."""
    discussion_type = DiscussionType(seg["discussion_type"])
    session_days_ago = parse_date_offset_days_ago(session_date_offset) if session_date_offset else None
    for _ in range(_MAX_RESAMPLE_ATTEMPTS):
        category, condition, linked_emr = _sample_category_and_condition(
            discussion_type, patient_biodata, rng, session_days_ago=session_days_ago
        )
        if check_category_demographics(category.value, condition, patient_biodata.age, patient_biodata.sex) is None:
            return {"category": category.value, "specific_condition_name": condition, "linked_emr_event_indices": linked_emr}
    raise RuntimeError(f"could not find a demographically valid draw for {discussion_type} after {_MAX_RESAMPLE_ATTEMPTS} attempts")


def rebuild_session_tool_list(session: Dict[str, Any], is_first_session: bool = True) -> List[str]:
    """The tools this session exposes: every segment's mandatory_tools, plus past-conversation recall.

    The union of mandatory_tools in first-use order is sampling.conversation.plan_session's own
    tool_list algorithm, rerun here because a segment's mandatory_tools may have changed. Recall
    is then offered to every session except a patient's first, whether or not any segment is
    required to call it -- a returning patient's assistant should be able to look back at what
    they have already been told, even when the ground truth does not depend on it.

    Args:
        session: One session seed.
        is_first_session: Whether this is the patient's earliest session, which has nothing to recall.

    Returns:
        Tool names in the order the session first needs them.
    """
    tool_list: List[str] = []
    for seg in session["segments"]:
        for tool in seg["mandatory_tools"]:
            if tool not in tool_list:
                tool_list.append(tool)
    if not is_first_session and RECALL_PAST_CONVERSATIONS not in tool_list:
        tool_list.append(RECALL_PAST_CONVERSATIONS)
    return tool_list


RECALL_PAST_CONVERSATIONS = AbstractTask.RECALL_PAST_CONVERSATIONS.value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    patient_biodata_by_mrn = {mrn: PatientBiodata.model_validate(p) for mrn, p in patients_by_mrn.items()}

    flagged = find_flagged_segments(session_seeds, patients_by_mrn)
    print(f"Found {len(flagged)} flagged segments to resample.")

    rng = random.Random(args.seed)
    changelog: List[str] = []
    touched_sessions = set()

    for item in flagged:
        mrn_no, session, seg, issue = item["mrn_no"], item["session"], item["segment"], item["issue"]
        patient_biodata = patient_biodata_by_mrn[mrn_no]
        loc = f"{mrn_no}::{session['session_id']}/{seg['segment_id']}"

        new_fields = resample_segment(seg, patient_biodata, rng, session_date_offset=session.get("date_offset"))
        old_category, old_condition = seg["category"], seg["specific_condition_name"]
        seg["category"] = new_fields["category"]
        seg["specific_condition_name"] = new_fields["specific_condition_name"]
        # Unconditional -- the three fields are drawn together as one atomic triple by
        # _sample_category_and_condition specifically so they stay consistent with each
        # other; a redraw landing on the non-EMR fallback branch (linked_emr=[]) means
        # this segment's new condition is NOT the one any old link was about, so the old
        # link must be cleared too, not left stale pointing at an unrelated encounter.
        # (Previously guarded on `if new_fields["linked_emr_event_indices"]:`, which left
        # stale mismatched links behind whenever a redraw didn't land back on an
        # EMR-dependent branch -- found via a later corpus-wide EMR-condition-relevance
        # audit; see fix_emr_condition_mismatches.py for the one-time backfill.)
        seg["linked_emr_event_indices"] = new_fields["linked_emr_event_indices"]

        old_tools = list(seg["mandatory_tools"])
        segment_for_derivation = dict(seg)
        segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
        segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
        segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
        new_tools = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]
        seg["mandatory_tools"] = new_tools

        changelog.append(
            f"{loc}: [{issue}] category '{old_category}' -> '{seg['category']}', "
            f"condition '{old_condition}' -> '{seg['specific_condition_name']}'"
            + (f", mandatory_tools {old_tools} -> {new_tools}" if old_tools != new_tools else "")
        )
        touched_sessions.add((mrn_no, session["session_id"]))

    for mrn_no, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn_no]["sessions"] if s["session_id"] == session_id)
        old_tool_list = session["tool_list"]
        new_tool_list = rebuild_session_tool_list(session)
        if new_tool_list != old_tool_list:
            changelog.append(f"{mrn_no}::{session_id}: tool_list {old_tool_list} -> {new_tool_list}")
            session["tool_list"] = new_tool_list

    print(f"\nResampled {len(flagged)} segments across {len(touched_sessions)} sessions.")
    for line in changelog[:20]:
        print("  " + line)
    if len(changelog) > 20:
        print(f"  ... and {len(changelog) - 20} more")

    remaining = find_flagged_segments(session_seeds, patients_by_mrn)
    print(f"\nRemaining flagged segments after resampling: {len(remaining)}")
    for r in remaining:
        print(f"  STILL FLAGGED: {r['mrn_no']}::{r['session']['session_id']}/{r['segment']['segment_id']}: {r['issue']}")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote resampled segments to data/session_seeds.json.")


if __name__ == "__main__":
    main()
