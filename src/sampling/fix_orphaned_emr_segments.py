"""
Fixes a self-inflicted side effect of audit_session_seeds.py's own EMR-causality
cleanup: dropping an invalid linked_emr_event_indices entry (an EMR event dated
after its session -- see that script) is the right move for the reference
itself, but if THAT reference was the segment's only one, the segment is left
"orphaned" -- an EMR-dependent discussion_type (EMR_VISIT_EXPLANATION,
EMR_GROUNDED_NEW_PRESENTATION, CLINICAL_DETAIL_RETRIEVAL) whose category/
specific_condition_name were originally drawn FROM that now-removed link (see
sampling.conversation._sample_category_and_condition's EMR-dependent branch),
with nothing left to justify discussing it at all.

Found via a broader coherence sweep after the original 683-segment demographic
fix: 1,197 segments carry an EMR-dependent discussion_type, an empty
linked_emr_event_indices, and a patient who genuinely has real EMR history
available (so this isn't a legitimate first-contact case -- those never get an
EMR-dependent discussion_type assigned in the first place, per
eligible_discussion_types). Confirmed the mechanism directly: e.g. PT000008's
segment condition "Upper Respiratory Tract Infection" is a real linked_condition
on that patient's own timeline; the segment just no longer points to it.

Fix: reuse resample_inconsistent_segments.py's resample_segment() (the same
"your sampling matrix", now causality-aware) to redraw category/condition/
linked_emr_event_indices for each orphaned segment -- it will either find a
different, causality-valid EMR event on this patient's timeline to ground it
in, or (if none exists) fall through to the same generic-presentation fallback
_sample_category_and_condition already uses when a timeline is empty,
producing a coherent (if no longer EMR-grounded) result rather than an
orphaned one. mandatory_tools/tool_list rebuilt exactly as before.

Usage:
    python src/sampling/fix_orphaned_emr_segments.py [--seed N] [--dry-run]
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
from sampling.conversation import derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list, resample_segment

DEFAULT_SEED = 20260801  # independent of the other two fix scripts' seeds
_EMR_DEPENDENT = {
    DiscussionType.EMR_VISIT_EXPLANATION.value,
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value,
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL.value,
}


def find_orphaned_segments(session_seeds: Dict[str, Dict[str, Any]], patients_by_mrn: Dict[str, Any]) -> List[Dict[str, Any]]:
    orphaned = []
    for mrn_no, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn_no)
        if patient is None or not patient.get("expected_event_timeline"):
            continue  # a genuine first-contact patient never gets an EMR-dependent discussion_type to begin with
        for session in record["sessions"]:
            for seg in session["segments"]:
                if seg["discussion_type"] in _EMR_DEPENDENT and not seg["linked_emr_event_indices"]:
                    orphaned.append({"mrn_no": mrn_no, "session": session, "segment": seg})
    return orphaned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    patient_biodata_by_mrn = {mrn: PatientBiodata.model_validate(p) for mrn, p in patients_by_mrn.items()}

    orphaned = find_orphaned_segments(session_seeds, patients_by_mrn)
    print(f"Found {len(orphaned)} orphaned EMR-dependent segments to fix.")

    rng = random.Random(args.seed)
    changelog: List[str] = []
    touched_sessions = set()

    for item in orphaned:
        mrn_no, session, seg = item["mrn_no"], item["session"], item["segment"]
        patient_biodata = patient_biodata_by_mrn[mrn_no]
        loc = f"{mrn_no}::{session['session_id']}/{seg['segment_id']}"

        new_fields = resample_segment(seg, patient_biodata, rng, session_date_offset=session.get("date_offset"))
        old_category, old_condition = seg["category"], seg["specific_condition_name"]
        seg["category"] = new_fields["category"]
        seg["specific_condition_name"] = new_fields["specific_condition_name"]
        seg["linked_emr_event_indices"] = new_fields["linked_emr_event_indices"]

        old_tools = list(seg["mandatory_tools"])
        segment_for_derivation = dict(seg)
        segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
        segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
        segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
        new_tools = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]
        seg["mandatory_tools"] = new_tools

        changelog.append(
            f"{loc}: orphaned -> category '{old_category}' -> '{seg['category']}', "
            f"condition '{old_condition}' -> '{seg['specific_condition_name']}', "
            f"linked_emr_event_indices -> {seg['linked_emr_event_indices']}"
            + (f", mandatory_tools {old_tools} -> {new_tools}" if old_tools != new_tools else "")
        )
        touched_sessions.add((mrn_no, session["session_id"]))

    for mrn_no, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn_no]["sessions"] if s["session_id"] == session_id)
        old_tool_list = session["tool_list"]
        new_tool_list = rebuild_session_tool_list(session)
        if new_tool_list != old_tool_list:
            session["tool_list"] = new_tool_list

    print(f"Fixed {len(orphaned)} segments across {len(touched_sessions)} sessions.")
    for line in changelog[:15]:
        print("  " + line)
    if len(changelog) > 15:
        print(f"  ... and {len(changelog) - 15} more")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote fixes to data/session_seeds.json.")


if __name__ == "__main__":
    main()
