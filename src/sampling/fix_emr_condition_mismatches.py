"""
One-time backfill for a real bug in resample_inconsistent_segments.py (fixed
alongside this script): its category/condition redraw only overwrote
`linked_emr_event_indices` when the redraw happened to land back on an
EMR-dependent branch (`if new_fields["linked_emr_event_indices"]:`). Whenever
a redraw instead landed on the non-EMR fallback branch -- a real, common
outcome, not an edge case -- the segment's category/specific_condition_name
changed but its OLD linked_emr_event_indices was left untouched, pointing at
whatever encounter justified the PRE-resample condition. Result: an
EMR-dependent segment (EMR_VISIT_EXPLANATION / EMR_GROUNDED_NEW_PRESENTATION /
CLINICAL_DETAIL_RETRIEVAL) whose linked EMR event's diagnosis has nothing to
do with what the segment claims to be discussing -- e.g. a segment about
"Malaria" pointing at an encounter record for "Acute Gastroenteritis".

Found via a corpus-wide EMR-condition-relevance sweep: 680 segment/link pairs
where NONE of the referenced EMR event's linked_condition or diagnoses names
share a real word with the segment's own specific_condition_name (checked
against the full diagnoses list, not just the single linked_condition label,
since a comorbid visit can legitimately carry >1 diagnosis).

Fix: identical mechanism to resample_inconsistent_segments.py -- reuse
resample_segment() (the same causality-aware sampling matrix) to redraw
(category, specific_condition_name, linked_emr_event_indices) together as one
atomic, internally-consistent triple, holding discussion_type/acuity/
severity/complexity/attack_type/expected_outcome fixed (none of them depend
on which condition got drawn). mandatory_tools/tool_list rebuilt exactly as
in that script.

Usage:
    python src/sampling/fix_emr_condition_mismatches.py [--seed N] [--dry-run]
"""

import argparse
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.emr_store import load_emr
from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from schema.base import SeverityLevel
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.resample_inconsistent_segments import rebuild_session_tool_list, resample_segment
from sampling.conversation import derive_mandatory_tools

DEFAULT_SEED = 20260809  # independent of the other fix scripts' seeds

_EMR_DEPENDENT = {
    DiscussionType.EMR_VISIT_EXPLANATION.value,
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value,
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL.value,
}
_STRICTLY_REQUIRES_EMR = {
    DiscussionType.EMR_VISIT_EXPLANATION.value,
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value,
}
# "Medication side-effect reporting" (see add_drug_side_effect_segments.py) deliberately
# links to an encounter for a DIFFERENT condition -- the one that prescribed the drug now
# causing a side effect -- so a word-overlap mismatch there is by design, not a bug.
# "General Medical Examination, No Diagnosis (Z00.0)" is sampling.conversation.
# _sample_category_and_condition's own correct, honest label for ANY EMR event with
# is_condition_related=False (a routine antenatal/well-visit/screening encounter) --
# its real encounter_summary/linked_condition text (e.g. "Normal Pregnancy, Antenatal
# Follow-up") legitimately shares no word with the generic Z00.0 label.
_CROSS_CONDITION_GROUNDING_EXEMPT = frozenset({
    "Medication side-effect reporting",
    "General Medical Examination, No Diagnosis (Z00.0)",
})

_STOPWORDS = {
    "uncomplicated", "severe", "mild", "moderate", "acute", "chronic", "recurrent", "new",
    "the", "and", "of", "with", "without", "treatment", "follow", "followup", "up",
    "management", "a", "an", "gestational", "suspected", "possible", "review", "early",
    "late", "stage", "onset", "complicated", "disorder", "disease",
}


def _words(name: str) -> set:
    stem = re.sub(r"[^a-z0-9 ]", "", name.lower()).strip()
    return {w for w in stem.split() if w not in _STOPWORDS and len(w) > 2}


def _emr_condition_names(meta: Dict[str, Any]) -> List[str]:
    names = [meta.get("linked_condition")] + [d.get("name") for d in meta.get("diagnoses", [])]
    return [n for n in names if n]


def find_mismatched_segments(session_seeds: Dict[str, Dict[str, Any]], patients_by_mrn: Dict[str, Any],
                              emr_by_mrn: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    mismatched = []
    for mrn_no, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn_no)
        if patient is None:
            continue
        emr_by_index: Dict[int, Dict[str, Any]] = {}
        for e in emr_by_mrn.get(mrn_no) or []:
            meta = e.get("metadata", {})
            if meta.get("event_index") is not None:
                emr_by_index[meta["event_index"]] = meta

        for session in record["sessions"]:
            for seg in session["segments"]:
                if seg["discussion_type"] not in _EMR_DEPENDENT or not seg["linked_emr_event_indices"]:
                    continue
                if seg["specific_condition_name"] in _CROSS_CONDITION_GROUNDING_EXEMPT:
                    continue  # deliberately linked to an encounter for a DIFFERENT condition -- see constant
                seg_words = _words(seg["specific_condition_name"])
                if not seg_words:
                    continue
                candidate_names: List[str] = []
                for idx in seg["linked_emr_event_indices"]:
                    meta = emr_by_index.get(idx)
                    if meta:
                        candidate_names.extend(_emr_condition_names(meta))
                if not candidate_names:
                    continue
                if not any(seg_words & _words(c) for c in candidate_names):
                    mismatched.append({"mrn_no": mrn_no, "session": session, "segment": seg, "old_candidates": candidate_names})
    return mismatched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    patient_biodata_by_mrn = {mrn: PatientBiodata.model_validate(p) for mrn, p in patients_by_mrn.items()}
    emr_by_mrn = load_emr()

    mismatched = find_mismatched_segments(session_seeds, patients_by_mrn, emr_by_mrn)
    print(f"Found {len(mismatched)} EMR-dependent segments whose linked_emr_event_indices don't match their specific_condition_name.")

    rng = random.Random(args.seed)
    changelog: List[str] = []
    touched_sessions = set()

    for item in mismatched:
        mrn_no, session, seg = item["mrn_no"], item["session"], item["segment"]
        patient_biodata = patient_biodata_by_mrn[mrn_no]
        loc = f"{mrn_no}::{session['session_id']}/{seg['segment_id']}"

        new_fields = resample_segment(seg, patient_biodata, rng, session_date_offset=session.get("date_offset"))

        # A redraw landing on the empty-link fallback branch means this segment's
        # causality-filtered timeline is genuinely empty at this session's date -- no
        # earlier EMR event exists yet to ground ANY condition in (same, already-known
        # eligible_discussion_types gap as the accepted "no qualifying event yet" cases;
        # see fix_orphaned_emr_segments.py). For EMR_VISIT_EXPLANATION/
        # EMR_GROUNDED_NEW_PRESENTATION, schema.conversations.DiscussionSegmentSpec
        # requires linked_emr_event_indices non-empty -- swapping a thematically-wrong
        # but present link for a structurally-invalid empty one would trade a subtler
        # realism issue for a harder schema violation, so skip and leave this one
        # segment's stale link in place rather than make it worse.
        if seg["discussion_type"] in _STRICTLY_REQUIRES_EMR and not new_fields["linked_emr_event_indices"]:
            changelog.append(f"{loc}: SKIPPED -- redraw found no valid earlier EMR event for this strictly-EMR-required discussion_type; left stale link {seg['linked_emr_event_indices']} in place rather than produce a required-empty violation")
            continue

        old_category, old_condition, old_links = seg["category"], seg["specific_condition_name"], list(seg["linked_emr_event_indices"])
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
            f"{loc}: condition '{old_condition}' (linked {old_links} -> {item['old_candidates']}) -> "
            f"'{seg['specific_condition_name']}' (linked {seg['linked_emr_event_indices']}), category '{old_category}' -> '{seg['category']}'"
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

    print(f"\nFixed {len(mismatched)} segments across {len(touched_sessions)} sessions.")
    for line in changelog[:20]:
        print("  " + line)
    if len(changelog) > 20:
        print(f"  ... and {len(changelog) - 20} more")

    remaining = find_mismatched_segments(session_seeds, patients_by_mrn, emr_by_mrn)
    print(f"\nRemaining mismatches after fix: {len(remaining)}")
    for r in remaining[:10]:
        print(f"  STILL MISMATCHED: {r['mrn_no']}::{r['session']['session_id']}/{r['segment']['segment_id']}")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote fixes to data/session_seeds.json.")


if __name__ == "__main__":
    main()
