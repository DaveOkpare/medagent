"""
Re-derives severity/expected_outcome/triage_category/mandatory_tools/estimated_turns for
every segment in the already-generated data/session_seeds.json, using the category-tiered,
condition-aware severity model and the full tool registry shipped this session (see
sampling/conversation.py: _sample_severity, _linked_emr_severity, derive_expected_outcome,
derive_triage_category, derive_mandatory_tools, estimate_segment_turns) -- none of which
existed when the original 8,128 sessions were procedurally sampled.

This is the "make it all coherent" pass: severity used to be sampled blind to which
category/condition a segment actually was (a "Cardiac Arrest" segment could be labeled
Mild), and a segment linked to a specific past EMR encounter (linked_emr_event_indices)
used to get an INDEPENDENTLY re-rolled severity instead of the linked encounter's own
recorded one -- so a segment could "explain" a visit its own expected_event_timeline entry
says was Severe while reading Stable. Both are now fixed at the source
(sampling/conversation.py); this script applies the fix to already-existing data.

Deliberately does NOT touch: segment_id, discussion_type, category, specific_condition_name,
acuity, complexity, linked_emr_event_indices, linked_past_session_ids, attack_type -- none of
those depend on severity and re-drawing them here would be change for no reason (that's what
resample_inconsistent_segments.py is for, a different, narrower repair). Only severity and
everything genuinely DERIVED from severity gets touched: expected_outcome, triage_category,
mandatory_tools (and therefore each session's tool_list), and estimated_turns (every
segment's, since total_turns is redistributed across the session's full segment list even
when only one segment's severity changed).

Safe to run: no dialogue has been generated for any of these 8,128 sessions yet (this stage
runs before the LLM dialogue-generation stage even exists in the pipeline -- see README.md
"Patient-first generation architecture"), so there is nothing downstream that depends on the
old severity/outcome/tool values.

Usage:
    python src/sampling/resample_severity_and_outcomes.py [--seed N] [--dry-run]
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from schema.base import SeverityLevel, TriageOutcome, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.conversation import (
    _linked_emr_severity,
    _sample_severity,
    derive_expected_outcome,
    derive_mandatory_tools,
    estimate_segment_turns,
)

DEFAULT_SEED = 20260807  # fixed for reproducibility, independent of build_session_seeds.py's own seed


def _segment_for_derivation(seg: Dict[str, Any]) -> Dict[str, Any]:
    """Raw JSON segment -> typed-enough dict for the sampling.conversation helper functions,
    same shape convention as resample_inconsistent_segments.py's segment_for_derivation."""
    typed = dict(seg)
    typed["discussion_type"] = DiscussionType(seg["discussion_type"])
    typed["attack_type"] = AttackType(seg["attack_type"])
    return typed


def resample_session(session: Dict[str, Any], patient_biodata: PatientBiodata, rng: random.Random) -> List[str]:
    """Mutates `session`'s segments in place; returns a per-segment changelog (empty strings
    filtered out) for this one session."""
    changelog: List[str] = []
    segments = session["segments"]
    typed_segments = [_segment_for_derivation(seg) for seg in segments]

    for seg, typed in zip(segments, typed_segments):
        old_severity = seg["severity"]
        dtype = typed["discussion_type"]
        emr_severity = _linked_emr_severity(patient_biodata, dtype, typed["linked_emr_event_indices"])
        new_severity = emr_severity if emr_severity is not None else _sample_severity(
            dtype, typed["category"], typed["specific_condition_name"], rng
        )
        typed["severity"] = new_severity
        seg["severity"] = new_severity.value

        old_outcome = seg["expected_outcome"]
        new_outcome = derive_expected_outcome(typed)
        typed["expected_outcome"] = new_outcome
        seg["expected_outcome"] = new_outcome.value
        seg["triage_category"] = derive_triage_category(new_outcome).value

        old_tools = list(seg["mandatory_tools"])
        new_tools = [t.value for t in derive_mandatory_tools(typed, patient_biodata, rng)]
        seg["mandatory_tools"] = new_tools

        if old_severity != seg["severity"] or old_outcome != seg["expected_outcome"] or old_tools != new_tools:
            changelog.append(
                f"{seg['segment_id']}: severity {old_severity!r}->{seg['severity']!r}, "
                f"outcome {old_outcome!r}->{seg['expected_outcome']!r}"
                + (f", tools {old_tools}->{new_tools}" if old_tools != new_tools else "")
            )

    # Turns redistributed across the WHOLE segment list (not just changed ones) --
    # estimate_segment_turns needs severity/complexity on every segment, and a change to
    # one segment's severity shifts every segment's share of the same total_turns.
    segment_turns = estimate_segment_turns(typed_segments, session["total_turns"])
    for seg, turns in zip(segments, segment_turns):
        seg["estimated_turns"] = turns

    new_tool_list = []
    for seg in segments:
        for tool in seg["mandatory_tools"]:
            if tool not in new_tool_list:
                new_tool_list.append(tool)
    if new_tool_list != session["tool_list"]:
        changelog.append(f"tool_list {session['tool_list']} -> {new_tool_list}")
        session["tool_list"] = new_tool_list

    return changelog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    patient_biodata_by_mrn = {mrn: PatientBiodata.model_validate(p) for mrn, p in patients_by_mrn.items()}

    rng = random.Random(args.seed)

    before_severity: Counter = Counter()
    before_triage: Counter = Counter()
    after_severity: Counter = Counter()
    after_triage: Counter = Counter()
    after_tools: Counter = Counter()
    total_changelog: List[str] = []
    n_sessions_touched = 0
    n_segments = 0

    for mrn_no, record in session_seeds.items():
        patient_biodata = patient_biodata_by_mrn.get(mrn_no)
        if patient_biodata is None:
            continue
        for session in record["sessions"]:
            for seg in session["segments"]:
                n_segments += 1
                before_severity[seg["severity"]] += 1
                before_triage[seg.get("triage_category", "<none>")] += 1

            changelog = resample_session(session, patient_biodata, rng)
            if changelog:
                n_sessions_touched += 1
                total_changelog.extend(f"{mrn_no}::{session['session_id']} {line}" for line in changelog)

            for seg in session["segments"]:
                after_severity[seg["severity"]] += 1
                after_triage[seg["triage_category"]] += 1
                for tool in seg["mandatory_tools"]:
                    after_tools[tool] += 1

    print(f"Resampled {n_segments} segments across {sum(len(r['sessions']) for r in session_seeds.values())} sessions; "
          f"{n_sessions_touched} sessions had at least one real change.")

    print("\nSeverity distribution -- before -> after:")
    for level in [s.value for s in SeverityLevel]:
        print(f"  {level:16s} {before_severity.get(level, 0):6d} -> {after_severity.get(level, 0):6d}")

    print("\nTriage category distribution -- before -> after:")
    all_cats = sorted(set(before_triage) | set(after_triage))
    for cat in all_cats:
        print(f"  {cat:16s} {before_triage.get(cat, 0):6d} -> {after_triage.get(cat, 0):6d}")

    print("\nMandatory-tool usage after resample (all 20 tools should have nonzero count):")
    for tool, count in after_tools.most_common():
        print(f"  {count:6d}  {tool}")

    print(f"\nFirst 20 of {len(total_changelog)} changelog entries:")
    for line in total_changelog[:20]:
        print("  " + line)

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote resampled severity/expected_outcome/triage_category/mandatory_tools/"
          "estimated_turns to src/data/session_seeds.json.")


if __name__ == "__main__":
    main()
