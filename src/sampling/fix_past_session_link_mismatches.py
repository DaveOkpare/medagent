"""
One-time backfill for a real bug in sampling/conversation.py's
plan_session_segments(): linked_past_session_ids was picked via
`rng.choice(past_session_ids)` -- a purely random past session, with zero
regard for whether that session actually discussed anything related to the
segment's own condition. Root cause fixed alongside this script (see
plan_session_segments/_pick_linked_past_session, and build_session_seeds.py's
now-threaded `past_session_conditions`) -- this script backfills the segments
already generated under the old, unfiltered behavior.

Found via a corpus-wide sweep: of 1,520 segments carrying a
linked_past_session_ids entry, 1,140 (75%) referenced a past session whose own
segments share no real word with the current segment's specific_condition_name
-- e.g. a segment about "Nicotine dependence" linked to a past session that
covered "Malaria" and a referral-letter request. Every one of these would read
as a non sequitur to a reviewing physician ("why does this reference last
month's diabetes follow-up?") and would actively mislead a live generation
run's `active_segment_lay_context`/`details` continuity framing.

Fix: for each mismatched segment, look across ALL of that patient's sessions
strictly earlier than this one (not just the ones already flagged as "past" at
generation time -- more candidates now that the whole corpus exists) for one
whose own segments thematically relate to this segment's condition (same
word-overlap check as fix_emr_condition_mismatches.py). If one exists, correct
the link. If none exists, clear the link entirely -- unlike EMR event indices,
linked_past_session_ids has no "required non-empty" constraint for any
discussion_type, so an empty list is always a safe, valid, non-mysterious
result (this segment simply doesn't reference a prior conversation).

Usage:
    python src/sampling/fix_past_session_link_mismatches.py [--dry-run]
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.session_seeds_store import load_session_seeds, save_session_seeds
from sampling.conversation import _condition_words


def find_and_fix(session_seeds: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    changelog: List[str] = []
    n_checked = 0
    n_corrected = 0
    n_cleared = 0

    for mrn_no, record in session_seeds.items():
        sessions = record["sessions"]
        session_ids_in_order = [s["session_id"] for s in sessions]
        conditions_by_session_id = {
            s["session_id"]: [seg["specific_condition_name"] for seg in s["segments"]] for s in sessions
        }

        for i, session in enumerate(sessions):
            earlier_ids = session_ids_in_order[:i]
            for seg in session["segments"]:
                if not seg["linked_past_session_ids"]:
                    continue
                n_checked += 1
                loc = f"{mrn_no}::{session['session_id']}/{seg['segment_id']}"
                cond_words = _condition_words(seg["specific_condition_name"])
                current_links = seg["linked_past_session_ids"]

                still_valid = any(
                    sid in earlier_ids and cond_words
                    and any(cond_words & _condition_words(c) for c in conditions_by_session_id.get(sid, []))
                    for sid in current_links
                )
                if still_valid:
                    continue

                candidates = [
                    sid for sid in earlier_ids
                    if cond_words and any(cond_words & _condition_words(c) for c in conditions_by_session_id.get(sid, []))
                ]
                if candidates:
                    seg["linked_past_session_ids"] = candidates[:1]
                    n_corrected += 1
                    changelog.append(f"{loc}: '{seg['specific_condition_name']}' relinked {current_links} -> {candidates[:1]}")
                else:
                    seg["linked_past_session_ids"] = []
                    n_cleared += 1
                    changelog.append(f"{loc}: '{seg['specific_condition_name']}' cleared {current_links} -> [] (no thematically related earlier session)")

    return {"changelog": changelog, "n_checked": n_checked, "n_corrected": n_corrected, "n_cleared": n_cleared}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    result = find_and_fix(session_seeds)

    print(f"Checked {result['n_checked']} segments with a linked_past_session_ids entry.")
    print(f"Corrected (relinked to a thematically related session): {result['n_corrected']}")
    print(f"Cleared (no thematically related earlier session exists): {result['n_cleared']}")
    for line in result["changelog"][:20]:
        print("  " + line)
    if len(result["changelog"]) > 20:
        print(f"  ... and {len(result['changelog']) - 20} more")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote fixes to data/session_seeds.json.")


if __name__ == "__main__":
    main()
