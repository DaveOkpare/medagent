"""
Backfills recall_past_conversations onto every existing segment's
mandatory_tools that already carries linked_past_session_ids -- the
derive_mandatory_tools rule added alongside the recall_past_conversations
tool only runs when a segment is freshly created or converted, so the
649 train / 40 eval segments that already had linked_past_session_ids
before that rule existed never picked it up. Caught while building the
statistical report's tool-call-frequency table: recall_past_conversations
showed up in 0 train segments and 3 eval segments (the eval ones were
touched afterward by grow_eval_underrepresented_categories.py), which is
the corpus visibly out of sync with its own generation rule rather than a
real "this tool is barely used" signal.

Pure field-append -- linked_past_session_ids, condition, severity, and
discussion_type are untouched, so expected_outcome/complexity/triage_category
need no re-derivation; only mandatory_tools and the owning session's
tool_list change.

Usage:
    python src/sampling/backfill_recall_tool_mandate.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.tools import AbstractTask
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def backfill(sessions_path: Path, dry_run: bool) -> int:
    """Adds the recall_past_conversations tool to every segment that needs it.

    Args:
        sessions_path: `session_seeds.json`/`session_seeds_eval.json` path, mutated in place.
        dry_run: If `True`, reports the count without writing.

    Returns:
        Number of segments backfilled.
    """
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    backfilled = 0
    touched_sessions = set()
    for mrn, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                if not seg.get("linked_past_session_ids"):
                    continue
                if AbstractTask.RECALL_PAST_CONVERSATIONS.value in seg["mandatory_tools"]:
                    continue
                seg["mandatory_tools"].append(AbstractTask.RECALL_PAST_CONVERSATIONS.value)
                backfilled += 1
                touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    if not dry_run:
        sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    return backfilled


def main() -> None:
    """Backfill the recall tool mandate across both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()

    for name, path in (("train", DATA_DIR / "session_seeds.json"), ("eval", DATA_DIR / "session_seeds_eval.json")):
        n = backfill(path, arguments.dry_run)
        print(f"  {name}: {n} segments backfilled" + (" (--dry-run, not written)" if arguments.dry_run else f", wrote {path}"))


if __name__ == "__main__":
    main()
