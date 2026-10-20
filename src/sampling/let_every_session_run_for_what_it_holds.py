"""
Makes every session's stated length the length its segments actually add up to.

A session carries a total number of turns and its segments each carry an estimate of their own,
and the corpus's rule is that the total is the sum of those estimates and that the sum sits
between forty and a hundred. The planned length a session was negotiated to is a separate figure
and is left where it is unless an estimate has grown past it.
Composing a conversation for a new patient, moving a segment out of a session and renegotiating
what is left all put the two out of step, and a reader comparing them finds a session that says it
runs for fifty-two turns while its segments add up to forty-seven.

Where the sum is short of the band the segments are stretched to reach it rather than the total
being written over, because the total is the derived figure and the segments are what the
conversation is; where the sum is over, they are scaled back in the same proportion.

Run this last.

Usage:
    python src/sampling/let_every_session_run_for_what_it_holds.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.apply_conversation_length import MAX_TOTAL_TURNS, MIN_TOTAL_TURNS

DATA_DIR = ROOT / "data"
SEED_FILES = ("session_seeds.json", "session_seeds_eval.json")


def the_turns_add_up(session: Dict[str, Any]) -> bool:
    """Make one session's total the exact sum of its segments', inside the band, in place.

    Args:
        session: The session, corrected in place.

    Returns:
        Whether anything changed.
    """
    segments = session.get("segments") or []
    if not segments:
        return False
    before = (session.get("total_turns"),
              [segment.get("estimated_turns") for segment in segments])
    total = sum(int(segment.get("estimated_turns") or 0) for segment in segments)
    if total < MIN_TOTAL_TURNS:
        short = MIN_TOTAL_TURNS - total
        for position, segment in enumerate(segments):
            share = short // len(segments) + (1 if position < short % len(segments) else 0)
            segment["estimated_turns"] = int(segment.get("estimated_turns") or 0) + share
            segment["planned_turns"] = max(int(segment.get("planned_turns") or 0),
                                           segment["estimated_turns"])
    elif total > MAX_TOTAL_TURNS:
        for segment in segments:
            segment["estimated_turns"] = max(
                int(int(segment.get("estimated_turns") or 0) * MAX_TOTAL_TURNS / total), 1)
            segment["planned_turns"] = max(int(segment.get("planned_turns") or 0),
                                           segment["estimated_turns"])
    session["total_turns"] = sum(int(segment.get("estimated_turns") or 0)
                                 for segment in segments)
    return before != (session["total_turns"],
                      [segment.get("estimated_turns") for segment in segments])


def _run(dry_run: bool) -> Dict[str, int]:
    """Make every session run for what it holds."""
    counted: Dict[str, int] = {}
    for name in SEED_FILES:
        path = DATA_DIR / name
        seeds = json.loads(path.read_text(encoding="utf-8"))
        changed = sum(1 for record in seeds.values()
                      for session in record.get("sessions") or []
                      if the_turns_add_up(session))
        if changed:
            counted[name] = changed
            if not dry_run:
                write(path, seeds)
    return counted


def main() -> None:
    """Let every session run for what it holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_run(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
