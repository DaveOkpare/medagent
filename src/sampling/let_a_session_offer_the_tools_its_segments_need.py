"""
Takes off every session the tools a segment it no longer holds used to need.

A session announces a `tool_list`, and that list is derived rather than written: it is the union of
its segments' `mandatory_tools` in the order the session first needs them, plus the recall of past
conversations on every session but a patient's first. `rebuild_session_tool_list` is that
derivation, and `test_a_session_asks_for_the_tools_its_segments_need` holds every session to it.

Two hundred and twenty-two sessions no longer match it, and none of them did before
`let_a_serial_catastrophe_go_to_its_own_patient` ran: the derivation held for every session in the
corpus at the commit before it. Moving a segment to a patient of its own leaves the session it came
from offering the tools that segment needed, and nothing recomputed the list afterwards. PT000004's
fifth session is the plain case: it held a pre-travel advice segment and a priapism, the priapism
went to a record of its own, and the session still offers `log_triage_outcome` and
`update_user_data` -- which the pre-travel advice does not call -- while the two tools it does call
stand. PT000004's twenty-fourth lost four that way, and PT000034's fifth four including the image
analysis of a segment no longer there.

A handful differ only in the order the tools are listed, which matters because the derivation puts
them in the order the session first needs them and a consumer reading the list in order is reading
which tool comes up when. A session that lost its first segment has the tools of its second
standing in front.

Nothing follows a list that loses a tool. A brief states the tools its own segment must call, from
that segment's `mandatory_tools`, and those are untouched here: this pass recomputes the session's
offer from them rather than the other way about. The supplementary offer a session makes alongside
is a separate field with a pass of its own and is not read here.

Usage:
    python src/sampling/let_a_session_offer_the_tools_its_segments_need.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}

# What was measured, as the docstring sets it out. A re-run finds nothing.
SESSIONS_OFFERING_A_TOOL_NO_SEGMENT_NEEDS = 222
# And what it was before the relocation, which is what makes the two hundred and twenty-two its
# loose end rather than a reading this pass is the first to take.
SESSIONS_ADRIFT_BEFORE_THE_RELOCATION = 0


def the_offer_settled(record: Dict[str, Any]) -> int:
    """Put every session of one record to the tools its own segments need, in place.

    Args:
        record: The patient's conversations, corrected in place.

    Returns:
        How many sessions changed.
    """
    settled = 0
    sessions = record.get("sessions") or []
    for session in sessions:
        needed = rebuild_session_tool_list(session, session is sessions[0])
        if session.get("tool_list") == needed:
            continue
        session["tool_list"] = needed
        settled += 1
    return settled


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's session tool lists."""
    path = DATA_DIR / SEED_FILES[cohort]
    seeds = read(path)
    settled = sum(the_offer_settled(record) for record in seeds.values())
    if settled and not dry_run:
        write(path, seeds)
    return {"a session offering the tools its own segments need": settled} if settled else {}


def main() -> None:
    """Let every session offer the tools its own segments need and no others."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
