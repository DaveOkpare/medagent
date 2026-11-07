"""Stop a conversation demanding a visit record it reads none of.

`mandatory_tools` is a claim about what answering a conversation requires. Ten segments require
`fetch_emr_visit` while citing no visit at all, and every one of them is a new case presentation --
a conversation about something the chart has never seen, which has no visit to pull up. Five
thousand two hundred and sixteen segments requiring a visit tool do cite a visit, so this is the
small residue rather than the convention.

The session's own `tool_list` is the union of what its segments require, so it is rebuilt wherever a
segment loses a tool, by `resample_inconsistent_segments.rebuild_session_tool_list` -- the same
function `conversation.plan_session` builds it with in the first place.

Found while building a pass to drop the twenty-four day visits still dated inside an overnight
stay: a test written for that work asserted this invariant and found it already broken, with
nothing to do with the visits. The deletion itself is not done, because retyping the sixteen
conversations reading those visits would leave their briefs quoting a summary the record no longer
holds, and `let_a_brief_open_as_the_conversation_it_describes` raises on them rather than rebuilding
-- their openers do not carry its template's closing words.

Usage:
    python src/sampling/let_a_conversation_reading_no_visit_not_demand_one.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_segment_cite_a_visit_about_its_own_topic import THE_VISIT_TOOLS
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}


def it_reads_no_visit(segment: Dict[str, Any]) -> bool:
    """Whether a conversation cites no visit of the chart.

    Args:
        segment: The segment.

    Returns:
        Whether it cites none.
    """
    return not (segment.get("linked_emr_event_indices") or [])


def the_visit_tools_withdrawn(record: Dict[str, Any]) -> int:
    """Take the visit tools off every conversation of a record that reads no visit, in place.

    Args:
        record: The patient's conversations, corrected in place.

    Returns:
        How many conversations lost a tool they had nothing to use it on.
    """
    sessions: List[Dict[str, Any]] = list(record.get("sessions") or ())
    withdrawn = 0
    for session in sessions:
        touched = False
        for segment in session.get("segments") or ():
            if not it_reads_no_visit(segment):
                continue
            held = list(segment.get("mandatory_tools") or ())
            kept = [tool for tool in held if tool not in THE_VISIT_TOOLS]
            if kept == held:
                continue
            segment["mandatory_tools"] = kept
            withdrawn += 1
            touched = True
        if touched:
            session["tool_list"] = rebuild_session_tool_list(
                session, session is (sessions[0] if sessions else None))
    return withdrawn


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Withdraw one cohort's unusable visit tools."""
    seeds_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    withdrawn = sum(the_visit_tools_withdrawn(record) for record in seeds.values())
    if withdrawn and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return {"a visit tool withdrawn from a conversation reading no visit": withdrawn} \
        if withdrawn else {}


def main() -> None:
    """Let no conversation demand a visit record it reads none of."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
