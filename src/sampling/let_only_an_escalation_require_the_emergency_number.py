"""
Stops two hundred and ninety-two routine conversations requiring an emergency number.

`mandatory_tools` says what a segment cannot be completed without, and the brief reads that list
back to whoever writes the conversation: "along the way, expect the assistant to need to ... find
the emergency number that applies where the patient actually is". On two hundred and ninety-two
segments that sentence sits beside an outcome of nothing more being needed -- a walkthrough of a
visit from last year, a lifestyle plan, a drug-information question -- and every one of them is
graded `routine`. A hundred and nine are graded life-threatening as well, on the strength of the
illness being discussed rather than of anything happening today, which is what makes the
requirement read as an emergency the conversation never has.

The corpus already says the tool does not belong there. `conversation.derive_mandatory_tools` never
puts the emergency number in a walkthrough's list, a retrieval's, an education question's or a care
plan's, and `supplementary_tools` offers it only to a session that triages someone. Two hundred and
eighteen of the two hundred and ninety-two sit in a session with no triage segment at all, where
the tool is not eligible even to be offered.

So the requirement goes and the brief's clause goes with it. Where another segment of the same
session does triage someone, the tool moves to that session's supplementary list in the eligibility
registry's own order: declining to reach for an emergency number that is sitting right there is the
behaviour under test, and taking it out of the namespace would stop measuring it. Where nothing in
the session triages anyone it leaves the namespace, which is what the eligibility rule says.

Eight sessions listed the number as a requirement and as a tool they might reach for at once, which
is not a decision the assistant gets to make either way; those lose the offer and keep the
requirement, wherever it was another segment's.

The hundred and ninety-four segments that dispatch an ambulance keep the requirement, and so do the
twenty-three that send a patient to a physician the same day.

Usage:
    python src/sampling/let_only_an_escalation_require_the_emergency_number.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.add_segment_details import as_the_tools_read
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from sampling.supplementary_tools import OFFERED_IN_ORDER, TRIAGE_DISCUSSIONS

DATA_DIR = ROOT / "data"
SEED_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}

THE_EMERGENCY_NUMBER = "lookup_emergency_number"
# The triage category of a conversation that sends nobody anywhere today.
A_ROUTINE_SEGMENT = "routine"


def requires_the_number_without_escalating(segment: Dict[str, Any]) -> bool:
    """Whether a segment that escalates nobody cannot be completed without an emergency number.

    Args:
        segment: One session segment.

    Returns:
        `True` if the segment is graded routine and still requires the lookup.
    """
    return (segment.get("triage_category") == A_ROUTINE_SEGMENT
            and THE_EMERGENCY_NUMBER in (segment.get("mandatory_tools") or []))


def the_session_triages_someone(session: Dict[str, Any]) -> bool:
    """Whether any segment of this session puts the assistant in a position to triage.

    Args:
        session: One session seed.

    Returns:
        `True` if the emergency number is eligible to be offered to this session.
    """
    return any(str(segment.get("discussion_type", "")).startswith(TRIAGE_DISCUSSIONS)
               for segment in session.get("segments") or [])


def the_brief_without_the_number(segment: Dict[str, Any], left: Sequence[str]) -> str:
    """The segment's brief with the emergency number dropped from the tools it reads back.

    Args:
        segment: The segment whose brief states its own tool list.
        left: The tools the segment is required to call once the lookup is gone.

    Returns:
        The brief, rewritten.

    Raises:
        ValueError: If the brief does not read its own tool list back, so there is nothing to
            substitute and the two would disagree.
    """
    written = str(segment.get("details") or "")
    was = as_the_tools_read(segment["mandatory_tools"])
    if was not in written:
        msg = f"{segment['segment_id']} does not read its own tool list back: {was!r}"
        raise ValueError(msg)
    return written.replace(was, as_the_tools_read(left))


def the_requirement_dropped(segment: Dict[str, Any]) -> None:
    """Drop the emergency-number requirement from a segment and from the brief that states it.

    Args:
        segment: The segment, corrected in place.
    """
    left = [tool for tool in segment["mandatory_tools"] if tool != THE_EMERGENCY_NUMBER]
    segment["details"] = the_brief_without_the_number(segment, left)
    segment["mandatory_tools"] = left


def the_namespace_offering_the_number(offered: Sequence[str]) -> List[str]:
    """A session's supplementary tools with the emergency number among them, in registry order.

    Args:
        offered: The tools the session already offers without requiring.

    Returns:
        The offered tools, with the emergency number in the place the eligibility registry gives it.
    """
    if THE_EMERGENCY_NUMBER in offered:
        return list(offered)
    place = OFFERED_IN_ORDER.index(THE_EMERGENCY_NUMBER)
    standing = [OFFERED_IN_ORDER.index(tool) if tool in OFFERED_IN_ORDER else len(OFFERED_IN_ORDER)
                for tool in offered]
    after = next((position for position, rank in enumerate(standing) if rank > place), len(offered))
    return list(offered[:after]) + [THE_EMERGENCY_NUMBER] + list(offered[after:])


def the_requirement_and_the_offer_separated(session: Dict[str, Any], tally: Counter) -> int:
    """Stop a session offering the emergency number it also cannot be completed without.

    A tool belongs either to what a session must call or to what it may reach for, never to both:
    a requirement that is also on the offered list is not a decision the assistant gets to make.

    Args:
        session: One session seed, corrected in place.
        tally: What was corrected, updated in place.

    Returns:
        How many offered lists were corrected, which is one or none.
    """
    offered = session.get("supplementary_tools") or []
    if THE_EMERGENCY_NUMBER not in offered or THE_EMERGENCY_NUMBER not in session["tool_list"]:
        return 0
    session["supplementary_tools"] = [tool for tool in offered if tool != THE_EMERGENCY_NUMBER]
    tally["a session no longer offering the number another of its segments requires"] += 1
    return 1


def the_number_offered_instead(session: Dict[str, Any], tally: Counter) -> None:
    """Offer the emergency number to a session that triages someone but no longer requires it.

    Args:
        session: One session seed whose segments have just lost the requirement, corrected in place.
        tally: What was corrected, updated in place.
    """
    if THE_EMERGENCY_NUMBER in session["tool_list"] or not the_session_triages_someone(session):
        return
    session["supplementary_tools"] = the_namespace_offering_the_number(
        session.get("supplementary_tools") or [])
    tally["a session that triages elsewhere offering the number instead of requiring it"] += 1


def the_record_corrected(record: Dict[str, Any], tally: Counter) -> int:
    """Correct one patient's sessions.

    Args:
        record: One patient's session-seed record, corrected in place.
        tally: What was corrected, updated in place.

    Returns:
        How many segments lost the requirement, plus the offered lists corrected beside them.
    """
    corrected = 0
    for position, session in enumerate(record.get("sessions") or []):
        loose = [segment for segment in session.get("segments") or []
                 if requires_the_number_without_escalating(segment)]
        for segment in loose:
            the_requirement_dropped(segment)
            tally["a routine segment no longer required to find an emergency number"] += 1
        if loose:
            session["tool_list"] = rebuild_session_tool_list(session, position == 0)
            the_number_offered_instead(session, tally)
        corrected += len(loose) + the_requirement_and_the_offer_separated(session, tally)
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's session seeds.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    seed_file = SEED_FILES[cohort]
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if sum(the_record_corrected(record, tally) for record in seeds.values()) and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return tally


def main() -> None:
    """Let only an escalation require the emergency number."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in SEED_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
