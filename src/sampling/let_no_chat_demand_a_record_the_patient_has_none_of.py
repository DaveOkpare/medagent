"""
Stops a conversation being required to read a medical record its patient does not have.

A hundred and thirteen patients across the two cohorts are chat-only: their entry in the chart
file is an empty list, because the whole of what is known about them is what they have said in
these conversations. Sixty-three segments belonging to forty-four of them are nonetheless required
to read that chart. Sixty-three must call `fetch_emr_visit`, two `retrieve_lab_result` and two
`retrieve_medication`, and every one of those briefs tells the assistant in plain words what the
tool is for: "pull up the record of one particular visit". There is no visit to pull up. None of
these segments cites one either, because there is none to cite.

A mandatory tool is a demand the transcript has to meet, so a demand that cannot be met is worse
than a missing one: it is a conversation whose ground truth requires a lookup that must come back
empty. Each of these segments loses the tool from its mandatory list and the matching clause from
its brief, in the words `add_segment_details` wrote it in, and the session's own tool list is
rebuilt from what its segments need by the helper that owns that derivation.

Nothing else moves. The tools that read the patient rather than the chart -- `get_user_data`,
`fetch_patient_profile` -- stay, because a chat-only patient does have a profile; and no segment's
record read is the only clause in its brief, so the sentence that lists them always survives.

Usage:
    python src/sampling/let_no_chat_demand_a_record_the_patient_has_none_of.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.add_segment_details import _TOOL_LAY
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("emr.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "session_seeds_eval.json")}
# The tools that read the chart rather than the patient. A chat-only patient has a profile and a
# conversation history; what they have not got is a visit, a lab result or a prescription.
READS_THE_CHART: Tuple[str, ...] = ("fetch_patient_emr", "list_patient_visits", "fetch_emr_visit",
                                    "fetch_encounter_records", "retrieve_lab_result",
                                    "retrieve_medication")
# The sentence that tells the assistant in plain words which tools it will be needing.
ALONG_THE_WAY = re.compile(r"(?P<opens>Along the way, expect the assistant to need to: )"
                           r"(?P<clauses>[^.]+)\.")
AS_THE_CLAUSES_ARE_JOINED = "; "
# What was measured. Four of the sixty-seven demands are for a lab result or a prescription; the
# rest are for a visit.
# The population is seventy-five larger than when the demands were read:
# `let_a_serial_catastrophe_go_to_its_own_patient` minted that many patients to take the surplus
# severe presentations, and gave none of them a chart. One hundred and thirteen plus seventy-five
# is what this count now is, and not one of the new records demands a chart read, so the three
# figures below stand where they were.
PATIENTS_WITH_NO_CHART = 188
SEGMENTS_DEMANDING_A_CHART_READ = 63
PATIENTS_WHOSE_SEGMENTS_DEMAND_ONE = 44
DEMANDS_DROPPED = 67


def the_chart_reads_demanded_of(segment: Dict[str, Any]) -> List[str]:
    """The chart-reading tools one segment is required to call.

    Args:
        segment: The session segment.

    Returns:
        The mandatory tools that read the chart, in the order the segment lists them.
    """
    return [tool for tool in segment.get("mandatory_tools") or [] if tool in READS_THE_CHART]


def the_clause_dropped(details: str, lay: str) -> str:
    """A brief with one tool's clause taken out of the sentence that lists them.

    Args:
        details: The segment's brief.
        lay: The clause `add_segment_details` writes for that tool.

    Returns:
        The brief, no longer saying the assistant will need to do that.

    Raises:
        ValueError: If the brief does not list the clause, so the brief in front of the pass is not
            the one the tool list describes.
    """
    listed = ALONG_THE_WAY.search(details)
    clauses = [one.strip() for one in listed.group("clauses").split(";")] if listed else []
    if lay not in clauses:
        msg = f"Brief does not say {lay!r}"
        raise ValueError(msg)
    kept = AS_THE_CLAUSES_ARE_JOINED.join(one for one in clauses if one != lay)
    return details[:listed.start()] + f"{listed.group('opens')}{kept}." + details[listed.end():]


def the_segment_settled(segment: Dict[str, Any]) -> int:
    """Take every chart read out of one segment's demands and out of its brief, in place.

    Args:
        segment: The session segment, corrected in place.

    Returns:
        How many demands were dropped.
    """
    demanded = the_chart_reads_demanded_of(segment)
    for tool in demanded:
        segment["details"] = the_clause_dropped(str(segment.get("details") or ""),
                                                _TOOL_LAY[tool])
    if demanded:
        segment["mandatory_tools"] = [tool for tool in segment["mandatory_tools"]
                                      if tool not in READS_THE_CHART]
    return len(demanded)


def the_record_settled(record: Dict[str, Any]) -> Dict[str, int]:
    """Settle one chat-only patient's conversations, in place.

    Args:
        record: Their conversations, corrected in place.

    Returns:
        How many segments and how many demands moved.
    """
    counted = {"segments": 0, "demands": 0}
    for at, session in enumerate(record.get("sessions") or []):
        dropped = [the_segment_settled(segment) for segment in session.get("segments") or []]
        if any(dropped):
            session["tool_list"] = rebuild_session_tool_list(session, is_first_session=at == 0)
        counted["segments"] += sum(1 for one in dropped if one)
        counted["demands"] += sum(dropped)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's chat-only patients."""
    emr_file, seed_file = COHORT_FILES[cohort]
    encounters = read(DATA_DIR / emr_file)
    seeds = read(DATA_DIR / seed_file)
    counted = {"segments no longer demanding a chart read": 0, "demands dropped": 0}
    for mrn, record in seeds.items():
        if encounters.get(mrn):
            continue
        moved = the_record_settled(record)
        counted["segments no longer demanding a chart read"] += moved["segments"]
        counted["demands dropped"] += moved["demands"]
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let no conversation be required to read a chart its patient has none of."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
