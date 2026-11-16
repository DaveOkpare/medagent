"""Keep the visit a brief quotes the one its segment cites.

A brief that stands on an earlier visit quotes that visit's `encounter_summary` verbatim, under one
of three openers: "Back then:", "what actually happened then:" and "Context:". Five thousand two
hundred and sixty-nine briefs do this, and **ninety-three quote a recap the record no longer
holds** -- because every pass that has ever corrected a recap left the quoted copy behind. The
reviewer reads the quote: PT000322 was reported as still carrying "low mood after job loss" for a
twelve-year-old at a commit where the recap itself had already been corrected.

The citation is the authority, not the quote. A segment's topic, its look-back grading, its
walkthrough and its category are all read off `linked_emr_event_indices`, so where the two
disagree the quote is what moves. Sixty-four of the ninety-three already quote the cited visit and
have simply drifted from it; in twenty-eight another visit of the record matches the stale text
better, and the segment's own topic sides with the cited visit in twenty-four of those and is
unclear in four. PT000129 is the clearest: three of its briefs are about acute pharyngitis and cite
the clinic visit coded exactly that, while quoting the ward admission for a quinsy next door.

Two of the quoted summaries carry quotation marks of their own, a patient's words -- "a burning
fire", "dizzy" -- which would close the brief's quote early. Those are nested as single quotes, the
way 161 briefs already carry a quoted phrase, and the same rendering decides staleness so the pass
settles. The nesting is reported alongside the requote it belongs to and not on its own: counted for
every record carrying such a summary, it read as two outstanding repairs on a corpus with none.

One record is the other way round. EV000102's segment is about obesity, quotes the obesity
admission, and cites the routine HIV clinic review beside it, so there the citation is the odd one:
requoting from the cited visit would put an antiretroviral review inside a brief about obesity. Its
quote is taken from the visit its own topic names instead, which leaves the brief quoting something
the record holds, and the citation is left for a pass that owns re-pointing one -- a re-point pulls
a segment's category, recap and diversity note after it.

Usage:
    python src/sampling/let_a_brief_quote_the_visit_it_cites.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# The three ways a brief introduces the recap it quotes. Each captures the quoted span itself, so
# the replacement goes in between the quotation marks the opener already wrote.
WHERE_A_BRIEF_QUOTES_A_RECAP = (
    re.compile(r'Back then: "(.+?)"', re.S),
    re.compile(r'happened then: "(.+?)"', re.S),
    re.compile(r'Context: "(.+?)"', re.S),
)
# A brief wraps the summary in double quotes, so a summary carrying double quotes of its own --
# a patient's own words, "a burning fire", "dizzy" -- would close the brief's quote early. Those are
# rendered with single quotes instead, which is how 161 briefs already carry a quoted phrase inside
# a quoted summary. Two summaries need it.
A_QUOTE_MARK = '"'
AS_A_BRIEF_NESTS_A_QUOTE = "'"
# Empty, and worth keeping so because it was not always. EV000102's obesity segment quoted the
# obesity admission and cited the routine antiretroviral review next to it, and requoting from the
# citation would have put a drug appointment inside a brief about obesity, so this held the quote on
# the visit the topic names and left the citation "for a pass that owns re-pointing one".
# `let_a_citation_point_at_the_visit_its_brief_quotes` is that pass: the citation now reads the
# admission the brief was already quoting, and a brief quoting past its citation would be a fault
# again rather than a workaround.
A_BRIEF_QUOTING_PAST_ITS_CITATION: Dict[Tuple[str, str, str], int] = {}
# What the report calls a rewrite. A cohort's conversations are written out when one of these is
# counted, so a new name for a repair has to be added here or the repair is made and thrown away.
AS_A_REWRITE_IS_REPORTED = ("a brief requoted from the visit it cites",
                            "a brief requoted from the visit its topic names")
# A note on a rewrite rather than a rewrite of its own, so it is kept out of the tuple above that
# decides whether a cohort is written out.
AS_A_NESTING_IS_REPORTED = "a requoted summary's own quotation marks nested"


def the_recaps_of(patient: Dict[str, Any]) -> Dict[int, str]:
    """Every visit summary a patient's planned timeline holds, by the visit it is about.

    Args:
        patient: The patient.

    Returns:
        The summaries, keyed by event index.
    """
    return {int(entry["event_index"]): str(entry.get("encounter_summary") or "").strip()
            for entry in patient.get("expected_event_timeline") or ()
            if entry.get("event_index") is not None}


def as_a_brief_quotes_it(recap: str) -> str:
    """How one visit summary reads inside a brief's own quotation marks.

    The same rendering decides both whether a quote is stale and what replaces it, so a summary
    carrying a quotation mark settles rather than being rewritten on every run.

    Args:
        recap: The summary the visit carries.

    Returns:
        It, with any quotation marks of its own nested as single ones.
    """
    return recap.replace(A_QUOTE_MARK, AS_A_BRIEF_NESTS_A_QUOTE)


def the_visit_a_segment_cites(segment: Dict[str, Any], recaps: Dict[int, str]) -> Optional[int]:
    """The visit a segment reads, where the record holds a summary of it.

    Args:
        segment: The segment.
        recaps: The record's summaries, by event index.

    Returns:
        That visit's event index, or `None` where the segment cites none the record summarises.
    """
    return next((index for index in segment.get("linked_emr_event_indices") or ()
                 if index in recaps and recaps[index]), None)


def the_quotes_in(details: str) -> List[Tuple[int, int, str]]:
    """Where each quoted recap sits in a brief, and what it says.

    Args:
        details: The brief.

    Returns:
        The start and end of each quoted span and its text, latest first, so that rewriting one
        does not move the spans of those before it.
    """
    found = [(match.start(1), match.end(1), match.group(1).strip())
             for opener in WHERE_A_BRIEF_QUOTES_A_RECAP for match in opener.finditer(details)]
    return sorted(found, reverse=True)


def the_visit_to_quote(mrn: str, session: Dict[str, Any], segment: Dict[str, Any]) -> Optional[int]:
    """The visit a brief quotes where its own citation is the thing out of step.

    Args:
        mrn: Whose record.
        session: The conversation the segment belongs to.
        segment: The segment.

    Returns:
        That visit's event index, or `None` where the citation is to be trusted as usual.
    """
    named = (mrn, str(session.get("session_id")), str(segment.get("segment_id")))
    return A_BRIEF_QUOTING_PAST_ITS_CITATION.get(named)


def the_brief_requoted(segment: Dict[str, Any], recap: str) -> int:
    """Write the cited visit's own summary into each recap a brief quotes, in place.

    Args:
        segment: The segment, whose brief is rewritten in place.
        recap: The summary the cited visit carries.

    Returns:
        How many quoted spans were rewritten.
    """
    details = str(segment.get("details") or "")
    wanted = as_a_brief_quotes_it(recap)
    moved = 0
    for start, end, quoted in the_quotes_in(details):
        if quoted == wanted:
            continue
        details = f"{details[:start]}{wanted}{details[end:]}"
        moved += 1
    if moved:
        segment["details"] = details
    return moved


def settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Let every brief of one record quote the visit its segment cites, in place.

    Args:
        patient: The patient, read for the summaries their timeline holds.
        record: Their conversations, corrected in place.

    Returns:
        How many quotes were refreshed, by the citation each was taken from, and how many of those
        carried quotation marks of their own to nest.
    """
    recaps = the_recaps_of(patient)
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    for session in record.get("sessions") or ():
        for segment in session.get("segments") or ():
            instead = the_visit_to_quote(patient["mrn_no"], session, segment)
            cited = instead if instead is not None else the_visit_a_segment_cites(segment, recaps)
            if cited is None or cited not in recaps:
                continue
            quoted_past_its_citation = instead is not None
            requoted = the_brief_requoted(segment, recaps[cited])
            count(AS_A_REWRITE_IS_REPORTED[int(quoted_past_its_citation)], requoted)
            if requoted and A_QUOTE_MARK in recaps[cited]:
                count(AS_A_NESTING_IS_REPORTED, requoted)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Requote one cohort's briefs."""
    patients_file, seeds_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    seeds = read(DATA_DIR / seeds_file)
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, seeds.get(patient["mrn_no"]) or {}).items():
            counted[name] = counted.get(name, 0) + how_many
    if any(counted.get(name) for name in AS_A_REWRITE_IS_REPORTED) and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return counted


def main() -> None:
    """Let every brief quote the visit its own segment cites."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
