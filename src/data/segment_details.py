"""Address every chat brief by its own triple, and keep the briefs in a file of their own.

A chat segment's `details` is the director's brief the conversation generator reads. Measured
today it runs to 39.8M characters over 16,672 segments -- 60% of `session_seeds.json` and 57% of
`session_seeds_eval.json` -- so rewriting each brief into a unique full story makes both files
bigger rather than smaller, and `session_seeds.json` is already 57.6 MB against GitHub's 50 MB
recommendation. The briefs therefore get a file of their own, and the conversations keep a link.

The triple is the only safe address. `segment_id` takes four distinct values across the 14,222
segments of the main cohort, 8,544 of them `SEG-01`, and `session_id` forty-five, so neither names
a segment on its own; the triple `PT000017|S-019|SEG-01` is distinct for every one of the 16,672.
It is also the address `write_generated_details.py` already keys its merges by.

`the_briefs_unlinked` takes the briefs out and leaves a `details_id` behind, and
`the_briefs_relinked` puts them back. The pair round-trips, so a rewrite can be stored, inspected
and graded in a file of its own and then joined into the file all 452 reading sites already read.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

DATA_DIR = Path(__file__).resolve().parent
# Each cohort's conversations, and the file its briefs live in.
COHORT_FILES = {"main": ("session_seeds.json", "segment_details.json"),
                "eval": ("session_seeds_eval.json", "segment_details_eval.json")}
# What separates the three parts of a brief's address. No record number, session id or segment id
# contains it, so an address splits back into exactly the triple it was built from.
BETWEEN_THE_PARTS_OF_AN_ADDRESS = "|"
THE_BRIEF_ITSELF = "details"
A_LINK_TO_THE_BRIEF = "details_id"


def as_a_details_id(mrn: str, session_id: str, segment_id: str) -> str:
    """The address of one segment's brief.

    Args:
        mrn: Whose record.
        session_id: Which conversation of that record.
        segment_id: Which segment of that conversation.

    Returns:
        The three joined, as `PT000017|S-019|SEG-01`.

    Raises:
        ValueError: If a part carries the separator, which would make the address ambiguous.
    """
    parts = (str(mrn), str(session_id), str(segment_id))
    carrying = [part for part in parts if BETWEEN_THE_PARTS_OF_AN_ADDRESS in part]
    if carrying:
        msg = f"an address cannot be built from {carrying}: each part would split in two"
        raise ValueError(msg)
    return BETWEEN_THE_PARTS_OF_AN_ADDRESS.join(parts)


def every_segment_of(seeds: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every segment of one cohort's conversations, each paired with its own address.

    Args:
        seeds: The cohort's conversations, keyed by record number.

    Returns:
        One `{"details_id": ..., "segment": ...}` per segment, the segment itself being the
        object held in `seeds`, so a caller can correct it in place.
    """
    addressed = []
    for mrn, held in seeds.items():
        for session in held.get("sessions") or ():
            for segment in session.get("segments") or ():
                addressed.append({
                    A_LINK_TO_THE_BRIEF: as_a_details_id(mrn, session["session_id"],
                                                         segment["segment_id"]),
                    "segment": segment})
    return addressed


def the_segments_by_address(seeds: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Every segment of one cohort's conversations, by the address that names it.

    Args:
        seeds: The cohort's conversations.

    Returns:
        The segments themselves, so a caller can correct one in place.
    """
    return {addressed[A_LINK_TO_THE_BRIEF]: addressed["segment"]
            for addressed in every_segment_of(seeds)}


def every_brief_of(seeds: Dict[str, Any]) -> Dict[str, str]:
    """Every brief one cohort's conversations hold, by address, changing nothing.

    Args:
        seeds: The cohort's conversations.

    Returns:
        The briefs, by address. A segment holding no brief is left out.
    """
    return {addressed[A_LINK_TO_THE_BRIEF]: addressed["segment"][THE_BRIEF_ITSELF]
            for addressed in every_segment_of(seeds)
            if isinstance(addressed["segment"].get(THE_BRIEF_ITSELF), str)}


def the_briefs_unlinked(seeds: Dict[str, Any]) -> Dict[str, str]:
    """Take the briefs out of one cohort's conversations, leaving a link, in place.

    Args:
        seeds: The cohort's conversations, corrected in place.

    Returns:
        The briefs that were taken out, by address.
    """
    taken = {}
    for addressed in every_segment_of(seeds):
        segment = addressed["segment"]
        if not isinstance(segment.get(THE_BRIEF_ITSELF), str):
            continue
        details_id = addressed[A_LINK_TO_THE_BRIEF]
        taken[details_id] = segment.pop(THE_BRIEF_ITSELF)
        segment[A_LINK_TO_THE_BRIEF] = details_id
    return taken


def the_briefs_relinked(seeds: Dict[str, Any], briefs: Dict[str, str]) -> int:
    """Put briefs back into the conversations that link to them, in place.

    A segment is given the brief its own address names, so a reordered or partial set of briefs
    still lands correctly and anything missing is reported rather than silently skipped.

    Args:
        seeds: The cohort's conversations, corrected in place.
        briefs: The briefs, by address.

    Returns:
        How many segments were given a brief.

    Raises:
        ValueError: If a brief names an address the conversations do not hold.
    """
    held = the_segments_by_address(seeds)
    unknown = sorted(set(briefs) - set(held))
    if unknown:
        msg = (f"{len(unknown)} brief(s) name a segment these conversations do not hold, "
               f"starting {unknown[:3]}")
        raise ValueError(msg)
    for details_id, written in briefs.items():
        segment = held[details_id]
        segment[THE_BRIEF_ITSELF] = written
        segment.pop(A_LINK_TO_THE_BRIEF, None)
    return len(briefs)


def read(cohort: str) -> Dict[str, Any]:
    """One cohort's conversations, with every brief its own file holds joined back in.

    This is what a reader would read through once the briefs live in their own file, and what
    `briefs.run split` reads back to prove the briefs it took out come back unchanged.

    Args:
        cohort: `main` or `eval`.

    Returns:
        The conversations as every reader expects them, brief included.

    Raises:
        KeyError: If the cohort is not one of the two.
        ValueError: If a stored brief names a segment the conversations do not hold.
    """
    seeds_file, briefs_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    path = DATA_DIR / briefs_file
    if path.exists():
        the_briefs_relinked(seeds, json.loads(path.read_text(encoding="utf-8")))
    return seeds
