"""
Points one citation at the visit its own brief quotes.

A conversation grounded in a past visit carries two statements of which visit that is: the
`linked_emr_event_indices` it cites, and the passage its brief quotes under "Back then:". Across
both cohorts they agree everywhere but once.

EV000102 is twenty-six and on antiretroviral therapy, and her record holds two visits: a five-night
admission fifteen months ago for "Severe obesity with suspected obesity hypoventilation", and a
routine ART clinic review forty-five days ago that found her well and recorded her weight as stable
at a body-mass index of 37.1. Her obesity conversation quotes the admission -- "progressive weight
gain with knee pain and snoring over about 2 years... Diagnosed with Severe obesity with suspected
obesity hypoventilation" -- and cites the clinic review.

`let_the_segment_cite_a_visit_about_its_own_topic` reads a citation against the topic and leaves
this one, correctly: the review records the obesity too, so it is not a visit with nothing to do
with the topic. And the passes that hold a brief to the visit it cites leave it as well, because
re-quoting from the citation would move the brief onto the ART review and make an obesity
conversation read the record of a well patient's drug appointment. The brief is right and the
citation is what moves.

Usage:
    python src/sampling/let_a_citation_point_at_the_visit_its_brief_quotes.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("session_seeds.json", "segment_details.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "segment_details_eval.json",
                         "patient_eval.json")}

# The passage a brief quotes from the visit it is about.
WHAT_IT_QUOTES = re.compile(r'"([^"]{60,})"')
# How much of that passage has to be the visit's own summary for the brief to be reading it.
ENOUGH_OF_THE_SUMMARY = 60

CITATIONS_READ = 1
BRIEFS_QUOTING_A_VISIT_THEY_DO_NOT_CITE = 1


class AsTheCitationShouldRead(NamedTuple):
    """One conversation, the visit it cites and the visit its own brief quotes."""

    mrn: str
    cohort: str
    session: str
    segment: str
    was: Tuple[int, ...]
    instead: Tuple[int, ...]


AS_THE_CITATION_SHOULD_READ: Tuple[AsTheCitationShouldRead, ...] = (
    AsTheCitationShouldRead("EV000102", "eval", "S-002", "SEG-01", (2,), (1,)),
)


def the_visit_a_brief_quotes(brief: str, timeline: Dict[int, str]) -> List[int]:
    """Which visits of a record a brief quotes the summary of.

    Args:
        brief: The segment's own prose.
        timeline: Each visit's planned summary, keyed by its event index.

    Returns:
        The event indices whose summary the brief quotes, which is normally one.
    """
    quoted = WHAT_IT_QUOTES.search(brief or "")
    if not quoted:
        return []
    said = quoted.group(1)[:ENOUGH_OF_THE_SUMMARY]
    return sorted(index for index, summary in timeline.items() if said in summary)


def the_citation_settled(segment: Dict[str, Any], row: AsTheCitationShouldRead) -> bool:
    """Point one conversation's citation at the visit its brief quotes, in place.

    Args:
        segment: The conversation, corrected in place.
        row: The citation it carries and the one it should.

    Returns:
        Whether the citation was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the segment cites neither.
    """
    standing = segment.get("linked_emr_event_indices")
    cited = tuple(int(one) for one in re.findall(r"\d+", str(standing))) if standing else ()
    if cited == row.instead:
        return False
    if cited != row.was:
        msg = (f"{row.mrn} {row.session}/{row.segment}: cites {cited}, neither the citation "
               f"measured nor the one settled")
        raise ValueError(msg)
    segment["linked_emr_event_indices"] = list(row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Point one cohort's citations at the visits their briefs quote.

    Raises:
        ValueError: If a measured conversation is no longer in the cohort.
    """
    seed_file, _brief_file, _patient_file = COHORT_FILES[cohort]
    path = DATA_DIR / seed_file
    seeds = read(path)
    written = 0
    for row in AS_THE_CITATION_SHOULD_READ:
        if row.cohort != cohort:
            continue
        session = next((one for one in (seeds.get(row.mrn) or {}).get("sessions") or []
                        if one.get("session_id") == row.session), None)
        segment = next((one for one in (session or {}).get("segments") or []
                        if one.get("segment_id") == row.segment), None)
        if segment is None:
            msg = f"No {row.session}/{row.segment} of {row.mrn}"
            raise ValueError(msg)
        written += the_citation_settled(segment, row)
    if written and not dry_run:
        write(path, seeds)
    return {"a citation pointed at the visit its brief quotes": written} if written else {}


def main() -> None:
    """Let every citation name the visit its own brief reads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
