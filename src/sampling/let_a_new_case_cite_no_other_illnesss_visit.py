"""Let a segment cite only a visit about its own illness, or none.

A new presentation is new by definition, so the record is not expected to hold it and a segment of that type
has no need of a link; one that has one should cite the visit that recorded its own illness (a dispatch cites the
bed that its ambulance sent the patient to). Three segments cite a visit about another illness altogether, each
read by hand against the chart and the brief:

- PT000167 S-009: an unexplained bleeding triage citing a uraemic encephalopathy admission 420 days before.
- EV000357 S-001: a septic shock dispatch citing an eclampsia admission eight months before, the patient's only
  visit.
- EV000229 S-001 SEG-02: a severe dehydration with hypovolaemic shock presentation "contextually grounded in a
  past visit" whose brief quotes a severe traumatic brain injury admission ("Back then: Nakato was admitted
  to intensive care with unconsciousness after a high-impact road crash"). That type must cite a visit, and
  the chart holds one of the same illness: an acute gastroenteritis three years before the session.

The first two clear the link, which a new case is always allowed. The third moves to the gastroenteritis visit,
and the brief's "Back then" is quoted again by `let_a_brief_quote_the_visit_it_cites`. Three more dispatches are left: a typhoid fever beside a dengue admission (PT000047), a severe
burns beside a hypoglycaemic coma (EV000060) and a brain injury beside a watery diarrhoea (EV000062). They are
wrong by the strict test, but the viewer's `same_condition` ties them on "fever" and "severe", its
`emergency_visit_unlinked` demands the citation back, and `let_the_chat_cite_the_visit_it_is_about` restores it;
the viewer's stop words are not this pass's to move (adding them broke seven pinned censuses). Thirteen other new cases
cite a visit the strict name test calls another illness and are left: a scorpion sting beside a scorpion
envenomation, an anthrax cluster beside a suspected cutaneous anthrax, comorbidity citations of the kind
`let_the_segment_cite_a_visit_about_its_own_topic` allows ("two visits are what a multimorbid consultation
reads"), and an altered mental state beside the asthma admission it followed from. The brief's other clauses and
the held-out cohort's difficulty follow from `let_the_brief_say_what_the_segment_holds` and
`let_every_graded_session_be_scored_on_todays_corpus`; run them after this one.

Usage:
    python src/sampling/let_a_new_case_cite_no_other_illnesss_visit.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

from data.corpus_files import read, write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}


class AsTheLinksShouldRead(NamedTuple):
    """One segment read by hand: the visits it cited and the visits it cites."""

    mrn: str
    session: str
    segment: str
    was: Tuple[int, ...]
    instead: Tuple[int, ...]


AS_THE_LINKS_SHOULD_READ: Tuple[AsTheLinksShouldRead, ...] = (
    AsTheLinksShouldRead("PT000167", "S-009", "SEG-01", (21,), ()),
    AsTheLinksShouldRead("EV000357", "S-001", "SEG-01", (1,), ()),
    AsTheLinksShouldRead("EV000229", "S-001", "SEG-02", (12,), (6,)),
)


def segment_of(record: Dict[str, Any], row: AsTheLinksShouldRead) -> Dict[str, Any]:
    """The segment a row names.

    Args:
        record: The patient's conversations.
        row: The reading by hand.

    Returns:
        The segment.

    Raises:
        ValueError: If the record holds no such segment.
    """
    for sitting in record.get("sessions") or []:
        if sitting.get("session_id") != row.session:
            continue
        for segment in sitting.get("segments") or []:
            if segment.get("segment_id") == row.segment:
                return segment
    msg = f"{row.mrn} holds no {row.session}/{row.segment}"
    raise ValueError(msg)


def links_settled(seeds: Dict[str, Any]) -> int:
    """Bring every segment a row names to the visits it should cite, in place.

    Args:
        seeds: One cohort's conversations, corrected in place.

    Returns:
        How many segments changed.

    Raises:
        ValueError: If a segment cites neither what the row says it did nor what it now should.
    """
    changed = 0
    for row in AS_THE_LINKS_SHOULD_READ:
        if row.mrn not in seeds:
            continue
        segment = segment_of(seeds[row.mrn], row)
        held = tuple(segment["linked_emr_event_indices"])
        if held == row.instead:
            continue
        if held != row.was:
            msg = f"{row.mrn} {row.session}/{row.segment} cites {held}, which is neither {row.was} nor {row.instead}"
            raise ValueError(msg)
        segment["linked_emr_event_indices"] = list(row.instead)
        changed += 1
    return changed


def settle(dry_run: bool) -> Dict[str, int]:
    """Settle the links of both cohorts.

    Args:
        dry_run: Report without writing.

    Returns:
        How many segments changed, by cohort.
    """
    report: Dict[str, int] = {}
    for cohort, filename in SEED_FILES.items():
        seeds = read(DATA_DIR / filename)
        report[cohort] = links_settled(seeds)
        if report[cohort] and not dry_run:
            write(DATA_DIR / filename, seeds)
    return report


def main() -> None:
    """Let every new case cite only a visit about its own illness."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(settle(arguments.dry_run)))


if __name__ == "__main__":
    main()
