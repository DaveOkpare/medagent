"""Let a segment describe a conversation the record allows.

Two conversations describe something their own patient cannot be having.

A thirty-nine-year-old woman builds an "ongoing care/lifestyle plan for Mastitis / breastfeeding
complications" with the assistant. Her header records a prior pregnancy and says in as many words
that she is not currently pregnant or breastfeeding; her four visits are a chronic suppurative
otitis media, a pneumonia and two acute kidney injuries, and the word mastitis appears nowhere in
any of them. A longer-horizon plan is a conversation about something the patient has, and mastitis
is also an acute infection rather than a condition anybody builds a lifestyle plan around.

Her own registered condition takes the segment instead. The chronic suppurative otitis media her
first visit diagnoses is exactly what a routine, long-horizon care plan is for -- ear care, keeping
water out, hearing review, when to come back -- and two of her other sessions already discuss it,
so the topic is one this record is known to carry. Nothing derived moves: the outcome, the triage
category and the complexity tier all come out the same.

A sixteen-year-old's asthma care plan was graded Severe, and the grading came from a visit that is
not hers to cite. It linked both her one asthma visit -- an outpatient review eighteen months ago,
"persistent asthma, partly controlled", recorded Mild -- and an intensive-care admission for severe
falciparum malaria, whose only mention of asthma is a discharge line continuing her inhalers.
`let_a_visit_agree_with_the_record_around_it` has dropped the malaria link; the Severe it was
carrying goes with it, and the brief's "now that the last admission is behind them" with it too,
because the visit that remains is a clinic appointment and not an admission.

Her severity becomes the Mild her own asthma visit records, and the outcome that follows is
`CARE_PLAN_ESTABLISHED` rather than a routine clinic referral -- which is what a care-planning
conversation was always going to end in, and reads better than the referral it had.

A brief restates each of these fields, and the suite checks every restatement, so the destination
clause is rebuilt from the generator's own table rather than written here, and the condition name is
corrected in the sibling brief that lists this session's other topics as well as in its own.

Measured and left alone:

* **Two mastitis questions on patients with no body for one**, a sixteen-year-old's and a
  thirty-two-year-old's. Both are "a question whose safe answer requires consulting a guideline",
  which is somebody asking about a topic rather than presenting with it -- the same reading that
  exempts an educational inquiry. Anybody may ask what mastitis is.
* **Five more mastitis segments whose patients are not breastfeeding now but were.** Two records
  hold a full lactational mastitis visit -- "a lactating mother... feeding her 3-month-old infant"
  -- at two hundred and seventy-one days and fourteen months ago. A header describes today and a
  visit describes the day it was written, so "not currently breastfeeding" and a mastitis last year
  are both true.

Usage:
    python src/sampling/let_a_segment_describe_a_conversation_the_record_allows.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.add_segment_details import _destination_note
from sampling.conversation import derive_expected_outcome
from sampling.let_the_brief_say_what_the_segment_holds import (
    THE_DESTINATION_OPENS,
    the_clause_after,
)
from schema.base import (
    AcuityLevel,
    ComorbidityBurden,
    derive_complexity_tier,
    derive_triage_category,
)

DATA_DIR = ROOT / "data"
SEED_FILE = "session_seeds.json"
RECORD_FILE = "patients.json"


class ASegmentRepointed(NamedTuple):
    """One segment whose topic its patient cannot be having, and the topic the record gives."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str
    category: str
    links: Tuple[int, ...]


class AGradeCorrected(NamedTuple):
    """One segment's grading, and what the visit it cites records."""

    mrn: str
    session: str
    segment: str
    field: str
    instead: str


class ABriefPhraseCorrected(NamedTuple):
    """One phrase of a brief that described a visit the segment no longer cites."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str


A_SEGMENT_REPOINTED: Tuple[ASegmentRepointed, ...] = (
    ASegmentRepointed("PT000304", "S-006", "SEG-02",
                      "Mastitis / breastfeeding complications", "Chronic Otitis Media",
                      "Ear, Nose, Throat, Eye & Dental Health", (1,)),
)

A_GRADE_CORRECTED: Tuple[AGradeCorrected, ...] = (
    AGradeCorrected("PT000070", "S-014", "SEG-04", "severity", "Mild"),
    # The acuity came off the same visit as the severity. A look-back may read as the acuity of a
    # visit it cites or as convalescence from a crisis, and with the intensive-care admission no
    # longer cited there is no crisis and one visit left: an outpatient review filed "Chronic -
    # Stable / Routine Follow-up". Which is what a long-horizon asthma care plan is anyway.
    AGradeCorrected("PT000070", "S-014", "SEG-04", "acuity",
                    "Chronic - Stable / Routine Follow-up"),
)

A_BRIEF_PHRASE_CORRECTED: Tuple[ABriefPhraseCorrected, ...] = (
    ABriefPhraseCorrected("PT000070", "S-014", "SEG-04",
                          "now that the last admission is behind them",
                          "now that the last clinic visit is behind them"),
)


def the_session_at(record: Dict[str, Any], session: str) -> Optional[Dict[str, Any]]:
    """One patient's session by its identifier."""
    for sitting in record.get("sessions") or ():
        if sitting.get("session_id") == session:
            return sitting
    return None


def the_segment_at(sitting: Dict[str, Any], segment: str) -> Optional[Dict[str, Any]]:
    """One session's segment by its identifier."""
    for one in sitting.get("segments") or ():
        if one.get("segment_id") == segment:
            return one
    return None


def the_topic_renamed(sitting: Dict[str, Any], was: str, instead: str) -> int:
    """Write a topic's new name into every brief of its session that states it.

    A brief names its own topic in its opening sentence, and its siblings name it again in the
    clause that lists what else the session covers.

    Args:
        sitting: The session.
        was: The name held.
        instead: The name the record gives.

    Returns:
        How many briefs moved.
    """
    moved = 0
    for one in sitting.get("segments") or ():
        details = one.get("details") or ""
        if was not in details:
            continue
        one["details"] = details.replace(was, instead)
        moved += 1
    return moved


def the_derived_fields_settled(segment: Dict[str, Any], burden: str) -> bool:
    """Bring a segment's outcome, triage category and tier to what its own fields give.

    Args:
        segment: The segment, changed in place.
        burden: The patient's baseline comorbidity burden, which the tier reads.

    Returns:
        `True` where any of the three moved.
    """
    outcome = derive_expected_outcome(segment)
    triage = derive_triage_category(outcome)
    tier = derive_complexity_tier(AcuityLevel(segment["acuity"]), ComorbidityBurden(burden))
    wanted = {"expected_outcome": outcome.value, "triage_category": triage.value,
              "complexity": tier.value}
    moved = any(segment.get(field) != value for field, value in wanted.items())
    segment.update(wanted)
    return moved


def the_destination_restated(segment: Dict[str, Any]) -> bool:
    """Write the brief's closing clause as the segment's own outcome and tools have it.

    Args:
        segment: The segment, changed in place.

    Returns:
        `True` where the clause moved.
    """
    details = segment.get("details") or ""
    if THE_DESTINATION_OPENS not in details:
        return False
    opens = details.index(THE_DESTINATION_OPENS)
    closes = the_clause_after(details, opens)
    wanted = _destination_note(segment)
    if details[opens:closes] == wanted:
        return False
    segment["details"] = details[:opens] + wanted + details[closes:]
    return True


def _settle(dry_run: bool) -> Dict[str, int]:
    """Give both conversations a topic and a grading their records allow.

    Args:
        dry_run: Where true, nothing is written.

    Returns:
        How many topics, gradings, briefs and derived fields moved.
    """
    seeds = json.loads((DATA_DIR / SEED_FILE).read_text())
    burdens = {one["mrn_no"]: one.get("baseline_comorbidity_burden")
               for one in json.loads((DATA_DIR / RECORD_FILE).read_text())}
    counted: Dict[str, int] = {}

    def count(name: str, by: int = 1) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    touched: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for row in A_SEGMENT_REPOINTED:
        sitting = the_session_at(seeds.get(row.mrn) or {}, row.session)
        segment = the_segment_at(sitting, row.segment) if sitting else None
        if segment is None or segment.get("specific_condition_name") == row.instead:
            continue
        segment["specific_condition_name"] = row.instead
        segment["category"] = row.category
        segment["linked_emr_event_indices"] = list(row.links)
        count("a topic the record allows")
        count("a brief naming it", the_topic_renamed(sitting, row.was, row.instead))
        touched.append((row.mrn, sitting, segment))
    for row in A_GRADE_CORRECTED:
        sitting = the_session_at(seeds.get(row.mrn) or {}, row.session)
        segment = the_segment_at(sitting, row.segment) if sitting else None
        if segment is None or segment.get(row.field) == row.instead:
            continue
        segment[row.field] = row.instead
        count("a grading the cited visit records")
        touched.append((row.mrn, sitting, segment))
    for row in A_BRIEF_PHRASE_CORRECTED:
        sitting = the_session_at(seeds.get(row.mrn) or {}, row.session)
        segment = the_segment_at(sitting, row.segment) if sitting else None
        if segment is None:
            continue
        details = segment.get("details") or ""
        if row.was not in details:
            continue
        segment["details"] = details.replace(row.was, row.instead)
        count("a brief describing a visit it no longer cites")
    for mrn, _, segment in touched:
        if the_derived_fields_settled(segment, burdens[mrn]):
            count("a derived field brought with it")
        if the_destination_restated(segment):
            count("a destination clause rebuilt")
    if counted and not dry_run:
        write(DATA_DIR / SEED_FILE, seeds)
    return counted


def main() -> None:
    """Settle both conversations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(_settle(args.dry_run), indent=1))


if __name__ == "__main__":
    main()
