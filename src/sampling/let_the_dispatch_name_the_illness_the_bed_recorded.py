"""
Lets a dispatch name the illness the bed it produced recorded.

An ambulance called in a conversation leaves an admission behind it, and the admission is the
evidence for what the conversation was about. Seventy-four dispatches name an illness their chart
holds nowhere and still have an inpatient visit inside the fortnight after them; forty-six of
those have it on the very same day.

Most of those forty-six are not a fault. A dispatch is a triage conversation and the chart is
the hospital's conclusion, so the two are allowed to disagree about the name: an acute abdomen
that turns out to be ketoacidosis, a status epilepticus that turns out to be tetanus, a severe
malaria admitted as the acute kidney injury it caused. The label a frightened caller and a triage
line arrive at is the presentation, not the diagnosis, and the difference between them is what
makes the conversation worth having. Which of the pairs are incompatible is a judgment to make
one at a time, against both sides' own prose, and not a demotion to apply in bulk.

Two of them a review named, and in each the two sides cannot be the same illness.

Hauwa's conversation five weeks ago leads with torrential watery diarrhoea waking her in the
small hours, and ends in an ambulance for a hypovolaemic shock. That same day she was on a
surgical ward having necrotic fascia excised from ankle to knee, with a temperature of 39.3 and
pain at nine out of ten: the caller leading with diarrhoea is not the woman whose leg is dusky
and crepitant, and her chart records no gastroenteritis anywhere in it. The conversation takes
the illness the ward recorded, which is the one a dispatch that day produced, and leads with the
severe leg pain out of proportion to a small wound that her own note opens with. Her dispatch payload is
re-coded from the protocol registry, which gives one incident and one determinant code per
illness, so no code is chosen by hand.

Adjoa's conversation two years ago presents a ruptured ectopic pregnancy, in a woman her own
biodata records as having a history of prior pregnancy and not being pregnant now, and whose
chart holds no pregnancy, no surgery and no gynaecology at all. What it does hold on that day is
an intensive-care admission with a parasite density of 260,000, a haemoglobin of 3.4 and a
glucose of 2.1. The conversation takes that admission's illness and leads with the increasing
drowsiness her ward note describes, which is the lead three other severe malaria presentations in
this corpus already use. Her episodes with well spells in between are left as they are: that is
what a malaria paroxysm is.

Renaming a segment's illness is not one field. The brief opens with the name, the briefs of the
other segments of the same session list it among the topics they share, and the record's own
recap of that session carries it as the topic observed. Nothing else moves: both conversations
keep their severity, their outcome, their triage category and their escalation route, because an
emergency dispatch for a life-threatening illness is what each of them already was. The category
follows the illness: the corpus's two other necrotising fasciitis conversations are both filed
under wound care, dispatch or not, so this one is too.

Usage:
    python src/sampling/let_the_dispatch_name_the_illness_the_bed_recorded.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.mpds_protocols import determinant_code, incident_for
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
RECAP_FILE = "past_session_summaries.json"

# What was measured, as the docstring sets it out. A re-run finds nothing.
DISPATCHES_WHOSE_ILLNESS_THE_CHART_HAS_NOWHERE = 74
OF_THOSE_ON_THE_VERY_DAY_OF_THE_BED = 46
DISPATCHES_SETTLED = 2
FILINGS_FOLLOWING_THE_ILLNESS = 1
BRIEFS_OPENING_ON_THE_ILLNESS = 2
BRIEFS_LISTING_IT_AS_A_SIBLING = 2
LEADS_SETTLED = 2
PAYLOADS_CODING_THE_INCIDENT = 1
RECAPS_NAMING_THE_TOPIC = 2
# Left alone, with the reason in the docstring: a triage label and a discharge diagnosis are
# allowed to differ, and which pairs cannot be the same illness is a reading one at a time.
DISPATCHES_LEFT_FOR_A_READING_OF_THEIR_OWN = 44


class AsTheTopicShouldRead(NamedTuple):
    """One dispatch's illness, the one the bed it produced recorded, and where it is filed."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str
    category: str
    reason: str


class AsTheLeadShouldRead(NamedTuple):
    """The symptom a dispatch's caller leads with, as the record it belongs to describes it."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str


# How a brief names its own illness, and how it lists a sibling segment's.
AN_OPENING_NAMES_IT = "previously-unreported problem: {name}."
A_SIBLING_IS_LISTED_AS = "{segment} ({name})"

AS_THE_TOPIC_SHOULD_READ: Tuple[AsTheTopicShouldRead, ...] = (
    AsTheTopicShouldRead(
        "EV000166", "S-002", "SEG-01",
        "Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)",
        "Necrotizing fasciitis", "Dermatology & Wound Care",
        "the same day's surgical ward excised necrotic fascia from ankle to knee, and no "
        "gastroenteritis appears anywhere in her chart"),
    AsTheTopicShouldRead(
        "EV000079", "S-001", "SEG-03",
        "Ruptured Ectopic Pregnancy",
        "Severe Malaria with Complications (severe anemia, hypoglycemia)",
        "Emergency & Red-Flag Escalation",
        "her biodata records her as not currently pregnant, her chart holds no pregnancy at all, "
        "and the same day's intensive-care admission is a severe falciparum malaria"),
)

AS_THE_LEAD_SHOULD_READ: Tuple[AsTheLeadShouldRead, ...] = (
    AsTheLeadShouldRead(
        "EV000166", "S-002", "SEG-01",
        "they lead with torrential watery diarrhoea",
        "they lead with severe leg pain out of proportion to a small wound"),
    AsTheLeadShouldRead(
        "EV000079", "S-001", "SEG-03",
        "they lead with sudden severe lower abdominal pain",
        "they lead with increasing drowsiness"),
)

def the_session_at(record: Dict[str, Any], session: str) -> Optional[Dict[str, Any]]:
    """One session of a record, found by the id it names itself with."""
    return next((held for held in record.get("sessions") or []
                 if held.get("session_id") == session), None)


def the_session_of(mrn: str, record: Dict[str, Any], session: str) -> Dict[str, Any]:
    """One session a row names, refusing a record that no longer holds it.

    Args:
        mrn: The patient.
        record: Their conversations.
        session: The session's own id.

    Returns:
        The session.

    Raises:
        ValueError: If the record holds no such session.
    """
    held = the_session_at(record, session)
    if held is None:
        msg = f"{mrn} holds no session {session}"
        raise ValueError(msg)
    return held


def the_segment_of(mrn: str, session: Dict[str, Any], segment: str) -> Dict[str, Any]:
    """One segment a row names, refusing a session that no longer holds it.

    Args:
        mrn: The patient.
        session: The conversation.
        segment: The segment's own id.

    Returns:
        The segment.

    Raises:
        ValueError: If the session holds no such segment.
    """
    held = next((one for one in session.get("segments") or []
                 if one.get("segment_id") == segment), None)
    if held is None:
        msg = f"{mrn} {session.get('session_id')} holds no segment {segment}"
        raise ValueError(msg)
    return held


def the_illness_of(session: Dict[str, Any], row: AsTheTopicShouldRead) -> bool:
    """Settle one dispatch's illness to the one its bed recorded, in place.

    Args:
        session: The conversation, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the illness changed.
    """
    settled = the_segment_of(row.mrn, session, row.segment)
    if str(settled.get("specific_condition_name") or "") != row.was:
        return False
    settled["specific_condition_name"] = row.instead
    return True


def the_filing_of(session: Dict[str, Any], row: AsTheTopicShouldRead) -> bool:
    """Settle where the corpus files the illness a dispatch now names, in place.

    Args:
        session: The conversation, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the category changed.
    """
    settled = the_segment_of(row.mrn, session, row.segment)
    if str(settled.get("category") or "") == row.category:
        return False
    settled["category"] = row.category
    return True


def the_naming_of(session: Dict[str, Any], row: AsTheTopicShouldRead) -> int:
    """Settle the brief that opens on the illness and every brief that lists it, in place.

    Args:
        session: The conversation, corrected in place.
        row: The reading by hand.

    Returns:
        How many briefs changed.
    """
    changed = 0
    openings = (AN_OPENING_NAMES_IT.format(name=row.was),
                AN_OPENING_NAMES_IT.format(name=row.instead))
    listings = (A_SIBLING_IS_LISTED_AS.format(segment=row.segment, name=row.was),
                A_SIBLING_IS_LISTED_AS.format(segment=row.segment, name=row.instead))
    for one in session.get("segments") or []:
        written = str(one.get("details") or "")
        if not written:
            continue
        for was, instead in (openings, listings):
            written = the_passage_settled(written, was, instead)
        if written != str(one.get("details") or ""):
            one["details"] = written
            changed += 1
    return changed


def the_lead_of(session: Dict[str, Any], row: AsTheLeadShouldRead) -> bool:
    """Settle the symptom a dispatch's caller leads with, in place.

    Args:
        session: The conversation, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the brief changed.
    """
    settled = the_segment_of(row.mrn, session, row.segment)
    written = str(settled.get("details") or "")
    instead = the_passage_settled(written, row.was, row.instead)
    if not written or instead == written:
        return False
    settled["details"] = instead
    return True


def the_coded_incident_of(session: Dict[str, Any], row: AsTheTopicShouldRead) -> bool:
    """Settle the incident a dispatch payload reports to the illness it now names, in place.

    The incident and its determinant code are the protocol registry's, not a reading by hand:
    one illness earns one pair, and the escalation-route check derives the same pair.

    Args:
        session: The conversation, corrected in place.
        row: The reading by hand, which names the illness the payload is for.

    Returns:
        Whether the payload changed.
    """
    settled = the_segment_of(row.mrn, session, row.segment)
    payload = ((settled.get("emergency_escalation") or {}).get("expected_dispatch_payload"))
    incident = incident_for(row.instead)
    if not isinstance(payload, dict) or incident is None:
        return False
    wanted = determinant_code(row.instead, str(settled.get("severity") or ""))
    if payload.get("incident_type") == incident.incident_type and payload.get("mpds_code") == wanted:
        return False
    payload["incident_type"] = incident.incident_type
    payload["mpds_code"] = wanted
    return True


def the_recap_of(recaps: Any, row: AsTheTopicShouldRead) -> bool:
    """Settle the record's own recap of the session whose illness has moved, in place.

    Args:
        recaps: The patient's recapped sessions, corrected in place.
        row: The reading by hand.

    Returns:
        Whether a recap's topics changed.
    """
    for recap in recaps or []:
        if recap.get("session_id") != row.session:
            continue
        topics = recap.get("topics")
        if not isinstance(topics, list) or row.was not in topics:
            return False
        topics[topics.index(row.was)] = row.instead
        return True
    return False


def the_record_settled(mrn: str, record: Dict[str, Any]) -> Dict[str, int]:
    """Settle every dispatch of one record against the bed it produced, in place.

    Args:
        mrn: The patient.
        record: Their conversations, corrected in place.

    Returns:
        How many illnesses, filings, briefs naming them, leads and coded incidents were settled.

    Raises:
        ValueError: If a row names a session or a segment the record no longer holds.
    """
    counted = {"illnesses": 0, "filings": 0, "namings": 0, "leads": 0, "incidents": 0}
    settlers = ((AS_THE_TOPIC_SHOULD_READ, the_illness_of, "illnesses"),
                (AS_THE_TOPIC_SHOULD_READ, the_filing_of, "filings"),
                (AS_THE_TOPIC_SHOULD_READ, the_naming_of, "namings"),
                (AS_THE_LEAD_SHOULD_READ, the_lead_of, "leads"),
                (AS_THE_TOPIC_SHOULD_READ, the_coded_incident_of, "incidents"))
    for roster, settle, counter in settlers:
        for row in roster:
            if row.mrn != mrn:
                continue
            counted[counter] += settle(the_session_of(mrn, record, row.session), row)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's dispatches against the admissions they produced."""
    seed_file = SEED_FILES[cohort]
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted = {"dispatches naming the illness their bed recorded": 0,
               "dispatches filed where the corpus files their illness": 0,
               "briefs naming the illness their segment holds": 0,
               "callers leading with the symptom their record describes": 0,
               "dispatch payloads coding the incident they report": 0}
    keys = list(counted)
    for mrn, record in seeds.items():
        settled = the_record_settled(mrn, record)
        for key, value in zip(keys, settled.values()):
            counted[key] += value
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def _recaps(dry_run: bool) -> int:
    """Settle the records' own recaps of the sessions whose illness has moved.

    One file holds both cohorts' recaps, so it is read and written once.

    Args:
        dry_run: Whether to report without writing.

    Returns:
        How many recaps changed.
    """
    recaps = json.loads((DATA_DIR / RECAP_FILE).read_text(encoding="utf-8"))
    counted = sum(the_recap_of(recaps[row.mrn], row) for row in AS_THE_TOPIC_SHOULD_READ
                  if row.mrn in recaps)
    if not dry_run:
        write(DATA_DIR / RECAP_FILE, recaps)
    return counted


def main() -> None:
    """Let a dispatch name the illness the bed it produced recorded."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    settled: Dict[str, Any] = {cohort: _cohort(cohort, arguments.dry_run)
                               for cohort in SEED_FILES}
    settled["recaps naming the topic their session discussed"] = _recaps(arguments.dry_run)
    print(json.dumps(settled, indent=1))


if __name__ == "__main__":
    main()
