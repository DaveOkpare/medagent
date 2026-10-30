"""Let a planned summary name the person who actually reported the visit.

A hundred and fifty-one planned summaries open "Caregiver on the patient's behalf", in one of four
forms -- "is seen today for", "reports a history of", "comes in reporting", "presents with". A
hundred and eighteen of them sit in records whose consultation type is "Patient querying for self",
and in not one of those hundred and eighteen does the visit's own note name a caregiver, a carer or
anybody presenting on the patient's behalf. Every one of those notes has the patient as its
historian: "He reports >30 minutes to fall asleep", "She denies flank pain, rigours, vaginal
discharge", "reports that over the past week she has become noticeably more short of breath".

The opener is a template stamp, and the corpus already writes the version it should have: "Patient
comes in reporting" appears 129 times, "Patient is seen today for" 122, "Patient reports a history
of" 120, and "Patient presents with" across dozens more. So the subject moves and the verb stays,
which is the same sentence with the right person in front of it.

Nine of the hundred and eighteen keep the caregiver, because the visit earns one:

* Five whose own note says the patient was brought in -- EV000092's visit 2, EV000110's visit 24,
  EV000380's visit 1, admitted "in severe respiratory distress" and "unable to complete
  sentences", EV000404's visit 1 and EV000427's visit 1.
* Four in patients the header puts under sixteen -- EV000021 at thirteen, twice, EV000135 at
  fourteen and EV000152 at fifteen -- where somebody bringing them is how a child attends.

The other thirty-three summaries with that opener are in records whose consultation type already
names a proxy -- an adult child, a parent, a friend acting as proxy, a younger sibling -- and they
are right as written.

Every one of these is in the eval cohort, which `audit_emr_content` does not read.

Dependency: a segment's `details` quotes the summary verbatim, so the corrected opener is carried
into every segment that holds it, in the same pass.

Usage:
    python src/sampling/let_a_summary_name_the_person_who_reported_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# What the census above found, so that a test can hold the corpus to it.
SUMMARIES_OPENING_WITH_A_CAREGIVER = 151
OF_THOSE_IN_A_RECORD_CONSULTING_FOR_ITSELF = 118
OF_THOSE_WHOSE_NOTE_NAMES_A_CARER = 0
OF_THOSE_THE_NOTE_SAYS_THEY_WERE_BROUGHT_IN = 5
OF_THOSE_THE_HEADER_PUTS_UNDER_SIXTEEN = 4
SUMMARIES_THE_PATIENT_REPORTED = 109

# The consultation type that says the patient is the one asking.
FOR_THEMSELVES = "Patient querying for self"
AS_THE_TEMPLATE_STAMPED_IT = "Caregiver on the patient's behalf "
AS_THE_CORPUS_WRITES_IT = "Patient "
# Below this age somebody bringing the patient is how a child attends, so the caregiver stays.
AN_AGE_THAT_ATTENDS_ALONE = 16.0
# A note that names a companion, or says the patient could not give the history themselves.
A_COMPANION_IS_NAMED = re.compile(
    r"caregiver|carer\b|on (?:his|her|the patient'?s) behalf|was brought|brought (?:in|to)\b"
    r"|unresponsive|unconscious|unable to complete (?:full )?sentences|not able to speak"
    r"|obtunded|comatose|Glasgow Coma", re.I)


def the_visit_at(encounters: Any, at: Any) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with.

    Args:
        encounters: The patient's visits.
        at: The event index.

    Returns:
        The visit, or `None` where the chart does not hold it.
    """
    return next((event for event in encounters or ()
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_note_names_a_companion(visit: Optional[Dict[str, Any]]) -> bool:
    """Whether a visit's note names somebody with the patient, or says they could not report.

    Args:
        visit: The visit, or `None` where the chart holds none.

    Returns:
        Whether the summary's caregiver has somebody in the note to be.
    """
    if visit is None:
        return True
    return bool(A_COMPANION_IS_NAMED.search(
        json.dumps((visit.get("note") or {}).get("note") or {}, ensure_ascii=False)))


def the_patient_reported_it(record: Dict[str, Any], item: Dict[str, Any],
                            encounters: Any) -> bool:
    """Whether one summary's caregiver is somebody the record does not have.

    Args:
        record: The patient, read for their consultation type and age.
        item: The plan item whose summary is read.
        encounters: Their visits, read for who gave the history.

    Returns:
        Whether the opener should name the patient instead.
    """
    if record.get("consultation_type") != FOR_THEMSELVES:
        return False
    if not str(item.get("encounter_summary") or "").startswith(AS_THE_TEMPLATE_STAMPED_IT):
        return False
    if float(record.get("age") or 0) < AN_AGE_THAT_ATTENDS_ALONE:
        return False
    return not the_note_names_a_companion(the_visit_at(encounters, item.get("event_index")))


def the_summaries_settled(record: Dict[str, Any], encounters: Any) -> int:
    """Name the patient in every summary of one record whose caregiver is nobody, in place.

    Args:
        record: The patient, whose timeline is corrected in place.
        encounters: Their visits, read for who gave the history.

    Returns:
        How many summaries changed.
    """
    changed = 0
    for item in record.get("expected_event_timeline") or ():
        if not the_patient_reported_it(record, item, encounters):
            continue
        item["encounter_summary"] = AS_THE_CORPUS_WRITES_IT + str(
            item["encounter_summary"])[len(AS_THE_TEMPLATE_STAMPED_IT):]
        changed += 1
    return changed


def the_quotes_carried(held: Dict[str, Any], quoted: Dict[str, str]) -> int:
    """Carry corrected summaries into every segment of one patient's seeds, in place.

    Args:
        held: The patient's session seeds.
        quoted: Each corrected summary's old opening sentence and its new one.

    Returns:
        How many segments changed.
    """
    changed = 0
    for session in held.get("sessions") or ():
        for segment in session.get("segments") or ():
            written = str(segment.get("details") or "")
            settled = written
            for was, instead in quoted.items():
                settled = settled.replace(was, instead)
            if settled != written:
                segment["details"] = settled
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's summaries name the people who reported them."""
    record_file, chart_file, seed_file = COHORT_FILES[cohort]
    records = json.loads((DATA_DIR / record_file).read_text(encoding="utf-8"))
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    summaries = carried = 0
    for record in records:
        quoted = {str(item["encounter_summary"]):
                  AS_THE_CORPUS_WRITES_IT + str(item["encounter_summary"])[len(AS_THE_TEMPLATE_STAMPED_IT):]
                  for item in record.get("expected_event_timeline") or ()
                  if the_patient_reported_it(record, item, chart.get(record["mrn_no"]))}
        summaries += the_summaries_settled(record, chart.get(record["mrn_no"]))
        if quoted:
            carried += the_quotes_carried(seeds.get(record["mrn_no"]) or {}, quoted)
    if (summaries or carried) and not dry_run:
        write(DATA_DIR / record_file, records)
        write(DATA_DIR / seed_file, seeds)
    return {reason: count for reason, count in
            {"a summary naming the person who reported it": summaries,
             "a segment quoting one of them": carried}.items() if count}


def main() -> None:
    """Let a summary name the person who reported it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
