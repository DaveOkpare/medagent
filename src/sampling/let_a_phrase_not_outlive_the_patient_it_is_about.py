"""Let a phrase not outlive the patient it is about.

A record states an age and dates every visit by an offset, so the age a patient was at each visit
is derivable, and every span of time its prose claims is checkable against it. A symptom cannot
have lasted longer than the patient has lived, a previous appointment cannot predate the birth, and
a complaint cannot be recurrent in somebody who has been alive a week.

Across every note, plan summary and brief of patients under six, eighteen passages break one of
those three. The sweeps that find them are narrow on purpose: a plan's "until 1\u202fyear of age",
a course written "for 7\u202fdays" and a negation like "no prior chronic illnesses" all name a span
without claiming it has passed, and each is excluded rather than rewritten.

Six are a duration longer than the life. PT000236's eight-day-old is written up with "two weeks of
violent coughing bouts", PT000225's seven-day-old has been breathing rapidly "over the past two
weeks", and PT000454's preterm infant of seven days has gained nine per cent of its weight
"over 3\u202fweeks". Each takes a span its own age admits.

Three are a word that needs a history the patient has not had: a recurrent sunburn in a
seven-day-old, a recurrent napkin dermatitis at a first visit, and a chronic relapsing eczema in an
infant of twelve days.

Eight are a look-back older than the patient, and each takes the interval the record itself gives.
Five share one sentence -- "last examined a year ago" -- and the record has the previous visit a
week, a month or two months before. PT000236's summary dates the birth two weeks before an
eight-day-old, and PT000064's note puts the previous appointment nine weeks before a child of
sixty-two days.

One is a course longer than the stay it ran in: PT000426's five-day admission records on its own
day 5 that ten days of intravenous gentamicin were completed.

The six plan summaries are quoted verbatim in the briefs that look back at them, so
`let_the_recap_quote_the_visit_it_cites` is run after this pass to carry each edit into its own
conversation.

Usage:
    python src/sampling/let_a_phrase_not_outlive_the_patient_it_is_about.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
# The plan's own summary, which is not a field of the note.
WHERE_THE_PLAN_SUMS_IT_UP = "ENCOUNTER_SUMMARY"


class AsThePhraseIsDated(NamedTuple):
    """One passage claiming a span of time its own patient has not lived through."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PHRASE_IS_DATED: Dict[str, Tuple[AsThePhraseIsDated, ...]] = {
    "train": (
        # A duration longer than the life.
        AsThePhraseIsDated("PT000426", 1, "subjective",
                           "present for 5 days", "present for 2 days"),
        AsThePhraseIsDated("PT000225", 2, "subjective",
                           "over the past two weeks", "over the past five days"),
        AsThePhraseIsDated("PT000236", 1, "subjective",
                           "two weeks of violent coughing bouts",
                           "three days of violent coughing bouts"),
        AsThePhraseIsDated("PT000236", 3, "subjective",
                           "Over the past two weeks she has had",
                           "Since birth she has had"),
        AsThePhraseIsDated("PT000454", 2, "assessment",
                           "over 3\u202fweeks", "over the past week"),
        # A word that needs a history the patient has not had.
        AsThePhraseIsDated("PT000326", 2, "subjective",
                           "recurrent sunburns since", "sunburn since"),
        AsThePhraseIsDated("PT000351", 1, "assessment",
                           "Recurrent irritant napkin dermatitis",
                           "Irritant napkin dermatitis"),
        # A look-back older than the patient.
        AsThePhraseIsDated("PT000213", 5, "subjective",
                           "since his last visit a year ago", "since his last visit a week ago"),
        AsThePhraseIsDated("PT000064", 4, "assessment",
                           "previous appointment 9 weeks ago",
                           "previous appointment two months ago"),
        AsThePhraseIsDated("PT000326", 2, WHERE_THE_PLAN_SUMS_IT_UP,
                           "last seen 6 months ago", "last seen a few days ago"),
        AsThePhraseIsDated("PT000326", 2, WHERE_THE_PLAN_SUMS_IT_UP,
                           "with recurrent sunburn", "with sunburn"),
        AsThePhraseIsDated("PT000236", 3, WHERE_THE_PLAN_SUMS_IT_UP,
                           "noticed at birth 2 weeks ago", "noticed at birth a week ago"),
        AsThePhraseIsDated("PT000064", 4, WHERE_THE_PLAN_SUMS_IT_UP,
                           "last examined a year ago", "last examined two months ago"),
        AsThePhraseIsDated("PT000213", 5, WHERE_THE_PLAN_SUMS_IT_UP,
                           "last examined a year ago", "last examined a week ago"),
        AsThePhraseIsDated("PT000340", 7, WHERE_THE_PLAN_SUMS_IT_UP,
                           "last examined a year ago", "last examined a month ago"),
        AsThePhraseIsDated("PT000370", 9, WHERE_THE_PLAN_SUMS_IT_UP,
                           "last examined 2 years ago", "last examined two months ago"),
        # A course longer than the stay it ran in.
        # Her admission sits at visit 2 since the follow-up that had been dated before it was put
        # after it; the narrative moved with the visit's contents.
        AsThePhraseIsDated("PT000426", 2, "hospital_course_narrative",
                           "Completed 10\u202fdays of IV gentamicin",
                           "Completed 5\u202fdays of IV gentamicin"),
    ),
    "eval": (
        AsThePhraseIsDated("EV000221", 1, "subjective",
                           "a two\u2011week history", "a five\u2011day history"),
        AsThePhraseIsDated("EV000221", 1, "assessment",
                           "chronic relapsing flexural dermatitis on a background of eczema",
                           "in the facial and extensor pattern of infancy"),
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a patient's planned timeline, found by the event index it numbers itself with."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def the_passage_holding(event: Dict[str, Any], item: Dict[str, Any],
                        field: str) -> Tuple[Dict[str, Any], str]:
    """Where one row's passage lives and what key it is under.

    Args:
        event: The visit the row names.
        item: The plan item the row names.
        field: A note field, or the plan's own summary.

    Returns:
        The mapping the passage sits in and the key it sits under.
    """
    if field == WHERE_THE_PLAN_SUMS_IT_UP:
        return item, "encounter_summary"
    return (event.get("note") or {}).get("note") or {}, field


def dated(event: Dict[str, Any], item: Dict[str, Any], row: AsThePhraseIsDated) -> bool:
    """Write one passage's span to one its own patient has lived through, in place.

    Args:
        event: The visit whose note is rewritten in place.
        item: The plan item whose summary is rewritten in place.
        row: The field and the two readings of the passage.

    Returns:
        Whether the passage was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the passage does not hold the old span exactly once.
    """
    holder, key = the_passage_holding(event, item, row.field)
    written = holder.get(key) or ""
    if row.instead in written and row.was not in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    holder[key] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's phrases not outlive the patients they are about.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    by_record = {record["mrn_no"]: record for record in records}
    written = 0
    for row in AS_THE_PHRASE_IS_DATED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if event is None or item is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += dated(event, item, row)
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
    return {"a phrase outliving the patient it is about": written} if written else {}


def main() -> None:
    """Let every phrase be one the patient it is about has lived through."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
