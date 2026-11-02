"""
Stops a note calling its patient by the other sex's pronoun.

A note's subjective half is written from what the patient or the person who brought them said, so
"She reports that he has been short of breath" is ordinary there: the wife is the informant and the
patient is the man. The assessment, the objective examination and the plan are written about the
patient alone, and a pronoun in them answers to the sex the record gives. Seventy-three sentences in
twenty-nine records put the other one there, and they divide by who wrote them.

Fifty-two are a sex written into prose that is not about one. Forty-three sit in six men's charts
because `let_the_prescription_suit_the_body_it_is_for` carries a generic row -- it fires wherever a
failing kidney is given metformin -- whose replacement sentence says "and her glucose is handed to
a basal insulin". The row is right about the drug and should never have named a sex, so the
sentence loses the pronoun and reads the same for the hundred and three visits that hold it. Three
more are hand rows copied between patients: two men are told a beta-blocker is avoided "because of
her asthma", and a woman's bladder plan names "the donepezil he takes", which belongs to the man
whose row it was copied from. Four are prose no pass wrote: a man of sixty-four is counselled on
hypoglycaemia as "her" and shown a glucometer as "She", a woman's plan leaves "his regular
medications" unchanged, and another's reviews "his ulcer prophylaxis".

Two of the fifty sit in a field this reading first missed. The assessment, the objective and the
plan are a SOAP note's; a discharge summary narrates its course in `hospital_course_narrative`,
and PT000418's says that "she ambulated short distances with her wheelchair" and later that he can
"transfer independently in her wheelchair" -- of a man of thirty-three. The only other course
narrative naming the other sex is PT000019's, where the "She" who "was reassured" is the mother of
a two-month-old, so that one stays.

Twenty-one sentences are left, and they are the informant. "She was advised to continue
age-appropriate feeding", "she should bring him back sooner if a flare develops", "Document
husband's involvement and ensure he receives a copy of the education material": in every one of
them the sentence is about the mother, the wife or the husband who is in the room, and the record
says so. A pass that corrected those would be making the clinician address a child about its own
weaning.

The three passes whose rows named a sex are corrected with the records, so none of them writes it
back.

Usage:
    python src/sampling/let_a_note_name_the_sex_its_patient_is.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
THE_CLINICIAN_WRITES = ("assessment", "plan", "objective", "impression")

# The sentence a generic rule writes wherever a failing kidney is given metformin. It names the
# drug, the threshold and what replaces it, so the pronoun was never doing any work.
A_RULE_NAMED_A_SEX = ("and her glucose is handed to a basal insulin",
                      "and the glucose is handed to a basal insulin")

# What was measured, as the docstring sets it out. A re-run finds nothing.
SENTENCES_NAMING_THE_OTHER_SEX = 73
SENTENCES_SETTLED = 52
OF_THOSE_A_GENERIC_ROW_WROTE = 43
OF_THOSE_A_HAND_ROW_COPIED = 3
OF_THOSE_NO_PASS_WROTE = 6
VISITS_THE_GENERIC_SENTENCE_SITS_IN = 103
# Refuted rather than repaired: the sentence is about the informant, and the record names them.
SENTENCES_ABOUT_THE_PERSON_WHO_BROUGHT_THEM = 21


class AsThePatientIs(NamedTuple):
    """One sentence that names a sex, and the sex the record gives the patient it is about."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str
    reason: str


AS_THE_PATIENT_IS: Tuple[AsThePatientIs, ...] = (
    AsThePatientIs(
        "PT000294", 4, "plan",
        "a beta‑blocker is avoided because of her asthma",
        "a beta‑blocker is avoided because of his asthma",
        "the row that chose diltiazem for him was written for a woman"),
    AsThePatientIs(
        "EV000071", 25, "plan",
        "a beta‑blocker being avoided because of her asthma",
        "a beta‑blocker being avoided because of his asthma",
        "the same row, in the eval cohort"),
    AsThePatientIs(
        "PT000156", 6, "plan",
        "beside the donepezil he takes",
        "beside the donepezil she takes",
        "the donepezil belongs to PT000111, whose row this was copied from"),
    AsThePatientIs(
        "PT000418", 9, "hospital_course_narrative",
        "and she ambulated short distances with her wheelchair",
        "and he ambulated short distances with his wheelchair",
        "a man of thirty-three, in a discharge summary's course narrative"),
    AsThePatientIs(
        "PT000418", 9, "hospital_course_narrative",
        "transfer independently in her wheelchair",
        "transfer independently in his wheelchair",
        "the same narrative, two sentences later"),
    AsThePatientIs(
        "PT000282", 14, "plan",
        "I counselled her on the red‑flag symptoms of hypoglycaemia",
        "I counselled him on the red‑flag symptoms of hypoglycaemia",
        "he is a man of sixty-four who attends alone"),
    AsThePatientIs(
        "PT000282", 14, "plan",
        "She was shown how to use a glucometer",
        "He was shown how to use a glucometer",
        "the same plan, the same man"),
    AsThePatientIs(
        "PT000349", 6, "plan",
        "No change to his regular medications.",
        "No change to her regular medications.",
        "she is a woman of sixty-two and the plan is her own"),
    AsThePatientIs(
        "PT000977", 1, "plan",
        "adherence to his ulcer prophylaxis",
        "adherence to her ulcer prophylaxis",
        "the prophylaxis is hers"),
)


def the_note_of(visit: Dict[str, Any]) -> Dict[str, Any]:
    """The written note of one visit, or an empty one where it holds none.

    Args:
        visit: The encounter.

    Returns:
        The note's fields, which may be empty.
    """
    note = (visit.get("note") or {}).get("note")
    return note if isinstance(note, dict) else {}


def the_visit_of(events: Any, index: int) -> Any:
    """One visit of a chart, found by the index it names itself with.

    Args:
        events: The patient's visits.
        index: The visit's own index.

    Returns:
        The visit, or `None` where the chart holds no such one.
    """
    return next((event for event in events or []
                 if (event.get("metadata") or {}).get("event_index") == index), None)


def the_sentence_settled(note: Dict[str, Any], field: str, was: str, instead: str) -> bool:
    """Give one field of one note the pronoun its patient's sex gives, in place.

    Args:
        note: The note's fields, corrected in place.
        field: The field to read.
        was: The passage as it stands.
        instead: What it should read.

    Returns:
        Whether the field changed.
    """
    written = str(note.get(field) or "")
    if not written:
        return False
    settled = the_passage_settled(written, was, instead)
    if settled == written:
        return False
    note[field] = settled
    return True


def the_rule_sentence_settled(visit: Dict[str, Any]) -> int:
    """Take the sex out of the sentence a generic rule wrote, in every field of one visit.

    Args:
        visit: The encounter, corrected in place.

    Returns:
        How many fields changed.
    """
    note = the_note_of(visit)
    was, instead = A_RULE_NAMED_A_SEX
    return sum(the_sentence_settled(note, field, was, instead) for field in THE_CLINICIAN_WRITES)


def the_chart_settled(mrn: str, events: Any) -> Dict[str, int]:
    """Settle every sentence on one chart that names a sex its patient is not, in place.

    Args:
        mrn: The patient.
        events: Their visits, corrected in place.

    Returns:
        How many sentences a rule wrote and how many a hand wrote were settled.

    Raises:
        ValueError: If a hand-written row names a visit the chart no longer holds.
    """
    counted = {"a rule wrote": 0, "a hand wrote": 0}
    for visit in events or []:
        counted["a rule wrote"] += the_rule_sentence_settled(visit)
    for row in AS_THE_PATIENT_IS:
        if row.mrn != mrn:
            continue
        visit = the_visit_of(events, row.index)
        if visit is None:
            msg = f"{row.mrn} holds no visit {row.index}"
            raise ValueError(msg)
        counted["a hand wrote"] += the_sentence_settled(
            the_note_of(visit), row.field, row.was, row.instead)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's notes against the sex each record gives its patient."""
    name = CHART_FILES[cohort]
    charts = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    counted = {"sentences a generic rule had named a sex in": 0,
               "sentences a hand row had copied the wrong sex into": 0}
    for mrn, events in charts.items():
        settled = the_chart_settled(mrn, events)
        counted["sentences a generic rule had named a sex in"] += settled["a rule wrote"]
        counted["sentences a hand row had copied the wrong sex into"] += settled["a hand wrote"]
    if not dry_run:
        write(DATA_DIR / name, charts)
    return counted


def main() -> None:
    """Let a note name the sex its patient is."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
