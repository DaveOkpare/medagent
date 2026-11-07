"""
Gives the two personas that deny a prior pregnancy the history their own notes report.

A record states its obstetric history twice: once as `pregnancy_status` and once in whatever its
notes say. Across 1,951 records the two agree all but twice, and both exceptions are the same
contraceptive-counselling visit, written from the same template: "presents requesting contraceptive
advice to space or limit future births", followed by "She reports her last pregnancy was
approximately one year ago" for PT000291 and "Last pregnancy was 2 years ago" for EV000178. Each
persona nonetheless reads "No current or prior pregnancy".

The note is the side that stays. It asserts the history twice over -- once by dating the pregnancy
and once by asking for a method that spaces further births -- where the field asserts its absence
once, and the field has a value for exactly this: "History of prior pregnancy (not currently
pregnant or breastfeeding)", which 393 other records carry. Neither woman is pregnant now, which is
what the visits were written to: PT000291's beta-hCG comes back negative in the same note, under the
indication "Rule out pregnancy prior to initiation of hormonal contraceptive method".

Measured and left alone:

* **PT000067, whose note read "No prior pregnancies", has since moved.** A search for the words
  finds the denial as readily as the claim, so the `never_had_one` guard held her field still while
  her note and her field agreed. Her conversation does not agree with either: it asks about
  postpartum haemorrhage, and `schema.patients` says a pregnancy complication "requires
  CURRENTLY_PREGNANT (or BREASTFEEDING for a postpartum complication), never assigned to a
  NONE/NOT_APPLICABLE patient with no supporting EMR history of the pregnancy". 71 of the corpus's
  72 obstetric-complication segments sit on a field that grounds them, and one sentence of negative
  history in a note about a pneumothorax is the cheapest thing in the record to move, so
  `let_a_detail_agree_with_the_record_that_holds_it` rewrites it and this pass's own second rule
  then moves the field. PT000185 is the same shape already settled the same way: her field reports
  a pregnancy, a topic needs one, and only a note denies it.

* **Eight records carrying a pregnancy more than ten months old with no delivery written.** A
  pregnancy mentioned once at nine or seventeen weeks and again a year later is two pregnancies,
  and the first needs no birth recorded because an early one can end without one -- EV000101 and
  EV000132 record a threatened miscarriage at nine weeks in as many words, and PT000082's earlier
  pregnancy is itself the threatened miscarriage that explains why her later dates, seventeen weeks
  at two months and twenty-four at a fortnight, carry on alone. `let_the_pregnancy_reach_its_delivery`
  owns the pregnancies that do reach term and carry on, and these are not those.

* **The twelve records the review named for an occupation its schooling or income does not fit.**
  Seventy-one of the 444 records holding an occupation reached without a certificate carry a degree
  beside it, across truck drivers, security guards, hairdressers, apprentices and fishermen, and 45
  subsistence farmers live in towns. That is the sampler drawing a schooling independently of a
  life, not a fault in any one record, and graduate under-employment and urban agriculture are both
  real. `let_an_occupation_answer_to_the_schooling_it_needs` already names PT001038's transport
  business among the 513 it leaves standing, and PT001190's secondary schooling was written
  deliberately by `let_the_header_be_written_for_this_record`.

Usage:
    python src/sampling/let_a_pregnancy_history_answer_to_the_note_that_reports_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json",
                         "session_seeds_eval.json")}

DENIES_A_PRIOR_PREGNANCY = "No current or prior pregnancy"
REPORTS_ONE = "History of prior pregnancy (not currently pregnant or breastfeeding)"
# How a note dates a pregnancy already had. The denial is written with the same words -- PT000067's
# note reads "No prior pregnancies" -- so a negation in front of the phrase disqualifies it.
A_PREGNANCY_ALREADY_HAD = re.compile(
    r"(?<!no )(?<!No )(?:last|previous|prior)\s+pregnanc(?:y|ies)\s+(?:was|were|approximately|\d)",
    re.I)


# A conversation topic that cannot have happened without a pregnancy. The corpus settles its own
# convention here: forty-four such topics sit on "History of prior pregnancy" and six on a field
# denying any pregnancy at all, so it is the six that are out of step and the field that moves.
A_TOPIC_NEEDING_A_PREGNANCY = ("postpartum", "antepartum", "eclampsia", "placenta", "gestational",
                               "antenatal", "puerperal", "obstructed labour", "miscarriage")
# And one that cannot have happened with one: primary infertility means never having conceived.
A_TOPIC_DENYING_A_PREGNANCY = ("primary infertility",)
# A note denying an earlier pregnancy outright, which the field must not be moved against.
# "She is not pregnant" denies only a current one and says nothing about a history.
A_PREGNANCY_NEVER_HAD = re.compile(
    r"\bno (?:prior|previous|past) pregnanc|never been pregnant|nulligravid", re.I)


class APregnancyTheNoteReports(NamedTuple):
    """One persona whose notes report a pregnancy its own field denies.

    Attributes:
        mrn: Whose record.
        event_index: The visit whose note reports it.
        because: What that note says, for a reader and for the test to read back.
    """

    mrn: str
    event_index: int
    because: str


A_PREGNANCY_THE_NOTE_REPORTS = (
    APregnancyTheNoteReports("PT000291", 1,
                             "her last pregnancy was approximately one year ago"),
    APregnancyTheNoteReports("EV000178", 11, "last pregnancy was 2 years ago"),
)


def the_note_of(encounter: Dict[str, Any]) -> str:
    """Every free-text field of one visit's note, run together."""
    note = (encounter.get("note") or {}).get("note") or {}
    return " ".join(str(value) for value in note.values() if isinstance(value, str))


def reports_a_pregnancy_already_had(encounters: List[Dict[str, Any]]) -> bool:
    """Whether any of a patient's notes dates a pregnancy they have already had.

    Args:
        encounters: The patient's visits.

    Returns:
        Whether one of them reports an earlier pregnancy.
    """
    return any(A_PREGNANCY_ALREADY_HAD.search(the_note_of(encounter))
               for encounter in encounters)


def never_had_one(encounters: List[Dict[str, Any]]) -> bool:
    """Whether any of a patient's notes denies an earlier pregnancy outright.

    Args:
        encounters: The patient's visits.

    Returns:
        Whether one does, in which case the field is not moved against it.
    """
    return any(A_PREGNANCY_NEVER_HAD.search(the_note_of(encounter)) for encounter in encounters)


def the_topics_discussed(record: Dict[str, Any]) -> str:
    """Every condition a patient's conversations are about, lowercased.

    Args:
        record: The patient's conversations.

    Returns:
        Those topics, run together.
    """
    return " | ".join(str(segment.get("specific_condition_name") or "").lower()
                      for session in record.get("sessions") or ()
                      for segment in session.get("segments") or ())


def a_topic_needs_a_pregnancy(record: Dict[str, Any]) -> bool:
    """Whether a conversation is about something that cannot happen without a pregnancy.

    Args:
        record: The patient's conversations.

    Returns:
        Whether one is.
    """
    return any(word in the_topics_discussed(record) for word in A_TOPIC_NEEDING_A_PREGNANCY)


def a_topic_denies_a_pregnancy(record: Dict[str, Any]) -> bool:
    """Whether a conversation is about something that cannot happen with one.

    Args:
        record: The patient's conversations.

    Returns:
        Whether one is.
    """
    return any(word in the_topics_discussed(record) for word in A_TOPIC_DENYING_A_PREGNANCY)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> bool:
    """Give a persona the obstetric history its own record reports, in place.

    The record reports it three ways: a note dating an earlier pregnancy, a conversation about
    something only a pregnancy allows, and a conversation about something only its absence allows.
    A note denying an earlier pregnancy outranks a topic, which is why PT000067 keeps her field --
    three of her notes say she is not pregnant and has had none, and it is her postpartum
    haemorrhage topic that is the odd one there.

    Args:
        patient: The patient, corrected in place.
        encounters: Their visits, read but not changed.
        record: Their conversations, read but not changed.

    Returns:
        Whether the field had to move.
    """
    held = patient.get("pregnancy_status")
    a_woman = str(patient.get("sex") or "").lower().startswith("f")
    if held == DENIES_A_PRIOR_PREGNANCY and reports_a_pregnancy_already_had(encounters):
        patient["pregnancy_status"] = REPORTS_ONE
        return True
    if (held == DENIES_A_PRIOR_PREGNANCY and a_woman and a_topic_needs_a_pregnancy(record)
            and not never_had_one(encounters)):
        patient["pregnancy_status"] = REPORTS_ONE
        return True
    if (held == REPORTS_ONE and a_woman and a_topic_denies_a_pregnancy(record)
            and not reports_a_pregnancy_already_had(encounters)):
        patient["pregnancy_status"] = DENIES_A_PRIOR_PREGNANCY
        return True
    return False


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's obstetric histories against the notes that report them."""
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    moved = sum(settled(patient, emr.get(patient["mrn_no"]) or [],
                        seeds.get(patient["mrn_no"]) or {}) for patient in patients)
    if moved and not dry_run:
        write(DATA_DIR / patients_file, patients)
    return {"a history the notes report": moved} if moved else {}


def main() -> None:
    """Let every persona's obstetric history answer to the notes that report it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
