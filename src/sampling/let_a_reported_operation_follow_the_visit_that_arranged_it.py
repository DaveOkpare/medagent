"""Report an operation only where the visit before it arranged one.

One sentence in the generator's hand carries every operation this corpus performs on a tumour:

    The <operation> arranged at that visit has since been carried out, and histology confirmed
    the tumour was removed with clear margins.

It appears word for word in ten records, appended to the first free-text field of the visit that
follows a cancer visit -- which is where an interval history belongs, and in six of the ten it
reads exactly as a clinician would write it. PT000074's lupus follow-up opens "no new symptoms
since the last visit", and the last visit is the cervical cancer appointment that referred her for
the hysterectomy and completed her pre-operative work-up.

Four do not. The rule read the position and not the note:

* **PT000870 has no cancer.** Her only visit is an emergency department presentation after a
  near-drowning -- "rescued about 20 minutes after submersion", hypoxic, confused -- and her
  problem list is a hypertension and a cirrhosis. There is no tumour, no earlier visit for
  "that visit" to name, and no operation. The sentence is the whole fault.
* **PT000011's sentence names the wrong visit.** Her skin cancer visits are her fifth and
  seventh; the sentence sits on her ninth, whose previous visit is a pneumonia, so "that visit"
  points at a chest infection. Her excision is recorded where it happened.
* **PT000306 and PT000434 are the wrong kind of note.** One is an ICU daily progress note and the
  sentence lands inside the Day 5 line of a Guillain-Barre admission; the other is a hospital
  discharge summary and it lands inside the hospital course of an atrial fibrillation. A day-by-day
  narrative records this admission, not an operation done before it, and neither note type has a
  field that holds an interval history.

So the sentence goes from those four and stays on the six that earned it. Nothing else of the
operation moves: each of the six records the cancer on its problem list and the referral at the
visit before, which is all the corpus ever recorded of it.

**No operation here gains an encounter, and none should.** Fifty-six records state an operation and
forty-six have no theatre visit at all, because this corpus carries an operation the way a primary
care chart does: as history reported at the next visit. The hundred and sixty-one theatre
encounters it does write are emergencies -- polytrauma, appendicitis, a ruptured ectopic, obstructed
labour, two skin excisions -- and not one is an elective cancer resection. Writing one would also
mean renumbering a chart: no record in either cohort has an event index out of date order, and
every planned timeline is fully written, so there is no free slot between two visits to put an
operation in.

Usage:
    python src/sampling/let_a_reported_operation_follow_the_visit_that_arranged_it.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_CHARTS = {"train": "emr.json", "eval": "emr_eval.json"}

# The sentence, as the generator writes it for each operation. The leading space is part of it:
# it is appended to a paragraph, and removing the sentence should not leave the space behind.
A_TUMOUR_REMOVED = (" The {operation} arranged at that visit has since been carried out, and "
                    "histology confirmed the tumour was removed with clear margins.")


class ReportedWhereItWasNotArranged(NamedTuple):
    """One visit reporting an operation the visit before it did not arrange.

    Attributes:
        mrn: The patient.
        event_index: The visit carrying the sentence.
        operation: The operation it names, which is how the sentence is built.
        because: Why that visit cannot report it.
    """

    mrn: str
    event_index: int
    operation: str
    because: str


REPORTED_WHERE_IT_WAS_NOT_ARRANGED = (
    ReportedWhereItWasNotArranged("PT000870", 1, "radical hysterectomy",
                                  "her only visit is a near-drowning and she has no cancer"),
    ReportedWhereItWasNotArranged("PT000011", 9, "wide local excision",
                                  "the visit before it is a pneumonia, not either skin cancer visit"),
    ReportedWhereItWasNotArranged("PT000306", 2, "wide local excision",
                                  "an ICU daily progress note records this admission's own days"),
    ReportedWhereItWasNotArranged("PT000434", 4, "wide local excision",
                                  "a discharge summary's hospital course records this admission"),
)
# The five it stays on, listed so a reader can see they were read and left: each patient's problem
# list carries the cancer and the visit before the sentence is that cancer's own appointment.
REPORTED_WHERE_IT_WAS_ARRANGED = (("PT000074", 10), ("PT000149", 16), ("PT000166", 3),
                                  ("PT000248", 12), ("PT000257", 17))
# A sixth passed the test above and is refuted by what comes after it instead. Arranging an
# operation at the previous visit is necessary but not sufficient: PT000489's visit 1 offers
# "radical hysterectomy or chemoradiation" as alternatives, her disease is locally advanced with
# parametrial extension, which is treated with chemoradiation rather than surgery, and her visit 7
# readmits her six months after the claim with a bulky 5 cm cervical lesion and locally advanced
# carcinoma. Applying that reading to all six leaves only this one: no later visit of the other
# five describes live disease. `let_a_note_agree_with_the_history_its_record_keeps` carries the
# sentence back to the referral the plan actually made.
REPORTED_AND_THEN_REFUTED_BY_A_LATER_VISIT = (("PT000489", 2),)


def the_sentence_for(operation: str) -> str:
    """The sentence as one visit's note carries it."""
    return A_TUMOUR_REMOVED.format(operation=operation)


def unreported(note: Dict[str, Any], operation: str) -> List[str]:
    """Take an operation's sentence out of whichever field of one note holds it, in place.

    Args:
        note: The note's own fields, corrected in place.
        operation: The operation the sentence names.

    Returns:
        The fields it was taken out of.
    """
    said = the_sentence_for(operation)
    emptied = []
    for field, written in note.items():
        if isinstance(written, str) and said in written:
            note[field] = written.replace(said, "")
            emptied.append(field)
    return emptied


def the_visit_at(chart: List[Dict[str, Any]], event_index: int) -> Dict[str, Any]:
    """One chart's visit by the planned event it is, or an empty visit when the chart lacks it."""
    return next((visit for visit in chart
                 if visit.get("metadata", {}).get("event_index") == event_index), {})


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's misreported operations."""
    path = DATA_DIR / COHORT_CHARTS[cohort]
    charts = json.loads(path.read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for row in REPORTED_WHERE_IT_WAS_NOT_ARRANGED:
        visit = the_visit_at(charts.get(row.mrn) or [], row.event_index)
        note = (visit.get("note") or {}).get("note")
        if not isinstance(note, dict):
            continue
        for field in unreported(note, row.operation):
            key = f"an operation reported in a {field} that did not arrange one"
            counted[key] = counted.get(key, 0) + 1
    if counted and not dry_run:
        write(path, charts)
    return counted


def main() -> None:
    """Report an operation only where the visit before it arranged one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_CHARTS},
                     indent=1))


if __name__ == "__main__":
    main()
