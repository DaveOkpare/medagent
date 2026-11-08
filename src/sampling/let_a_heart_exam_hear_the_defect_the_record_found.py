"""Let a heart exam hear the defect the record found.

A structural shunt produces a murmur at every examination until it is repaired, so a note calling
the cardiovascular exam normal in such a patient is checkable. A detector pairing any
murmur-producing lesion with any "no murmurs" sentence returns **149 statements in 25 records, and
23 of those records are refuted** by what the lesion actually is:

* **Nine are negations.** "no mitral stenosis" on an echocardiogram report is the detector reading
  the words it was looking for inside a denial (PT000098, PT000278, PT000301 and six more).
* **Fourteen are functional mitral regurgitation** secondary to a dilated ventricle. That murmur
  comes and goes with the ventricle's loading, and those records record it when it is there --
  PT000124 holds eleven murmur sentences of its own, PT000136 six -- so a visit without one is
  variation, not contradiction.

Two records hold a large perimembranous ventricular septal defect with a left-to-right shunt,
graded and measured, and neither defect is ever closed in the chart.

**PT000369** is diagnosed at visit 2, five years ago: "pansystolic murmur heard best at the left
lower sternal edge", furosemide "until surgical review", and a referral to "cardiology clinic for
evaluation of surgical closure; discuss timing of operation". Seven later notes then record no
murmur. The record itself says what happened: the furosemide stops after that visit and never
returns, and her problem list keeps "Congenital heart disease", which stays true of a repaired
defect. So the closure the referral arranged is recorded once, in the first note that depends on
it, the way this corpus carries every other operation -- as reported history. That one sentence
settles all seven notes.

**PT000064** is diagnosed at visit 3 with a 6 mm defect, early heart failure, a grade 3/6
pansystolic murmur and hepatomegaly; `let_a_childs_growth_record_agree_with_its_chart` reads
her weight off her own chart, where it is above the median rather than below the 3rd centile. Visit 4 is a
well-child check **on the same day** -- both are dated three months ago -- and it calls the
cardiovascular examination unremarkable, the weight "appropriate for her age", the visit "a
general medical examination without abnormal findings", and denies breathlessness in an infant
whose other note opens on "a 2-week history of fast breathing and sweating during feeds". A
routine examination alongside a cardiology review is ordinary, so the visit stands and its four
claims are written to what the visit beside it found.

Measured and left alone: PT000369's only conversation about the defect is a retrieval segment
asking to clarify a detail of that past note, which a later closure does not disturb.

Usage:
    python src/sampling/let_a_heart_exam_hear_the_defect_the_record_found.py [--dry-run]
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


class AHeartExamSettled(NamedTuple):
    """One passage about a heart the record has already examined."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


# The operation the referral arranged, carried as reported history in the first note that needs it.
A_HEART_EXAM_SETTLED: Tuple[AHeartExamSettled, ...] = (
    AHeartExamSettled("PT000369", 7, "objective",
                      "Cardiovascular: regular rate and rhythm, no murmurs.",
                      "Cardiovascular: her perimembranous ventricular septal defect was "
                      "surgically closed two years ago, following the cardiology referral made at "
                      "the time of diagnosis, and no residual shunt was found; regular rate and "
                      "rhythm, no murmurs."),
    AHeartExamSettled("PT000064", 4, "subjective",
                      "the infant has no current complaints, has been well since the newborn "
                      "check, and has not experienced breathlessness, chest discomfort, weight "
                      "loss, or any bowel or urinary symptoms",
                      "the infant breathes fast and sweats during feeds, as recorded at today's "
                      "cardiology review, and has not experienced chest discomfort or any bowel "
                      "or urinary symptoms"),
    AHeartExamSettled("PT000064", 4, "objective",
                      "Her weight was recorded at 6 kg and height at 52.3 cm, both "
                      "appropriate for her age. Growth parameters remain satisfactory. "
                      "Cardiovascular, respiratory, abdominal and neurological examinations were "
                      "unremarkable.",
                      "Her weight was recorded at 6 kg, above the 50th centile for her age, "
                      "and height at 52.3 cm. A grade 3/6 pansystolic murmur is audible at "
                      "the left sternal edge, as recorded at today's cardiology review; "
                      "respiratory, abdominal and neurological examinations were unremarkable."),
    # The phrase "previous appointment two months ago" is
    # `let_a_phrase_not_outlive_the_patient_it_is_about`'s own repair, so it survives intact.
    AHeartExamSettled("PT000064", 4, "assessment",
                      "This visit represents a general medical examination without abnormal "
                      "findings (Z00.0). The infant’s vital signs and growth remain within "
                      "age‑appropriate limits and there are no new concerns since her "
                      "previous appointment two months ago.",
                      "This visit is a routine general medical examination (Z00.0), carried out "
                      "alongside today’s cardiology review of her large ventricular septal "
                      "defect. The infant’s vital signs are stable, and since her previous "
                      "appointment two months ago no new concerns have arisen beyond the septal "
                      "defect reviewed today."),
    AHeartExamSettled("PT000064", 4, "plan",
                      "as part of routine screening for a healthy infant",
                      "as part of routine screening"),
)


def the_cohort_of(mrn: str) -> str:
    """Which chart a record is written in, which its own prefix says."""
    return "eval" if mrn.startswith("EV") else "train"


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def settled(event: Dict[str, Any], row: AHeartExamSettled) -> bool:
    """Write one heart passage to what the record found, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The passage as written and as the record settles it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the note does not hold the old words exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's heart exams hear the defects its records found.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    written = 0
    for row in A_HEART_EXAM_SETTLED:
        if the_cohort_of(row.mrn) != cohort:
            continue
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += settled(event, row)
    if written and not dry_run:
        write(chart_path, chart)
    return {"a heart exam the record refutes": written} if written else {}


def main() -> None:
    """Let every heart exam hear the defect the record found."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
