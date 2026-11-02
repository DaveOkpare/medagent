"""Let a child's kidney be read against a child's range, and let the record say what it found.

`scale_child_renal_panels` has sat unrun for several rounds, reporting fifty-six panels "written
against an adult's range". Measured, its class is not the one it names. Its rule is that a result
above the *adult* ceiling was reached by scaling an adult panel up, and the adult ceiling is not a
physiological limit: of the ninety-one child results above it, thirty-five are urea between 9 and
15 mmol/L in cholera, severe gastroenteritis, hypovolaemic shock, severe malaria and Marburg --
pre-renal azotaemia, which is what a dehydrated child's urea does at any age -- and most of the rest
are creatinines in conditions that cause acute kidney injury, with the panel's own filtration rate
agreeing to within a point or two of Schwartz. PT000202's visit is coded "Severe leptospirosis
(Weil's disease) with renal failure", and its creatinine of 109 with a rate of 32 is the diagnosis
written down correctly.

What is real, read properly, is three narrower things.

**Forty creatinine lines in seven records print the adult range verbatim.** "60-110 umol/L" and
"53-106 umol/L" appear beside the creatinines of children aged three months to ten years, where
their own bands are 14-35, 16-40, 18-45, 22-55 and 26-65. Each line takes the range its age gives,
and the abnormal flag follows -- which is the point of the exercise, because figures of 60 to 77 that
the adult range called normal are mildly raised for a child, and now say so.

**One figure is beyond what the body in the record could produce.** PT000225's visit 3 is a 4.4 kg
neonate in septic shock whose first panel reads creatinine 991 µmol/L with a urea of 31.5 and a
filtration rate of 2. The rate agrees with the creatinine by Schwartz, so the panel is internally
consistent, but 991 µmol/L is above most adult end-stage figures and is not a concentration a
four-kilogram infant reaches in the two days before it falls back to 36 and then 16. It becomes 220
µmol/L, which is a severe neonatal injury, with the urea at 14 and the rate recomputed at 8 by the
corpus's own equation. The recovery across the stay is untouched.

**Five visits record a severe renal result their notes never mention.** A neonate with a filtration
rate of 2, a two-year-old at 43 after septic shock, a four-year-old in ketoacidosis at 36, a
three-year-old in acute liver failure at 40 and a six-year-old at 40 after a splenectomy for
haemorrhage. Every one of those is an injury the presentation explains and every one recovers in the
panels, and not one of the five notes contains the words kidney, renal, creatinine, urine output or
dialysis. The figures stay and the notes gain the clause they were missing, each naming the injury,
its cause and its recovery in that record's own voice.

What the reading refuted, and is left. The filtration rates that look like they disagree with their
own creatinine are the better evidence of something else: PT000521's recorded rate of 65 is exactly
Schwartz for a two-year-old of median height, and EV000187's 44 exactly Schwartz for a one-year-old
of median height, so in those two the rate is right and the *height* beside it is a newborn's.
PT000553's note goes further and says so outright -- "a 10-month-old toddler", with a weight and a
height to match, under a header that reads two years. That is a class about a child's recorded age
and height rather than their kidney, it reaches dosing, demographic and segment checks, and it wants
a round of its own.

Usage:
    python src/sampling/let_a_childs_kidney_be_read_as_a_childs.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range
from data.paediatric_reference import ADULT_FROM_AGE, written_range

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

CREATININE = "Creatinine"
# The adult creatinine range, printed verbatim beside a child's result.
AN_ADULT_CREATININE_RANGE = re.compile(
    r"^\s*(?:5[0-9]|6[0-9])\s*[-‐-―]\s*1[01][0-9]\s*[uµ]mol/L\s*$", re.IGNORECASE)
RESULTS_ABOVE_THE_ADULT_CEILING = 91
OF_THOSE_THE_DEHYDRATED_UREA = 35
ADULT_RANGES_ON_A_CHILD = 40
RECORDS_THOSE_SIT_IN = 7


class AsThePanelReads(NamedTuple):
    """One figure beyond what the body in the record could produce."""

    cohort: str
    mrn: str
    at: int
    metric: str
    was: str
    instead: str


# The first panel of a four-kilogram neonate's septic shock. The filtration rate is recomputed by
# Schwartz on the height the visit records, 36.5 x 48 / 220, so the panel stays self-consistent.
AS_THE_PANEL_READS: Tuple[AsThePanelReads, ...] = (
    AsThePanelReads("main", "PT000225", 3, CREATININE, "991 µmol/L", "220 µmol/L"),
    AsThePanelReads("main", "PT000225", 3, "Urea", "31.5 mmol/L", "14 mmol/L"),
    AsThePanelReads("main", "PT000225", 3, "Estimated Glomerular Filtration Rate",
                    "2 mL/min/1.73m2", "8 mL/min/1.73m2"),
)


class AsTheNoteReads(NamedTuple):
    """One note that records a severe renal result and never mentions it."""

    cohort: str
    mrn: str
    at: int
    field: str
    after: str
    clause: str


AS_THE_NOTE_READS: Tuple[AsTheNoteReads, ...] = (
    AsTheNoteReads(
        "main", "PT000021", 13, "assessment",
        "Responding to targeted antibiotics and surgical washout.",
        " A septic acute kidney injury accompanied the shock, the creatinine peaking at "
        "76 µmol/L with a filtration rate of 43 mL/min/1.73m² on admission and "
        "returning to 34 µmol/L and 95 by the third day with fluid resuscitation alone."),
    AsTheNoteReads(
        "main", "PT000225", 3, "hospital_course_narrative",
        "Day 5 – Clinically well, afebrile, feeding well, weight 5.2 kg – ready "
        "for discharge.",
        "\nThe shock was complicated by a severe acute kidney injury, the creatinine reaching "
        "220 µmol/L with a urea of 14 mmol/L and a filtration rate of "
        "8 mL/min/1.73m² on day 1. It was managed with careful volume replacement "
        "and by avoiding nephrotoxic drugs; the gentamicin was stopped on day 3 once "
        "sensitivities allowed it. Renal function recovered fully, the creatinine falling to "
        "36 µmol/L and then 16 with a filtration rate of 120 before discharge, and no "
        "dialysis was required."),
    AsTheNoteReads(
        "main", "PT000403", 12, "assessment",
        "The most likely precipitating factors are infection or missed insulin doses.",
        " The dehydration has also produced an acute kidney injury, with a creatinine of "
        "101 µmol/L and a filtration rate of 36 mL/min/1.73m², which is "
        "expected to resolve as the fluid deficit is replaced and needs the insulin and potassium "
        "to be titrated against it."),
    AsTheNoteReads(
        "main", "PT000430", 1, "hospital_course_narrative",
        "Overall, the patient improved steadily with supportive care and was clinically stable "
        "for discharge.",
        "\nThe liver failure was accompanied by an acute kidney injury, the creatinine starting at "
        "0.9 mg/dL with a filtration rate of 40 mL/min/1.73m² and improving to "
        "0.55 mg/dL and 65 by day 5 on supportive fluids, with nephrotoxic drugs avoided "
        "throughout."),
    AsTheNoteReads(
        "eval", "EV000176", 3, "assessment",
        "Post‑operative course uncomplicated with gradual haemodynamic normalisation, "
        "resolution of anaemia, and successful definitive orthopaedic fixation.",
        " The haemorrhagic shock left an acute kidney injury, the creatinine at "
        "95 µmol/L with a filtration rate of 40 mL/min/1.73m², which was "
        "managed with volume replacement and by holding nephrotoxic analgesia, and which was "
        "improving by the time of transfer."),
)


def it_is_an_adult_range_on_a_child(metric: Dict[str, Any]) -> bool:
    """Whether a creatinine line was judged against the adult range.

    Args:
        metric: One line of a panel.

    Returns:
        `True` when the line is a creatinine printed against the adult range.
    """
    return (str(metric.get("name") or "") == CREATININE
            and bool(AN_ADULT_CREATININE_RANGE.match(str(metric.get("reference_range") or ""))))


def the_ranges_settled(encounters: Sequence[Dict[str, Any]], age: float) -> int:
    """Give each of a child's creatinine lines the range its age gives, and let the flag follow.

    Args:
        encounters: The record's whole chart, edited in place.
        age: The patient's age in years.

    Returns:
        How many lines moved.
    """
    wanted = written_range(CREATININE, age)
    if not wanted:
        return 0
    settled = 0
    for encounter in encounters:
        for panel in encounter.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                if not it_is_an_adult_range_on_a_child(metric):
                    continue
                metric["reference_range"] = wanted
                abnormal = outside_range(metric.get("observed_value"), wanted)
                if abnormal is not None:
                    metric["is_abnormal"] = abnormal
                settled += 1
    return settled


def the_figure_settled(encounters: Sequence[Dict[str, Any]], row: AsThePanelReads) -> int:
    """Move one figure beyond what the body in the record produces.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The line, its figure as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for panel in (encounter or {}).get("lab_results") or ():
        for metric in panel.get("metrics") or ():
            if str(metric.get("name") or "") != row.metric:
                continue
            if str(metric.get("observed_value") or "") != row.was:
                continue
            metric["observed_value"] = row.instead
            abnormal = outside_range(row.instead, metric.get("reference_range"))
            if abnormal is not None:
                metric["is_abnormal"] = abnormal
            return 1
    return 0


def the_note_settled(encounters: Sequence[Dict[str, Any]], row: AsTheNoteReads) -> int:
    """Let one note say what its own panel found.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The note, the passage to write after, and the clause.

    Returns:
        1 if the clause was written, 0 if it is already there.
    """
    encounter = _the_visit(encounters, row.at)
    body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
    written = body.get(row.field)
    if not isinstance(written, str) or row.clause in written:
        return 0
    if row.after not in written:
        msg = f"{row.mrn} visit {row.at} does not hold {row.after[:40]!r}"
        raise ValueError(msg)
    body[row.field] = written.replace(row.after, row.after + row.clause, 1)
    return 1


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """The encounter at one event index.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The encounter, or `None` when the record does not hold it.
    """
    return next((one for one in encounters
                 if (one.get("metadata") or {}).get("event_index") == at), None)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    emr_path = DATA_DIR / emr_file
    patients = json.loads((DATA_DIR / patients_file).read_text())
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for patient in patients:
        age = patient.get("age")
        if not isinstance(age, (int, float)) or age >= ADULT_FROM_AGE:
            continue
        encounters = emr.get(str(patient["mrn_no"])) or []
        tally("a child's creatinine judged against the adult range",
              the_ranges_settled(encounters, float(age)))
    for row in AS_THE_PANEL_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a figure beyond the body that produced it",
                  the_figure_settled(emr[row.mrn], row))
    for row in AS_THE_NOTE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a note that never mentioned its own renal result",
                  the_note_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a child's kidney be read against a child's range."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
