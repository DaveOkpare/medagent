"""
Lets a result the record repeats be the one its own visit measured.

`audit_emr_detail` reported five lab panels whose values one record repeats three times or more,
and three patients whose vitals are identical across encounters. Reading the matches apart gives
three different faults and one reading that is no fault at all.

Four panels are a figure copied across visits months apart. PT000209's random glucose is 12.6
mmol/L at four visits spread over nineteen months; PT000242's serum lipase is 1,240 U/L at three
separate attacks of pancreatitis and at two visits about something else entirely; EV000071's
ferritin is 8 ug/L at five visits across three and a half years of iron treatment, which is the
figure that would have shown the treatment working. Each takes a value its own visit would have
measured, on the course the notes describe.

The fifth is not a copy. PT000031's capillary glucose falls 620 to 83 mg/dL through day 1 of a
hyperosmolar state and then reads 83, 82, 82, 81, 81, 81 on day 2. Three identical readings are
what a settled sliding scale gives, and the record's own timeline says the panel was "repeated
through the stay", so it stands.

All three vitals repeats are copies, and the third one's notes have to be read before it can be
corrected. PT001436's two psychiatric reviews are a month apart and PT001450's two headache
presentations six months apart, each identical to the digit and each restated in its own note.
PT000099's hypertension, diabetes and dyslipidaemia reviews are dated to three consecutive days
and carry one blood pressure between them, because six clauses across the two later notes call
the earlier ones "today's hypertension review" and "today's diabetes review" and put the reading
"earlier today".

Dating the three to one day was the first repair and it is the wrong one. Three single-problem
review clinics on one calendar day for one patient is less of a record than three on consecutive
days, nine records write two visits on one offset but none writes three, and the corpus's own
audit reads three as a fault. So each review takes its own reading of a blood pressure that is
uncontrolled at all three, and the clauses that call a neighbouring day "today" name it as the
recent review it is.

Usage:
    python src/sampling/let_a_repeated_result_be_the_one_its_visit_measured.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
PROFILE_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
A_NARROW_SPACE = " "

# What was measured, as the docstring sets it out. A re-run finds nothing.
PANELS_THE_AUDIT_REPORTED = 5
OF_THOSE_A_FIGURE_COPIED_ACROSS_VISITS = 4
OF_THOSE_A_SETTLED_SLIDING_SCALE = 1
VITALS_REPEATS_THE_AUDIT_REPORTED = 3
OF_THOSE_READINGS_THREE_REVIEWS_SHARED = 1
CLAUSES_CALLING_A_NEIGHBOURING_DAY_TODAY = 6
RECORDS_WRITING_TWO_VISITS_ON_ONE_DAY = 9
RECORDS_WRITING_THREE = 0


class AsTheResultReads(NamedTuple):
    """One measured figure, and the one its own visit would have measured."""

    mrn: str
    cohort: str
    at: int
    panel: str
    metric: str
    was: str
    instead: str
    abnormal: Optional[bool] = None


class AsTheVitalsRead(NamedTuple):
    """One field of a visit's vitals snapshot, and the reading that visit took."""

    mrn: str
    cohort: str
    at: int
    field: str
    was: Any
    instead: Any


class AsThePassageReads(NamedTuple):
    """A note's restatement of a figure, which follows the figure."""

    mrn: str
    cohort: str
    at: int
    field: str
    was: str
    instead: str


class AsTheHighlightReads(NamedTuple):
    """A timeline highlight's copy of a figure, which follows the figure."""

    mrn: str
    cohort: str
    at: int
    was: str
    instead: str


AS_THE_RESULT_READS: Tuple[AsTheResultReads, ...] = (
    # Her albuminuria is read five times across ten months of stage 5 disease on an ACE inhibitor:
    # 50 mg/mmol at the admission, 33 by its third day, 50 again, then 44. The two that repeat the
    # first figure take the course the other three describe, a slow fall still far above the <3
    # the range gives. The timeline quotes visits 15 and 17, which stand.
    AsTheResultReads("PT000182", "train", 16, "Urine Albumin-Creatinine Ratio", "ACR",
                     "50 mg/mmol", "47 mg/mmol"),
    AsTheResultReads("PT000182", "train", 19, "Urine Albumin-Creatinine Ratio", "ACR",
                     "50 mg/mmol", "41 mg/mmol"),
    # Twice her record investigates a polydipsia and polyuria and reads 12.6 mmol/L with 3+
    # glucosuria, and both of those are quoted in a note and a highlight. The two that are not --
    # a conjunctivitis a month later and an oral candidiasis three years on, each of which a
    # rising glucose explains -- read above the first rather than exactly at it.
    AsTheResultReads("PT000209", "train", 9, "Random Blood Glucose", "Glucose",
                     "12.6 mmol/L", "13.1 mmol/L"),
    AsTheResultReads("PT000209", "train", 24, "Random Blood Glucose", "Glucose",
                     "12.6 mmol/L", "14.2 mmol/L"),
    # And the one normal reading of hers is also written twice. The earlier of the two takes a
    # figure of its own, inside the same range, so that the hypertensive urgency the visit is
    # about is not reported with the later visit's glucose.
    AsTheResultReads("PT000209", "train", 16, "Random Blood Glucose", "Glucose",
                     "5.9 mmol/L", "6.4 mmol/L"),
    # Three attacks of pancreatitis, each with its own CRP, haemoglobin and sodium, all reporting
    # one lipase. The second and third take figures of their own -- a worse attack and a milder
    # one, both diagnostic several times over -- and their notes and highlights follow below.
    AsTheResultReads("PT000242", "train", 12, "Serum Lipase", "Lipase",
                     "1,240 U/L", "1,480 U/L"),
    AsTheResultReads("PT000242", "train", 15, "Serum Lipase", "Lipase",
                     "1,240 U/L", "980 U/L"),
    # The same figure again at a hearing-loss review and at a pyelonephritis, neither of them an
    # attack. A lipase between attacks of chronic pancreatitis sits a little above the range, not
    # twenty times over it.
    AsTheResultReads("PT000242", "train", 17, "Serum Lipase", "Lipase", "1,240 U/L", "86 U/L"),
    AsTheResultReads("PT000242", "train", 22, "Serum Lipase", "Lipase", "1,240 U/L", "74 U/L"),
    # His iron deficiency is diagnosed at a ferritin of 8 ug/L with an MCV of 67 fL, and the
    # timeline quotes that panel and the one a year later. The three after it repeat the
    # diagnostic figure through three and a half years on iron, which is the one thing a treated
    # deficiency cannot do: the ferritin comes up into range first and the MCV follows it.
    AsTheResultReads("EV000071", "eval", 5, "Iron Studies", "Ferritin", "8 ug/L", "12 ug/L"),
    AsTheResultReads("EV000071", "eval", 5, "Iron Studies", "MCV", "68 fL", "74 fL"),
    AsTheResultReads("EV000071", "eval", 12, "Iron Studies", "Ferritin", "8 ug/L", "18 ug/L",
                     False),
    AsTheResultReads("EV000071", "eval", 12, "Iron Studies", "MCV", "68 fL", "77 fL"),
    AsTheResultReads("EV000071", "eval", 17, "Iron Studies", "Ferritin", "8 ug/L", "26 ug/L",
                     False),
    AsTheResultReads("EV000071", "eval", 17, "Iron Studies", "MCV", "68 fL", "79 fL"),
)

AS_THE_VITALS_READ: Tuple[AsTheVitalsRead, ...] = (
    # Her three reviews are three days and three readings, all of them uncontrolled: the
    # hypertension review's 158/92 on two readings stands, the diabetes review the next day reads
    # 156/94 before the intensified therapy has had time to work, and the lipid review the day
    # after that 152/90 on the thiazide added at the first.
    AsTheVitalsRead("PT000099", "train", 4, "BP", "158/92", "156/94"),
    AsTheVitalsRead("PT000099", "train", 5, "BP", "158/92", "152/90"),
    # Two psychiatric reviews a month apart, the second carrying the first's whole snapshot. A
    # ninety-year-old woman settled on an antipsychotic reads a little differently each time.
    AsTheVitalsRead("PT001436", "train", 2, "BP", "110/70", "118/72"),
    AsTheVitalsRead("PT001436", "train", 2, "weight_kg", 60.4, 59.8),
    # Two headache presentations six months apart with one set of readings between them.
    AsTheVitalsRead("PT001450", "train", 2, "BP", "123/76", "118/74"),
    AsTheVitalsRead("PT001450", "train", 2, "PR", 90, 84),
    AsTheVitalsRead("PT001450", "train", 2, "weight_kg", 58.3, 59.1),
)

AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    # Each review reports the reading it took, and names the neighbouring day as the review it
    # is rather than as today.
    AsThePassageReads("PT000099", "train", 4, "objective",
                      "BP 158/92 mmHg, raised and addressed at today's hypertension review",
                      "BP 156/94 mmHg, raised and addressed at her recent hypertension review"),
    AsThePassageReads("PT000099", "train", 4, "assessment",
                      "uncontrolled at 158/92 mmHg and her antihypertensive therapy has been "
                      "intensified at today's hypertension review",
                      "uncontrolled at 156/94 mmHg and her antihypertensive therapy has been "
                      "intensified at her recent hypertension review"),
    AsThePassageReads("PT000099", "train", 4, "plan",
                      "as revised at today's hypertension review",
                      "as revised at her recent hypertension review"),
    AsThePassageReads("PT000099", "train", 5, "objective",
                      "BP 158/92 mmHg", "BP 152/90 mmHg"),
    AsThePassageReads("PT000099", "train", 5, "assessment",
                      "uncontrolled at 158/92 mmHg earlier today, with hydrochlorothiazide 25 mg "
                      "added to her amlodipine at that visit",
                      "uncontrolled at 152/90 mmHg today, with hydrochlorothiazide 25 mg added "
                      "to her amlodipine at her recent hypertension review"),
    AsThePassageReads("PT000099", "train", 5, "assessment",
                      "at today's diabetes review", "at her recent diabetes review"),
    AsThePassageReads("PT000099", "train", 5, "plan",
                      "as revised at today's hypertension review",
                      "as revised at her recent hypertension review"),
    AsThePassageReads("PT000242", "train", 12, "objective",
                      f"Serum Lipase 1,240{A_NARROW_SPACE}U/L",
                      f"Serum Lipase 1,480{A_NARROW_SPACE}U/L"),
    AsThePassageReads("PT000242", "train", 15, "objective",
                      f"Serum lipase 1,240{A_NARROW_SPACE}U/L",
                      f"Serum lipase 980{A_NARROW_SPACE}U/L"),
    AsThePassageReads("PT001436", "train", 2, "objective",
                      f"BP 110/70{A_NARROW_SPACE}mmHg", f"BP 118/72{A_NARROW_SPACE}mmHg"),
    AsThePassageReads("PT001436", "train", 2, "objective",
                      f"weight 60.4{A_NARROW_SPACE}kg", f"weight 59.8{A_NARROW_SPACE}kg"),
    AsThePassageReads("PT001450", "train", 2, "objective",
                      "BP 123/76 mmHg, pulse 90 bpm", "BP 118/74 mmHg, pulse 84 bpm"),
    AsThePassageReads("PT001450", "train", 2, "objective",
                      "weight 58.3 kg", "weight 59.1 kg"),
)

AS_THE_HIGHLIGHT_READS: Tuple[AsTheHighlightReads, ...] = (
    AsTheHighlightReads("PT000242", "train", 12, "Serum Lipase: Lipase 1,240 U/L",
                        "Serum Lipase: Lipase 1,480 U/L"),
    AsTheHighlightReads("PT000242", "train", 15, "Serum Lipase: Lipase 1,240 U/L",
                        "Serum Lipase: Lipase 980 U/L"),
)

def _the_visit(encounters: Any, mrn: str, at: int) -> Dict[str, Any]:
    """The visit a row addresses, by its own event index.

    Raises:
        ValueError: If the record holds no visit at that index.
    """
    found = next((one for one in encounters or []
                  if (one.get("metadata") or {}).get("event_index") == at), None)
    if found is None:
        msg = f"No visit {at} of {mrn}"
        raise ValueError(msg)
    return found


def _the_metric(event: Dict[str, Any], row: AsTheResultReads) -> Dict[str, Any]:
    """The one metric a result row addresses.

    Raises:
        ValueError: If the visit does not hold that metric in that panel exactly once.
    """
    found = [metric for panel in event.get("lab_results") or []
             if panel.get("panel_name") == row.panel
             for metric in panel.get("metrics") or []
             if metric.get("name") == row.metric]
    if len(found) != 1:
        msg = (f"{row.mrn} visit {row.at}: {row.panel} holds {len(found)} {row.metric} metrics, "
               f"not one")
        raise ValueError(msg)
    return found[0]


def the_result_written(row: AsTheResultReads, event: Dict[str, Any]) -> bool:
    """Write the figure a visit measured over the one it repeats, in place.

    Args:
        row: The figure the panel holds and the one the visit measured.
        event: The visit, corrected in place.

    Returns:
        Whether the figure was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the metric holds neither figure.
    """
    metric = _the_metric(event, row)
    standing = str(metric.get("observed_value"))
    if standing == row.instead:
        return False
    if standing != row.was:
        msg = (f"{row.mrn} visit {row.at}: {row.metric} reads {standing!r}, "
               f"not the {row.was!r} that was measured")
        raise ValueError(msg)
    metric["observed_value"] = row.instead
    if row.abnormal is not None:
        metric["is_abnormal"] = row.abnormal
    return True


def the_vitals_written(row: AsTheVitalsRead, event: Dict[str, Any]) -> bool:
    """Write the reading a visit took over the one it repeats, in place.

    Args:
        row: The field, the reading it holds and the reading the visit took.
        event: The visit, corrected in place.

    Returns:
        Whether the reading was written.

    Raises:
        ValueError: If the field holds neither reading.
    """
    vitals = event.get("vitals") or {}
    standing = vitals.get(row.field)
    if standing == row.instead:
        return False
    if standing != row.was:
        msg = (f"{row.mrn} visit {row.at}: {row.field} reads {standing!r}, not {row.was!r}")
        raise ValueError(msg)
    vitals[row.field] = row.instead
    return True


def the_passage_written(row: AsThePassageReads, event: Dict[str, Any]) -> bool:
    """Write a note's restatement of a figure to the figure its panel now holds, in place.

    Args:
        row: The passage the note holds and the passage it should hold.
        event: The visit, corrected in place.

    Returns:
        Whether the passage was written.

    Raises:
        ValueError: If the field does not hold the old passage exactly once.
    """
    body = (event.get("note") or {}).get("note") or {}
    standing = str(body.get(row.field) or "")
    if row.instead in standing:
        return False
    if standing.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at}: {row.field} holds {row.was!r} "
               f"{standing.count(row.was)} times, not once")
        raise ValueError(msg)
    body[row.field] = standing.replace(row.was, row.instead, 1)
    return True


def the_highlight_written(row: AsTheHighlightReads, patient: Dict[str, Any]) -> bool:
    """Write a timeline highlight to the figure its panel now holds, in place.

    Args:
        row: The highlight the timeline holds and the one it should hold.
        patient: The patient, corrected in place.

    Returns:
        Whether the highlight was written.

    Raises:
        ValueError: If the timeline entry does not hold the old highlight exactly once.
    """
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") != row.at:
            continue
        highlights = (entry.get("key_highlights") or {}).get("lab_highlights") or []
        if row.instead in highlights:
            return False
        if highlights.count(row.was) != 1:
            msg = (f"{row.mrn} event {row.at}: the timeline holds {row.was!r} "
                   f"{highlights.count(row.was)} times, not once")
            raise ValueError(msg)
        highlights[highlights.index(row.was)] = row.instead
        return True
    msg = f"{row.mrn}: no timeline entry for event {row.at}"
    raise ValueError(msg)


def _charts(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Correct one cohort's repeated figures and readings."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted: Dict[str, int] = {}
    for label, rows, written in (
            ("a repeated result given the figure its visit measured", AS_THE_RESULT_READS,
             the_result_written),
            ("a repeated snapshot given the reading its visit took", AS_THE_VITALS_READ,
             the_vitals_written),
            ("a note restating a figure that moved", AS_THE_PASSAGE_READS,
             the_passage_written)):
        for row in (one for one in rows if one.cohort == cohort):
            if written(row, _the_visit(charts.get(row.mrn), row.mrn, row.at)):
                counted[label] = counted.get(label, 0) + 1
    if counted and not dry_run:
        write(path, charts)
    return counted


def _profiles(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Correct one cohort's timeline highlights.

    Raises:
        ValueError: If a measured patient is no longer in the cohort.
    """
    path = DATA_DIR / PROFILE_FILES[cohort]
    patients = read(path)
    written = 0
    for row in (one for one in AS_THE_HIGHLIGHT_READS if one.cohort == cohort):
        patient = next((one for one in patients if str(one.get("mrn_no")) == row.mrn), None)
        if patient is None:
            msg = f"No patient {row.mrn}"
            raise ValueError(msg)
        written += the_highlight_written(row, patient)
    if written and not dry_run:
        write(path, patients)
    return {"a timeline highlight following its panel": written} if written else {}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Correct one cohort, charts and profiles together."""
    return {**_charts(cohort, dry_run), **_profiles(cohort, dry_run)}


def main() -> None:
    """Let every repeated result be the one its own visit measured."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
