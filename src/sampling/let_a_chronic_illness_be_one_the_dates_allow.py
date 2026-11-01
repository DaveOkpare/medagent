"""Let a chronic kidney failure be one the dates in its own record allow.

Sixteen visits across eleven records code a chronic kidney disease inside ninety days of a normal
kidney. Four of them say only "Chronic kidney disease" beside a normal reading of their own, which
is a real thing to carry -- the early stages are defined by protein in the urine, not by the rate
-- and those stay.

The other twelve, in six records, either name uraemia, hyperkalaemia or a stage, or sit beside a
failing reading of their own. None of those arises from a normal creatinine inside three months,
and chronic means more than three months by definition. Each of the six has the same shape: a creatinine measured normal at one visit, six to thirteen times higher at
the next thirty to sixty days later, and chronic kidney failure coded at that second visit.

  PT000037   65 then 608 in sixty days     (144 and 142 in the same panel as the 65)
  PT000104   53 then 434 in sixty days
  PT000134   53 then 700 in fifty-nine days, held for six months
  PT000272   89 then 630 in thirty days
  PT000397   60 then 646 in sixty days
  PT000996   44 then 327 in thirty days

Four of them share one admission template -- reduced urine, breathlessness, vomiting, itching and
confusion, with asterixis, uraemic fetor and a pericardial rub -- which is uraemia, and which an
acute injury produces exactly as well as a chronic one. So the label moves and the clinical
picture stays. Where the record showed some impairment already, the label says acute on chronic.
Where it staged the failure, the stage goes with it, because an acute injury is staged one to
three and not one to five.

The label lives in six places at a visit, and the viewer reads two of them against each other: the
coded diagnosis, the condition the chart says the visit is linked to, the same field on the
planned timeline, the planned summary, the planned diagnosis highlight, and the admission and
discharge diagnoses in the note. All of them move together.

Two records also claim the chronic disease as history. One narrative opens "a 58-year-old woman
with known HIV infection on ART, chronic kidney disease and chronic otitis media" sixty days after
a creatinine of 60, and another reads "Background: chronic kidney disease, followed in the renal
clinic" thirty days after a creatinine of 44. Neither background exists, and both say so instead.

What the measurement refuted. PT000073's seventh visit codes a stage 4 eighty days after a
filtration rate of 68, but its own summary records three months of tiredness, poor appetite and
ankle swelling. The symptoms carry the chronicity even though the figure does not, so the label
stands.

PT000295 was flagged by the same detector and is a different fault: its creatinine runs 405 for a
year with a single 96 and a 142 in the middle, in two panels of one visit, so the figures are the
outliers and not the label. Measuring that arm found eleven visits whose highest creatinine is
under half both neighbours' lowest, nine of them between readings clearly in failure. They belong
with the counts their neighbours refute rather than here.

Usage:
    python src/sampling/let_a_chronic_illness_be_one_the_dates_allow.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

# How long an illness has to have lasted to be called chronic.
A_CHRONIC_ILLNESS_HAS_LASTED_DAYS = 90
# A kidney reading that is not failing. The creatinine arrives in either unit.
A_NORMAL_FILTRATION_RATE = 60.0
A_NORMAL_CREATININE_IN_MILLIGRAMS = 1.2
A_NORMAL_CREATININE_IN_MICROMOLES = 106.0
IT_MEASURES_A_FILTRATION_RATE = re.compile(r"glomerular filtration|eGFR", re.IGNORECASE)
IT_MEASURES_A_CREATININE = re.compile(r"creatinin", re.IGNORECASE)
AS_A_FIGURE_IS_WRITTEN = re.compile(r"(\d+(?:\.\d+)?)")
# The chronic labels that cannot be reached in ninety days, as against a plain "chronic kidney
# disease", which an early stage carries with a normal rate.
IT_IS_A_CHRONIC_FAILURE = re.compile(
    r"chronic kidney disease[^,]{0,8}(?:,? (?:stage [45]|with uraemia))|chronic renal failure",
    re.IGNORECASE)
IT_IS_A_CHRONIC_KIDNEY_DISEASE = re.compile(r"chronic kidney disease", re.IGNORECASE)
# A label that names the injury makes no claim about how long the failure has lasted, even where
# it also names the chronic disease the injury landed on.
IT_NAMES_AN_ACUTE_INJURY = re.compile(r"acute kidney injury", re.IGNORECASE)


class AsTheLabelReads(NamedTuple):
    """One visit's label for a kidney failure its own dates put at days rather than months."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str
    code: str


AN_ACUTE_INJURY = "N17.9"
AS_THE_LABEL_READS: Tuple[AsTheLabelReads, ...] = (
    # His earlier panel reads 144 and 142 beside its 65, so some impairment was already there.
    AsTheLabelReads("main", "PT000037", 2, "Chronic kidney disease with uraemia and hyperkalaemia",
                    "Acute kidney injury on chronic kidney disease, with uraemia and "
                    "hyperkalaemia", AN_ACUTE_INJURY),
    AsTheLabelReads("main", "PT000104", 2, "Chronic kidney disease with uraemia and hyperkalaemia",
                    "Acute kidney injury with uraemia and hyperkalaemia", AN_ACUTE_INJURY),
    AsTheLabelReads("main", "PT000272", 2, "Chronic kidney disease with uraemia and hyperkalaemia",
                    "Acute kidney injury with uraemia and hyperkalaemia", AN_ACUTE_INJURY),
    AsTheLabelReads("main", "PT000397", 3, "Chronic kidney disease with uraemia and hyperkalaemia",
                    "Acute kidney injury with uraemia and hyperkalaemia", AN_ACUTE_INJURY),
    # A thirteen-fold rise is a stage 3 injury on the scale an acute injury is staged by.
    AsTheLabelReads("main", "PT000134", 9, "Chronic kidney disease, stage 5 (kidney failure)",
                    "Acute kidney injury, stage 3", AN_ACUTE_INJURY),
    AsTheLabelReads("main", "PT000134", 10, "Chronic kidney disease, stage 5 (kidney failure)",
                    "Acute kidney injury, stage 3", AN_ACUTE_INJURY),
    AsTheLabelReads("main", "PT000134", 12, "Chronic kidney disease, stage 5 (kidney failure)",
                    "Acute kidney injury, stage 3", AN_ACUTE_INJURY),
    AsTheLabelReads("main", "PT000996", 2, "Chronic kidney disease", "Acute kidney injury",
                    AN_ACUTE_INJURY),
    # Forty-five days after the acute pyelonephritis that took his rate from 86 to 32.
    AsTheLabelReads("main", "PT000483", 13, "Chronic kidney disease",
                    "Acute kidney injury following acute pyelonephritis", AN_ACUTE_INJURY),
    # Ten and fourteen days after a filtration rate of 99, and the second visit calls the cause
    # long-standing hypertension and diabetes.
    AsTheLabelReads("eval", "EV000130", 3, "Chronic Kidney Disease", "Acute kidney injury",
                    AN_ACUTE_INJURY),
    AsTheLabelReads("eval", "EV000130", 4, "Chronic Kidney Disease", "Acute kidney injury",
                    AN_ACUTE_INJURY),
)

# The condition a visit says it is linked to, which the viewer reads against the coded diagnosis.
AS_THE_LINK_READS: Dict[str, str] = {"Chronic Kidney Disease": "Acute Kidney Injury"}


class AsThePassageReads(NamedTuple):
    """One passage claiming a chronic kidney disease as history the record does not hold."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    # These two anchor on the text the label swap above leaves: an acute injury is staged one to
    # three, so a stage carried over from the chronic scale has to come off.
    AsThePassageReads(
        "main", "PT000483", 13, "assessment",
        "Acute kidney injury following acute pyelonephritis, stage 4 (eGFR 29",
        "Acute kidney injury following acute pyelonephritis (eGFR 29"),
    AsThePassageReads(
        "eval", "EV000130", 3, "assessment",
        "Acute kidney injury, stage 3b (eGFR 36", "Acute kidney injury (eGFR 36"),
    AsThePassageReads(
        "eval", "EV000130", 4, "assessment",
        "compatible with stage 3 chronic kidney disease secondary to long\u2011standing "
        "hypertension and diabetes",
        "compatible with an acute kidney injury rather than a long\u2011standing disease, the filtration "
        "rate having measured 99 ten days ago"),
    AsThePassageReads(
        "main", "PT000397", 3, "hospital_course_narrative",
        "with known HIV infection on ART, chronic kidney disease and chronic otitis media",
        "with known HIV infection on ART and chronic otitis media, and a creatinine measured "
        "normal two months ago"),
    AsThePassageReads(
        "main", "PT000996", 2, "hospital_course_narrative",
        "Background: chronic kidney disease, followed in the renal clinic;",
        "Background: the kidney function measured normal at last month's admission;"),
)


def the_kidney_reading_in(metric: Dict[str, Any]) -> Optional[bool]:
    """Whether one reported metric says the kidney is working.

    Args:
        metric: One reported result.

    Returns:
        `True` where it is a normal kidney reading, `False` where it is an abnormal one, and
        `None` where it does not measure the kidney at all.
    """
    named, value = str(metric.get("name") or ""), str(metric.get("observed_value") or "")
    found = AS_A_FIGURE_IS_WRITTEN.search(value)
    if not found:
        return None
    figure = float(found.group(1))
    if IT_MEASURES_A_FILTRATION_RATE.search(named):
        return figure >= A_NORMAL_FILTRATION_RATE
    if not IT_MEASURES_A_CREATININE.search(named):
        return None
    if "mg/dL" in value:
        return figure <= A_NORMAL_CREATININE_IN_MILLIGRAMS
    if "umol" in value or "µmol" in value:
        return figure <= A_NORMAL_CREATININE_IN_MICROMOLES
    return None


def the_days_a_normal_kidney_was_last_measured(
        encounters: Sequence[Dict[str, Any]], encounter: Dict[str, Any]) -> Optional[float]:
    """How long before one visit the record last measured a working kidney.

    Args:
        encounters: The patient's visits.
        encounter: The visit the label sits at.

    Returns:
        The gap in days, or `None` where no earlier visit measured one.
    """
    when = _when(encounter)
    gaps = [_when(one) - when for one in encounters
            if _when(one) > when
            and any(the_kidney_reading_in(metric)
                    for panel in one.get("lab_results") or ()
                    for metric in panel.get("metrics") or ())]
    return min(gaps) if gaps else None


def the_failures_the_dates_deny(emr: Dict[str, Any]) -> List[Tuple[str, int, float]]:
    """Every visit coding a chronic kidney failure within ninety days of a working kidney.

    A plain "chronic kidney disease" is not counted: its early stages are defined by protein in
    the urine and sit beside a normal rate. Only uraemia, hyperkalaemia and a stage are.

    Args:
        emr: The cohort's visits, keyed by record number.

    Returns:
        One row per visit, as the record number, the event number and the gap in days.
    """
    found = []
    for mrn, encounters in emr.items():
        for encounter in encounters:
            coded = " ".join(str(one.get("name"))
                             for one in (encounter.get("metadata") or {}).get("diagnoses") or ())
            if IT_NAMES_AN_ACUTE_INJURY.search(coded):
                continue
            if not IT_IS_A_CHRONIC_FAILURE.search(coded) \
                    and not (IT_IS_A_CHRONIC_KIDNEY_DISEASE.search(coded)
                             and _it_measures_a_failing_kidney(encounter)):
                continue
            gap = the_days_a_normal_kidney_was_last_measured(encounters, encounter)
            if gap is not None and gap < A_CHRONIC_ILLNESS_HAS_LASTED_DAYS:
                found.append((mrn, encounter["metadata"]["event_index"], gap))
    return found


def _it_measures_a_failing_kidney(encounter: Dict[str, Any]) -> bool:
    """Whether one visit's own panels report a kidney that is not working.

    A plain "chronic kidney disease" beside a normal rate is an early stage, which is defined by
    protein in the urine. Beside a failing one it is a claim about how long the failure has lasted.
    """
    return any(the_kidney_reading_in(metric) is False
               for panel in encounter.get("lab_results") or ()
               for metric in panel.get("metrics") or ())


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str((encounter.get("metadata") or {}).get("date_offset") or "")) or 0.0)


def the_label_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                      row: AsTheLabelReads) -> Optional[bool]:
    """Put one visit's label on the illness its own dates allow, everywhere it reads, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.
        row: The label, and how it should read.

    Returns:
        `True` where it was settled, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    visit = _the_visit_at(encounters, row.at)
    if visit is None:
        return False
    metadata = visit.get("metadata") or {}
    named = [one for one in metadata.get("diagnoses") or () if str(one.get("name")) == row.was]
    if not named:
        return None if any(str(one.get("name")) == row.instead
                           for one in metadata.get("diagnoses") or ()) else False
    for diagnosis in named:
        diagnosis["name"] = row.instead
        diagnosis["icd10_code"] = row.code
    entry = _the_planned_visit(patient, row.at)
    for holder in (metadata, entry):
        linked = str((holder or {}).get("linked_condition") or "")
        if linked in AS_THE_LINK_READS:
            holder["linked_condition"] = AS_THE_LINK_READS[linked]
    _the_label_retyped((visit.get("note") or {}).get("note") or {}, row)
    _the_label_retyped(entry or {}, row, field="encounter_summary")
    _the_highlight_retyped(entry, row)
    return True


def _the_label_retyped(holder: Dict[str, Any], row: AsTheLabelReads,
                       field: Optional[str] = None) -> None:
    """Replace the label wherever it is written in one holder's string fields."""
    fields = [field] if field else list(holder)
    for one in fields:
        written = holder.get(one)
        if isinstance(written, str) and row.was in written:
            holder[one] = written.replace(row.was, row.instead)


def _the_highlight_retyped(entry: Optional[Dict[str, Any]], row: AsTheLabelReads) -> None:
    """Replace the label in one planned visit's diagnosis highlights."""
    listed = ((entry or {}).get("key_highlights") or {}).get("diagnosis_highlights")
    for place, one in enumerate(listed or ()):
        if row.was in str(one):
            listed[place] = str(one).replace(row.was, row.instead)


def the_passage_settled(encounters: Sequence[Dict[str, Any]],
                        row: AsThePassageReads) -> Optional[bool]:
    """Retype one passage claiming a history the record does not hold, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        row: The passage, and how it should read.

    Returns:
        `True` where it was retyped, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    body = ((_the_visit_at(encounters, row.at) or {}).get("note") or {}).get("note") or {}
    written = str(body.get(row.field) or "")
    if row.instead in written:
        return None
    if written.count(row.was) != 1:
        return False
    body[row.field] = written.replace(row.was, row.instead)
    return True


def _the_visit_at(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, or `None` where the chart holds no such visit."""
    for encounter in encounters:
        if (encounter.get("metadata") or {}).get("event_index") == at:
            return encounter
    return None


def _the_planned_visit(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One planned event of a timeline, or `None` where the timeline holds no such event."""
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") == at:
            return entry
    return None


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's chronic labels against the dates their records give."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    held = {str(patient["mrn_no"]): patient for patient in patients}
    counted: Dict[str, int] = {}
    for label in AS_THE_LABEL_READS:
        if label.cohort != cohort or label.mrn not in held:
            continue
        settled = the_label_settled(held[label.mrn], emr.get(label.mrn) or [], label)
        if settled is None:
            continue
        key = ("a chronic label its own dates deny" if settled
               else "LABELS NOT FOUND")
        counted[key] = counted.get(key, 0) + 1
    for passage in AS_THE_PASSAGE_READS:
        if passage.cohort != cohort:
            continue
        settled = the_passage_settled(emr.get(passage.mrn) or [], passage)
        if settled is None:
            continue
        key = ("a history the record does not hold" if settled else "PASSAGES NOT FOUND")
        counted[key] = counted.get(key, 0) + 1
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a chronic illness be one the dates allow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
