"""Let a quoted figure be the one the record holds.

A note that quotes a number is checkable: the panel beside it, the chart row above it, or the
neighbouring visits settle what the number was. Seventeen passages, three recorded weights, one
infusion rate and three stored results in five records disagree with their own record, and in each
of them the record says which side moves.

**One number in three slots.** PT000326's septic four-month-old has 3632 written into a saline
bolus, an admission C-reactive protein and a pulse, in one narrative and nowhere else in the
corpus. The record holds all three figures itself: the order is 120 mL, which is 24 mL/kg of her
4.9 kg; the day-one panel reads 346 mg/L against a reference of under five; and the chart's 18:00
and 22:00 rows read 136 and 134 bpm. The respiratory rates in the same parenthesis are the chart's
39 and 36 rather than the 34 and 30 written beside them, so the whole parenthesis comes to the two
chart rows it claims to summarise. A detector looking for digits run together -- "PR 9216 bpm" --
does not see this one, because 3632 is a number of a shape a volume could have.

That narrative then describes the same baby with an adult's pulse and breathing in three more
sentences: a heart rate of 130, 110 and 90 and a respiratory rate of 38, 28 and 19, where its own
hourly chart reads 139, 132 and 126 and 41, 35 and 31. The chart is right and consistent -- no
four-month-old recovering from septic shock has a pulse of ninety -- and the blood pressure,
temperature and saturation in each of those sentences already match it exactly, so the two figures
that do not are the ones that moved. All five sentences of that narrative now read as its chart
does, figure for figure.

**A figure the panel contradicts.** PT000031's hyperosmolar visit reports "Serum glucose
580 mg/dL" beside a panel of 810, and a hyperosmolar state is defined above 600, so the panel is
the side that is right. Its hypertensive admission pairs "creatinine 2.5 mg/dL, eGFR 38" when the
panel pairs 2.5 with 22 and 1.6 with 38; the rate is the figure
`let_a_filtration_rate_be_race_free` recomputed from the 1.6, so the creatinine is the side that
moves. The same assessment calls that day's nephropathy "early", and the daily notes quote the
peak creatinine twice as though it were the discharge value when the series falls to 1.4 by
day five. Two days later the same panel gives one creatinine of 1.4 two different filtration
rates, so one of the pair moves to 1.5, the figure its own rate of 41 is computed from. Its last
visit reads "normal renal function with creatinine 0.47 mg/dL" -- below the reference range it is
printed against and flagged abnormal while the prose calls it normal -- where 0.65 is both in range
and the figure its stated rate of 113 comes from. EV000148's ulcer review calls a haemoglobin of
15.3 "within normal limits" twenty-five days after a documented 11.4 and before a 9.0, a rise no
record without a transfusion can hold.

**A dose the order contradicts.** PT000441's urinary infection prescribes "cefixime 100 mg orally
twice daily" against an order of 200, which is also the adult dose; its shoulder reduction
prescribes "paracetamol 400 mg PO three times daily ... to reduce inflammation" against an order of
1000, at a strength paracetamol is not made in and for an effect it does not have. PT000210's
ketoacidosis runs its insulin at 10.5 units an hour, which is the rate its own plan's
0.1 units/kg/hour gives for 105 kg, and the weight moves, so the rate moves with it.

**A unit the record does not use.** PT000456 and PT000441 each close on a lipid target in mg/dL in
records that report every lipid in mmol/L.

**A body the record does not weigh.** PT000441's visit 7 records 115 kg with a body mass index of
36.9 -- arithmetic for 115 kg, so the whole visit was built for it -- between neighbours of 93.4
and 102, while its own note denies any recent weight change; 95 kg and 30.5 are what the visits
around it and its own later notes hold. PT000210's ketoacidosis records 105.5 kg between two of
96. PT000456's last visit records 70 kg where every one of the ten before it records 78.

**A sentence that stops mid-item.** PT000441's shoulder plan has an empty "5. Rehabilitation:",
and its no-anti-inflammatory clause says the analgesia is paracetamol beside an order for morphine.

Usage:
    python src/sampling/let_a_quoted_figure_be_the_one_the_record_holds.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

PASSAGES_THE_RECORD_CONTRADICTS = 23
RECORDS_THEY_SIT_IN = 6


class AsTheFigureReads(NamedTuple):
    """One passage quoting a figure its own record contradicts."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_FIGURE_READS: Tuple[AsTheFigureReads, ...] = (
    # PT000326's septic four-month-old carries one number, 3632, in three slots of one narrative:
    # a saline bolus, an admission C-reactive protein and a pulse. The record holds all three
    # itself -- the order is 120 mL, which is 24 mL/kg of her 4.9 kg; the day-one panel reads
    # 346 mg/L; and the chart's 18:00 and 22:00 rows read 136 and 134 bpm. The respiratory rates
    # in the same parenthesis are the chart's 39 and 36, not the 34 and 30 written there.
    AsTheFigureReads(
        "main", "PT000326", 4, "hospital_course_narrative",
        "a 3632 mL 0.9% saline bolus", "a 120 mL 0.9% saline bolus"),
    AsTheFigureReads(
        "main", "PT000326", 4, "hospital_course_narrative",
        "CRP (3632 mg/L)", "CRP (346 mg/L)"),
    AsTheFigureReads(
        "main", "PT000326", 4, "hospital_course_narrative",
        "PR 3632 \u2192 115, Temp 38.0 \u2192 37.8 \u00b0C, RR 34 \u2192 30",
        "PR 136 \u2192 134, Temp 38.0 \u2192 37.8 \u00b0C, RR 39 \u2192 36"),
    AsTheFigureReads(
        "main", "PT000326", 4, "hospital_course_narrative",
        "PR 130, Temp 38.5 °C, RR 38",
        "PR 139, Temp 38.5 °C, RR 41"),
    AsTheFigureReads(
        "main", "PT000326", 4, "hospital_course_narrative",
        "PR 110, Temp 37.5 °C, RR 28",
        "PR 132, Temp 37.5 °C, RR 35"),
    AsTheFigureReads(
        "main", "PT000326", 4, "hospital_course_narrative",
        "PR 90, Temp 36.6 °C, RR 19",
        "PR 126, Temp 36.6 °C, RR 31"),
    AsTheFigureReads(
        "main", "PT000031", 10, "objective",
        "Serum glucose 580 mg/dL (↑)", "Serum glucose 810 mg/dL (↑)"),
    AsTheFigureReads(
        "main", "PT000031", 10, "objective",
        "20 mL of KCl 2 mEq/mL given intravenously as a push",
        "20 mL of KCl 2 mEq/mL diluted in a litre of normal saline and infused over four "
        "hours"),
    AsTheFigureReads(
        "main", "PT000031", 10, "plan",
        "give KCl 20 mEq IV push when K⁺ <5",
        "give KCl 20 mEq diluted in intravenous fluid over four hours when K⁺ <5"),
    AsTheFigureReads(
        "main", "PT000031", 19, "assessment",
        "limited to early hypertensive nephropathy (creatinine 2.5 mg/dL, eGFR "
        "38 mL/min/1.73 m²,",
        "limited to an acute kidney injury on hypertensive nephropathy (creatinine "
        "1.6 mg/dL, eGFR 38 mL/min/1.73 m²,"),
    AsTheFigureReads(
        "main", "PT000031", 19, "daily_notes",
        "Daily electrolytes show gradual fall in creatinine to 2.5 mg/dL and stable "
        "potassium.",
        "Daily electrolytes show a creatinine peaking at 2.5 mg/dL and falling to "
        "1.4 mg/dL by Day 5, with stable potassium."),
    AsTheFigureReads(
        "main", "PT000031", 19, "daily_notes",
        "BP 134/76, creatinine 2.5 mg/dL, no chest symptoms",
        "BP 134/76, creatinine 1.4 mg/dL, no chest symptoms"),
    AsTheFigureReads(
        "main", "PT000031", 25, "objective",
        "creatinine 0.47 mg/dL", "creatinine 0.65 mg/dL"),
    AsTheFigureReads(
        "main", "PT000456", 10, "plan",
        "if LDL remains >100 mg/dL", "if LDL remains above 2.6 mmol/L"),
    AsTheFigureReads(
        "main", "PT000456", 11, "objective",
        "He weighs 70 kg", "He weighs 78 kg"),
    AsTheFigureReads(
        "main", "PT000441", 7, "objective",
        "Weight 115 kg, height 176.5 cm (BMI 36.9 kg/m²)",
        "Weight 95 kg, height 176.5 cm (BMI 30.5 kg/m²)"),
    AsTheFigureReads(
        "main", "PT000441", 7, "assessment",
        "Obesity (BMI 36.9 kg/m²)", "Obesity (BMI 30.5 kg/m²)"),
    AsTheFigureReads(
        "main", "PT000441", 18, "plan",
        "paracetamol 400 mg PO three times daily for 5 days, with food, to reduce "
        "inflammation",
        "paracetamol 1000 mg PO four times daily for 5 days, with food, for pain"),
    AsTheFigureReads(
        "main", "PT000441", 18, "plan",
        "5. Rehabilitation:.",
        "5. Rehabilitation: refer to physiotherapy once the sling comes off, for range-of-motion "
        "work and rotator-cuff strengthening."),
    AsTheFigureReads(
        "main", "PT000441", 18, "plan",
        "so the analgesia is paracetamol, and the family is told",
        "so the analgesia is paracetamol with the short course of morphine above, and the family "
        "is told"),
    AsTheFigureReads(
        "main", "PT000441", 20, "plan",
        "cefixime 100 mg orally twice daily for five days",
        "cefixime 200 mg orally twice daily for five days"),
    AsTheFigureReads(
        "main", "PT000441", 29, "assessment",
        "LDL‑C 120 mg/dL", "LDL‑C 4.1 mmol/L"),
    AsTheFigureReads(
        "eval", "EV000148", 9, "objective",
        "haemoglobin 15.3 g/dL", "haemoglobin 12.4 g/dL"),
)


class AsTheBodyIsWeighed(NamedTuple):
    """One recorded weight its neighbouring visits refuse."""

    cohort: str
    mrn: str
    at: int
    was: float
    instead: float


AS_THE_BODY_IS_WEIGHED: Tuple[AsTheBodyIsWeighed, ...] = (
    AsTheBodyIsWeighed("main", "PT000441", 7, 115.0, 95.0),
    AsTheBodyIsWeighed("main", "PT000210", 13, 105.5, 96.0),
    AsTheBodyIsWeighed("main", "PT000456", 11, 70.0, 78.0),
)


class AsTheRateIsRun(NamedTuple):
    """One infusion rate computed from a weight that has moved."""

    cohort: str
    mrn: str
    at: int
    drug: str
    was: float
    instead: float


AS_THE_RATE_IS_RUN: Tuple[AsTheRateIsRun, ...] = (
    AsTheRateIsRun("main", "PT000210", 13, "Regular insulin", 10.5, 9.6),
)


class AsTheResultIsStored(NamedTuple):
    """One stored result whose figure or flag its own panel refuses."""

    cohort: str
    mrn: str
    at: int
    metric: str
    was: str
    instead: Optional[str]
    abnormal: Optional[bool]


AS_THE_RESULT_IS_STORED: Tuple[AsTheResultIsStored, ...] = (
    # One creatinine of 1.4 is given both 41 and 45; 1.5 is the figure 41 is computed from.
    AsTheResultIsStored("main", "PT000031", 19, "Serum Creatinine", "1.4 mg/dL", "1.5 mg/dL", None),
    AsTheResultIsStored("main", "PT000031", 25, "Creatinine", "0.47 mg/dL", "0.65 mg/dL", False),
    AsTheResultIsStored("main", "PT000031", 10, "Urine Glucose", "Positive (≥500 mg/dL)",
                        None, True),
)


def the_figure_settled(encounters: Sequence[Dict[str, Any]], row: AsTheFigureReads) -> int:
    """Let one passage quote the figure its record holds.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the passage as it reads.

    Returns:
        1 if the passage moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit, the field or the passage is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        note = (encounter.get("note") or {}).get("note") or {}
        written = note.get(row.field)
        if not isinstance(written, str):
            msg = f"{row.mrn} visit {row.at} has no {row.field} to correct"
            raise ValueError(msg)
        if row.was not in written:
            if row.instead in written:
                return 0
            msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
            raise ValueError(msg)
        note[row.field] = written.replace(row.was, row.instead)
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_body_settled(encounters: Sequence[Dict[str, Any]], row: AsTheBodyIsWeighed) -> int:
    """Let one recorded weight be the one its neighbouring visits hold.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit and the weight as it reads.

    Returns:
        1 if the weight moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit is not there, or holds neither weight.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        vitals = encounter.get("vitals") or {}
        if vitals.get("weight_kg") == row.instead:
            return 0
        if vitals.get("weight_kg") != row.was:
            msg = f"{row.mrn} visit {row.at} weighs {vitals.get('weight_kg')}, not {row.was}"
            raise ValueError(msg)
        vitals["weight_kg"] = row.instead
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_rate_settled(encounters: Sequence[Dict[str, Any]], row: AsTheRateIsRun) -> int:
    """Let one infusion rate answer to the weight its visit now records.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the drug and the rate as it reads.

    Returns:
        1 if the rate moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit or the order is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        for order in encounter.get("medications") or []:
            if order["drug_name"] != row.drug:
                continue
            if order["dosage"] == row.instead:
                return 0
            if order["dosage"] != row.was:
                msg = f"{row.mrn} visit {row.at} runs {row.drug} at {order['dosage']}"
                raise ValueError(msg)
            order["dosage"] = row.instead
            return 1
        msg = f"{row.mrn} visit {row.at} has no {row.drug} order"
        raise ValueError(msg)
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_readings_of(encounter: Dict[str, Any], metric: str) -> List[Dict[str, Any]]:
    """Every reading of one metric in one visit, in the order the panels print them.

    Args:
        encounter: One visit of a chart.
        metric: The metric's name, as the panel spells it.

    Returns:
        The readings, which for a recovering series is more than one.
    """
    return [reading for panel in encounter.get("lab_results") or []
            for reading in panel.get("metrics") or [] if reading["name"] == metric]


def the_reading_is_settled(readings: Sequence[Dict[str, Any]], row: AsTheResultIsStored) -> bool:
    """Say whether a visit's readings already hold what the row asks for.

    Args:
        readings: Every reading of the row's metric in that visit.
        row: The visit, the metric and the value as it reads.

    Returns:
        `True` if the figure, or the flag when only the flag moves, is already there.
    """
    if row.instead is None:
        return all(reading["is_abnormal"] == row.abnormal for reading in readings)
    return any(str(reading["observed_value"]) == row.instead for reading in readings)


def the_result_settled(encounters: Sequence[Dict[str, Any]], row: AsTheResultIsStored) -> int:
    """Let one stored result read, and be flagged, the way its panel reads it.

    Only the first matching reading moves: PT000031's recovering creatinine is a series, and the
    row names the reading whose filtration rate its figure does not give.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the metric and the value as it reads.

    Returns:
        How many stored readings moved.

    Raises:
        ValueError: If the visit or the reading is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        readings = the_readings_of(encounter, row.metric)
        if the_reading_is_settled(readings, row):
            return 0
        moved = 0
        for reading in readings:
            if str(reading["observed_value"]) != row.was:
                continue
            if row.instead is not None:
                reading["observed_value"] = row.instead
            if row.abnormal is not None:
                reading["is_abnormal"] = row.abnormal
            moved += 1
            if row.instead is not None:
                return moved
        if moved:
            return moved
        msg = f"{row.mrn} visit {row.at} has no {row.metric} reading {row.was}"
        raise ValueError(msg)
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every quoted figure in one cohort be the one its record holds.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_FIGURE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a passage quoting a figure its record contradicts",
                  the_figure_settled(emr[row.mrn], row))
    for row in AS_THE_BODY_IS_WEIGHED:
        if row.cohort == cohort and row.mrn in emr:
            tally("a weight its neighbouring visits refuse", the_body_settled(emr[row.mrn], row))
    for row in AS_THE_RATE_IS_RUN:
        if row.cohort == cohort and row.mrn in emr:
            tally("an infusion rate computed from a weight that moved",
                  the_rate_settled(emr[row.mrn], row))
    for row in AS_THE_RESULT_IS_STORED:
        if row.cohort == cohort and row.mrn in emr:
            tally("a stored result its own panel refuses", the_result_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a quoted figure be the one the record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
