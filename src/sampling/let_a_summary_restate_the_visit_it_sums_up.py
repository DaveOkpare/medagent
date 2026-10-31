"""Let a planned summary restate the visit it sums up.

A visit measures a patient once, and three places record it: the structured vitals, the note that
examined them, and the planned summary that recounts the visit afterwards. Fifteen summaries state
a weight their own visit denies, and the figures say plainly where they came from. Five adults are
given a child's weight -- a man of forty at 40.1 kg, three patients in their sixties at 24, 25 and
15.8 -- and a four-year-old is given an adult's, 40.4 kg against the 16.1 her chart and her note
both record. One repeats a weight its own note calls the patient's "previous recorded weight",
seven and a half kilograms below the weight that visit took.

The structured vitals are the measurement and the prose restates them, which the records bear out:
every one of these fifteen keeps the height the chart holds while losing the weight, and one visit's
artesunate -- 140.2 mg, which is 2.4 mg/kg of 58.4 kilograms and not of the 89.7 its note writes --
is dosed off the charted figure. So the charted weight stands, and in the three records whose note
agrees with the summary instead, the note moves with it.

One record is not a figure but a whole visit. A woman of seventy-nine admitted for five nights with
severe dehydration has a discharge narrative that is entirely an adult's -- "BP 80/50, HR 110,
RR 26, weight 54.0 kg", rising to 56.3 kilograms and a pulse of 72 by day five -- beside a summary
that is entirely a toddler's: a pulse of 168, a respiratory rate of 44, nine kilograms on arrival
and 10.1 at discharge, "tolerating age-appropriate diet". Her observation chart is the toddler's
too, running 150 and 36 where the narrative says 110 and 26 at the same clock time, and recording
9.9 and 10.1 kilograms in the nursing notes on the days the narrative weighs her at 55.8 and 56.3.
The narrative states a figure for every hour the chart has a row for, so the chart answers to it.

And one summary is another visit's. A child admitted twice for bacterial meningitis thirteen months
apart has, for the second admission, the first admission's summary word for word -- with the 40.4
kilograms appended. Her second note is its own visit: a recurrent episode, and a work-up for the
reason it recurred. The summary is written from that note. Her weight is the same 16.1 kilograms at
both admissions as well, thirteen months apart in a child who was two at the first and three at the
second, so the second admission takes the weight and height a year of growth gives her, and the two
orders that are calculated from them follow.

Measured and left alone:

* **Two premature infants** whose summaries weigh them at 2.1 kg where the chart says 3.5 and 4.6.
  Both summaries also recall a birth weight of 1.8 kg at thirty-three weeks "now 3 weeks old", and
  2.1 kg is what eighteen grams per kilogram per day comes to from there -- so the summary's
  arithmetic and the chart's figure each have a case, and which is the measurement is not settled
  from inside the record.
* **Four summaries reading "weight 4 kg below usual"**, which is a loss and not a weight.
* **A hundred and thirty-two records whose note states a pulse, rate or weight the vitals block
  does not.** An inpatient note and a discharge summary record a course, so the first figure in the
  prose is usually a later day's and the vitals block is the admission's; separating a real
  disagreement from that wants an anchor on the note's own first timestamp, which this pass does
  not have. The one certain member of that class is the seventy-nine-year-old above, whose
  narrative times every figure it states.

Usage:
    python src/sampling/let_a_summary_restate_the_visit_it_sums_up.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple, Union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json"),
                "eval": ("emr_eval.json", "patient_eval.json")}
WHERE_THE_PLAN_SUMS_IT_UP = "encounter_summary"
# The corpus writes a narrow no-break space between a figure and its unit and an ordinary one
# elsewhere in the same sentence, so an anchor typed with the wrong one matches nothing. Every
# reading below is written with plain spaces and read against text flattened the same way. Each of
# these is a single character, so a position in the flattened text is the position in the real one.
A_SPACE_BY_ANOTHER_NAME = str.maketrans(dict.fromkeys("    ⁠", " "))


def where_the_reading_sits(text: str, reading: str) -> int:
    """Where a reading starts in a text, whatever spaces either of them uses.

    Args:
        text: The passage to search.
        reading: The reading to look for, written with plain spaces.

    Returns:
        The index it starts at, or -1 where the text does not hold it.
    """
    return text.translate(A_SPACE_BY_ANOTHER_NAME).find(reading)


def the_reading_replaced(text: str, was: str, instead: str) -> Optional[str]:
    """One reading of a text rewritten, or `None` where it already reads the new way.

    Args:
        text: The passage.
        was: The reading to replace, written with plain spaces.
        instead: What it becomes.

    Returns:
        The rewritten text, or `None` where nothing moved.
    """
    if where_the_reading_sits(text, instead) >= 0:
        return None
    at = where_the_reading_sits(text, was)
    if at < 0:
        return None
    return text[:at] + instead + text[at + len(was):]


class AReadingRestated(NamedTuple):
    """One reading of a weight, in the summary or in the note, and what the chart has."""

    mrn: str
    at: int
    field: Optional[str]
    was: str
    instead: str


# Where `field` is None the reading sits in the planned summary; otherwise in that note field.
A_READING_RESTATED: Tuple[AReadingRestated, ...] = (
    AReadingRestated("EV000393", 2, None, "weight 48.7 kg", "weight 62.3 kg"),
    AReadingRestated("EV000417", 2, None, "weight 38.2 kg", "weight 66.6 kg"),
    AReadingRestated("EV000492", 1, None, "weight 81.2 kg", "weight 66.7 kg"),
    # Its own note calls 71.3 kg his "previous recorded weight", and this visit weighed 79.
    AReadingRestated("PT000171", 11, None, "weight 71.3 kg", "weight 79.0 kg"),
    AReadingRestated("PT000937", 1, None, "weight 63.7 kg", "weight 53.6 kg"),
    AReadingRestated("PT001169", 2, None, "weight 40.1 kg", "weight 65.8 kg"),
    AReadingRestated("PT001340", 2, None, "weight 55 kg", "weight 64.8 kg"),
    AReadingRestated("PT001416", 2, None, "weight 25.5 kg", "weight 64.2 kg"),
    AReadingRestated("PT001426", 2, None, "weight 24.2 kg", "weight 63.3 kg"),
    AReadingRestated("PT001427", 2, None, "weight 25 kg", "weight 53.4 kg"),
    AReadingRestated("PT001439", 2, None, "weight 15.8 kg", "weight 54.8 kg"),
    # Three whose note carries the summary's figure, so both move to the chart's. The first is
    # settled by its own artesunate: 140.2 mg is 2.4 mg/kg of 58.4 kilograms.
    AReadingRestated("EV000424", 2, None, "weight 89.7 kg", "weight 58.4 kg"),
    AReadingRestated("EV000424", 2, "objective", "She weighed 89.7 kg and was 150 cm tall",
                     "She weighed 58.4 kg and was 150 cm tall"),
    AReadingRestated("PT001061", 1, None, "weight 62.0 kg", "weight 58.0 kg"),
    AReadingRestated("PT001061", 1, "objective", "room air, weight 62.0 kg",
                     "room air, weight 58.0 kg"),
    AReadingRestated("PT001370", 2, None, "weight 62.0 kg", "weight 68.9 kg"),
    AReadingRestated("PT001370", 2, "objective", "weight 62.0 kg, height 166",
                     "weight 68.9 kg, height 166"),
)

# A summary that is another visit's, or another patient's, rewritten from its own note.
A_SUMMARY_REWRITTEN: Dict[Tuple[str, int], str] = {
    # The toddler's physiology taken out of a seventy-nine-year-old's discharge, restated from the
    # narrative that timed every figure it gives.
    ("PT000780", 1): (
        "Divine arrived lethargic, BP 80/50 mmHg, HR 110 bpm, RR 26/min, Temp 37.2°C, "
        "SpO2 97% on room air, weight 54.0 kg. Diagnosed with Acute gastroenteritis with severe "
        "dehydration. Discharged alert, drinking ORS, tolerating a normal diet, walking unaided, "
        "weight 56.3 kg. Stayed 5 nights; observations moved from BP 80/50, PR 110 to BP 122/84, "
        "PR 72 by day 5."),
    # The first admission's summary, which the second admission had word for word.
    ("PT001141", 2): (
        "Deqa was brought back to the emergency department with fever, vomiting, irritability, "
        "neck stiffness, inability to eat and a single tonic-clonic seizure for 2 days. Febrile, "
        "lethargic, neck stiffness, capillary refill 2 seconds, no focal neurological deficits, "
        "weight 18.0 kg and temperature 39.1 °C. Diagnosed with Recurrent bacterial "
        "meningitis, thirteen months after the first episode; admitted for IV ceftriaxone 1.8 g "
        "once daily for 10 days, anticonvulsant for seizures, maintenance fluids, glucose "
        "monitoring and a hearing test before discharge, with a work-up for the reason it "
        "recurred: complement levels, abdominal ultrasound for asplenia, haemoglobin "
        "electrophoresis, skull-base imaging for a cerebrospinal fluid leak, HIV testing and a "
        "review of the pneumococcal, meningococcal and Hib immunisations."),
}


class AVitalRestated(NamedTuple):
    """One vitals field of one visit, and what its own note states."""

    mrn: str
    at: int
    field: str
    instead: Union[int, float]


A_VITAL_RESTATED: Tuple[AVitalRestated, ...] = (
    # "Day 1 (06:00): ... HR 110 bpm, RR 26/min".
    # Whole numbers, because a pulse and a rate are counted and the note writes "HR 110 bpm".
    AVitalRestated("PT000780", 1, "PR", 110),
    AVitalRestated("PT000780", 1, "RR", 26),
    # Thirteen months of growth between a two-year-old's admission and a three-year-old's.
    AVitalRestated("PT001141", 2, "weight_kg", 18.0),
    AVitalRestated("PT001141", 2, "height_cm", 110.0),
)

# One record's observation chart, as (day, clock time) -> the readings its narrative states.
AN_OBSERVATION_RESTATED: Dict[Tuple[str, int, str], Dict[str, object]] = {
    ("PT000780", 1, "06:00"): {"BP": "80/50", "PR": 110, "RR": 26},
    ("PT000780", 1, "12:00"): {"BP": "104/62", "PR": 96, "RR": 22},
    ("PT000780", 1, "18:00"): {"BP": "112/68", "PR": 88, "RR": 20},
    ("PT000780", 1, "22:00"): {"BP": "118/72", "PR": 84, "RR": 18},
}
# A nursing note weighing the patient on a day the narrative weighs them too.
A_NURSING_WEIGHT_RESTATED: Tuple[AReadingRestated, ...] = (
    AReadingRestated("PT000780", 1, "3/06:00", "weight 9.9 kg", "weight 55.8 kg"),
    AReadingRestated("PT000780", 1, "5/06:00", "weight 10.1 kg", "weight 56.3 kg"),
)
# Her second admission's two orders are calculated from this weight, and
# `let_a_dose_answer_the_rule_its_own_note_quotes` owns every dose and the prose stating it, so it
# writes the ceftriaxone at 1.8 g rather than this pass reaching into the same figures twice.
AN_ORDER_RECALCULATED: Tuple[Tuple[str, int, str, float, str], ...] = ()
A_PASSAGE_RECALCULATED: Tuple[AReadingRestated, ...] = (
    AReadingRestated("PT001141", 2, "objective", "She weighed 16.1 kg and measured 103 cm",
                     "She weighed 18.0 kg and measured 110 cm"),
)


def the_visit_at(chart: List[Dict], index: int) -> Optional[Dict]:
    """The encounter carrying one event index."""
    for visit in chart:
        if (visit.get("metadata") or {}).get("event_index") == index:
            return visit
    return None


def the_entry_at(record: Dict, index: int) -> Optional[Dict]:
    """The timeline entry carrying one event index."""
    for entry in record.get("expected_event_timeline") or []:
        if entry.get("event_index") == index:
            return entry
    return None


def the_note_field_restated(visit: Dict, row: AReadingRestated) -> bool:
    """Write one reading of a note field the way the chart has it.

    Args:
        visit: The encounter.
        row: The reading and the two ways of writing it.

    Returns:
        `True` where the field moved.
    """
    note = (visit.get("note") or {}).get("note")
    if not isinstance(note, dict) or row.field not in note:
        return False
    moved = the_reading_replaced(note[row.field], row.was, row.instead)
    if moved is None:
        return False
    note[row.field] = moved
    return True


def the_summary_restated(entry: Dict, row: AReadingRestated) -> bool:
    """Write one reading of a planned summary the way the chart has it.

    Args:
        entry: The timeline entry.
        row: The reading and the two ways of writing it.

    Returns:
        `True` where the summary moved.
    """
    moved = the_reading_replaced(entry.get(WHERE_THE_PLAN_SUMS_IT_UP) or "", row.was, row.instead)
    if moved is None:
        return False
    entry[WHERE_THE_PLAN_SUMS_IT_UP] = moved
    return True


def the_observation_restated(visit: Dict, mrn: str) -> int:
    """Bring one visit's observation rows to the readings its narrative states.

    Args:
        visit: The encounter.
        mrn: The record number.

    Returns:
        How many rows moved.
    """
    moved = 0
    for row in visit.get("observation_chart") or []:
        wanted = AN_OBSERVATION_RESTATED.get((mrn, row.get("day"), row.get("clock_time")))
        vitals = row.get("vitals") or {}
        if not wanted:
            continue
        if any(vitals.get(field) != reading for field, reading in wanted.items()):
            vitals.update(wanted)
            moved += 1
    for row in A_NURSING_WEIGHT_RESTATED:
        if row.mrn != mrn:
            continue
        day, clock = row.field.split("/")
        for entry in visit.get("observation_chart") or []:
            if entry.get("day") != int(day) or entry.get("clock_time") != clock:
                continue
            restated = the_reading_replaced(entry.get("nursing_note") or "", row.was, row.instead)
            if restated is not None:
                entry["nursing_note"] = restated
                moved += 1
    return moved


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Bring every restatement into line with the visit it restates.

    Args:
        cohort: "main" or "eval".
        dry_run: Where true, nothing is written.

    Returns:
        How many readings, summaries, vitals, observation rows and orders moved.
    """
    chart_file, record_file = COHORT_FILES[cohort]
    charts = json.loads((DATA_DIR / chart_file).read_text())
    records = {one["mrn_no"]: one for one in json.loads((DATA_DIR / record_file).read_text())}
    counted = dict.fromkeys(
        ("a weight restated as the chart has it", "a summary written from its own note",
         "a vital brought to the note that measured it", "an observation row brought with it",
         "an order recalculated for the weight"), 0)
    for row in A_READING_RESTATED + A_PASSAGE_RECALCULATED:
        chart = charts.get(row.mrn)
        visit = the_visit_at(chart, row.at) if chart else None
        if visit is None:
            continue
        entry = the_entry_at(records.get(row.mrn, {}), row.at)
        if row.field is None:
            if entry and the_summary_restated(entry, row):
                counted["a weight restated as the chart has it"] += 1
        elif the_note_field_restated(visit, row):
            counted["a weight restated as the chart has it"] += 1
    for (mrn, at), summary in A_SUMMARY_REWRITTEN.items():
        if mrn not in charts:
            continue
        entry = the_entry_at(records.get(mrn, {}), at)
        if entry and entry.get(WHERE_THE_PLAN_SUMS_IT_UP) != summary:
            entry[WHERE_THE_PLAN_SUMS_IT_UP] = summary
            counted["a summary written from its own note"] += 1
    for row in A_VITAL_RESTATED:
        chart = charts.get(row.mrn)
        visit = the_visit_at(chart, row.at) if chart else None
        if visit is None:
            continue
        vitals = visit.get("vitals") or {}
        if vitals.get(row.field) != row.instead:
            vitals[row.field] = row.instead
            counted["a vital brought to the note that measured it"] += 1
    for mrn in {row.mrn for row in A_VITAL_RESTATED} | {key[0] for key in AN_OBSERVATION_RESTATED}:
        chart = charts.get(mrn)
        for at in {row.at for row in A_VITAL_RESTATED if row.mrn == mrn} | {1}:
            visit = the_visit_at(chart, at) if chart else None
            if visit is not None:
                counted["an observation row brought with it"] += the_observation_restated(visit, mrn)
    for mrn, at, drug, dosage, unit in AN_ORDER_RECALCULATED:
        chart = charts.get(mrn)
        visit = the_visit_at(chart, at) if chart else None
        if visit is None:
            continue
        for order in visit.get("medications") or []:
            if drug not in str(order.get("drug_name") or "").lower():
                continue
            if order.get("dosage") != dosage or order.get("dosage_unit") != unit:
                order["dosage"], order["dosage_unit"] = dosage, unit
                counted["an order recalculated for the weight"] += 1
    moved = {name: count for name, count in counted.items() if count}
    if moved and not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / record_file, list(records.values()))
    return moved


def main() -> None:
    """Bring every restatement into line in both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
