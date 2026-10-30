"""Let a note be written for the age its own patient is.

Two records carry a note written for somebody of another age, and in both the header is the side the
rest of the record agrees with.

**PT001216.** Ama Darko is eighty-one, weighs 53.6 kg and stands 164.3 cm, her consultation type is
"Adult child querying for an elderly parent" and her session seeds open "Ama's adult child, speaking
on Ama's behalf". Her two scabies admissions are a toddler's throughout. The second opens "Ama, a
two-year-old Ghanaian girl", reports the rash "in her parents and sibling", discharges her
"ambulant, playing and feeding well" with "her weight had increased to 12.9 kg", and plans a review
to "assess skin healing, weight gain". The first has her "brought to the primary health centre by
her mother", and the relative who brings her instead cannot be named as a daughter: her pregnancy
status is "No current or prior pregnancy", which `let_the_header_say_what_the_record_treats` holds
the whole record to. Both are authored by a paediatrician -- Dr. Fiifi Danquah, who is the corpus's
paediatrician elsewhere -- both prescribe flucloxacillin at 125 mg, which is a child's dose where an
adult takes 500, and both admission screens print a child's reference bands with a child's
creatinine of 17 micromoles inside them. The narrative states the adult weight in its own first
paragraph -- "she weighed 53.6 kg" -- so the chart already contradicts itself, and the plan item,
the biodata and the seeds all describe the eighty-one-year-old.

The second visit's admission screen is settled from its own narrative, which names six baseline
abnormalities the leaked panel does not hold: a haemoglobin of 10.0, a white cell count of 16.7, a
sodium of 130, a potassium of 3.2, a creatinine of 163 and a glucose of 3.2. Each is what an
eighty-one-year-old with a severe skin infection and a day-3 panel of 10.1, 9.9, 133, 3.4 and 120
was admitted with, and reading them into the panel makes the stay one improving trend rather than
two bodies. The C-reactive protein is the one day-1 figure the panel measures soundly, at 123, so
there the prose follows the panel instead.

The first visit's screen takes the figures its own narrative argues from: a white cell count of 16.5
falling to 9.1 by day 3, and a haemoglobin under the 9.0 the narrative says it had "risen to". Its
day-2 sentence claimed a full blood count that visit never ran, so it cites the admission screen it
does have, and "electrolytes normalised" on day 3 is written as the dip to 134 the panel records --
nothing had been abnormal to normalise.

**PT000781.** Theoneste Munyaneza is five, and the visit sixteen months back makes him three and a
half: weight 18.1 kg, height 110 cm, a pulse of 140 and a pre-referral ceftriaxone of 0.85 g, which
is the 50 mg/kg dose for his weight. The note opens "The mother brings Theoneste, a two-year-old
boy". It then has him "unable to breastfeed", which is half of the IMCI danger sign "not able to
drink or breastfeed"; the corpus writes that phrase once elsewhere, in a five-month-old, and the
half that applies at three and a half is the drink. And the sentence that reports for him says "He
denies any known sick contacts and notes that Theoneste appears more lethargic", where the historian
is the mother the sentence before names.

Read and left: the 29 other places a parent is a patient's historian, where the patient is young
enough for one or the historian is their own adult child -- "The son reports that his father says",
"accompanied by her mother who is concerned about Adhiambo's increasing alcohol consumption" -- and
the 366 mentions of weight gain in adults, which are heart failure, hypothyroidism and recovery.
A paediatric cadre authoring an adult's visit, 55 visits in 52 records, and a child's band printed
on an adult's panel, 21 in 18, are the same template leaking without the prose following it, and
each is a class of its own rather than these two records.

Dependency: `let_each_result_be_flagged_by_its_own_range` owns `is_abnormal` and reports nothing to
do once this pass has run, and `let_the_recap_quote_the_visit_it_cites` carries PT000781's corrected
summary into the segment that quotes it.

Usage:
    python src/sampling/let_a_note_be_written_for_the_age_its_patient_is.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
CHART_FILE = "emr.json"
RECORD_FILE = "patients.json"
# Where a row's passage lives when it is not a field of the note itself.
WHERE_THE_PLAN_SUMS_IT_UP = "encounter_summary"
AN_ADULT_GENERALIST = "General Practitioner / Family Medicine"


class AsThePassageReads(NamedTuple):
    """One passage of a note, or of a plan item's summary, and the two readings of it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "PT001216", 1, "hospital_course_narrative",
        "Ama was brought to the primary health centre by her mother who described",
        "Ama was brought to the primary health centre by a relative who described"),
    AsThePassageReads(
        "PT001216", 1, "hospital_course_narrative",
        "oral flucloxacillin 125 mg four times daily",
        "oral flucloxacillin 500 mg four times daily"),
    AsThePassageReads(
        "PT001216", 1, "hospital_course_narrative",
        "The full blood count showed a white cell count of 16.5 ×10⁹/L and a CRP of "
        "76 mg/L, confirming ongoing inflammation.",
        "The admission screen had shown a white cell count of 16.5 ×10⁹/L and the "
        "C‑reactive protein was 76 mg/L, confirming ongoing inflammation."),
    AsThePassageReads(
        "PT001216", 1, "hospital_course_narrative",
        "CRP fell to 18 mg/L and electrolytes normalised.",
        "CRP fell to 18 mg/L and the sodium had dipped slightly to 134 mmol/L."),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "Ama, a two‑year‑old Ghanaian girl, was admitted",
        "Ama, an eighty‑one‑year‑old Ghanaian woman, was admitted"),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "with similar lesions reported in her parents and sibling.",
        "with similar lesions reported in the relatives she shares a household with."),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "was markedly elevated at 120 mg/L.", "was markedly elevated at 123 mg/L."),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "oral flucloxacillin 125 mg four times daily for seven days",
        "oral flucloxacillin 500 mg four times daily for seven days"),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "allowing oral intake to rise to 700 ml on day 3 and to 800 ml by day 4",
        "allowing oral intake to rise to 1400 ml on day 3 and to 1700 ml by day 4"),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "she was ambulant, playing and feeding well",
        "she was ambulant, eating and drinking well"),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "her weight had increased to 12.9 kg", "her weight was steady at 53.6 kg"),
    AsThePassageReads(
        "PT001216", 2, "discharge_condition",
        "alert, feeding well, walking independently, with crusted skin lesions, no fever and able "
        "to play comfortably.",
        "alert, eating and drinking well, walking independently, with crusted skin lesions, no "
        "fever and comfortable at rest."),
    AsThePassageReads(
        "PT001216", 2, "post_discharge_plan",
        "flucloxacillin 125 mg orally four times daily",
        "flucloxacillin 500 mg orally four times daily"),
    AsThePassageReads(
        "PT001216", 2, "post_discharge_plan",
        "will assess skin healing, weight gain and reinforce hygiene measures.",
        "will assess skin healing and reinforce hygiene measures."),
    AsThePassageReads(
        "PT000781", 1, "subjective",
        "The mother brings Theoneste, a two‑year‑old boy, and reports",
        "The mother brings Theoneste, a three‑year‑old boy, and reports"),
    AsThePassageReads(
        "PT000781", 1, "subjective",
        "He denies any known sick contacts and notes",
        "She denies any known sick contacts and notes"),
    AsThePassageReads(
        "PT000781", 1, "objective",
        "He is unable to breastfeed, has a stiff neck",
        "He is unable to drink, has a stiff neck"),
    AsThePassageReads(
        "PT000781", 1, WHERE_THE_PLAN_SUMS_IT_UP,
        "unable to breastfeed, stiff neck", "unable to drink, stiff neck"),
)


class AsAResultIsRead(NamedTuple):
    """One metric of one panel, and the reading an adult of this age was admitted with."""

    mrn: str
    at: int
    panel: str
    day: int
    metric: str
    value: str
    band: str
    abnormal: bool


AN_ADULT_WOMANS_HAEMOGLOBIN = "12.0-16.0 g/dL"
AN_ADULT_WHITE_CELL_COUNT = "4.0-11.0 x10^9/L"
AN_ADULT_CREATININE = "60-110 umol/L"
AN_ADULT_RANDOM_GLUCOSE = "3.9-7.8 mmol/L"
AN_ADULT_CELL_VOLUME = "80-100 fL"
AN_ADULT_CELL_HAEMOGLOBIN = "27-33 pg"
AN_ADMISSION_SCREEN = "Admission Screen"
A_BLOOD_COUNT = "Full Blood Count"

AS_A_RESULT_IS_READ: Tuple[AsAResultIsRead, ...] = (
    AsAResultIsRead("PT001216", 1, AN_ADMISSION_SCREEN, 1, "Haemoglobin",
                    "8.6 g/dL", AN_ADULT_WOMANS_HAEMOGLOBIN, True),
    AsAResultIsRead("PT001216", 1, AN_ADMISSION_SCREEN, 1, "White cell count",
                    "16.5 x10^9/L", AN_ADULT_WHITE_CELL_COUNT, True),
    AsAResultIsRead("PT001216", 1, AN_ADMISSION_SCREEN, 1, "Creatinine",
                    "71 umol/L", AN_ADULT_CREATININE, False),
    AsAResultIsRead("PT001216", 1, AN_ADMISSION_SCREEN, 1, "Random blood glucose",
                    "5.9 mmol/L", AN_ADULT_RANDOM_GLUCOSE, False),
    AsAResultIsRead("PT001216", 1, A_BLOOD_COUNT, 3, "Haemoglobin",
                    "9 g/dL", AN_ADULT_WOMANS_HAEMOGLOBIN, True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Haemoglobin",
                    "10.0 g/dL", AN_ADULT_WOMANS_HAEMOGLOBIN, True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "White cell count",
                    "16.7 x10^9/L", AN_ADULT_WHITE_CELL_COUNT, True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Sodium",
                    "130 mmol/L", "135-145 mmol/L", True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Potassium",
                    "3.2 mmol/L", "3.5-5.1 mmol/L", True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Creatinine",
                    "163 umol/L", AN_ADULT_CREATININE, True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Random blood glucose",
                    "3.2 mmol/L", AN_ADULT_RANDOM_GLUCOSE, True),
    AsAResultIsRead("PT001216", 2, A_BLOOD_COUNT, 3, "Mean Cell Volume",
                    "84 fL", AN_ADULT_CELL_VOLUME, False),
    AsAResultIsRead("PT001216", 2, A_BLOOD_COUNT, 3, "Mean Cell Haemoglobin",
                    "29 pg", AN_ADULT_CELL_HAEMOGLOBIN, False),
)


class AsADoseIsWritten(NamedTuple):
    """One order, the dose it holds and the dose the patient's age needs."""

    mrn: str
    at: int
    drug: str
    was: float
    instead: float


AS_A_DOSE_IS_WRITTEN: Tuple[AsADoseIsWritten, ...] = (
    AsADoseIsWritten("PT001216", 1, "flucloxacillin", 125.0, 500.0),
    AsADoseIsWritten("PT001216", 2, "flucloxacillin", 125.0, 500.0),
)

# The visits a paediatric cadre authored for a patient these notes describe as an adult.
AS_THE_AUTHOR_IS_CREDITED: Tuple[Tuple[str, int], ...] = (("PT001216", 1), ("PT001216", 2))

# What the planned timeline highlights, where the order beneath it moved.
AS_A_HIGHLIGHT_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads("PT001216", 1, "medication_highlights",
                      "flucloxacillin 125 mg four times daily",
                      "flucloxacillin 500 mg four times daily"),
    AsThePassageReads("PT001216", 2, "medication_highlights",
                      "flucloxacillin 125 mg four times daily",
                      "flucloxacillin 500 mg four times daily"),
    AsThePassageReads("PT000781", 1, "note_highlights",
                      "unable to breastfeed, stiff neck", "unable to drink, stiff neck"),
)


def the_visit_at(encounters: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with.

    Args:
        encounters: The patient's visits.
        at: The event index.

    Returns:
        The visit, or `None` where the chart does not hold it.
    """
    return next((event for event in encounters or ()
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a planned timeline, found by the event index it numbers itself with.

    Args:
        record: The patient.
        at: The event index.

    Returns:
        The plan item, or `None` where the timeline does not hold it.
    """
    return next((item for item in record.get("expected_event_timeline") or ()
                 if item.get("event_index") == at), None)


def the_passage_holding(visit: Dict[str, Any], item: Optional[Dict[str, Any]],
                        field: str) -> Tuple[Dict[str, Any], str]:
    """Where one row's passage lives and the key it is written under.

    Args:
        visit: The visit whose note may hold it.
        item: The plan item whose summary may hold it.
        field: The row's field.

    Returns:
        The dictionary holding the passage and the key within it.
    """
    if field == WHERE_THE_PLAN_SUMS_IT_UP:
        return item or {}, WHERE_THE_PLAN_SUMS_IT_UP
    return (visit.get("note") or {}).get("note") or {}, field


def read_for_the_patient(holder: Dict[str, Any], key: str, row: AsThePassageReads) -> bool:
    """Write one passage for the patient the record describes, in place.

    Args:
        holder: The note or summary holding the passage.
        key: The key the passage is written under.
        row: The two readings of it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: Where the passage holds neither reading.
    """
    written = str(holder.get(key) or "")
    settled = the_passage_settled(written, row.was, row.instead)
    if settled == written:
        if row.instead not in written:
            msg = f"{row.mrn} visit {row.at} {row.field} holds neither reading of {row.was!r}"
            raise ValueError(msg)
        return False
    holder[key] = settled
    return True


def the_metric_in(visit: Dict[str, Any], row: AsAResultIsRead) -> Optional[Dict[str, Any]]:
    """One metric of one of a visit's panels, or `None` where the visit holds no such line.

    Args:
        visit: The visit whose panels are searched.
        row: The panel, day and metric wanted.

    Returns:
        The metric, in place.
    """
    for panel in visit.get("lab_results") or ():
        if panel.get("panel_name") != row.panel or panel.get("day") != row.day:
            continue
        for metric in panel.get("metrics") or ():
            if metric.get("name") == row.metric:
                return metric
    return None


def read_against_an_adults_band(visit: Dict[str, Any], row: AsAResultIsRead) -> bool:
    """Write one result and the band it is judged against, in place.

    Args:
        visit: The visit whose panel is corrected.
        row: The reading and the band.

    Returns:
        Whether anything changed.

    Raises:
        ValueError: Where the visit holds no such metric.
    """
    metric = the_metric_in(visit, row)
    if metric is None:
        msg = f"{row.mrn} visit {row.at} has no {row.metric} in its day {row.day} {row.panel}"
        raise ValueError(msg)
    before = (metric.get("observed_value"), metric.get("reference_range"), metric.get("is_abnormal"))
    metric["observed_value"] = row.value
    metric["reference_range"] = row.band
    metric["is_abnormal"] = row.abnormal
    return before != (row.value, row.band, row.abnormal)


def written_at_an_adults_dose(visit: Dict[str, Any], row: AsADoseIsWritten) -> bool:
    """Write one order at the dose the patient's age needs, in place.

    Args:
        visit: The visit whose orders are corrected.
        row: The drug and the two doses.

    Returns:
        Whether anything changed.

    Raises:
        ValueError: Where the visit does not order that drug at either dose.
    """
    for order in visit.get("medications") or ():
        if order.get("drug_name") != row.drug:
            continue
        if order.get("dosage") == row.instead:
            return False
        if order.get("dosage") != row.was:
            msg = f"{row.mrn} visit {row.at} orders {row.drug} at {order.get('dosage')}"
            raise ValueError(msg)
        order["dosage"] = row.instead
        return True
    msg = f"{row.mrn} visit {row.at} orders no {row.drug}"
    raise ValueError(msg)


def credited_to_an_adults_clinician(visit: Dict[str, Any]) -> bool:
    """Credit one visit to a clinician an adult is seen by, in place.

    Args:
        visit: The visit whose author is corrected.

    Returns:
        Whether the specialty changed.
    """
    author = (visit.get("note") or {}).get("author_role") or {}
    if author.get("specialty") == AN_ADULT_GENERALIST:
        return False
    author["specialty"] = AN_ADULT_GENERALIST
    return True


def the_highlight_read_for_the_patient(item: Dict[str, Any], row: AsThePassageReads) -> bool:
    """Write one highlight for the patient the record describes, in place.

    Args:
        item: The plan item whose highlights are corrected.
        row: The kind of highlight and the two readings.

    Returns:
        Whether a highlight changed.
    """
    listed = (item.get("key_highlights") or {}).get(row.field) or []
    settled = [one.replace(row.was, row.instead) if isinstance(one, str) else one for one in listed]
    if settled == listed:
        return False
    item["key_highlights"][row.field] = settled
    return True


def _settle(dry_run: bool) -> Dict[str, int]:
    """Write both records for the ages their patients are.

    Raises:
        ValueError: Where a listed visit or plan item is no longer in the cohort.
    """
    chart = json.loads((DATA_DIR / CHART_FILE).read_text(encoding="utf-8"))
    records = json.loads((DATA_DIR / RECORD_FILE).read_text(encoding="utf-8"))
    by_record = {record["mrn_no"]: record for record in records}

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        visit = the_visit_at(chart.get(mrn), at)
        if visit is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return visit

    counted = {
        "a passage written for the patient's own age": sum(
            read_for_the_patient(*the_passage_holding(visit_of(row.mrn, row.at),
                                                      the_plan_item_at(by_record[row.mrn], row.at),
                                                      row.field), row)
            for row in AS_THE_PASSAGE_READS),
        "a result read against an adult's band": sum(
            read_against_an_adults_band(visit_of(row.mrn, row.at), row)
            for row in AS_A_RESULT_IS_READ),
        "an order written at an adult's dose": sum(
            written_at_an_adults_dose(visit_of(row.mrn, row.at), row)
            for row in AS_A_DOSE_IS_WRITTEN),
        "a visit credited to an adult's clinician": sum(
            credited_to_an_adults_clinician(visit_of(mrn, at))
            for mrn, at in AS_THE_AUTHOR_IS_CREDITED),
        "a highlight following the record beneath it": sum(
            the_highlight_read_for_the_patient(the_plan_item_at(by_record[row.mrn], row.at) or {}, row)
            for row in AS_A_HIGHLIGHT_READS),
    }
    if any(counted.values()) and not dry_run:
        write(DATA_DIR / CHART_FILE, chart)
        write(DATA_DIR / RECORD_FILE, records)
    return {reason: count for reason, count in counted.items() if count}


def main() -> None:
    """Let a note be written for the age its patient is."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_settle(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
