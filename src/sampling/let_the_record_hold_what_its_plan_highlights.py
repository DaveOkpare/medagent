"""Let the record hold what its own plan highlights.

A visit is expanded from a plan item, and that item's `key_highlights` name the results, orders,
studies and diagnoses the encounter is supposed to turn on. Matching the two on words alone
reported 2,423 of them as missing; reading a highlight's hedges, classes, spellings and short
labels leaves forty-eight where the record really has nothing to show -- thirty-seven in the train
cohort and eleven in the eval cohort, which `audit_emr_content` does not read at all.

This pass settles them one at a time, each value chosen for that patient's own case:

* Twenty-nine panels. Seventeen antenatal and postnatal reviews report a haemoglobin and run no
  blood count at all, so each takes one inside the range its own earlier panels use, continuing
  that patient's own trend -- PT000082's visit 27 follows her 14.1 of a month before. Two of the
  seventeen are chronically anaemic, running 3 to 9 g/dL across their whole record, so theirs are
  recorded low and their highlights follow. The other twelve are the test the visit's own words
  turn on: the ammonia of a hepatic encephalopathy, the D-dimer of a pulmonary embolism and of a
  snake envenomation whose objective note states it, the C-reactive protein of four
  myopericarditis presentations, a negative troponin in rapid atrial fibrillation, the crossmatch
  of a massive gastrointestinal haemorrhage, and three drug screens -- khat, chewing tobacco and
  kola nut, the last two reported negative for the illicit stimulants they were sent to exclude.

Two intensive-care stays highlight a chest film repeated through the stay and hold none in their
imaging records. Neither is a gap: both filed the films as lab panels, which is a fault of its own
and `let_a_radiology_report_be_filed_as_a_study` fixes, and the audit now reads a study highlight
against those too.

* Three orders. Two resuscitations prescribe a litre of saline in the note's own plan and order
  none, and a thyroid storm is highlighted as having had iodine with no order and no line in the
  plan, so the iodine is written into both, an hour after the thionamide where it belongs.

* Twenty highlights that name what the record did not do. Eight hypertensive emergencies highlight
  intravenous labetalol while the order and the note's plan both say hydralazine, so the highlight
  follows the drug given twice over. A uraemic encephalopathy with normal liver function
  highlights a high ammonia, a severe pre-eclampsia highlights liver enzymes its own note says are
  pending, and an amputee's plan files "Prosthetic fitting evaluation" as a diagnosis although the
  clinic appointment is already in the note highlights: each is dropped. A severe
  community-acquired pneumonia highlights high-dose co-trimoxazole and is treated throughout for a
  bacterial pneumonia; a headache coded as cervicogenic with migrainous features is highlighted as
  migraine without aura; and two variceal bleeds highlight the endoscopy their own admission event
  records and performs. Those four name what their visit did instead. A dysmenorrhoea highlighted
  for an NSAID is prescribed paracetamol, which is the right drug: she has chronic kidney disease,
  and the note says so twice. Two thyroid-storm highlights say a drug was given intravenously
  where the order and the plan both give it by mouth.

* Two prose passages and one panel indication, where the same NSAID that was never prescribed is
  argued from, and the plan bullet the iodine order needs.

* One coagulation screen. PT001162's objective note, its assessment and its plan summary all read
  the envenomation's coagulopathy as markedly prolonged, and the panel beside them states an INR
  of 1.4 with a prothrombin time of 20 seconds. Three assertions against one figure, so the figure
  moves to an INR of 3.4 at 38 seconds, which is what a consumption coagulopathy with bleeding
  gums and a pressure of 80/50 looks like.

Dependency: adding a result changes nothing else, but `let_each_result_be_flagged_by_its_own_range`
owns `is_abnormal` and should report nothing to do once this pass has run.

Usage:
    python src/sampling/let_the_record_hold_what_its_plan_highlights.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
A_SERUM_SPECIMEN = "Whole Blood / Serum"
A_URINE_SPECIMEN = "Random Urine / 24hr Urine"
# A routine review that quotes only a haemoglobin is a haemoglobin, which is what the corpus calls the
# test where it is ordered alone: a "Full Blood Count" of one parameter claims thirteen it never printed.
A_BLOOD_COUNT = "Haemoglobin"
A_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)")
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
THE_HOUSE_SPELLING_OF_HAEMOGLOBIN = "Hemoglobin"
# What a highlight becomes where the record did not do the thing and nothing should claim it did.
NOTHING_AT_ALL = ""


class AsACountIsRecorded(NamedTuple):
    """One antenatal or postnatal review reporting a haemoglobin no panel of its own holds."""

    mrn: str
    at: int
    care: str
    value: str
    span: str


# The indication a routine count carries, by the kind of review that ran it.
THE_REASON_A_ROUTINE_COUNT_IS_RUN = {
    "antenatal": "Routine antenatal haemoglobin check",
    "postnatal": "Routine postnatal haemoglobin check",
}
AS_A_COUNT_IS_RECORDED: Dict[str, Tuple[AsACountIsRecorded, ...]] = {
    "train": (
        AsACountIsRecorded("PT000082", 27, "antenatal", "13.9 g/dL", "12.0-16.0 g/dL"),
        AsACountIsRecorded("PT000128", 10, "antenatal", "14.4 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("PT000145", 12, "antenatal", "13.5 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("PT000239", 20, "postnatal", "12.6 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("PT000331", 5, "postnatal", "13.6 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("PT000335", 3, "postnatal", "12.8 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("PT000358", 6, "postnatal", "12.4 g/dL", "12.0-16.0 g/dL"),
        AsACountIsRecorded("PT000372", 16, "antenatal", "12.2 g/dL", "12.0-15.5 g/dL"),
        AsACountIsRecorded("PT000449", 23, "antenatal", "15.8 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("PT000479", 16, "postnatal", "13.7 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("PT000502", 3, "antenatal", "14.2 g/dL", "11.5-16.5 g/dL"),
    ),
    "eval": (
        AsACountIsRecorded("EV000022", 3, "antenatal", "14.8 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("EV000046", 13, "antenatal", "9.0 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("EV000056", 9, "postnatal", "14.6 g/dL", "12.0-15.5 g/dL"),
        AsACountIsRecorded("EV000089", 1, "postnatal", "12.8 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("EV000109", 4, "postnatal", "12.0 g/dL", "11.5-16.5 g/dL"),
        AsACountIsRecorded("EV000126", 17, "postnatal", "8.6 g/dL", "11.5-16.5 g/dL"),
    ),
}


class AsAPanelIsRecorded(NamedTuple):
    """One visit whose plan reports a test no panel of its own ran."""

    mrn: str
    at: int
    because: str
    panel: Dict[str, Any]


AS_A_PANEL_IS_RECORDED: Dict[str, Tuple[AsAPanelIsRecorded, ...]] = {
    "train": (
        AsAPanelIsRecorded(
            "PT000020", 10, "Serum ammonia 95 µmol/L",
            {"panel_name": "Serum Ammonia", "specimen": A_SERUM_SPECIMEN,
             "indication": "Quantify ammonia in early hepatic encephalopathy",
             "metrics": [{"name": "Serum Ammonia", "observed_value": "95 µmol/L",
                          "reference_range": "15-45 µmol/L", "is_abnormal": True}]}),
        AsAPanelIsRecorded(
            "PT000035", 24, "D-Dimer",
            {"panel_name": "D-dimer", "specimen": A_SERUM_SPECIMEN,
             "indication": "Risk-stratify suspected pulmonary embolism",
             "metrics": [{"name": "D-dimer", "observed_value": "3.8 µg/mL FEU",
                          "reference_range": "<0.5 µg/mL FEU", "is_abnormal": True}]}),
        AsAPanelIsRecorded(
            "PT000097", 8, "C-Reactive Protein",
            {"panel_name": "C-Reactive Protein", "specimen": A_SERUM_SPECIMEN,
             "indication": "Inflammatory marker in suspected myopericarditis",
             "metrics": [{"name": "CRP", "observed_value": "48 mg/L",
                          "reference_range": "<5 mg/L", "is_abnormal": True}]}),
        AsAPanelIsRecorded(
            "PT000301", 18, "Troponin negative",
            {"panel_name": "Cardiac Enzyme Panel", "specimen": A_SERUM_SPECIMEN,
             "indication": "Exclude myocardial injury in rapid atrial fibrillation",
             "metrics": [{"name": "Troponin I", "observed_value": "0.02 ng/mL",
                          "reference_range": "<0.04 ng/mL", "is_abnormal": False}]}),
        AsAPanelIsRecorded(
            "PT000794", 1, "Urine Drug Screen",
            {"panel_name": "Urine Drug Screen", "specimen": A_URINE_SPECIMEN,
             "indication": "Confirm the stimulant behind the coronary vasospasm",
             "metrics": [{"name": "Cathinone (khat)", "observed_value": "Positive",
                          "reference_range": "Negative", "is_abnormal": True},
                         {"name": "Cocaine metabolites", "observed_value": "Negative",
                          "reference_range": "Negative", "is_abnormal": False},
                         {"name": "Opiates", "observed_value": "Negative",
                          "reference_range": "Negative", "is_abnormal": False}]}),
        AsAPanelIsRecorded(
            "PT000794", 2, "C-Reactive Protein",
            {"panel_name": "C-Reactive Protein", "specimen": A_SERUM_SPECIMEN,
             "indication": "Inflammatory marker in suspected myopericarditis",
             "metrics": [{"name": "CRP", "observed_value": "42 mg/L",
                          "reference_range": "<5 mg/L", "is_abnormal": True}]}),
        AsAPanelIsRecorded(
            "PT001162", 1, "Elevated D-dimer",
            {"panel_name": "D-dimer", "specimen": A_SERUM_SPECIMEN,
             "indication": "Consumption coagulopathy after envenomation",
             "metrics": [{"name": "D-dimer", "observed_value": "4.2 µg/mL FEU",
                          "reference_range": "<0.5 µg/mL FEU", "is_abnormal": True}]}),
        AsAPanelIsRecorded(
            "PT001218", 1, "Type & crossmatch completed",
            {"panel_name": "Blood Group and Crossmatch", "specimen": A_SERUM_SPECIMEN, "day": 1,
             "indication": "Preparation for transfusion in massive gastrointestinal haemorrhage",
             "metrics": [{"name": "ABO/Rh group", "observed_value": "O Rh positive",
                          "reference_range": "Not applicable", "is_abnormal": False},
                         {"name": "Units Cross-matched", "observed_value": "4 units",
                          "reference_range": "Not applicable", "is_abnormal": False}]}),
    ),
    "eval": (
        AsAPanelIsRecorded(
            "EV000030", 7, "Urine Drug Screen",
            {"panel_name": "Urine Drug Screen", "specimen": A_URINE_SPECIMEN,
             "indication": "Exclude an illicit stimulant after a night of chewing tobacco",
             "metrics": [{"name": "Amphetamines", "observed_value": "Negative",
                          "reference_range": "Negative", "is_abnormal": False},
                         {"name": "Cocaine metabolites", "observed_value": "Negative",
                          "reference_range": "Negative", "is_abnormal": False},
                         {"name": "Opiates", "observed_value": "Negative",
                          "reference_range": "Negative", "is_abnormal": False}]}),
        AsAPanelIsRecorded(
            "EV000367", 1, "C-Reactive Protein",
            {"panel_name": "C-Reactive Protein", "specimen": A_SERUM_SPECIMEN,
             "indication": "Inflammatory marker in suspected myopericarditis",
             "metrics": [{"name": "CRP", "observed_value": "52 mg/L",
                          "reference_range": "<5 mg/L", "is_abnormal": True}]}),
        AsAPanelIsRecorded(
            "EV000368", 1, "Urine Drug Screen",
            {"panel_name": "Urine Drug Screen", "specimen": A_URINE_SPECIMEN,
             "indication": "Exclude an illicit stimulant after a night of chewing kola nut",
             "metrics": [{"name": "Amphetamines", "observed_value": "Negative",
                          "reference_range": "Negative", "is_abnormal": False},
                         {"name": "Cocaine metabolites", "observed_value": "Negative",
                          "reference_range": "Negative", "is_abnormal": False},
                         {"name": "Opiates", "observed_value": "Negative",
                          "reference_range": "Negative", "is_abnormal": False}]}),
        AsAPanelIsRecorded(
            "EV000369", 1, "C-Reactive Protein",
            {"panel_name": "C-Reactive Protein", "specimen": A_SERUM_SPECIMEN,
             "indication": "Inflammatory marker in suspected myopericarditis",
             "metrics": [{"name": "CRP", "observed_value": "38 mg/L",
                          "reference_range": "<5 mg/L", "is_abnormal": True}]}),
    ),
}


class AnOrderIsRecorded(NamedTuple):
    """One visit whose plan prescribes a drug no order of its own holds."""

    mrn: str
    at: int
    because: str
    order: Dict[str, Any]


AN_ORDER_IS_RECORDED: Dict[str, Tuple[AnOrderIsRecorded, ...]] = {
    "train": (
        AnOrderIsRecorded(
            "PT000240", 10, "Intravenous isotonic fluids",
            {"drug_name": "sodium chloride 0.9%", "dosage": 1000.0, "dosage_unit": "mL",
             "route": "intravenous", "frequency": "once only", "duration": "single bolus",
             "adherence_status_verified": True}),
        AnOrderIsRecorded(
            "PT000502", 6, "IV fluids",
            {"drug_name": "normal saline", "dosage": 1000.0, "dosage_unit": "mL",
             "route": "intravenous", "frequency": "once only", "duration": "single bolus",
             "adherence_status_verified": True}),
        AnOrderIsRecorded(
            "PT000815", 1, "Lugol's iodine administered",
            {"drug_name": "Lugol's iodine", "dosage": 5.0, "dosage_unit": "drop",
             "route": "oral", "frequency": "every 6 hours", "duration": "until euthyroid",
             "adherence_status_verified": True}),
    ),
    "eval": (),
}


class AsAHighlightIsRewritten(NamedTuple):
    """One plan highlight naming something its own visit did not do."""

    mrn: str
    at: int
    kind: str
    was: str
    instead: str


AS_A_HIGHLIGHT_IS_REWRITTEN: Dict[str, Tuple[AsAHighlightIsRewritten, ...]] = {
    "train": (
        AsAHighlightIsRewritten("PT000045", 20, "medication_highlights",
                                "Intravenous labetalol infusion",
                                "Intravenous hydralazine infusion"),
        AsAHighlightIsRewritten("PT000163", 11, "medication_highlights",
                                "IV labetalol for acute BP reduction",
                                "IV hydralazine for acute BP reduction"),
        AsAHighlightIsRewritten("PT000200", 15, "medication_highlights",
                                "IV labetalol infusion", "IV hydralazine infusion"),
        AsAHighlightIsRewritten("PT000227", 14, "medication_highlights",
                                "IV labetalol infusion", "IV hydralazine infusion"),
        AsAHighlightIsRewritten("PT000227", 23, "medication_highlights",
                                "IV labetalol infusion", "IV hydralazine infusion"),
        AsAHighlightIsRewritten("PT000342", 18, "medication_highlights",
                                "IV labetalol infusion", "IV hydralazine infusion"),
        AsAHighlightIsRewritten("PT000342", 25, "medication_highlights",
                                "IV labetalol bolus", "IV hydralazine bolus"),
        AsAHighlightIsRewritten("PT000901", 1, "medication_highlights",
                                "IV labetalol infusion started for hypertension",
                                "IV hydralazine infusion started for hypertension"),
        AsAHighlightIsRewritten("PT000185", 15, "medication_highlights",
                                "NSAID for pain relief",
                                "Oral analgesic (paracetamol) for pain relief"),
        AsAHighlightIsRewritten("PT000972", 1, "medication_highlights",
                                "IV TMP‑SMX high‑dose",
                                "IV ceftriaxone with azithromycin"),
        AsAHighlightIsRewritten("PT000815", 1, "medication_highlights",
                                "Propylthiouracil IV", "Propylthiouracil orally"),
        AsAHighlightIsRewritten("PT000815", 1, "medication_highlights",
                                "Propranolol IV", "Propranolol orally"),
        AsAHighlightIsRewritten("PT000006", 10, "imaging_highlights",
                                "Upper endoscopy identifying bleeding source (commonly "
                                "esophageal varices)",
                                "Abdominal ultrasound: cirrhosis with portal hypertension, "
                                "ascites re-assessed after paracentesis"),
        AsAHighlightIsRewritten("PT000012", 20, "imaging_highlights",
                                "Upper endoscopy identifying bleeding source (commonly "
                                "esophageal varices)",
                                "Abdominal ultrasound: cirrhosis with portal hypertension and "
                                "moderate ascites"),
        AsAHighlightIsRewritten("PT000093", 22, "diagnosis_highlights",
                                "Prosthetic fitting evaluation", NOTHING_AT_ALL),
        AsAHighlightIsRewritten("PT000167", 21, "lab_highlights",
                                "Serum ammonia high", NOTHING_AT_ALL),
        AsAHighlightIsRewritten("PT000501", 18, "lab_highlights",
                                "Elevated liver enzymes", NOTHING_AT_ALL),
    ),
    "eval": (
        AsAHighlightIsRewritten("EV000046", 13, "lab_highlights",
                                "Hemoglobin within normal limits",
                                "Hemoglobin low, chronic anemia under follow-up"),
        AsAHighlightIsRewritten("EV000126", 17, "lab_highlights",
                                "Hemoglobin within normal limits",
                                "Hemoglobin low, chronic anemia under follow-up"),
        AsAHighlightIsRewritten("EV000385", 1, "diagnosis_highlights",
                                "Migraine without aura",
                                "Cervicogenic headache with migrainous features"),
    ),
}


class AsAPassageIsSettled(NamedTuple):
    """One note field arguing from a drug the visit never gave, or missing the order's own line."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_A_PASSAGE_IS_SETTLED: Dict[str, Tuple[AsAPassageIsSettled, ...]] = {
    "train": (
        AsAPassageIsSettled("PT000185", 15, "plan",
                            "despite adequate NSAID use", "despite adequate analgesia"),
        AsAPassageIsSettled("PT000815", 1, "plan",
                            "• Initiate oral propranolol 20 mg every 6 h",
                            "• Lugol's iodine 5 drops orally every 6 h, started one "
                            "hour after the propylthiouracil to block hormone release. \n"
                            "• Initiate oral propranolol 20 mg every 6 h"),
    ),
    "eval": (),
}


class AsAnIndicationIsSettled(NamedTuple):
    """One panel asked for to make safe a drug the visit never gave."""

    mrn: str
    at: int
    panel: int
    was: str
    instead: str


AS_AN_INDICATION_IS_SETTLED: Dict[str, Tuple[AsAnIndicationIsSettled, ...]] = {
    "train": (
        AsAnIndicationIsSettled("PT000185", 15, 0,
                                "to ensure safe use of NSAIDs.", "to ensure safe use of "
                                "analgesia."),
    ),
    "eval": (),
}


class AsAFigureIsRecomputed(NamedTuple):
    """One recorded figure its own note, assessment and summary all read the other way."""

    mrn: str
    at: int
    panel: int
    metric: int
    was: str
    instead: str


AS_A_FIGURE_IS_RECOMPUTED: Dict[str, Tuple[AsAFigureIsRecomputed, ...]] = {
    "train": (
        AsAFigureIsRecomputed("PT001162", 1, 1, 0, "20.0 sec", "38.0 sec"),
        AsAFigureIsRecomputed("PT001162", 1, 1, 1, "1.4", "3.4"),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a patient's planned timeline, found by the event index it numbers itself with."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def the_figure_in(written: Any) -> Optional[float]:
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def it_is_outside(value: str, span: str) -> bool:
    """Whether a reading falls outside the range it is written against.

    Args:
        value: The reading, as the panel writes it.
        span: The reference range, as the panel writes it.

    Returns:
        Whether the reading is abnormal.

    Raises:
        ValueError: If either cannot be read as a figure.
    """
    found = A_RANGE.search(span)
    figure = the_figure_in(value)
    if found is None or figure is None:
        msg = f"Cannot read {value!r} against {span!r}"
        raise ValueError(msg)
    low, high = (float(part) for part in found.groups())
    return not low <= figure <= high


def the_count_of(row: AsACountIsRecorded) -> Dict[str, Any]:
    """The blood count one routine review's own haemoglobin is reported in.

    Two of the seventeen patients are chronically anaemic, so the flag is read from the figure
    against its own range rather than assumed to be normal.

    Args:
        row: The patient, the kind of review and the two halves of the reading.

    Returns:
        A panel holding that one haemoglobin, flagged against the range it is read in.
    """
    return {"panel_name": A_BLOOD_COUNT, "specimen": A_SERUM_SPECIMEN,
            "indication": THE_REASON_A_ROUTINE_COUNT_IS_RUN[row.care],
            "metrics": [{"name": THE_HOUSE_SPELLING_OF_HAEMOGLOBIN, "observed_value": row.value,
                         "reference_range": row.span,
                         "is_abnormal": it_is_outside(row.value, row.span)}]}


def panel_recorded(event: Dict[str, Any], panel: Dict[str, Any]) -> bool:
    """Record one panel on a visit, in place.

    Args:
        event: The visit whose results are appended to in place.
        panel: The panel recorded.

    Returns:
        Whether the panel was recorded, which is `False` once the visit already runs one of that
        name.
    """
    panels = event.setdefault("lab_results", []) or []
    event["lab_results"] = panels
    if any(one.get("panel_name") == panel["panel_name"] for one in panels):
        return False
    panels.append(panel)
    return True


def order_recorded(event: Dict[str, Any], order: Dict[str, Any]) -> bool:
    """Record one drug order on a visit, in place.

    Args:
        event: The visit whose orders are appended to in place.
        order: The order recorded.

    Returns:
        Whether the order was recorded, which is `False` once the visit already orders that drug.
    """
    orders = event.setdefault("medications", []) or []
    event["medications"] = orders
    if any(one.get("drug_name") == order["drug_name"] for one in orders):
        return False
    orders.append(order)
    return True


def rewritten(item: Dict[str, Any], row: AsAHighlightIsRewritten) -> bool:
    """Write one plan highlight to what its own visit did, in place.

    Args:
        item: The plan item whose highlights are rewritten in place.
        row: The category of highlight and the two readings of it, the second of which may be
            nothing at all, which drops the highlight.

    Returns:
        Whether the highlights were written, which is `False` once they already read the new way.

    Raises:
        ValueError: If the category does not hold the old highlight exactly once.
    """
    highlights: List[str] = (item.get("key_highlights") or {}).get(row.kind) or []
    if row.was not in highlights:
        return False
    if highlights.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.kind} says {row.was!r} "
               f"{highlights.count(row.was)} times, not once")
        raise ValueError(msg)
    at = highlights.index(row.was)
    if row.instead == NOTHING_AT_ALL:
        highlights.pop(at)
    else:
        highlights[at] = row.instead
    item["key_highlights"][row.kind] = highlights
    return True


def settled(event: Dict[str, Any], row: AsAPassageIsSettled) -> bool:
    """Write one note field to what its own visit did, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The field and the two readings of the passage.

    Returns:
        Whether the field was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the field does not hold the old passage exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def the_panel_at(event: Dict[str, Any], at: int) -> Dict[str, Any]:
    """One panel of a visit, found by where it sits.

    Raises:
        ValueError: If the visit runs no panel there.
    """
    panels = event.get("lab_results") or []
    if at >= len(panels):
        msg = f"visit has no panel {at}"
        raise ValueError(msg)
    return panels[at]


def indication_settled(event: Dict[str, Any], row: AsAnIndicationIsSettled) -> bool:
    """Write one panel's indication to the drug the visit did give, in place.

    Args:
        event: The visit whose panel is rewritten in place.
        row: Where the panel sits and the two readings of its indication.

    Returns:
        Whether the indication was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the panel is gone, or its indication does not hold the old words once.
    """
    panel = the_panel_at(event, row.panel)
    written = panel.get("indication") or ""
    if row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} panel {row.panel} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    panel["indication"] = written.replace(row.was, row.instead)
    return True


def recomputed(event: Dict[str, Any], row: AsAFigureIsRecomputed) -> bool:
    """Write one recorded figure to what its own note reads, in place.

    Args:
        event: The visit whose panel is rewritten in place.
        row: Where the figure sits and the two readings of it.

    Returns:
        Whether the figure was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the metric is gone, or reads neither value.
    """
    metrics = the_panel_at(event, row.panel).get("metrics") or []
    if row.metric >= len(metrics):
        msg = f"{row.mrn} visit {row.at} has no metric {row.metric} in panel {row.panel}"
        raise ValueError(msg)
    metric = metrics[row.metric]
    written = metric.get("observed_value")
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} reads {written!r}, not {row.was!r}"
        raise ValueError(msg)
    metric["observed_value"] = row.instead
    return True


def _the_visit_of(chart: Dict[str, Any], row: Any) -> Dict[str, Any]:
    """The visit one measured row names.

    Raises:
        ValueError: If the visit is no longer in the cohort.
    """
    event = the_visit_at(chart.get(row.mrn) or [], row.at)
    if event is None:
        msg = f"No visit {row.at} of {row.mrn}"
        raise ValueError(msg)
    return event


def _the_chart_settled(chart: Dict[str, Any], cohort: str) -> Dict[str, int]:
    """Record on one cohort's chart every result, study and order its plans highlight."""
    counted = {
        "a routine count its own review did not run":
            sum(panel_recorded(_the_visit_of(chart, row), the_count_of(row))
                for row in AS_A_COUNT_IS_RECORDED[cohort]),
        "a panel the visit's own words turn on":
            sum(panel_recorded(_the_visit_of(chart, row), row.panel)
                for row in AS_A_PANEL_IS_RECORDED[cohort]),
        "a drug the note's own plan prescribes":
            sum(order_recorded(_the_visit_of(chart, row), row.order)
                for row in AN_ORDER_IS_RECORDED[cohort]),
        "a passage arguing from what was never given":
            sum(settled(_the_visit_of(chart, row), row)
                for row in AS_A_PASSAGE_IS_SETTLED[cohort]),
        "an indication naming what was never given":
            sum(indication_settled(_the_visit_of(chart, row), row)
                for row in AS_AN_INDICATION_IS_SETTLED[cohort]),
        "a figure three assertions read the other way":
            sum(recomputed(_the_visit_of(chart, row), row)
                for row in AS_A_FIGURE_IS_RECOMPUTED[cohort]),
    }
    return {because: written for because, written in counted.items() if written}


def _the_plans_settled(records: List[Dict[str, Any]], cohort: str) -> Dict[str, int]:
    """Write every one of one cohort's highlights to what its own visit did.

    Raises:
        ValueError: If a measured visit is no longer planned.
    """
    by_record = {record["mrn_no"]: record for record in records}
    written = 0
    for row in AS_A_HIGHLIGHT_IS_REWRITTEN[cohort]:
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if item is None:
            msg = f"No planned visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += rewritten(item, row)
    return {"a highlight naming what the visit did not do": written} if written else {}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's records hold what their own plans highlight."""
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = read(chart_path)
    records = read(record_path)
    counted = _the_chart_settled(chart, cohort)
    planned = _the_plans_settled(records, cohort)
    if counted and not dry_run:
        write(chart_path, chart)
    if planned and not dry_run:
        write(record_path, records)
    return {**counted, **planned}


def main() -> None:
    """Let every record hold the results, orders and studies its own plan highlights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
