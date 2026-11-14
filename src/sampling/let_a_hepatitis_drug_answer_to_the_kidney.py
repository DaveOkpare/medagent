"""Let a hepatitis B drug answer to the kidney it is cleared through.

PT000012 takes tenofovir disoproxil fumarate 300 mg once daily for chronic hepatitis B, and for
the first four visits that is right: his first renal panel, twenty-three months back, reads a
creatinine of 106 and a filtration rate of 93. Then at nineteen months back the creatinine is
584 and the rate 12, and chronic kidney disease stage 5 joins his problem list for good.

From there the record keeps him on the disoproxil salt, which is cleared by the kidney and
accumulates when it fails. The corpus does not: all 67 of its tenofovir orders written for a
patient at that filtration rate are the alafenamide, 25 mg once daily, which needs no adjustment.
And this record states the contradiction in one sentence of its own -- "creatinine 572 µmol/L.
Tenofovir 300 mg daily was started." -- so the arbitration is its own.

Six passages move, across the three visits that fall after the kidney failed. The four that
predate it stay as they are, because the drug was right then; a sweep of the whole record would
have rewritten a correct history.

The visit that says it started the drug is owed the order it names, which it does not carry: its
own medication list holds an antiretroviral regimen and no hepatitis B agent at all. The summary
says "tenofovir started" too, and a brief quotes that summary, so the brief-quoting pass
carries it after.

Usage:
    python src/sampling/let_a_hepatitis_drug_answer_to_the_kidney.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files
from data.corpus_files import read
from schema.EMR import MedicationRecord

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
BETWEEN_A_FIGURE_AND_ITS_UNIT = "\u202f"
WHAT_A_FAILING_KIDNEY_TAKES = {"drug_name": "tenofovir alafenamide", "dosage": 25.0,
                               "dosage_unit": "mg", "route": "oral",
                               "frequency": "once daily", "duration": "long-term"}


class AsADrugIsCleared(NamedTuple):
    """One passage naming the salt a failing kidney cannot clear, and the one it can."""

    mrn: str
    at: int
    field: str
    said: str
    read_as: str


AS_A_DRUG_IS_CLEARED: Dict[str, Tuple[AsADrugIsCleared, ...]] = {
    "train": (
        AsADrugIsCleared("PT000012", 12, "hospital_course_narrative",
                         f"Tenofovir 300{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg daily was started.",
                         f"Tenofovir alafenamide 25{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg daily was"
                         " started."),
        AsADrugIsCleared("PT000012", 12, "post_discharge_plan",
                         f"Continue tenofovir 300{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg daily"
                         " indefinitely",
                         f"Continue tenofovir alafenamide 25{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg"
                         " daily indefinitely"),
        AsADrugIsCleared("PT000012", 19, "plan",
                         "(e.g., tenofovir) once haemostasis is secured",
                         "(e.g., tenofovir alafenamide) once haemostasis is secured"),
        AsADrugIsCleared("PT000012", 20, "plan",
                         "insulin glargine, tenofovir and furosemide",
                         "insulin glargine, tenofovir alafenamide and furosemide"),
    ),
    "eval": (
        AsADrugIsCleared("EV000099", 4, "hospital_course_narrative",
                         f"Tenofovir 300{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg once daily was"
                         " started",
                         f"Tenofovir alafenamide 25{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg once daily"
                         " was started"),
        AsADrugIsCleared("EV000099", 4, "post_discharge_plan",
                         "Tenofovir disoproxil fumarate"
                         f" 300{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO once daily",
                         f"Tenofovir alafenamide 25{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO once"
                         " daily"),
    ),
}
# The summary of each visit that says it started the drug, and the order it never carried.
WHOSE_SUMMARY_SAYS_IT_STARTED = {
    "train": ("PT000012", 12),
    "eval": ("EV000099", 4),
}
AS_A_SUMMARY_SAYS_IT = ("tenofovir started", "tenofovir alafenamide started")


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def cleared(event: Dict[str, Any], row: AsADrugIsCleared) -> int:
    """Name the salt the kidney can clear, in place.

    Returns:
        How many passages moved, which is nought once the visit has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as, 1)
    return 1


def ordered(event: Dict[str, Any]) -> int:
    """Give the visit that says it started the drug the order it names.

    Returns:
        1 where the order was added, 0 where the visit already carries one.
    """
    orders = event.setdefault("medications", [])
    if any("tenofovir" in (order.get("drug_name") or "").lower() for order in orders):
        return 0
    orders.append(MedicationRecord(**WHAT_A_FAILING_KIDNEY_TAKES).model_dump(mode="json"))
    return 1


def _summarised(cohort: str) -> int:
    """Name the salt in the summary of the visit that says it started the drug."""
    mrn, at = WHOSE_SUMMARY_SAYS_IT_STARTED[cohort]
    was, instead = AS_A_SUMMARY_SAYS_IT
    path = DATA_DIR / RECORD_FILES[cohort]
    records = read(path)
    moved = 0
    for record in records:
        if record.get("mrn_no") != mrn:
            continue
        for planned in record.get("expected_event_timeline") or ():
            said = planned.get("encounter_summary")
            if planned.get("event_index") == at and isinstance(said, str) and was in said:
                planned["encounter_summary"] = said.replace(was, instead, 1)
                moved += 1
    if moved:
        corpus_files.write(path, records)
    return moved


def _cohort(cohort: str) -> Dict[str, int]:
    """Move every passage one cohort's roster names onto the salt the kidney clears.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted: Dict[str, int] = {}
    for row in AS_A_DRUG_IS_CLEARED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        counted["a passage naming the salt"] = counted.get(
            "a passage naming the salt", 0) + cleared(event, row)
    mrn, at = WHOSE_SUMMARY_SAYS_IT_STARTED[cohort]
    owed = the_visit_at(charts, mrn, at)
    if owed is not None and AS_A_DRUG_IS_CLEARED[cohort]:
        counted["the order it names"] = ordered(owed)
    if written := {because: count for because, count in counted.items() if count}:
        corpus_files.write(path, charts)
        if moved := _summarised(cohort):
            written["the summary saying it started"] = moved
        return written
    if moved := _summarised(cohort):
        return {"the summary saying it started": moved}
    return {}


def main() -> Dict[str, Dict[str, int]]:
    """Move every passage the roster names onto the salt the kidney clears.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    return {cohort: written for cohort in CHART_FILES if (written := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
