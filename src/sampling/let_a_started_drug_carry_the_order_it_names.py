"""Give every drug a visit's note says it started the order line that drug needs.

913 passages claim a drug was started. 81 survive the guards that separate a claim about
this visit from the rest, and 49 survive reading: a drug the corpus habitually orders when
it narrates a start, named with a verb that governs it, in a field that records what the
clinicians did rather than what the patient reports.

What the other claims were. 11 put the verb one sentence away -- "culture grew E. coli
sensitive to ceftriaxone and gentamicin. She was started on ceftriaxone" claimed the
gentamicin five times over. 11 more are a drug the patient already takes: the corpus writes a
resumption as a start ("Oral bisoprolol, ramipril and spironolactone re-started"), and the
regimen belongs to the visit that wrote it, while the `subjective` field is the patient's own
account and no order is written in it. 6 refute on reading: a counselling line about the drug
being stopped, a dose for future pregnancies, a conditional "until oral ACT can be started",
and three discharge prescriptions in the two drugs the corpus never orders at discharge --
cefixime in 1 of 33 and valaciclovir in 0 of 18. Discharge prescriptions as a class are
ordered: 717 of the 981 the corpus writes with a dose. It is those two drugs that are not.

Each order carries what the note itself states. Where the note names no dose, the corpus's
own orders for that drug supply it, read against the indication and the body: ceftriaxone for
meningitis is 2 g once daily at every weight from 20 kg up, phenytoin is loaded at 20 mg/kg
rounded to the nearest 50, artemether-lumefantrine follows the weight bands the corpus's 134
orders already use, and lactulose for encephalopathy is three times daily titrated to two
soft stools rather than the twice-daily dose written for a patient on morphine.

One claim named the wrong drug. PT000483's day-3 line reads "Nitrofurantoin started at
06:00" in a pyelonephritis whose own narrative decided on day 2 to de-escalate to oral cefixime,
whose discharge plan says to complete that cefixime, and whose creatinine sits at 2.7 mg/dL --
nitrofurantoin reaches neither the kidney parenchyma nor a clearance that low. The sentence names
cefixime, and the order follows the sentence.

Two claims are left for a decision this pass cannot make. PT000012 starts "Tenofovir 300 mg
daily" in a patient whose creatinine is 572 micromol/L and whose own ART avoids tenofovir;
all 9 of the corpus's tenofovir orders in stage 4 or 5 disease are alafenamide 25 mg, so the
sentence is the fault and an order would only fix it in place. PT001100 starts alendronate
beside an order for denosumab, and a record does not carry two antiresorptives.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

from data import corpus_files
from schema.EMR import MedicationRecord

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class AsAnOrderIsOwed(NamedTuple):
    """One drug a visit's note says it started, with the order that note names."""

    mrn: str
    at: int
    drug_name: str
    dosage: float
    dosage_unit: str
    route: str
    frequency: str
    duration: str


AS_AN_ORDER_IS_OWED: Dict[str, List[AsAnOrderIsOwed]] = {
    "train": [
        AsAnOrderIsOwed("PT000088", 16, "labetalol", 20.0, "mg", "intravenous",
                        "once only", "single dose"),
        AsAnOrderIsOwed("PT000109", 5, "ceftriaxone", 2.0, "g", "intravenous",
                        "once daily", "7 days"),
        AsAnOrderIsOwed("PT000210", 17, "ceftriaxone", 2.0, "g", "intravenous",
                        "every 24 hours", "7 days"),
        AsAnOrderIsOwed("PT000259", 8, "sertraline", 50.0, "mg", "oral",
                        "once daily", "indefinite"),
        AsAnOrderIsOwed("PT000294", 15, "amoxicillin/clavulanate", 625.0, "mg", "oral",
                        "three times daily", "to complete a 10-day course"),
        AsAnOrderIsOwed("PT000311", 7, "ceftriaxone", 2.0, "g", "intravenous",
                        "once daily", "7 days"),
        AsAnOrderIsOwed("PT000318", 10, "furosemide", 40.0, "mg", "intravenous",
                        "every 12 hours", "until euvolaemic"),
        AsAnOrderIsOwed("PT000354", 25, "cholecalciferol", 2000.0, "IU", "oral",
                        "once daily", "long-term"),
        AsAnOrderIsOwed("PT000357", 13, "bisoprolol", 5.0, "mg", "oral",
                        "once daily", "long-term"),
        AsAnOrderIsOwed("PT000376", 18, "atorvastatin", 20.0, "mg", "oral",
                        "once daily", "indefinite"),
        AsAnOrderIsOwed("PT000406", 16, "lactulose", 15.0, "mL", "oral",
                        "twice daily", "while on morphine"),
        AsAnOrderIsOwed("PT000419", 4, "artemether/lumefantrine", 80.0, "mg", "oral",
                        "twice daily", "3 days"),
        AsAnOrderIsOwed("PT000461", 18, "labetalol", 20.0, "mg", "intravenous",
                        "as needed", "bolus then infusion titrated to BP"),
        AsAnOrderIsOwed("PT000483", 12, "cefixime", 400.0, "mg", "oral",
                        "once daily", "to complete a 5-day course"),
        AsAnOrderIsOwed("PT000262", 2, "artemether/lumefantrine", 40.0, "mg", "oral",
                        "twice daily", "3 days"),
        AsAnOrderIsOwed("PT000392", 2, "lactulose", 20.0, "mL", "oral",
                        "three times daily", "titrated to 2 soft stools daily"),
        AsAnOrderIsOwed("PT000398", 1, "ceftriaxone", 2.0, "g", "intravenous",
                        "once daily", "7 days"),
        AsAnOrderIsOwed("PT000430", 1, "lactulose", 5.0, "mL", "oral",
                        "three times daily", "titrated to 2 soft stools daily"),
        AsAnOrderIsOwed("PT000550", 1, "levetiracetam", 500.0, "mg", "intravenous",
                        "every 12 hours", "7 days"),
        AsAnOrderIsOwed("PT000759", 1, "furosemide", 40.0, "mg", "intravenous",
                        "twice daily", "until euvolaemic"),
        AsAnOrderIsOwed("PT000853", 1, "ciprofloxacin", 500.0, "mg", "oral",
                        "twice daily", "7 days"),
        AsAnOrderIsOwed("PT000885", 1, "ceftriaxone", 2.0, "g", "intravenous",
                        "once daily", "7 days"),
        AsAnOrderIsOwed("PT000886", 1, "norepinephrine", 8.0, "mcg", "intravenous",
                        "as needed", "titrated to MAP 65 mmHg"),
        AsAnOrderIsOwed("PT000913", 1, "atorvastatin", 80.0, "mg", "oral",
                        "once daily", "indefinite"),
        AsAnOrderIsOwed("PT000913", 1, "bisoprolol", 5.0, "mg", "oral",
                        "once daily", "long-term"),
        AsAnOrderIsOwed("PT000927", 1, "atorvastatin", 80.0, "mg", "oral",
                        "once daily", "indefinite"),
        AsAnOrderIsOwed("PT000956", 1, "lisinopril", 10.0, "mg", "oral",
                        "once daily", "indefinite"),
        AsAnOrderIsOwed("PT001037", 1, "ceftriaxone", 2.0, "g", "intravenous",
                        "once daily", "7 days"),
        AsAnOrderIsOwed("PT001134", 1, "ceftriaxone", 2.0, "g", "intravenous",
                        "once daily", "7 days"),
        AsAnOrderIsOwed("PT001205", 2, "cefixime", 400.0, "mg", "oral",
                        "once daily", "5 days"),
        AsAnOrderIsOwed("PT001268", 1, "morphine", 5.0, "mg", "oral",
                        "as needed", "as needed for pain"),
        AsAnOrderIsOwed("PT001343", 1, "norepinephrine", 8.0, "mcg", "intravenous",
                        "as needed", "titrated to MAP 65 mmHg"),
        AsAnOrderIsOwed("PT001344", 1, "ceftriaxone", 2.0, "g", "intravenous",
                        "once daily", "7 days"),
        AsAnOrderIsOwed("PT001346", 1, "flucloxacillin", 1000.0, "mg", "oral",
                        "four times daily", "6 weeks"),
        AsAnOrderIsOwed("PT001347", 1, "artemether/lumefantrine", 40.0, "mg", "oral",
                        "twice daily", "3 days"),
    ],
    "eval": [
        AsAnOrderIsOwed("EV000046", 12, "phenytoin", 750.0, "mg", "intravenous",
                        "once only", "loading dose 20 mg/kg over 20 minutes"),
        AsAnOrderIsOwed("EV000065", 22, "furosemide", 40.0, "mg", "oral",
                        "once daily", "indefinite"),
        AsAnOrderIsOwed("EV000065", 22, "spironolactone", 100.0, "mg", "oral",
                        "once daily", "indefinite"),
        AsAnOrderIsOwed("EV000065", 22, "propranolol", 20.0, "mg", "oral",
                        "twice daily", "indefinite"),
        AsAnOrderIsOwed("EV000107", 9, "fluconazole", 200.0, "mg", "oral",
                        "once daily", "14 days"),
        AsAnOrderIsOwed("EV000127", 18, "phenytoin", 1400.0, "mg", "intravenous",
                        "once only", "loading dose 20 mg/kg over 20 minutes"),
        AsAnOrderIsOwed("EV000128", 20, "furosemide", 40.0, "mg", "intravenous",
                        "once only", "single dose"),
        AsAnOrderIsOwed("EV000168", 13, "ciprofloxacin", 500.0, "mg", "oral",
                        "twice daily", "3 days"),
        AsAnOrderIsOwed("EV000175", 8, "amoxicillin", 1000.0, "mg", "oral",
                        "three times daily", "5 days"),
        AsAnOrderIsOwed("EV000348", 3, "furosemide", 20.0, "mg", "intravenous",
                        "once only", "single dose"),
        AsAnOrderIsOwed("EV000362", 1, "phenytoin", 1550.0, "mg", "intravenous",
                        "once only", "loading dose 20 mg/kg over 20 minutes"),
        AsAnOrderIsOwed("EV000391", 1, "phenytoin", 1350.0, "mg", "intravenous",
                        "once only", "loading dose 20 mg/kg over 20 minutes"),
        AsAnOrderIsOwed("EV000391", 1, "levetiracetam", 500.0, "mg", "oral",
                        "twice daily", "long-term"),
        AsAnOrderIsOwed("EV000494", 1, "artemether/lumefantrine", 80.0, "mg", "oral",
                        "twice daily", "3 days"),
    ],
}


class AsADrugIsNamed(NamedTuple):
    """One narrative sentence naming a drug the record's own course refutes."""

    mrn: str
    at: int
    field: str
    said: str
    read_as: str


AS_A_DRUG_IS_NAMED: Dict[str, AsADrugIsNamed] = {
    "train": AsADrugIsNamed(
        "PT000483", 12, "hospital_course_narrative",
        "Nitrofurantoin started at 06:00", "Cefixime started at 06:00"),
}


def already_ordered(orders: List[Dict[str, Any]], drug_name: str) -> bool:
    """Report whether the visit already carries an order for this drug."""
    return any(drug_name.lower() in (order.get("drug_name") or "").lower()
               for order in orders)


def as_the_note_names_it(row: AsAnOrderIsOwed) -> Dict[str, Any]:
    """Build one order line, validated against the schema so no enum value can be a typo."""
    written = row._asdict()
    written.pop("mrn")
    written.pop("at")
    return MedicationRecord(**written).model_dump(mode="json")


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def _orders_owed(charts: Dict[str, Any], cohort: str) -> int:
    """Add each owed order to the visit whose note says the drug was started."""
    added = 0
    for row in AS_AN_ORDER_IS_OWED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            continue
        orders = event.setdefault("medications", [])
        if already_ordered(orders, row.drug_name):
            continue
        orders.append(as_the_note_names_it(row))
        added += 1
    return added


def _drug_named(charts: Dict[str, Any], cohort: str) -> int:
    """Name, in the narrative, the drug that visit's own course settles."""
    row = AS_A_DRUG_IS_NAMED.get(cohort)
    event = the_visit_at(charts, row.mrn, row.at) if row else None
    if event is None:
        return 0
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as)
    return said.count(row.said)


def _cohort(cohort: str) -> Dict[str, int]:
    """Write both repairs into one cohort's charts."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = json.loads(path.read_text(encoding="utf-8"))
    written = {"an order the note names": _orders_owed(charts, cohort),
               "a drug the course settles": _drug_named(charts, cohort)}
    written = {what: count for what, count in written.items() if count}
    if written:
        corpus_files.write(path, charts)
    return written


def main() -> Dict[str, Dict[str, int]]:
    """Add the owed orders, and name the one drug the record refutes.

    Returns:
        What was written in each cohort, empty where nothing was.
    """
    return {cohort: written for cohort in CHART_FILES if (written := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
