"""Give every drug a visit's note says it started the order line that drug needs.

913 passages claim a drug was started. 81 survive the guards that separate a claim about
this visit from the rest, and 49 survive reading, with 17 more reached through claims that carry
no start verb at all. A surviving claim is: a drug the corpus habitually orders when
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

Sixteen were reached by asking the opposite question: which visits carry no orders at all, and
which of those have a note that names a drug as given? 119 inpatient visits order nothing, and
as a class that is the corpus's convention for a diagnostic admission -- nasopharyngeal
carcinoma, acute liver failure, frailty, an incarcerated hernia, a neck node for biopsy. 16 of
them, in 14 visits, say in so many words what was given: "received humidified oxygen, IV
ceftriaxone 1 g daily", "started on intravenous furosemide 40 mg q12h and oral prednisone 30 mg
daily", "required regular paracetamol", "managed with paracetamol 1 g q6h PRN". The verbs are
`received`, `required`, `managed with` and `addressed with`, which is why the start-verb guards
could not see them.

Nearly every one states its own dose. Where it does not, the corpus's own orders do: a low-dose
furosemide for peripheral oedema is 20 mg once daily (56 precedents), albumin is 20% at 100 mL
once daily for two days (19), and a low-dose paracetamol for a mild headache is 500 mg (167).
PT000137's eight-year-old of 21.6 kg takes 320 mg, which is fifteen milligrams per kilogram at
the ten-milligram step the corpus rounds to. PT000778's vitamin K is the one duration read
rather than stated: its note says 10 mg daily, and its INR is back under 1.5 by day 3.

Two claims in those same notes are left alone, because an unnamed fluid has no order shape to
take: PT000137's "maintenance intravenous fluids (500 ml normal saline)" is described as
maintenance where the corpus's only 500 mL saline order is a single dose, and PT000778's "IV
crystalloids" names no fluid at all. EV000050's is refuted outright: it sits in an outpatient
`subjective`, which is the patient's own account of care given elsewhere.

One order is withdrawn rather than added. PT001100's osteoporotic vertebral fracture orders
denosumab 60 mg, which its note never mentions, while its narrative says alendronate 70 mg weekly
was started, counsels the patient on taking it upright on an empty stomach, warns about heartburn
from it, and prescribes it at discharge -- four mentions against none. A record does not carry two
antiresorptives, so the drug with no voice in the note goes and the alendronate the note describes
takes the order the corpus writes 25 times, 70 mg orally once weekly. Its medication highlight is
a copy of the order and follows it, which `audit_emr_content` reported the moment the order went.

Two claims named a drug the record refutes. PT000021's septic arthritis recites "IV cloxacillin
with ceftriaxone" where its own day-1 line says "IV cloxacillin 0.6 g q6h and paracetamol 180 mg
qid started", its culture grows MSSA, and it narrows to flucloxacillin -- and the corpus's only
other septic arthritis orders cloxacillin alone. So the ceftriaxone goes, and the oral
flucloxacillin that visit narrows to takes the order its own note doses at 250 mg six-hourly for
a four-week course, as its twin does.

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

from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from data import corpus_files
from data.corpus_files import read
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
        AsAnOrderIsOwed("PT000048", 15, "ceftriaxone", 1.0, "g", "intravenous",
                        "once daily", "5 days"),
        AsAnOrderIsOwed("PT000048", 15, "paracetamol", 1000.0, "mg", "oral",
                        "as needed", "as needed"),
        AsAnOrderIsOwed("PT000098", 22, "furosemide", 40.0, "mg", "intravenous",
                        "every 12 hours", "until euvolaemic"),
        AsAnOrderIsOwed("PT000098", 22, "prednisone", 30.0, "mg", "oral",
                        "once daily", "5 days"),
        AsAnOrderIsOwed("PT000137", 8, "paracetamol", 320.0, "mg", "oral",
                        "as needed", "as needed"),
        AsAnOrderIsOwed("PT000210", 12, "paracetamol", 1000.0, "mg", "oral",
                        "every 6 hours", "as needed"),
        AsAnOrderIsOwed("PT000217", 4, "furosemide", 20.0, "mg", "oral",
                        "once daily", "until oedema settles"),
        AsAnOrderIsOwed("PT000310", 12, "paracetamol", 1000.0, "mg", "oral",
                        "every 6 hours", "as needed"),
        AsAnOrderIsOwed("PT000400", 5, "albumin 20%", 100.0, "mL", "intravenous",
                        "once daily", "2 days"),
        AsAnOrderIsOwed("PT000400", 5, "furosemide", 10.0, "mg", "intravenous",
                        "twice daily", "until euvolaemic"),
        AsAnOrderIsOwed("PT000690", 1, "paracetamol", 1000.0, "mg", "oral",
                        "four times daily", "2 days"),
        AsAnOrderIsOwed("PT000716", 1, "paracetamol", 1000.0, "mg", "oral",
                        "as needed", "as needed"),
        AsAnOrderIsOwed("PT000778", 1, "vitamin K", 10.0, "mg", "intravenous",
                        "once daily", "3 days"),
        AsAnOrderIsOwed("PT000965", 1, "paracetamol", 1000.0, "mg", "oral",
                        "every 6 hours", "as needed"),
        AsAnOrderIsOwed("PT001337", 1, "paracetamol", 500.0, "mg", "oral",
                        "as needed", "as needed"),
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
        AsAnOrderIsOwed("PT000021", 13, "flucloxacillin", 250.0, "mg", "oral",
                        "four times daily", "to complete a 4-week course"),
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
        AsAnOrderIsOwed("PT001100", 1, "alendronate", 70.0, "mg", "oral",
                        "once weekly", "indefinite"),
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
        AsAnOrderIsOwed("EV000392", 1, "paracetamol", 1000.0, "mg", "oral",
                        "four times daily", "3 days"),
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


AS_A_DRUG_IS_NAMED: Dict[str, Tuple[AsADrugIsNamed, ...]] = {
    "train": (
        AsADrugIsNamed(
            "PT000483", 12, "hospital_course_narrative",
            "Nitrofurantoin started at 06:00", "Cefixime started at 06:00"),
        AsADrugIsNamed(
            "PT000021", 13, "reason",
            "IV cloxacillin with ceftriaxone", "IV cloxacillin"),
    ),
    "eval": (),
}


class AsAnOrderIsRefuted(NamedTuple):
    """One order for a drug the visit's own note never names, with the highlight that quotes it.

    A medication highlight is a copy of the order, so withdrawing one strands the other.
    """

    mrn: str
    at: int
    drug_name: str
    highlighted: str
    reads_as: str


AS_AN_ORDER_IS_REFUTED: Dict[str, Tuple[AsAnOrderIsRefuted, ...]] = {
    "train": (AsAnOrderIsRefuted("PT001100", 1, "denosumab",
                                 "denosumab 60 mg once only",
                                 "alendronate 70 mg once weekly"),),
    "eval": (),
}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}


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


def _one_drug_named(charts: Dict[str, Any], row: AsADrugIsNamed) -> int:
    """Name, in the field that holds it, the drug that visit's own course settles."""
    event = the_visit_at(charts, row.mrn, row.at)
    body = ((event or {}).get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as)
    return said.count(row.said)


def _drugs_named(charts: Dict[str, Any], cohort: str) -> int:
    """Name every drug one cohort's roster settles."""
    return sum(_one_drug_named(charts, row) for row in AS_A_DRUG_IS_NAMED[cohort])


def _orders_refuted(charts: Dict[str, Any], cohort: str) -> int:
    """Withdraw each order for a drug the visit's note never names."""
    withdrawn = 0
    for row in AS_AN_ORDER_IS_REFUTED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            continue
        orders = event.get("medications") or []
        left = [order for order in orders
                if row.drug_name not in (order.get("drug_name") or "").lower()]
        withdrawn += len(orders) - len(left)
        event["medications"] = left
    return withdrawn


def _highlights_refuted(cohort: str) -> int:
    """Quote the order that stands in each highlight whose own order was withdrawn."""
    path = DATA_DIR / RECORD_FILES[cohort]
    records = read(path)
    by_record = {one["mrn_no"]: one for one in records}
    moved = 0
    for row in AS_AN_ORDER_IS_REFUTED[cohort]:
        for planned in (by_record.get(row.mrn) or {}).get("expected_event_timeline") or ():
            if planned.get("event_index") != row.at:
                continue
            highlights = (planned.get("key_highlights") or {}).get("medication_highlights") or []
            for where, line in enumerate(highlights):
                if line == row.highlighted:
                    highlights[where] = row.reads_as
                    moved += 1
    if moved:
        corpus_files.write(path, records)
    return moved


def _cohort(cohort: str) -> Dict[str, int]:
    """Write every repair into one cohort's charts."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    written = {"an order the note names": _orders_owed(charts, cohort),
               "an order the note refutes": _orders_refuted(charts, cohort),
               "a drug the course settles": _drugs_named(charts, cohort),
               "a highlight quoting a withdrawn order": _highlights_refuted(cohort)}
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
