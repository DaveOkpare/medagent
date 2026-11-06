"""
Gives a weight-based drug the dose the patient's own weight earns.

Fifteen records carry a thrombolytic order. Fourteen get tenecteplase for an ST-elevation
myocardial infarction, and the drug is banded by weight rather than scaled by it: 30 mg under
60 kg, 35 up to 70, 40 up to 80, 45 up to 90 and 50 above. Ten of the fourteen are charted at a
flat 40 mg across 44.6 kg to 83.1 kg -- a third too much for the smallest and a tenth too little
for the largest -- while the order calls it a "single weight-based bolus" and is nothing of the
kind. The remaining four are already right, and they are what make the band readable rather than
guessed: three weigh 70 to 78 kg, where 40 mg is the band, and the fourth weighs 63.6 kg and is
charted at 35 mg, so the banding is the corpus's own and not an import.

The fifteenth is alteplase, and it is the serious one. A thirty-seven-year-old man of 61.1 kg is
thrombolysed for an acute ischaemic stroke at 85.5 mg, which is 1.4 mg/kg. His own plan states the
rule in the same breath -- "Prepare alteplase (tPA) 0.9 mg/kg (max 90 mg): 10 % as bolus over 1
min, remainder over 60 min" -- so the order contradicts the sentence above it, and 0.9 mg/kg of
him is 55 mg. Intracranial haemorrhage is the dose-limiting harm of the drug, and 85.5 mg is
0.9 mg/kg of a ninety-five-kilogram body.

His plan also gives "aspirin 325 mg PO loading dose now" in the same list that prepares the
thrombolysis. Antiplatelet therapy is withheld for twenty-four hours after thrombolysis for the
same bleeding reason, so the aspirin waits on the alteplase rather than racing it.

Three more orders are the dose written in the wrong size or for the wrong length. A woman of 70 kg
in decompensated heart failure, anticoagulated with apixaban for atrial fibrillation, is charted
acetylsalicylic acid 2 g once daily indefinitely: four times the maximum analgesic dose, twenty
times the cardiac one, and a second antithrombotic she has no indication for. The same record
nebulises albuterol at 20 mg every six hours where the dose is 2.5 to 5 mg, and writes her rescue
inhaler as "2.0 mg" where the same record elsewhere writes the same thing correctly as "2.0 puff".
A twenty-two-year-old man thrombectomised for a stroke is given aspirin 300 mg once daily
indefinitely, where the corpus's own fifty-two other stroke records give 300 mg for fourteen days
and then clopidogrel.

What is left standing: eighty-two aspirin orders at 300 or 325 mg, which is the loading dose and
is correct -- fifty-two of them written "300 mg once daily for 14 days then clopidogrel 75 mg
long-term" and twenty "300 mg once only, loading dose then 75 mg daily".

The fourteen tenecteplase highlights all read "tenecteplase 40 mg every 24 hours", which is a
thrombolytic charted as a daily drug. Two more records name alteplase in a highlight conditionally
-- "Consider intravenous alteplase (tPA) pending eligibility" -- and one of those has no order
behind it at all. The dose in them is settled here; the frequency is one of
eight hundred and thirty-seven highlights across four hundred and twenty-four records whose
frequency contradicts their own order, and it is settled by deriving the highlight from the order
rather than by a roster.

`fix_prescription_errors` already scales a dose by weight and caps it, which is alteplase's rule
exactly. A band is not that shape -- it is a step function of weight, not a product -- so it lives
here instead of in that table.

Usage:
    python src/sampling/let_a_thrombolytic_answer_to_the_body_it_is_given_to.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import loosely, the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# What was measured, as the docstring sets it out. A re-run finds nothing.
RECORDS_THROMBOLYSED = 15
OF_THOSE_GIVEN_TENECTEPLASE = 14
TENECTEPLASE_ORDERS_IGNORING_THE_BAND = 10
OF_THOSE_THE_BAND_ALREADY_FITS = 4
AND_ONE_OF_THE_FOUR_PROVES_THE_BAND = 1
# A sixteenth record names alteplase only in a conditional highlight, with no order behind it.
A_THROMBOLYTIC_NAMED_WITHOUT_AN_ORDER = 1
ALTEPLASE_ORDERS_ABOVE_THE_PER_KG_DOSE = 1
ANTIPLATELETS_RACING_THE_THROMBOLYSIS = 1
ORDERS_IN_THE_WRONG_SIZE_OR_LENGTH = 4
# Read and left, with the reasons in the docstring. Eighty-two when this pass was written;
# seventeen more arrived when `let_an_antiplatelet_be_the_drug_it_is` gave the arterial events
# that had been ordering paracetamol on aspirin's own schedule the drug their schedule names.
# One more arrived with `let_a_note_assert_only_what_its_record_holds`: PT000955's inferior
# infarct ordered no antiplatelet at all, and its plan called the tablet chewable, which in those
# first minutes names aspirin. Its schedule read "once only, single dose", so the schedule rule
# above could not see it.
ASPIRIN_LOADING_DOSES_THAT_ARE_CORRECT = 100
HIGHLIGHTS_WHOSE_FREQUENCY_IS_ANOTHER_PASSES = 837

# The STEMI bands, as the label sets them: the heaviest band whose ceiling the weight is under.
A_TENECTEPLASE_BAND: Tuple[Tuple[float, float], ...] = ((60.0, 30.0), (70.0, 35.0), (80.0, 40.0),
                                                        (90.0, 45.0))
THE_HEAVIEST_TENECTEPLASE_DOSE = 50.0
# Alteplase for an acute ischaemic stroke, which is the rule this patient's own plan states.
AN_ALTEPLASE_STROKE_DOSE_PER_KG = 0.9
AND_NEVER_MORE_THAN = 90.0


class AsTheBolusShouldRead(NamedTuple):
    """One weight-based bolus, and the dose the patient's own weight earns."""

    cohort: str
    mrn: str
    index: int
    drug: str
    was: float
    instead: float
    weight: float


class AsThePassageShouldRead(NamedTuple):
    """One sentence of a note, or one order field, that the dose does not reach on its own."""

    cohort: str
    mrn: str
    index: int
    field: str
    was: str
    instead: str


class AsTheOrderShouldRead(NamedTuple):
    """One order whose size, unit or length is wrong, and what it should say."""

    cohort: str
    mrn: str
    index: int
    drug: str
    dosage: Optional[float]
    unit: Optional[str]
    duration: Optional[str]
    withdraw: bool


def the_tenecteplase_dose_for(weight: float) -> float:
    """The banded tenecteplase dose a weight earns.

    Args:
        weight: The patient's weight in kilograms.

    Returns:
        The dose in milligrams.
    """
    for ceiling, dose in A_TENECTEPLASE_BAND:
        if weight < ceiling:
            return dose
    return THE_HEAVIEST_TENECTEPLASE_DOSE


def the_alteplase_dose_for(weight: float) -> float:
    """The alteplase dose a weight earns for an acute ischaemic stroke.

    Args:
        weight: The patient's weight in kilograms.

    Returns:
        The dose in milligrams, rounded as the corpus writes doses.
    """
    return round(min(AN_ALTEPLASE_STROKE_DOSE_PER_KG * weight, AND_NEVER_MORE_THAN))


AS_THE_BOLUS_SHOULD_READ: Tuple[AsTheBolusShouldRead, ...] = (
    AsTheBolusShouldRead("train", "PT000127", 11, "tenecteplase", 40.0, 35.0, 69.0),
    AsTheBolusShouldRead("train", "PT000152", 2, "tenecteplase", 40.0, 35.0, 67.4),
    AsTheBolusShouldRead("train", "PT000913", 1, "tenecteplase", 40.0, 35.0, 60.0),
    AsTheBolusShouldRead("train", "PT000927", 1, "tenecteplase", 40.0, 35.0, 60.5),
    AsTheBolusShouldRead("train", "PT000956", 1, "tenecteplase", 40.0, 35.0, 63.0),
    AsTheBolusShouldRead("train", "PT001227", 1, "alteplase", 85.5, 55.0, 61.1),
    AsTheBolusShouldRead("eval", "EV000008", 15, "tenecteplase", 40.0, 45.0, 82.2),
    AsTheBolusShouldRead("eval", "EV000069", 8, "tenecteplase", 40.0, 30.0, 44.6),
    AsTheBolusShouldRead("eval", "EV000123", 7, "tenecteplase", 40.0, 30.0, 49.6),
    AsTheBolusShouldRead("eval", "EV000171", 14, "tenecteplase", 40.0, 45.0, 83.1),
    AsTheBolusShouldRead("eval", "EV000446", 1, "tenecteplase", 40.0, 35.0, 69.6),
)

AS_THE_ORDER_SHOULD_READ: Tuple[AsTheOrderShouldRead, ...] = (
    AsTheOrderShouldRead("train", "PT000278", 18, "acetylsalicylic acid", None, None, None, True),
    AsTheOrderShouldRead("train", "PT000278", 17, "albuterol", 5.0, "mg", None, False),
    AsTheOrderShouldRead("train", "PT000278", 19, "albuterol inhaler", 2.0, "puff", None, False),
    AsTheOrderShouldRead("train", "PT001102", 1, "aspirin", 300.0, "mg",
                         "14 days then clopidogrel 75 mg long-term", False),
)

AS_THE_PASSAGE_SHOULD_READ: Tuple[AsThePassageShouldRead, ...] = (
    AsThePassageShouldRead(
        "train", "PT001227", 1, "plan",
        "Give aspirin 325 mg PO loading dose now, then 81 mg daily.",
        "Withhold aspirin for 24 hours if the alteplase is given, then start 325 mg as a loading "
        "dose followed by 81 mg daily; give the loading dose now only if thrombolysis is "
        "contraindicated."),
    AsThePassageShouldRead(
        "train", "PT000913", 1, "daily_notes",
        "reperfusion with tenecteplase (40 mg IV weight-based bolus)",
        "reperfusion with tenecteplase (35 mg IV weight-based bolus)"),
    AsThePassageShouldRead(
        "train", "PT000278", 17, "plan",
        "Nebulised albuterol 20 mg q6h PRN",
        "Nebulised albuterol 5 mg q6h PRN"),
    AsThePassageShouldRead(
        "train", "PT001102", 1, "plan",
        "Aspirin 300 mg chewable now and then daily.",
        "Aspirin 300 mg chewable now and daily for 14 days, then clopidogrel 75 mg long-term."),
)


def the_visit_of(events: Any, mrn: str, index: int) -> Dict[str, Any]:
    """One visit of a chart.

    Args:
        events: The patient's visits.
        mrn: Their record number, for the message a missing visit raises.
        index: The event number.

    Returns:
        The visit.

    Raises:
        KeyError: If the chart holds no such visit.
    """
    for event in events if isinstance(events, list) else []:
        if (event.get("metadata") or {}).get("event_index") == index:
            return event
    msg = f"{mrn} has no visit {index}"
    raise KeyError(msg)


def the_summary_of(patient: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """One planned event of a timeline, or `None` where the timeline has none."""
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") == index:
            return entry
    return None


def a_figure(dose: float) -> str:
    """A dose as the corpus writes it in prose: no trailing zero on a whole number."""
    return f"{dose:g}"


def the_weight_agrees(visit: Dict[str, Any], row: AsTheBolusShouldRead) -> None:
    """Check the chart still records the weight the row's dose was read from.

    Args:
        visit: The visit.
        row: The bolus, and the weight it was read against.

    Raises:
        ValueError: If the chart records a different weight, or the dose no longer follows from it.
    """
    weight = (visit.get("vitals") or {}).get("weight_kg")
    if weight is None or abs(float(weight) - row.weight) > 0.05:
        msg = f"{row.mrn} visit {row.index} weighs {weight}, not {row.weight}"
        raise ValueError(msg)
    wanted = (the_alteplase_dose_for(row.weight) if row.drug == "alteplase"
              else the_tenecteplase_dose_for(row.weight))
    if wanted != row.instead:
        msg = f"{row.mrn} at {row.weight} kg earns {wanted} mg of {row.drug}, not {row.instead}"
        raise ValueError(msg)


def the_bolus_settled(patient: Dict[str, Any], events: Any,
                      row: AsTheBolusShouldRead) -> Dict[str, int]:
    """Put one bolus, and every figure that follows it, on the dose the weight earns, in place.

    The prose and the highlight are reached by the drug and the old figure rather than by a roster,
    because a thrombolysis is recited in the daily notes, the discharge list and the highlight in
    the same words every time. One record parenthesises the dose -- "tenecteplase (40 mg IV
    weight-based bolus)" -- which the drug-then-figure pattern does not reach, so it carries a
    sentence of its own.

    Args:
        patient: The patient, read for the planned timeline.
        events: Their visits.
        row: The bolus, and the dose the weight earns.

    Returns:
        How many orders, passages and highlights changed.
    """
    counted = {"orders": 0, "passages": 0, "highlights": 0}
    visit = the_visit_of(events, row.mrn, row.index)
    the_weight_agrees(visit, row)
    for order in visit.get("medications") or []:
        if row.drug not in str(order.get("drug_name") or "").lower():
            continue
        if order.get("dosage") == row.instead:
            continue
        if order.get("dosage") != row.was:
            msg = f"{row.mrn} visit {row.index} orders {order.get('dosage')} of {row.drug}, not {row.was}"
            raise ValueError(msg)
        order["dosage"] = row.instead
        counted["orders"] += 1
    said = loosely(f"{row.drug} {a_figure(row.was)} mg")
    wanted = f"{row.drug} {a_figure(row.instead)} mg"
    note = ((visit.get("note") or {}).get("note")) or {}
    for field, written in list(note.items()):
        if not isinstance(written, str) or not said.search(written):
            continue
        note[field] = said.sub(wanted, written)
        counted["passages"] += len(said.findall(written))
    entry = the_summary_of(patient, row.index)
    highlights = ((entry or {}).get("key_highlights") or {}).get("medication_highlights") or []
    for where, highlight in enumerate(highlights):
        if said.search(str(highlight)):
            highlights[where] = said.sub(wanted, str(highlight))
            counted["highlights"] += 1
    return counted


def the_order_settled(events: Any, row: AsTheOrderShouldRead) -> bool:
    """Put one order's size, unit or length right, or take it off the visit, in place.

    Args:
        events: The patient's visits.
        row: The order, and what it should say.

    Returns:
        Whether anything changed.

    Raises:
        KeyError: If the visit holds no order of that name.
    """
    visit = the_visit_of(events, row.mrn, row.index)
    orders = visit.get("medications") or []
    held = [order for order in orders
            if row.drug.lower() in str(order.get("drug_name") or "").lower()]
    if not held:
        if row.withdraw:
            return False
        msg = f"{row.mrn} visit {row.index} has no {row.drug}"
        raise KeyError(msg)
    if row.withdraw:
        visit["medications"] = [order for order in orders if order not in held]
        return True
    moved = False
    for order in held:
        if row.dosage is not None and order.get("dosage") != row.dosage:
            order["dosage"] = row.dosage
            moved = True
        if row.unit is not None and order.get("dosage_unit") != row.unit:
            order["dosage_unit"] = row.unit
            moved = True
        if row.duration is not None and order.get("duration") != row.duration:
            order["duration"] = row.duration
            moved = True
    return moved


def the_passage_settled(events: Any, row: AsThePassageShouldRead) -> bool:
    """Put one sentence of a note right, in place.

    Args:
        events: The patient's visits.
        row: The sentence, and how it should read.

    Returns:
        Whether anything changed.
    """
    note = ((the_visit_of(events, row.mrn, row.index).get("note") or {}).get("note")) or {}
    written = str(note.get(row.field) or "")
    if row.instead in written and not loosely(row.was).search(written):
        return False
    opens, closes = the_one_span(written, row.was, f"{row.mrn} visit {row.index} {row.field}")
    note[row.field] = written[:opens] + row.instead + written[closes:]
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's weight-based doses answer to the bodies they are given to."""
    patient_file, chart_file, _ = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    counted = {"boluses above or below the dose the weight earns": 0,
               "passages reciting the old figure": 0,
               "highlights reciting the old figure": 0,
               "orders in the wrong size, unit or length": 0,
               "sentences the dose does not reach": 0}
    for bolus in AS_THE_BOLUS_SHOULD_READ:
        if bolus.cohort != cohort:
            continue
        settled = the_bolus_settled(by_mrn[bolus.mrn], charts[bolus.mrn], bolus)
        counted["boluses above or below the dose the weight earns"] += settled["orders"]
        counted["passages reciting the old figure"] += settled["passages"]
        counted["highlights reciting the old figure"] += settled["highlights"]
    for order in AS_THE_ORDER_SHOULD_READ:
        if order.cohort == cohort:
            counted["orders in the wrong size, unit or length"] += the_order_settled(
                charts[order.mrn], order)
    for passage in AS_THE_PASSAGE_SHOULD_READ:
        if passage.cohort == cohort:
            counted["sentences the dose does not reach"] += the_passage_settled(
                charts[passage.mrn], passage)
    if not dry_run and any(counted.values()):
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / chart_file, charts)
    return counted


def main() -> None:
    """Let a thrombolytic answer to the body it is given to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
