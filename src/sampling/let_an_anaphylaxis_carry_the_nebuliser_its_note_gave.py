"""Let an anaphylaxis carry the nebuliser its own note says it gave.

Thirteen anaphylaxis visits share one management recital, and every one of them recites
"nebulised salbutamol" between the saline bolus and the chlorphenamine. Every one documents the
bronchospasm it treats -- wheeze or stridor in the examination -- and every one orders the other
four drugs of the recital and not this one. So the recital is right and the orders are short by
one, which is the drug-order class reached through a field that carries no start verb: the claim
sits in `reason`, a management summary, where `let_a_started_drug_carry_the_order_it_names`
looked for "started on".

The dose is the corpus's own, and the corpus splits it on age alone. Of its 75 orders of
"salbutamol nebulised" at "every 20 minutes for 3 doses then 4-hourly", all 61 for a patient of
eighteen or over are 5 mg and all 14 for a patient under eighteen are 2.5 mg, with no exception
either way -- a fifteen-year-old of 57 kg takes 2.5 and a nineteen-year-old of 70 kg takes 5. So
twelve of these visits take 5 mg and EV000082's six-year-old takes 2.5.

The order is placed where the recital names it, after the saline and before the chlorphenamine,
so the list reads in the order the note tells it.

Three other notes name the nebuliser and are owed nothing, because a plan may hold a drug
against a contingency: "Consider nebulised salbutamol 5 mg if potassium remains >6", "treat
hyperkalaemia with ... nebulised salbutamol as needed", "give nebulised salbutamol 2.5 mg if
wheeze develops". The invariant reads the sentence a mention sits in and lets a conditional
govern it -- taking care that the full stop in "2.5 mg" is a decimal point and not the end of
the clause that holds the "if".

Usage:
    python src/sampling/let_an_anaphylaxis_carry_the_nebuliser_its_note_gave.py
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

from data import corpus_files
from data.corpus_files import read
from schema.EMR import MedicationRecord

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
THE_NEBULISER = "salbutamol nebulised"
WHAT_AN_ADULT_TAKES_MG = 5.0
WHAT_A_CHILD_TAKES_MG = 2.5
THE_ADULT_AGE_YEARS = 18
# The recital names the nebuliser after the saline bolus and before the chlorphenamine.
WHERE_THE_RECITAL_NAMES_IT = 2

AS_A_NEBULISER_IS_OWED: Dict[str, Tuple[Tuple[str, int], ...]] = {
    "train": (("PT000119", 7), ("PT000175", 20), ("PT000239", 18), ("PT000746", 1),
              ("PT000782", 1), ("PT000986", 1), ("PT000986", 2), ("PT001405", 1),
              ("PT001412", 1)),
    "eval": (("EV000082", 2), ("EV000463", 1), ("EV000463", 2), ("EV000481", 1)),
}


def as_the_corpus_orders_it(age: int) -> Dict[str, Any]:
    """Build the nebuliser order for one body, validated against the schema.

    Args:
        age: The patient's age in years, which is what the corpus splits the dose on.

    Returns:
        The order as the corpus writes it, ready to place in a visit's medications.
    """
    ordered = MedicationRecord(
        drug_name=THE_NEBULISER,
        dosage=WHAT_AN_ADULT_TAKES_MG if age >= THE_ADULT_AGE_YEARS else WHAT_A_CHILD_TAKES_MG,
        dosage_unit="mg",
        route="inhalation",
        frequency="as needed",
        duration="every 20 minutes for 3 doses then 4-hourly")
    return ordered.model_dump(mode="json")


def already_ordered(orders: List[Dict[str, Any]]) -> bool:
    """Report whether the visit already carries a salbutamol order."""
    return any("salbutamol" in (order.get("drug_name") or "").lower() for order in orders)


def _cohort(cohort: str) -> int:
    """Give one cohort's anaphylaxis visits the nebuliser their recitals name.

    Raises:
        ValueError: If a measured visit, or the age it is dosed from, is no longer there.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    records = read(DATA_DIR / RECORD_FILES[cohort])
    ages = {one["mrn_no"]: one.get("age") for one in records}
    added = 0
    for mrn, at in AS_A_NEBULISER_IS_OWED[cohort]:
        event = next((one for one in charts.get(mrn) or ()
                      if one["metadata"]["event_index"] == at), None)
        if event is None or ages.get(mrn) is None:
            msg = f"No visit {at} of {mrn}, or no age to dose it from"
            raise ValueError(msg)
        orders = event.setdefault("medications", [])
        if already_ordered(orders):
            continue
        orders.insert(WHERE_THE_RECITAL_NAMES_IT, as_the_corpus_orders_it(ages[mrn]))
        added += 1
    if added:
        corpus_files.write(path, charts)
    return added


def main() -> Dict[str, int]:
    """Order the nebuliser every recital names.

    Returns:
        How many orders were added in each cohort, empty where none were.
    """
    return {cohort: added for cohort in CHART_FILES if (added := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
