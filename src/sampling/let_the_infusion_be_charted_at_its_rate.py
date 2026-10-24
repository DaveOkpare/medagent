"""Give every infusion the rate it is run at.

`schema.EMR.DosageUnit` says it outright: "An infusion is prescribed as a rate; charting it as a
plain dose leaves 'over what period?' unanswered." A hundred and thirty-three orders are charted
"continuous infusion" with a plain dose anyway -- an octreotide of fifty micrograms, a glyceryl
trinitrate of ten, a pantoprazole of eight milligrams -- while four hundred and twenty others in
the same corpus carry the rate: units an hour, micrograms a minute, micrograms a kilogram a
minute.

Most of them are a missing per-hour or per-minute and nothing else. Octreotide for a variceal
bleed runs at fifty micrograms an hour, glyceryl trinitrate at ten micrograms a minute,
pantoprazole at eight milligrams an hour, labetalol between twenty and a hundred and sixty
milligrams an hour, nicardipine at five, furosemide at ten to forty, pralidoxime at five hundred,
atropine by the hour in organophosphate poisoning, dobutamine and esmolol and nitroprusside by the
microgram a kilogram a minute. Three units the rest of the corpus did not yet need are added to
the enum for them: micrograms an hour, grams an hour, millimoles an hour.

Seven are not a missing rate but a bolus charted as though it ran. Hydralazine is given as
repeated boluses and has no infusion; an eighty-milligram pantoprazole is the bolus that precedes
the eight-an-hour infusion, and three of these sit in a visit that already holds that infusion;
five thousand units of heparin is the loading dose before the units-an-hour; a staged
N-acetylcysteine bag is given once; a diltiazem of a quarter milligram is the per-kilogram bolus,
not a rate. Those keep their dose and lose the word infusion. Two nebulisations -- salbutamol and
ipratropium "continuously" in an asthma attack -- become every twenty minutes, which is how the
enum's own comment describes them.

Three figures change as well as their unit, each to the figure the rest of the corpus uses for that
drug. An octreotide charted as 0.05 mg is the same fifty micrograms an hour as the seventeen others.
A nicardipine of half a milligram an hour is below any starting rate, and the six other nicardipine
orders all read five. A potassium chloride of 1.5 g is the amount in the bag, and its own duration
names the rate it may be given at -- "max 10 mmol/hour" -- so that is what it becomes. And one
glyceryl trinitrate reads ten milligrams where the other nineteen read ten micrograms; ten
milligrams a minute of it is not a dose anybody gives.

Ninety-three of the hundred and thirty-three are quoted in their own note, so the prose follows the
order wherever it names the drug with the old figure.

Usage:
    python src/sampling/let_the_infusion_be_charted_at_its_rate.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from schema.EMR import Frequency

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

RUN_CONTINUOUSLY = Frequency.CONTINUOUS_INFUSION.value
# A unit that already answers "over what period?".
IT_IS_ALREADY_A_RATE = re.compile(r"/")
# Millilitres are the volume of a bag and are charted as the bag, not as a rate.
A_VOLUME_RATHER_THAN_A_DOSE = "mL"
# What a note may write between the drug and its figure: nothing, the word infusion, or the route.
A_ROUTE_OR_NOTHING = (r"(\s+(?:infusion|IV|intravenous|i\.v\.|infusion\s+at|at)?\s*)")
# The spellings a unit turns up in. The micro sign and the Greek mu are both used for a microgram.
A_UNIT_IS_ALSO_WRITTEN = {"mcg": ("mcg", "\u00b5g", "\u03bcg", "micrograms", "microgram"),
                          "mg": ("mg", "milligrams", "milligram"),
                          "g": ("g", "grams", "gram"),
                          "units": ("units", "IU", "unit"),
                          "IU": ("IU", "units", "unit"),
                          "mmol": ("mmol", "millimoles", "millimole")}

# What each infusion is actually run at, as (drug as the chart names it, dose, unit) mapping to
# (dose, unit, frequency). A frequency of `None` leaves it running continuously, which is what a
# missing rate means; a frequency names the schedule where the order was a bolus all along.
AS_THE_INFUSION_RUNS: Dict[Tuple[str, float, str], Tuple[float, str, Optional[str]]] = {
    ("glyceryl trinitrate infusion", 10, "mcg"):
        (10, "mcg/min", None),
    ("nitroglycerin", 10, "mcg"):
        (10, "mcg/min", None),
    ("nitroglycerin", 5, "mcg"):
        (5, "mcg/min", None),
    ("nitroglycerin", 10, "mg"):
        (10, "mcg/min", None),
    ("octreotide", 50, "mcg"):
        (50, "mcg/hour", None),
    ("octreotide", 100, "mcg"):
        (100, "mcg/hour", None),
    ("octreotide", 0.05, "mg"):
        (50, "mcg/hour", None),
    ("oxytocin", 10, "IU"):
        (10, "units/hour", None),
    ("magnesium sulfate", 2, "g"):
        (2, "g/hour", None),
    ("potassium chloride", 1.5, "g"):
        (10, "mmol/hour", None),
    ("potassium chloride", 20, "mmol"):
        (10, "mmol/hour", None),
    ("pantoprazole", 8, "mg"):
        (8, "mg/hour", None),
    ("pantoprazole infusion", 8, "mg"):
        (8, "mg/hour", None),
    ("omeprazole", 8, "mg"):
        (8, "mg/hour", None),
    ("pantoprazole", 80, "mg"):
        (80, "mg", "once only"),
    ("labetalol", 2, "mg"):
        (2, "mg/min", None),
    ("labetalol", 20, "mg"):
        (20, "mg/hour", None),
    ("labetalol", 50, "mg"):
        (50, "mg/hour", None),
    ("labetalol", 100, "mg"):
        (100, "mg/hour", None),
    ("nicardipine", 5, "mg"):
        (5, "mg/hour", None),
    ("nicardipine", 0.5, "mg"):
        (5, "mg/hour", None),
    ("furosemide", 10, "mg"):
        (10, "mg/hour", None),
    ("furosemide", 20, "mg"):
        (20, "mg/hour", None),
    ("furosemide", 40, "mg"):
        (40, "mg", "once only"),
    ("atropine", 4, "mg"):
        (4, "mg/hour", None),
    ("pralidoxime", 500, "mg"):
        (500, "mg/hour", None),
    ("aminophylline infusion", 32.5, "mg"):
        (32.5, "mg/hour", None),
    ("norepinephrine", 5, "mcg"):
        (5, "mcg/min", None),
    ("norepinephrine", 0.05, "mg"):
        (0.05, "mcg/kg/min", None),
    ("dobutamine", 5, "mcg"):
        (5, "mcg/kg/min", None),
    ("nitroprusside", 5, "mcg"):
        (5, "mcg/kg/min", None),
    ("nitroprusside", 0.5, "mg"):
        (0.5, "mcg/kg/min", None),
    ("esmolol", 50, "mcg"):
        (50, "mcg/kg/min", None),
    ("diltiazem", 0.25, "mg"):
        (0.25, "mg/kg", "once only"),
    ("heparin", 5000, "units"):
        (5000, "units", "once only"),
    ("heparin, unfractionated", 5000, "units"):
        (5000, "units", "once only"),
    ("n-acetylcysteine", 11.7, "g"):
        (11.7, "g", "once only"),
    ("n-acetylcysteine", 12.7, "g"):
        (12.7, "g", "once only"),
    ("n-acetylcysteine", 8000, "mg"):
        (8000, "mg", "once only"),
    ("hydralazine", 10, "mg"):
        (10, "mg", "as needed"),
    ("propranolol", 1, "mg"):
        (1, "mg", "every 6 hours"),
    ("salbutamol (albuterol) nebulisation", 2.5, "mg"):
        (2.5, "mg", "every 20 minutes"),
    ("salbutamol", 2.5, "mg"):
        (2.5, "mg", "every 20 minutes"),
    ("ipratropium bromide nebulisation", 0.5, "mg"):
        (0.5, "mg", "every 20 minutes"),
    ("ipratropium bromide", 0.5, "mg"):
        (0.5, "mg", "every 20 minutes"),
}


# Two sentences that name a rate the drug is not run at, which no substitution reaches because
# the figure in them is right and the period is not: a pantoprazole infusion is eight milligrams
# an hour and not eight in a day, and potassium is replaced by the millimole and not by the unit.
AS_THE_PROSE_SHOULD_READ: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000018", 8, "daily_notes",
     "IV pantoprazole 80 mg bolus followed by continuous infusion (8 mg/24 h).",
     "IV pantoprazole 80 mg bolus followed by continuous infusion at 8 mg/hour."),
    ("PT000195", 25, "plan",
     "add 20 units of KCl to each liter of IV fluid",
     "add 20 mmol of KCl to each litre of IV fluid"),
)


def the_note_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The note's own fields, which sit one level inside `note`."""
    return (encounter.get("note") or {}).get("note") or {}


def it_is_charted_without_a_rate(order: Dict[str, Any]) -> bool:
    """Whether an order says it runs continuously and does not say how fast.

    Args:
        order: One medication order.

    Returns:
        `True` where the frequency is a continuous infusion and the unit is a plain amount.
    """
    if str(order.get("frequency") or "").lower() != RUN_CONTINUOUSLY:
        return False
    unit = str(order.get("dosage_unit") or "")
    return not IT_IS_ALREADY_A_RATE.search(unit) and unit != A_VOLUME_RATHER_THAN_A_DOSE


def the_rate_it_runs_at(order: Dict[str, Any]) -> Optional[Tuple[float, str, Optional[str]]]:
    """What this order should read, or `None` where the table does not hold the drug.

    Args:
        order: One medication order.

    Returns:
        (dose, unit, frequency), where a frequency of `None` keeps it continuous.
    """
    key = (str(order.get("drug_name") or "").lower(), float(order.get("dosage") or 0.0),
           str(order.get("dosage_unit") or ""))
    return AS_THE_INFUSION_RUNS.get(key)


def the_rate_restated(prose: str, drug_name: str, order: Dict[str, Any],
                      wanted: Tuple[float, str, Optional[str]]) -> str:
    """Prose in which one drug carries the rate its order now records.

    `paediatric_prescribing.with_dose_restated` rewrites the figure where the unit is unchanged;
    here the unit is the thing that changes, so the old pair is matched and the new pair written.
    The prose spells a microgram as often with the micro sign as with the letters, and puts the
    route between the drug and the figure, so both are allowed for.

    Args:
        prose: A note field.
        drug_name: The drug as the order names it.
        order: The order as it was, read for the figure and unit to look for.
        wanted: The dose, unit and frequency it should read.

    Returns:
        The realigned prose.
    """
    was = _as_written(float(order.get("dosage") or 0.0))
    now = _as_written(wanted[0])
    named = re.compile(rf"\b({re.escape(drug_name)}){A_ROUTE_OR_NOTHING}"
                       rf"{re.escape(was)}\s*(?:{_however_the_unit_is_spelled(order)})\b", re.I)
    return named.sub(rf"\g<1>\g<2>{now} {wanted[1]}", prose)


def _however_the_unit_is_spelled(order: Dict[str, Any]) -> str:
    """The unit as the prose may write it: a microgram carries a micro sign as often as letters.

    Args:
        order: The order whose unit is being looked for.

    Returns:
        A regular expression alternation.
    """
    unit = str(order.get("dosage_unit") or "")
    return "|".join(re.escape(spelling) for spelling in A_UNIT_IS_ALSO_WRITTEN.get(unit, (unit,)))


def _as_written(dose: float) -> str:
    """One dose as the chart writes it, without a trailing zero on a whole number."""
    return str(int(dose)) if float(dose).is_integer() else str(dose)


def the_infusions_rated(encounters: Any, tally: Counter) -> int:
    """Give each of one patient's rate-less infusions the rate it runs at.

    Args:
        encounters: The patient's visits, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many orders and passages changed.
    """
    changed = 0
    for encounter in encounters:
        note = the_note_of(encounter)
        for order in encounter.get("medications") or ():
            if not it_is_charted_without_a_rate(order):
                continue
            wanted = the_rate_it_runs_at(order)
            if wanted is None:
                tally["an infusion whose drug the table does not hold"] += 1
                continue
            drug_name = str(order.get("drug_name") or "")
            for field, written in note.items():
                if not isinstance(written, str):
                    continue
                realigned = the_rate_restated(written, drug_name, order, wanted)
                if realigned != written:
                    note[field] = realigned
                    tally["a note quoting an infusion without its rate"] += 1
                    changed += 1
            dose, unit, frequency = wanted
            order.update({"dosage": dose, "dosage_unit": unit})
            if frequency is not None:
                order["frequency"] = frequency
                tally["a bolus charted as though it ran continuously"] += 1
            else:
                tally["an infusion charted as a dose rather than a rate"] += 1
            changed += 1
    return changed


def the_sentences_corrected(emr: Dict[str, Any], tally: Counter) -> int:
    """Rewrite the two sentences that name a period the drug is not run over.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for mrn, event_index, field, written, instead in AS_THE_PROSE_SHOULD_READ:
        for encounter in emr.get(mrn) or ():
            if encounter["metadata"].get("event_index") != event_index:
                continue
            note = the_note_of(encounter)
            held = note.get(field)
            if not isinstance(held, str) or written not in held:
                continue
            note[field] = held.replace(written, instead)
            tally["a sentence naming a period the drug is not run over"] += 1
            changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = sum(the_infusions_rated(encounters, tally) for encounters in emr.values())
    changed += the_sentences_corrected(emr, tally)
    if changed and not dry_run:
        write(emr_path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
